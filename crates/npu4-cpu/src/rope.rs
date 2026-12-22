//! Rotary position tables and appliers for 128-wide heads.
//!
//! A [`RopeSpec`] covers every convention used so far: full rotation, partial
//! rotation with an identity tail, and no rotation at all (`angles: 0`).

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use crate::attn::HEAD_DIM;
use crate::pool::{num_cpu_threads, parallel_for};
use crate::simd::*;

/// Angle pairs in a 128-wide head.
pub const ROPE_PAIRS: usize = HEAD_DIM / 2;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RopeSpec {
    pub theta: f64,
    /// Rotated pairs; the remaining `64 - angles` pairs pass through unchanged.
    pub angles: usize,
}

impl RopeSpec {
    /// No positional rotation (NoPE models).
    pub const NONE: RopeSpec = RopeSpec { theta: 1.0, angles: 0 };

    pub const fn new(theta: f64, angles: usize) -> Self {
        Self { theta, angles }
    }

    pub fn inv_freq(&self) -> [f32; ROPE_PAIRS] {
        let mut out = [0f32; ROPE_PAIRS];
        for (i, v) in out.iter_mut().enumerate().take(self.angles) {
            *v = (1.0 / self.theta.powf((2 * i) as f64 / HEAD_DIM as f64)) as f32;
        }
        out
    }
}

/// Precomputed `[m][64]` cos/sin rows, filled once per chunk or tree round so
/// attention layers never call `sin_cos`.
#[derive(Clone)]
pub struct RopeTables {
    spec: RopeSpec,
    inv: [f32; ROPE_PAIRS],
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
}

impl RopeTables {
    pub fn new(spec: RopeSpec, max_m: usize) -> Self {
        Self {
            spec,
            inv: spec.inv_freq(),
            cos: vec![1f32; max_m * ROPE_PAIRS],
            sin: vec![0f32; max_m * ROPE_PAIRS],
        }
    }

    pub fn spec(&self) -> RopeSpec {
        self.spec
    }

    fn fill<F: Fn(usize) -> f32 + Sync>(&mut self, m: usize, pos_fn: F) {
        if self.cos.len() < m * ROPE_PAIRS {
            self.cos.resize(m * ROPE_PAIRS, 1.0);
            self.sin.resize(m * ROPE_PAIRS, 0.0);
        }
        let (inv, angles) = (&self.inv, self.spec.angles);
        let ca = self.cos.as_mut_ptr() as usize;
        let sa = self.sin.as_mut_ptr() as usize;
        let do_row = |r: usize| unsafe {
            let pos = pos_fn(r);
            let c = (ca as *mut f32).add(r * ROPE_PAIRS);
            let s = (sa as *mut f32).add(r * ROPE_PAIRS);
            for i in 0..angles {
                let (sn, cs) = (pos * inv[i]).sin_cos();
                *c.add(i) = cs;
                *s.add(i) = sn;
            }
        };
        if m >= 8 && num_cpu_threads() > 1 {
            parallel_for(m, do_row);
        } else {
            (0..m).for_each(do_row);
        }
    }

    pub fn prepare_range(&mut self, pos_start: usize, m: usize) {
        self.fill(m, |r| (pos_start + r) as f32);
    }

    pub fn prepare_positions(&mut self, positions: &[i32], m: usize) {
        assert!(positions.len() >= m);
        self.fill(m, |r| positions[r] as f32);
    }
}

/// `rotate_half` RoPE (pairs `(i, i + 64)`) in place over `[m, n_heads, 128]`.
pub fn apply_rope_half(data: &mut [f32], m: usize, n_heads: usize, tables: &RopeTables) {
    apply(data, m, n_heads, tables, |x, c, s| unsafe { rope_half_head(x, c, s) })
}

/// Interleaved RoPE (pairs `(2i, 2i + 1)`) in place over `[m, n_heads, 128]`.
pub fn apply_rope_interleaved(data: &mut [f32], m: usize, n_heads: usize, tables: &RopeTables) {
    apply(data, m, n_heads, tables, |x, c, s| unsafe { rope_interleaved_head(x, c, s) })
}

fn apply(
    data: &mut [f32],
    m: usize,
    n_heads: usize,
    tables: &RopeTables,
    head: impl Fn(*mut f32, *const f32, *const f32),
) {
    assert!(data.len() >= m * n_heads * HEAD_DIM);
    assert!(tables.cos.len() >= m * ROPE_PAIRS && tables.sin.len() >= m * ROPE_PAIRS);
    for (j, row) in data.chunks_exact_mut(n_heads * HEAD_DIM).take(m).enumerate() {
        let cos = tables.cos[j * ROPE_PAIRS..].as_ptr();
        let sin = tables.sin[j * ROPE_PAIRS..].as_ptr();
        for x in row.chunks_exact_mut(HEAD_DIM) {
            head(x.as_mut_ptr(), cos, sin);
        }
    }
}

/// One head of `rotate_half` RoPE.
///
/// # Safety
/// `x` must be valid for 128 floats, `cos` and `sin` for 64 each.
#[inline]
pub unsafe fn rope_half_head(x: *mut f32, cos: *const f32, sin: *const f32) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        rope_half_head_avx(x, cos, sin);
        return;
    }
    for i in 0..ROPE_PAIRS {
        let (x0, x1) = (*x.add(i), *x.add(i + 64));
        let (c, s) = (*cos.add(i), *sin.add(i));
        *x.add(i) = x0 * c - x1 * s;
        *x.add(i + 64) = x1 * c + x0 * s;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rope_half_head_avx(x: *mut f32, cos: *const f32, sin: *const f32) {
    for i in (0..ROPE_PAIRS).step_by(8) {
        let x0 = _mm256_loadu_ps(x.add(i));
        let x1 = _mm256_loadu_ps(x.add(i + 64));
        let c = _mm256_loadu_ps(cos.add(i));
        let s = _mm256_loadu_ps(sin.add(i));
        let a = _mm256_sub_ps(_mm256_mul_ps(x0, c), _mm256_mul_ps(x1, s));
        let b = _mm256_add_ps(_mm256_mul_ps(x1, c), _mm256_mul_ps(x0, s));
        _mm256_storeu_ps(x.add(i), a);
        _mm256_storeu_ps(x.add(i + 64), b);
    }
}

/// One head of interleaved RoPE.
///
/// # Safety
/// `x` must be valid for 128 floats, `cos` and `sin` for 64 each.
#[inline]
pub unsafe fn rope_interleaved_head(x: *mut f32, cos: *const f32, sin: *const f32) {
    for i in 0..64 {
        let x0 = *x.add(2 * i);
        let x1 = *x.add(2 * i + 1);
        *x.add(2 * i) = x0 * *cos.add(i) - x1 * *sin.add(i);
        *x.add(2 * i + 1) = x1 * *cos.add(i) + x0 * *sin.add(i);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FULL: RopeSpec = RopeSpec::new(1e6, 32);
    const SLIDING: RopeSpec = RopeSpec::new(1e4, 64);

    #[test]
    fn rope_matches_python_golden() {
        let x: Vec<f32> = (0..128).map(|i| i as f32 * 0.01 - 0.5).collect();
        let check = |spec: RopeSpec, pos: usize, want8: &[f32]| {
            let mut q = vec![0f32; 16 * 128];
            let mut k = vec![0f32; 4 * 128];
            for h in 0..16 {
                q[h * 128..(h + 1) * 128].copy_from_slice(&x);
            }
            for h in 0..4 {
                k[h * 128..(h + 1) * 128].copy_from_slice(&x);
            }
            let mut t = RopeTables::new(spec, 1);
            t.prepare_range(pos, 1);
            apply_rope_half(&mut q, 1, 16, &t);
            apply_rope_half(&mut k, 1, 4, &t);
            let vals = [
                q[0], q[1], q[2], q[3], q[4], q[5], q[62], q[63], q[64], q[65], q[66],
                q[67], q[68], q[69], q[124], q[125], q[126], q[127],
            ];
            for (i, &w) in want8.iter().enumerate() {
                assert!(
                    (vals[i] - w).abs() < 1e-4,
                    "spec={spec:?} pos={pos} idx={i} got={} want={}",
                    vals[i],
                    w
                );
            }
            for h in 0..4 {
                for d in 0..128 {
                    assert!((k[h * 128 + d] - q[d]).abs() < 1e-5);
                }
            }
        };
        let full3: [f32; 18] = [
            0.4752395, 0.2677026, 0.0281162, -0.1704224, -0.3100992, -0.3975678,
            0.1200000, 0.1300000, -0.2091589, -0.4369615, -0.5051826, -0.4698470,
            -0.3844977, -0.2837954, 0.7400000, 0.7500000, 0.7600000, 0.7700000,
        ];
        let slide3: [f32; 18] = [
            0.4752395, 0.3417465, 0.1768812, 0.0151351, -0.1254411, -0.2382066,
            0.1196960, 0.1297332, -0.2091589, -0.3818499, -0.4740390, -0.4995707,
            -0.4777704, -0.4264477, 0.7400533, 0.7500507, 0.7600479, 0.7700450,
        ];
        let full1024: [f32; 18] = [
            -0.4714821, 0.1104487, -0.0996269, -0.0649560, 0.2474730, 0.2040841,
            0.1200000, 0.1300000, 0.2174962, -0.5004010, 0.4960589, -0.4955610,
            0.4275011, -0.4437901, 0.7400000, 0.7500000, 0.7600000, 0.7700000,
        ];
        let slide1024: [f32; 18] = [
            -0.4714821, -0.4443770, -0.2642418, -0.0859801, 0.4203186, 0.1503147,
            0.0154252, 0.0382520, 0.2174962, -0.2552040, -0.4314814, 0.4923488,
            0.2594847, -0.4647639, 0.7458742, 0.7579687, 0.7692607, 0.7799594,
        ];
        check(FULL, 3, &full3);
        check(SLIDING, 3, &slide3);
        check(FULL, 1024, &full1024);
        check(SLIDING, 1024, &slide1024);
        // inv_freq checks from Python
        let f = FULL.inv_freq();
        let s = SLIDING.inv_freq();
        assert!((f[0] - 1.0).abs() < 1e-7);
        assert!((f[1] - 0.80584216).abs() < 1e-6);
        assert_eq!(f[32], 0.0);
        assert!((s[1] - 0.86596435).abs() < 1e-6);
        assert!((s[63] - 0.0001154782).abs() < 1e-8);
    }

    #[test]
    fn interleaved_rope_manual() {
        let mut data: Vec<f32> = (0..2 * 2 * HEAD_DIM).map(|i| (i as f32) * 0.01 - 1.0).collect();
        let orig = data.clone();
        let positions = [0i32, 3];
        let mut t = RopeTables::new(RopeSpec::new(1e6, 64), 1);
        t.prepare_positions(&positions, 2);
        apply_rope_interleaved(&mut data, 2, 2, &t);
        let inv: Vec<f32> = (0..64)
            .map(|i| (1.0f64 / 1e6f64.powf((2 * i) as f64 / 128.0)) as f32)
            .collect();
        for row in 0..2 {
            let pos = positions[row] as f32;
            for h in 0..2 {
                let base = (row * 2 + h) * HEAD_DIM;
                for k in 0..64 {
                    let ang = pos * inv[k];
                    let (sn, cs) = ang.sin_cos();
                    let x0 = orig[base + 2 * k];
                    let x1 = orig[base + 2 * k + 1];
                    let y0 = x0 * cs - x1 * sn;
                    let y1 = x1 * cs + x0 * sn;
                    assert!((data[base + 2 * k] - y0).abs() < 1e-4);
                    assert!((data[base + 2 * k + 1] - y1).abs() < 1e-4);
                }
            }
        }
        // position 0 is the identity
        let mut p0: Vec<f32> = (0..HEAD_DIM).map(|i| i as f32 * 0.1).collect();
        let p0c = p0.clone();
        t.prepare_positions(&[0], 1);
        apply_rope_interleaved(&mut p0, 1, 1, &t);
        for i in 0..HEAD_DIM {
            assert!((p0[i] - p0c[i]).abs() < 1e-5);
        }
    }

    #[test]
    fn no_rotation_is_identity() {
        let mut t = RopeTables::new(RopeSpec::NONE, 1);
        t.prepare_range(12_345, 3);
        let orig: Vec<f32> = (0..3 * HEAD_DIM).map(|i| i as f32 * 0.3 - 7.0).collect();
        let mut x = orig.clone();
        apply_rope_half(&mut x, 3, 1, &t);
        assert_eq!(x, orig);
    }
}
