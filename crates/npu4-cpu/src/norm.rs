//! RMSNorm and fused residual / sandwich-norm rows.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use npu4_core::f16::{f16_to_f32, f32_to_f16};

use crate::h64::*;
use crate::pool::{num_cpu_threads, parallel_for};
use crate::simd::*;

// ---------------------------------------------------------------------------
// RMSNorm (eps = 1e-5)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn rmsnorm_inv_avx(x: &[f32], eps: f32) -> f32 {
    let n = x.len();
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let v = _mm256_loadu_ps(x.as_ptr().add(i));
        acc = _mm256_fmadd_ps(v, v, acc);
        i += 8;
    }
    let mut sum = hsum256_ps(acc);
    while i < n {
        sum += x[i] * x[i];
        i += 1;
    }
    let var = sum / n as f32;
    1.0 / (var + eps).sqrt()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn rmsnorm_f32_avx(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len().min(w.len()).min(out.len());
    let inv = rmsnorm_inv_avx(&x[..n], eps);
    let iv = _mm256_set1_ps(inv);
    let mut i = 0usize;
    while i + 8 <= n {
        let xv = _mm256_loadu_ps(x.as_ptr().add(i));
        let wv = _mm256_loadu_ps(w.as_ptr().add(i));
        let r = _mm256_mul_ps(_mm256_mul_ps(xv, iv), wv);
        _mm256_storeu_ps(out.as_mut_ptr().add(i), r);
        i += 8;
    }
    while i < n {
        out[i] = x[i] * inv * w[i];
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn rmsnorm_f32_to_f16_avx(x: &[f32], w: &[f32], eps: f32, out: &mut [u16]) {
    let n = x.len().min(w.len()).min(out.len());
    let inv = rmsnorm_inv_avx(&x[..n], eps);
    let iv = _mm256_set1_ps(inv);
    let mut i = 0usize;
    while i + 8 <= n {
        let xv = _mm256_loadu_ps(x.as_ptr().add(i));
        let wv = _mm256_loadu_ps(w.as_ptr().add(i));
        let r = _mm256_mul_ps(_mm256_mul_ps(xv, iv), wv);
        let h = _mm256_cvtps_ph::<0x00>(r);
        _mm_storeu_si128(out.as_mut_ptr().add(i) as *mut __m128i, h);
        i += 8;
    }
    while i < n {
        out[i] = f32_to_f16(x[i] * inv * w[i]);
        i += 1;
    }
}

/// `out = x * rsqrt(mean(x^2) + eps) * w` in f32.
pub fn rmsnorm_f32(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len().min(w.len()).min(out.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { rmsnorm_f32_avx(&x[..n], &w[..n], eps, &mut out[..n]) };
        return;
    }
    let mut sum = 0f32;
    for i in 0..n {
        sum += x[i] * x[i];
    }
    let inv = 1.0 / (sum / n as f32 + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * inv * w[i];
    }
}

/// `out_f16 = f16(x * rsqrt(mean(x^2) + eps) * w)`.
pub fn rmsnorm_f32_to_f16(x: &[f32], w: &[f32], eps: f32, out: &mut [u16]) {
    let n = x.len().min(w.len()).min(out.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { rmsnorm_f32_to_f16_avx(&x[..n], &w[..n], eps, &mut out[..n]) };
        return;
    }
    let mut sum = 0f32;
    for i in 0..n {
        sum += x[i] * x[i];
    }
    let inv = 1.0 / (sum / n as f32 + eps).sqrt();
    for i in 0..n {
        out[i] = f32_to_f16(x[i] * inv * w[i]);
    }
}

/// `out_f16 = f16(rmsnorm(x))` with optional H64s transform before f16, over
/// `m` rows of `cols` elements. Parallelizes rows when `m >= 8`.
pub fn rmsnorm_rows_to_f16(
    x: &[f32],
    weight: &[f32],
    eps: f32,
    m: usize,
    cols: usize,
    signs: Option<&[f32]>,
    out: &mut [u16],
) {
    assert!(x.len() >= m * cols && out.len() >= m * cols);
    let xaddr = x.as_ptr() as usize;
    let waddr = weight.as_ptr() as usize;
    let oaddr = out.as_mut_ptr() as usize;
    let saddr = signs.map(|s| s.as_ptr() as usize).unwrap_or(0);
    let do_row = |r: usize| unsafe {
        let xr = std::slice::from_raw_parts((xaddr as *const f32).add(r * cols), cols);
        let wr = std::slice::from_raw_parts(waddr as *const f32, cols);
        let or = std::slice::from_raw_parts_mut((oaddr as *mut u16).add(r * cols), cols);
        if saddr != 0 {
            let mut tmp = vec![0f32; cols];
            rmsnorm_f32(xr, wr, eps, &mut tmp);
            let sg = std::slice::from_raw_parts(saddr as *const f32, cols);
            fwht64_signed_f32_to_f16(&tmp, sg, or);
        } else {
            rmsnorm_f32_to_f16(xr, wr, eps, or);
        }
    };
    if m >= 8 && num_cpu_threads() > 1 {
        parallel_for(m, |r| do_row(r));
    } else {
        for r in 0..m {
            do_row(r);
        }
    }
}

/// `out_f16 = f16(src)` after optional H64s transform, over `m` rows of `cols`.
pub fn rows_to_f16_with_signs(
    src: &[f32],
    m: usize,
    cols: usize,
    signs: Option<&[f32]>,
    out: &mut [u16],
) {
    assert!(src.len() >= m * cols && out.len() >= m * cols);
    let saddr = src.as_ptr() as usize;
    let oaddr = out.as_mut_ptr() as usize;
    let gaddr = signs.map(|s| s.as_ptr() as usize).unwrap_or(0);
    let do_row = |r: usize| unsafe {
        let sr = std::slice::from_raw_parts((saddr as *const f32).add(r * cols), cols);
        let or = std::slice::from_raw_parts_mut((oaddr as *mut u16).add(r * cols), cols);
        if gaddr != 0 {
            let sg = std::slice::from_raw_parts(gaddr as *const f32, cols);
            fwht64_signed_f32_to_f16(sr, sg, or);
        } else {
            f32_to_f16_slice(sr, or);
        }
    };
    if m >= 8 && num_cpu_threads() > 1 {
        parallel_for(m, |r| do_row(r));
    } else {
        for r in 0..m {
            do_row(r);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn res_norm_row_avx(
    x_row: *mut f32,
    post16: *const u16,
    post_w: *const f32,
    eps: f32,
    cols: usize,
    next_out: *mut u16,
    next_w: *const f32,
    next_signs: *const f32,
    y_tmp: *mut f32,
) {
    // post-norm of post16 row + residual add into x
    let mut acc = _mm256_setzero_ps();
    let mut c = 0usize;
    while c + 8 <= cols {
        let v = _mm256_cvtph_ps(_mm_loadu_si128(post16.add(c) as *const __m128i));
        acc = _mm256_fmadd_ps(v, v, acc);
        c += 8;
    }
    let mut sum = hsum256_ps(acc);
    while c < cols {
        let v = f16_to_f32(*post16.add(c));
        sum += v * v;
        c += 1;
    }
    let inv = 1.0 / (sum / cols as f32 + eps).sqrt();
    let iv = _mm256_set1_ps(inv);
    c = 0;
    while c + 8 <= cols {
        let v = _mm256_cvtph_ps(_mm_loadu_si128(post16.add(c) as *const __m128i));
        let w = _mm256_loadu_ps(post_w.add(c));
        let t = _mm256_mul_ps(_mm256_mul_ps(v, iv), w);
        let xv = _mm256_loadu_ps(x_row.add(c));
        _mm256_storeu_ps(x_row.add(c), _mm256_add_ps(xv, t));
        c += 8;
    }
    while c < cols {
        let v = f16_to_f32(*post16.add(c));
        *x_row.add(c) = *x_row.add(c) + v * inv * *post_w.add(c);
        c += 1;
    }
    if next_out.is_null() {
        return;
    }
    // next pre-norm of updated x -> f16 (optional H64s)
    let mut acc2 = _mm256_setzero_ps();
    c = 0;
    while c + 8 <= cols {
        let xv = _mm256_loadu_ps(x_row.add(c));
        acc2 = _mm256_fmadd_ps(xv, xv, acc2);
        c += 8;
    }
    let mut sum2 = hsum256_ps(acc2);
    while c < cols {
        let v = *x_row.add(c);
        sum2 += v * v;
        c += 1;
    }
    let inv2 = 1.0 / (sum2 / cols as f32 + eps).sqrt();
    let iv2 = _mm256_set1_ps(inv2);
    if next_signs.is_null() {
        c = 0;
        while c + 8 <= cols {
            let xv = _mm256_loadu_ps(x_row.add(c));
            let w = _mm256_loadu_ps(next_w.add(c));
            let r = _mm256_mul_ps(_mm256_mul_ps(xv, iv2), w);
            let h = _mm256_cvtps_ph::<0x00>(r);
            _mm_storeu_si128(next_out.add(c) as *mut __m128i, h);
            c += 8;
        }
        while c < cols {
            *next_out.add(c) = f32_to_f16(*x_row.add(c) * inv2 * *next_w.add(c));
            c += 1;
        }
    } else {
        c = 0;
        while c + 8 <= cols {
            let xv = _mm256_loadu_ps(x_row.add(c));
            let w = _mm256_loadu_ps(next_w.add(c));
            _mm256_storeu_ps(
                y_tmp.add(c),
                _mm256_mul_ps(_mm256_mul_ps(xv, iv2), w),
            );
            c += 8;
        }
        while c < cols {
            *y_tmp.add(c) = *x_row.add(c) * inv2 * *next_w.add(c);
            c += 1;
        }
        fwht64_f32_f16_avx(y_tmp, next_signs, next_out, cols);
    }
}

/// Fused: `x += rmsnorm(post_f16, post_w)`, then optional
/// `next_f16 = f16(FWHT64(rmsnorm(x, next_w) * next_signs))` in the same
/// dynamically claimed row task.
///
/// # Safety
/// Raw pointers must cover the rows and columns described by the other arguments
/// and must not alias each other.
#[allow(clippy::too_many_arguments)]
pub unsafe fn res_norm_fused_rows(
    x: &mut [f32],
    m: usize,
    cols: usize,
    post_f16: *const u16,
    post_w: &[f32],
    eps: f32,
    next_out: *mut u16,
    next_w: Option<&[f32]>,
    next_signs: Option<&[f32]>,
    y_tmp: *mut f32,
) {
    assert!(x.len() >= m * cols && post_w.len() >= cols);
    let xa = x.as_mut_ptr() as usize;
    let pa = post_f16 as usize;
    let pwa = post_w.as_ptr() as usize;
    let na = next_out as usize;
    let nwa = next_w.map(|w| w.as_ptr() as usize).unwrap_or(0);
    let nga = next_signs.map(|s| s.as_ptr() as usize).unwrap_or(0);
    let ya = y_tmp as usize;
    let do_next = !next_out.is_null();
    let row_fn = |r: usize| unsafe {
        let xr = (xa as *mut f32).add(r * cols);
        let pr = (pa as *const u16).add(r * cols);
        let nr = if do_next {
            (na as *mut u16).add(r * cols)
        } else {
            std::ptr::null_mut()
        };
        let yr = (ya as *mut f32).add(r * cols);
        let nw = nwa as *const f32;
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            res_norm_row_avx(
                xr,
                pr,
                pwa as *const f32,
                eps,
                cols,
                nr,
                nwa as *const f32,
                nga as *const f32,
                yr,
            );
            return;
        }
        // scalar fallback
        let mut sum = 0f32;
        for i in 0..cols {
            let v = f16_to_f32(*pr.add(i));
            sum += v * v;
        }
        let inv = 1.0 / (sum / cols as f32 + eps).sqrt();
        for i in 0..cols {
            let v = f16_to_f32(*pr.add(i));
            *xr.add(i) += v * inv * *post_w.get_unchecked(i);
        }
        if !nr.is_null() {
            let mut sum2 = 0f32;
            for i in 0..cols {
                let v = *xr.add(i);
                sum2 += v * v;
            }
            let inv2 = 1.0 / (sum2 / cols as f32 + eps).sqrt();
            if nga == 0 {
                for i in 0..cols {
                    *nr.add(i) = f32_to_f16(*xr.add(i) * inv2 * *nw.add(i));
                }
            } else {
                for i in 0..cols {
                    *yr.add(i) = *xr.add(i) * inv2 * *nw.add(i);
                }
                let sg = std::slice::from_raw_parts(nga as *const f32, cols);
                let yv = std::slice::from_raw_parts(yr, cols);
                let dv = std::slice::from_raw_parts_mut(nr, cols);
                fwht64_signed_f32_to_f16(yv, sg, dv);
            }
        }
    };
    if m >= 8 && num_cpu_threads() > 1 {
        parallel_for(m, row_fn);
    } else {
        for r in 0..m {
            row_fn(r);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn norm_rope_head_avx(
    x: *mut f32,
    w: *const f32,
    cos: *const f32,
    sin: *const f32,
    eps: f32,
) {
    let inv = rmsnorm_inv_avx(std::slice::from_raw_parts(x, 128), eps);
    let iv = _mm256_set1_ps(inv);
    for i in (0..64).step_by(8) {
        let x0 = _mm256_loadu_ps(x.add(i));
        let x1 = _mm256_loadu_ps(x.add(i + 64));
        let w0 = _mm256_loadu_ps(w.add(i));
        let w1 = _mm256_loadu_ps(w.add(i + 64));
        let n0 = _mm256_mul_ps(_mm256_mul_ps(x0, iv), w0);
        let n1 = _mm256_mul_ps(_mm256_mul_ps(x1, iv), w1);
        let c = _mm256_loadu_ps(cos.add(i));
        let s = _mm256_loadu_ps(sin.add(i));
        let a = _mm256_sub_ps(_mm256_mul_ps(n0, c), _mm256_mul_ps(n1, s));
        let b = _mm256_add_ps(_mm256_mul_ps(n1, c), _mm256_mul_ps(n0, s));
        _mm256_storeu_ps(x.add(i), a);
        _mm256_storeu_ps(x.add(i + 64), b);
    }
}

#[inline]
unsafe fn norm_rope_head_scalar(
    x: *mut f32,
    w: *const f32,
    cos: *const f32,
    sin: *const f32,
    eps: f32,
) {
    let mut sum = 0f32;
    for i in 0..128 {
        let v = *x.add(i);
        sum += v * v;
    }
    let inv = 1.0 / (sum / 128 as f32 + eps).sqrt();
    for i in 0..64 {
        let n0 = *x.add(i) * inv * *w.add(i);
        let n1 = *x.add(i + 64) * inv * *w.add(i + 64);
        let c = *cos.add(i);
        let s = *sin.add(i);
        *x.add(i) = n0 * c - n1 * s;
        *x.add(i + 64) = n1 * c + n0 * s;
    }
}

/// Fused RMSNorm + `rotate_half` RoPE over one 128-wide head.
#[inline]
pub(crate) unsafe fn norm_rope_head(x: *mut f32, w: *const f32, cos: *const f32, sin: *const f32, eps: f32) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        norm_rope_head_avx(x, w, cos, sin, eps);
        return;
    }
    norm_rope_head_scalar(x, w, cos, sin, eps);
}

/// Fused one-row attention prep: f16 QKV+gate parse, sigmoid gate, per-head

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::synth;

    const EPS: f32 = 1e-5;

    #[test]
    fn rmsnorm_matches_golden() {
        // Python golden: x seeded with np.random.default_rng(1).standard_normal(128)
        // is not reproducible here; instead check the scalar formula on a
        // known vector and AVX2/scalar agreement on random data.
        let x = vec![1.0f32; 128];
        let w = vec![2.0f32; 128];
        let mut out = vec![0f32; 128];
        rmsnorm_f32(&x, &w, EPS, &mut out);
        let inv = 1.0 / (1.0 + EPS).sqrt();
        for &v in &out {
            assert!((v - 2.0 * inv).abs() < 1e-6);
        }
        let xr = synth(2048, 42);
        let wr = synth(2048, 7);
        let mut a = vec![0f32; 2048];
        let mut b = vec![0f32; 2048];
        rmsnorm_f32(&xr, &wr, EPS, &mut a);
        // scalar reference
        let mut sum = 0f32;
        for &v in &xr {
            sum += v * v;
        }
        let inv2 = 1.0 / (sum / 2048.0 + EPS).sqrt();
        for i in 0..2048 {
            b[i] = xr[i] * inv2 * wr[i];
        }
        let mut maxd = 0f32;
        for i in 0..2048 {
            maxd = maxd.max((a[i] - b[i]).abs());
        }
        assert!(maxd < 5e-5, "rmsnorm diff {maxd}");
        let mut h = vec![0u16; 2048];
        rmsnorm_f32_to_f16(&xr, &wr, EPS, &mut h);
        for i in 0..2048 {
            assert!((f16_to_f32(h[i]) - a[i]).abs() < 5e-3);
        }
    }
}
