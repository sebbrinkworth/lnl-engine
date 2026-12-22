//! Dynamic per-row INT8 / INT16 quantizers and the CPU I8-weight linear.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use crate::pool::parallel_for;
use crate::simd::*;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn amax_f32_avx(src: &[f32]) -> f32 {
    let sign = _mm256_set1_ps(-0.0);
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= src.len() {
        let v = _mm256_andnot_ps(sign, _mm256_loadu_ps(src.as_ptr().add(i)));
        acc = _mm256_max_ps(acc, v);
        i += 8;
    }
    let mut tmp = [0f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
    let mut amax = 0f32;
    for v in tmp {
        if v > amax {
            amax = v;
        }
    }
    while i < src.len() {
        let a = src[i].abs();
        if a > amax {
            amax = a;
        }
        i += 1;
    }
    amax
}

/// Round-half-away-from-zero f32 -> i32 (AVX2), matching `f32::round()` for
/// the bounded range used by our quantizers: trunc(x + copysign(0.5, x)).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn round_half_away_i32_avx(x: __m256) -> __m256i {
    let sign = _mm256_set1_ps(-0.0);
    let half = _mm256_set1_ps(0.5);
    let sh = _mm256_or_ps(_mm256_and_ps(x, sign), half);
    _mm256_cvttps_epi32(_mm256_add_ps(x, sh))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn quantize_i8_vec_avx(src: &[f32], dst: &mut [i8], amax: f32) -> f32 {
    let n = src.len();
    if amax == 0.0 {
        dst[..n].fill(0);
        return 0.0;
    }
    let scale = amax / 127.0;
    let inv = 1.0 / scale;
    let invv = _mm256_set1_ps(inv);
    let lo = _mm256_set1_epi32(-127);
    let hi = _mm256_set1_epi32(127);
    let mut i = 0usize;
    while i + 8 <= n {
        let v = _mm256_mul_ps(_mm256_loadu_ps(src.as_ptr().add(i)), invv);
        let q = _mm256_min_epi32(_mm256_max_epi32(round_half_away_i32_avx(v), lo), hi);
        let s16 = _mm_packs_epi32(
            _mm256_castsi256_si128(q),
            _mm256_extracti128_si256::<1>(q),
        );
        let s8 = _mm_packs_epi16(s16, s16);
        _mm_storel_epi64(dst.as_mut_ptr().add(i) as *mut __m128i, s8);
        i += 8;
    }
    while i < n {
        let q = (src[i] * inv).round().clamp(-127.0, 127.0) as i8;
        dst[i] = q;
        i += 1;
    }
    scale
}

pub fn quantize_i8_vec(src: &[f32], dst: &mut [i8]) -> f32 {
    let n = src.len();
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        let amax = unsafe { amax_f32_avx(&src[..n]) };
        return unsafe { quantize_i8_vec_avx(&src[..n], &mut dst[..n], amax) };
    }
    let mut amax = 0f32;
    for &v in &src[..n] {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    if amax == 0.0 {
        for d in dst[..n].iter_mut() {
            *d = 0;
        }
        return 0.0;
    }
    let scale = amax / 127.0;
    let inv = 1.0 / scale;
    for i in 0..n {
        let q = (src[i] * inv).round().clamp(-127.0, 127.0) as i8;
        dst[i] = q;
    }
    scale
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn quantize_i16_vec_avx(src: &[f32], dst: &mut [i16], amax: f32) -> f32 {
    let n = src.len();
    if amax == 0.0 {
        dst[..n].fill(0);
        return 0.0;
    }
    let scale = amax / 32767.0;
    let inv = 1.0 / scale;
    let invv = _mm256_set1_ps(inv);
    let lo = _mm256_set1_epi32(-32767);
    let hi = _mm256_set1_epi32(32767);
    let mut i = 0usize;
    while i + 8 <= n {
        let v = _mm256_mul_ps(_mm256_loadu_ps(src.as_ptr().add(i)), invv);
        let q = _mm256_min_epi32(_mm256_max_epi32(round_half_away_i32_avx(v), lo), hi);
        let s16 = _mm_packs_epi32(
            _mm256_castsi256_si128(q),
            _mm256_extracti128_si256::<1>(q),
        );
        _mm_storeu_si128(dst.as_mut_ptr().add(i) as *mut __m128i, s16);
        i += 8;
    }
    while i < n {
        let q = (src[i] * inv).round().clamp(-32767.0, 32767.0) as i16;
        dst[i] = q;
        i += 1;
    }
    scale
}

pub(crate) fn quantize_i16_vec(src: &[f32], dst: &mut [i16]) -> f32 {
    let n = src.len();
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        let amax = unsafe { amax_f32_avx(&src[..n]) };
        return unsafe { quantize_i16_vec_avx(&src[..n], &mut dst[..n], amax) };
    }
    let mut amax = 0f32;
    for &v in &src[..n] {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    if amax == 0.0 {
        for d in dst[..n].iter_mut() {
            *d = 0;
        }
        return 0.0;
    }
    let scale = amax / 32767.0;
    let inv = 1.0 / scale;
    for i in 0..n {
        let q = (src[i] * inv).round().clamp(-32767.0, 32767.0) as i16;
        dst[i] = q;
    }
    scale
}

/// CPU I8-weight linear: `out[m, rows] = (quant_i8(x[m, cols]) @ wq^T) *
/// xs * w_scale`. Uses AVX-VNNI-INT8 (`vpdpbssd`) when available; scalar
/// fallback otherwise. Scratch `xq`/`xs` are caller-reused buffers.
#[allow(clippy::too_many_arguments)]
pub fn cpu_i8_linear(
    wq: &[i8],
    scales: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
    m: usize,
    xq: &mut [i8],
    xs: &mut [f32],
    out: &mut [f32],
) {
    assert!(wq.len() >= rows * cols && scales.len() >= rows);
    assert!(x.len() >= m * cols && xq.len() >= m * cols && xs.len() >= m);
    assert!(out.len() >= m * rows);
    for r in 0..m {
        xs[r] = quantize_i8_vec(
            &x[r * cols..(r + 1) * cols],
            &mut xq[r * cols..(r + 1) * cols],
        );
    }
    #[cfg(target_arch = "x86_64")]
    if has_avxvnni_int8() {
        let wqa = wq.as_ptr() as usize;
        let sca = scales.as_ptr() as usize;
        let xqa = xq.as_ptr() as usize;
        let xsa = xs.as_ptr() as usize;
        let outa = out.as_mut_ptr() as usize;
        let chunks = rows.div_ceil(8);
        parallel_for(chunks, |ci| unsafe {
            #[target_feature(enable = "avx2,fma,avxvnni,avxvnniint8")]
            unsafe fn go(
                o0: usize,
                o1: usize,
                rows: usize,
                cols: usize,
                m: usize,
                wqa: usize,
                sca: usize,
                xqa: usize,
                xsa: usize,
                outa: usize,
            ) {
                for o in o0..o1 {
                    let sc = *(sca as *const f32).add(o);
                    let wrow = (wqa as *const i8).add(o * cols);
                    let mut r0 = 0usize;
                    while r0 < m {
                        let nr = (m - r0).min(8);
                        let mut acc = [_mm256_setzero_si256(); 8];
                        let mut kb = 0usize;
                        while kb + 32 <= cols {
                            let wv = _mm256_loadu_si256(wrow.add(kb) as *const __m256i);
                            for j in 0..nr {
                                let xv = _mm256_loadu_si256(
                                    (xqa as *const i8)
                                        .add((r0 + j) * cols + kb)
                                        as *const __m256i,
                                );
                                acc[j] = _mm256_dpbssd_epi32(acc[j], xv, wv);
                            }
                            kb += 32;
                        }
                        for j in 0..nr {
                            let mut dot = hsum_epi32_256(acc[j]);
                            let mut kt = kb;
                            while kt < cols {
                                dot += *(xqa as *const i8).add((r0 + j) * cols + kt) as i32
                                    * *wrow.add(kt) as i32;
                                kt += 1;
                            }
                            let s = *(xsa as *const f32).add(r0 + j);
                            *((outa as *mut f32).add((r0 + j) * rows + o)) =
                                dot as f32 * s * sc;
                        }
                        r0 += nr;
                    }
                }
            }
            let o0 = ci * 8;
            let o1 = (o0 + 8).min(rows);
            go(o0, o1, rows, cols, m, wqa, sca, xqa, xsa, outa);
        });
        return;
    }
    for r in 0..m {
        let xrow = &xq[r * cols..(r + 1) * cols];
        let s = xs[r];
        for o in 0..rows {
            let wrow = &wq[o * cols..(o + 1) * cols];
            let mut acc = 0i32;
            for k in 0..cols {
                acc += xrow[k] as i32 * wrow[k] as i32;
            }
            out[r * rows + o] = acc as f32 * s * scales[o];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::lcg;

    #[test]
    fn quantize_i8_avx_matches_scalar_reference() {
        fn scalar_ref(src: &[f32]) -> (Vec<i8>, f32) {
            let mut amax = 0f32;
            for &v in src {
                let a = v.abs();
                if a > amax {
                    amax = a;
                }
            }
            if amax == 0.0 {
                return (vec![0i8; src.len()], 0.0);
            }
            let scale = amax / 127.0;
            let inv = 1.0 / scale;
            let out: Vec<i8> = src
                .iter()
                .map(|&v| (v * inv).round().clamp(-127.0, 127.0) as i8)
                .collect();
            (out, scale)
        }
        let mut x = 0x1234_5678u32;
        let mut ranges = vec![
            vec![0.0f32; 128],
            vec![1.0, -1.0, 0.5, -0.5, 1.5, -1.5, 0.0, -0.0, 127.0, -127.0],
        ];
        for len in [1usize, 7, 8, 9, 16, 127, 128, 129, 256] {
            let mut v = Vec::with_capacity(len);
            for i in 0..len {
                x = lcg(x);
                let raw = if i % 5 == 0 {
                    // exact half-way ties on both signs
                    (((x >> 16) % 17) as f32 - 8.0) * 0.5
                } else {
                    (((x >> 16) % 4097) as f32 - 2048.0) / 512.0
                };
                v.push(raw);
            }
            ranges.push(v);
        }
        for src in &ranges {
            let (want_codes, want_scale) = scalar_ref(src);
            let mut codes = vec![0i8; src.len()];
            let scale = quantize_i8_vec(src, &mut codes);
            assert_eq!(scale.to_bits(), want_scale.to_bits(), "scale mismatch");
            assert_eq!(codes, want_codes, "i8 codes mismatch for len {}", src.len());
            let mut codes16 = vec![0i16; src.len()];
            let scale16 = quantize_i16_vec(src, &mut codes16);
            let mut amax = 0f32;
            for &v in src {
                amax = amax.max(v.abs());
            }
            if amax == 0.0 {
                assert_eq!(scale16, 0.0);
                assert!(codes16.iter().all(|&c| c == 0));
            } else {
                let s16 = amax / 32767.0;
                let inv16 = 1.0 / s16;
                assert_eq!(scale16.to_bits(), s16.to_bits());
                for i in 0..src.len() {
                    let want = (src[i] * inv16).round().clamp(-32767.0, 32767.0) as i16;
                    assert_eq!(codes16[i], want, "i16 mismatch at {i}");
                }
            }
        }
    }
}
