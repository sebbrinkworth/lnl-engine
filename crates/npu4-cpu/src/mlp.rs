//! SwiGLU activations, including fused f16 -> f16 rows with optional H64s.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use npu4_core::f16::{f16_to_f32, f32_to_f16};

use crate::h64::*;
use crate::pool::{num_cpu_threads, parallel_for};
use crate::simd::*;

// ---------------------------------------------------------------------------
// SwiGLU: silu(w1) * w3
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn swiglu_f32_avx(w1: &[f32], w3: &[f32], out: &mut [f32]) {
    let n = w1.len().min(w3.len()).min(out.len());
    let mut i = 0usize;
    while i + 8 <= n {
        let a = _mm256_loadu_ps(w1.as_ptr().add(i));
        let b = _mm256_loadu_ps(w3.as_ptr().add(i));
        let s = silu8_avx(a);
        _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_mul_ps(s, b));
        i += 8;
    }
    while i < n {
        let a = w1[i];
        let s = a / (1.0 + (-a).exp());
        out[i] = s * w3[i];
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn swiglu_row_f16_avx(w1: *const u16, w3: *const u16, out: *mut f32, n: usize) {
    let mut i = 0usize;
    while i + 8 <= n {
        let h1 = _mm_loadu_si128(w1.add(i) as *const __m128i);
        let h3 = _mm_loadu_si128(w3.add(i) as *const __m128i);
        let a = _mm256_cvtph_ps(h1);
        let b = _mm256_cvtph_ps(h3);
        let s = silu8_avx(a);
        _mm256_storeu_ps(out.add(i), _mm256_mul_ps(s, b));
        i += 8;
    }
    while i < n {
        let a = f16_to_f32(*w1.add(i));
        let s = a / (1.0 + (-a).exp());
        *out.add(i) = s * f16_to_f32(*w3.add(i));
        i += 1;
    }
}

/// `out = silu(w1) * w3` elementwise (f32).
pub fn swiglu_f32(w1: &[f32], w3: &[f32], out: &mut [f32]) {
    let n = w1.len().min(w3.len()).min(out.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { swiglu_f32_avx(&w1[..n], &w3[..n], &mut out[..n]) };
        return;
    }
    for i in 0..n {
        let a = w1[i];
        out[i] = a / (1.0 + (-a).exp()) * w3[i];
    }
}

/// Fused `up_f16 [m, 2 * inter]` (rows `[w1 | w3]`) -> `out_f32 [m, inter]`
/// with `out = silu(w1) * w3`.
pub fn swiglu_f32_from_f16(up_f16: &[u16], m: usize, inter: usize, out_f32: &mut [f32]) {
    let stride = 2 * inter;
    assert!(up_f16.len() >= m * stride && out_f32.len() >= m * inter);
    let uaddr = up_f16.as_ptr() as usize;
    let oaddr = out_f32.as_mut_ptr() as usize;
    let do_row = |r: usize| unsafe {
        let base = uaddr as *const u16;
        let w1 = base.add(r * stride);
        let w3 = w1.add(inter);
        let out = (oaddr as *mut f32).add(r * inter);
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            swiglu_row_f16_avx(w1, w3, out, inter);
            return;
        }
        for i in 0..inter {
            let a = f16_to_f32(*w1.add(i));
            let s = a / (1.0 + (-a).exp());
            *out.add(i) = s * f16_to_f32(*w3.add(i));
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


/// Fused split SwiGLU for DFlash2: `up [rows, 2*inter]` f32 with rows
/// `[w1 | w3]` -> `out [rows, inter] = silu(w1) * w3` (AVX2 exp).
pub fn swiglu_split_f32_rows(up: &[f32], rows: usize, inter: usize, out: &mut [f32]) {
    let up_stride = 2 * inter;
    assert!(up.len() >= rows * up_stride && out.len() >= rows * inter);
    let uaddr = up.as_ptr() as usize;
    let oaddr = out.as_mut_ptr() as usize;
    let row_fn = |r: usize| unsafe {
        let w1 = (uaddr as *const f32).add(r * up_stride);
        let w3 = w1.add(inter);
        let dst = (oaddr as *mut f32).add(r * inter);
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            #[target_feature(enable = "avx2,fma")]
            unsafe fn go(w1: *const f32, w3: *const f32, dst: *mut f32, inter: usize) {
                let mut i = 0usize;
                while i + 8 <= inter {
                    let a = _mm256_loadu_ps(w1.add(i));
                    let b = _mm256_loadu_ps(w3.add(i));
                    let s = silu8_avx(a);
                    _mm256_storeu_ps(dst.add(i), _mm256_mul_ps(s, b));
                    i += 8;
                }
                while i < inter {
                    let a = *w1.add(i);
                    let s = a / (1.0 + (-a).exp());
                    *dst.add(i) = s * *w3.add(i);
                    i += 1;
                }
            }
            go(w1, w3, dst, inter);
            return;
        }
        for i in 0..inter {
            let a = *w1.add(i);
            let s = a / (1.0 + (-a).exp());
            *dst.add(i) = s * *w3.add(i);
        }
    };
    if rows >= 8 && num_cpu_threads() > 1 {
        parallel_for(rows, row_fn);
    } else {
        for r in 0..rows {
            row_fn(r);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn swiglu_split_f32_row_to_f16_avx(
    w1: *const f32,
    w3: *const f32,
    dst: *mut u16,
    n: usize,
    signs: *const f32,
    y_tmp: *mut f32,
) {
    if signs.is_null() {
        let mut i = 0usize;
        while i + 8 <= n {
            let a = _mm256_loadu_ps(w1.add(i));
            let b = _mm256_loadu_ps(w3.add(i));
            let r = _mm256_mul_ps(silu8_avx(a), b);
            let h = _mm256_cvtps_ph::<0x00>(r);
            _mm_storeu_si128(dst.add(i) as *mut __m128i, h);
            i += 8;
        }
        while i < n {
            let a = *w1.add(i);
            let s = a / (1.0 + (-a).exp());
            *dst.add(i) = f32_to_f16(s * *w3.add(i));
            i += 1;
        }
    } else {
        let mut i = 0usize;
        while i + 8 <= n {
            let a = _mm256_loadu_ps(w1.add(i));
            let b = _mm256_loadu_ps(w3.add(i));
            let r = _mm256_mul_ps(silu8_avx(a), b);
            _mm256_storeu_ps(y_tmp.add(i), r);
            i += 8;
        }
        while i < n {
            let a = *w1.add(i);
            let s = a / (1.0 + (-a).exp());
            *y_tmp.add(i) = s * *w3.add(i);
            i += 1;
        }
        fwht64_f32_f16_avx(y_tmp, signs, dst, n);
    }
}

/// Fused DFlash2 SwiGLU split + optional H64s FWHT + f16 (into down-proj input).
///
/// # Safety
/// Raw pointers must cover the rows and columns described by the other arguments
/// and must not alias each other.
pub unsafe fn swiglu_split_f32_to_f16(
    up: &[f32],
    rows: usize,
    inter: usize,
    signs: Option<&[f32]>,
    dst_f16: *mut u16,
    y_tmp: *mut f32,
) {
    let stride = 2 * inter;
    assert!(up.len() >= rows * stride);
    let ua = up.as_ptr() as usize;
    let da = dst_f16 as usize;
    let ya = y_tmp as usize;
    let sg = signs.map(|s| s.as_ptr() as usize).unwrap_or(0);
    let row_fn = |r: usize| unsafe {
        let w1 = (ua as *const f32).add(r * stride);
        let w3 = w1.add(inter);
        let d = (da as *mut u16).add(r * inter);
        let y = (ya as *mut f32).add(r * inter);
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            swiglu_split_f32_row_to_f16_avx(
                w1,
                w3,
                d,
                inter,
                sg as *const f32,
                y,
            );
            return;
        }
        let _ = (y, sg);
        if sg == 0 {
            for i in 0..inter {
                let a = *w1.add(i);
                let s = a / (1.0 + (-a).exp());
                *d.add(i) = f32_to_f16(s * *w3.add(i));
            }
        } else {
            for i in 0..inter {
                let a = *w1.add(i);
                let s = a / (1.0 + (-a).exp());
                *y.add(i) = s * *w3.add(i);
            }
            let ss = std::slice::from_raw_parts(sg as *const f32, inter);
            let yv = std::slice::from_raw_parts(y, inter);
            let dv = std::slice::from_raw_parts_mut(d, inter);
            fwht64_signed_f32_to_f16(yv, ss, dv);
        }
    };
    if rows >= 8 && num_cpu_threads() > 1 {
        parallel_for(rows, row_fn);
    } else {
        for r in 0..rows {
            row_fn(r);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn swiglu_row_f16_to_f16_avx(
    w1: *const u16,
    w3: *const u16,
    out16: *mut u16,
    n: usize,
    signs: *const f32,
    y_tmp: *mut f32,
) {
    if signs.is_null() {
        let mut i = 0usize;
        while i + 8 <= n {
            let h1 = _mm_loadu_si128(w1.add(i) as *const __m128i);
            let h3 = _mm_loadu_si128(w3.add(i) as *const __m128i);
            let a = _mm256_cvtph_ps(h1);
            let b = _mm256_cvtph_ps(h3);
            let r = _mm256_mul_ps(silu8_avx(a), b);
            let h = _mm256_cvtps_ph::<0x00>(r);
            _mm_storeu_si128(out16.add(i) as *mut __m128i, h);
            i += 8;
        }
        while i < n {
            let a = f16_to_f32(*w1.add(i));
            let s = a / (1.0 + (-a).exp());
            *out16.add(i) = f32_to_f16(s * f16_to_f32(*w3.add(i)));
            i += 1;
        }
    } else {
        let mut i = 0usize;
        while i + 8 <= n {
            let h1 = _mm_loadu_si128(w1.add(i) as *const __m128i);
            let h3 = _mm_loadu_si128(w3.add(i) as *const __m128i);
            let a = _mm256_cvtph_ps(h1);
            let b = _mm256_cvtph_ps(h3);
            let r = _mm256_mul_ps(silu8_avx(a), b);
            _mm256_storeu_ps(y_tmp.add(i), r);
            i += 8;
        }
        while i < n {
            let a = f16_to_f32(*w1.add(i));
            let s = a / (1.0 + (-a).exp());
            *y_tmp.add(i) = s * f16_to_f32(*w3.add(i));
            i += 1;
        }
        fwht64_f32_f16_avx(y_tmp, signs, out16, n);
    }
}

/// Fused `out_f16 = f16(optional FWHT64(silu(w1_f16) * w3_f16))`.
///
/// # Safety
/// Raw pointers must cover the rows and columns described by the other arguments
/// and must not alias each other.
pub unsafe fn swiglu_f16_to_f16(
    up_f16: *const u16,
    m: usize,
    cols: usize,
    signs: Option<&[f32]>,
    out: *mut u16,
    y_tmp: *mut f32,
) {
    let up_stride = 2 * cols;
    let ua = up_f16 as usize;
    let oa = out as usize;
    let ya = y_tmp as usize;
    let sg = signs.map(|s| s.as_ptr() as usize).unwrap_or(0);
    let row_fn = |r: usize| unsafe {
        let w1 = (ua as *const u16).add(r * up_stride);
        let w3 = w1.add(cols);
        let o = (oa as *mut u16).add(r * cols);
        let y = (ya as *mut f32).add(r * cols);
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            swiglu_row_f16_to_f16_avx(
                w1,
                w3,
                o,
                cols,
                sg as *const f32,
                y,
            );
            return;
        }
        let _ = (y, sg);
        // scalar fallback
        if sg == 0 {
            for i in 0..cols {
                let a = f16_to_f32(*w1.add(i));
                let s = a / (1.0 + (-a).exp());
                *o.add(i) = f32_to_f16(s * f16_to_f32(*w3.add(i)));
            }
        } else {
            for i in 0..cols {
                let a = f16_to_f32(*w1.add(i));
                let s = a / (1.0 + (-a).exp());
                *y.add(i) = s * f16_to_f32(*w3.add(i));
            }
            let sg_s = std::slice::from_raw_parts(sg as *const f32, cols);
            let yv = std::slice::from_raw_parts(y, cols);
            let ov = std::slice::from_raw_parts_mut(o, cols);
            fwht64_signed_f32_to_f16(yv, sg_s, ov);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swiglu_matches_golden() {
        let w1 = [-2.0f32, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0];
        let w3 = [0.5f32, -1.0, 2.0, 1.0, 0.25, -0.5, 1.5, 2.0];
        let want = [
            -0.1192029f32,
            0.2689414,
            -0.3775407,
            0.0,
            0.0778074,
            -0.3655293,
            2.6423912,
            5.7154450,
        ];
        let mut out = [0f32; 8];
        swiglu_f32(&w1, &w3, &mut out);
        for i in 0..8 {
            assert!(
                (out[i] - want[i]).abs() < 2e-5,
                "swiglu[{i}] {} vs {}",
                out[i],
                want[i]
            );
        }
    }
}
