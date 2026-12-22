//! Feature detection, f16 slices and shared AVX2 vector math.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::sync::OnceLock;

use npu4_core::f16::{f16_to_f32, f32_to_f16};

// ---------------------------------------------------------------------------
// AVX2/FMA/F16C detection + fp16 conversions
// ---------------------------------------------------------------------------

/// AVX2 + FMA + F16C, the baseline of every vector kernel here.
#[inline]
pub fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn f32_to_f16_avx(src: &[f32], dst: &mut [u16]) {
    let n = src.len().min(dst.len());
    let mut i = 0usize;
    while i + 8 <= n {
        let v = _mm256_loadu_ps(src.as_ptr().add(i));
        let h = _mm256_cvtps_ph::<0x00>(v);
        _mm_storeu_si128(dst.as_mut_ptr().add(i) as *mut __m128i, h);
        i += 8;
    }
    while i < n {
        dst[i] = f32_to_f16(src[i]);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn f16_to_f32_avx(src: &[u16], dst: &mut [f32]) {
    let n = src.len().min(dst.len());
    let mut i = 0usize;
    while i + 8 <= n {
        let h = _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i);
        let v = _mm256_cvtph_ps(h);
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), v);
        i += 8;
    }
    while i < n {
        dst[i] = f16_to_f32(src[i]);
        i += 1;
    }
}

pub fn f32_to_f16_slice(src: &[f32], dst: &mut [u16]) {
    let n = src.len().min(dst.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { f32_to_f16_avx(&src[..n], &mut dst[..n]) };
        return;
    }
    for i in 0..n {
        dst[i] = f32_to_f16(src[i]);
    }
}

pub fn f16_to_f32_slice(src: &[u16], dst: &mut [f32]) {
    let n = src.len().min(dst.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { f16_to_f32_avx(&src[..n], &mut dst[..n]) };
        return;
    }
    for i in 0..n {
        dst[i] = f16_to_f32(src[i]);
    }
}

/// `acc = acc * a + x * b` with `x` in f16.
pub fn scale_add_f16(acc: &mut [f32], a: f32, x: &[u16], b: f32) {
    assert_eq!(acc.len(), x.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && acc.len() % 8 == 0 {
        // SAFETY: the features were checked, and lengths are equal multiples of 8.
        unsafe { scale_add_f16_avx(acc, a, x, b) };
        return;
    }
    acc.iter_mut().zip(x).for_each(|(y, &x)| *y = f16_to_f32(x).mul_add(b, *y * a));
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn scale_add_f16_avx(acc: &mut [f32], a: f32, x: &[u16], b: f32) {
    let (a, b) = (_mm256_set1_ps(a), _mm256_set1_ps(b));
    for (y, x) in acc.chunks_exact_mut(8).zip(x.chunks_exact(8)) {
        let x = _mm256_cvtph_ps(_mm_loadu_si128(x.as_ptr().cast()));
        _mm256_storeu_ps(y.as_mut_ptr(), _mm256_fmadd_ps(x, b, _mm256_mul_ps(_mm256_loadu_ps(y.as_ptr()), a)));
    }
}

pub fn f16_slice_to_f32(src: &[u16]) -> Vec<f32> {
    let mut out = vec![0f32; src.len()];
    f16_to_f32_slice(src, &mut out);
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn dot_i8_f32_row_avx(data: *const u8, x: *const f32, n: usize) -> f32 {
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let b0 = _mm_loadl_epi64(data.add(i) as *const __m128i);
        let b1 = _mm_loadl_epi64(data.add(i + 8) as *const __m128i);
        let c0 = _mm256_cvtepi8_epi32(b0);
        let c1 = _mm256_cvtepi8_epi32(b1);
        let f0 = _mm256_cvtepi32_ps(c0);
        let f1 = _mm256_cvtepi32_ps(c1);
        let x0 = _mm256_loadu_ps(x.add(i));
        let x1 = _mm256_loadu_ps(x.add(i + 8));
        acc0 = _mm256_fmadd_ps(x0, f0, acc0);
        acc1 = _mm256_fmadd_ps(x1, f1, acc1);
        i += 16;
    }
    while i + 8 <= n {
        let b0 = _mm_loadl_epi64(data.add(i) as *const __m128i);
        let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b0));
        let x0 = _mm256_loadu_ps(x.add(i));
        acc0 = _mm256_fmadd_ps(x0, f0, acc0);
        i += 8;
    }
    let acc = _mm256_add_ps(acc0, acc1);
    let mut sum = hsum256_ps(acc);
    while i < n {
        sum += *x.add(i) * (*(data.add(i) as *const i8) as f32);
        i += 1;
    }
    sum
}

/// Dot product of a signed-int8 row `data[0..n]` with an f32 vector `x`.
pub fn dot_i8_f32_row(data: &[u8], x: &[f32]) -> f32 {
    let n = data.len().min(x.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        return unsafe { dot_i8_f32_row_avx(data.as_ptr(), x.as_ptr(), n) };
    }
    let mut s = 0f32;
    for i in 0..n {
        s += (data[i] as i8) as f32 * x[i];
    }
    s
}

// ---------------------------------------------------------------------------
// Fast vector math helpers
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn exp8_avx(x: __m256) -> __m256 {
    let x = _mm256_min_ps(
        _mm256_max_ps(x, _mm256_set1_ps(-88.0)),
        _mm256_set1_ps(88.0),
    );
    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let ln2 = _mm256_set1_ps(std::f32::consts::LN_2);
    let z = _mm256_mul_ps(x, log2e);
    let n = _mm256_round_ps(z, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    let r = _mm256_sub_ps(x, _mm256_mul_ps(n, ln2));
    let mut p = _mm256_set1_ps(1.0 / 720.0);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 120.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 24.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 6.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
    let ni = _mm256_cvtps_epi32(n);
    let pow2 = _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_add_epi32(ni, _mm256_set1_epi32(127)),
        23,
    ));
    _mm256_mul_ps(p, pow2)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn silu8_avx(x: __m256) -> __m256 {
    let neg = _mm256_sub_ps(_mm256_setzero_ps(), x);
    let denom = _mm256_add_ps(_mm256_set1_ps(1.0), exp8_avx(neg));
    _mm256_div_ps(x, denom)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn hsum256_ps(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    _mm_cvtss_f32(s)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn hsum_epi32_256(v: __m256i) -> i32 {
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256(v, 1);
    let mut s = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    _mm_cvtsi128_si32(s)
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Runtime AVX-VNNI-INT8 (`vpdpbssd`/`vpdpwssd`) availability.
pub fn has_avxvnni_int8() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if std::env::var("LNL_NO_VNNI").map(|v| v == "1").unwrap_or(false) {
                return false;
            }
            std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("fma")
                && std::is_x86_feature_detected!("avxvnni")
                && std::is_x86_feature_detected!("avxvnniint8")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

// ---------------------------------------------------------------------------
// AVX2 f32 helpers for DFlash2 (dot/axpy/logsumexp)
// ---------------------------------------------------------------------------

pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe {
            #[target_feature(enable = "avx2,fma")]
            unsafe fn go(a: &[f32], b: &[f32]) -> f32 {
                let mut acc = _mm256_setzero_ps();
                let mut i = 0usize;
                while i + 8 <= a.len() {
                    acc = _mm256_fmadd_ps(
                        _mm256_loadu_ps(a.as_ptr().add(i)),
                        _mm256_loadu_ps(b.as_ptr().add(i)),
                        acc,
                    );
                    i += 8;
                }
                let mut s = hsum256_ps(acc);
                while i < a.len() {
                    s += a[i] * b[i];
                    i += 1;
                }
                s
            }
            return go(&a[..n], &b[..n]);
        }
    }
    let mut s = 0f32;
    for i in 0..n {
        s += a[i] * b[i];
    }
    s
}

/// `out += scale * a`
pub fn axpy_f32(out: &mut [f32], a: &[f32], scale: f32) {
    let n = out.len().min(a.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe {
            #[target_feature(enable = "avx2,fma")]
            unsafe fn go(out: &mut [f32], a: &[f32], scale: f32) {
                let sv = _mm256_set1_ps(scale);
                let mut i = 0usize;
                while i + 8 <= out.len() {
                    let o = _mm256_loadu_ps(out.as_ptr().add(i));
                    let x = _mm256_loadu_ps(a.as_ptr().add(i));
                    _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_fmadd_ps(x, sv, o));
                    i += 8;
                }
                while i < out.len() {
                    out[i] += a[i] * scale;
                    i += 1;
                }
            }
            go(&mut out[..n], &a[..n], scale);
        }
        return;
    }
    for i in 0..n {
        out[i] += a[i] * scale;
    }
}

/// Stable logsumexp over one f32 row; `-inf` for an empty or all-`-inf` row.
pub fn logsumexp_row_f32(v: &[f32]) -> f32 {
    if v.is_empty() {
        return f32::NEG_INFINITY;
    }
    let mut mx = f32::NEG_INFINITY;
    for &x in v {
        if x > mx {
            mx = x;
        }
    }
    if !mx.is_finite() {
        return mx;
    }
    let mut sum = 0f32;
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe {
            #[target_feature(enable = "avx2,fma")]
            unsafe fn go(v: &[f32], mx: f32) -> f32 {
                let neg = _mm256_set1_ps(-mx);
                let mut acc = _mm256_setzero_ps();
                let mut i = 0usize;
                while i + 8 <= v.len() {
                    let x = _mm256_loadu_ps(v.as_ptr().add(i));
                    acc = _mm256_add_ps(acc, exp8_avx(_mm256_add_ps(x, neg)));
                    i += 8;
                }
                let mut s = hsum256_ps(acc);
                while i < v.len() {
                    s += (v[i] - mx).exp();
                    i += 1;
                }
                s
            }
            sum = go(v, mx);
        }
    } else {
        for &x in v {
            sum += (x - mx).exp();
        }
    }
    mx + sum.ln()
}
