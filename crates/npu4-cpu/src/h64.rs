//! H64s: signed block-64 Walsh-Hadamard transform (exact quantizer convention).

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use crate::simd::*;

pub const H64_BLOCK: usize = 64;

#[inline]
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Deterministic +-1 sign vector (f32) from seed, length `n` (multiple of 64
/// for H64s tensors).
pub fn h64_make_signs(seed: u64, n: usize) -> Vec<f32> {
    let mut out = vec![0f32; n];
    for j in 0..n {
        let h = splitmix64(seed.wrapping_add((j as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
        out[j] = if (h >> 63) != 0 { -1.0 } else { 1.0 };
    }
    out
}

pub(crate) fn fwht64_scalar_block(v: &mut [f32; 64]) {
    let mut len = 1usize;
    while len < 64 {
        let mut i = 0usize;
        while i < 64 {
            for j in 0..len {
                let a = v[i + j];
                let b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
            i += 2 * len;
        }
        len <<= 1;
    }
    for x in v.iter_mut() {
        *x *= 0.125;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn fwht64_vecs(mut r: [__m256; 8]) -> [__m256; 8] {
    for v in r.iter_mut() {
        let mut x = *v;
        let p = _mm256_permute_ps(x, 0xB1);
        let sum = _mm256_add_ps(x, p);
        let diff = _mm256_sub_ps(p, x);
        x = _mm256_blend_ps(sum, diff, 0xAA);
        let p = _mm256_permute_ps(x, 0x4E);
        let sum = _mm256_add_ps(x, p);
        let diff = _mm256_sub_ps(p, x);
        x = _mm256_blend_ps(sum, diff, 0xCC);
        let p = _mm256_permute2f128_ps(x, x, 0x01);
        let sum = _mm256_add_ps(x, p);
        let diff = _mm256_sub_ps(p, x);
        *v = _mm256_blend_ps(sum, diff, 0xF0);
    }
    let mut len = 1usize;
    while len < 8 {
        let mut i = 0usize;
        while i < 8 {
            for j in 0..len {
                let a = r[i + j];
                let b = r[i + j + len];
                r[i + j] = _mm256_add_ps(a, b);
                r[i + j + len] = _mm256_sub_ps(a, b);
            }
            i += 2 * len;
        }
        len <<= 1;
    }
    r
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn fwht64_f32_avx(src: *const f32, signs: *const f32, dst: *mut f32, n: usize) {
    let inv = _mm256_set1_ps(0.125);
    let mut base = 0usize;
    while base < n {
        let mut r = [_mm256_setzero_ps(); 8];
        for i in 0..8 {
            let x = _mm256_loadu_ps(src.add(base + i * 8));
            let sg = _mm256_loadu_ps(signs.add(base + i * 8));
            r[i] = _mm256_mul_ps(x, sg);
        }
        let r = fwht64_vecs(r);
        for i in 0..8 {
            _mm256_storeu_ps(dst.add(base + i * 8), _mm256_mul_ps(r[i], inv));
        }
        base += 64;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn fwht64_f32_f16_avx(src: *const f32, signs: *const f32, dst: *mut u16, n: usize) {
    let inv = _mm256_set1_ps(0.125);
    let mut base = 0usize;
    while base < n {
        let mut r = [_mm256_setzero_ps(); 8];
        for i in 0..8 {
            let x = _mm256_loadu_ps(src.add(base + i * 8));
            let sg = _mm256_loadu_ps(signs.add(base + i * 8));
            r[i] = _mm256_mul_ps(x, sg);
        }
        let r = fwht64_vecs(r);
        for i in 0..8 {
            let v = _mm256_mul_ps(r[i], inv);
            let h = _mm256_cvtps_ph::<0x00>(v);
            _mm_storeu_si128(dst.add(base + i * 8) as *mut __m128i, h);
        }
        base += 64;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn fwht64_f16_avx(src: *const u16, signs: *const f32, dst: *mut u16, n: usize) {
    let inv = _mm256_set1_ps(0.125);
    let mut base = 0usize;
    while base < n {
        let mut r = [_mm256_setzero_ps(); 8];
        for i in 0..8 {
            let h = _mm_loadu_si128(src.add(base + i * 8) as *const __m128i);
            let x = _mm256_cvtph_ps(h);
            let sg = _mm256_loadu_ps(signs.add(base + i * 8));
            r[i] = _mm256_mul_ps(x, sg);
        }
        let r = fwht64_vecs(r);
        for i in 0..8 {
            let v = _mm256_mul_ps(r[i], inv);
            let h = _mm256_cvtps_ph::<0x00>(v);
            _mm_storeu_si128(dst.add(base + i * 8) as *mut __m128i, h);
        }
        base += 64;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn fwht64_f32_inplace_avx(buf: *mut f32, signs: *const f32, n: usize) {
    let inv = _mm256_set1_ps(0.125);
    let mut base = 0usize;
    while base < n {
        let mut r = [_mm256_setzero_ps(); 8];
        for i in 0..8 {
            let x = _mm256_loadu_ps(buf.add(base + i * 8));
            let sg = _mm256_loadu_ps(signs.add(base + i * 8));
            r[i] = _mm256_mul_ps(x, sg);
        }
        let r = fwht64_vecs(r);
        for i in 0..8 {
            _mm256_storeu_ps(buf.add(base + i * 8), _mm256_mul_ps(r[i], inv));
        }
        base += 64;
    }
}

/// `dst = FWHT64(src * signs) / 8` per 64-element block.
pub fn fwht64_signed_f32(src: &[f32], signs: &[f32], dst: &mut [f32]) {
    let n = src.len().min(dst.len()).min(signs.len());
    assert!(n % H64_BLOCK == 0);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { fwht64_f32_avx(src.as_ptr(), signs.as_ptr(), dst.as_mut_ptr(), n) };
        return;
    }
    for base in (0..n).step_by(64) {
        let mut v = [0f32; 64];
        for j in 0..64 {
            v[j] = src[base + j] * signs[base + j];
        }
        fwht64_scalar_block(&mut v);
        dst[base..base + 64].copy_from_slice(&v);
    }
}

/// `dst_f16 = f16(FWHT64(src_f32 * signs) / 8)`.
pub fn fwht64_signed_f32_to_f16(src: &[f32], signs: &[f32], dst: &mut [u16]) {
    let n = src.len().min(dst.len()).min(signs.len());
    assert!(n % H64_BLOCK == 0);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe {
            fwht64_f32_f16_avx(src.as_ptr(), signs.as_ptr(), dst.as_mut_ptr(), n);
        }
        return;
    }
    let mut tmp = vec![0f32; n];
    fwht64_signed_f32(&src[..n], &signs[..n], &mut tmp);
    f32_to_f16_slice(&tmp, &mut dst[..n]);
}

/// In-place `buf = f16(FWHT64(buf * signs) / 8)` on an f16 slice.
pub fn fwht64_signed_f16_inplace(buf: &mut [u16], signs: &[f32]) {
    let n = buf.len().min(signs.len());
    assert!(n % H64_BLOCK == 0);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe {
            let p = buf.as_mut_ptr();
            fwht64_f16_avx(p, signs.as_ptr(), p, n);
        }
        return;
    }
    let mut f = vec![0f32; n];
    f16_to_f32_slice(&buf[..n], &mut f);
    fwht64_signed_f32_inplace(&mut f, &signs[..n]);
    f32_to_f16_slice(&f, &mut buf[..n]);
}

/// In-place `buf = FWHT64(buf * signs) / 8` on an f32 slice.
pub fn fwht64_signed_f32_inplace(buf: &mut [f32], signs: &[f32]) {
    let n = buf.len().min(signs.len());
    assert!(n % H64_BLOCK == 0);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { fwht64_f32_inplace_avx(buf.as_mut_ptr(), signs.as_ptr(), n) };
        return;
    }
    for base in (0..n).step_by(64) {
        let mut v = [0f32; 64];
        for j in 0..64 {
            v[j] = buf[base + j] * signs[base + j];
        }
        fwht64_scalar_block(&mut v);
        buf[base..base + 64].copy_from_slice(&v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::synth;
    use npu4_core::f16::f16_to_f32;

    #[test]
    fn fwht64_matches_python_golden() {
        // seeds from tools/repack self-test
        use npu4_core::nnpu_format::h64_seed_for_tensor;
        assert_eq!(
            h64_seed_for_tensor("blk.0.ffn_up_exps.weight"),
            0x3b92_dc1c_7f4a_6d04
        );
        assert_eq!(
            h64_seed_for_tensor("blk.51.ffn_down_exps.weight"),
            0x86e1_1c08_db21_0777
        );
        assert_eq!(
            h64_seed_for_tensor("blk.5.attn_qkv"),
            0x10e9_7ffd_fbbe_f96f
        );
        assert_eq!(
            h64_seed_for_tensor("blk.5.attn_output.weight"),
            0x10e9_7ffd_fbbe_ca5c
        );
        assert_eq!(
            h64_seed_for_tensor("blk.7.ffn_up_shexp.weight"),
            0x541e_686e_fa53_f1b9
        );
        assert_eq!(h64_seed_for_tensor("output.weight"), 0x7777_abcd_1234_5678);

        let seed = h64_seed_for_tensor("blk.0.ffn_up_exps.weight");
        let signs = h64_make_signs(seed, 64);
        let want_signs: [f32; 16] = [
            -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0,
            1.0, 1.0,
        ];
        assert_eq!(&signs[..16], &want_signs);
        let v: Vec<f32> = (0..64).map(|j| j as f32 * 0.125 - 3.0).collect();
        let mut h = vec![0f32; 64];
        fwht64_signed_f32(&v, &signs, &mut h);
        let want_first8 = [
            -1.59375f32,
            -3.78125,
            2.03125,
            1.34375,
            1.40625,
            -1.03125,
            4.03125,
            1.59375,
        ];
        let want_last4 = [-1.59375f32, -2.53125, -1.71875, 4.84375];
        for i in 0..8 {
            assert!((h[i] - want_first8[i]).abs() < 1e-5, "h[{i}]={}", h[i]);
        }
        for i in 0..4 {
            assert!(
                (h[60 + i] - want_last4[i]).abs() < 1e-5,
                "h[{}]={}",
                60 + i,
                h[60 + i]
            );
        }
        // Orthogonality: T^T T = I (H64s(x) dot H64s(y) == x dot y)
        let mut h2 = vec![0f32; 64];
        let v2 = synth(64, 3);
        fwht64_signed_f32(&v2, &signs, &mut h2);
        let d1: f32 = v.iter().zip(v2.iter()).map(|(a, b)| a * b).sum();
        let d2: f32 = h.iter().zip(h2.iter()).map(|(a, b)| a * b).sum();
        assert!((d1 - d2).abs() < 1e-4, "{d1} vs {d2}");
        // f16 variants agree with f32->f16
        let mut hf16 = vec![0u16; 64];
        fwht64_signed_f32_to_f16(&v, &signs, &mut hf16);
        for i in 0..64 {
            assert!((f16_to_f32(hf16[i]) - h[i]).abs() < 0.01);
        }
        let mut h16b = vec![0u16; 64];
        f32_to_f16_slice(&v, &mut h16b);
        fwht64_signed_f16_inplace(&mut h16b, &signs);
        for i in 0..64 {
            assert!((f16_to_f32(h16b[i]) - h[i]).abs() < 0.01, "f16 h[{i}]");
        }
    }
}
