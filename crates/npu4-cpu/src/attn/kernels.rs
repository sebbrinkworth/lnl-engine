//! Fixed-shape attention micro-kernels: head_dim 128, four query heads per KV
//! head tile, INT8 keys/values. Geometry-dependent drivers live in the parent.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use crate::quant::*;
use crate::simd::*;

pub const HEAD_DIM: usize = 128;
/// Query heads evaluated together by every kernel.
pub const TILE_Q: usize = 4;
pub(crate) const ATTN_SCALE: f32 = 1.0 / 11.313708498984761; // 1 / sqrt(128)

pub const TILE_B: usize = 64;
pub const TILE_R: usize = 10;

/// Leaves a group's softmax unfinished: ungated sums relative to the largest
/// score go to `out`, the largest score and the sum of weights here, `stride`
/// apart for consecutive rows.
#[derive(Clone, Copy)]
pub struct Partial {
    pub max: *mut f32,
    pub sum: *mut f32,
    pub stride: usize,
}

impl Partial {
    #[inline]
    unsafe fn leave(self, row: usize, head: usize, max: f32, sum: f32) -> f32 {
        *self.max.add(row * self.stride + head) = max;
        *self.sum.add(row * self.stride + head) = sum;
        1.0
    }
}

#[repr(align(64))]
struct TileVp([i16; TILE_B * HEAD_DIM]);

/// A tile's values, interleaved by [`interleave_v4`].
#[repr(align(64))]
struct TileValues([i8; TILE_B * HEAD_DIM]);

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma,avxvnni,avxvnniint8")]
pub(crate) unsafe fn tile_hs4(a: __m256i, b: __m256i, c: __m256i, d: __m256i) -> __m128i {
    let h = _mm256_hadd_epi32(_mm256_hadd_epi32(a, b), _mm256_hadd_epi32(c, d));
    _mm_add_epi32(
        _mm256_castsi256_si128(h),
        _mm256_extracti128_si256::<1>(h),
    )
}

/// Quantize one 128-wide f32 query head to signed i8; returns amax / 127.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avxvnni,avxvnniint8")]
pub(crate) unsafe fn tile_q8(src: *const f32, dst: *mut i8) -> f32 {
    let sg = _mm256_set1_ps(-0.0);
    let mut m = _mm256_setzero_ps();
    for i in 0..16 {
        m = _mm256_max_ps(m, _mm256_andnot_ps(sg, _mm256_loadu_ps(src.add(i * 8))));
    }
    let mut t = [0f32; 8];
    _mm256_storeu_ps(t.as_mut_ptr(), m);
    let am = t.iter().cloned().fold(0f32, f32::max);
    if am == 0.0 {
        std::ptr::write_bytes(dst, 0, 128);
        return 1.0;
    }
    let iv = _mm256_set1_ps(127.0 / am);
    for i in 0..4 {
        let g = |k: usize| {
            _mm256_cvtps_epi32(_mm256_mul_ps(
                _mm256_loadu_ps(src.add(i * 32 + k * 8)),
                iv,
            ))
        };
        let a = _mm256_packs_epi32(g(0), g(1));
        let b = _mm256_packs_epi32(g(2), g(3));
        let c = _mm256_permutevar8x32_epi32(
            _mm256_packs_epi16(a, b),
            _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7),
        );
        _mm256_storeu_si256(dst.add(i * 32) as *mut __m256i, c);
    }
    am / 127.0
}

/// High-precision dual-i8 query quantization (~14-bit): `q ~= hi*scale_hi +
/// lo*scale_lo`, enabling `dpbssd` QK scores near i16 accuracy.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn tile_q8_dual(
    src: *const f32,
    hi: *mut i8,
    lo: *mut i8,
    scales: &mut [f32; 2],
) {
    let sg = _mm256_set1_ps(-0.0);
    let mut m = _mm256_setzero_ps();
    for i in 0..16 {
        m = _mm256_max_ps(m, _mm256_andnot_ps(sg, _mm256_loadu_ps(src.add(i * 8))));
    }
    let mut t = [0f32; 8];
    _mm256_storeu_ps(t.as_mut_ptr(), m);
    let am = t.iter().cloned().fold(0f32, f32::max);
    if am == 0.0 {
        std::ptr::write_bytes(hi, 0, 128);
        std::ptr::write_bytes(lo, 0, 128);
        scales[0] = 1.0;
        scales[1] = 1.0;
        return;
    }
    let sh = am / 127.0;
    let inv = _mm256_set1_ps(127.0 / am);
    let shv = _mm256_set1_ps(sh);
    let lo_cl = _mm256_set1_epi32(-127);
    let hi_cl = _mm256_set1_epi32(127);
    let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let mut res = [0f32; 128];
    let mut rm = _mm256_setzero_ps();
    for i in 0..4 {
        let b = i * 32;
        let g = |k: usize| {
            let v = _mm256_cvtps_epi32(_mm256_mul_ps(
                _mm256_loadu_ps(src.add(b + k * 8)),
                inv,
            ));
            _mm256_min_epi32(_mm256_max_epi32(v, lo_cl), hi_cl)
        };
        let g0 = g(0);
        let g1 = g(1);
        let g2 = g(2);
        let g3 = g(3);
        let a = _mm256_packs_epi32(g0, g1);
        let bb = _mm256_packs_epi32(g2, g3);
        let c = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(a, bb), perm);
        _mm256_storeu_si256(hi.add(b) as *mut __m256i, c);
        for (k, gg) in [g0, g1, g2, g3].iter().enumerate() {
            let hf = _mm256_cvtepi32_ps(*gg);
            let r = _mm256_fnmadd_ps(hf, shv, _mm256_loadu_ps(src.add(b + k * 8)));
            _mm256_storeu_ps(res.as_mut_ptr().add(b + k * 8), r);
            rm = _mm256_max_ps(rm, _mm256_andnot_ps(sg, r));
        }
    }
    _mm256_storeu_ps(t.as_mut_ptr(), rm);
    let ar = t.iter().cloned().fold(0f32, f32::max);
    scales[0] = sh;
    if ar == 0.0 {
        std::ptr::write_bytes(lo, 0, 128);
        scales[1] = 0.0;
        return;
    }
    let sl = ar / 127.0;
    let invl = _mm256_set1_ps(1.0 / sl);
    for i in 0..4 {
        let b = i * 32;
        let g = |k: usize| {
            let v = _mm256_cvtps_epi32(_mm256_mul_ps(
                _mm256_loadu_ps(res.as_ptr().add(b + k * 8)),
                invl,
            ));
            _mm256_min_epi32(_mm256_max_epi32(v, lo_cl), hi_cl)
        };
        let g0 = g(0);
        let g1 = g(1);
        let g2 = g(2);
        let g3 = g(3);
        let a = _mm256_packs_epi32(g0, g1);
        let bb = _mm256_packs_epi32(g2, g3);
        let c = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(a, bb), perm);
        _mm256_storeu_si256(lo.add(b) as *mut __m256i, c);
    }
    scales[1] = sl;
}

/// Interleave up to four INT8 value rows by bytes for `vpdpbusd`: each vector of
/// `dst` holds 8 channels, with one byte per row in every lane. Missing rows are zero.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn interleave_v4(rows: [Option<*const i8>; 4], dst: *mut i8) {
    for c in 0..4 {
        let row = |i: usize| match rows[i] {
            Some(p) => _mm256_loadu_si256(p.add(c * 32) as *const __m256i),
            None => _mm256_setzero_si256(),
        };
        let (r0, r1, r2, r3) = (row(0), row(1), row(2), row(3));
        let (al, ah) = (_mm256_unpacklo_epi8(r0, r1), _mm256_unpackhi_epi8(r0, r1));
        let (bl, bh) = (_mm256_unpacklo_epi8(r2, r3), _mm256_unpackhi_epi8(r2, r3));
        // Channels 0-3 | 16-19, 4-7 | 20-23, 8-11 | 24-27, 12-15 | 28-31.
        let (x0, x1) = (_mm256_unpacklo_epi16(al, bl), _mm256_unpackhi_epi16(al, bl));
        let (x2, x3) = (_mm256_unpacklo_epi16(ah, bh), _mm256_unpackhi_epi16(ah, bh));
        let d = dst.add(c * 128) as *mut __m256i;
        _mm256_store_si256(d, _mm256_permute2x128_si256::<0x20>(x0, x1));
        _mm256_store_si256(d.add(1), _mm256_permute2x128_si256::<0x20>(x2, x3));
        _mm256_store_si256(d.add(2), _mm256_permute2x128_si256::<0x31>(x0, x1));
        _mm256_store_si256(d.add(3), _mm256_permute2x128_si256::<0x31>(x2, x3));
    }
}

/// [`interleave_v4`] for the first `len` rows of a tile.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn tile_interleave_v(v: *const i8, len: usize, dst: *mut i8) {
    for t in (0..len).step_by(4) {
        interleave_v4(std::array::from_fn(|i| (t + i < len).then(|| v.add((t + i) * HEAD_DIM))), dst.add(t * HEAD_DIM));
    }
}

/// Tiled AVX-VNNI-INT8 attention for a group of up to 10 query rows sharing
/// one KV head (GQA group of 4 query heads/row). Prefix keys come from
/// `k_head/v_head` (indexed `starts[r]..ends[r]` per row); optional tree keys
/// from `t_*` with per-row `t_masks[r]` bits over `t_n` node slots.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma,avxvnni,avxvnniint8")]
pub(crate) unsafe fn vnni_attend_group_avx<const DUAL: bool>(
    k_head: *const i8,
    v_head: *const i8,
    ks_head: *const f32,
    vs_head: *const f32,
    starts: &[usize],
    ends: &[usize],
    has_tree: bool,
    t_k: *const i8,
    t_v: *const i8,
    t_ks: *const f32,
    t_vs: *const f32,
    t_masks: &[u64],
    t_n: usize,
    q_base: *const f32,
    q_row_stride: usize,
    g_base: *const f32,
    g_row_stride: usize,
    out_base: *mut f32,
    out_row_stride: usize,
    partial: Option<Partial>,
) {
    let rows = starts.len();
    assert!(rows > 0 && rows <= TILE_R);
    let mut qb = [0i8; TILE_R * 512];
    let mut qb2 = [0i8; TILE_R * 512];
    let mut qs = [0f32; TILE_R * 4];
    let mut qs2 = [0f32; TILE_R * 4];
    for r in 0..rows {
        let qrow = q_base.add(r * q_row_stride);
        for h in 0..4 {
            if DUAL {
                let mut sc = [0f32; 2];
                tile_q8_dual(
                    qrow.add(h * HEAD_DIM),
                    qb.as_mut_ptr().add((r * 4 + h) * HEAD_DIM),
                    qb2.as_mut_ptr().add((r * 4 + h) * HEAD_DIM),
                    &mut sc,
                );
                qs[r * 4 + h] = sc[0];
                qs2[r * 4 + h] = sc[1];
            } else {
                qs[r * 4 + h] = tile_q8(
                    qrow.add(h * HEAD_DIM),
                    qb.as_mut_ptr().add((r * 4 + h) * HEAD_DIM),
                );
            }
        }
    }
    let mut gates = [0f32; TILE_R * 4];
    for r in 0..rows {
        for h in 0..4 {
            gates[r * 4 + h] = *g_base.add(r * g_row_stride + h);
        }
    }
    let nq = rows * 4;
    let mut acc = vec![0f32; nq * HEAD_DIM];
    let mut mr = vec![f32::NEG_INFINITY; nq];
    let mut lr = vec![0f32; nq];
    let mut vp = TileValues([0i8; TILE_B * HEAD_DIM]);

    // Prefix key blocks.
    let mut lo = usize::MAX;
    let mut hi = 0usize;
    for r in 0..rows {
        if ends[r] > starts[r] {
            lo = lo.min(starts[r]);
            hi = hi.max(ends[r]);
        }
    }
    if lo < hi {
        // Tiles start at multiples of 64, as in `vnni_attend_nodes`.
        let mut k0 = lo & !(TILE_B - 1);
        while k0 < hi {
            let len = (hi - k0).min(TILE_B);
            tile_interleave_v(v_head.add((k0) * HEAD_DIM), len, vp.0.as_mut_ptr());
            for r in 0..rows {
                let s = starts[r].max(k0);
                let e = ends[r].min(k0 + len);
                if e <= s {
                    continue;
                }
                let t0 = s - k0;
                let t1 = e - k0;
                let mut sc = [[-1e30f32; TILE_B]; 4];
                let qp = qb.as_ptr().add(r * 512);
                let qp2 = qb2.as_ptr().add(r * 512);
                let qsv = _mm_mul_ps(
                    _mm_loadu_ps(qs.as_ptr().add(r * 4)),
                    _mm_set1_ps(ATTN_SCALE),
                );
                let qsv2 = _mm_mul_ps(
                    _mm_loadu_ps(qs2.as_ptr().add(r * 4)),
                    _mm_set1_ps(ATTN_SCALE),
                );
                for t in t0..t1 {
                    let kp = k_head.add((k0 + t) * HEAD_DIM);
                    let mut a = [_mm256_setzero_si256(); 4];
                    let mut a2 = [_mm256_setzero_si256(); 4];
                    for c in 0..4 {
                        let kv = _mm256_loadu_si256(kp.add(c * 32) as *const __m256i);
                        for h in 0..4 {
                            a[h] = _mm256_dpbssd_epi32(
                                a[h],
                                kv,
                                _mm256_loadu_si256(
                                    qp.add(h * HEAD_DIM + c * 32) as *const __m256i,
                                ),
                            );
                            if DUAL {
                                a2[h] = _mm256_dpbssd_epi32(
                                    a2[h],
                                    kv,
                                    _mm256_loadu_si256(
                                        qp2.add(h * HEAD_DIM + c * 32) as *const __m256i,
                                    ),
                                );
                            }
                        }
                    }
                    let ksv = _mm_set1_ps(*ks_head.add(k0 + t));
                    let mut f = _mm_mul_ps(
                        _mm_cvtepi32_ps(tile_hs4(a[0], a[1], a[2], a[3])),
                        _mm_mul_ps(qsv, ksv),
                    );
                    if DUAL {
                        let f2 = _mm_mul_ps(
                            _mm_cvtepi32_ps(tile_hs4(a2[0], a2[1], a2[2], a2[3])),
                            _mm_mul_ps(qsv2, ksv),
                        );
                        f = _mm_add_ps(f, f2);
                    }
                    let mut o = [0f32; 4];
                    _mm_storeu_ps(o.as_mut_ptr(), f);
                    for h in 0..4 {
                        sc[h][t] = o[h];
                    }
                }
                tile_acc_row(
                    &sc,
                    t0,
                    t1,
                    0,
                    false,
                    len,
                    vp.0.as_ptr(),
                    vs_head.add(k0),
                    acc.as_mut_ptr().add(r * 4 * HEAD_DIM),
                    mr.as_mut_ptr().add(r * 4),
                    lr.as_mut_ptr().add(r * 4),
                );
            }
            k0 += TILE_B;
        }
    }

    // Optional tree ancestor block (<= 64 nodes, all in one block).
    if has_tree && t_n > 0 && t_n <= TILE_B {
        let any = t_masks[..rows].iter().any(|&m| m != 0);
        if any {
            tile_interleave_v(t_v, t_n, vp.0.as_mut_ptr());
            for r in 0..rows {
                let mask = t_masks[r] & if t_n == 64 { !0 } else { (1u64 << t_n) - 1 };
                if mask == 0 {
                    continue;
                }
                let mut sc = [[-1e30f32; TILE_B]; 4];
                let qp = qb.as_ptr().add(r * 512);
                let qp2 = qb2.as_ptr().add(r * 512);
                let qsv = _mm_mul_ps(
                    _mm_loadu_ps(qs.as_ptr().add(r * 4)),
                    _mm_set1_ps(ATTN_SCALE),
                );
                let qsv2 = _mm_mul_ps(
                    _mm_loadu_ps(qs2.as_ptr().add(r * 4)),
                    _mm_set1_ps(ATTN_SCALE),
                );
                let mut bits = mask;
                while bits != 0 {
                    let t = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let kp = t_k.add(t * HEAD_DIM);
                    let mut a = [_mm256_setzero_si256(); 4];
                    let mut a2 = [_mm256_setzero_si256(); 4];
                    for c in 0..4 {
                        let kv = _mm256_loadu_si256(kp.add(c * 32) as *const __m256i);
                        for h in 0..4 {
                            a[h] = _mm256_dpbssd_epi32(
                                a[h],
                                kv,
                                _mm256_loadu_si256(
                                    qp.add(h * HEAD_DIM + c * 32) as *const __m256i,
                                ),
                            );
                            if DUAL {
                                a2[h] = _mm256_dpbssd_epi32(
                                    a2[h],
                                    kv,
                                    _mm256_loadu_si256(
                                        qp2.add(h * HEAD_DIM + c * 32) as *const __m256i,
                                    ),
                                );
                            }
                        }
                    }
                    let ksv = _mm_set1_ps(*t_ks.add(t));
                    let mut f = _mm_mul_ps(
                        _mm_cvtepi32_ps(tile_hs4(a[0], a[1], a[2], a[3])),
                        _mm_mul_ps(qsv, ksv),
                    );
                    if DUAL {
                        let f2 = _mm_mul_ps(
                            _mm_cvtepi32_ps(tile_hs4(a2[0], a2[1], a2[2], a2[3])),
                            _mm_mul_ps(qsv2, ksv),
                        );
                        f = _mm_add_ps(f, f2);
                    }
                    let mut o = [0f32; 4];
                    _mm_storeu_ps(o.as_mut_ptr(), f);
                    for h in 0..4 {
                        sc[h][t] = o[h];
                    }
                }
                tile_acc_row(
                    &sc,
                    0,
                    t_n,
                    mask,
                    true,
                    t_n,
                    vp.0.as_ptr(),
                    t_vs,
                    acc.as_mut_ptr().add(r * 4 * HEAD_DIM),
                    mr.as_mut_ptr().add(r * 4),
                    lr.as_mut_ptr().add(r * 4),
                );
            }
        }
    }

    for r in 0..rows {
        for h in 0..4 {
            let i = r * 4 + h;
            let g = match partial {
                Some(p) => p.leave(r, h, mr[i], lr[i]),
                None => gates[i] / lr[i].max(1e-30),
            };
            let gv = _mm256_set1_ps(g);
            let ap = acc.as_ptr().add(i * HEAD_DIM);
            let dst = out_base.add(r * out_row_stride + h * HEAD_DIM);
            for c in 0..16 {
                _mm256_storeu_ps(
                    dst.add(c * 8),
                    _mm256_mul_ps(_mm256_loadu_ps(ap.add(c * 8)), gv),
                );
            }
        }
    }
}

/// Quantize 128 f32 values to i16 with a capped range (avoids i32 dot
/// overflow while giving ~3000-level precision for DFlash2 Q/K).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn tile_q16_cap(src: *const f32, dst: *mut i16, cap: f32) -> f32 {
    let mut am = 0f32;
    let mut i = 0usize;
    while i < 128 {
        let v = _mm256_loadu_ps(src.add(i));
        let a = _mm256_andnot_ps(_mm256_set1_ps(-0.0), v);
        let mut z = [0f32; 8];
        _mm256_storeu_ps(z.as_mut_ptr(), a);
        am = am.max(z.iter().cloned().fold(0f32, f32::max));
        i += 8;
    }
    if am == 0.0 {
        std::ptr::write_bytes(dst, 0, 128);
        return 1.0;
    }
    let scale = am / cap;
    let inv = _mm256_set1_ps(1.0 / scale);
    let hi = _mm256_set1_ps(cap);
    let lo = _mm256_set1_ps(-cap);
    let mut j = 0usize;
    while j < 128 {
        let v = _mm256_loadu_ps(src.add(j));
        let s = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v, inv), lo), hi);
        let q = _mm256_cvtps_epi32(s);
        let p = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(
            q,
            _mm256_setzero_si256(),
        ));
        _mm_storeu_si128(dst.add(j) as *mut __m128i, _mm256_castsi256_si128(p));
        j += 8;
    }
    scale
}

/// Fused tiled exact-f32 DFlash2 block attention task for one (row, KV head):
/// 4 query heads share K/V loads while preserving the exact arithmetic order
/// of the scalar-fallback `dot_f32`/`axpy_f32` reference (bit-identical).
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn df2_attend_f32_task(
    q_base: *const f32,
    k_block: *const f32,
    v_block: *const f32,
    ctx_k: *const f32,
    ctx_v: *const f32,
    n_ctx: usize,
    n_keys: usize,
    kh: usize,
    scores: *mut f32,
    out_base: *mut f32,
) {
    // Score pass: 4 query heads share each K load.
    for t in 0..n_keys {
        let kp = if t < n_ctx {
            ctx_k.add(t * 512 + kh * HEAD_DIM)
        } else {
            k_block.add((t - n_ctx) * 512 + kh * HEAD_DIM)
        };
        let mut acc = [_mm256_setzero_ps(); 4];
        let mut i = 0usize;
        while i < HEAD_DIM {
            let kv = _mm256_loadu_ps(kp.add(i));
            for h in 0..4 {
                acc[h] = _mm256_fmadd_ps(_mm256_loadu_ps(q_base.add(h * HEAD_DIM + i)), kv, acc[h]);
            }
            i += 8;
        }
        for h in 0..4 {
            *scores.add(h * n_keys + t) = hsum256_ps(acc[h]) * ATTN_SCALE;
        }
    }
    let mut mx = [f32::NEG_INFINITY; 4];
    for h in 0..4 {
        for t in 0..n_keys {
            let s = *scores.add(h * n_keys + t);
            if s > mx[h] {
                mx[h] = s;
            }
        }
    }
    let mut dst = [[0f32; HEAD_DIM]; 4];
    let mut sums = [0f32; 4];
    for t in 0..n_keys {
        let vp = if t < n_ctx {
            ctx_v.add(t * 512 + kh * HEAD_DIM)
        } else {
            v_block.add((t - n_ctx) * 512 + kh * HEAD_DIM)
        };
        let mut w = [0f32; 4];
        for h in 0..4 {
            let e = (*scores.add(h * n_keys + t) - mx[h]).exp();
            w[h] = e;
            sums[h] += e;
        }
        let mut i = 0usize;
        while i < HEAD_DIM {
            let vv = _mm256_loadu_ps(vp.add(i));
            for h in 0..4 {
                let cur = _mm256_loadu_ps(dst[h].as_ptr().add(i));
                let nv = _mm256_fmadd_ps(vv, _mm256_set1_ps(w[h]), cur);
                _mm256_storeu_ps(dst[h].as_mut_ptr().add(i), nv);
            }
            i += 8;
        }
    }
    for h in 0..4 {
        let inv = if sums[h] > 0.0 { 1.0 / sums[h] } else { 0.0 };
        let iv = _mm256_set1_ps(inv);
        let d = out_base.add(h * HEAD_DIM);
        for i in (0..HEAD_DIM).step_by(8) {
            _mm256_storeu_ps(d.add(i), _mm256_mul_ps(_mm256_loadu_ps(dst[h].as_ptr().add(i)), iv));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma,avxvnni,avxvnniint8")]
pub(crate) unsafe fn tile_widen_v_i16(v: *const i16, len: usize, vp: *mut i16) {
    for p in 0..len.div_ceil(2) {
        let a = v.add((2 * p) * HEAD_DIM);
        let odd = 2 * p + 1 < len;
        let b = if odd { a.add(HEAD_DIM) } else { a };
        for c in 0..8 {
            let av = _mm256_loadu_si256(a.add(c * 16) as *const __m256i);
            let bv = if odd {
                _mm256_loadu_si256(b.add(c * 16) as *const __m256i)
            } else {
                _mm256_setzero_si256()
            };
            let ul = _mm256_unpacklo_epi16(av, bv);
            let uh = _mm256_unpackhi_epi16(av, bv);
            let lo = _mm256_permute2x128_si256::<0x20>(ul, uh);
            let hi = _mm256_permute2x128_si256::<0x31>(ul, uh);
            let d = vp.add(p * 256 + c * 32);
            _mm256_store_si256(d as *mut __m256i, lo);
            _mm256_store_si256(d.add(16) as *mut __m256i, hi);
        }
    }
}

/// The running softmax of a row over one tile: rescale what it has if a score
/// exceeds the largest so far, and return each key's weight times its value scale.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma,avxvnni,avxvnniint8")]
unsafe fn tile_weights(
    sc: &[[f32; TILE_B]; 4],
    t0: usize,
    t1: usize,
    bits_mask: u64,
    use_bits: bool,
    len: usize,
    vs: *const f32,
    acc: *mut f32,
    mr: *mut f32,
    lr: *mut f32,
) -> [[f32; TILE_B]; 4] {
    let nvec = len.div_ceil(8);
    let kl = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let mut weights = [[0f32; TILE_B]; 4];
    for h in 0..4 {
        let mut bm = _mm256_set1_ps(-1e30);
        let sp = sc[h].as_ptr();
        for c in 0..nvec {
            bm = _mm256_max_ps(bm, _mm256_loadu_ps(sp.add(c * 8)));
        }
        let mut z = [0f32; 8];
        _mm256_storeu_ps(z.as_mut_ptr(), bm);
        let bmax = z.iter().cloned().fold(-1e30f32, f32::max);
        let old = *mr.add(h);
        if bmax > old {
            let alpha = if old == f32::NEG_INFINITY {
                0.0
            } else {
                (old - bmax).exp()
            };
            let av = _mm256_set1_ps(alpha);
            let ap = acc.add(h * HEAD_DIM);
            for c in 0..16 {
                _mm256_storeu_ps(
                    ap.add(c * 8),
                    _mm256_mul_ps(_mm256_loadu_ps(ap.add(c * 8)), av),
                );
            }
            *lr.add(h) *= alpha;
            *mr.add(h) = bmax;
        }
        let mut sw = _mm256_setzero_ps();
        let ng = _mm256_set1_ps(-*mr.add(h));
        for c in 0..nvec {
            let ix = _mm256_add_epi32(kl, _mm256_set1_epi32((c * 8) as i32));
            let ms = if use_bits {
                let bits = (bits_mask >> (c * 8)) & 0xff;
                let mut lanes = [0i32; 8];
                for l in 0..8 {
                    lanes[l] = -(((bits >> l) & 1) as i32);
                }
                _mm256_loadu_si256(lanes.as_ptr() as *const __m256i)
            } else {
                _mm256_and_si256(
                    _mm256_cmpgt_epi32(ix, _mm256_set1_epi32(t0 as i32 - 1)),
                    _mm256_cmpgt_epi32(_mm256_set1_epi32(t1 as i32), ix),
                )
            };
            let e = _mm256_and_ps(
                exp8_avx(_mm256_add_ps(_mm256_loadu_ps(sp.add(c * 8)), ng)),
                _mm256_castsi256_ps(ms),
            );
            sw = _mm256_add_ps(sw, e);
            let vv = _mm256_mul_ps(e, _mm256_maskload_ps(vs.add(c * 8), ms));
            _mm256_storeu_ps(weights[h].as_mut_ptr().add(c * 8), vv);
        }
        _mm256_storeu_ps(z.as_mut_ptr(), sw);
        *lr.add(h) += z.iter().sum::<f32>();
    }
    weights
}

/// Accumulate a tile of INT8 values from [`interleave_v4`], with 8-bit weights
/// that share a scale per 16 keys. Keys `t0..t1` count, or those in `bits_mask`.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma,avxvnni,avxvnniint8")]
unsafe fn tile_acc_row(
    sc: &[[f32; TILE_B]; 4],
    t0: usize,
    t1: usize,
    bits_mask: u64,
    use_bits: bool,
    len: usize,
    values: *const i8,
    vs: *const f32,
    acc: *mut f32,
    mr: *mut f32,
    lr: *mut f32,
) {
    let weights = tile_weights(sc, t0, t1, bits_mask, use_bits, len, vs, acc, mr, lr);
    let order = _mm256_setr_epi32(0, 4, 1, 5, 0, 0, 0, 0);
    for block in 0..len.div_ceil(16) {
        // Four keys to a word, for each head.
        let mut words = [[0i32; 4]; 4];
        let mut scale = [_mm256_setzero_ps(); 4];
        let mut any = false;
        for h in 0..4 {
            let w = weights[h].as_ptr().add(block * 16);
            let (a, b) = (_mm256_loadu_ps(w), _mm256_loadu_ps(w.add(8)));
            let m = _mm256_max_ps(a, b);
            let m = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps::<1>(m));
            let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
            let max = _mm_cvtss_f32(_mm_max_ss(m, _mm_movehdup_ps(m)));
            // Smaller ones have no finite inverse, and add nothing.
            if max < 1e-30 {
                continue;
            }
            any = true;
            let inv = _mm256_set1_ps(255.0 / max);
            let (a, b) = (_mm256_cvtps_epi32(_mm256_mul_ps(a, inv)), _mm256_cvtps_epi32(_mm256_mul_ps(b, inv)));
            // By lane: words a0-3 b0-3 | a4-7 b4-7, then dwords a0-3 b0-3 .. | a4-7 b4-7 ..
            let ab = _mm256_packs_epi32(a, b);
            let bytes = _mm256_permutevar8x32_epi32(_mm256_packus_epi16(ab, ab), order);
            let bytes = _mm256_castsi256_si128(bytes);
            _mm_storeu_si128(words[h].as_mut_ptr() as *mut __m128i, bytes);
            scale[h] = _mm256_set1_ps(max / 255.0);
        }
        if !any {
            continue;
        }
        let v = values.add(block * 16 * HEAD_DIM) as *const __m256i;
        // Two vectors of channels at a time: 8 independent chains hide the latency.
        for c in (0..16).step_by(2) {
            let mut a = [[_mm256_setzero_si256(); 4]; 2];
            for g in 0..4 {
                let (v0, v1) = (_mm256_load_si256(v.add(g * 16 + c)), _mm256_load_si256(v.add(g * 16 + c + 1)));
                for h in 0..4 {
                    let w = _mm256_set1_epi32(words[h][g]);
                    a[0][h] = _mm256_dpbusd_avx_epi32(a[0][h], w, v0);
                    a[1][h] = _mm256_dpbusd_avx_epi32(a[1][h], w, v1);
                }
            }
            for h in 0..4 {
                for i in 0..2 {
                    let o = acc.add(h * HEAD_DIM + (c + i) * 8);
                    _mm256_storeu_ps(o, _mm256_fmadd_ps(_mm256_cvtepi32_ps(a[i][h]), scale[h], _mm256_loadu_ps(o)));
                }
            }
        }
    }
}

/// Accumulate a tile of pair-interleaved i16 values, with 15-bit weights that
/// share one scale.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma,avxvnni,avxvnniint8")]
unsafe fn tile_acc_row_i16(
    sc: &[[f32; TILE_B]; 4],
    len: usize,
    vp: *const i16,
    vs: *const f32,
    acc: *mut f32,
    mr: *mut f32,
    lr: *mut f32,
) {
    let weights = tile_weights(sc, 0, len, 0, false, len, vs, acc, mr, lr);
    let (p0, p1) = (0, len.div_ceil(2));
    let mut wq = [[0i16; TILE_B]; 4];
    let mut cs_arr = [0f32; 4];
    for h in 0..4 {
        let cf = &weights[h];
        let cmax = cf.iter().cloned().fold(0f32, f32::max);
        if cmax == 0.0 {
            continue;
        }
        let iv = _mm256_set1_ps(32767.0 / cmax);
        let nwords = len.div_ceil(16);
        for c in 0..nwords {
            let a = _mm256_cvtps_epi32(_mm256_mul_ps(
                _mm256_loadu_ps(cf.as_ptr().add(c * 16)),
                iv,
            ));
            let b = _mm256_cvtps_epi32(_mm256_mul_ps(
                _mm256_loadu_ps(cf.as_ptr().add(c * 16 + 8)),
                iv,
            ));
            _mm256_storeu_si256(
                wq[h].as_mut_ptr().add(c * 16) as *mut __m256i,
                _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(a, b)),
            );
        }
        cs_arr[h] = cmax / 32767.0;
    }
    for hf in 0..2 {
        // Process two 16-lane V columns simultaneously (8 independent dpwssd
        // chains: 4 query heads x 2 V columns) to hide VNNI latency while
        // keeping every output column bit-identical.
        for c in (0..8).step_by(2) {
            let mut a = [[_mm256_setzero_si256(); 4]; 2];
            let base0 = hf * 128 + c * 16;
            let base1 = base0 + 16;
            for p in p0..p1 {
                let vp0 = _mm256_load_si256(
                    vp.add(p * 256 + base0) as *const __m256i
                );
                let vp1 = _mm256_load_si256(
                    vp.add(p * 256 + base1) as *const __m256i
                );
                for h in 0..4 {
                    if cs_arr[h] == 0.0 {
                        continue;
                    }
                    let wp = _mm256_set1_epi32(
                        (wq[h].as_ptr().add(2 * p) as *const i32).read_unaligned(),
                    );
                    a[0][h] = _mm256_dpwssd_avx_epi32(a[0][h], wp, vp0);
                    a[1][h] = _mm256_dpwssd_avx_epi32(a[1][h], wp, vp1);
                }
            }
            for h in 0..4 {
                if cs_arr[h] == 0.0 {
                    continue;
                }
                let csv = _mm256_set1_ps(cs_arr[h]);
                let o0 = acc.add(h * HEAD_DIM + hf * 64 + c * 8);
                let o1 = acc.add(h * HEAD_DIM + hf * 64 + (c + 1) * 8);
                _mm256_storeu_ps(
                    o0,
                    _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(a[0][h]),
                        csv,
                        _mm256_loadu_ps(o0),
                    ),
                );
                _mm256_storeu_ps(
                    o1,
                    _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(a[1][h]),
                        csv,
                        _mm256_loadu_ps(o1),
                    ),
                );
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma,avxvnni,avxvnniint8")]
pub(crate) unsafe fn tiled_df2_group_avx(
    k16: *const i16,
    ks: *const f32,
    v16: *const i16,
    vs: *const f32,
    n_keys: usize,
    q_base: *const f32,
    q_row_stride: usize,
    out_base: *mut f32,
    out_row_stride: usize,
    rows: usize,
) {
    const CAP: f32 = 3000.0;
    let mut qb = [0i16; TILE_R * 4 * HEAD_DIM];
    let mut qs = [0f32; TILE_R * 4];
    for r in 0..rows {
        let qrow = q_base.add(r * q_row_stride);
        for h in 0..4 {
            qs[r * 4 + h] = tile_q16_cap(
                qrow.add(h * HEAD_DIM),
                qb.as_mut_ptr().add((r * 4 + h) * HEAD_DIM),
                CAP,
            );
        }
    }
    let nq = rows * 4;
    let mut acc = vec![0f32; nq * HEAD_DIM];
    let mut mr = vec![f32::NEG_INFINITY; nq];
    let mut lr = vec![0f32; nq];
    let mut vp = TileVp([0i16; TILE_B * HEAD_DIM]);
    let mut k0 = 0usize;
    while k0 < n_keys {
        let len = (n_keys - k0).min(TILE_B);
        tile_widen_v_i16(v16.add(k0 * HEAD_DIM), len, vp.0.as_mut_ptr());
        for r in 0..rows {
            let mut sc = [[-1e30f32; TILE_B]; 4];
            for t in 0..len {
                let kp = k16.add((k0 + t) * HEAD_DIM);
                for h in 0..4 {
                    let qp = qb.as_ptr().add((r * 4 + h) * HEAD_DIM);
                    let mut a0 = _mm256_setzero_si256();
                    for c in 0..8 {
                        let kv = _mm256_loadu_si256(kp.add(c * 16) as *const __m256i);
                        let qv = _mm256_loadu_si256(qp.add(c * 16) as *const __m256i);
                        a0 = _mm256_dpwssd_avx_epi32(a0, qv, kv);
                    }
                    let dot = hsum_epi32_256(a0) as f32;
                    sc[h][t] = dot * qs[r * 4 + h] * *ks.add(k0 + t) * ATTN_SCALE;
                }
            }
            tile_acc_row_i16(
                &sc,
                len,
                vp.0.as_ptr(),
                vs.add(k0),
                acc.as_mut_ptr().add(r * 4 * HEAD_DIM),
                mr.as_mut_ptr().add(r * 4),
                lr.as_mut_ptr().add(r * 4),
            );
        }
        k0 += TILE_B;
    }
    for r in 0..rows {
        for h in 0..4 {
            let i = r * 4 + h;
            let g = 1.0 / lr[i].max(1e-30);
            let gv = _mm256_set1_ps(g);
            let ap = acc.as_ptr().add(i * HEAD_DIM);
            let dst = out_base.add(r * out_row_stride + h * HEAD_DIM);
            for c in 0..16 {
                _mm256_storeu_ps(
                    dst.add(c * 8),
                    _mm256_mul_ps(_mm256_loadu_ps(ap.add(c * 8)), gv),
                );
            }
        }
    }
}

pub unsafe fn tiled_df2_group(
    k16: *const i16,
    ks: *const f32,
    v16: *const i16,
    vs: *const f32,
    n_keys: usize,
    q_base: *const f32,
    q_row_stride: usize,
    out_base: *mut f32,
    out_row_stride: usize,
    rows: usize,
) {
    #[cfg(target_arch = "x86_64")]
    tiled_df2_group_avx(
        k16,
        ks,
        v16,
        vs,
        n_keys,
        q_base,
        q_row_stride,
        out_base,
        out_row_stride,
        rows,
    );
}

pub unsafe fn tiled_df2_quant_k16(src: *const f32, dst: *mut i16) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        tile_q16_cap(src, dst, 3000.0)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let s = std::slice::from_raw_parts(src, 128);
        let d = std::slice::from_raw_parts_mut(dst, 128);
        let mut am = 0f32;
        for &v in s {
            am = am.max(v.abs());
        }
        if am == 0.0 {
            d.fill(0);
            return 1.0;
        }
        let sc = am / 3000.0;
        for i in 0..128 {
            d[i] = (s[i] / sc).round().clamp(-3000.0, 3000.0) as i16;
        }
        sc
    }
}

pub unsafe fn tiled_df2_quant_v16(src: *const f32, dst: *mut i16) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        tile_q16_cap(src, dst, 500.0)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let s = std::slice::from_raw_parts(src, 128);
        let d = std::slice::from_raw_parts_mut(dst, 128);
        let mut am = 0f32;
        for &v in s {
            am = am.max(v.abs());
        }
        if am == 0.0 {
            d.fill(0);
            return 1.0;
        }
        let sc = am / 500.0;
        for i in 0..128 {
            d[i] = (s[i] / sc).round().clamp(-500.0, 500.0) as i16;
        }
        sc
    }
}

/// Committed keys and values of one KV head: position `p` lies in slot
/// `p & mask`, so that `usize::MAX` stands for a cache without wrap-around.
#[derive(Clone, Copy)]
pub(crate) struct HeadKeys {
    pub k: *const i8,
    pub v: *const i8,
    pub ks: *const f32,
    pub vs: *const f32,
    pub mask: usize,
}

/// One key and value row with their scales.
#[derive(Clone, Copy)]
struct Key {
    k: *const i8,
    v: *const i8,
    ks: f32,
    vs: f32,
}

impl HeadKeys {
    #[inline]
    unsafe fn at(&self, slot: usize) -> Key {
        let i = slot & self.mask;
        Key { k: self.k.add(i * HEAD_DIM), v: self.v.add(i * HEAD_DIM), ks: *self.ks.add(i), vs: *self.vs.add(i) }
    }
}

/// Scores of one key for the four queries of a row, quantized in one term or,
/// with `DUAL`, in two.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma,avxvnni,avxvnniint8")]
unsafe fn score_key<const DUAL: bool>(k: *const i8, ks: f32, q: [*const i8; 2], qs: [__m128; 2]) -> __m128 {
    let mut a = [[_mm256_setzero_si256(); 4]; 2];
    for c in 0..4 {
        let kv = _mm256_loadu_si256(k.add(c * 32) as *const __m256i);
        for h in 0..4 {
            let at = h * HEAD_DIM + c * 32;
            a[0][h] = _mm256_dpbssd_epi32(a[0][h], kv, _mm256_loadu_si256(q[0].add(at) as *const __m256i));
            if DUAL {
                a[1][h] = _mm256_dpbssd_epi32(a[1][h], kv, _mm256_loadu_si256(q[1].add(at) as *const __m256i));
            }
        }
    }
    let ks = _mm_set1_ps(ks);
    let term = |a: &[__m256i; 4], qs: __m128| _mm_mul_ps(_mm_cvtepi32_ps(tile_hs4(a[0], a[1], a[2], a[3])), _mm_mul_ps(qs, ks));
    let first = term(&a[0], qs[0]);
    if DUAL {
        _mm_add_ps(first, term(&a[1], qs[1]))
    } else {
        first
    }
}

/// Attention of up to `TILE_R` rows over the committed positions `lows[r]..base`
/// and then the tree nodes in `anc[r]`, by depth. Without nodes, a row is one of
/// plain decoding.
///
/// Keys are taken in tiles of 64 positions that start at multiples of 64,
/// wherever a row's window starts. So a row's result depends on its own keys
/// only, bit for bit: not on the other rows, nor on whether its last keys are
/// tree nodes or already in the cache. Rows share the interleaved values.
///
/// # Safety
/// AVX-VNNI-INT8; live pointers for all rows and keys; `lows[r] <= base`.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma,avxvnni,avxvnniint8")]
pub(crate) unsafe fn vnni_attend_nodes(
    cache: HeadKeys,
    lows: &[usize],
    base: usize,
    nodes: HeadKeys,
    depth: &[i32],
    anc: &[u64],
    q_base: *const f32,
    q_row_stride: usize,
    g_base: *const f32,
    g_row_stride: usize,
    out_base: *mut f32,
    out_row_stride: usize,
    partial: Option<Partial>,
) {
    let rows = anc.len();
    assert!(rows > 0 && rows <= TILE_R && lows.len() == rows);
    let mut q8 = [[0i8; TILE_R * 512]; 2];
    let mut qs = [[_mm_setzero_ps(); TILE_R]; 2];
    let mut order = [[0u8; TILE_B]; TILE_R];
    let mut extra = [0usize; TILE_R];
    let mut dual = [false; TILE_R];
    for r in 0..rows {
        // Ancestors in the order of their positions.
        let mut bits = anc[r];
        while bits != 0 {
            let node = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let mut j = extra[r];
            while j > 0 && depth[order[r][j - 1] as usize] > depth[node] {
                order[r][j] = order[r][j - 1];
                j -= 1;
            }
            order[r][j] = node as u8;
            extra[r] += 1;
        }
        // The rule of `vnni_attend_group` for a row on its own.
        dual[r] = base - lows[r] + extra[r] <= 512 && partial.is_none();
        let mut scales = [[0f32; 4]; 2];
        for h in 0..4 {
            let (src, at) = (q_base.add(r * q_row_stride + h * HEAD_DIM), (r * 4 + h) * HEAD_DIM);
            if dual[r] {
                let mut s = [0f32; 2];
                let [hi, lo] = &mut q8;
                tile_q8_dual(src, hi.as_mut_ptr().add(at), lo.as_mut_ptr().add(at), &mut s);
                (scales[0][h], scales[1][h]) = (s[0], s[1]);
            } else {
                scales[0][h] = tile_q8(src, q8[0].as_mut_ptr().add(at));
            }
        }
        for term in 0..2 {
            qs[term][r] = _mm_mul_ps(_mm_loadu_ps(scales[term].as_ptr()), _mm_set1_ps(ATTN_SCALE));
        }
    }
    let mut acc = [0f32; TILE_R * 4 * HEAD_DIM];
    let mut max = [f32::NEG_INFINITY; TILE_R * 4];
    let mut sum = [0f32; TILE_R * 4];
    let mut values = std::mem::MaybeUninit::<TileValues>::uninit();
    let values = values.as_mut_ptr() as *mut i8;

    let low = lows.iter().copied().min().unwrap_or(base);
    let high = base + extra[..rows].iter().copied().max().unwrap_or(0);
    let mut start = low & !(TILE_B - 1);
    while start < high {
        let committed = base.clamp(start, start + TILE_B);
        // Values of the committed positions, four at a time, for all rows.
        for t in ((low.max(start) & !3)..committed).step_by(4) {
            let four = std::array::from_fn(|i| (t + i < committed).then(|| cache.at(t + i).v));
            interleave_v4(four, values.add((t - start) * HEAD_DIM));
        }
        for r in 0..rows {
            let first = lows[r].max(start);
            let end = (base + extra[r]).min(start + TILE_B);
            if first >= end {
                continue;
            }
            let key = |p: usize| if p < base { cache.at(p) } else { nodes.at(order[r][p - base] as usize) };
            // The groups with tree nodes are this row's own.
            for t in ((committed.max(first) & !3)..end).step_by(4) {
                let four = std::array::from_fn(|i| (t + i < end).then(|| key(t + i).v));
                interleave_v4(four, values.add((t - start) * HEAD_DIM));
            }
            let mut scores = [[-1e30f32; TILE_B]; 4];
            let mut vs = [0f32; TILE_B];
            let q = [q8[0].as_ptr().add(r * 512), q8[1].as_ptr().add(r * 512)];
            let qs = [qs[0][r], qs[1][r]];
            for p in first..end {
                let key = key(p);
                let s = if dual[r] { score_key::<true>(key.k, key.ks, q, qs) } else { score_key::<false>(key.k, key.ks, q, qs) };
                let mut one = [0f32; 4];
                _mm_storeu_ps(one.as_mut_ptr(), s);
                for h in 0..4 {
                    scores[h][p - start] = one[h];
                }
                vs[p - start] = key.vs;
            }
            tile_acc_row(
                &scores,
                first - start,
                end - start,
                0,
                false,
                end - start,
                values,
                vs.as_ptr(),
                acc.as_mut_ptr().add(r * 4 * HEAD_DIM),
                max.as_mut_ptr().add(r * 4),
                sum.as_mut_ptr().add(r * 4),
            );
        }
        start += TILE_B;
    }
    for r in 0..rows {
        for h in 0..4 {
            let i = r * 4 + h;
            let g = match partial {
                Some(p) => p.leave(r, h, max[i], sum[i]),
                None => *g_base.add(r * g_row_stride + h) / sum[i].max(1e-30),
            };
            let (g, from) = (_mm256_set1_ps(g), acc.as_ptr().add(i * HEAD_DIM));
            let to = out_base.add(r * out_row_stride + h * HEAD_DIM);
            for c in 0..16 {
                _mm256_storeu_ps(to.add(c * 8), _mm256_mul_ps(_mm256_loadu_ps(from.add(c * 8)), g));
            }
        }
    }
}

pub unsafe fn vnni_attend_group(
    k_head: *const i8,
    v_head: *const i8,
    ks_head: *const f32,
    vs_head: *const f32,
    starts: &[usize],
    ends: &[usize],
    has_tree: bool,
    t_k: *const i8,
    t_v: *const i8,
    t_ks: *const f32,
    t_vs: *const f32,
    t_masks: &[u64],
    t_n: usize,
    q_base: *const f32,
    q_row_stride: usize,
    g_base: *const f32,
    g_row_stride: usize,
    out_base: *mut f32,
    out_row_stride: usize,
    partial: Option<Partial>,
) {
    #[cfg(target_arch = "x86_64")]
    {
        let mut max_keys = 0usize;
        for r in 0..starts.len() {
            let mut nk = ends[r].saturating_sub(starts[r]);
            if has_tree {
                let m = t_masks[r] & if t_n == 64 { !0 } else { (1u64 << t_n.min(64)) - 1 };
                nk += m.count_ones() as usize;
            }
            max_keys = max_keys.max(nk);
        }
        if starts.len() == 1 && max_keys <= 512 && partial.is_none() {
            vnni_attend_group_avx::<true>(
                k_head, v_head, ks_head, vs_head, starts, ends, has_tree, t_k, t_v, t_ks,
                t_vs, t_masks, t_n, q_base, q_row_stride, g_base, g_row_stride, out_base,
                out_row_stride, partial,
            );
        } else {
            vnni_attend_group_avx::<false>(
                k_head, v_head, ks_head, vs_head, starts, ends, has_tree, t_k, t_v, t_ks,
                t_vs, t_masks, t_n, q_base, q_row_stride, g_base, g_row_stride, out_base,
                out_row_stride, partial,
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn attend4_avx(
    k_base: *const i8,
    v_base: *const i8,
    k_sc: *const f32,
    v_sc: *const f32,
    n_keys: usize,
    q16: *const i16,
    q_scale: *const f32,
    gate4: *const f32,
    out: *mut f32,
) {
    const BLOCK: usize = 32;
    let mut acc = [[0f32; HEAD_DIM]; 4];
    let mut m_run = [f32::NEG_INFINITY; 4];
    let mut l_run = [0f32; 4];
    let mut scores = [[0f32; BLOCK]; 4];
    let mut coeff = [[0f32; BLOCK]; 4];
    let mut vblk = [0f32; BLOCK * HEAD_DIM];
    let mut k0 = 0usize;
    while k0 < n_keys {
        let len = (n_keys - k0).min(BLOCK);
        for t in 0..len {
            let kptr = k_base.add((k0 + t) * HEAD_DIM);
            let ksc = *k_sc.add(k0 + t);
            let mut a0 = _mm256_setzero_si256();
            let mut a1 = _mm256_setzero_si256();
            let mut a2 = _mm256_setzero_si256();
            let mut a3 = _mm256_setzero_si256();
            for c in 0..8 {
                let kb = _mm_loadu_si128(kptr.add(c * 16) as *const __m128i);
                let k16 = _mm256_cvtepi8_epi16(kb);
                let q0 = _mm256_loadu_si256(q16.add(c * 16) as *const __m256i);
                let q1 = _mm256_loadu_si256(q16.add(HEAD_DIM + c * 16) as *const __m256i);
                let q2 = _mm256_loadu_si256(q16.add(2 * HEAD_DIM + c * 16) as *const __m256i);
                let q3 = _mm256_loadu_si256(q16.add(3 * HEAD_DIM + c * 16) as *const __m256i);
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(q0, k16));
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(q1, k16));
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(q2, k16));
                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(q3, k16));
            }
            let sc = ksc * ATTN_SCALE;
            scores[0][t] = hsum_epi32_256(a0) as f32 * (*q_scale.add(0) * sc);
            scores[1][t] = hsum_epi32_256(a1) as f32 * (*q_scale.add(1) * sc);
            scores[2][t] = hsum_epi32_256(a2) as f32 * (*q_scale.add(2) * sc);
            scores[3][t] = hsum_epi32_256(a3) as f32 * (*q_scale.add(3) * sc);
        }
        for h in 0..4 {
            let mut bmax = f32::NEG_INFINITY;
            for t in 0..len {
                if scores[h][t] > bmax {
                    bmax = scores[h][t];
                }
            }
            let old = m_run[h];
            let new = if bmax > old { bmax } else { old };
            if new > old {
                let alpha = if old == f32::NEG_INFINITY {
                    0.0
                } else {
                    (old - new).exp()
                };
                let av = _mm256_set1_ps(alpha);
                for c in 0..16 {
                    let p = acc[h].as_mut_ptr().add(c * 8);
                    _mm256_storeu_ps(p, _mm256_mul_ps(_mm256_loadu_ps(p), av));
                }
                l_run[h] *= alpha;
                m_run[h] = new;
            }
            let neg = _mm256_set1_ps(-m_run[h]);
            let sp = scores[h].as_ptr();
            let cp = coeff[h].as_mut_ptr();
            let mut t = 0usize;
            let mut sumw = 0f32;
            while t + 8 <= len {
                let v = _mm256_loadu_ps(sp.add(t));
                let e = exp8_avx(_mm256_add_ps(v, neg));
                _mm256_storeu_ps(cp.add(t), e);
                sumw += hsum256_ps(e);
                t += 8;
            }
            while t < len {
                let e = (*sp.add(t) - m_run[h]).exp();
                *cp.add(t) = e;
                sumw += e;
                t += 1;
            }
            l_run[h] += sumw;
            for t in 0..len {
                *cp.add(t) *= *v_sc.add(k0 + t);
            }
        }
        for t in 0..len {
            let vptr = v_base.add((k0 + t) * HEAD_DIM);
            for c in 0..16 {
                let b = _mm_loadl_epi64(vptr.add(c * 8) as *const __m128i);
                let iv = _mm256_cvtepi8_epi32(b);
                let fv = _mm256_cvtepi32_ps(iv);
                _mm256_storeu_ps(vblk.as_mut_ptr().add(t * HEAD_DIM + c * 8), fv);
            }
        }
        for h in 0..4 {
            for cg in 0..2usize {
                let base = cg * 64;
                let ap = acc[h].as_mut_ptr().add(base);
                let mut a0 = _mm256_loadu_ps(ap);
                let mut a1 = _mm256_loadu_ps(ap.add(8));
                let mut a2 = _mm256_loadu_ps(ap.add(16));
                let mut a3 = _mm256_loadu_ps(ap.add(24));
                let mut a4 = _mm256_loadu_ps(ap.add(32));
                let mut a5 = _mm256_loadu_ps(ap.add(40));
                let mut a6 = _mm256_loadu_ps(ap.add(48));
                let mut a7 = _mm256_loadu_ps(ap.add(56));
                for t in 0..len {
                    let cw = _mm256_set1_ps(coeff[h][t]);
                    let vp = vblk.as_ptr().add(t * HEAD_DIM + base);
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(vp), cw, a0);
                    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(vp.add(8)), cw, a1);
                    a2 = _mm256_fmadd_ps(_mm256_loadu_ps(vp.add(16)), cw, a2);
                    a3 = _mm256_fmadd_ps(_mm256_loadu_ps(vp.add(24)), cw, a3);
                    a4 = _mm256_fmadd_ps(_mm256_loadu_ps(vp.add(32)), cw, a4);
                    a5 = _mm256_fmadd_ps(_mm256_loadu_ps(vp.add(40)), cw, a5);
                    a6 = _mm256_fmadd_ps(_mm256_loadu_ps(vp.add(48)), cw, a6);
                    a7 = _mm256_fmadd_ps(_mm256_loadu_ps(vp.add(56)), cw, a7);
                }
                _mm256_storeu_ps(ap, a0);
                _mm256_storeu_ps(ap.add(8), a1);
                _mm256_storeu_ps(ap.add(16), a2);
                _mm256_storeu_ps(ap.add(24), a3);
                _mm256_storeu_ps(ap.add(32), a4);
                _mm256_storeu_ps(ap.add(40), a5);
                _mm256_storeu_ps(ap.add(48), a6);
                _mm256_storeu_ps(ap.add(56), a7);
            }
        }
        k0 += BLOCK;
    }
    for h in 0..4 {
        let invl = if l_run[h] > 0.0 {
            1.0 / l_run[h]
        } else {
            0.0
        };
        let g = invl * *gate4.add(h);
        let gv = _mm256_set1_ps(g);
        let dst = out.add(h * HEAD_DIM);
        for c in 0..16 {
            let v = _mm256_mul_ps(_mm256_loadu_ps(acc[h].as_ptr().add(c * 8)), gv);
            _mm256_storeu_ps(dst.add(c * 8), v);
        }
    }
}

pub(crate) unsafe fn attend4_scalar(
    k_base: *const i8,
    v_base: *const i8,
    k_sc: *const f32,
    v_sc: *const f32,
    n_keys: usize,
    q16: *const i16,
    q_scale: *const f32,
    gate4: *const f32,
    out: *mut f32,
) {
    let q = std::slice::from_raw_parts(q16, 4 * HEAD_DIM);
    let qs = std::slice::from_raw_parts(q_scale, 4);
    let mut scores = vec![0f32; 4 * n_keys];
    for t in 0..n_keys {
        let k = std::slice::from_raw_parts(k_base.add(t * HEAD_DIM), HEAD_DIM);
        let ksc = *k_sc.add(t);
        for h in 0..4 {
            let mut acc = 0i32;
            for d in 0..HEAD_DIM {
                acc += q[h * HEAD_DIM + d] as i32 * k[d] as i32;
            }
            scores[h * n_keys + t] = acc as f32 * qs[h] * ksc * ATTN_SCALE;
        }
    }
    for h in 0..4 {
        let srow = &scores[h * n_keys..(h + 1) * n_keys];
        let mut mx = f32::NEG_INFINITY;
        for &v in srow {
            if v > mx {
                mx = v;
            }
        }
        let mut l = 0f32;
        let mut w = vec![0f32; n_keys];
        for t in 0..n_keys {
            let e = (srow[t] - mx).exp();
            w[t] = e;
            l += e;
        }
        let invl = if l > 0.0 { 1.0 / l } else { 0.0 };
        let g = invl * *gate4.add(h);
        let dst = std::slice::from_raw_parts_mut(out.add(h * HEAD_DIM), HEAD_DIM);
        dst.fill(0.0);
        for t in 0..n_keys {
            let v = std::slice::from_raw_parts(v_base.add(t * HEAD_DIM), HEAD_DIM);
            let c = w[t] * *v_sc.add(t) * g;
            for d in 0..HEAD_DIM {
                dst[d] += c * v[d] as f32;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dispatch_attend4(
    k_base: *const i8,
    v_base: *const i8,
    k_sc: *const f32,
    v_sc: *const f32,
    n_keys: usize,
    q16: *const i16,
    q_scale: *const f32,
    gate4: *const f32,
    out: *mut f32,
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        attend4_avx(
            k_base, v_base, k_sc, v_sc, n_keys, q16, q_scale, gate4, out,
        );
        return;
    }
    attend4_scalar(
        k_base, v_base, k_sc, v_sc, n_keys, q16, q_scale, gate4, out,
    );
}

pub(crate) fn quantize_4heads_q(
    qrow: &[f32],
    q16: &mut [i16; 4 * HEAD_DIM],
    q_scale: &mut [f32; 4],
) {
    for h in 0..4 {
        let s = quantize_i16_vec(
            &qrow[h * HEAD_DIM..(h + 1) * HEAD_DIM],
            &mut q16[h * HEAD_DIM..(h + 1) * HEAD_DIM],
        );
        q_scale[h] = if s == 0.0 { 1.0 } else { s };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn attend4_tree_avx(
    pref_k: *const i8,
    pref_v: *const i8,
    pref_ks: *const f32,
    pref_vs: *const f32,
    n_pref: usize,
    tree_k: *const i8,
    tree_v: *const i8,
    tree_ks: *const f32,
    tree_vs: *const f32,
    anc_mask: u64,
    q16: *const i16,
    q_scale: *const f32,
    gate4: *const f32,
    out: *mut f32,
) {
    const BLOCK: usize = 32;
    let mut nodes = [0usize; 64];
    let mut n_anc = 0usize;
    let mut mask = anc_mask;
    while mask != 0 {
        let b = mask.trailing_zeros() as usize;
        if b < 64 {
            nodes[n_anc] = b;
            n_anc += 1;
        }
        mask &= mask - 1;
    }
    let n_keys = n_pref + n_anc;
    let mut acc = [[0f32; HEAD_DIM]; 4];
    let mut m_run = [f32::NEG_INFINITY; 4];
    let mut l_run = [0f32; 4];
    let mut scores = [[0f32; BLOCK]; 4];
    let mut coeff = [[0f32; BLOCK]; 4];
    let mut vblk = [0f32; BLOCK * HEAD_DIM];
    let mut k0 = 0usize;
    while k0 < n_keys {
        let len = (n_keys - k0).min(BLOCK);
        let mut vptrs = [std::ptr::null::<i8>(); BLOCK];
        let mut vscs = [0f32; BLOCK];
        for t in 0..len {
            let idx = k0 + t;
            let (kptr, vptr, ksc, vsc) = if idx < n_pref {
                (
                    pref_k.add(idx * HEAD_DIM),
                    pref_v.add(idx * HEAD_DIM),
                    *pref_ks.add(idx),
                    *pref_vs.add(idx),
                )
            } else {
                let node = nodes[idx - n_pref];
                (
                    tree_k.add(node * HEAD_DIM),
                    tree_v.add(node * HEAD_DIM),
                    *tree_ks.add(node),
                    *tree_vs.add(node),
                )
            };
            vptrs[t] = vptr;
            vscs[t] = vsc;
            let mut a0 = _mm256_setzero_si256();
            let mut a1 = _mm256_setzero_si256();
            let mut a2 = _mm256_setzero_si256();
            let mut a3 = _mm256_setzero_si256();
            for c in 0..8 {
                let kb = _mm_loadu_si128(kptr.add(c * 16) as *const __m128i);
                let k16 = _mm256_cvtepi8_epi16(kb);
                let q0 = _mm256_loadu_si256(q16.add(c * 16) as *const __m256i);
                let q1 = _mm256_loadu_si256(q16.add(HEAD_DIM + c * 16) as *const __m256i);
                let q2 = _mm256_loadu_si256(q16.add(2 * HEAD_DIM + c * 16) as *const __m256i);
                let q3 = _mm256_loadu_si256(q16.add(3 * HEAD_DIM + c * 16) as *const __m256i);
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(q0, k16));
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(q1, k16));
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(q2, k16));
                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(q3, k16));
            }
            let sc = ksc * ATTN_SCALE;
            scores[0][t] = hsum_epi32_256(a0) as f32 * (*q_scale.add(0) * sc);
            scores[1][t] = hsum_epi32_256(a1) as f32 * (*q_scale.add(1) * sc);
            scores[2][t] = hsum_epi32_256(a2) as f32 * (*q_scale.add(2) * sc);
            scores[3][t] = hsum_epi32_256(a3) as f32 * (*q_scale.add(3) * sc);
        }
        for h in 0..4 {
            let mut bmax = f32::NEG_INFINITY;
            for t in 0..len {
                if scores[h][t] > bmax {
                    bmax = scores[h][t];
                }
            }
            let old = m_run[h];
            let new = if bmax > old { bmax } else { old };
            if new > old {
                let alpha = if old == f32::NEG_INFINITY {
                    0.0
                } else {
                    (old - new).exp()
                };
                let av = _mm256_set1_ps(alpha);
                for c in 0..16 {
                    let p = acc[h].as_mut_ptr().add(c * 8);
                    _mm256_storeu_ps(p, _mm256_mul_ps(_mm256_loadu_ps(p), av));
                }
                l_run[h] *= alpha;
                m_run[h] = new;
            }
            let neg = _mm256_set1_ps(-m_run[h]);
            let sp = scores[h].as_ptr();
            let cp = coeff[h].as_mut_ptr();
            let mut t = 0usize;
            let mut sumw = 0f32;
            while t + 8 <= len {
                let v = _mm256_loadu_ps(sp.add(t));
                let e = exp8_avx(_mm256_add_ps(v, neg));
                _mm256_storeu_ps(cp.add(t), e);
                sumw += hsum256_ps(e);
                t += 8;
            }
            while t < len {
                let e = (*sp.add(t) - m_run[h]).exp();
                *cp.add(t) = e;
                sumw += e;
                t += 1;
            }
            l_run[h] += sumw;
            for t in 0..len {
                *cp.add(t) *= vscs[t];
            }
        }
        for t in 0..len {
            let vptr = vptrs[t];
            for c in 0..16 {
                let b = _mm_loadl_epi64(vptr.add(c * 8) as *const __m128i);
                let iv = _mm256_cvtepi8_epi32(b);
                let fv = _mm256_cvtepi32_ps(iv);
                _mm256_storeu_ps(vblk.as_mut_ptr().add(t * HEAD_DIM + c * 8), fv);
            }
        }
        for h in 0..4 {
            for cg in 0..2usize {
                let base = cg * 64;
                let ap = acc[h].as_mut_ptr().add(base);
                let mut a0 = _mm256_loadu_ps(ap);
                let mut a1 = _mm256_loadu_ps(ap.add(8));
                let mut a2 = _mm256_loadu_ps(ap.add(16));
                let mut a3 = _mm256_loadu_ps(ap.add(24));
                let mut a4 = _mm256_loadu_ps(ap.add(32));
                let mut a5 = _mm256_loadu_ps(ap.add(40));
                let mut a6 = _mm256_loadu_ps(ap.add(48));
                let mut a7 = _mm256_loadu_ps(ap.add(56));
                for t in 0..len {
                    let cw = _mm256_set1_ps(coeff[h][t]);
                    let vp = vblk.as_ptr().add(t * HEAD_DIM + base);
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(vp), cw, a0);
                    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(vp.add(8)), cw, a1);
                    a2 = _mm256_fmadd_ps(_mm256_loadu_ps(vp.add(16)), cw, a2);
                    a3 = _mm256_fmadd_ps(_mm256_loadu_ps(vp.add(24)), cw, a3);
                    a4 = _mm256_fmadd_ps(_mm256_loadu_ps(vp.add(32)), cw, a4);
                    a5 = _mm256_fmadd_ps(_mm256_loadu_ps(vp.add(40)), cw, a5);
                    a6 = _mm256_fmadd_ps(_mm256_loadu_ps(vp.add(48)), cw, a6);
                    a7 = _mm256_fmadd_ps(_mm256_loadu_ps(vp.add(56)), cw, a7);
                }
                _mm256_storeu_ps(ap, a0);
                _mm256_storeu_ps(ap.add(8), a1);
                _mm256_storeu_ps(ap.add(16), a2);
                _mm256_storeu_ps(ap.add(24), a3);
                _mm256_storeu_ps(ap.add(32), a4);
                _mm256_storeu_ps(ap.add(40), a5);
                _mm256_storeu_ps(ap.add(48), a6);
                _mm256_storeu_ps(ap.add(56), a7);
            }
        }
        k0 += BLOCK;
    }
    for h in 0..4 {
        let invl = if l_run[h] > 0.0 { 1.0 / l_run[h] } else { 0.0 };
        let g = invl * *gate4.add(h);
        let gv = _mm256_set1_ps(g);
        let dst = out.add(h * HEAD_DIM);
        for c in 0..16 {
            let v = _mm256_mul_ps(_mm256_loadu_ps(acc[h].as_ptr().add(c * 8)), gv);
            _mm256_storeu_ps(dst.add(c * 8), v);
        }
    }
}

pub(crate) unsafe fn attend4_tree_scalar(
    pref_k: *const i8,
    pref_v: *const i8,
    pref_ks: *const f32,
    pref_vs: *const f32,
    n_pref: usize,
    tree_k: *const i8,
    tree_v: *const i8,
    tree_ks: *const f32,
    tree_vs: *const f32,
    anc_mask: u64,
    q16: *const i16,
    q_scale: *const f32,
    gate4: *const f32,
    out: *mut f32,
) {
    let mut nodes = Vec::new();
    for b in 0..64usize {
        if (anc_mask >> b) & 1 != 0 {
            nodes.push(b);
        }
    }
    let n_keys = n_pref + nodes.len();
    let q = std::slice::from_raw_parts(q16, 4 * HEAD_DIM);
    let qs = std::slice::from_raw_parts(q_scale, 4);
    let mut scores = vec![0f32; 4 * n_keys];
    for t in 0..n_keys {
        let (kptr, ksc) = if t < n_pref {
            (pref_k.add(t * HEAD_DIM), *pref_ks.add(t))
        } else {
            let node = nodes[t - n_pref];
            (tree_k.add(node * HEAD_DIM), *tree_ks.add(node))
        };
        let k = std::slice::from_raw_parts(kptr, HEAD_DIM);
        for h in 0..4 {
            let mut acc = 0i32;
            for d in 0..HEAD_DIM {
                acc += q[h * HEAD_DIM + d] as i32 * k[d] as i32;
            }
            scores[h * n_keys + t] = acc as f32 * qs[h] * ksc * ATTN_SCALE;
        }
    }
    for h in 0..4 {
        let srow = &scores[h * n_keys..(h + 1) * n_keys];
        let mut mx = f32::NEG_INFINITY;
        for &v in srow {
            if v > mx {
                mx = v;
            }
        }
        let mut w = vec![0f32; n_keys];
        let mut l = 0f32;
        for t in 0..n_keys {
            let e = (srow[t] - mx).exp();
            w[t] = e;
            l += e;
        }
        let invl = if l > 0.0 { 1.0 / l } else { 0.0 };
        let g = invl * *gate4.add(h);
        let dst = std::slice::from_raw_parts_mut(out.add(h * HEAD_DIM), HEAD_DIM);
        dst.fill(0.0);
        for t in 0..n_keys {
            let (vptr, vsc) = if t < n_pref {
                (pref_v.add(t * HEAD_DIM), *pref_vs.add(t))
            } else {
                let node = nodes[t - n_pref];
                (tree_v.add(node * HEAD_DIM), *tree_vs.add(node))
            };
            let v = std::slice::from_raw_parts(vptr, HEAD_DIM);
            let c = w[t] * vsc * g;
            for d in 0..HEAD_DIM {
                dst[d] += c * v[d] as f32;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dispatch_attend4_tree(
    pref_k: *const i8,
    pref_v: *const i8,
    pref_ks: *const f32,
    pref_vs: *const f32,
    n_pref: usize,
    tree_k: *const i8,
    tree_v: *const i8,
    tree_ks: *const f32,
    tree_vs: *const f32,
    anc_mask: u64,
    q16: *const i16,
    q_scale: *const f32,
    gate4: *const f32,
    out: *mut f32,
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        attend4_tree_avx(
            pref_k, pref_v, pref_ks, pref_vs, n_pref, tree_k, tree_v, tree_ks, tree_vs,
            anc_mask, q16, q_scale, gate4, out,
        );
        return;
    }
    attend4_tree_scalar(
        pref_k, pref_v, pref_ks, pref_vs, n_pref, tree_k, tree_v, tree_ks, tree_vs, anc_mask,
        q16, q_scale, gate4, out,
    );
}
