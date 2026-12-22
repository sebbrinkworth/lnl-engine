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

/// Widen V int8 rows into pair-interleaved i16 for `vpdpwssd` accumulation.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma,avxvnni,avxvnniint8")]
pub(crate) unsafe fn tile_widen_v(v: *const i8, len: usize, vp: *mut i16) {
    for p in 0..len.div_ceil(2) {
        let a = v.add((2 * p) * HEAD_DIM);
        let odd = 2 * p + 1 < len;
        let b = if odd { a.add(HEAD_DIM) } else { a };
        for c in 0..8 {
            let x = _mm_loadu_si128(a.add(c * 16) as *const __m128i);
            let y = if odd {
                _mm_loadu_si128(b.add(c * 16) as *const __m128i)
            } else {
                _mm_setzero_si128()
            };
            let d = vp.add(p * 256 + c * 32);
            _mm256_store_si256(d as *mut __m256i, _mm256_cvtepi8_epi16(_mm_unpacklo_epi8(x, y)));
            _mm256_store_si256(
                d.add(16) as *mut __m256i,
                _mm256_cvtepi8_epi16(_mm_unpackhi_epi8(x, y)),
            );
        }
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
    let mut vp = TileVp([0i16; TILE_B * HEAD_DIM]);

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
        let mut k0 = lo;
        while k0 < hi {
            let len = (hi - k0).min(TILE_B);
            tile_widen_v(v_head.add((k0) * HEAD_DIM), len, vp.0.as_mut_ptr());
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
            tile_widen_v(t_v, t_n, vp.0.as_mut_ptr());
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

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma,avxvnni,avxvnniint8")]
pub(crate) unsafe fn tile_acc_row(
    sc: &[[f32; TILE_B]; 4],
    t0: usize,
    t1: usize,
    bits_mask: u64,
    use_bits: bool,
    len: usize,
    vp: *const i16,
    vs: *const f32,
    acc: *mut f32,
    mr: *mut f32,
    lr: *mut f32,
) {
    let nvec = len.div_ceil(8);
    let (p0, p1) = if use_bits {
        (0usize, len.div_ceil(2))
    } else {
        (t0 / 2, t1.div_ceil(2))
    };
    let kl = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let mut wq = [[0i16; TILE_B]; 4];
    let mut cs_arr = [0f32; 4];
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
        let mut cf = [0f32; TILE_B];
        let mut sw = _mm256_setzero_ps();
        let mut cm = _mm256_setzero_ps();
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
            cm = _mm256_max_ps(cm, vv);
            _mm256_storeu_ps(cf.as_mut_ptr().add(c * 8), vv);
        }
        _mm256_storeu_ps(z.as_mut_ptr(), sw);
        *lr.add(h) += z.iter().sum::<f32>();
        _mm256_storeu_ps(z.as_mut_ptr(), cm);
        let cmax = z.iter().cloned().fold(0f32, f32::max);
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
            tile_acc_row(
                &sc,
                0,
                len,
                0,
                false,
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

/// Exact-parity single-row tiled VNNI attention for tree verification.
/// Its block partition and key order match the M=1 plain attention path for
/// every node (prefix full 64-key blocks, then tail prefix + depth-ordered
/// ancestor keys in matching blocks), so greedy tree acceptance is bit-exact.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma,avxvnni,avxvnniint8")]
pub(crate) unsafe fn vnni_tree_row_avx<const DUAL: bool>(
    prefix_k: *const i8,
    prefix_v: *const i8,
    prefix_ks: *const f32,
    prefix_vs: *const f32,
    prefix_len: usize,
    t_k: *const i8,
    t_v: *const i8,
    t_ks: *const f32,
    t_vs: *const f32,
    ancestors: &[usize],
    qrow: *const f32,
    gate4: *const f32,
    outrow: *mut f32,
) {
    let mut qb = [0i8; 512];
    let mut qb2 = [0i8; 512];
    let mut qs = [0f32; 4];
    let mut qs2 = [0f32; 4];
    for h in 0..4 {
        if DUAL {
            let mut sc = [0f32; 2];
            tile_q8_dual(
                qrow.add(h * HEAD_DIM),
                qb.as_mut_ptr().add(h * HEAD_DIM),
                qb2.as_mut_ptr().add(h * HEAD_DIM),
                &mut sc,
            );
            qs[h] = sc[0];
            qs2[h] = sc[1];
        } else {
            qs[h] = tile_q8(qrow.add(h * HEAD_DIM), qb.as_mut_ptr().add(h * HEAD_DIM));
        }
    }
    let mut acc = [0f32; 4 * HEAD_DIM];
    let mut mr = [f32::NEG_INFINITY; 4];
    let mut lr = [0f32; 4];
    let mut vp = TileVp([0i16; TILE_B * HEAD_DIM]);
    let mut sc = [[-1e30f32; TILE_B]; 4];
    let qsv = _mm_mul_ps(
        _mm_loadu_ps(qs.as_ptr()),
        _mm_set1_ps(ATTN_SCALE),
    );
    let qsv2 = _mm_mul_ps(
        _mm_loadu_ps(qs2.as_ptr()),
        _mm_set1_ps(ATTN_SCALE),
    );
    let aligned = prefix_len & !(TILE_B - 1);
    let mut k0 = 0usize;
    while k0 < aligned {
        tile_widen_v(prefix_v.add(k0 * HEAD_DIM), TILE_B, vp.0.as_mut_ptr());
        for h in 0..4 {
            sc[h].fill(-1e30);
        }
        for t in 0..TILE_B {
            let kp = prefix_k.add((k0 + t) * HEAD_DIM);
            let mut a = [_mm256_setzero_si256(); 4];
            let mut a2 = [_mm256_setzero_si256(); 4];
            for c in 0..4 {
                let kv = _mm256_loadu_si256(kp.add(c * 32) as *const __m256i);
                for h in 0..4 {
                    a[h] = _mm256_dpbssd_epi32(
                        a[h],
                        kv,
                        _mm256_loadu_si256(
                            qb.as_ptr().add(h * HEAD_DIM + c * 32) as *const __m256i,
                        ),
                    );
                    if DUAL {
                        a2[h] = _mm256_dpbssd_epi32(
                            a2[h],
                            kv,
                            _mm256_loadu_si256(
                                qb2.as_ptr().add(h * HEAD_DIM + c * 32) as *const __m256i,
                            ),
                        );
                    }
                }
            }
            let ksv = _mm_set1_ps(*prefix_ks.add(k0 + t));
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
            TILE_B,
            0,
            false,
            TILE_B,
            vp.0.as_ptr(),
            prefix_vs.add(k0),
            acc.as_mut_ptr(),
            mr.as_mut_ptr(),
            lr.as_mut_ptr(),
        );
        k0 += TILE_B;
    }
    // Tail: remaining prefix keys + ancestors in depth (position) order.
    let tail_prefix = prefix_len - aligned;
    let n_tail = tail_prefix + ancestors.len();
    if n_tail > 0 {
        let mut tk_buf = std::mem::MaybeUninit::<[i8; TILE_B * HEAD_DIM]>::uninit();
        let mut tv_buf = std::mem::MaybeUninit::<[i8; TILE_B * HEAD_DIM]>::uninit();
        let mut tks_buf = std::mem::MaybeUninit::<[f32; TILE_B]>::uninit();
        let mut tvs_buf = std::mem::MaybeUninit::<[f32; TILE_B]>::uninit();
        let tkp = tk_buf.as_mut_ptr() as *mut i8;
        let tvp = tv_buf.as_mut_ptr() as *mut i8;
        let tksp = tks_buf.as_mut_ptr() as *mut f32;
        let tvsp = tvs_buf.as_mut_ptr() as *mut f32;
        let mut off = 0usize;
        while off < n_tail {
            let len = (n_tail - off).min(TILE_B);
            for t in 0..len {
                let idx = off + t;
                let (ksrc, vsrc, ksc, vsc) = if idx < tail_prefix {
                    (
                        prefix_k.add((aligned + idx) * HEAD_DIM),
                        prefix_v.add((aligned + idx) * HEAD_DIM),
                        *prefix_ks.add(aligned + idx),
                        *prefix_vs.add(aligned + idx),
                    )
                } else {
                    let node = ancestors[idx - tail_prefix];
                    (
                        t_k.add(node * HEAD_DIM),
                        t_v.add(node * HEAD_DIM),
                        *t_ks.add(node),
                        *t_vs.add(node),
                    )
                };
                std::ptr::copy_nonoverlapping(ksrc, tkp.add(t * HEAD_DIM), HEAD_DIM);
                std::ptr::copy_nonoverlapping(vsrc, tvp.add(t * HEAD_DIM), HEAD_DIM);
                *tksp.add(t) = ksc;
                *tvsp.add(t) = vsc;
            }
            tile_widen_v(tvp, len, vp.0.as_mut_ptr());
            for h in 0..4 {
                sc[h].fill(-1e30);
            }
            for t in 0..len {
                let kp = tkp.add(t * HEAD_DIM);
                let mut a = [_mm256_setzero_si256(); 4];
                let mut a2 = [_mm256_setzero_si256(); 4];
                for c in 0..4 {
                    let kv = _mm256_loadu_si256(kp.add(c * 32) as *const __m256i);
                    for h in 0..4 {
                        a[h] = _mm256_dpbssd_epi32(
                            a[h],
                            kv,
                            _mm256_loadu_si256(
                                qb.as_ptr().add(h * HEAD_DIM + c * 32) as *const __m256i,
                            ),
                        );
                        if DUAL {
                            a2[h] = _mm256_dpbssd_epi32(
                                a2[h],
                                kv,
                                _mm256_loadu_si256(
                                    qb2.as_ptr().add(h * HEAD_DIM + c * 32) as *const __m256i,
                                ),
                            );
                        }
                    }
                }
                let ksv = _mm_set1_ps(*tksp.add(t));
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
                len,
                0,
                false,
                len,
                vp.0.as_ptr(),
                tvsp,
                acc.as_mut_ptr(),
                mr.as_mut_ptr(),
                lr.as_mut_ptr(),
            );
            off += TILE_B;
        }
    }
    for h in 0..4 {
        let g = *gate4.add(h) / lr[h].max(1e-30);
        let gv = _mm256_set1_ps(g);
        let dst = outrow.add(h * HEAD_DIM);
        for c in 0..16 {
            _mm256_storeu_ps(
                dst.add(c * 8),
                _mm256_mul_ps(_mm256_loadu_ps(acc.as_ptr().add(h * HEAD_DIM + c * 8)), gv),
            );
        }
    }
}

/// Grouped multi-row tiled VNNI tree attention: up to `TILE_R` query nodes
/// sharing one KV head share prefix K/V loads and V-widen tiles while keeping
/// each row's exact block/softmax order (bit-identical to `vnni_tree_row`
/// non-dual / M=1 plain attention for long prefixes).
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma,avxvnni,avxvnniint8")]
pub(crate) unsafe fn vnni_tree_group_avx<const DUAL: bool>(
    prefix_k: *const i8,
    prefix_v: *const i8,
    prefix_ks: *const f32,
    prefix_vs: *const f32,
    prefix_len: usize,
    t_k: *const i8,
    t_v: *const i8,
    t_ks: *const f32,
    t_vs: *const f32,
    rows: usize,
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
    let nq = rows * 4;
    let mut acc = vec![0f32; nq * HEAD_DIM];
    let mut mr = vec![f32::NEG_INFINITY; nq];
    let mut lr = vec![0f32; nq];
    let mut vp = TileVp([0i16; TILE_B * HEAD_DIM]);
    let aligned = prefix_len & !(TILE_B - 1);
    let mut k0 = 0usize;
    while k0 < aligned {
        tile_widen_v(prefix_v.add(k0 * HEAD_DIM), TILE_B, vp.0.as_mut_ptr());
        for r in 0..rows {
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
            for t in 0..TILE_B {
                let kp = prefix_k.add((k0 + t) * HEAD_DIM);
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
                let ksv = _mm_set1_ps(*prefix_ks.add(k0 + t));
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
                TILE_B,
                0,
                false,
                TILE_B,
                vp.0.as_ptr(),
                prefix_vs.add(k0),
                acc.as_mut_ptr().add(r * 4 * HEAD_DIM),
                mr.as_mut_ptr().add(r * 4),
                lr.as_mut_ptr().add(r * 4),
            );
        }
        k0 += TILE_B;
    }
    let tail_prefix = prefix_len - aligned;
    for r in 0..rows {
        let mut order = [0usize; 64];
        let mut n_anc = 0usize;
        let mut bits = anc[r];
        while bits != 0 {
            let b = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            if b < 64 && n_anc < 64 {
                order[n_anc] = b;
                n_anc += 1;
            }
        }
        for i in 1..n_anc {
            let x = order[i];
            let d = depth[x];
            let mut j = i;
            while j > 0 && depth[order[j - 1]] > d {
                order[j] = order[j - 1];
                j -= 1;
            }
            order[j] = x;
        }
        let total = tail_prefix + n_anc;
        if total == 0 {
            continue;
        }
        let mut tk_buf = std::mem::MaybeUninit::<[i8; TILE_B * HEAD_DIM]>::uninit();
        let mut tv_buf = std::mem::MaybeUninit::<[i8; TILE_B * HEAD_DIM]>::uninit();
        let mut tks_buf = std::mem::MaybeUninit::<[f32; TILE_B]>::uninit();
        let mut tvs_buf = std::mem::MaybeUninit::<[f32; TILE_B]>::uninit();
        let tkp = tk_buf.as_mut_ptr() as *mut i8;
        let tvp = tv_buf.as_mut_ptr() as *mut i8;
        let tksp = tks_buf.as_mut_ptr() as *mut f32;
        let tvsp = tvs_buf.as_mut_ptr() as *mut f32;
        let mut off = 0usize;
        while off < total {
            let len = (total - off).min(TILE_B);
            for t in 0..len {
                let idx = off + t;
                let (ksrc, vsrc, ksc, vsc) = if idx < tail_prefix {
                    (
                        prefix_k.add((aligned + idx) * HEAD_DIM),
                        prefix_v.add((aligned + idx) * HEAD_DIM),
                        *prefix_ks.add(aligned + idx),
                        *prefix_vs.add(aligned + idx),
                    )
                } else {
                    let node = order[idx - tail_prefix];
                    (
                        t_k.add(node * HEAD_DIM),
                        t_v.add(node * HEAD_DIM),
                        *t_ks.add(node),
                        *t_vs.add(node),
                    )
                };
                std::ptr::copy_nonoverlapping(ksrc, tkp.add(t * HEAD_DIM), HEAD_DIM);
                std::ptr::copy_nonoverlapping(vsrc, tvp.add(t * HEAD_DIM), HEAD_DIM);
                *tksp.add(t) = ksc;
                *tvsp.add(t) = vsc;
            }
            tile_widen_v(tvp, len, vp.0.as_mut_ptr());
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
            for t in 0..len {
                let kp = tkp.add(t * HEAD_DIM);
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
                let ksv = _mm_set1_ps(*tksp.add(t));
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
                len,
                0,
                false,
                len,
                vp.0.as_ptr(),
                tvsp,
                acc.as_mut_ptr().add(r * 4 * HEAD_DIM),
                mr.as_mut_ptr().add(r * 4),
                lr.as_mut_ptr().add(r * 4),
            );
            off += TILE_B;
        }
    }
    for r in 0..rows {
        for h in 0..4 {
            let i = r * 4 + h;
            let g = match partial {
                Some(p) => p.leave(r, h, mr[i], lr[i]),
                None => *g_base.add(r * g_row_stride + h) / lr[i].max(1e-30),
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

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn vnni_tree_group<const DUAL: bool>(
    prefix_k: *const i8,
    prefix_v: *const i8,
    prefix_ks: *const f32,
    prefix_vs: *const f32,
    prefix_len: usize,
    t_k: *const i8,
    t_v: *const i8,
    t_ks: *const f32,
    t_vs: *const f32,
    rows: usize,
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
    #[cfg(target_arch = "x86_64")]
    {
        vnni_tree_group_avx::<DUAL>(
            prefix_k, prefix_v, prefix_ks, prefix_vs, prefix_len, t_k, t_v, t_ks, t_vs,
            rows, depth, anc, q_base, q_row_stride, g_base, g_row_stride, out_base,
            out_row_stride, partial,
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (
            prefix_k, prefix_v, prefix_ks, prefix_vs, prefix_len, t_k, t_v, t_ks, t_vs,
            rows, depth, anc, q_base, q_row_stride, g_base, g_row_stride, out_base,
            out_row_stride, partial,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn vnni_tree_row(
    prefix_k: *const i8,
    prefix_v: *const i8,
    prefix_ks: *const f32,
    prefix_vs: *const f32,
    prefix_len: usize,
    t_k: *const i8,
    t_v: *const i8,
    t_ks: *const f32,
    t_vs: *const f32,
    ancestors: &[usize],
    qrow: *const f32,
    gate4: *const f32,
    outrow: *mut f32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        let total = prefix_len + ancestors.len();
        if total <= 512 {
            vnni_tree_row_avx::<true>(
                prefix_k, prefix_v, prefix_ks, prefix_vs, prefix_len, t_k, t_v, t_ks,
                t_vs, ancestors, qrow, gate4, outrow,
            );
        } else {
            vnni_tree_row_avx::<false>(
                prefix_k, prefix_v, prefix_ks, prefix_vs, prefix_len, t_k, t_v, t_ks,
                t_vs, ancestors, qrow, gate4, outrow,
            );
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
