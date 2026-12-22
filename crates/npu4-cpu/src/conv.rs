//! Causal depthwise width-7 short convolution: decode step, chunked prefill,
//! ancestor-table (tree) form, and the DFlash2 two-tap grouped variants.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use npu4_core::f16::{f16_to_f32, f32_to_f16};

use crate::h64::*;
use crate::pool::{num_cpu_threads, parallel_for};
use crate::simd::*;

/// Tap count of the fused short-conv kernels.
pub const CONV_KERNEL: usize = 7;
/// Rows of history a causal width-7 convolution carries between chunks.
pub const CONV_HISTORY: usize = CONV_KERNEL - 1;

/// Transpose row-major `conv1d.weight [channels, 7]` into SoA `[7][channels]`.
pub fn conv_weight_to_soa(w_rowmajor: &[f32], channels: usize, out_soa: &mut [f32]) {
    assert!(w_rowmajor.len() >= channels * CONV_KERNEL);
    assert!(out_soa.len() >= CONV_KERNEL * channels);
    for c in 0..channels {
        for k in 0..CONV_KERNEL {
            out_soa[k * channels + c] = w_rowmajor[c * CONV_KERNEL + k];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn conv_fma_row_avx(win: *const f32, w_soa: *const f32, cols: usize, out: *mut f32) {
    // out[c] = sum_{k=0..7} w_soa[k*cols+c] * win[k*cols+c]
    let mut c = 0usize;
    while c + 8 <= cols {
        let mut acc = _mm256_mul_ps(
            _mm256_loadu_ps(w_soa.add(c)),
            _mm256_loadu_ps(win.add(c)),
        );
        for k in 1..CONV_KERNEL {
            let w = _mm256_loadu_ps(w_soa.add(k * cols + c));
            let x = _mm256_loadu_ps(win.add(k * cols + c));
            acc = _mm256_fmadd_ps(w, x, acc);
        }
        _mm256_storeu_ps(out.add(c), acc);
        c += 8;
    }
    while c < cols {
        let mut acc = 0f32;
        for k in 0..CONV_KERNEL {
            acc += *w_soa.add(k * cols + c) * *win.add(k * cols + c);
        }
        *out.add(c) = acc;
        c += 1;
    }
}

pub(crate) fn conv_fma_row_scalar(win: &[f32], w_soa: &[f32], cols: usize, out: &mut [f32]) {
    for c in 0..cols {
        let mut acc = 0f32;
        for k in 0..CONV_KERNEL {
            acc += w_soa[k * cols + c] * win[k * cols + c];
        }
        out[c] = acc;
    }
}

/// Single-token decode: compute `out = conv1d(history, gated)` and shift the
/// 6-slot state. `state` is `[6][cols]` oldest..newest f32; `w_soa` is
/// `[7][cols]`; `gated` and `out` are `[cols]`.
pub fn short_conv_step(gated: &[f32], w_soa: &[f32], state: &mut [f32], out: &mut [f32], cols: usize) {
    assert_eq!(gated.len(), cols);
    assert_eq!(out.len(), cols);
    assert!(w_soa.len() >= CONV_KERNEL * cols);
    assert!(state.len() >= CONV_HISTORY * cols);
    let mut win = vec![0f32; CONV_KERNEL * cols];
    win[..CONV_HISTORY * cols].copy_from_slice(&state[..CONV_HISTORY * cols]);
    win[CONV_HISTORY * cols..].copy_from_slice(gated);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe {
            conv_fma_row_avx(win.as_ptr(), w_soa.as_ptr(), cols, out.as_mut_ptr());
        }
    } else {
        conv_fma_row_scalar(&win, w_soa, cols, out);
    }
    state.copy_within(cols..CONV_HISTORY * cols, 0);
    state[CONV_HISTORY * cols - cols..CONV_HISTORY * cols].copy_from_slice(gated);
}

/// Chunked prefill: `gated` is `[m, cols]`, `out` is `[m, cols]`. Applies the
/// same causal width-7 conv over the 6-token history + `m` new rows and
/// updates `state` to the last 6 gated rows.
pub fn short_conv_chunk(
    gated: &[f32],
    m: usize,
    w_soa: &[f32],
    state: &mut [f32],
    out: &mut [f32],
    cols: usize,
) {
    assert!(gated.len() >= m * cols && out.len() >= m * cols);
    assert!(w_soa.len() >= CONV_KERNEL * cols);
    assert!(state.len() >= CONV_HISTORY * cols);
    if m == 0 {
        return;
    }
    let rows = CONV_HISTORY + m;
    let mut win = vec![0f32; rows * cols];
    win[..CONV_HISTORY * cols].copy_from_slice(&state[..CONV_HISTORY * cols]);
    win[CONV_HISTORY * cols..].copy_from_slice(&gated[..m * cols]);
    #[cfg(target_arch = "x86_64")]
    let avx = has_avx2_fma();
    let waddr = w_soa.as_ptr() as usize;
    let winaddr = win.as_ptr() as usize;
    let outaddr = out.as_mut_ptr() as usize;
    let do_row = |t: usize| unsafe {
        let w = waddr as *const f32;
        let wp = winaddr as *const f32;
        let op = outaddr as *mut f32;
        #[cfg(target_arch = "x86_64")]
        if avx {
            conv_fma_row_avx(wp.add(t * cols), w, cols, op.add(t * cols));
            return;
        }
        let win_slice = std::slice::from_raw_parts(wp, rows * cols);
        let out_slice = std::slice::from_raw_parts_mut(op, m * cols);
        conv_fma_row_scalar(
            &win_slice[t * cols..(t + CONV_KERNEL) * cols],
            std::slice::from_raw_parts(w, CONV_KERNEL * cols),
            cols,
            &mut out_slice[t * cols..(t + 1) * cols],
        );
    };
    if m >= 8 && num_cpu_threads() > 1 {
        parallel_for(m, |t| do_row(t));
    } else {
        for t in 0..m {
            do_row(t);
        }
    }
    state.copy_from_slice(&win[m * cols..(m + CONV_HISTORY) * cols]);
}

// ---------------------------------------------------------------------------
// Fused row-major CPU stages (parallel, dynamically claimed per row)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn conv_gated_row_avx(src: *const u16, dst: *mut f32, cols: usize) {
    let mut c = 0usize;
    while c + 8 <= cols {
        let a = _mm256_cvtph_ps(_mm_loadu_si128(src.add(c) as *const __m128i));
        let b = _mm256_cvtph_ps(_mm_loadu_si128(src.add(2 * cols + c) as *const __m128i));
        _mm256_storeu_ps(dst.add(c), _mm256_mul_ps(a, b));
        c += 8;
    }
    while c < cols {
        let a = f16_to_f32(*src.add(c));
        let b = f16_to_f32(*src.add(2 * cols + c));
        *dst.add(c) = a * b;
        c += 1;
    }
}

/// `gated = f16(X) * f16(B)` row-major from fused conv output `[m, 3*cols]`.
///
/// # Safety
/// Raw pointers must cover the rows and columns described by the other arguments
/// and must not alias each other.
pub unsafe fn conv_gated_rows_from_f16(
    src_f16: *const u16,
    m: usize,
    dst: *mut f32,
    cols: usize,
) {
    let sa = src_f16 as usize;
    let da = dst as usize;
    let row_fn = |r: usize| unsafe {
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            conv_gated_row_avx(
                (sa as *const u16).add(r * 3 * cols),
                (da as *mut f32).add(r * cols),
                cols,
            );
            return;
        }
        for c in 0..cols {
            let i = r * 3 * cols + c;
            *((da as *mut f32).add(r * cols + c)) =
                f16_to_f32(*((sa as *const u16).add(i)))
                    * f16_to_f32(*((sa as *const u16).add(i + 2 * cols)));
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
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn conv_row_fused_avx(
    rows: *const *const f32,
    w_soa: *const f32,
    c_f16: *const u16,
    y_row: *mut f32,
    cols: usize,
) {
    let mut c = 0usize;
    while c + 8 <= cols {
        let mut acc = _mm256_mul_ps(
            _mm256_loadu_ps(w_soa.add(c)),
            _mm256_loadu_ps((*rows.add(0)).add(c)),
        );
        for k in 1..CONV_KERNEL {
            let w = _mm256_loadu_ps(w_soa.add(k * cols + c));
            let x = _mm256_loadu_ps((*rows.add(k)).add(c));
            acc = _mm256_fmadd_ps(w, x, acc);
        }
        let cv = _mm256_cvtph_ps(_mm_loadu_si128(c_f16.add(c) as *const __m128i));
        _mm256_storeu_ps(y_row.add(c), _mm256_mul_ps(acc, cv));
        c += 8;
    }
    while c < cols {
        let mut acc = 0f32;
        for k in 0..CONV_KERNEL {
            acc += *w_soa.add(k * cols + c) * **rows.add(k).add(c);
        }
        *y_row.add(c) = acc * f16_to_f32(*c_f16.add(c));
        c += 1;
    }
}

/// Fused `conv(gated, history) * C_f16` -> optional H64s FWHT -> f16, row
/// parallel over the `m` output tokens. Updates the 6-row conv history.
///
/// # Safety
/// Raw pointers must cover the rows and columns described by the other arguments
/// and must not alias each other.
#[allow(clippy::too_many_arguments)]
pub unsafe fn conv_chunk_fused_to_f16(
    gated: &[f32],
    m: usize,
    w_soa: &[f32],
    state: &mut [f32],
    c_f16: *const u16,
    c_stride: usize,
    signs: Option<&[f32]>,
    dst: *mut u16,
    y_tmp: *mut f32,
    cols: usize,
) {
    assert!(gated.len() >= m * cols && w_soa.len() >= CONV_KERNEL * cols);
    assert!(state.len() >= CONV_HISTORY * cols);
    if m == 0 {
        return;
    }
    let ga = gated.as_ptr() as usize;
    let wa = w_soa.as_ptr() as usize;
    let sta = state.as_ptr() as usize;
    let ca = c_f16 as usize;
    let da = dst as usize;
    let ya = y_tmp as usize;
    let sg_addr = signs.map(|s| s.as_ptr() as usize).unwrap_or(0);
    let row_fn = |r: usize| unsafe {
        let mut ptrs = [std::ptr::null::<f32>(); CONV_KERNEL];
        for k in 0..CONV_KERNEL {
            let idx = r + k;
            ptrs[k] = if idx < CONV_HISTORY {
                (sta as *const f32).add(idx * cols)
            } else {
                (ga as *const f32).add((idx - CONV_HISTORY) * cols)
            };
        }
        let y_row = (ya as *mut f32).add(r * cols);
        let d_row = (da as *mut u16).add(r * cols);
        let c_row = (ca as *const u16).add(r * c_stride);
        #[cfg(target_arch = "x86_64")]
        let avx = has_avx2_fma();
        #[cfg(not(target_arch = "x86_64"))]
        let avx = false;
        if avx {
            #[cfg(target_arch = "x86_64")]
            conv_row_fused_avx(
                ptrs.as_ptr(),
                wa as *const f32,
                c_row,
                y_row,
                cols,
            );
        } else {
            for c in 0..cols {
                let mut acc = 0f32;
                for k in 0..CONV_KERNEL {
                    acc += *w_soa.get_unchecked(k * cols + c) * *ptrs[k].add(c);
                }
                *y_row.add(c) = acc * f16_to_f32(*c_row.add(c));
            }
        }
        if sg_addr != 0 {
            let sg = std::slice::from_raw_parts(sg_addr as *const f32, cols);
            let yr = std::slice::from_raw_parts(y_row, cols);
            let dr = std::slice::from_raw_parts_mut(d_row, cols);
            fwht64_signed_f32_to_f16(yr, sg, dr);
        } else {
            let yr = std::slice::from_raw_parts(y_row, cols);
            let dr = std::slice::from_raw_parts_mut(d_row, cols);
            f32_to_f16_slice(yr, dr);
        }
    };
    if m >= 8 && num_cpu_threads() > 1 {
        parallel_for(m, row_fn);
    } else {
        for r in 0..m {
            row_fn(r);
        }
    }
    // Update history exactly as short_conv_chunk.
    if m >= CONV_HISTORY {
        state.copy_from_slice(&gated[(m - CONV_HISTORY) * cols..m * cols]);
    } else {
        state.copy_within(m * cols..CONV_HISTORY * cols, 0);
        state[(CONV_HISTORY - m) * cols..].copy_from_slice(&gated[..m * cols]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn conv_anc_row_fused_avx(
    gated_rows: *const f32,
    rows: usize,
    w_soa: *const f32,
    idx: *const i32,
    c_f16: *const u16,
    y_row: *mut f32,
    cols: usize,
) {
    let mut c = 0usize;
    while c + 8 <= cols {
        let mut acc = _mm256_setzero_ps();
        for k in 0..CONV_KERNEL {
            let r = *idx.add(k);
            if r >= 0 && (r as usize) < rows {
                let w = _mm256_loadu_ps(w_soa.add(k * cols + c));
                let g = _mm256_loadu_ps(gated_rows.add(r as usize * cols + c));
                acc = _mm256_fmadd_ps(w, g, acc);
            }
        }
        let cv = _mm256_cvtph_ps(_mm_loadu_si128(c_f16.add(c) as *const __m128i));
        _mm256_storeu_ps(y_row.add(c), _mm256_mul_ps(acc, cv));
        c += 8;
    }
    while c < cols {
        let mut acc = 0f32;
        for k in 0..CONV_KERNEL {
            let r = *idx.add(k);
            if r >= 0 && (r as usize) < rows {
                acc += *w_soa.add(k * cols + c) * *gated_rows.add(r as usize * cols + c);
            }
        }
        *y_row.add(c) = acc * f16_to_f32(*c_f16.add(c));
        c += 1;
    }
}

// ---------------------------------------------------------------------------
// DFlash2 fused two-tap grouped conv + residual/norm + SwiGLU helpers
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn df2_side_conv_row_to_f16_avx(
    kc_row: *const f32,
    base: *const f32,
    cur_row: *const f32,
    prev_row: *const f32,
    y_row: *mut f32,
    dst_row: *mut u16,
    cols: usize,
    signs: *const f32,
    dbg_row: *mut f32,
) {
    for g in 0..128usize {
        let k0 = *kc_row.add(g);
        let k1 = *kc_row.add(128 + g);
        let b0 = base.add((0) * cols + g * 16);
        let b1 = base.add((1) * cols + g * 16);
        let c0 = g * 16;
        let k0v = _mm256_set1_ps(k0);
        let k1v = _mm256_set1_ps(k1);
        for cc in [0usize, 8] {
            let a0 = _mm256_add_ps(_mm256_loadu_ps(b0.add(cc)), k0v);
            let cv = _mm256_loadu_ps(cur_row.add(c0 + cc));
            let mut v = _mm256_mul_ps(a0, cv);
            if !prev_row.is_null() {
                let a1 = _mm256_add_ps(_mm256_loadu_ps(b1.add(cc)), k1v);
                let pv = _mm256_loadu_ps(prev_row.add(c0 + cc));
                v = _mm256_add_ps(v, _mm256_mul_ps(a1, pv));
            }
            _mm256_storeu_ps(y_row.add(c0 + cc), v);
            if !dbg_row.is_null() {
                _mm256_storeu_ps(dbg_row.add(c0 + cc), v);
            }
        }
    }
    if !signs.is_null() {
        fwht64_f32_f16_avx(y_row, signs, dst_row, cols);
    } else {
        let mut c = 0usize;
        while c + 8 <= cols {
            let v = _mm256_loadu_ps(y_row.add(c));
            let h = _mm256_cvtps_ph::<0x00>(v);
            _mm_storeu_si128(dst_row.add(c) as *mut __m128i, h);
            c += 8;
        }
        while c < cols {
            *dst_row.add(c) = f32_to_f16(*y_row.add(c));
            c += 1;
        }
    }
}

/// Fused DFlash2 two-tap grouped conv side -> (optional signs FWHT) f16 into
/// the next linear's NPU input. `side=0` uses base slices 0/1; `side=1`
/// uses base slices 2/3 (with `kc_row` already offset by side*256).
///
/// # Safety
/// Raw pointers must cover the rows and columns described by the other arguments
/// and must not alias each other.
#[allow(clippy::too_many_arguments)]
pub unsafe fn df2_side_conv_to_f16(
    kc: *const f32,
    m: usize,
    base: *const f32,
    side: usize,
    cur: *const f32,
    cols: usize,
    signs: Option<&[f32]>,
    dst_f16: *mut u16,
    y_tmp: *mut f32,
    mut dbg_out: Option<&mut [f32]>,
) {
    let ka = kc as usize;
    let ba = base as usize;
    let ca = cur as usize;
    let da = dst_f16 as usize;
    let ya = y_tmp as usize;
    let sg = signs.map(|s| s.as_ptr() as usize).unwrap_or(0);
    let dbg_ptr = dbg_out
        .as_deref_mut()
        .map(|s| s.as_mut_ptr() as usize)
        .unwrap_or(0);
    let row_fn = |r: usize| unsafe {
        let kc_row = (ka as *const f32).add(r * 512 + side * 256);
        let cur_row = (ca as *const f32).add(r * cols);
        let prev_row = if r > 0 {
            (ca as *const f32).add((r - 1) * cols)
        } else {
            std::ptr::null()
        };
        let y_row = (ya as *mut f32).add(r * cols);
        let d_row = (da as *mut u16).add(r * cols);
        let b_side = (ba as *const f32).add((side * 2) * cols);
        let dbg_row = if dbg_ptr != 0 {
            (dbg_ptr as *mut f32).add(r * cols)
        } else {
            std::ptr::null_mut()
        };
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            df2_side_conv_row_to_f16_avx(
                kc_row,
                b_side,
                cur_row,
                prev_row,
                y_row,
                d_row,
                cols,
                sg as *const f32,
                dbg_row,
            );
            return;
        }
        // scalar fallback
        for g in 0..128usize {
            let k0 = *kc_row.add(g);
            let k1 = *kc_row.add(128 + g);
            let b0 = b_side.add(g * 16);
            let b1 = b_side.add(cols + g * 16);
            let c0 = g * 16;
            for cc in 0..16usize {
                let c = c0 + cc;
                let mut v = (*b0.add(cc) + k0) * *cur_row.add(c);
                if !prev_row.is_null() {
                    v += (*b1.add(cc) + k1) * *prev_row.add(c);
                }
                *y_row.add(c) = v;
                if !dbg_row.is_null() {
                    *dbg_row.add(c) = v;
                }
            }
        }
        let yr = std::slice::from_raw_parts(y_row, cols);
        let dr = std::slice::from_raw_parts_mut(d_row, cols);
        if sg != 0 {
            let s = std::slice::from_raw_parts(sg as *const f32, cols);
            fwht64_signed_f32_to_f16(yr, s, dr);
        } else {
            f32_to_f16_slice(yr, dr);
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
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn df2_out_conv_res_norm_row_avx(
    kc_row: *const f32,
    base: *const f32,
    o_row: *const f32,
    o_prev: *const f32,
    h_row: *mut f32,
    norm_w: *const f32,
    eps: f32,
    x_row: *mut f32,
    cols: usize,
    dbg_row: *mut f32,
) {
    // y=0: conv output (side=1 taps are kc[256+g], kc[384+g]).
    for g in 0..128usize {
        let k0 = *kc_row.add(256 + g);
        let k1 = *kc_row.add(384 + g);
        let b0 = base.add(g * 16);
        let b1 = base.add(cols + g * 16);
        let c0 = g * 16;
        let k0v = _mm256_set1_ps(k0);
        let k1v = _mm256_set1_ps(k1);
        for cc in [0usize, 8] {
            let a0 = _mm256_add_ps(_mm256_loadu_ps(b0.add(cc)), k0v);
            let ov = _mm256_loadu_ps(o_row.add(c0 + cc));
            let mut v = _mm256_mul_ps(a0, ov);
            if !o_prev.is_null() {
                let a1 = _mm256_add_ps(_mm256_loadu_ps(b1.add(cc)), k1v);
                let pv = _mm256_loadu_ps(o_prev.add(c0 + cc));
                v = _mm256_add_ps(v, _mm256_mul_ps(a1, pv));
            }
            if !dbg_row.is_null() {
                _mm256_storeu_ps(dbg_row.add(c0 + cc), v);
            }
            let hv = _mm256_loadu_ps(h_row.add(c0 + cc));
            _mm256_storeu_ps(h_row.add(c0 + cc), _mm256_add_ps(hv, v));
        }
    }
    // RMSNorm of updated h row into x row (matches rmsnorm_f32 AVX order).
    let mut acc = _mm256_setzero_ps();
    let mut c = 0usize;
    while c + 8 <= cols {
        let v = _mm256_loadu_ps(h_row.add(c));
        acc = _mm256_fmadd_ps(v, v, acc);
        c += 8;
    }
    let mut sum = hsum256_ps(acc);
    while c < cols {
        let v = *h_row.add(c);
        sum += v * v;
        c += 1;
    }
    let inv = 1.0 / (sum / cols as f32 + eps).sqrt();
    let iv = _mm256_set1_ps(inv);
    c = 0;
    while c + 8 <= cols {
        let hv = _mm256_loadu_ps(h_row.add(c));
        let wv = _mm256_loadu_ps(norm_w.add(c));
        _mm256_storeu_ps(x_row.add(c), _mm256_mul_ps(_mm256_mul_ps(hv, iv), wv));
        c += 8;
    }
    while c < cols {
        *x_row.add(c) = *h_row.add(c) * inv * *norm_w.add(c);
        c += 1;
    }
}

/// Fused DFlash2 output-side conv + residual add into `h` + norm into `x`.
/// `base` holds the two taps of this side, `kc` both sides.
///
/// # Safety
/// Raw pointers must cover the rows and columns described by the other arguments
/// and must not alias each other.
#[allow(clippy::too_many_arguments)]
pub unsafe fn df2_out_conv_res_norm(
    kc: *const f32,
    m: usize,
    base: *const f32,
    o: *const f32,
    cols: usize,
    h: *mut f32,
    norm_w: &[f32],
    eps: f32,
    x: *mut f32,
    mut dbg_out: Option<&mut [f32]>,
) {
    let ka = kc as usize;
    let ba = base as usize;
    let oa = o as usize;
    let ha = h as usize;
    let wa = norm_w.as_ptr() as usize;
    let xa = x as usize;
    let dbg_ptr = dbg_out
        .as_deref_mut()
        .map(|s| s.as_mut_ptr() as usize)
        .unwrap_or(0);
    let row_fn = |r: usize| unsafe {
        let kc_row = (ka as *const f32).add(r * 512);
        let o_row = (oa as *const f32).add(r * cols);
        let o_prev = if r > 0 {
            (oa as *const f32).add((r - 1) * cols)
        } else {
            std::ptr::null()
        };
        let h_row = (ha as *mut f32).add(r * cols);
        let x_row = (xa as *mut f32).add(r * cols);
        let dbg_row = if dbg_ptr != 0 {
            (dbg_ptr as *mut f32).add(r * cols)
        } else {
            std::ptr::null_mut()
        };
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            df2_out_conv_res_norm_row_avx(
                kc_row,
                ba as *const f32,
                o_row,
                o_prev,
                h_row,
                wa as *const f32,
                eps,
                x_row,
                cols,
                dbg_row,
            );
            return;
        }
        for g in 0..128usize {
            let k0 = *kc_row.add(256 + g);
            let k1 = *kc_row.add(384 + g);
            let b0 = (ba as *const f32).add(g * 16);
            let b1 = (ba as *const f32).add(cols + g * 16);
            let c0 = g * 16;
            for cc in 0..16usize {
                let c = c0 + cc;
                let mut v = (*b0.add(cc) + k0) * *o_row.add(c);
                if !o_prev.is_null() {
                    v += (*b1.add(cc) + k1) * *o_prev.add(c);
                }
                if !dbg_row.is_null() {
                    *dbg_row.add(c) = v;
                }
                *h_row.add(c) += v;
            }
        }
        let mut sum = 0f32;
        for c in 0..cols {
            let v = *h_row.add(c);
            sum += v * v;
        }
        let inv = 1.0 / (sum / cols as f32 + eps).sqrt();
        for c in 0..cols {
            *x_row.add(c) = *h_row.add(c) * inv * *norm_w.get_unchecked(c);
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

/// Fused ancestor-table conv * C_f16 -> optional H64s FWHT -> f16.
///
/// # Safety
/// Raw pointers must cover the rows and columns described by the other arguments
/// and must not alias each other.
#[allow(clippy::too_many_arguments)]
pub unsafe fn conv_ancestor_fused_to_f16(
    gated_rows: &[f32],
    rows: usize,
    cols: usize,
    w_soa: &[f32],
    idx: &[[i32; CONV_KERNEL]],
    c_f16: *const u16,
    c_stride: usize,
    signs: Option<&[f32]>,
    dst: *mut u16,
    y_tmp: *mut f32,
) {
    let nodes = idx.len();
    assert!(gated_rows.len() >= rows * cols && w_soa.len() >= CONV_KERNEL * cols);
    let ga = gated_rows.as_ptr() as usize;
    let wa = w_soa.as_ptr() as usize;
    let ia = idx.as_ptr() as usize;
    let ca = c_f16 as usize;
    let da = dst as usize;
    let ya = y_tmp as usize;
    let sg_addr = signs.map(|s| s.as_ptr() as usize).unwrap_or(0);
    let row_fn = |n: usize| unsafe {
        let y_row = (ya as *mut f32).add(n * cols);
        let d_row = (da as *mut u16).add(n * cols);
        let c_row = (ca as *const u16).add(n * c_stride);
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            conv_anc_row_fused_avx(
                ga as *const f32,
                rows,
                wa as *const f32,
                (ia as *const i32).add(n * CONV_KERNEL),
                c_row,
                y_row,
                cols,
            );
        } else {
            for c in 0..cols {
                let mut acc = 0f32;
                for k in 0..CONV_KERNEL {
                    let r = idx[n][k];
                    if r >= 0 && (r as usize) < rows {
                        acc += w_soa[k * cols + c] * gated_rows[r as usize * cols + c];
                    }
                }
                *y_row.add(c) = acc * f16_to_f32(*c_row.add(c));
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            for c in 0..cols {
                let mut acc = 0f32;
                for k in 0..CONV_KERNEL {
                    let r = idx[n][k];
                    if r >= 0 && (r as usize) < rows {
                        acc += w_soa[k * cols + c] * gated_rows[r as usize * cols + c];
                    }
                }
                *y_row.add(c) = acc * f16_to_f32(*c_row.add(c));
            }
        }
        if sg_addr != 0 {
            let sg = std::slice::from_raw_parts(sg_addr as *const f32, cols);
            let yr = std::slice::from_raw_parts(y_row, cols);
            let dr = std::slice::from_raw_parts_mut(d_row, cols);
            fwht64_signed_f32_to_f16(yr, sg, dr);
        } else {
            let yr = std::slice::from_raw_parts(y_row, cols);
            let dr = std::slice::from_raw_parts_mut(d_row, cols);
            f32_to_f16_slice(yr, dr);
        }
    };
    if nodes >= 8 && num_cpu_threads() > 1 {
        parallel_for(nodes, row_fn);
    } else {
        for n in 0..nodes {
            row_fn(n);
        }
    }
}

/// Ancestor-table short-conv helper for DFlash2 tree verification (Milestone 2).
/// For each node `n`, `idx[n][k]` is the row index into `gated_rows` holding
/// the gated input for tap `k` (`k=0` oldest `t-6` ... `k=6` current `t`), or
/// `-1` for zero padding. `gated_rows` is `[rows, cols]` f32 and `out` is
/// `[nodes, cols]` f32.
pub fn short_conv_ancestor(
    gated_rows: &[f32],
    rows: usize,
    cols: usize,
    w_soa: &[f32],
    idx: &[[i32; CONV_KERNEL]],
    out: &mut [f32],
) {
    let nodes = idx.len();
    assert!(gated_rows.len() >= rows * cols);
    assert!(out.len() >= nodes * cols);
    assert!(w_soa.len() >= CONV_KERNEL * cols);
    let avx = has_avx2_fma();
    let _ = avx;
    for n in 0..nodes {
        let o = &mut out[n * cols..(n + 1) * cols];
        o.fill(0.0);
        for k in 0..CONV_KERNEL {
            let r = idx[n][k];
            if r < 0 || (r as usize) >= rows {
                continue;
            }
            let g = &gated_rows[(r as usize) * cols..((r as usize) + 1) * cols];
            let w = &w_soa[k * cols..(k + 1) * cols];
            #[cfg(target_arch = "x86_64")]
            if has_avx2_fma() {
                unsafe {
                    let mut c = 0usize;
                    let op = o.as_mut_ptr();
                    while c + 8 <= cols {
                        let ov = _mm256_loadu_ps(op.add(c));
                        let wv = _mm256_loadu_ps(w.as_ptr().add(c));
                        let gv = _mm256_loadu_ps(g.as_ptr().add(c));
                        _mm256_storeu_ps(op.add(c), _mm256_fmadd_ps(wv, gv, ov));
                        c += 8;
                    }
                    while c < cols {
                        *op.add(c) += w[c] * g[c];
                        c += 1;
                    }
                }
                continue;
            }
            for c in 0..cols {
                o[c] += w[c] * g[c];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_conv_matches_golden() {
        let wc = [
            0.1f32, 0.2, -0.1, 0.05, 0.3, -0.2, 0.4, -0.3, 0.1, 0.2, -0.05, 0.15, 0.25,
            -0.1,
        ];
        let mut w_soa = vec![0f32; 7 * 2];
        conv_weight_to_soa(&wc, 2, &mut w_soa);
        let hist = [
            1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ];
        let gated = [13.0f32, 14.0, 15.0, 16.0, 17.0, 18.0];
        let want = [[6.25f32, 3.7], [7.75, 4.2], [9.25, 4.7]];
        let mut state = hist.to_vec();
        let mut out = vec![0f32; 6];
        short_conv_chunk(&gated, 3, &w_soa, &mut state, &mut out, 2);
        for t in 0..3 {
            for c in 0..2 {
                assert!(
                    (out[t * 2 + c] - want[t][c]).abs() < 1e-4,
                    "conv[{t},{c}]={}",
                    out[t * 2 + c]
                );
            }
        }
        let want_state = [7.0f32, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0];
        assert_eq!(&state[..], &want_state);
        // single-step decode from the original history: first token matches
        let mut state2 = hist.to_vec();
        let mut out1 = vec![0f32; 2];
        short_conv_step(&gated[..2], &w_soa, &mut state2, &mut out1, 2);
        assert!((out1[0] - 6.25).abs() < 1e-4 && (out1[1] - 3.7).abs() < 1e-4);
        // ancestor-table helper: chain rows [hist 0..6, gated 0..3], node t picks
        // taps t..t+6 (7 rows), and zero-padding for missing rows.
        let mut all = Vec::new();
        all.extend_from_slice(&hist);
        all.extend_from_slice(&gated);
        let idx: Vec<[i32; 7]> = vec![
            [0, 1, 2, 3, 4, 5, 6],
            [1, 2, 3, 4, 5, 6, 7],
            [2, 3, 4, 5, 6, 7, 8],
        ];
        let mut out_tree = vec![0f32; 9 * 2];
        short_conv_ancestor(&all, 9, 2, &w_soa, &idx, &mut out_tree);
        for t in 0..3 {
            for c in 0..2 {
                assert!((out_tree[t * 2 + c] - want[t][c]).abs() < 1e-4);
            }
        }
        // padded row: only current tap (index -1 for old taps)
        let idx_pad: Vec<[i32; 7]> = vec![[-1, -1, -1, -1, -1, -1, 6]];
        let mut out_pad = vec![0f32; 2];
        short_conv_ancestor(&all, 9, 2, &w_soa, &idx_pad, &mut out_pad);
        for c in 0..2 {
            assert!((out_pad[c] - w_soa[6 * 2 + c] * gated[c]).abs() < 1e-5);
        }
    }

    /// Both DFlash2 kernels against the definition: channel `c` of row `r` is
    /// `(base0 + k0) x[r] + (base1 + k1) x[r - 1]`, with kernels per group of 16
    /// channels and no predecessor for row 0.
    #[test]
    fn dynamic_two_tap_grouped_conv() {
        use crate::testutil::synth;
        let (m, cols) = (3usize, 2048usize);
        let (kc, base, x) = (synth(m * 512, 1), synth(4 * cols, 2), synth(m * cols, 3));
        let conv = |side: usize, r: usize, c: usize| {
            let tap = |t: usize| base[(side * 2 + t) * cols + c] + kc[r * 512 + side * 256 + t * 128 + c / 16];
            tap(0) * x[r * cols + c] + if r > 0 { tap(1) * x[(r - 1) * cols + c] } else { 0.0 }
        };
        let (mut half, mut tmp) = (vec![0u16; m * cols], vec![0f32; m * cols]);
        unsafe {
            let (kc, base, x) = (kc.as_ptr(), base.as_ptr(), x.as_ptr());
            df2_side_conv_to_f16(kc, m, base, 0, x, cols, None, half.as_mut_ptr(), tmp.as_mut_ptr(), None);
        }
        for (i, &got) in half.iter().enumerate() {
            let want = conv(0, i / cols, i % cols);
            assert!((f16_to_f32(got) - want).abs() <= 1e-3 * want.abs().max(1.0), "input side, value {i}");
        }

        let (h0, w) = (synth(m * cols, 4), synth(cols, 5));
        let (mut h, mut normed) = (h0.clone(), vec![0f32; m * cols]);
        unsafe {
            let (kc, base, x) = (kc.as_ptr(), base.as_ptr(), x.as_ptr());
            df2_out_conv_res_norm(kc, m, base.add(2 * cols), x, cols, h.as_mut_ptr(), &w, 1e-5, normed.as_mut_ptr(), None);
        }
        for r in 0..m {
            let row: Vec<f32> = (0..cols).map(|c| h0[r * cols + c] + conv(1, r, c)).collect();
            let rms = (row.iter().map(|v| v * v).sum::<f32>() / cols as f32 + 1e-5).sqrt();
            for c in 0..cols {
                assert!((h[r * cols + c] - row[c]).abs() < 1e-4, "residual {r},{c}");
                assert!((normed[r * cols + c] - row[c] / rms * w[c]).abs() < 1e-4, "norm {r},{c}");
            }
        }
    }
}
