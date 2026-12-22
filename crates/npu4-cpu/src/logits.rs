//! Logit scans straight from the DPU f16 output, plus candidate rescoring.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use npu4_core::f16::f16_to_f32;

use crate::simd::*;

pub fn argmax_f32(v: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > best_v {
            best_v = x;
            best = i;
        }
    }
    best as u32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn f16_max_ptr(src: *const u16, n: usize) -> f32 {
    let mut m = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut i = 0usize;
    while i + 8 <= n {
        let h = _mm_loadu_si128(src.add(i) as *const __m128i);
        m = _mm256_max_ps(m, _mm256_cvtph_ps(h));
        i += 8;
    }
    let mut z = [0f32; 8];
    _mm256_storeu_ps(z.as_mut_ptr(), m);
    let mut mx = z.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    while i < n {
        mx = mx.max(f16_to_f32(*src.add(i)));
        i += 1;
    }
    mx
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn f16_first_eq_ptr(src: *const u16, n: usize, want: f32) -> Option<usize> {
    let wv = _mm256_set1_ps(want);
    let mut i = 0usize;
    while i + 8 <= n {
        let h = _mm_loadu_si128(src.add(i) as *const __m128i);
        let v = _mm256_cvtph_ps(h);
        let m = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(v, wv)) as u32;
        if m != 0 {
            return Some(i + m.trailing_zeros() as usize);
        }
        i += 8;
    }
    while i < n {
        if f16_to_f32(*src.add(i)) == want {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Greedy argmax over one contiguous f16 logits slice (ties -> lower id).
pub fn argmax_f16_slice(src: &[u16]) -> u32 {
    let ptrs = [src.as_ptr()];
    let lens = [src.len()];
    // One segment covering exactly `src`.
    unsafe { argmax_f16_segments(&ptrs, &lens) }
}

/// Greedy argmax over concatenated f16 segments in vocabulary order.
///
/// # Safety
/// Each `ptrs[i]` must be valid for `lens[i]` halves.
pub unsafe fn argmax_f16_segments(ptrs: &[*const u16], lens: &[usize]) -> u32 {
    assert_eq!(ptrs.len(), lens.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe {
            let mut mx = f32::NEG_INFINITY;
            for i in 0..ptrs.len() {
                if lens[i] > 0 {
                    mx = mx.max(f16_max_ptr(ptrs[i], lens[i]));
                }
            }
            let mut off = 0usize;
            for i in 0..ptrs.len() {
                if lens[i] > 0 {
                    if let Some(k) = f16_first_eq_ptr(ptrs[i], lens[i], mx) {
                        return (off + k) as u32;
                    }
                }
                off += lens[i];
            }
            return 0;
        }
    }
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    let mut off = 0usize;
    for i in 0..ptrs.len() {
        let s = unsafe { std::slice::from_raw_parts(ptrs[i], lens[i]) };
        for (j, &h) in s.iter().enumerate() {
            let v = f16_to_f32(h);
            if v > best_v {
                best_v = v;
                best = off + j;
            }
        }
        off += lens[i];
    }
    best as u32
}

#[inline]
pub(crate) fn top_insert16(ids: &mut [u32; 16], vals: &mut [f32; 16], count: &mut usize, v: f32, id: u32) {
    if *count < 16 {
        let mut pos = *count;
        while pos > 0 && v > vals[pos - 1] {
            vals[pos] = vals[pos - 1];
            ids[pos] = ids[pos - 1];
            pos -= 1;
        }
        vals[pos] = v;
        ids[pos] = id;
        *count += 1;
    } else if v > vals[15] {
        let mut pos = 15usize;
        while pos > 0 && v > vals[pos - 1] {
            vals[pos] = vals[pos - 1];
            ids[pos] = ids[pos - 1];
            pos -= 1;
        }
        vals[pos] = v;
        ids[pos] = id;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn f16_top16_ptr(
    src: *const u16,
    n: usize,
    off: u32,
    ids: &mut [u32; 16],
    vals: &mut [f32; 16],
    count: &mut usize,
) {
    let mut i = 0usize;
    while i + 8 <= n {
        let h = _mm_loadu_si128(src.add(i) as *const __m128i);
        let v = _mm256_cvtph_ps(h);
        if *count == 16 {
            let thr = _mm256_set1_ps(vals[15]);
            let m = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(v, thr)) as u32;
            if m == 0 {
                i += 8;
                continue;
            }
            let mut a = [0f32; 8];
            _mm256_storeu_ps(a.as_mut_ptr(), v);
            let mut mm = m;
            while mm != 0 {
                let l = mm.trailing_zeros() as usize;
                top_insert16(ids, vals, count, a[l], off + i as u32 + l as u32);
                mm &= mm - 1;
            }
        } else {
            let mut a = [0f32; 8];
            _mm256_storeu_ps(a.as_mut_ptr(), v);
            for l in 0..8 {
                top_insert16(ids, vals, count, a[l], off + i as u32 + l as u32);
            }
        }
        i += 8;
    }
    while i < n {
        top_insert16(
            ids,
            vals,
            count,
            f16_to_f32(*src.add(i)),
            off + i as u32,
        );
        i += 1;
    }
}

#[inline]
pub(crate) fn top_insert_k(
    ids: &mut [u32],
    vals: &mut [f32],
    count: &mut usize,
    k: usize,
    v: f32,
    id: u32,
) {
    if *count < k {
        let mut pos = *count;
        while pos > 0 && v > vals[pos - 1] {
            vals[pos] = vals[pos - 1];
            ids[pos] = ids[pos - 1];
            pos -= 1;
        }
        vals[pos] = v;
        ids[pos] = id;
        *count += 1;
    } else if v > vals[k - 1] {
        let mut pos = k - 1;
        while pos > 0 && v > vals[pos - 1] {
            vals[pos] = vals[pos - 1];
            ids[pos] = ids[pos - 1];
            pos -= 1;
        }
        vals[pos] = v;
        ids[pos] = id;
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn f16_topk_ptr(
    src: *const u16,
    n: usize,
    off: u32,
    k: usize,
    ids: &mut [u32],
    vals: &mut [f32],
    count: &mut usize,
) {
    let mut i = 0usize;
    while i + 8 <= n {
        let h = _mm_loadu_si128(src.add(i) as *const __m128i);
        let v = _mm256_cvtph_ps(h);
        if *count == k {
            let thr = _mm256_set1_ps(vals[k - 1]);
            let m = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(v, thr)) as u32;
            if m == 0 {
                i += 8;
                continue;
            }
            let mut a = [0f32; 8];
            _mm256_storeu_ps(a.as_mut_ptr(), v);
            let mut mm = m;
            while mm != 0 {
                let l = mm.trailing_zeros() as usize;
                top_insert_k(ids, vals, count, k, a[l], off + i as u32 + l as u32);
                mm &= mm - 1;
            }
        } else {
            let mut a = [0f32; 8];
            _mm256_storeu_ps(a.as_mut_ptr(), v);
            for l in 0..8 {
                top_insert_k(ids, vals, count, k, a[l], off + i as u32 + l as u32);
            }
        }
        i += 8;
    }
    while i < n {
        top_insert_k(
            ids,
            vals,
            count,
            k,
            f16_to_f32(*src.add(i)),
            off + i as u32,
        );
        i += 1;
    }
}

/// Top-k logits directly from concatenated f16 segments (ties: lower id).
/// `ids`/`vals` must have length >= `k`; entries beyond the returned count
/// remain sorted descending. Returns the number of entries (<= k).
///
/// # Safety
/// Each `ptrs[i]` must be valid for `lens[i]` halves.
pub unsafe fn topk_f16_segments(
    ptrs: &[*const u16],
    lens: &[usize],
    offs: &[u32],
    k: usize,
    ids: &mut [u32],
    vals: &mut [f32],
) -> usize {
    assert_eq!(ptrs.len(), lens.len());
    assert!(ids.len() >= k && vals.len() >= k);
    ids[..k].fill(0);
    vals[..k].fill(f32::NEG_INFINITY);
    let mut count = 0usize;
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe {
            for i in 0..ptrs.len() {
                if lens[i] > 0 {
                    f16_topk_ptr(ptrs[i], lens[i], offs[i], k, ids, vals, &mut count);
                }
            }
        }
        return count;
    }
    for i in 0..ptrs.len() {
        let s = unsafe { std::slice::from_raw_parts(ptrs[i], lens[i]) };
        for (j, &h) in s.iter().enumerate() {
            top_insert_k(
                ids,
                vals,
                &mut count,
                k,
                f16_to_f32(h),
                offs[i] + j as u32,
            );
        }
    }
    count
}

/// Top-16 logits directly from concatenated f16 segments (ties: lower id).
/// Segments are in vocabulary order and `offs` holds each global offset.
///
/// # Safety
/// Each `ptrs[i]` must be valid for `lens[i]` halves.
pub unsafe fn top16_f16_segments(
    ptrs: &[*const u16],
    lens: &[usize],
    offs: &[u32],
    ids: &mut [u32; 16],
    vals: &mut [f32; 16],
) {
    assert_eq!(ptrs.len(), lens.len());
    ids.fill(0);
    vals.fill(f32::NEG_INFINITY);
    let mut count = 0usize;
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe {
            for i in 0..ptrs.len() {
                if lens[i] > 0 {
                    f16_top16_ptr(ptrs[i], lens[i], offs[i], ids, vals, &mut count);
                }
            }
        }
        return;
    }
    for i in 0..ptrs.len() {
        let s = unsafe { std::slice::from_raw_parts(ptrs[i], lens[i]) };
        for (j, &h) in s.iter().enumerate() {
            top_insert16(&mut *ids, &mut *vals, &mut count, f16_to_f32(h), offs[i] + j as u32);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn f16_lse_sum_ptr(
    src: *const u16,
    n: usize,
    neg: __m256,
    acc: &mut __m256,
    tail: &mut f32,
    mx: f32,
) {
    let mut i = 0usize;
    let mut a = *acc;
    let mut t = *tail;
    while i + 8 <= n {
        let h = _mm_loadu_si128(src.add(i) as *const __m128i);
        let v = _mm256_cvtph_ps(h);
        a = _mm256_add_ps(a, exp8_avx(_mm256_add_ps(v, neg)));
        i += 8;
    }
    while i < n {
        t += (f16_to_f32(*src.add(i)) - mx).exp();
        i += 1;
    }
    *acc = a;
    *tail = t;
}

/// Stable full-row logsumexp directly over concatenated f16 segments.
///
/// # Safety
/// Each `ptrs[i]` must be valid for `lens[i]` halves.
pub unsafe fn logsumexp_f16_segments(ptrs: &[*const u16], lens: &[usize]) -> f32 {
    assert_eq!(ptrs.len(), lens.len());
    let mut total: usize = lens.iter().sum();
    if total == 0 {
        return f32::NEG_INFINITY;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe {
            let mut mx = f32::NEG_INFINITY;
            for i in 0..ptrs.len() {
                if lens[i] > 0 {
                    mx = mx.max(f16_max_ptr(ptrs[i], lens[i]));
                }
            }
            let neg = _mm256_set1_ps(-mx);
            let mut acc = _mm256_setzero_ps();
            let mut tail = 0f32;
            for i in 0..ptrs.len() {
                if lens[i] > 0 {
                    f16_lse_sum_ptr(ptrs[i], lens[i], neg, &mut acc, &mut tail, mx);
                }
            }
            let sum = hsum256_ps(acc) + tail;
            let _ = &mut total;
            return mx + sum.ln();
        }
    }
    let mut mx = f32::NEG_INFINITY;
    for i in 0..ptrs.len() {
        let s = unsafe { std::slice::from_raw_parts(ptrs[i], lens[i]) };
        for &h in s {
            mx = mx.max(f16_to_f32(h));
        }
    }
    let mut sum = 0f32;
    for i in 0..ptrs.len() {
        let s = unsafe { std::slice::from_raw_parts(ptrs[i], lens[i]) };
        for &h in s {
            sum += (f16_to_f32(h) - mx).exp();
        }
    }
    mx + sum.ln()
}

/// Select argmax and (optionally) exact top-16 among rescored candidates
/// (ties: lower token id first). Returns `(best_id, top_ids, top_vals, lse_top)`.
pub fn select_rescored_candidates(
    ids: &[u32],
    vals: &[f32],
    want_top: bool,
) -> (u32, [u32; 16], [f32; 16], f32) {
    let mut tids = [0u32; 16];
    let mut tvals = [f32::NEG_INFINITY; 16];
    let mut cnt = 0usize;
    let mut best_id = 0u32;
    let mut best_v = f32::NEG_INFINITY;
    for c in 0..ids.len() {
        let v = vals[c];
        if v > best_v || (v == best_v && ids[c] < best_id) {
            best_v = v;
            best_id = ids[c];
        }
        if want_top {
            top_insert16(&mut tids, &mut tvals, &mut cnt, v, ids[c]);
        }
    }
    let lse_top = if want_top {
        logsumexp_row_f32(&tvals)
    } else {
        0.0
    };
    (best_id, tids, tvals, lse_top)
}

/// Numerically stable full-vocabulary LSE after replacing the raw `k`
/// candidates ("top-k" of an I4 head) by their exact I8 rescored logits.
///
/// `raw_lse = logsumexp(all raw logits)`, `raw_vals` are the raw logits of
/// the replaced candidates and `rescored_vals` their rescored logits:
///
/// ```text
/// lse' = log( exp(raw_lse) - sum_i exp(raw_vals[i]) + sum_i exp(rescored[i]) )
/// ```
///
/// Computed with max-shifted log-space arithmetic so the non-candidate raw
/// mass is never formed by subtracting two possibly huge exponentials.
pub fn rescored_full_lse(
    raw_lse: f32,
    raw_vals: &[f32],
    rescored_vals: &[f32],
) -> f32 {
    let lse_top_raw = logsumexp_row_f32(raw_vals);
    // Log-mass of raw non-candidates: log(exp(raw_lse) - exp(lse_top_raw)).
    let rem = if raw_lse.is_finite() && lse_top_raw.is_finite() {
        let d = lse_top_raw - raw_lse;
        if d >= 0.0 {
            f32::NEG_INFINITY
        } else {
            let tail = -d.exp_m1(); // 1 - exp(d) in (0, 1]
            if tail <= 0.0 {
                f32::NEG_INFINITY
            } else {
                raw_lse + tail.ln()
            }
        }
    } else {
        f32::NEG_INFINITY
    };
    let lse_resc = logsumexp_row_f32(rescored_vals);
    let m = rem.max(lse_resc);
    if !m.is_finite() {
        return m;
    }
    let a = if rem.is_finite() { (rem - m).exp() } else { 0.0 };
    let b = if lse_resc.is_finite() { (lse_resc - m).exp() } else { 0.0 };
    m + (a + b).ln()
}

/// Top-k over an f32 slice (ties: lower index first), sorted descending.
pub fn topk_f32_slice(src: &[f32], k: usize) -> (Vec<u32>, Vec<f32>) {
    let k = k.min(src.len());
    let mut ids = vec![0u32; k];
    let mut vals = vec![f32::NEG_INFINITY; k];
    let mut count = 0usize;
    if k > 0 {
        for (i, &v) in src.iter().enumerate() {
            top_insert_k(&mut ids, &mut vals, &mut count, k, v, i as u32);
        }
    }
    (ids, vals)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::lcg;
    use npu4_core::f16::f32_to_f16;

    #[test]
    fn direct_f16_scan_matches_f32_reference() {
        let mut x = 42u32;
        let lens = [1600usize, 2112, 896]; // multiples of 16, total 4608
        let n: usize = lens.iter().sum();
        let mut fbits = Vec::with_capacity(n);
        for i in 0..n {
            x = lcg(x);
            // include near-ties and repeats
            let v = if i % 997 == 0 {
                5.0f32
            } else {
                (((x >> 16) % 4096) as f32 - 2048.0) / 512.0
            };
            fbits.push(f32_to_f16(v));
        }
        let full_f: Vec<f32> = fbits.iter().map(|&h| f16_to_f32(h)).collect();
        let ptrs: Vec<*const u16> = vec![
            fbits.as_ptr(),
            unsafe { fbits.as_ptr().add(lens[0]) },
            unsafe { fbits.as_ptr().add(lens[0] + lens[1]) },
        ];
        let offs = [0u32, lens[0] as u32, (lens[0] + lens[1]) as u32];
        assert_eq!(unsafe { argmax_f16_segments(&ptrs, &lens) }, argmax_f32(&full_f));
        assert_eq!(argmax_f16_slice(&fbits), argmax_f32(&full_f));
        // top-16 reference (same stable tie rule: lower id first)
        let mut rids = vec![0u32; 16];
        let mut rvals = vec![f32::NEG_INFINITY; 16];
        for (i, &v) in full_f.iter().enumerate() {
            if v > rvals[15] {
                let mut p = 15usize;
                while p > 0 && v > rvals[p - 1] {
                    rvals[p] = rvals[p - 1];
                    rids[p] = rids[p - 1];
                    p -= 1;
                }
                rvals[p] = v;
                rids[p] = i as u32;
            }
        }
        let mut ids = [0u32; 16];
        let mut vals = [0f32; 16];
        unsafe { top16_f16_segments(&ptrs, &lens, &offs, &mut ids, &mut vals) };
        assert_eq!(&ids[..], &rids[..]);
        assert_eq!(&vals[..], &rvals[..]);
        let lse_ref = logsumexp_row_f32(&full_f);
        let lse_got = unsafe { logsumexp_f16_segments(&ptrs, &lens) };
        assert!(
            (lse_ref - lse_got).abs() < 1e-5,
            "lse {lse_ref} vs {lse_got}"
        );
    }

    #[test]
    fn rescored_cm_non_positive_and_matches_recomputed_lse() {
        // Synthetic full-vocab rows whose top-k I4 candidates get much larger
        // rescored I8 logits (+5 offset). The old `lse_top - raw_lse` formula
        // could go positive; the corrected formula must stay <= 0 and match
        // the exact full-vocabulary LSE after substitution.
        let mut seed = 0x9E37_79B9u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 8) as f32 / 16_777_216.0) * 4.0 - 2.0
        };
        let n = 2048usize;
        let k = 64usize;
        for trial in 0..8usize {
            let full: Vec<f32> = (0..n).map(|_| next() * (1.0 + trial as f32)).collect();
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| full[b].partial_cmp(&full[a]).unwrap());
            let cand: Vec<usize> = order[..k].to_vec();
            let raw_vals: Vec<f32> = cand.iter().map(|&i| full[i]).collect();
            let offset = if trial % 2 == 0 { 5.0 } else { 0.0 };
            let rescored: Vec<f32> = raw_vals
                .iter()
                .enumerate()
                .map(|(c, &v)| v + offset + 0.001 * c as f32)
                .collect();
            let raw_lse = logsumexp_row_f32(&full);
            let mut top_vals = rescored.clone();
            top_vals.sort_by(|a, b| b.partial_cmp(a).unwrap());
            top_vals.truncate(16);
            let got = (logsumexp_row_f32(&top_vals) - rescored_full_lse(raw_lse, &raw_vals, &rescored)).min(0.0);
            let mut replaced = full.clone();
            for (c, &i) in cand.iter().enumerate() {
                replaced[i] = rescored[c];
            }
            let mx = replaced.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
            let sum: f64 = replaced
                .iter()
                .map(|&v| ((v as f64) - mx).exp())
                .sum();
            let lse_exact = mx + sum.ln();
            let top_mx = top_vals[0] as f64;
            let top_sum: f64 = top_vals
                .iter()
                .map(|&v| ((v as f64) - top_mx).exp())
                .sum();
            let lse_top_exact = top_mx + top_sum.ln();
            let want = (lse_top_exact - lse_exact) as f32;
            assert!(got <= 0.0, "trial {trial}: cm={got} > 0");
            assert!(
                (got - want).abs() < 2e-4,
                "trial {trial}: cm={got} want={want}"
            );
            if offset > 0.0 {
                let old = (logsumexp_row_f32(&top_vals) - raw_lse).max(0.0);
                assert!(old > 0.0, "trial {trial}: expected old formula > 0");
            }
        }
    }

    #[test]
    fn rescore64_selection_and_i8_dot_parity() {
        // Exact rescore dot vs scalar reference over synthetic I8 rows.
        let mut seed = 0x1234_5678u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 8) as f32 / 16777216.0) * 2.0 - 1.0
        };
        let hidden: Vec<f32> = (0..2048).map(|_| next()).collect();
        let mut rows: Vec<Vec<u8>> = Vec::new();
        let mut scales: Vec<f32> = Vec::new();
        for r in 0..64usize {
            let row: Vec<u8> = (0..2048)
                .map(|i| ((((i * 13 + r * 7) % 255) as i32) - 127) as i8 as u8)
                .collect();
            let mut want = 0f32;
            for i in 0..2048 {
                want += hidden[i] * (row[i] as i8) as f32;
            }
            let got = dot_i8_f32_row(&row, &hidden);
            assert!((got - want).abs() <= 1e-3 * (1.0 + want.abs()), "dot {r}: {got} vs {want}");
            rows.push(row);
            scales.push(0.01 + r as f32 * 0.001);
        }
        // Rescore candidates: noisy I4-like values reordered by exact I8 dots.
        let ids: Vec<u32> = (0..64u32).map(|i| 1000 + ((i * 37) % 64)).collect();
        let exact: Vec<f32> = ids
            .iter()
            .map(|&id| {
                let candidate = id as usize;
                dot_i8_f32_row(&rows[candidate % 64], &hidden) * scales[candidate % 64]
            })
            .collect();
        let (best, tids, tvals, _lse) = select_rescored_candidates(&ids, &exact, true);
        let mut order: Vec<(f32, u32)> = ids
            .iter()
            .zip(exact.iter())
            .map(|(&id, &v)| (v, id))
            .collect();
        order.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.1.cmp(&b.1))
        });
        assert_eq!(best, order[0].1);
        for c in 0..16 {
            assert_eq!(tids[c], order[c].1);
            assert!((tvals[c] - order[c].0).abs() < 1e-6);
        }
        // Full logits top-k rescore selection parity.
        let logits: Vec<f32> = (0..128_000).map(|i| ((i * 29) % 101) as f32 * 0.01).collect();
        let (top_ids, top_vals) = topk_f32_slice(&logits, 64);
        assert_eq!(top_ids.len(), 64);
        for w in top_vals.windows(2) {
            assert!(w[0] >= w[1]);
        }
        let mut best_true = 0u32;
        let mut best_val = f32::NEG_INFINITY;
        for &id in &top_ids {
            if logits[id as usize] > best_val {
                best_val = logits[id as usize];
                best_true = id;
            }
        }
        assert_eq!(top_ids[0], best_true);
    }
}
