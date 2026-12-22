//! I8 embedding tables: lookup and exact candidate rescoring.
//!
//! With tied embeddings the same table that embeds tokens also rescores the
//! top candidates of a low-precision (I4) DPU head at full I8 precision.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use crate::mem::copy_to_hugepages;
use crate::pool::parallel_for;
use crate::simd::*;

/// `[vocab, hidden]` signed-I8 codes with one f32 scale per row.
pub struct EmbedTable {
    hidden: usize,
    row_stride: usize,
    data: Vec<u8>,
    scales: Vec<f32>,
}

impl EmbedTable {
    /// Copies `data`, which may be a mapped file.
    pub fn new(hidden: usize, row_stride: usize, data: &[u8], scales: Vec<f32>) -> Result<Self, String> {
        let vocab = scales.len();
        if vocab == 0 || row_stride < hidden || data.len() < (vocab - 1) * row_stride + hidden {
            return Err(format!(
                "bad embedding table: {} bytes for {vocab} rows of {hidden} (stride {row_stride})",
                data.len()
            ));
        }
        Ok(Self { hidden, row_stride, data: copy_to_hugepages(data), scales })
    }

    pub fn vocab(&self) -> usize {
        self.scales.len()
    }

    pub fn hidden(&self) -> usize {
        self.hidden
    }

    fn row(&self, token: u32) -> Option<(&[u8], f32)> {
        let t = token as usize;
        let scale = *self.scales.get(t)?;
        let off = t * self.row_stride;
        Some((&self.data[off..off + self.hidden], scale))
    }

    /// Dequantize one row. Returns false and zero-fills `out` for ids outside
    /// the vocabulary.
    pub fn lookup(&self, token: u32, out: &mut [f32]) -> bool {
        match self.row(token) {
            Some((row, scale)) => {
                dequant_i8_row(row, scale, &mut out[..self.hidden]);
                true
            }
            None => {
                out[..self.hidden].fill(0.0);
                false
            }
        }
    }

    /// Embed `tokens` into `out [tokens.len(), hidden]`.
    pub fn lookup_rows(&self, tokens: &[u32], out: &mut [f32]) {
        assert!(out.len() >= tokens.len() * self.hidden);
        if tokens.len() < 8 {
            for (&t, row) in tokens.iter().zip(out.chunks_exact_mut(self.hidden)) {
                self.lookup(t, row);
            }
            return;
        }
        let addr = out.as_mut_ptr() as usize;
        parallel_for(tokens.len(), |r| {
            // Rows are disjoint and in bounds by the assertion above.
            let row = unsafe {
                std::slice::from_raw_parts_mut((addr as *mut f32).add(r * self.hidden), self.hidden)
            };
            self.lookup(tokens[r], row);
        });
    }

    /// Exact I8 logit of `token` for one normalized hidden row; `-inf` outside
    /// the vocabulary.
    #[inline]
    pub fn logit(&self, token: u32, hidden: &[f32]) -> f32 {
        match self.row(token) {
            Some((row, scale)) => dot_i8_f32_row(row, hidden) * scale,
            None => f32::NEG_INFINITY,
        }
    }

    /// Rescore one hidden row's candidate ids.
    pub fn rescore(&self, hidden: &[f32], ids: &[u32], out: &mut [f32]) {
        for (o, &id) in out.iter_mut().zip(ids) {
            *o = self.logit(id, hidden);
        }
    }

    /// Rescore `ids [m, k]` into `out [m, k]`, rows in parallel. The same pass
    /// evaluates every id of `tail`, for rows `tail.start_row..m`, into
    /// `tail_out [m - start_row, tail.ids.len()]`.
    pub fn rescore_rows(
        &self,
        hidden: &[f32],
        m: usize,
        ids: &[u32],
        k: usize,
        out: &mut [f32],
        tail: RescoreTail,
        tail_out: &mut [f32],
    ) {
        let tk = tail.ids.len();
        let tail_rows = if tk == 0 { 0 } else { m.saturating_sub(tail.start_row) };
        assert!(hidden.len() >= m * self.hidden && ids.len() >= m * k && out.len() >= m * k);
        assert!(tail_out.len() >= tail_rows * tk);
        let oa = out.as_mut_ptr() as usize;
        let ta = tail_out.as_mut_ptr() as usize;
        parallel_for(m, |r| {
            let h = &hidden[r * self.hidden..(r + 1) * self.hidden];
            // Rows are disjoint and in bounds by the assertions above.
            let o = unsafe { std::slice::from_raw_parts_mut((oa as *mut f32).add(r * k), k) };
            self.rescore(h, &ids[r * k..(r + 1) * k], o);
            if tail_rows > 0 && r >= tail.start_row {
                let base = (r - tail.start_row) * tk;
                let o = unsafe { std::slice::from_raw_parts_mut((ta as *mut f32).add(base), tk) };
                self.rescore(h, tail.ids, o);
            }
        });
    }
}

/// Extra ids rescored on rows `start_row..`, shared by all of those rows.
#[derive(Clone, Copy)]
pub struct RescoreTail<'a> {
    pub start_row: usize,
    pub ids: &'a [u32],
}

impl RescoreTail<'_> {
    pub const NONE: RescoreTail<'static> = RescoreTail { start_row: 0, ids: &[] };
}

/// `out = codes * scale` for one packed signed-I8 row.
pub fn dequant_i8_row(data: &[u8], scale: f32, out: &mut [f32]) {
    let n = data.len().min(out.len());
    let (data, out) = (&data[..n], &mut out[..n]);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { dequant_i8_row_avx(data, scale, out) };
        return;
    }
    for (o, &c) in out.iter_mut().zip(data) {
        *o = (c as i8) as f32 * scale;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dequant_i8_row_avx(data: &[u8], scale: f32, out: &mut [f32]) {
    let sc = _mm256_set1_ps(scale);
    let n = data.len();
    let mut i = 0usize;
    while i + 8 <= n {
        let b = _mm_loadl_epi64(data.as_ptr().add(i) as *const __m128i);
        let fv = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b));
        _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_mul_ps(fv, sc));
        i += 8;
    }
    while i < n {
        out[i] = (data[i] as i8) as f32 * scale;
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::synth;

    fn table(vocab: usize, hidden: usize) -> EmbedTable {
        let stride = hidden.next_multiple_of(64);
        let data: Vec<u8> = (0..vocab * stride).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
        let scales = (0..vocab).map(|t| 0.001 + (t % 11) as f32 * 1e-4).collect();
        EmbedTable::new(hidden, stride, &data, scales).unwrap()
    }

    #[test]
    fn lookup_matches_scalar_and_rejects_bad_ids() {
        let (vocab, hidden) = (40usize, 77usize);
        let t = table(vocab, hidden);
        let tokens: Vec<u32> = (0..12u32).map(|i| (i * 7) % 45).collect();
        let mut out = vec![9f32; tokens.len() * hidden];
        t.lookup_rows(&tokens, &mut out);
        for (r, &tok) in tokens.iter().enumerate() {
            for d in 0..hidden {
                let want = match t.row(tok) {
                    Some((row, s)) => (row[d] as i8) as f32 * s,
                    None => 0.0,
                };
                assert_eq!(out[r * hidden + d], want);
            }
        }
        assert_eq!(t.logit(vocab as u32, &vec![1.0; hidden]), f32::NEG_INFINITY);
        assert!(EmbedTable::new(64, 32, &[0; 6400], vec![1.0; 10]).is_err());
        assert!(EmbedTable::new(64, 64, &[0; 600], vec![1.0; 10]).is_err());
    }

    #[test]
    fn fused_tail_rescore_matches_single_rows() {
        let (vocab, hidden, m, k) = (300usize, 256usize, 16usize, 64usize);
        let t = table(vocab, hidden);
        let h = synth(m * hidden, 5);
        let ids: Vec<u32> = (0..m * k).map(|i| ((i * 37) % (vocab + 3)) as u32).collect();
        let tail_ids: Vec<u32> = (0..256u32).map(|i| (i * 3) % vocab as u32).collect();
        let mut out = vec![0f32; m * k];
        let mut tail_out = vec![0f32; (m - 1) * tail_ids.len()];
        let tail = RescoreTail { start_row: 1, ids: &tail_ids };
        t.rescore_rows(&h, m, &ids, k, &mut out, tail, &mut tail_out);
        for r in 0..m {
            let row = &h[r * hidden..(r + 1) * hidden];
            for c in 0..k {
                assert_eq!(out[r * k + c].to_bits(), t.logit(ids[r * k + c], row).to_bits());
            }
            if r >= 1 {
                for (c, &id) in tail_ids.iter().enumerate() {
                    let got = tail_out[(r - 1) * tail_ids.len() + c];
                    assert_eq!(got.to_bits(), t.logit(id, row).to_bits());
                }
            }
        }
    }
}
