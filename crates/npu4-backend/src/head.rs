//! Language-model head: one split matmul, direct scans of its f16 outputs, and
//! exact I8 rescoring of a low-precision head's best candidates. A head may cover
//! only a shortlist of the vocabulary; other tokens can compete one by one.

use std::time::Instant;

use npu4_core::kg::Quant;
use npu4_core::nnpu_format::NnpuFile;
use npu4_cpu::embed::EmbedTable;
use npu4_cpu::h64::fwht64_signed_f32_to_f16;
use npu4_cpu::logits::{
    argmax_f16_segments, logsumexp_f16_segments, rescored_full_lse, select_rescored_candidates, topk_f16_segments, topk_f32_slice,
};
use npu4_cpu::pool::parallel_for;
use npu4_cpu::simd::{f16_to_f32_slice, f32_to_f16_slice, logsumexp_row_f32};
use npu4_spec::dflash2::{merge_tail_candidates, tail_cm};

use crate::linear::{LinearBackend, LinearId, LinearSpec, OutSeg, Run};
use crate::Res;

/// Candidates reported per row by [`LmHead::top`].
pub const HEAD_TOP: usize = 16;
/// Raw candidates of an I4 head that are rescored at I8 precision.
pub const RESCORE_DEFAULT: usize = 64;
const MAX_SEGMENTS: usize = 8;

/// Per-row results of [`LmHead::top`].
#[derive(Clone, Debug, Default)]
pub struct HeadTop {
    pub argmax: Vec<u32>,
    /// `[rows, 16]`, best first.
    pub top_ids: Vec<u32>,
    pub top_vals: Vec<f32>,
    /// Log of the probability mass covered by the top 16; `<= 0`.
    pub cm: Vec<f32>,
}

/// Milliseconds spent on the backend and on host scans.
#[derive(Clone, Copy, Debug, Default)]
pub struct HeadTiming {
    pub npu_ms: f64,
    pub cpu_ms: f64,
}

/// The output projection `[vocab, hidden]`, or a shortlist of its rows.
pub struct LmHead {
    id: LinearId,
    hidden: usize,
    /// Rows of the projection.
    vocab: usize,
    /// Token scored by each row of a shortlist head; `None` if row = token.
    tokens: Option<Vec<u32>>,
    buckets: Vec<usize>,
    low_precision: bool,
    rescore: usize,
}

impl LmHead {
    /// Load `tensor` as `segments` jobs per bucket.
    pub fn load(
        linear: &mut dyn LinearBackend,
        weights: &NnpuFile,
        tensor: &str,
        hidden: usize,
        vocab: usize,
        segments: usize,
        buckets: &[usize],
    ) -> Res<Self> {
        if segments > MAX_SEGMENTS {
            return Err(format!("{segments} head segments, at most {MAX_SEGMENTS} supported"));
        }
        let spec = LinearSpec::new(tensor, hidden, vocab, buckets).with_segments(segments);
        let id = linear.load_group(weights, &[spec])?[0];
        let low_precision = linear.info(id).format.quant == Quant::I4;
        let mut buckets = buckets.to_vec();
        buckets.sort_unstable();
        Ok(Self { id, hidden, vocab, tokens: None, buckets, low_precision, rescore: if low_precision { RESCORE_DEFAULT } else { 0 } })
    }

    /// Declare that row `r` scores token `tokens[r]`. Such a head has no
    /// [`logits`](Self::logits).
    pub fn with_shortlist(mut self, tokens: Vec<u32>) -> Res<Self> {
        if tokens.len() != self.vocab {
            return Err(format!("{} shortlist tokens for a head of {} rows", tokens.len(), self.vocab));
        }
        self.tokens = Some(tokens);
        Ok(self)
    }

    pub fn id(&self) -> LinearId {
        self.id
    }

    /// Most rows one call can handle.
    pub fn max_rows(&self) -> usize {
        self.buckets.last().copied().unwrap_or(0)
    }

    /// Set how many raw candidates are rescored; `0` disables it. An I8 head is
    /// never rescored.
    pub fn set_rescore(&mut self, candidates: usize) {
        self.rescore = if self.low_precision { candidates.min(self.vocab) } else { 0 };
    }

    pub fn rescore(&self) -> usize {
        self.rescore
    }

    fn run(&self, rows: usize) -> Res<Run> {
        match self.buckets.iter().find(|&&m| m >= rows) {
            Some(&m) if rows > 0 => Ok(Run::new(self.id, m)),
            _ => Err(format!("LM head cannot run {rows} rows (buckets {:?})", self.buckets)),
        }
    }

    /// Fill the input and start the job for normalised rows `[rows, hidden]`.
    /// Finish with the matching `finish_*` call.
    pub fn begin(&self, linear: &mut dyn LinearBackend, hidden: &[f32], rows: usize) -> Res<HeadJob> {
        assert!(hidden.len() >= rows * self.hidden);
        let run = self.run(rows)?;
        let t0 = Instant::now();
        let dst = linear.input(run);
        let signs = linear.info(self.id).signs.as_deref();
        for (r, row) in hidden.chunks_exact(self.hidden).take(rows).enumerate() {
            // Row `r < m` of the idle input buffer.
            let d = unsafe { std::slice::from_raw_parts_mut(dst.add(r * self.hidden), self.hidden) };
            match signs {
                Some(s) => fwht64_signed_f32_to_f16(row, s, d),
                None => f32_to_f16_slice(row, d),
            }
        }
        let cpu_ms = t0.elapsed().as_secs_f64() * 1e3;
        let start = Instant::now();
        linear.submit(run)?;
        Ok(HeadJob { run, rows, cpu_ms, start })
    }

    fn wait(&self, linear: &mut dyn LinearBackend, job: &HeadJob) -> Res<HeadTiming> {
        linear.wait(job.run)?;
        Ok(HeadTiming { npu_ms: job.start.elapsed().as_secs_f64() * 1e3, cpu_ms: job.cpu_ms })
    }

    /// Full f32 logits `[rows, vocab]` into `out`. The best token is the one
    /// [`argmax`](Self::argmax) finds: where a raw low-precision score exceeds
    /// the best exact one, it is lowered to just below.
    pub fn logits(
        &self,
        linear: &mut dyn LinearBackend,
        embed: &EmbedTable,
        hidden: &[f32],
        rows: usize,
        out: &mut Vec<f32>,
    ) -> Res<HeadTiming> {
        if self.tokens.is_some() {
            return Err("a shortlist head has no full logits".into());
        }
        let job = self.begin(linear, hidden, rows)?;
        let mut timing = self.wait(linear, &job)?;
        let t0 = Instant::now();
        out.resize(rows * self.vocab, 0.0);
        for seg in linear.outputs(job.run) {
            for (r, row) in out.chunks_exact_mut(self.vocab).enumerate() {
                let src = unsafe { std::slice::from_raw_parts(seg.ptr.add(r * seg.n), seg.n) };
                f16_to_f32_slice(src, &mut row[seg.start..seg.start + seg.n]);
            }
        }
        if self.rescore > 0 {
            for (row, h) in out.chunks_exact_mut(self.vocab).zip(hidden.chunks_exact(self.hidden)) {
                let ids = topk_f32_slice(row, self.rescore).0;
                let exact: Vec<f32> = ids.iter().map(|&id| embed.logit(id, h)).collect();
                let below = exact.iter().copied().fold(f32::NEG_INFINITY, f32::max).next_down();
                row.iter_mut().for_each(|x| *x = x.min(below));
                ids.iter().zip(&exact).for_each(|(&id, &x)| row[id as usize] = x);
            }
        }
        timing.cpu_ms += t0.elapsed().as_secs_f64() * 1e3;
        Ok(timing)
    }

    /// Greedy token of each row.
    pub fn argmax(&self, linear: &mut dyn LinearBackend, embed: &EmbedTable, hidden: &[f32], rows: usize) -> Res<(Vec<u32>, HeadTiming)> {
        let job = self.begin(linear, hidden, rows)?;
        let (top, timing) = self.finish(linear, embed, hidden, job, false, &[])?;
        Ok((top.argmax, timing))
    }

    /// Argmax, top 16 and covered probability mass of each row.
    pub fn top(&self, linear: &mut dyn LinearBackend, embed: &EmbedTable, hidden: &[f32], rows: usize) -> Res<(HeadTop, HeadTiming)> {
        let job = self.begin(linear, hidden, rows)?;
        self.finish(linear, embed, hidden, job, true, &[])
    }

    /// Wait for a [`begin`](Self::begin) job and scan its outputs. `hidden` must be
    /// the rows given to `begin`. Without `want_top` only `argmax` is filled.
    ///
    /// The `extra` tokens, which must be outside the head's shortlist, compete with
    /// exact scores in every row but the first. They need `want_top` and a head
    /// that is rescored.
    pub fn finish(
        &self,
        linear: &mut dyn LinearBackend,
        embed: &EmbedTable,
        hidden: &[f32],
        job: HeadJob,
        want_top: bool,
        extra: &[u32],
    ) -> Res<(HeadTop, HeadTiming)> {
        if !extra.is_empty() && !(want_top && self.rescore > 0) {
            return Err("extra tokens need the top candidates of a rescored head".into());
        }
        let mut timing = self.wait(linear, &job)?;
        let t0 = Instant::now();
        let rows = job.rows;
        let mut out = HeadTop { argmax: vec![0; rows], ..HeadTop::default() };
        if want_top {
            out.top_ids = vec![0; rows * HEAD_TOP];
            out.top_vals = vec![f32::NEG_INFINITY; rows * HEAD_TOP];
            out.cm = vec![0.0; rows];
        }
        let segs = Segs(linear.outputs(job.run));
        let addr = [
            out.argmax.as_mut_ptr() as usize,
            out.top_ids.as_mut_ptr() as usize,
            out.top_vals.as_mut_ptr() as usize,
            out.cm.as_mut_ptr() as usize,
        ];
        parallel_for(rows, |r| {
            let segs = &segs;
            let h = &hidden[r * self.hidden..(r + 1) * self.hidden];
            let scan = Scan {
                embed,
                rescore: self.rescore,
                want_top,
                tokens: self.tokens.as_deref(),
                extra: if r > 0 { extra } else { &[] },
            };
            let (best, top) = unsafe { segs.scan(r, h, &scan) };
            // Every task writes only its own row of vectors sized above.
            unsafe {
                *(addr[0] as *mut u32).add(r) = best;
                if let Some((ids, vals, cm)) = top {
                    std::ptr::copy_nonoverlapping(ids.as_ptr(), (addr[1] as *mut u32).add(r * HEAD_TOP), HEAD_TOP);
                    std::ptr::copy_nonoverlapping(vals.as_ptr(), (addr[2] as *mut f32).add(r * HEAD_TOP), HEAD_TOP);
                    *(addr[3] as *mut f32).add(r) = cm;
                }
            }
        });
        timing.cpu_ms += t0.elapsed().as_secs_f64() * 1e3;
        Ok((out, timing))
    }
}

/// A submitted head run.
#[must_use = "a submitted job must be finished before its buffers are reused"]
pub struct HeadJob {
    run: Run,
    rows: usize,
    cpu_ms: f64,
    start: Instant,
}

type TopRow = ([u32; HEAD_TOP], [f32; HEAD_TOP], f32);

/// What to extract from a row.
struct Scan<'a> {
    embed: &'a EmbedTable,
    rescore: usize,
    want_top: bool,
    tokens: Option<&'a [u32]>,
    extra: &'a [u32],
}

/// Output segments shared read-only with the scan workers.
struct Segs<'a>(&'a [OutSeg]);

unsafe impl Sync for Segs<'_> {}

impl Segs<'_> {
    /// # Safety
    /// The outputs must hold more than `r` rows and be idle.
    unsafe fn scan(&self, r: usize, h: &[f32], scan: &Scan) -> (u32, Option<TopRow>) {
        let &Scan { embed, rescore, want_top, tokens, extra } = scan;
        let token = |row: u32| tokens.map_or(row, |t| t[row as usize]);
        let mut ptrs = [std::ptr::null::<u16>(); MAX_SEGMENTS];
        let mut lens = [0usize; MAX_SEGMENTS];
        let mut offs = [0u32; MAX_SEGMENTS];
        let n = self.0.len();
        for (i, seg) in self.0.iter().enumerate() {
            ptrs[i] = seg.ptr.add(r * seg.n);
            lens[i] = seg.n;
            offs[i] = seg.start as u32;
        }
        let (ptrs, lens, offs) = (&ptrs[..n], &lens[..n], &offs[..n]);
        if rescore == 0 && !want_top {
            return (token(argmax_f16_segments(ptrs, lens)), None);
        }
        let k = if rescore > 0 { rescore } else { HEAD_TOP };
        let mut ids = vec![0u32; k];
        let mut raw = vec![f32::NEG_INFINITY; k];
        topk_f16_segments(ptrs, lens, offs, k, &mut ids, &mut raw);
        ids.iter_mut().for_each(|id| *id = token(*id));
        if rescore == 0 {
            let cm = (logsumexp_row_f32(&raw) - logsumexp_f16_segments(ptrs, lens)).min(0.0);
            return (ids[0], Some((ids[..].try_into().unwrap(), raw[..].try_into().unwrap(), cm)));
        }
        let mut exact = vec![0f32; k];
        embed.rescore(h, &ids, &mut exact);
        let (mut best, mut tids, mut tvals, lse_top) = select_rescored_candidates(&ids, &exact, want_top);
        if !want_top {
            return (best, None);
        }
        let lse_raw = logsumexp_f16_segments(ptrs, lens);
        if !extra.is_empty() {
            let mut scores = vec![0f32; extra.len()];
            embed.rescore(h, extra, &mut scores);
            let mut best_score = tvals[0];
            merge_tail_candidates(&mut tids, &mut tvals, &mut best, &mut best_score, extra, &scores);
            let cm = tail_cm(lse_raw, &raw, &exact, &tvals, &scores);
            return (best, Some((tids, tvals, cm)));
        }
        let lse_all = rescored_full_lse(lse_raw, &raw, &exact);
        (best, Some((tids, tvals, (lse_top - lse_all).min(0.0))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::HostLinear;
    use crate::quant::QuantFormat;
    use crate::testkit::{noise, PackBuilder};

    fn setup(quant: Quant) -> (HostLinear, LmHead, EmbedTable) {
        let (hidden, vocab) = (64usize, 640usize);
        let w = noise(hidden * vocab, 11);
        let mut pack = PackBuilder::new();
        pack.matrix("output.weight", vocab, hidden, QuantFormat { quant, h64: quant == Quant::I4 }, &w);
        pack.embedding("token_embd.weight", vocab, hidden, &w);
        let file = pack.open("head");
        let mut linear = HostLinear::new();
        let head = LmHead::load(&mut linear, &file, "output.weight", hidden, vocab, 3, &[1, 8]).unwrap();
        (linear, head, PackBuilder::read_embedding(&file, "token_embd.weight"))
    }

    fn lse(v: &[f32]) -> f64 {
        let mx = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        mx + v.iter().map(|&x| (x as f64 - mx).exp()).sum::<f64>().ln()
    }

    /// Scans over f16 segments agree with the full logits, with and without I8
    /// rescoring, including when the batch is padded to a larger bucket.
    #[test]
    fn scans_agree_with_full_logits() {
        for quant in [Quant::I8, Quant::I4] {
            let (mut linear, mut head, embed) = setup(quant);
            assert_eq!(head.rescore(), if quant == Quant::I4 { RESCORE_DEFAULT } else { 0 });
            for rows in [1usize, 5] {
                let h = noise(rows * 64, 12 + rows as u32);
                let mut full = Vec::new();
                head.logits(&mut linear, &embed, &h, rows, &mut full).unwrap();
                let (top, _) = head.top(&mut linear, &embed, &h, rows).unwrap();
                let (argmax, _) = head.argmax(&mut linear, &embed, &h, rows).unwrap();
                assert_eq!(argmax, top.argmax);
                for r in 0..rows {
                    let row = &full[r * 640..(r + 1) * 640];
                    let (ids, vals) = topk_f32_slice(row, HEAD_TOP);
                    assert_eq!(top.top_ids[r * HEAD_TOP..][..HEAD_TOP], ids[..]);
                    assert_eq!(top.top_vals[r * HEAD_TOP..][..HEAD_TOP], vals[..]);
                    assert_eq!(argmax[r], ids[0]);
                    let want = lse(&vals) - lse(row);
                    assert!((top.cm[r] as f64 - want).abs() < 1e-4, "{} vs {want}", top.cm[r]);
                }
            }
            head.set_rescore(0);
            assert_eq!(head.rescore(), 0);
            assert!(head.argmax(&mut linear, &embed, &noise(64 * 9, 1), 9).is_err());
        }
    }

    /// Plain decoding samples from the logits, verification takes `argmax`. Both
    /// must pick the same token, even if a token outside the candidates has the
    /// highest score.
    #[test]
    fn logits_have_the_best_token_of_argmax() {
        let (mut linear, mut head, embed) = setup(Quant::I4);
        head.set_rescore(2);
        let (mut full, mut raw) = (Vec::new(), Vec::new());
        let mut lowered = 0;
        for seed in 0..200 {
            let h = noise(64, 100 + seed);
            head.logits(&mut linear, &embed, &h, 1, &mut full).unwrap();
            let (argmax, _) = head.argmax(&mut linear, &embed, &h, 1).unwrap();
            assert_eq!(topk_f32_slice(&full, 1).0, argmax);
            head.set_rescore(0);
            head.logits(&mut linear, &embed, &h, 1, &mut raw).unwrap();
            head.set_rescore(2);
            let candidates = topk_f32_slice(&raw, 2).0;
            lowered += usize::from((0..640).any(|t| full[t] != raw[t] && !candidates.contains(&(t as u32))));
        }
        assert!(lowered > 0, "the case did not occur");
    }

    /// A shortlist head with exact scores for all other tokens finds what the
    /// complete head finds and reports the same covered mass.
    #[test]
    fn shortlist_and_extra_tokens_equal_the_full_head() {
        let (hidden, vocab, short) = (64usize, 640usize, 512usize);
        let w = noise(hidden * vocab, 11);
        let order: Vec<u32> = (0..vocab as u32).map(|i| i * 77 % 640).collect();
        let rows: Vec<f32> = order[..short].iter().flat_map(|&t| w[t as usize * hidden..][..hidden].to_vec()).collect();
        let mut pack = PackBuilder::new();
        pack.matrix("output.weight", short, hidden, QuantFormat { quant: Quant::I4, h64: true }, &rows);
        pack.embedding("token_embd.weight", vocab, hidden, &w);
        let file = pack.open("shortlist");
        let embed = PackBuilder::read_embedding(&file, "token_embd.weight");
        let mut linear = HostLinear::new();
        let load = |linear: &mut HostLinear| LmHead::load(linear, &file, "output.weight", hidden, short, 1, &[8]).unwrap();
        assert!(load(&mut linear).with_shortlist(vec![0; 3]).is_err());
        let mut head = load(&mut linear).with_shortlist(order[..short].to_vec()).unwrap();
        head.set_rescore(short); // every score is exact
        let h = noise(8 * hidden, 5);
        let job = head.begin(&mut linear, &h, 8).unwrap();
        let (top, _) = head.finish(&mut linear, &embed, &h, job, true, &order[short..]).unwrap();
        for r in 1..8 {
            let exact: Vec<f32> = (0..vocab as u32).map(|t| embed.logit(t, &h[r * hidden..][..hidden])).collect();
            let (ids, vals) = topk_f32_slice(&exact, HEAD_TOP);
            assert_eq!(top.argmax[r], ids[0]);
            assert_eq!(top.top_ids[r * HEAD_TOP..][..HEAD_TOP], ids[..]);
            assert!((top.cm[r] as f64 - (lse(&vals) - lse(&exact))).abs() < 1e-3);
        }
        assert!(top.top_ids[..HEAD_TOP].iter().all(|t| order[..short].contains(t)), "row 0 ignores the extra tokens");
        assert!(head.logits(&mut linear, &embed, &h, 1, &mut Vec::new()).is_err());
    }
}
