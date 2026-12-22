//! DFlash2, the block-diffusion drafter of LFM3.
//!
//! Residuals of five target layers condition a small bidirectional decoder that
//! fills a 16-row block after the last token in one pass. The target's LM head,
//! or a [`DraftHead`], gives candidates per row, and [`npu4_spec::dflash2`] picks
//! the most likely tree from them.
//!
//! Context keys and values are kept only as INT8. That cannot affect output, which
//! the target verifies.

use std::time::Instant;

use npu4_backend::block::{pair_kernel_len, run_post_op, BlockIo, NextInput, PairIo, PostIo};
use npu4_backend::runtime::{DraftContext, DraftStats, Drafter};
use npu4_backend::{
    attend_split, prefix_keys, prepare_ahead, AttentionBackend, BlockId, BlockSpec, FloatBuf, HeadTop, Lane, LayerBlockBackend, LinearBackend,
    LinearId, LinearSpec, PostOp, PrefixAttention, Res, Run, Stage,
};
use npu4_core::nnpu_format::{NnpuFile, TensorKind};
use npu4_core::prof;
use npu4_cpu::attn::{
    append_block_context, attention_append, attention_cached, attention_tail, has_partial_sums, AttnGeom, AttnScratch, AttnSums,
    QkNorm, HEAD_DIM,
};
use npu4_cpu::kv::FullKvLayer;
use npu4_cpu::norm::{rmsnorm_f32, rmsnorm_rows_to_f16, rows_to_f16_with_signs};
use npu4_cpu::quant::cpu_i8_linear;
use npu4_cpu::rope::{RopeSpec, RopeTables};
use npu4_cpu::simd::f16_to_f32_slice;
use npu4_spec::dflash2::{select_tree, BlockCandidates, Codebooks, BLOCK, HEAD_TAIL_MAX, MAX_SELECT_NODES, RANK};
use npu4_spec::tree::DraftTree;

use crate::model::Offload;
use crate::config::TOK_PAD;
use crate::draft_head::DraftHead;
use crate::state::{get_kv, grow_kv, put_kv, Reader};

/// Fixed by the grouped convolution kernels: 128 groups of 16 channels.
const HIDDEN: usize = 2048;
/// Width of one half of the concatenated residuals.
const HALF: usize = 5120;
const KERNEL: usize = pair_kernel_len(HIDDEN);
const GEOM: AttnGeom = AttnGeom { q_heads: 16, kv_heads: 4, gated: false, qk_norm: true, norm_eps: EPS };
/// Keys and values of one layer in a context row.
const LAYER_KV: usize = 2 * GEOM.kv_dim();
const EPS: f32 = 1e-5;
const CONTEXT_BUCKETS: [usize; 4] = [8, 16, 32, 64];
const MAGIC: [u8; 8] = *b"DFLASH2\x02";

/// Norms of a layer's queries and keys.
struct Layer {
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

/// Stages up to and including an attention input, or to the end.
struct Span {
    first: usize,
    len: usize,
    block: Option<BlockId>,
}

/// A matmul small enough to run on the CPU while the device runs the LM head.
struct HostProjection {
    codes: Vec<i8>,
    scales: Vec<f32>,
    xq: Vec<i8>,
    xs: Vec<f32>,
}

/// Reused buffers of the block pass, `[16, ...]` each.
struct Scratch {
    /// Residual stream and predicted kernels, which block backends also use.
    h: FloatBuf,
    kernels: FloatBuf,
    /// Normalised residual.
    x: Vec<f32>,
    y: Vec<f32>,
    tmp: Vec<f32>,
    pairs: Vec<f32>,
}

/// Intermediate results for comparison with the original model.
#[derive(Default)]
pub struct Trace {
    pub fc: Vec<f32>,
    pub hidden_norm: Vec<f32>,
    pub context: Vec<f32>,
}

pub struct DFlash2 {
    /// Holds the memory-mapped codebooks.
    weights: NnpuFile,
    codebooks: [std::ops::Range<usize>; 2],
    fc: [LinearId; 2],
    ctx_kv: LinearId,
    hidden_norm: Vec<f32>,
    input_norm: Vec<f32>,
    output_norm: Vec<f32>,
    layers: Vec<Layer>,
    stages: Vec<Stage>,
    ids: Vec<LinearId>,
    /// One more than layers: attention sits between two spans.
    spans: Vec<Span>,
    blocks: Option<Box<dyn LayerBlockBackend>>,
    attention: Option<Box<dyn AttentionBackend>>,
    pair_proj: HostProjection,
    /// Used instead of the target's head.
    head: Option<DraftHead>,
    max_ctx: usize,
    kv: Vec<FullKvLayer>,
    len: usize,
    attn: AttnScratch,
    sums: AttnSums,
    rope: RopeTables,
    buf: Scratch,
    stats: DraftStats,
    /// Filled by `observe` when set.
    pub trace: Option<Trace>,
}

fn floats(w: &NnpuFile, name: &str, rows: usize, cols: usize) -> Res<Vec<f32>> {
    crate::model::floats(w, name, rows, cols)
}

/// Byte range of an `[rows, 256]` f32 tensor in the file.
fn codebook(w: &NnpuFile, name: &str) -> Res<std::ops::Range<usize>> {
    let d = w.tensor(name).map_err(|e| e.to_string())?;
    let data = w.data(d);
    let start = data.as_ptr() as usize - w.as_bytes().as_ptr() as usize;
    if d.kind != TensorKind::F32 || d.cols as usize != RANK || data.len() != d.rows as usize * RANK * 4 {
        return Err(format!("{name} is not an f32 codebook of rank {RANK}"));
    }
    if data.as_ptr() as usize % 4 != 0 {
        return Err(format!("{name} is not aligned"));
    }
    w.will_need(start..start + data.len());
    Ok(start..start + data.len())
}

impl HostProjection {
    fn load(w: &NnpuFile, name: &str, rows: usize) -> Res<Self> {
        let d = w.tensor(name).map_err(|e| e.to_string())?;
        if d.kind != TensorKind::KG_I8 || d.h64_signed || (d.rows as usize, d.cols as usize) != (rows, HIDDEN) {
            return Err(format!("{name} must be an unrotated I8 matrix [{rows}, {HIDDEN}]"));
        }
        let stride = d.row_stride();
        let codes = w.data(d).chunks(stride).take(rows).flat_map(|r| r[..HIDDEN].iter().map(|&b| b as i8)).collect();
        let scales = w.read_scales(d).map_err(|e| e.to_string())?;
        Ok(Self { codes, scales, xq: vec![0; BLOCK * HIDDEN], xs: vec![0.0; BLOCK] })
    }

    fn run(&mut self, x: &[f32], out: &mut [f32]) {
        let rows = self.scales.len();
        cpu_i8_linear(&self.codes, &self.scales, rows, HIDDEN, x, BLOCK, &mut self.xq, &mut self.xs, out);
    }
}

/// Input buffer of an idle matmul as a slice.
///
/// # Safety
/// `run` must be loaded, idle, and `len` within its `m * k`. The slice must be
/// dropped before the run is submitted.
unsafe fn input<'a>(linear: &dyn LinearBackend, run: Run, len: usize) -> &'a mut [u16] {
    std::slice::from_raw_parts_mut(linear.input(run), len)
}

/// Output of a finished matmul.
///
/// # Safety
/// `run` must have finished and `len` be within its `m * n`. The slice must be
/// dropped before a matmul of the same shape runs.
unsafe fn output<'a>(linear: &dyn LinearBackend, run: Run, len: usize) -> &'a [u16] {
    std::slice::from_raw_parts(linear.output(run), len)
}

impl DFlash2 {
    /// Load a drafter pack into the target's backend. `max_ctx` is the target's.
    pub fn load(
        weights: NnpuFile,
        linear: &mut dyn LinearBackend,
        offload: Offload,
        max_ctx: usize,
    ) -> Res<Self> {
        let Offload { mut blocks, attention } = offload;
        let w = &weights;
        let n_layers = (0..).take_while(|l| w.find(&format!("blk.{l}.attn_qkv")).is_some()).count();
        if n_layers == 0 {
            return Err("not a DFlash2 pack".into());
        }
        let inter = w.tensor("blk.0.ffn_down_exps.weight").map_err(|e| e.to_string())?.cols as usize;
        let output_norm = floats(w, "output_norm.weight", 1, HIDDEN)?;
        let mut stages = Vec::new();
        let mut layers = Vec::new();
        for l in 0..n_layers {
            let name = |s: &str| format!("blk.{l}.{s}");
            let bases = |part: &str| -> Res<[Vec<f32>; 2]> {
                let mut first = floats(w, &name(part), 4, HIDDEN)?;
                let second = first.split_off(2 * HIDDEN);
                Ok([first, second])
            };
            let next = if l + 1 < n_layers { Some(floats(w, &format!("blk.{}.input_layernorm.weight", l + 1), 1, HIDDEN)?) } else { None };
            let post_norm = floats(w, &name("post_attention_layernorm.weight"), 1, HIDDEN)?;
            let ([attn_in, attn_out], [mlp_in, mlp_out]) = (bases("attn_base_kernel")?, bases("mlp_base_kernel")?);
            for (tensor, k, n, post) in [
                ("attn_kernel_proj.weight", HIDDEN, KERNEL, PostOp::InputConv { base: attn_in }),
                ("attn_qkv", HIDDEN, GEOM.qkv_dim(), PostOp::Host),
                ("attn_output.weight", HIDDEN, HIDDEN, PostOp::OutputConvNorm { base: attn_out, next: Some(post_norm) }),
                ("mlp_kernel_proj.weight", HIDDEN, KERNEL, PostOp::InputConv { base: mlp_in }),
                ("ffn_up_exps.weight", HIDDEN, 2 * inter, PostOp::Swiglu),
                ("ffn_down_exps.weight", inter, HIDDEN, PostOp::OutputConvNorm { base: mlp_out, next }),
            ] {
                stages.push(Stage { linear: LinearSpec::new(name(tensor), k, n, &[BLOCK]), post });
            }
            layers.push(Layer {
                q_norm: floats(w, &name("attn_q_norm.weight"), 1, HEAD_DIM)?,
                k_norm: floats(w, &name("attn_k_norm.weight"), 1, HEAD_DIM)?,
            });
        }
        let mut specs = vec![
            LinearSpec::new("fc_0.weight", HALF, HIDDEN, &CONTEXT_BUCKETS),
            // Lane B: queued behind the first half.
            LinearSpec::new("fc_1.weight", HALF, HIDDEN, &CONTEXT_BUCKETS).with_lane_b(&CONTEXT_BUCKETS),
            LinearSpec::new("ctx_kv.weight", HIDDEN, n_layers * LAYER_KV, &CONTEXT_BUCKETS),
        ];
        specs.extend(stages.iter().map(|s| s.linear.clone()));
        let context_ids = linear.load_group(w, &specs)?;
        let (context_ids, ids) = context_ids.split_at(3);
        let mut spans = Vec::new();
        let mut first = 0;
        for part in stages.split_inclusive(|s| matches!(s.post, PostOp::Host)) {
            let spec = BlockSpec { stages: part, hidden: HIDDEN, norm_eps: EPS };
            spec.validate()?;
            let block = match &mut blocks {
                Some(b) => {
                    let loaded: Vec<_> = ids[first..first + part.len()].iter().map(|&id| linear.info(id)).collect();
                    b.load_block(w, &spec, &loaded)?.filter(|&id| b.supports(id, BLOCK))
                }
                None => None,
            };
            spans.push(Span { first, len: part.len(), block });
            first += part.len();
        }
        if spans.iter().any(|s| s.block.is_none()) {
            // The halves of a convolution pair must not run in different places.
            spans.iter_mut().for_each(|s| s.block = None);
            blocks = None;
        }
        let mut buffer = |len: usize| match &mut blocks {
            Some(b) => b.buffer(len),
            None => Ok(FloatBuf::host(len)),
        };
        let max_rows = CONTEXT_BUCKETS[CONTEXT_BUCKETS.len() - 1];
        Ok(Self {
            codebooks: [codebook(w, "selector.predecessor_codebook")?, codebook(w, "selector.successor_codebook")?],
            fc: [context_ids[0], context_ids[1]],
            ctx_kv: context_ids[2],
            hidden_norm: floats(w, "hidden_norm.weight", 1, HIDDEN)?,
            input_norm: floats(w, "blk.0.input_layernorm.weight", 1, HIDDEN)?,
            output_norm,
            layers,
            ids: ids.to_vec(),
            stages,
            spans,
            pair_proj: HostProjection::load(w, "selector.hidden_projection.weight", RANK)?,
            head: None,
            stats: DraftStats::default(),
            max_ctx,
            kv: (0..n_layers).map(|_| FullKvLayer::new(GEOM.kv_heads, 1024)).collect(),
            len: 0,
            attn: AttnScratch::new(GEOM, BLOCK),
            sums: AttnSums::default(),
            rope: RopeTables::new(RopeSpec::new(1e6, HEAD_DIM / 2), max_rows),
            buf: Scratch {
                h: buffer(BLOCK * HIDDEN)?,
                kernels: buffer(BLOCK * KERNEL)?,
                x: vec![0.0; BLOCK * HIDDEN],
                y: vec![0.0; max_rows.max(BLOCK) * HIDDEN],
                tmp: vec![0.0; BLOCK * inter.max(HIDDEN)],
                pairs: vec![0.0; BLOCK * RANK],
            },
            trace: None,
            blocks,
            attention: attention.filter(|a| has_partial_sums() && a.supports(&GEOM)),
            weights,
        })
    }

    /// Draft with `head` instead of the target's LM head.
    pub fn with_head(mut self, head: DraftHead) -> Self {
        self.head = Some(head);
        self
    }

    /// Context tokens seen so far.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn codebook(&self, i: usize) -> &[f32] {
        let bytes = &self.weights.as_bytes()[self.codebooks[i].clone()];
        // SAFETY: any bits are a valid f32; alignment was checked on load.
        unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast(), bytes.len() / 4) }
    }

    /// Condition on up to 64 more residual rows.
    fn append(&mut self, linear: &mut dyn LinearBackend, taps: &[f32], rows: usize) -> Res<()> {
        let m = *CONTEXT_BUCKETS.iter().find(|&&m| m >= rows).ok_or("too many context rows")?;
        let start = Instant::now();
        let mut npu_ms = 0.0;
        let sum = &mut self.buf.y[..rows * HIDDEN];
        sum.fill(0.0);
        let mut half = [0f32; HIDDEN];
        let halves = [Run::new(self.fc[0], m), Run::on(self.fc[1], m, Lane::B)];
        let (mut queued, mut result) = (0, Ok(()));
        for (i, &run) in halves.iter().enumerate() {
            let id = run.id;
            // SAFETY: idle; the input holds `m >= rows` rows.
            let dst = unsafe { input(linear, run, rows * HALF) };
            let signs = linear.info(id).signs.as_deref();
            for (row, d) in taps.chunks_exact(2 * HALF).zip(dst.chunks_exact_mut(HALF)) {
                rows_to_f16_with_signs(&row[i * HALF..(i + 1) * HALF], 1, HALF, signs, d);
            }
            result = linear.submit(run);
            if result.is_err() {
                break;
            }
            queued += 1;
        }
        // Never return with a job in flight.
        for &run in &halves[..queued] {
            let t = Instant::now();
            result = result.and(linear.wait(run));
            npu_ms += ms(t);
            if result.is_err() {
                continue;
            }
            // SAFETY: just finished.
            let out = unsafe { output(linear, run, rows * HIDDEN) };
            for (src, dst) in out.chunks_exact(HIDDEN).zip(sum.chunks_exact_mut(HIDDEN)) {
                f16_to_f32_slice(src, &mut half);
                dst.iter_mut().zip(&half).for_each(|(a, b)| *a += b);
            }
        }
        result?;

        let run = Run::new(self.ctx_kv, m);
        // SAFETY: as above.
        let dst = unsafe { input(linear, run, rows * HIDDEN) };
        rmsnorm_rows_to_f16(sum, &self.hidden_norm, EPS, rows, HIDDEN, linear.info(self.ctx_kv).signs.as_deref(), dst);
        npu_ms += linear.exec(run)?;
        let stride = self.layers.len() * LAYER_KV;
        // SAFETY: as above.
        let out = unsafe { output(linear, run, rows * stride) };
        if let Some(t) = &mut self.trace {
            t.fc.extend_from_slice(sum);
            for row in sum.chunks_exact(HIDDEN) {
                rmsnorm_f32(row, &self.hidden_norm, EPS, &mut half);
                t.hidden_norm.extend_from_slice(&half);
            }
            t.context.extend(out.iter().map(|&v| npu4_core::f16::f16_to_f32(v)));
        }
        self.rope.prepare_range(self.len, rows);
        for (l, (layer, kv)) in self.layers.iter().zip(&mut self.kv).enumerate() {
            grow_kv(kv, self.len + rows, self.len, self.max_ctx + BLOCK);
            append_block_context(kv, self.len, rows, out, stride, l * LAYER_KV, &layer.k_norm, EPS, &self.rope);
        }
        self.len += rows;
        self.stats.context_npu_ms += npu_ms;
        self.stats.context_ms += ms(start);
        Ok(())
    }

    fn span_input(&self, linear: &dyn LinearBackend, i: usize) -> *mut u16 {
        match (&self.blocks, self.spans[i].block) {
            (Some(b), Some(id)) => b.input(id, BLOCK),
            _ => linear.input(Run::new(self.ids[self.spans[i].first], BLOCK)),
        }
    }

    /// Run the stages of a span. Returns the output of its last matmul.
    fn run_span(&mut self, linear: &mut dyn LinearBackend, i: usize) -> Res<*const u16> {
        let Span { first, len, block } = self.spans[i];
        let Scratch { h, kernels, x, tmp, .. } = &mut self.buf;
        if let (Some(b), Some(id)) = (&mut self.blocks, block) {
            let io = BlockIo { m: BLOCK, rows: BLOCK, x: h, convs: &mut [], taps: None, kernels: Some(kernels) };
            let ms = b.run_block(id, io)?;
            prof::event("draft_block", i, ms);
            self.stats.npu_ms += ms;
            return Ok(b.output(id, BLOCK));
        }
        for s in first..first + len {
            let run = Run::new(self.ids[s], BLOCK);
            self.stats.npu_ms += linear.exec(run)?;
            if matches!(self.stages[s].post, PostOp::Host) {
                break;
            }
            let next = (s + 1 < first + len).then(|| {
                let (r, info) = (Run::new(self.ids[s + 1], BLOCK), linear.info(self.ids[s + 1]));
                NextInput { ptr: linear.input(r), k: info.k, signs: info.signs.as_deref() }
            });
            let pair = Some(PairIo { normed: &mut *x, kernels: &mut *kernels });
            let io = PostIo { rows: BLOCK, hidden: HIDDEN, eps: EPS, x: h, conv: None, taps: None, pair, tmp };
            // SAFETY: both matmuls are idle and hold 16 rows; `validate` checked
            // that their widths fit.
            unsafe { run_post_op(&self.stages[s].post, linear.output(run), io, next)? };
        }
        Ok(linear.output(Run::new(self.ids[first + len - 1], BLOCK)))
    }

    /// Attention of layer `l` on its QKV rows, then the input of the next span.
    fn attention(&mut self, linear: &dyn LinearBackend, l: usize, qkv: *const u16) -> Res<()> {
        let t = Instant::now();
        let kv = &mut self.kv[l];
        grow_kv(kv, self.len + BLOCK, self.len, self.max_ctx + BLOCK);
        // SAFETY: output of a finished matmul.
        let rows = unsafe { std::slice::from_raw_parts(qkv, BLOCK * GEOM.qkv_dim()) };
        let norm = QkNorm { q: &self.layers[l].q_norm, k: &self.layers[l].k_norm };
        attention_append(&mut self.attn, kv, self.len, BLOCK, rows, norm, &self.rope, false);
        let (attn, sums, y) = (&self.attn, &mut self.sums, &mut self.buf.y);
        match self.attention.as_deref_mut().map(|a| (prefix_keys(a, self.len), a)).filter(|o| o.0 > 0) {
            Some((keys, a)) => {
                let call = PrefixAttention { layer: l, rows: BLOCK, q: attn.queries(BLOCK), kv, keys };
                attend_split(a, call, sums, |sums| attention_tail(attn, kv, keys, self.len, 0..BLOCK, false, sums))?;
                y.chunks_exact_mut(HIDDEN).take(BLOCK).enumerate().for_each(|(r, y)| sums.finish(r, attn.gates(BLOCK), y));
            }
            None => attention_cached(attn, kv, self.len, 0..BLOCK, false, y),
        }
        let signs = linear.info(self.ids[self.spans[l + 1].first]).signs.as_deref();
        // SAFETY: the input of an idle matmul, 16 rows of 2048.
        let dst = unsafe { std::slice::from_raw_parts_mut(self.span_input(linear, l + 1), BLOCK * HIDDEN) };
        rows_to_f16_with_signs(&self.buf.y, BLOCK, HIDDEN, signs, dst);
        let ms = ms(t);
        prof::event("draft_attn", l, ms);
        self.stats.attn_ms += ms;
        Ok(())
    }

    /// The block pass: head candidates of every row. The normalised final hidden
    /// states stay in `buf.x` and their pair projection in `buf.pairs`.
    pub fn block(&mut self, target: DraftContext, anchor: u32) -> Res<HeadTop> {
        let DraftContext { linear, embed, head } = target;
        let mut tokens = [TOK_PAD; BLOCK];
        tokens[0] = anchor;
        embed.lookup_rows(&tokens, &mut self.buf.h);
        for (src, dst) in self.buf.h.chunks_exact(HIDDEN).zip(self.buf.x.chunks_exact_mut(HIDDEN)) {
            rmsnorm_f32(src, &self.input_norm, EPS, dst);
        }
        self.rope.prepare_range(self.len, BLOCK);
        let first = self.span_input(linear, 0);
        // SAFETY: the input of an idle matmul, 16 rows of 2048.
        let dst = unsafe { std::slice::from_raw_parts_mut(first, BLOCK * HIDDEN) };
        rows_to_f16_with_signs(&self.buf.x, BLOCK, HIDDEN, linear.info(self.ids[0]).signs.as_deref(), dst);
        for i in 0..self.spans.len() {
            let out = self.run_span(linear, i)?;
            if i < self.layers.len() {
                self.attention(linear, i, out)?;
            }
        }
        let Scratch { h, x, pairs, .. } = &mut self.buf;
        for (src, dst) in h.chunks_exact(HIDDEN).zip(x.chunks_exact_mut(HIDDEN)) {
            rmsnorm_f32(src, &self.output_norm, EPS, dst);
        }
        let stats = &mut self.stats;
        let (head, extra) = match &self.head {
            Some(own) => (&own.head, own.tail.ids()),
            None => (head, &[][..]),
        };
        let job = head.begin(linear, x, BLOCK)?;
        self.pair_proj.run(x, pairs);
        let (top, timing) = head.finish(linear, embed, x, job, true, extra)?;
        stats.head_npu_ms += timing.npu_ms;
        stats.head_cpu_ms += timing.cpu_ms;
        Ok(top)
    }

    /// Normalised hidden states of the last block, `[16, 2048]`.
    pub fn hidden(&self) -> &[f32] {
        &self.buf.x
    }

    /// Pair projection of the last block, `[16, 256]`.
    pub fn pairs(&self) -> &[f32] {
        &self.buf.pairs
    }

    /// Best tree of up to `nodes` drafted tokens.
    pub fn select(&self, top: &HeadTop, anchor: u32, nodes: usize) -> Res<DraftTree> {
        let books = Codebooks { pred: self.codebook(0), succ: self.codebook(1) };
        let rows = BlockCandidates { top_ids: &top.top_ids, top_vals: &top.top_vals, cm: &top.cm, hidden: &self.buf.pairs };
        select_tree(books, rows, anchor, nodes)
    }
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

impl Drafter for DFlash2 {
    fn name(&self) -> &str {
        "dflash2"
    }

    fn observe(&mut self, target: DraftContext, pos: usize, tokens: &[u32], taps: &[f32]) -> Res<()> {
        if pos != self.len || taps.len() != tokens.len() * 2 * HALF {
            return Err(format!("drafter at {} cannot take {} residuals for {} tokens at {pos}", self.len, taps.len(), tokens.len()));
        }
        if let Some(own) = &mut self.head {
            own.tail.note_tokens(tokens);
        }
        let most = CONTEXT_BUCKETS[CONTEXT_BUCKETS.len() - 1];
        taps.chunks(most * 2 * HALF).try_for_each(|c| self.append(target.linear, c, c.len() / (2 * HALF)))
    }

    fn reserve(&mut self, len: usize) {
        let (keep, max) = (self.len, self.max_ctx + BLOCK);
        self.kv.iter_mut().for_each(|kv| grow_kv(kv, (len + BLOCK).min(max), keep, max));
    }

    fn prepare(&mut self) -> Res<()> {
        let Some(a) = &mut self.attention else { return Ok(()) };
        let start = Instant::now();
        prepare_ahead(&mut **a, &self.kv, BLOCK, self.len)?;
        self.stats.context_ms += ms(start);
        Ok(())
    }

    fn draft(&mut self, target: DraftContext, root: u32, max_nodes: usize) -> Res<Option<DraftTree>> {
        if max_nodes < 2 || (self.head.is_none() && target.head.max_rows() < BLOCK) {
            return Ok(None);
        }
        let start = Instant::now();
        if let Some(own) = &mut self.head {
            own.tail.note_tokens(&[root]);
        }
        let top = self.block(target, root)?;
        let t = Instant::now();
        let tree = self.select(&top, root, (max_nodes - 1).min(MAX_SELECT_NODES))?;
        self.stats.select_ms += ms(t);
        self.stats.draft_ms += ms(start);
        Ok(Some(tree))
    }

    fn reset(&mut self) {
        self.len = 0;
        if let Some(a) = &mut self.attention {
            a.invalidate();
        }
        if let Some(own) = &mut self.head {
            own.tail.clear();
        }
    }

    fn take_stats(&mut self) -> DraftStats {
        std::mem::take(&mut self.stats)
    }

    fn save_state(&self, out: &mut Vec<u8>) -> Res<()> {
        out.extend_from_slice(&MAGIC);
        out.extend_from_slice(&(self.kv.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.len as u32).to_le_bytes());
        let tail = self.head.as_ref().map_or(&[][..], |own| own.tail.ids());
        out.extend_from_slice(&(tail.len() as u32).to_le_bytes());
        out.extend(tail.iter().flat_map(|t| t.to_le_bytes()));
        for l in &self.kv {
            put_kv(out, l.kv_heads, l.cap, self.len, &l.k, &l.v, &l.k_scale, &l.v_scale);
        }
        Ok(())
    }

    fn load_state(&mut self, blob: &[u8]) -> Res<()> {
        self.reset();
        let mut r = Reader(blob);
        if r.take(8)? != MAGIC || r.u32()? as usize != self.kv.len() {
            return Err("not a state of this drafter".into());
        }
        let len = r.u32()? as usize;
        if len > self.max_ctx {
            return Err(format!("drafter state of {len} tokens exceeds the context of {}", self.max_ctx));
        }
        let tail_len = r.u32()? as usize;
        if tail_len > HEAD_TAIL_MAX {
            return Err("damaged drafter state".into());
        }
        let tail: Vec<u32> = r.take(tail_len * 4)?.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        if let Some(own) = &mut self.head {
            own.tail.note_tokens(&tail);
        }
        for l in &mut self.kv {
            grow_kv(l, len, 0, self.max_ctx + BLOCK);
            get_kv(&mut r, l.kv_heads, l.cap, len, &mut l.k, &mut l.v, &mut l.k_scale, &mut l.v_scale)?;
        }
        if !r.0.is_empty() {
            return Err("trailing bytes after the drafter state".into());
        }
        self.len = len;
        Ok(())
    }
}

#[cfg(test)]
#[path = "dflash2_tests.rs"]
mod tests;
