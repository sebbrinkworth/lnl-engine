//! The LFM3 text model on pluggable backends.
//!
//! The network is a flat list of [`Stage`]s, four per layer: operator in,
//! operator out, MLP up, MLP down. Each stage is one matmul plus the host work
//! that prepares the next one. Attention is the only host work done here, the
//! rest is [`run_post_op`]. Three schedules run the list:
//!
//! * sequential: one matmul at a time, or whole blocks on a
//!   [`LayerBlockBackend`] that accepted them;
//! * staggered: two consecutive chunks half a stage apart, so that the device
//!   works on one while the host prepares the other;
//! * tree: rows are nodes of a draft tree and nothing is committed.

use std::time::Instant;

use npu4_backend::block::{run_post_op, BlockIo, ConvIo, NextInput, PostIo, TapSink};
use npu4_backend::runtime::{
    DraftContext, DraftStats, Drafter, ForwardInput, ForwardOutput, LayerKind, ModelConfig, ModelRuntime, RunStats, TreeVerify,
};
use npu4_backend::{
    attend_split, prefix_keys, prepare_ahead, AttentionBackend, BlockId, BlockSpec, FloatBuf, Lane, LayerBlockBackend, LinearBackend, LinearId,
    LinearSpec, LmHead, PostOp, PrefixAttention, Res, Run, Stage,
};
use npu4_core::nnpu_format::NnpuFile;
use npu4_core::prof;
use npu4_cpu::attn::{
    attention_append, attention_cached, attention_sliding, attention_tail, attention_tree_full, attention_tree_prepare,
    attention_tree_sliding, attention_tree_tail, has_partial_sums, AttnScratch, AttnSums, QkNorm, HEAD_DIM,
};
use npu4_cpu::conv::{conv_weight_to_soa, CONV_HISTORY, CONV_KERNEL};
use npu4_cpu::embed::EmbedTable;
use npu4_cpu::kv::TreeLayerKv;
use npu4_cpu::norm::{rmsnorm_f32, rmsnorm_rows_to_f16, rows_to_f16_with_signs};
use npu4_cpu::pool::enter_decode_spin;
use npu4_cpu::rope::RopeTables;
use npu4_spec::tree::{build_tree_conv_idx_into, DraftTree};

use crate::config::{HEAD_SEGMENTS, LAYERS_PER_GROUP};
use crate::state::SeqState;

/// Shortest input for which the staggered schedule pays off.
const STAGGER_MIN: usize = 512;
const STAGES_PER_LAYER: usize = 4;

/// Optional accelerators, consulted before the plain path.
#[derive(Default)]
pub struct Offload {
    pub blocks: Option<Box<dyn LayerBlockBackend>>,
    pub attention: Option<Box<dyn AttentionBackend>>,
}

/// Compiled shapes.
#[derive(Clone, Debug)]
pub struct Shapes {
    pub buckets: Vec<usize>,
    pub head_buckets: Vec<usize>,
    pub head_segments: usize,
}

/// Tokens after a prompt that caches have room for at once.
const ANSWER_ROOM: usize = 2048;

impl Default for Shapes {
    fn default() -> Self {
        Self {
            buckets: crate::config::BUCKETS.to_vec(),
            head_buckets: crate::config::HEAD_BUCKETS.to_vec(),
            head_segments: HEAD_SEGMENTS,
        }
    }
}

/// Stages up to and including one attention input, or to the end.
struct Span {
    first: usize,
    len: usize,
    /// First convolution ordinal, and how many the span contains.
    conv: usize,
    convs: usize,
    block: Option<BlockId>,
}

/// Host buffers of one chunk in flight.
struct LaneBuf {
    /// Residual stream `[rows, hidden]`.
    x: FloatBuf,
    attn_out: Vec<f32>,
    tmp: Vec<f32>,
    rope_full: RopeTables,
    rope_sliding: RopeTables,
}

/// The draft tree being verified, kept until it is committed.
struct TreePass {
    tree: DraftTree,
    base: usize,
    conv_idx: Vec<[i32; CONV_KERNEL]>,
    kv: Vec<TreeLayerKv>,
    /// `[rows, taps, hidden]`; empty without a drafter.
    taps: FloatBuf,
    /// Whether the buffers belong to `tree` at `base`.
    ready: bool,
}

/// One chunk or tree going through the stages.
#[derive(Clone, Copy)]
struct Pass {
    lane: Lane,
    /// Bucket, and the rows of it in use.
    m: usize,
    rows: usize,
    /// Position of the first row (of the root, for trees).
    pos: usize,
    tree: bool,
}

pub struct Lfm3Model {
    cfg: ModelConfig,
    buckets: Vec<usize>,
    linear: Box<dyn LinearBackend>,
    offload: Offload,
    stages: Vec<Stage>,
    ids: Vec<LinearId>,
    spans: Vec<Span>,
    /// Pre-norm of the first operator; later ones belong to the stages.
    first_norm: Vec<f32>,
    output_norm: Vec<f32>,
    /// Q and K norms of each attention layer, by layer.
    qk_norms: Vec<Option<[Vec<f32>; 2]>>,
    embed: EmbedTable,
    head: LmHead,
    drafter: Option<Box<dyn Drafter>>,
    state: SeqState,
    lanes: [LaneBuf; 2],
    attn: AttnScratch,
    sums: AttnSums,
    tree: TreePass,
    normed: Vec<f32>,
    /// Captured residuals of a chunk or of an accepted path; like those of `tree`.
    taps: FloatBuf,
    stagger: bool,
}

impl Lfm3Model {
    /// Load a `.nnpu` pack.
    pub fn load(
        weights: &NnpuFile,
        cfg: ModelConfig,
        shapes: &Shapes,
        mut linear: Box<dyn LinearBackend>,
        mut offload: Offload,
    ) -> Res<Self> {
        cfg.validate()?;
        let max_m = *shapes.buckets.last().ok_or("no buckets")?;
        if shapes.buckets[0] != 1 || shapes.buckets.windows(2).any(|w| w[0] >= w[1]) || max_m > cfg.window {
            return Err(format!("buckets {:?} must ascend from 1 and fit the attention window", shapes.buckets));
        }
        let h = cfg.hidden;
        let stages = build_stages(weights, &cfg, &shapes.buckets)?;
        let specs: Vec<LinearSpec> = stages.iter().map(|s| s.linear.clone()).collect();
        let mut ids = Vec::with_capacity(specs.len());
        for group in specs.chunks(LAYERS_PER_GROUP * STAGES_PER_LAYER) {
            ids.extend(linear.load_group(weights, group)?);
        }

        let mut spans = Vec::new();
        let (mut first, mut conv) = (0, 0);
        for part in stages.split_inclusive(|s| matches!(s.post, PostOp::Host)) {
            let spec = BlockSpec { stages: part, hidden: h, norm_eps: cfg.norm_eps };
            spec.validate()?;
            let block = match &mut offload.blocks {
                Some(b) => {
                    let loaded: Vec<_> = ids[first..first + part.len()].iter().map(|&id| linear.info(id)).collect();
                    b.load_block(weights, &spec, &loaded)?
                }
                None => None,
            };
            spans.push(Span { first, len: part.len(), conv, convs: spec.convs(), block });
            first += part.len();
            conv += spec.convs();
        }

        let desc = weights.tensor("token_embd.weight").map_err(|e| e.to_string())?;
        let embed = EmbedTable::new(
            desc.cols as usize,
            desc.row_stride(),
            weights.data(desc),
            weights.read_scales(desc).map_err(|e| e.to_string())?,
        )?;
        if (embed.vocab(), embed.hidden()) != (cfg.vocab, h) {
            return Err(format!("embedding is [{}, {}], expected [{}, {h}]", embed.vocab(), embed.hidden(), cfg.vocab));
        }
        let head = LmHead::load(&mut *linear, weights, "output.weight", h, cfg.vocab, shapes.head_segments, &shapes.head_buckets)?;

        let mut qk_norms = Vec::new();
        for (i, kind) in cfg.layers.iter().enumerate() {
            let read = |part: &str| floats(weights, &format!("blk.{i}.{part}.weight"), 1, HEAD_DIM);
            let wanted = *kind != LayerKind::Conv && cfg.attn.qk_norm;
            qk_norms.push(if wanted { Some([read("attn_q_norm")?, read("attn_k_norm")?]) } else { None });
        }
        let mut buffer = |len: usize| match &mut offload.blocks {
            Some(b) => b.buffer(len),
            None => Ok(FloatBuf::host(len)),
        };
        let state = SeqState::new(&cfg, max_m, &mut buffer)?;
        let mut lane = || -> Res<LaneBuf> {
            Ok(LaneBuf {
            x: buffer(max_m * h)?,
            attn_out: vec![0.0; max_m * h],
            tmp: vec![0.0; max_m * cfg.inter.max(h)],
            rope_full: RopeTables::new(cfg.rope_full, max_m),
            rope_sliding: RopeTables::new(cfg.rope_sliding, max_m),
            })
        };
        offload.attention = offload.attention.filter(|a| has_partial_sums() && a.supports(&cfg.attn));
        let attn_layers = cfg.layers.len() - cfg.count(LayerKind::Conv);
        Ok(Self {
            buckets: shapes.buckets.clone(),
            first_norm: floats(weights, "blk.0.operator_norm.weight", 1, h)?,
            output_norm: floats(weights, "output_norm.weight", 1, h)?,
            lanes: [lane()?, lane()?],
            attn: AttnScratch::new(cfg.attn, max_m),
            sums: AttnSums::default(),
            tree: TreePass {
                tree: DraftTree::new(0),
                base: 0,
                conv_idx: Vec::new(),
                kv: (0..attn_layers).map(|_| TreeLayerKv::new(cfg.attn.kv_heads, 0)).collect(),
                taps: FloatBuf::host(0),
                ready: false,
            },
            state,
            stagger: true,
            normed: Vec::new(),
            taps: FloatBuf::host(0),
            drafter: None,
            cfg,
            linear,
            offload,
            stages,
            ids,
            spans,
            qk_norms,
            embed,
            head,
        })
    }

    /// Attach a drafter. `make` may load its weights into the shared backend.
    pub fn attach_drafter(&mut self, make: impl FnOnce(DraftContext) -> Res<Box<dyn Drafter>>) -> Res<()> {
        let target = DraftContext { linear: &mut *self.linear, embed: &self.embed, head: &self.head };
        self.drafter = Some(make(target)?);
        let len = self.max_m() * self.cfg.tap_dim();
        for (taps, len) in [(&mut self.tree.taps, len), (&mut self.taps, 2 * len)] {
            *taps = match &mut self.offload.blocks {
                Some(b) => b.buffer(len)?,
                None => FloatBuf::host(len),
            };
        }
        self.reset();
        Ok(())
    }

    pub fn drafter_name(&self) -> Option<&str> {
        self.drafter.as_ref().map(|d| d.name())
    }

    /// Head candidates rescored with the I8 embedding; `0` turns it off.
    pub fn set_rescore(&mut self, candidates: usize) {
        self.head.set_rescore(candidates);
    }

    /// Allow the staggered two-chunk schedule for long inputs (the default).
    pub fn set_stagger(&mut self, on: bool) {
        self.stagger = on;
    }

    /// Smallest bucket for `rows`. Unused rows are cheaper than another pass.
    fn bucket(&self, rows: usize) -> usize {
        self.buckets.iter().copied().find(|&m| m >= rows).unwrap_or(self.max_m())
    }

    /// Verification must round like plain decoding, so trees only use buckets
    /// that take the same blocks as single rows.
    fn tree_buckets(&self) -> impl Iterator<Item = usize> + '_ {
        let fused = |s: &Span, m: usize| s.block.zip(self.offload.blocks.as_ref()).is_some_and(|(b, x)| x.supports(b, m));
        self.buckets.iter().copied().filter(move |&m| self.spans.iter().all(|s| fused(s, m) == fused(s, 1)))
    }

    fn max_m(&self) -> usize {
        self.buckets[self.buckets.len() - 1]
    }

    /// Residuals and positions of a pass, and the first matmul's input.
    fn begin(&mut self, p: &Pass, tokens: &[u32], embeds: Option<&[f32]>, stats: &mut RunStats) {
        let t = Instant::now();
        let h = self.cfg.hidden;
        let lane = &mut self.lanes[p.lane as usize];
        match embeds {
            Some(e) => lane.x[..p.rows * h].copy_from_slice(e),
            None => self.embed.lookup_rows(tokens, &mut lane.x),
        }
        if p.tree {
            let at = self.tree.tree.positions(p.pos);
            lane.rope_full.prepare_positions(&at, p.rows);
            lane.rope_sliding.prepare_positions(&at, p.rows);
        } else {
            lane.rope_full.prepare_range(p.pos, p.rows);
            lane.rope_sliding.prepare_range(p.pos, p.rows);
        }
        stats.embed_ms += ms(t);

        let t = Instant::now();
        let signs = self.linear.info(self.ids[0]).signs.as_deref();
        let dst = self.span_input(p, 0);
        // SAFETY: the input buffer of an idle matmul with `m >= rows` rows.
        let dst = unsafe { std::slice::from_raw_parts_mut(dst, p.rows * h) };
        rmsnorm_rows_to_f16(&self.lanes[p.lane as usize].x, &self.first_norm, self.cfg.norm_eps, p.rows, h, signs, dst);
        stats.norm_ms += ms(t);
    }

    /// The block to use for span `i` in pass `p`, if any.
    fn block(&self, p: &Pass, i: usize) -> Option<BlockId> {
        let backend = self.offload.blocks.as_ref()?;
        self.spans.get(i)?.block.filter(|&b| p.lane == Lane::A && backend.supports(b, p.m))
    }

    fn span_input(&self, p: &Pass, i: usize) -> *mut u16 {
        match (self.block(p, i), &self.offload.blocks) {
            (Some(b), Some(backend)) => backend.input(b, p.m),
            _ => self.linear.input(Run::on(self.ids[self.spans[i].first], p.m, p.lane)),
        }
    }

    /// All stages, one after the other.
    fn run_spans(&mut self, p: &Pass, stats: &mut RunStats) -> Res<()> {
        for i in 0..self.spans.len() {
            let (first, len) = (self.spans[i].first, self.spans[i].len);
            if let Some(block) = self.block(p, i) {
                self.run_block(p, i, block, stats)?;
                continue;
            }
            for s in first..first + len {
                let ms = self.linear.exec(Run::on(self.ids[s], p.m, p.lane))?;
                prof::event("stage", s, ms);
                stats.npu_ms += ms;
                self.post(p, s, stats)?;
            }
        }
        Ok(())
    }

    fn run_block(&mut self, p: &Pass, i: usize, block: BlockId, stats: &mut RunStats) -> Res<()> {
        let h = self.cfg.hidden;
        let committed = self.state.pos();
        let span = &self.spans[i];
        let idx = p.tree.then_some(&self.tree.conv_idx[..]);
        let mut convs: Vec<ConvIo> = self.state.conv[span.conv..span.conv + span.convs]
            .iter_mut()
            .map(|w| ConvIo { window: &mut w[..(CONV_HISTORY + p.m) * h], idx })
            .collect();
        let taps = tap_sink(&self.cfg, committed, p, &mut self.tree.taps, &mut self.taps);
        let backend = self.offload.blocks.as_mut().ok_or("no block backend")?;
        let x = &mut self.lanes[p.lane as usize].x[..p.m * h];
        let ms = backend.run_block(block, BlockIo { m: p.m, rows: p.rows, x, convs: &mut convs, taps, kernels: None })?;
        prof::event("block", i, ms);
        stats.npu_ms += ms;
        let last = span.first + span.len - 1;
        if matches!(self.stages[last].post, PostOp::Host) {
            let out = backend.output(block, p.m);
            self.attention(p, last, out, stats)?;
        }
        Ok(())
    }

    /// Host work after stage `s`, ending with the input of stage `s + 1`.
    fn post(&mut self, p: &Pass, s: usize, stats: &mut RunStats) -> Res<()> {
        let out = self.linear.output(Run::on(self.ids[s], p.m, p.lane));
        if matches!(self.stages[s].post, PostOp::Host) {
            return self.attention(p, s, out, stats);
        }
        let t = Instant::now();
        let h = self.cfg.hidden;
        let next = self.ids.get(s + 1).map(|&id| Run::on(id, p.m, p.lane));
        let committed = self.state.pos();
        let layer = s / STAGES_PER_LAYER;
        let idx = p.tree.then_some(&self.tree.conv_idx[..]);
        let mut taps = tap_sink(&self.cfg, committed, p, &mut self.tree.taps, &mut self.taps);
        let mut conv = matches!(self.stages[s].post, PostOp::GatedConv { .. }).then(|| {
            let window = &mut self.state.conv[self.cfg.ordinal(layer)][..(CONV_HISTORY + p.rows) * h];
            ConvIo { window, idx }
        });
        let lane = &mut self.lanes[p.lane as usize];
        // SAFETY: both matmuls are idle in this lane and were loaded with
        // `m >= rows` rows of the widths `BlockSpec::validate` checked.
        unsafe {
            let io = PostIo {
                rows: p.rows,
                hidden: h,
                eps: self.cfg.norm_eps,
                x: &mut lane.x,
                conv: conv.as_mut(),
                taps: taps.as_mut(),
                pair: None,
                tmp: &mut lane.tmp,
            };
            let next = next.map(|r| {
                let info = self.linear.info(r.id);
                NextInput { ptr: self.linear.input(r), k: info.k, signs: info.signs.as_deref() }
            });
            run_post_op(&self.stages[s].post, out, io, next)?;
        }
        *match self.stages[s].post {
            PostOp::Swiglu => &mut stats.mlp_ms,
            PostOp::GatedConv { .. } => &mut stats.conv_ms,
            _ => &mut stats.norm_ms,
        } += ms(t);
        Ok(())
    }

    /// Attention on the QKV rows at `out`, then the input of stage `s + 1`.
    fn attention(&mut self, p: &Pass, s: usize, out: *const u16, stats: &mut RunStats) -> Res<()> {
        let t = Instant::now();
        let (h, rows, geom) = (self.cfg.hidden, p.rows, self.cfg.attn);
        let layer = s / STAGES_PER_LAYER;
        let (kind, ordinal) = (self.cfg.layers[layer], self.cfg.ordinal(layer));
        let next = self.spans.iter().position(|x| x.first == s + 1).ok_or("attention must end a block")?;
        let dst = self.span_input(p, next);
        // SAFETY: a finished matmul's output with at least `rows` rows.
        let qkv = unsafe { std::slice::from_raw_parts(out, rows * geom.qkv_dim()) };
        let norm = self.qk_norms[layer].as_ref().map_or(QkNorm::NONE, |[q, k]| QkNorm { q, k });
        let lane = &mut self.lanes[p.lane as usize];
        let rope = if kind == LayerKind::FullAttn { &lane.rope_full } else { &lane.rope_sliding };
        let y = &mut lane.attn_out[..rows * h];
        let offload = self.offload.attention.as_deref_mut().filter(|_| kind == LayerKind::FullAttn);
        let sums = &mut self.sums;
        if p.tree {
            let tree = &mut self.tree;
            let kv = &mut tree.kv[layer - self.cfg.layers[..layer].iter().filter(|&&k| k == LayerKind::Conv).count()];
            let (depth, anc) = (&tree.tree.depth[..], &tree.tree.anc[..]);
            attention_tree_prepare(&mut self.attn, qkv, rows, p.m, norm, rope, kv);
            let attn = &self.attn;
            // Rows of a tree rarely differ in how they split their keys.
            let keys = |a: &dyn AttentionBackend, r: usize| prefix_keys(a, p.pos + depth[r] as usize);
            if kind == LayerKind::SlidingAttn {
                attention_tree_sliding(&mut self.attn, &self.state.sliding[ordinal], p.pos, rows, depth, anc, kv, y);
            } else if let Some(a) = offload.filter(|a| (0..rows).any(|r| keys(*a, r) > 0)) {
                let cache = &self.state.full[ordinal];
                let mut done = 0;
                while let Some(first) = (0..rows).find(|r| done >> r & 1 == 0) {
                    let from = keys(a, first);
                    let tail =
                        |sums: &mut AttnSums| attention_tree_tail(attn, cache, from, p.pos, rows, depth, anc, kv, sums);
                    if from > 0 {
                        let call = PrefixAttention { layer: ordinal, rows, q: attn.queries(rows), kv: cache, keys: from };
                        attend_split(a, call, sums, tail)?;
                    } else {
                        tail(sums);
                    }
                    for r in (first..rows).filter(|&r| keys(a, r) == from) {
                        sums.finish(r, &attn.gates(rows)[r * geom.q_heads..], &mut y[r * h..][..h]);
                        done |= 1u64 << r;
                    }
                }
            } else {
                attention_tree_full(attn, &self.state.full[ordinal], p.pos, rows, depth, anc, kv, y);
            }
        } else if kind == LayerKind::FullAttn {
            let kv = &mut self.state.full[ordinal];
            attention_append(&mut self.attn, kv, p.pos, rows, qkv, norm, rope, true);
            let attn = &self.attn;
            let mut offload = offload;
            // Where a row splits its keys depends on its position alone, so a
            // chunk that crosses a boundary takes two calls.
            let mut first = 0;
            while first < rows {
                let keys = |r: usize| offload.as_deref().map_or(0, |a| prefix_keys(a, p.pos + r));
                let from = keys(first);
                let end = (first + 1..rows).find(|&r| keys(r) != from).unwrap_or(rows);
                let (group, y) = (first..end, &mut y[first * h..end * h]);
                match &mut offload {
                    Some(a) if from > 0 => {
                        let q = &attn.queries(end)[first * h..];
                        let call = PrefixAttention { layer: ordinal, rows: group.len(), q, kv, keys: from };
                        attend_split(*a, call, sums, |sums| attention_tail(attn, kv, from, p.pos, group, true, sums))?;
                        let gates = attn.gates(end)[first * geom.q_heads..].chunks_exact(geom.q_heads);
                        y.chunks_exact_mut(h).zip(gates).enumerate().for_each(|(r, (y, g))| sums.finish(r, g, y));
                    }
                    _ => attention_cached(attn, kv, p.pos, group, true, y),
                }
                first = end;
            }
        } else {
            attention_sliding(&mut self.attn, &mut self.state.sliding[ordinal], p.pos, rows, qkv, norm, rope, y);
        }
        let signs = self.linear.info(self.ids[s + 1]).signs.as_deref();
        // SAFETY: the input buffer of an idle matmul with `m >= rows` rows.
        let dst = unsafe { std::slice::from_raw_parts_mut(dst, rows * h) };
        rows_to_f16_with_signs(&lane.attn_out, rows, h, signs, dst);
        let ms = ms(t);
        prof::event("attn", layer, ms);
        stats.attn_ms += ms;
        Ok(())
    }

    /// Two full chunks, B one stage behind A. For every stage, B's host work on
    /// the previous one overlaps A's matmul, and A's host work overlaps B's.
    fn run_staggered(&mut self, a: &Pass, b: &Pass, stats: &mut RunStats) -> Res<()> {
        let n = self.stages.len();
        for s in 0..n {
            let (run_a, run_b) = (Run::on(self.ids[s], a.m, a.lane), Run::on(self.ids[s], b.m, b.lane));
            self.linear.submit(run_a)?;
            let post = if s > 0 { self.post(b, s - 1, stats) } else { Ok(()) };
            // Never return with a job in flight.
            let t = Instant::now();
            self.linear.wait(run_a)?;
            stats.npu_ms += ms(t);
            post?;
            self.linear.submit(run_b)?;
            let post = self.post(a, s, stats);
            let t = Instant::now();
            self.linear.wait(run_b)?;
            stats.npu_ms += ms(t);
            post?;
        }
        self.post(b, n - 1, stats)
    }

    /// Final norm of the first `rows` rows of lane `lane`, into `self.normed`.
    fn output_rows(&mut self, lane: Lane, first: usize, rows: usize) {
        let h = self.cfg.hidden;
        self.normed.resize(rows * h, 0.0);
        let x = &self.lanes[lane as usize].x[first * h..];
        for (src, dst) in x.chunks_exact(h).zip(self.normed.chunks_exact_mut(h)) {
            rmsnorm_f32(src, &self.output_norm, self.cfg.norm_eps, dst);
        }
    }

    fn observe(&mut self, pos: usize, tree: bool, path: &[usize]) -> Res<()> {
        let Some(d) = &mut self.drafter else { return Ok(()) };
        let target = DraftContext { linear: &mut *self.linear, embed: &self.embed, head: &self.head };
        let dim = self.cfg.tap_dim();
        if tree {
            for (dst, &n) in self.taps.chunks_exact_mut(dim).zip(path) {
                dst.copy_from_slice(&self.tree.taps[n * dim..(n + 1) * dim]);
            }
        }
        let tokens = &self.state.tokens[pos..];
        d.observe(target, pos, tokens, &self.taps[..tokens.len() * dim])
    }

    /// All tokens of a step are observed; the next one has about `rows` rows.
    fn prepare(&mut self, rows: usize) -> Res<()> {
        if let Some(a) = &mut self.offload.attention {
            prepare_ahead(&mut **a, &self.state.full, rows, self.state.pos())?;
        }
        self.drafter.as_mut().map_or(Ok(()), |d| d.prepare())
    }

    fn check_tokens(&self, tokens: &[u32]) -> Res<()> {
        match tokens.iter().find(|&&t| t as usize >= self.cfg.vocab) {
            Some(t) => Err(format!("token {t} is outside the vocabulary of {}", self.cfg.vocab)),
            None => Ok(()),
        }
    }
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// Where pass `p` stores captured residuals; `None` without a drafter.
fn tap_sink<'a>(cfg: &ModelConfig, committed: usize, p: &Pass, tree: &'a mut [f32], chunk: &'a mut [f32]) -> Option<TapSink<'a>> {
    let stride = cfg.tap_dim();
    // Both lanes of a staggered pair write to one buffer, in token order.
    let (rows, at) = if p.tree { (tree, 0) } else { (chunk, (p.pos - committed) * stride) };
    (stride > 0 && !rows.is_empty()).then(|| TapSink { rows: &mut rows[at..at + p.m * stride], stride })
}

pub(crate) fn floats(weights: &NnpuFile, name: &str, rows: usize, cols: usize) -> Res<Vec<f32>> {
    let desc = weights.tensor(name).map_err(|e| e.to_string())?;
    if (desc.rows as usize, desc.cols as usize) != (rows, cols) {
        return Err(format!("tensor {name}: got [{}, {}], expected [{rows}, {cols}]", desc.rows, desc.cols));
    }
    weights.read_f32(desc).map_err(|e| e.to_string())
}

fn build_stages(weights: &NnpuFile, cfg: &ModelConfig, buckets: &[usize]) -> Res<Vec<Stage>> {
    let (h, inter) = (cfg.hidden, cfg.inter);
    let norm = |i: usize, name: &str| floats(weights, &format!("blk.{i}.{name}.weight"), 1, h);
    let mut stages = Vec::with_capacity(cfg.layers.len() * STAGES_PER_LAYER);
    for (i, kind) in cfg.layers.iter().enumerate() {
        let mut stage = |tensor: &str, k: usize, n: usize, post: PostOp| {
            let linear = LinearSpec::new(format!("blk.{i}.{tensor}"), k, n, buckets).with_lane_b(&buckets[buckets.len() - 1..]);
            stages.push(Stage { linear, post });
        };
        let after_operator = PostOp::ResNorm { post: norm(i, "post_operator_norm")?, next: Some(norm(i, "ffn_norm")?), tap: None };
        if *kind == LayerKind::Conv {
            let rows = floats(weights, &format!("blk.{i}.conv1d.weight"), h, CONV_KERNEL)?;
            let mut kernel = vec![0.0; rows.len()];
            conv_weight_to_soa(&rows, h, &mut kernel);
            stage("ssm_in.weight", h, 3 * h, PostOp::GatedConv { weights: kernel });
            stage("ssm_out.weight", h, h, after_operator);
        } else {
            stage("attn_qkv", h, cfg.attn.qkv_dim(), PostOp::Host);
            stage("attn_output.weight", h, h, after_operator);
        }
        stage("ffn_up_exps.weight", h, 2 * inter, PostOp::Swiglu);
        let next = if i + 1 < cfg.layers.len() { Some(norm(i + 1, "operator_norm")?) } else { None };
        let tap = cfg.taps.iter().position(|&t| t == i);
        stage("ffn_down_exps.weight", inter, h, PostOp::ResNorm { post: norm(i, "post_ffn_norm")?, next, tap });
    }
    Ok(stages)
}

impl ModelRuntime for Lfm3Model {
    fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    fn tokens(&self) -> &[u32] {
        &self.state.tokens
    }

    fn reset(&mut self) {
        self.state.reset();
        self.tree.ready = false;
        if let Some(d) = &mut self.drafter {
            d.reset();
        }
        if let Some(a) = &mut self.offload.attention {
            a.invalidate();
        }
    }

    fn forward(&mut self, input: ForwardInput) -> Res<ForwardOutput> {
        let ForwardInput { tokens, embeds } = input;
        let (h, total) = (self.cfg.hidden, tokens.len());
        if total == 0 {
            return Err("nothing to forward".into());
        }
        self.linear.check()?;
        self.check_tokens(tokens)?;
        if embeds.is_some_and(|e| e.len() != total * h) {
            return Err(format!("embeddings do not hold {total} rows of {h}"));
        }
        let len = self.state.pos() + total;
        self.state.reserve(len)?;
        if total > 1 {
            // Once for the whole prompt, and with room for an answer: growing
            // copies the caches.
            let len = (len + ANSWER_ROOM).min(self.cfg.max_ctx);
            self.state.reserve(len)?;
            self.drafter.iter_mut().for_each(|d| d.reserve(len));
        }
        self.tree.ready = false;
        let start = Instant::now();
        // Workers stay awake across the short waits for the device.
        let _spin = enter_decode_spin();
        let mut stats = RunStats::default();
        let max_m = self.max_m();
        let probe = Pass { lane: Lane::A, m: max_m, rows: max_m, pos: 0, tree: false };
        let stagger = self.stagger && total >= STAGGER_MIN && (0..self.spans.len()).all(|i| self.block(&probe, i).is_none());
        let mut done = 0;
        let mut last = (Lane::A, 0);
        while done < total {
            let left = total - done;
            let pos = self.state.pos();
            let n = if stagger && left >= 2 * max_m { 2 * max_m } else { left.min(max_m) };
            let chunk = |from: usize, rows: usize| (&tokens[from..from + rows], embeds.map(|e| &e[from * h..(from + rows) * h]));
            if n > max_m {
                let a = Pass { pos, ..probe };
                let b = Pass { lane: Lane::B, pos: pos + max_m, ..probe };
                let (t, e) = chunk(done, max_m);
                self.begin(&a, t, e, &mut stats);
                let (t, e) = chunk(done + max_m, max_m);
                self.begin(&b, t, e, &mut stats);
                self.run_staggered(&a, &b, &mut stats)?;
                last = (Lane::B, max_m - 1);
            } else {
                let p = Pass { m: self.bucket(n), rows: n, pos, ..probe };
                let (t, e) = chunk(done, n);
                self.begin(&p, t, e, &mut stats);
                self.run_spans(&p, &mut stats)?;
                last = (Lane::A, n - 1);
            }
            self.state.tokens.extend_from_slice(&tokens[done..done + n]);
            self.observe(pos, false, &[])?;
            done += n;
        }
        self.prepare(if total == 1 { 1 } else { self.max_tree_nodes() })?;
        self.output_rows(last.0, last.1, 1);
        let mut logits = Vec::new();
        let timing = self.head.logits(&mut *self.linear, &self.embed, &self.normed, 1, &mut logits)?;
        stats.head_npu_ms = timing.npu_ms;
        stats.head_cpu_ms = timing.cpu_ms;
        stats.total_ms = ms(start);
        Ok(ForwardOutput { logits, stats })
    }

    fn embed(&self, tokens: &[u32], images: Option<&[f32]>) -> Res<Vec<f32>> {
        self.check_tokens(tokens)?;
        let h = self.cfg.hidden;
        let mut out = vec![0.0; tokens.len() * h];
        self.embed.lookup_rows(tokens, &mut out);
        let holes = tokens.iter().zip(out.chunks_exact_mut(h)).filter(|(&t, _)| Some(t) == self.cfg.image_token);
        let mut holes: Vec<&mut [f32]> = holes.map(|(_, row)| row).collect();
        if let Some(rows) = images {
            if rows.len() != holes.len() * h {
                return Err(format!("{} image placeholders for {} image values", holes.len(), rows.len()));
            }
            holes.iter_mut().zip(rows.chunks_exact(h)).for_each(|(dst, src)| dst.copy_from_slice(src));
        }
        Ok(out)
    }

    fn max_tree_nodes(&self) -> usize {
        self.head.max_rows().min(self.tree_buckets().last().unwrap_or(1))
    }

    fn verify_tree(&mut self, tree: &DraftTree) -> Res<TreeVerify> {
        let rows = tree.len();
        if rows == 0 || rows > self.max_tree_nodes() {
            return Err(format!("trees must have 1 to {} nodes, got {rows}", self.max_tree_nodes()));
        }
        self.linear.check()?;
        self.check_tokens(&tree.tokens)?;
        let start = Instant::now();
        let _spin = enter_decode_spin();
        let mut stats = RunStats::default();
        let pos = self.state.pos();
        self.tree.ready = false;
        self.tree.tree.clone_from(tree);
        self.tree.base = pos;
        build_tree_conv_idx_into(&mut self.tree.conv_idx, rows, rows, &tree.parent, &tree.depth);
        let m = self.tree_buckets().find(|&m| m >= rows).ok_or("no job for so many nodes")?;
        let p = Pass { lane: Lane::A, m, rows, pos, tree: true };
        self.begin(&p, &tree.tokens, None, &mut stats);
        self.run_spans(&p, &mut stats)?;
        self.output_rows(Lane::A, 0, rows);
        let (argmax, timing) = self.head.argmax(&mut *self.linear, &self.embed, &self.normed, rows)?;
        self.tree.ready = true;
        stats.head_npu_ms = timing.npu_ms;
        stats.head_cpu_ms = timing.cpu_ms;
        stats.total_ms = ms(start);
        Ok(TreeVerify { argmax, stats })
    }

    fn commit_tree(&mut self, path: &[usize]) -> Res<()> {
        if !std::mem::replace(&mut self.tree.ready, false) || self.tree.base != self.state.pos() {
            return Err("no verified tree to commit".into());
        }
        let t = &self.tree.tree;
        let linked = |w: &[usize]| w[1] < t.len() && t.parent[w[1]] == w[0] as i32;
        if path.first() != Some(&0) || !path.windows(2).all(linked) {
            return Err(format!("{path:?} is not a path from the root"));
        }
        self.linear.check()?;
        let pos = self.state.pos();
        self.state.reserve(pos + path.len())?;
        for conv in 0..self.state.conv.len() {
            self.state.commit_conv(conv, path);
        }
        let mut kv = self.tree.kv.iter();
        for (layer, kind) in self.cfg.layers.iter().enumerate().filter(|(_, k)| **k != LayerKind::Conv) {
            let (kv, ordinal) = (kv.next().ok_or("missing tree cache")?, self.cfg.ordinal(layer));
            if *kind == LayerKind::FullAttn {
                kv.commit_full(&mut self.state.full[ordinal], pos, path);
            } else {
                kv.commit_sliding(&mut self.state.sliding[ordinal], pos, path);
            }
        }
        self.state.tokens.extend(path.iter().map(|&n| self.tree.tree.tokens[n]));
        self.observe(pos, true, path)?;
        self.prepare(self.tree.tree.len())
    }

    fn draft(&mut self, root: u32, max_nodes: usize) -> Res<Option<DraftTree>> {
        let Some(d) = &mut self.drafter else { return Ok(None) };
        self.linear.check()?;
        let _spin = enter_decode_spin();
        let target = DraftContext { linear: &mut *self.linear, embed: &self.embed, head: &self.head };
        d.draft(target, root, max_nodes.min(self.head.max_rows()))
    }

    fn take_draft_stats(&mut self) -> DraftStats {
        self.drafter.as_mut().map(|d| d.take_stats()).unwrap_or_default()
    }

    fn save_state(&self, out: &mut Vec<u8>) -> Res<()> {
        self.state.save(out);
        match &self.drafter {
            Some(d) => d.save_state(out),
            None => Ok(()),
        }
    }

    fn load_state(&mut self, blob: &[u8]) -> Res<()> {
        self.reset();
        let rest = self.state.load(blob)?;
        match &mut self.drafter {
            Some(d) => d.load_state(rest),
            None if rest.is_empty() => Ok(()),
            None => Err("saved state belongs to a model with a drafter".into()),
        }
    }
}

#[cfg(test)]
#[path = "model_tests.rs"]
mod tests;
