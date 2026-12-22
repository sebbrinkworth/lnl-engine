//! INT8-KV grouped-query attention with runtime geometry.
//!
//! The kernels in [`kernels`] are fixed at 128-wide heads and four query heads
//! per tile. The drivers here map any model onto them through [`AttnGeom`]:
//! full (growable cache) and sliding (ring cache) layers, each in chunk form
//! (prefill / decode) and tree form (speculative verification).
//!
//! Fused QKV rows are laid out `[q | k | v | gate?]` in f16, exactly as the DPU
//! writes them.

pub mod kernels;
mod sums;

use std::ops::Range;

use npu4_core::f16::f16_to_f32;

use crate::kv::{FullKvLayer, SlidingKvLayer, TreeLayerKv};
use crate::norm::{norm_rope_head, rmsnorm_f32};
use crate::pool::{num_cpu_threads, parallel_for, parallel_for_split};
use crate::quant::quantize_i8_vec;
use crate::rope::{rope_half_head, rope_interleaved_head, RopeTables};
use crate::simd::*;

pub use kernels::{HEAD_DIM, TILE_Q};
pub use sums::{AttnSums, HeadPart};
use kernels::*;

/// Attention layer geometry. Head width is fixed at [`HEAD_DIM`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttnGeom {
    pub q_heads: usize,
    pub kv_heads: usize,
    /// QKV rows end with one logit per query head; outputs are scaled by its
    /// sigmoid.
    pub gated: bool,
    /// Apply per-head RMSNorm to Q and K before RoPE.
    pub qk_norm: bool,
    pub norm_eps: f32,
}

impl AttnGeom {
    /// Check that the geometry maps onto the four-query-head tiles.
    pub fn validate(&self) -> Result<(), String> {
        let (q, kv) = (self.q_heads, self.kv_heads);
        if kv == 0 || q == 0 || q % (TILE_Q * kv) != 0 {
            return Err(format!(
                "unsupported attention geometry: {q} query heads must be a multiple of \
                 {TILE_Q} x {kv} KV heads"
            ));
        }
        Ok(())
    }

    /// Width of all query heads; also the attention output width.
    pub const fn q_dim(&self) -> usize {
        self.q_heads * HEAD_DIM
    }

    /// Width of all key (or value) heads.
    pub const fn kv_dim(&self) -> usize {
        self.kv_heads * HEAD_DIM
    }

    /// Width of one fused QKV row, i.e. the N of the DPU projection.
    pub const fn qkv_dim(&self) -> usize {
        self.q_dim() + 2 * self.kv_dim() + if self.gated { self.q_heads } else { 0 }
    }

    /// Four-head query tiles per row.
    const fn tiles(&self) -> usize {
        self.q_heads / TILE_Q
    }

    /// Query tiles sharing one KV head.
    const fn tiles_per_kv(&self) -> usize {
        self.tiles() / self.kv_heads
    }
}

/// Reusable buffers for up to `max_m` rows of one geometry.
pub struct AttnScratch {
    geom: AttnGeom,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    gate: Vec<f32>,
    kbuf: Vec<i8>,
    vbuf: Vec<i8>,
    ksc: Vec<f32>,
    vsc: Vec<f32>,
}

impl AttnScratch {
    /// Panics on a geometry [`AttnGeom::validate`] rejects.
    pub fn new(geom: AttnGeom, max_m: usize) -> Self {
        if let Err(e) = geom.validate() {
            panic!("{e}");
        }
        let max_m = max_m.max(1);
        Self {
            geom,
            q: vec![0f32; max_m * geom.q_dim()],
            k: vec![0f32; max_m * geom.kv_dim()],
            v: vec![0f32; max_m * geom.kv_dim()],
            gate: vec![1f32; max_m * geom.q_heads],
            kbuf: Vec::new(),
            vbuf: Vec::new(),
            ksc: Vec::new(),
            vsc: Vec::new(),
        }
    }

    pub fn geom(&self) -> AttnGeom {
        self.geom
    }

    /// Normalised and rotated queries `[m, q_dim]` of the last prepared rows.
    pub fn queries(&self, m: usize) -> &[f32] {
        &self.q[..m * self.geom.q_dim()]
    }

    /// Their gates `[m, q_heads]`.
    pub fn gates(&self, m: usize) -> &[f32] {
        &self.gate[..m * self.geom.q_heads]
    }

    fn ensure_window(&mut self, slots: usize) {
        if self.ksc.len() < slots {
            self.kbuf.resize(slots * HEAD_DIM, 0);
            self.vbuf.resize(slots * HEAD_DIM, 0);
            self.ksc.resize(slots, 0.0);
            self.vsc.resize(slots, 0.0);
        }
    }
}

/// Q/K RMSNorm weights, each `[128]`. Empty when the geometry has no QK norm.
#[derive(Clone, Copy)]
pub struct QkNorm<'a> {
    pub q: &'a [f32],
    pub k: &'a [f32],
}

impl QkNorm<'_> {
    pub const NONE: QkNorm<'static> = QkNorm { q: &[], k: &[] };

    fn check(&self, g: &AttnGeom) {
        if g.qk_norm {
            assert!(self.q.len() >= HEAD_DIM && self.k.len() >= HEAD_DIM);
        }
    }
}

/// Raw views of one attention prep pass. Every row writes disjoint slices, so
/// rows may run in parallel.
#[derive(Clone, Copy)]
struct PrepRows {
    geom: AttnGeom,
    qkv: *const u16,
    q: *mut f32,
    k: *mut f32,
    v: *mut f32,
    gate: *mut f32,
    q_norm: *const f32,
    k_norm: *const f32,
    cos: *const f32,
    sin: *const f32,
    interleaved: bool,
}

// Raw pointers into buffers borrowed for the whole pass; rows are disjoint.
unsafe impl Send for PrepRows {}
unsafe impl Sync for PrepRows {}

impl PrepRows {
    fn new(scratch: &mut AttnScratch, qkv: &[u16], m: usize, norm: QkNorm, rope: &RopeTables) -> Self {
        let geom = scratch.geom;
        norm.check(&geom);
        assert!(qkv.len() >= m * geom.qkv_dim(), "qkv buffer too small");
        assert!(scratch.q.len() >= m * geom.q_dim(), "attention scratch too small");
        assert!(rope.cos.len() >= m * 64 && rope.sin.len() >= m * 64, "rope tables not prepared");
        Self {
            geom,
            qkv: qkv.as_ptr(),
            q: scratch.q.as_mut_ptr(),
            k: scratch.k.as_mut_ptr(),
            v: scratch.v.as_mut_ptr(),
            gate: scratch.gate.as_mut_ptr(),
            q_norm: norm.q.as_ptr(),
            k_norm: norm.k.as_ptr(),
            cos: rope.cos.as_ptr(),
            sin: rope.sin.as_ptr(),
            interleaved: false,
        }
    }

    /// Parse row `j` from f16, apply gate sigmoid, Q/K norm and RoPE, then hand
    /// each KV head's quantized `(head, k_codes, k_scale, v_codes, v_scale)`
    /// to `store`.
    unsafe fn run(
        &self,
        j: usize,
        mut store: impl FnMut(usize, &[i8; HEAD_DIM], f32, &[i8; HEAD_DIM], f32),
    ) {
        let g = &self.geom;
        let (qd, kd) = (g.q_dim(), g.kv_dim());
        let row = std::slice::from_raw_parts(self.qkv.add(j * g.qkv_dim()), g.qkv_dim());
        let q = self.q.add(j * qd);
        let k = self.k.add(j * kd);
        let v = self.v.add(j * kd);
        f16_to_f32_slice(&row[..qd], std::slice::from_raw_parts_mut(q, qd));
        f16_to_f32_slice(&row[qd..qd + kd], std::slice::from_raw_parts_mut(k, kd));
        f16_to_f32_slice(&row[qd + kd..qd + 2 * kd], std::slice::from_raw_parts_mut(v, kd));
        if g.gated {
            for h in 0..g.q_heads {
                *self.gate.add(j * g.q_heads + h) = sigmoid(f16_to_f32(row[qd + 2 * kd + h]));
            }
        }
        let cos = self.cos.add(j * 64);
        let sin = self.sin.add(j * 64);
        for (x, heads, w) in [(q, g.q_heads, self.q_norm), (k, g.kv_heads, self.k_norm)] {
            for h in 0..heads {
                let x = x.add(h * HEAD_DIM);
                if self.interleaved {
                    if g.qk_norm {
                        norm_head_in_place(x, w, g.norm_eps);
                    }
                    rope_interleaved_head(x, cos, sin);
                } else if g.qk_norm {
                    norm_rope_head(x, w, cos, sin, g.norm_eps);
                } else {
                    rope_half_head(x, cos, sin);
                }
            }
        }
        let mut kc = [0i8; HEAD_DIM];
        let mut vc = [0i8; HEAD_DIM];
        for h in 0..g.kv_heads {
            let ks = quantize_i8_vec(std::slice::from_raw_parts(k.add(h * HEAD_DIM), HEAD_DIM), &mut kc);
            let vs = quantize_i8_vec(std::slice::from_raw_parts(v.add(h * HEAD_DIM), HEAD_DIM), &mut vc);
            store(h, &kc, ks, &vc, vs);
        }
    }
}

/// RMSNorm of one head.
///
/// # Safety
/// `x` and `w` must be valid for 128 floats.
unsafe fn norm_head_in_place(x: *mut f32, w: *const f32, eps: f32) {
    let head = std::slice::from_raw_parts_mut(x, HEAD_DIM);
    let mut src = [0f32; HEAD_DIM];
    src.copy_from_slice(head);
    rmsnorm_f32(&src, std::slice::from_raw_parts(w, HEAD_DIM), eps, head);
}

/// Mutable raw view of head-major K/V storage.
#[derive(Clone, Copy)]
struct KvRaw {
    k: *mut i8,
    v: *mut i8,
    ks: *mut f32,
    vs: *mut f32,
}

unsafe impl Send for KvRaw {}
unsafe impl Sync for KvRaw {}

impl KvRaw {
    fn new(k: &mut [i8], v: &mut [i8], ks: &mut [f32], vs: &mut [f32]) -> Self {
        Self { k: k.as_mut_ptr(), v: v.as_mut_ptr(), ks: ks.as_mut_ptr(), vs: vs.as_mut_ptr() }
    }

    #[inline]
    unsafe fn put(&self, slot: usize, kc: &[i8; HEAD_DIM], ks: f32, vc: &[i8; HEAD_DIM], vs: f32) {
        std::ptr::copy_nonoverlapping(kc.as_ptr(), self.k.add(slot * HEAD_DIM), HEAD_DIM);
        std::ptr::copy_nonoverlapping(vc.as_ptr(), self.v.add(slot * HEAD_DIM), HEAD_DIM);
        *self.ks.add(slot) = ks;
        *self.vs.add(slot) = vs;
    }
}

/// Copy `hist` ring slots starting at token `start` into contiguous per-head
/// rows of `stride` slots (at most two spans per head).
fn copy_ring_window(
    ring: KvRaw,
    flat: KvRaw,
    kv_heads: usize,
    win: usize,
    stride: usize,
    start: usize,
    hist: usize,
) {
    if hist == 0 {
        return;
    }
    let copy_head = |h: usize| unsafe {
        let (ring, flat) = (&ring, &flat);
        let first_slot = start & (win - 1);
        let first = (win - first_slot).min(hist);
        for (src, dst, n) in [(first_slot, 0, first), (0, first, hist - first)] {
            let (s, d) = (h * win + src, h * stride + dst);
            std::ptr::copy_nonoverlapping(ring.k.add(s * HEAD_DIM), flat.k.add(d * HEAD_DIM), n * HEAD_DIM);
            std::ptr::copy_nonoverlapping(ring.v.add(s * HEAD_DIM), flat.v.add(d * HEAD_DIM), n * HEAD_DIM);
            std::ptr::copy_nonoverlapping(ring.ks.add(s), flat.ks.add(d), n);
            std::ptr::copy_nonoverlapping(ring.vs.add(s), flat.vs.add(d), n);
        }
    };
    if hist >= 8 && num_cpu_threads() > 1 {
        parallel_for(kv_heads, copy_head);
    } else {
        (0..kv_heads).for_each(copy_head);
    }
}

/// Set bits of `mask` below `m_pad`, stably sorted by node depth.
fn ancestors_by_depth(mut mask: u64, depth: &[i32], m_pad: usize) -> ([usize; 64], usize) {
    let mut order = [0usize; 64];
    let mut n = 0usize;
    while mask != 0 {
        let b = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        if b < m_pad {
            order[n] = b;
            n += 1;
        }
    }
    order[..n].sort_by_key(|&b| depth[b]);
    (order, n)
}

/// Full-attention layer: fused per-row prep and INT8 KV append in one parallel
/// pass, then causal attention over every past key.
#[allow(clippy::too_many_arguments)]
pub fn attention_full(
    scratch: &mut AttnScratch,
    kv: &mut FullKvLayer,
    pos_start: usize,
    m: usize,
    qkv_f16: &[u16],
    norm: QkNorm,
    rope: &RopeTables,
    out_f32: &mut [f32],
) {
    attention_append(scratch, kv, pos_start, m, qkv_f16, norm, rope, true);
    attend_cached(scratch, kv, pos_start, 0..m, true, 0, Dest::Gated(out_f32));
}

/// Attention of a drafter block with interleaved RoPE: each of the `m` rows sees
/// the `pos_start` cached positions and the whole block. The block's keys are
/// left in `kv` after `pos_start`, for the caller to overwrite.
#[allow(clippy::too_many_arguments)]
pub fn attention_block(
    scratch: &mut AttnScratch,
    kv: &mut FullKvLayer,
    pos_start: usize,
    m: usize,
    qkv_f16: &[u16],
    norm: QkNorm,
    rope: &RopeTables,
    out_f32: &mut [f32],
) {
    attention_append(scratch, kv, pos_start, m, qkv_f16, norm, rope, false);
    attend_cached(scratch, kv, pos_start, 0..m, false, 0, Dest::Gated(out_f32));
}

/// Cache keys and values computed elsewhere, for [`attention_block`]. Row `j` of
/// `rows_f16` holds position `pos_start + j`: `[kv_heads * 128]` keys at column
/// `at`, not yet normalised or rotated, then as many values.
#[allow(clippy::too_many_arguments)]
pub fn append_block_context(
    kv: &mut FullKvLayer,
    pos_start: usize,
    m: usize,
    rows_f16: &[u16],
    stride: usize,
    at: usize,
    k_norm: &[f32],
    eps: f32,
    rope: &RopeTables,
) {
    let (heads, cap, dim) = (kv.kv_heads, kv.cap, kv.kv_heads * HEAD_DIM);
    assert!(pos_start + m <= cap && k_norm.len() >= HEAD_DIM);
    assert!(at + 2 * dim <= stride && rows_f16.len() >= m * stride);
    assert!(rope.cos.len() >= m * 64 && rope.sin.len() >= m * 64, "rope tables not prepared");
    let store = KvRaw::new(&mut kv.k, &mut kv.v, &mut kv.k_scale, &mut kv.v_scale);
    parallel_for(m, |j| {
        let store = &store;
        let row = &rows_f16[j * stride + at..][..2 * dim];
        let (cos, sin) = (&rope.cos[j * 64..], &rope.sin[j * 64..]);
        let (mut k, mut v) = ([0f32; HEAD_DIM], [0f32; HEAD_DIM]);
        let (mut kc, mut vc) = ([0i8; HEAD_DIM], [0i8; HEAD_DIM]);
        for h in 0..heads {
            f16_to_f32_slice(&row[h * HEAD_DIM..][..HEAD_DIM], &mut k);
            f16_to_f32_slice(&row[dim + h * HEAD_DIM..][..HEAD_DIM], &mut v);
            // One head of 128, 64 rotation pairs; slot `pos_start + j` of each
            // head belongs to this task and lies below `cap`.
            unsafe {
                norm_head_in_place(k.as_mut_ptr(), k_norm.as_ptr(), eps);
                rope_interleaved_head(k.as_mut_ptr(), cos.as_ptr(), sin.as_ptr());
                let (ks, vs) = (quantize_i8_vec(&k, &mut kc), quantize_i8_vec(&v, &mut vc));
                store.put(h * cap + pos_start + j, &kc, ks, &vc, vs);
            }
        }
    });
}

/// First half of attention over a growable cache: queries go to `scratch`, keys
/// and values to `kv` after `pos_start`. Without `causal`, positions are as in
/// [`attention_block`].
#[allow(clippy::too_many_arguments)]
pub fn attention_append(
    scratch: &mut AttnScratch,
    kv: &mut FullKvLayer,
    pos_start: usize,
    m: usize,
    qkv_f16: &[u16],
    norm: QkNorm,
    rope: &RopeTables,
    causal: bool,
) {
    assert_eq!(kv.kv_heads, scratch.geom.kv_heads);
    assert!(pos_start + m <= kv.cap);
    let cap = kv.cap;
    let prep = PrepRows { interleaved: !causal, ..PrepRows::new(scratch, qkv_f16, m, norm, rope) };
    let store = KvRaw::new(&mut kv.k, &mut kv.v, &mut kv.k_scale, &mut kv.v_scale);
    parallel_for(m, |j| unsafe {
        let (prep, store) = (&prep, &store);
        prep.run(j, |h, kc, ks, vc, vs| store.put(h * cap + pos_start + j, kc, ks, vc, vs));
    });
}

/// The rest of [`attention_full`] for some of its rows, whose outputs go to
/// `out_f32` from its start, or, without `causal`, of [`attention_block`].
pub fn attention_cached(scratch: &AttnScratch, kv: &FullKvLayer, pos_start: usize, rows: Range<usize>, causal: bool, out_f32: &mut [f32]) {
    attend_cached(scratch, kv, pos_start, rows, causal, 0, Dest::Gated(out_f32));
}

/// As [`attention_cached`], over the keys from `from` on, a multiple of 64.
/// Needs [`has_partial_sums`].
pub fn attention_tail(
    scratch: &AttnScratch,
    kv: &FullKvLayer,
    from: usize,
    pos_start: usize,
    rows: Range<usize>,
    causal: bool,
    sums: &mut AttnSums,
) {
    attend_cached(scratch, kv, pos_start, rows, causal, from, Dest::Sums(sums));
}

/// Whether this CPU's kernels can leave a softmax unfinished.
pub fn has_partial_sums() -> bool {
    has_avxvnni_int8()
}

/// Finished, gated outputs `[m, q_dim]`, or sums to be continued.
enum Dest<'a> {
    Gated(&'a mut [f32]),
    Sums(&'a mut AttnSums),
}

impl Dest<'_> {
    /// Outputs of `m` rows and, for sums, where the running softmax goes.
    fn pointers(self, geom: &AttnGeom, m: usize) -> (usize, Option<(usize, usize)>) {
        match self {
            Dest::Gated(out) => {
                assert!(out.len() >= m * geom.q_dim());
                (out.as_mut_ptr() as usize, None)
            }
            Dest::Sums(s) => {
                assert!(has_partial_sums());
                let (acc, max, sum) = s.start(geom, m);
                (acc as usize, Some((max as usize, sum as usize)))
            }
        }
    }
}

/// The softmax state of a tile's rows from `r0` on.
fn partial_at(stats: Option<(usize, usize)>, q_heads: usize, r0: usize, tile: usize) -> Option<Partial> {
    let at = r0 * q_heads + tile * TILE_Q;
    // SAFETY: `start` made room for all rows.
    stats.map(|(max, sum)| unsafe { Partial { max: (max as *mut f32).add(at), sum: (sum as *mut f32).add(at), stride: q_heads } })
}

/// Attend with the chunk's rows `rows` over all past keys from `from` on and,
/// unless `causal`, the whole chunk (which `rows` must then be).
fn attend_cached(
    scratch: &AttnScratch,
    kv: &FullKvLayer,
    pos_start: usize,
    rows: Range<usize>,
    causal: bool,
    from: usize,
    dest: Dest,
) {
    let geom = scratch.geom;
    let (qd, nq, nt, tpk) = (geom.q_dim(), geom.q_heads, geom.tiles(), geom.tiles_per_kv());
    assert_eq!(kv.kv_heads, geom.kv_heads);
    let (first, m) = (rows.start, rows.len());
    assert!(scratch.q.len() >= rows.end * qd && (causal || first == 0));
    // A causal row sees what is cached and the chunk's rows up to itself.
    let pos_start = pos_start + first;
    assert!(pos_start + m <= kv.cap && from <= pos_start && from % TILE_B == 0);
    let cap = kv.cap;
    let (oaddr, stats) = dest.pointers(&geom, m);
    let qaddr = scratch.q[first * qd..].as_ptr() as usize;
    let gaddr = scratch.gate[first * nq..].as_ptr() as usize;
    let kaddr = kv.k.as_ptr() as usize;
    let vaddr = kv.v.as_ptr() as usize;
    let ksaddr = kv.k_scale.as_ptr() as usize;
    let vsaddr = kv.v_scale.as_ptr() as usize;
    if has_avxvnni_int8() {
        let groups = m.div_ceil(TILE_R);
        let tasks = nt * groups;
        let run_task = |tile: usize, g: usize| {
            let kvh = tile / tpk;
            let j0 = g * TILE_R;
            let rows = (m - j0).min(TILE_R);
            let starts = [0usize; TILE_R];
            let mut ends = [0usize; TILE_R];
            for r in 0..rows {
                ends[r] = pos_start - from + if causal { j0 + r + 1 } else { m };
            }
            unsafe {
                let kbase = (kaddr as *const i8).add((kvh * cap + from) * HEAD_DIM);
                let vbase = (vaddr as *const i8).add((kvh * cap + from) * HEAD_DIM);
                let ksc = (ksaddr as *const f32).add(kvh * cap + from);
                let vsc = (vsaddr as *const f32).add(kvh * cap + from);
                let qbase = (qaddr as *const f32)
                    .add(j0 * qd + tile * TILE_Q * HEAD_DIM);
                let gbase = (gaddr as *const f32)
                    .add(j0 * nq + tile * TILE_Q);
                let dst = (oaddr as *mut f32)
                    .add(j0 * qd + tile * TILE_Q * HEAD_DIM);
                vnni_attend_group(
                    kbase,
                    vbase,
                    ksc,
                    vsc,
                    &starts[..rows],
                    &ends[..rows],
                    false,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    &[],
                    0,
                    qbase,
                    qd,
                    gbase,
                    nq,
                    dst,
                    qd,
                    partial_at(stats, nq, j0, tile),
                );
            }
        };
        if !causal && groups == 2 {
            // Every row has the same keys: size the tasks to the core speeds.
            parallel_for_split(nt, nt, |big, tile| run_task(tile, usize::from(!big)));
        } else {
            parallel_for(tasks, |task| run_task(task % nt, task / nt));
        }
        return;
    }
    let tasks = m * nt;
    parallel_for(tasks, |task| {
        let j = task / nt;
        let tile = task % nt;
            let kvh = tile / tpk;
        let n_keys = pos_start + if causal { j + 1 } else { m };
        unsafe {
            let qrow = std::slice::from_raw_parts(
                (qaddr as *const f32).add(j * qd + tile * TILE_Q * HEAD_DIM),
                TILE_Q * HEAD_DIM,
            );
            let mut q16 = [0i16; 4 * HEAD_DIM];
            let mut qs = [0f32; 4];
            quantize_4heads_q(qrow, &mut q16, &mut qs);
            let kbase = (kaddr as *const i8).add(kvh * cap * HEAD_DIM);
            let vbase = (vaddr as *const i8).add(kvh * cap * HEAD_DIM);
            let ksc = (ksaddr as *const f32).add(kvh * cap);
            let vsc = (vsaddr as *const f32).add(kvh * cap);
            let gate4 = (gaddr as *const f32).add(j * nq + tile * TILE_Q);
            let dst = (oaddr as *mut f32).add(j * qd + tile * TILE_Q * HEAD_DIM);
            dispatch_attend4(
                kbase, vbase, ksc, vsc, n_keys, q16.as_ptr(), qs.as_ptr(), gate4, dst,
            );
        }
    });
}

/// Sliding-window attention layer: linearizes the ring window, appends the
/// chunk to both ring and linear copy, then attends within the window.
#[allow(clippy::too_many_arguments)]
pub fn attention_sliding(
    scratch: &mut AttnScratch,
    kv: &mut SlidingKvLayer,
    pos_start: usize,
    m: usize,
    qkv_f16: &[u16],
    norm: QkNorm,
    rope: &RopeTables,
    out_f32: &mut [f32],
) {
    let geom = scratch.geom;
    let (qd, nq, nt, tpk) = (geom.q_dim(), geom.q_heads, geom.tiles(), geom.tiles_per_kv());
    let (nkv, win) = (geom.kv_heads, kv.window);
    assert_eq!(kv.kv_heads, nkv);
    assert!(m <= win, "chunk of {m} rows exceeds the {win}-slot ring");
    assert!(out_f32.len() >= m * qd);
    let hist_start = pos_start.saturating_sub(win - 1);
    let hist = pos_start - hist_start;
    let stride = hist + m;
    scratch.ensure_window(nkv * stride);
    let ring = KvRaw::new(&mut kv.k, &mut kv.v, &mut kv.k_scale, &mut kv.v_scale);
    let flat = KvRaw::new(&mut scratch.kbuf, &mut scratch.vbuf, &mut scratch.ksc, &mut scratch.vsc);
    copy_ring_window(ring, flat, nkv, win, stride, hist_start, hist);
    let prep = PrepRows::new(scratch, qkv_f16, m, norm, rope);
    parallel_for(m, |j| unsafe {
        let (prep, ring, flat) = (&prep, &ring, &flat);
        let slot = (pos_start + j) & (win - 1);
        prep.run(j, |h, kc, ks, vc, vs| {
            ring.put(h * win + slot, kc, ks, vc, vs);
            flat.put(h * stride + hist + j, kc, ks, vc, vs);
        });
    });
    let qaddr = scratch.q.as_ptr() as usize;
    let gaddr = scratch.gate.as_ptr() as usize;
    let kbaddr = scratch.kbuf.as_ptr() as usize;
    let vbaddr = scratch.vbuf.as_ptr() as usize;
    let ksaddr = scratch.ksc.as_ptr() as usize;
    let vsaddr = scratch.vsc.as_ptr() as usize;
    let oaddr = out_f32.as_mut_ptr() as usize;
    if has_avxvnni_int8() {
        let groups = m.div_ceil(TILE_R);
        let tasks = nt * groups;
        parallel_for(tasks, |task| {
            let tile = task % nt;
            let kvh = tile / tpk;
            let g = task / nt;
            let j0 = g * TILE_R;
            let rows = (m - j0).min(TILE_R);
            let mut starts = [0usize; TILE_R];
            let mut ends = [0usize; TILE_R];
            for r in 0..rows {
                let j = j0 + r;
                let n_total = hist + j + 1;
                let n_keys = n_total.min(win);
                starts[r] = n_total - n_keys;
                ends[r] = n_total;
            }
            unsafe {
                let kbase = (kbaddr as *const i8).add(kvh * stride * HEAD_DIM);
                let vbase = (vbaddr as *const i8).add(kvh * stride * HEAD_DIM);
                let ksc = (ksaddr as *const f32).add(kvh * stride);
                let vsc = (vsaddr as *const f32).add(kvh * stride);
                let qbase = (qaddr as *const f32)
                    .add(j0 * qd + tile * TILE_Q * HEAD_DIM);
                let gbase = (gaddr as *const f32)
                    .add(j0 * nq + tile * TILE_Q);
                let dst = (oaddr as *mut f32)
                    .add(j0 * qd + tile * TILE_Q * HEAD_DIM);
                vnni_attend_group(
                    kbase,
                    vbase,
                    ksc,
                    vsc,
                    &starts[..rows],
                    &ends[..rows],
                    false,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    &[],
                    0,
                    qbase,
                    qd,
                    gbase,
                    nq,
                    dst,
                    qd,
                    None,
                );
            }
        });
        return;
    }
    let tasks = m * nt;
    parallel_for(tasks, |task| {
        let j = task / nt;
        let tile = task % nt;
            let kvh = tile / tpk;
        let end_idx = hist + j;
        let n_total = end_idx + 1;
        let n_keys = n_total.min(win);
        let start_idx = n_total - n_keys;
        unsafe {
            let qrow = std::slice::from_raw_parts(
                (qaddr as *const f32).add(j * qd + tile * TILE_Q * HEAD_DIM),
                TILE_Q * HEAD_DIM,
            );
            let mut q16 = [0i16; 4 * HEAD_DIM];
            let mut qs = [0f32; 4];
            quantize_4heads_q(qrow, &mut q16, &mut qs);
            let kbase = (kbaddr as *const i8).add((kvh * stride + start_idx) * HEAD_DIM);
            let vbase = (vbaddr as *const i8).add((kvh * stride + start_idx) * HEAD_DIM);
            let ksc = (ksaddr as *const f32).add(kvh * stride + start_idx);
            let vsc = (vsaddr as *const f32).add(kvh * stride + start_idx);
            let gate4 = (gaddr as *const f32).add(j * nq + tile * TILE_Q);
            let dst = (oaddr as *mut f32).add(j * qd + tile * TILE_Q * HEAD_DIM);
            dispatch_attend4(
                kbase, vbase, ksc, vsc, n_keys, q16.as_ptr(), qs.as_ptr(), gate4, dst,
            );
        }
    });
}

/// First half of tree attention: parse the round's QKV rows, apply Q/K norm and
/// RoPE at per-node positions, and quantize node K/V into `tree_kv`. Only the
/// `m_real` real nodes are processed; padded rows cost nothing.
pub fn attention_tree_prepare(
    scratch: &mut AttnScratch,
    qkv_f16: &[u16],
    m_real: usize,
    m_pad: usize,
    norm: QkNorm,
    rope: &RopeTables,
    tree_kv: &mut TreeLayerKv,
) {
    assert!(m_real <= m_pad);
    assert_eq!(tree_kv.kv_heads, scratch.geom.kv_heads);
    tree_kv.ensure_m_pad(m_pad);
    let prep = PrepRows::new(scratch, qkv_f16, m_real, norm, rope);
    let store = KvRaw::new(&mut tree_kv.k, &mut tree_kv.v, &mut tree_kv.k_scale, &mut tree_kv.v_scale);
    parallel_for(m_real, |r| unsafe {
        let (prep, store) = (&prep, &store);
        prep.run(r, |h, kc, ks, vc, vs| store.put(h * m_pad + r, kc, ks, vc, vs));
    });
}

/// Full-attention tree verification: each node attends to the committed prefix
/// `0..base_pos` plus its ancestor chain (mask bit set, including itself).
#[allow(clippy::too_many_arguments)]
pub fn attention_tree_full(
    scratch: &AttnScratch,
    kv: &FullKvLayer,
    base_pos: usize,
    m_real: usize,
    depth: &[i32],
    anc: &[u64],
    tree_kv: &TreeLayerKv,
    out_f32: &mut [f32],
) {
    attend_tree(scratch, kv, 0, base_pos, m_real, depth, anc, tree_kv, Dest::Gated(out_f32));
}

/// The part of [`attention_tree_full`] over keys from `from` on, a multiple of
/// 64. Needs [`has_partial_sums`].
#[allow(clippy::too_many_arguments)]
pub fn attention_tree_tail(
    scratch: &AttnScratch,
    kv: &FullKvLayer,
    from: usize,
    base_pos: usize,
    m_real: usize,
    depth: &[i32],
    anc: &[u64],
    tree_kv: &TreeLayerKv,
    sums: &mut AttnSums,
) {
    attend_tree(scratch, kv, from, base_pos, m_real, depth, anc, tree_kv, Dest::Sums(sums));
}

#[allow(clippy::too_many_arguments)]
fn attend_tree(
    scratch: &AttnScratch,
    kv: &FullKvLayer,
    from: usize,
    base_pos: usize,
    m_real: usize,
    depth: &[i32],
    anc: &[u64],
    tree_kv: &TreeLayerKv,
    dest: Dest,
) {
    assert!(anc.len() >= m_real && depth.len() >= m_real);
    let geom = scratch.geom;
    let (qd, nq, nt, tpk) = (geom.q_dim(), geom.q_heads, geom.tiles(), geom.tiles_per_kv());
    let m_pad = tree_kv.m_pad;
    assert!(kv.kv_heads == geom.kv_heads && tree_kv.kv_heads == geom.kv_heads);
    assert!(base_pos <= kv.cap && m_real <= m_pad && m_pad <= 64);
    assert!(from <= base_pos && from % TILE_B == 0);
    let (oaddr, stats) = dest.pointers(&geom, m_real);
    let cap = kv.cap;
    let qaddr = scratch.q.as_ptr() as usize;
    let gaddr = scratch.gate.as_ptr() as usize;
    let kaddr = kv.k.as_ptr() as usize;
    let vaddr = kv.v.as_ptr() as usize;
    let ksaddr = kv.k_scale.as_ptr() as usize;
    let vsaddr = kv.v_scale.as_ptr() as usize;
    let tkaddr = tree_kv.k.as_ptr() as usize;
    let tvaddr = tree_kv.v.as_ptr() as usize;
    let tksaddr = tree_kv.k_scale.as_ptr() as usize;
    let tvsaddr = tree_kv.v_scale.as_ptr() as usize;
    if has_avxvnni_int8() && (base_pos >= 512 || base_pos + m_real <= 512 || stats.is_some()) {
        let dual = base_pos + m_real <= 512 && stats.is_none();
        let group_rows = TILE_R;
        let groups = m_real.div_ceil(group_rows);
        let run_task = |tile: usize, r0: usize, rows: usize| unsafe {
            let kvh = tile / tpk;
            let pk = (kaddr as *const i8).add((kvh * cap + from) * HEAD_DIM);
            let pv = (vaddr as *const i8).add((kvh * cap + from) * HEAD_DIM);
            let pks = (ksaddr as *const f32).add(kvh * cap + from);
            let pvs = (vsaddr as *const f32).add(kvh * cap + from);
            let tk = (tkaddr as *const i8).add(kvh * m_pad * HEAD_DIM);
            let tv = (tvaddr as *const i8).add(kvh * m_pad * HEAD_DIM);
            let tks = (tksaddr as *const f32).add(kvh * m_pad);
            let tvs = (tvsaddr as *const f32).add(kvh * m_pad);
            let qbase = (qaddr as *const f32)
                .add(r0 * qd + tile * TILE_Q * HEAD_DIM);
            let gbase = (gaddr as *const f32)
                .add(r0 * nq + tile * TILE_Q);
            let outbase = (oaddr as *mut f32)
                .add(r0 * qd + tile * TILE_Q * HEAD_DIM);
            if dual {
                vnni_tree_group::<true>(
                    pk, pv, pks, pvs, base_pos - from, tk, tv, tks, tvs, rows, depth,
                    &anc[r0..r0 + rows], qbase, qd, gbase, nq,
                    outbase, qd, partial_at(stats, nq, r0, tile),
                );
            } else {
                vnni_tree_group::<false>(
                    pk, pv, pks, pvs, base_pos - from, tk, tv, tks, tvs, rows, depth,
                    &anc[r0..r0 + rows], qbase, qd, gbase, nq,
                    outbase, qd, partial_at(stats, nq, r0, tile),
                );
            }
        };
        if groups == 2 {
            // Asymmetric P-core (10 rows) / E-core (6 rows) split.
            parallel_for_split(nt, nt, |big, t| {
                let tile = t;
                if big {
                    run_task(tile, 0, group_rows);
                } else {
                    run_task(tile, group_rows, m_real - group_rows);
                }
            });
        } else {
            let tasks = nt * groups;
            parallel_for(tasks, |task| {
                let tile = task % nt;
                let g = task / nt;
                let r0 = g * group_rows;
                run_task(tile, r0, (m_real - r0).min(group_rows));
            });
        }
        return;
    }
    if has_avxvnni_int8() {
        let tasks = m_real * nt;
        parallel_for(tasks, |task| {
            let node = task / nt;
            let tile = task % nt;
            let kvh = tile / tpk;
            unsafe {
                let (order, n_anc) = ancestors_by_depth(anc[node], depth, m_pad);
                let pk = (kaddr as *const i8).add(kvh * cap * HEAD_DIM);
                let pv = (vaddr as *const i8).add(kvh * cap * HEAD_DIM);
                let pks = (ksaddr as *const f32).add(kvh * cap);
                let pvs = (vsaddr as *const f32).add(kvh * cap);
                let tk = (tkaddr as *const i8).add(kvh * m_pad * HEAD_DIM);
                let tv = (tvaddr as *const i8).add(kvh * m_pad * HEAD_DIM);
                let tks = (tksaddr as *const f32).add(kvh * m_pad);
                let tvs = (tvsaddr as *const f32).add(kvh * m_pad);
                let qrow = (qaddr as *const f32)
                    .add(node * qd + tile * TILE_Q * HEAD_DIM);
                let gate4 = (gaddr as *const f32).add(node * nq + tile * TILE_Q);
                let dst = (oaddr as *mut f32)
                    .add(node * qd + tile * TILE_Q * HEAD_DIM);
                vnni_tree_row(
                    pk, pv, pks, pvs, base_pos, tk, tv, tks, tvs, &order[..n_anc], qrow,
                    gate4, dst,
                );
            }
        });
        return;
    }
    let tasks = m_real * nt;
    parallel_for(tasks, |task| {
        let node = task / nt;
        let tile = task % nt;
            let kvh = tile / tpk;
        unsafe {
            let pk = (kaddr as *const i8).add(kvh * cap * HEAD_DIM);
            let pv = (vaddr as *const i8).add(kvh * cap * HEAD_DIM);
            let pks = (ksaddr as *const f32).add(kvh * cap);
            let pvs = (vsaddr as *const f32).add(kvh * cap);
            let tk = (tkaddr as *const i8).add(kvh * m_pad * HEAD_DIM);
            let tv = (tvaddr as *const i8).add(kvh * m_pad * HEAD_DIM);
            let tks = (tksaddr as *const f32).add(kvh * m_pad);
            let tvs = (tvsaddr as *const f32).add(kvh * m_pad);
            let qrow = std::slice::from_raw_parts(
                (qaddr as *const f32).add(node * qd + tile * TILE_Q * HEAD_DIM),
                TILE_Q * HEAD_DIM,
            );
            let mut q16 = [0i16; 4 * HEAD_DIM];
            let mut qs = [0f32; 4];
            quantize_4heads_q(qrow, &mut q16, &mut qs);
            let gate4 = (gaddr as *const f32).add(node * nq + tile * TILE_Q);
            let dst = (oaddr as *mut f32).add(node * qd + tile * TILE_Q * HEAD_DIM);
            dispatch_attend4_tree(
                pk, pv, pks, pvs, base_pos, tk, tv, tks, tvs, anc[node], q16.as_ptr(),
                qs.as_ptr(), gate4, dst,
            );
        }
    });
}

/// Sliding-window tree verification: the ring prefix is copied
/// once, then each node attends to its own window plus its ancestor chain.
#[allow(clippy::too_many_arguments)]
pub fn attention_tree_sliding(
    scratch: &mut AttnScratch,
    kv: &SlidingKvLayer,
    base_pos: usize,
    m_real: usize,
    depth: &[i32],
    anc: &[u64],
    tree_kv: &TreeLayerKv,
    out_f32: &mut [f32],
) {
    let geom = scratch.geom;
    let (qd, nq, nt, tpk) = (geom.q_dim(), geom.q_heads, geom.tiles(), geom.tiles_per_kv());
    let (nkv, win) = (geom.kv_heads, kv.window);
    let m_pad = tree_kv.m_pad;
    assert!(kv.kv_heads == nkv && tree_kv.kv_heads == nkv);
    assert!(m_real <= m_pad && m_pad <= 64);
    assert!(out_f32.len() >= m_real * qd);
    assert!(anc.len() >= m_real && depth.len() >= m_real);
    let hist_len = base_pos.min(win);
    let ring_start = base_pos - hist_len;
    scratch.ensure_window(nkv * hist_len);
    // The ring is only read: tree verification never mutates committed state.
    let ring = KvRaw {
        k: kv.k.as_ptr() as *mut i8,
        v: kv.v.as_ptr() as *mut i8,
        ks: kv.k_scale.as_ptr() as *mut f32,
        vs: kv.v_scale.as_ptr() as *mut f32,
    };
    let flat = KvRaw::new(&mut scratch.kbuf, &mut scratch.vbuf, &mut scratch.ksc, &mut scratch.vsc);
    copy_ring_window(ring, flat, nkv, win, hist_len, ring_start, hist_len);
    let qaddr = scratch.q.as_ptr() as usize;
    let gaddr = scratch.gate.as_ptr() as usize;
    let kbaddr = scratch.kbuf.as_ptr() as usize;
    let vbaddr = scratch.vbuf.as_ptr() as usize;
    let ksaddr = scratch.ksc.as_ptr() as usize;
    let vsaddr = scratch.vsc.as_ptr() as usize;
    let tkaddr = tree_kv.k.as_ptr() as usize;
    let tvaddr = tree_kv.v.as_ptr() as usize;
    let tksaddr = tree_kv.k_scale.as_ptr() as usize;
    let tvsaddr = tree_kv.v_scale.as_ptr() as usize;
    let oaddr = out_f32.as_mut_ptr() as usize;
    if has_avxvnni_int8() && base_pos + m_real <= win {
        let group_rows = TILE_R;
        let groups = m_real.div_ceil(group_rows);
        let run_task = |tile: usize, r0: usize, rows: usize| unsafe {
            let kvh = tile / tpk;
            let pk = (kbaddr as *const i8).add(kvh * hist_len * HEAD_DIM);
            let pv = (vbaddr as *const i8).add(kvh * hist_len * HEAD_DIM);
            let pks = (ksaddr as *const f32).add(kvh * hist_len);
            let pvs = (vsaddr as *const f32).add(kvh * hist_len);
            let tk = (tkaddr as *const i8).add(kvh * m_pad * HEAD_DIM);
            let tv = (tvaddr as *const i8).add(kvh * m_pad * HEAD_DIM);
            let tks = (tksaddr as *const f32).add(kvh * m_pad);
            let tvs = (tvsaddr as *const f32).add(kvh * m_pad);
            let qbase = (qaddr as *const f32)
                .add(r0 * qd + tile * TILE_Q * HEAD_DIM);
            let gbase = (gaddr as *const f32)
                .add(r0 * nq + tile * TILE_Q);
            let outbase = (oaddr as *mut f32)
                .add(r0 * qd + tile * TILE_Q * HEAD_DIM);
            vnni_tree_group::<true>(
                pk, pv, pks, pvs, hist_len, tk, tv, tks, tvs, rows, depth,
                &anc[r0..r0 + rows], qbase, qd, gbase, nq, outbase,
                qd, None,
            );
        };
        if groups == 2 {
            parallel_for_split(nt, nt, |big, t| {
                let tile = t;
                if big {
                    run_task(tile, 0, group_rows);
                } else {
                    run_task(tile, group_rows, m_real - group_rows);
                }
            });
        } else {
            let tasks = nt * groups;
            parallel_for(tasks, |task| {
                let tile = task % nt;
                let g = task / nt;
                let r0 = g * group_rows;
                run_task(tile, r0, (m_real - r0).min(group_rows));
            });
        }
        return;
    }
    if has_avxvnni_int8() {
        let tasks = m_real * nt;
        parallel_for(tasks, |task| {
            let node = task / nt;
            let tile = task % nt;
            let kvh = tile / tpk;
            unsafe {
                let p = base_pos + depth[node] as usize;
                let ws = p.saturating_sub(win - 1);
                let pref_low = ws.max(ring_start);
                let start_idx = pref_low - ring_start;
                let prefix_len = hist_len - start_idx;
                let (order, n_anc) = ancestors_by_depth(anc[node], depth, m_pad);
                let pk = (kbaddr as *const i8)
                    .add((kvh * hist_len + start_idx) * HEAD_DIM);
                let pv = (vbaddr as *const i8)
                    .add((kvh * hist_len + start_idx) * HEAD_DIM);
                let pks = (ksaddr as *const f32).add(kvh * hist_len + start_idx);
                let pvs = (vsaddr as *const f32).add(kvh * hist_len + start_idx);
                let tk = (tkaddr as *const i8).add(kvh * m_pad * HEAD_DIM);
                let tv = (tvaddr as *const i8).add(kvh * m_pad * HEAD_DIM);
                let tks = (tksaddr as *const f32).add(kvh * m_pad);
                let tvs = (tvsaddr as *const f32).add(kvh * m_pad);
                let qrow = (qaddr as *const f32)
                    .add(node * qd + tile * TILE_Q * HEAD_DIM);
                let gate4 = (gaddr as *const f32).add(node * nq + tile * TILE_Q);
                let dst = (oaddr as *mut f32)
                    .add(node * qd + tile * TILE_Q * HEAD_DIM);
                vnni_tree_row(
                    pk, pv, pks, pvs, prefix_len, tk, tv, tks, tvs, &order[..n_anc], qrow,
                    gate4, dst,
                );
            }
        });
        return;
    }
    let tasks = m_real * nt;
    parallel_for(tasks, |task| {
        let node = task / nt;
        let tile = task % nt;
            let kvh = tile / tpk;
        let p = base_pos + depth[node] as usize;
        let ws = p.saturating_sub(win - 1);
        let pref_low = ws.max(ring_start);
        let start_idx = pref_low - ring_start;
        let n_pref = base_pos.saturating_sub(pref_low);
        unsafe {
            let pk = (kbaddr as *const i8).add((kvh * hist_len + start_idx) * HEAD_DIM);
            let pv = (vbaddr as *const i8).add((kvh * hist_len + start_idx) * HEAD_DIM);
            let pks = (ksaddr as *const f32).add(kvh * hist_len + start_idx);
            let pvs = (vsaddr as *const f32).add(kvh * hist_len + start_idx);
            let tk = (tkaddr as *const i8).add(kvh * m_pad * HEAD_DIM);
            let tv = (tvaddr as *const i8).add(kvh * m_pad * HEAD_DIM);
            let tks = (tksaddr as *const f32).add(kvh * m_pad);
            let tvs = (tvsaddr as *const f32).add(kvh * m_pad);
            let qrow = std::slice::from_raw_parts(
                (qaddr as *const f32).add(node * qd + tile * TILE_Q * HEAD_DIM),
                TILE_Q * HEAD_DIM,
            );
            let mut q16 = [0i16; 4 * HEAD_DIM];
            let mut qs = [0f32; 4];
            quantize_4heads_q(qrow, &mut q16, &mut qs);
            let gate4 = (gaddr as *const f32).add(node * nq + tile * TILE_Q);
            let dst = (oaddr as *mut f32).add(node * qd + tile * TILE_Q * HEAD_DIM);
            dispatch_attend4_tree(
                pk, pv, pks, pvs, n_pref, tk, tv, tks, tvs, anc[node], q16.as_ptr(),
                qs.as_ptr(), gate4, dst,
            );
        }
    });
}

#[cfg(test)]
mod tests;
