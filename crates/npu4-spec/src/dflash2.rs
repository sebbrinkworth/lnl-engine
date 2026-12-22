//! DFlash2 candidate selection.
//!
//! A drafter emits one block of [`BLOCK`] rows at once: row 0 is the anchor,
//! row `k` proposes tokens for depth `k`. For each row the selector keeps
//! [`TOP`] candidates and scores every (parent, child) pair with a rank-256
//! codebook product, then grows a best-first tree from those scores.
//!
//! The per-row correction `cm = lse(top) - lse(all)` is the log-mass covered by
//! the candidates and can never be positive. [`tail_cm`] keeps that invariant
//! when candidates were rescored and out-of-head tokens were injected.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use npu4_cpu::logits::rescored_full_lse;
use npu4_cpu::pool::parallel_for;
use npu4_cpu::simd::{dot_f32, logsumexp_row_f32};

use crate::tree::DraftTree;

/// Rows per draft block, the anchor row included.
pub const BLOCK: usize = 16;
/// Candidates kept per row.
pub const TOP: usize = 16;
/// Codebook rank.
pub const RANK: usize = 256;
/// Pair scores per depth: `[parent candidate][child candidate]`.
pub const PAIRS: usize = TOP * TOP;
/// Largest tree the selector builds, without the root.
pub const MAX_SELECT_NODES: usize = 31;

/// Predecessor / successor codebooks, each `[rows, RANK]`.
#[derive(Clone, Copy)]
pub struct Codebooks<'a> {
    pub pred: &'a [f32],
    pub succ: &'a [f32],
}

impl Codebooks<'_> {
    pub fn rows(&self) -> usize {
        self.pred.len().min(self.succ.len()) / RANK
    }
}

/// Per-row drafter output: `top_ids` / `top_vals` are `[BLOCK][TOP]`, `cm` is
/// `[BLOCK]` and `hidden` the `[BLOCK][RANK]` pair projection.
#[derive(Clone, Copy)]
pub struct BlockCandidates<'a> {
    pub top_ids: &'a [u32],
    pub top_vals: &'a [f32],
    pub cm: &'a [f32],
    pub hidden: &'a [f32],
}

/// Pair log-probabilities `[BLOCK - 1][TOP][TOP]` for depths `1..BLOCK`. At
/// depth 1 the anchor is the only parent, so only parent row 0 is finite.
pub fn pairwise_scores(books: Codebooks, b: BlockCandidates, anchor: u32) -> Result<Vec<f32>, String> {
    if b.top_ids.len() < BLOCK * TOP
        || b.top_vals.len() < BLOCK * TOP
        || b.cm.len() < BLOCK
        || b.hidden.len() < BLOCK * RANK
    {
        return Err("dflash2 selector: candidate block shape mismatch".into());
    }
    let ids = &b.top_ids[TOP..BLOCK * TOP];
    if let Some(t) = ids.iter().chain([&anchor]).find(|&&t| t as usize >= books.rows()) {
        return Err(format!("dflash2 selector: token {t} outside {} codebook rows", books.rows()));
    }
    let mut lpo = vec![f32::NEG_INFINITY; (BLOCK - 1) * PAIRS];
    let addr = lpo.as_mut_ptr() as usize;
    parallel_for(BLOCK - 1, |ki| {
        let k = ki + 1;
        // Depth rows are disjoint.
        let out = unsafe { std::slice::from_raw_parts_mut((addr as *mut f32).add(ki * PAIRS), PAIRS) };
        let children = &b.top_ids[k * TOP..(k + 1) * TOP];
        let parents = if k == 1 { std::slice::from_ref(&anchor) } else { &b.top_ids[(k - 1) * TOP..k * TOP] };
        pairwise_row(
            books,
            &b.hidden[k * RANK..(k + 1) * RANK],
            parents,
            children,
            &b.top_vals[k * TOP..(k + 1) * TOP],
            b.cm[k],
            out,
        );
    });
    Ok(lpo)
}

/// One depth of pair scores: for every parent `p` and child `c`,
/// `log_softmax_c(top[c] + <pred[p] * hidden, succ[c]>) + cm`.
fn pairwise_row(
    books: Codebooks,
    hidden: &[f32],
    parents: &[u32],
    children: &[u32],
    top_vals: &[f32],
    cm: f32,
    out: &mut [f32],
) {
    let mut a = [0f32; RANK];
    let mut s = [0f32; TOP];
    for (&p, row) in parents.iter().zip(out.chunks_exact_mut(TOP)) {
        let pred = &books.pred[p as usize * RANK..(p as usize + 1) * RANK];
        for r in 0..RANK {
            a[r] = pred[r] * hidden[r];
        }
        for (c, &t) in children.iter().enumerate() {
            let succ = &books.succ[t as usize * RANK..(t as usize + 1) * RANK];
            s[c] = top_vals[c] + dot_f32(&a, succ);
        }
        let mx = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let lse = mx + s.iter().map(|v| (v - mx).exp()).sum::<f32>().ln();
        for (o, v) in row.iter_mut().zip(&s) {
            *o = v - lse + cm;
        }
    }
}

/// Frontier entry: child candidate `cand` of node `parent`.
struct Frontier {
    score: f32,
    /// `parent * TOP + cand`: breaks score ties towards the older node.
    slot: usize,
}

impl PartialEq for Frontier {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Frontier {}
impl Ord for Frontier {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score.total_cmp(&other.score).then_with(|| other.slot.cmp(&self.slot))
    }
}
impl PartialOrd for Frontier {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Best-first connected tree of up to `n_nodes` non-root nodes, grown by
/// cumulative pair score. `lpo` comes from [`pairwise_scores`].
pub fn build_best_first_tree(lpo: &[f32], top_ids: &[u32], anchor: u32, n_nodes: usize) -> Result<DraftTree, String> {
    if lpo.len() < (BLOCK - 1) * PAIRS || top_ids.len() < BLOCK * TOP {
        return Err("dflash2 selector: bad score or candidate shape".into());
    }
    if n_nodes > MAX_SELECT_NODES {
        return Err(format!("dflash2 selector: {n_nodes} tree nodes > {MAX_SELECT_NODES}"));
    }
    let mut tree = DraftTree::new(anchor);
    let mut heap = BinaryHeap::with_capacity((n_nodes + 1) * TOP);
    // Children of a node use the parent row of the candidate column `col` it was
    // itself drawn from.
    let expand = |heap: &mut BinaryHeap<Frontier>, node: usize, score: f32, depth: usize, col: usize| {
        if depth + 1 < BLOCK {
            let row = &lpo[depth * PAIRS + col * TOP..][..TOP];
            heap.extend(row.iter().enumerate().map(|(c, v)| Frontier { score: score + v, slot: node * TOP + c }));
        }
    };
    expand(&mut heap, 0, 0.0, 0, 0);
    while tree.len() <= n_nodes {
        let Some(best) = heap.pop() else { break };
        let (parent, c) = (best.slot / TOP, best.slot % TOP);
        let depth = tree.depth[parent] as usize + 1;
        let node = tree.push(parent, top_ids[depth * TOP + c], best.score);
        expand(&mut heap, node, best.score, depth, c);
    }
    Ok(tree)
}

/// Pair scoring followed by best-first growth.
pub fn select_tree(
    books: Codebooks,
    b: BlockCandidates,
    anchor: u32,
    n_nodes: usize,
) -> Result<DraftTree, String> {
    let lpo = pairwise_scores(books, b, anchor)?;
    build_best_first_tree(&lpo, b.top_ids, anchor, n_nodes)
}

/// Map frequency-rank ids of a reduced head back to vocabulary ids.
pub fn remap_rank_ids(order: &[u32], rank_ids: &[u32]) -> Result<Vec<u32>, String> {
    rank_ids
        .iter()
        .map(|&r| {
            order
                .get(r as usize)
                .copied()
                .ok_or_else(|| format!("rank {r} out of order table range {}", order.len()))
        })
        .collect()
}

/// Maximum unique out-of-head token ids tracked in the dynamic tail.
pub const HEAD_TAIL_MAX: usize = 256;

struct BitSet(Vec<u64>);

impl BitSet {
    fn new(n: usize) -> Self {
        Self(vec![0; n.div_ceil(64)])
    }
    fn get(&self, id: u32) -> bool {
        self.0.get(id as usize >> 6).is_some_and(|w| w >> (id & 63) & 1 != 0)
    }
    fn set(&mut self, id: u32, on: bool) {
        if let Some(w) = self.0.get_mut(id as usize >> 6) {
            let bit = 1u64 << (id & 63);
            *w = if on { *w | bit } else { *w & !bit };
        }
    }
}

/// Dynamic tail for a reduced, frequency-sorted draft head.
///
/// Such a head cannot propose rare tokens, yet rare tokens already present in
/// the context are likely to recur. The tail keeps up to [`HEAD_TAIL_MAX`] of
/// them (FIFO eviction) to be scored exactly next to the head's candidates.
pub struct OutOfHeadTail {
    vocab: usize,
    in_head: BitSet,
    seen: BitSet,
    tail: Vec<u32>,
}

impl OutOfHeadTail {
    pub fn new(vocab: usize, head_ids: &[u32]) -> Self {
        let mut in_head = BitSet::new(vocab);
        head_ids.iter().for_each(|&id| in_head.set(id, true));
        Self { vocab, in_head, seen: BitSet::new(vocab), tail: Vec::with_capacity(HEAD_TAIL_MAX) }
    }

    pub fn in_head(&self, id: u32) -> bool {
        self.in_head.get(id)
    }

    pub fn is_tail(&self, id: u32) -> bool {
        self.seen.get(id)
    }

    pub fn ids(&self) -> &[u32] {
        &self.tail
    }

    /// Insert each valid out-of-head id not already tracked. In-head and
    /// out-of-vocabulary ids are ignored.
    pub fn note_tokens(&mut self, ids: &[u32]) {
        for &id in ids {
            if id as usize >= self.vocab || self.in_head(id) || self.is_tail(id) {
                continue;
            }
            if self.tail.len() >= HEAD_TAIL_MAX {
                let old = self.tail.remove(0);
                self.seen.set(old, false);
            }
            self.tail.push(id);
            self.seen.set(id, true);
        }
    }

    pub fn clear(&mut self) {
        for id in self.tail.drain(..) {
            self.seen.set(id, false);
        }
    }
}

/// Merge exact out-of-head tail logits into an already-sorted candidate row and
/// its argmax. Tail ids are disjoint from head candidates by construction.
pub fn merge_tail_candidates(
    tids: &mut [u32; TOP],
    tvals: &mut [f32; TOP],
    best_id: &mut u32,
    best_v: &mut f32,
    tail_ids: &[u32],
    tail_vals: &[f32],
) {
    for (&id, &v) in tail_ids.iter().zip(tail_vals) {
        if v > *best_v || (v == *best_v && id < *best_id) {
            *best_v = v;
            *best_id = id;
        }
        if v > tvals[TOP - 1] {
            let pos = tvals.iter().position(|&t| v > t).unwrap_or(TOP - 1);
            tvals.copy_within(pos..TOP - 1, pos + 1);
            tids.copy_within(pos..TOP - 1, pos + 1);
            tvals[pos] = v;
            tids[pos] = id;
        }
    }
}

/// Exact `cm = lse(top) - lse(all) <= 0`, with `lse(all)` covering the raw head
/// logits after replacing `raw_vals` by `rescored_vals`, plus the tail.
pub fn tail_cm(
    raw_lse: f32,
    raw_vals: &[f32],
    rescored_vals: &[f32],
    top_vals: &[f32; TOP],
    tail_vals: &[f32],
) -> f32 {
    let lse_head = rescored_full_lse(raw_lse, raw_vals, rescored_vals);
    let lse_all = logsumexp_row_f32(&[lse_head, logsumexp_row_f32(tail_vals)]);
    (logsumexp_row_f32(top_vals) - lse_all).min(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    const VOCAB: usize = 128_000;

    #[test]
    fn pairwise_scores_match_scalar_and_preserve_mass() {
        let rows = 400usize;
        let pred: Vec<f32> = (0..rows * RANK).map(|i| ((i * 7) % 23) as f32 * 0.03 - 0.2).collect();
        let succ: Vec<f32> = (0..rows * RANK).map(|i| ((i * 11) % 19) as f32 * 0.04 - 0.3).collect();
        let books = Codebooks { pred: &pred, succ: &succ };
        let hidden: Vec<f32> = (0..BLOCK * RANK).map(|i| 0.5 + (i % 13) as f32 * 0.1).collect();
        let top_ids: Vec<u32> = (0..BLOCK * TOP).map(|i| ((i * 37) % rows) as u32).collect();
        let top_vals: Vec<f32> = (0..BLOCK * TOP).map(|i| 5.0 - (i % TOP) as f32 * 0.25).collect();
        let cm: Vec<f32> = (0..BLOCK).map(|k| -0.05 * k as f32).collect();
        let b = BlockCandidates { top_ids: &top_ids, top_vals: &top_vals, cm: &cm, hidden: &hidden };
        let anchor = 399u32;
        let lpo = pairwise_scores(books, b, anchor).unwrap();
        for k in 1..BLOCK {
            for i in 0..TOP {
                let row = &lpo[(k - 1) * PAIRS + i * TOP..][..TOP];
                if k == 1 && i > 0 {
                    assert!(row.iter().all(|v| *v == f32::NEG_INFINITY));
                    continue;
                }
                let p = if k == 1 { anchor } else { top_ids[(k - 1) * TOP + i] } as usize;
                let s: Vec<f64> = (0..TOP)
                    .map(|c| {
                        let t = top_ids[k * TOP + c] as usize;
                        let d: f64 = (0..RANK)
                            .map(|r| (pred[p * RANK + r] * hidden[k * RANK + r] * succ[t * RANK + r]) as f64)
                            .sum();
                        top_vals[k * TOP + c] as f64 + d
                    })
                    .collect();
                let mx = s.iter().copied().fold(f64::MIN, f64::max);
                let lse = mx + s.iter().map(|v| (v - mx).exp()).sum::<f64>().ln();
                for c in 0..TOP {
                    assert!((row[c] as f64 - (s[c] - lse + cm[k] as f64)).abs() < 1e-3);
                }
                // Candidate mass equals exp(cm).
                let mass: f32 = row.iter().map(|v| v.exp()).sum();
                assert!((mass - cm[k].exp()).abs() < 2e-3);
            }
        }
        assert!(pairwise_scores(books, b, rows as u32).is_err());
        let tree = select_tree(books, b, anchor, 15).unwrap();
        assert_eq!((tree.len(), tree.tokens[0]), (16, anchor));
        assert!(build_best_first_tree(&lpo, &top_ids, anchor, 32).is_err());
        assert_eq!(build_best_first_tree(&lpo, &top_ids, anchor, 0).unwrap().len(), 1);
    }

    fn synth_lpo_for_chain() -> (Vec<f32>, Vec<u32>) {
        let mut top_ids = vec![0u32; 16 * 16];
        for k in 0..16 {
            for c in 0..16 {
                top_ids[k * 16 + c] = (1000 + k * 16 + c) as u32;
            }
        }
        let mut lpo = vec![-30f32; 15 * 256];
        // Strongly prefer column 0 along depth 1..14.
        lpo[0 * 256 + 0] = -0.1;
        for d in 1..15 {
            for pc in 0..16 {
                lpo[d * 256 + pc * 16] = -0.05 - d as f32 * 0.01;
                for c in 1..16 {
                    lpo[d * 256 + pc * 16 + c] = -20.0 - c as f32;
                }
            }
        }
        (lpo, top_ids)
    }

    #[test]
    fn best_first_tree_connected_and_tie_break() {
        // Tie case: all equal scores -> root children pop first by slot order.
        let top_ids: Vec<u32> = (0..16 * 16).map(|i| (5000 + i) as u32).collect();
        let lpo = vec![0f32; 15 * 256];
        let tree = build_best_first_tree(&lpo, &top_ids, 777, 15).unwrap();
        assert_eq!(tree.tokens.len(), 16);
        assert_eq!(tree.tokens[0], 777);
        assert_eq!(tree.parent[1], 0);
        assert_eq!(tree.depth[1], 1);
        assert_eq!(tree.tokens[1], top_ids[1 * 16 + 0]);
        for n in 1..16 {
            assert_eq!(tree.parent[n], 0);
            assert_eq!(tree.depth[n], 1);
            assert_eq!(tree.anc[n], 1u64 | (1u64 << n));
            assert_eq!(tree.tokens[n], top_ids[16 + n - 1]);
        }
        // Chain-preferring scores -> deep chain with cumulative scores.
        let (lpo, top_ids) = synth_lpo_for_chain();
        let tree = build_best_first_tree(&lpo, &top_ids, 42, 15).unwrap();
        assert_eq!(tree.tokens.len(), 16);
        for n in 1..16usize {
            assert_eq!(tree.parent[n] as usize, n - 1);
            assert_eq!(tree.depth[n] as usize, n);
            assert_eq!(tree.tokens[n], top_ids[n * 16]);
            assert_eq!(tree.anc[n], (1u64 << (n + 1)) - 1);
        }
        assert!(tree.score[1] < 0.0);
        assert!(tree.score[15] < tree.score[1]);
        // General N=31 connected tree with branching.
        let mut lpo2 = vec![-5f32; 15 * 256];
        for k in 0..15 {
            lpo2[k * 256 + 0] = -0.1;
            lpo2[k * 256 + 16] = -0.2;
        }
        let tree31 = build_best_first_tree(&lpo2, &top_ids, 9, 31).unwrap();
        assert_eq!(tree31.tokens.len(), 32);
        for n in 1..32 {
            let pa = tree31.parent[n] as usize;
            assert!(pa < n);
            assert_eq!(tree31.depth[n], tree31.depth[pa] + 1);
            assert_eq!(tree31.anc[n], tree31.anc[pa] | (1u64 << n));
            let d = tree31.depth[n] as usize;
            assert!(d >= 1 && d <= 15);
            assert!(top_ids[d * 16..(d + 1) * 16].contains(&tree31.tokens[n]));
        }
    }

    #[test]
    fn rank_remap_checks_range() {
        let order: Vec<u32> = (0..8).map(|i| 100 + i).collect();
        assert_eq!(remap_rank_ids(&order, &[0, 3, 7]).unwrap(), vec![100, 103, 107]);
        assert!(remap_rank_ids(&order, &[8]).is_err());
    }

    #[test]
    fn head49k_dynamic_tail_dedup_fifo_reset() {
        let order_head: Vec<u32> = (0..500).collect();
        let mut tail = OutOfHeadTail::new(VOCAB, &order_head);
        assert!(tail.in_head(0));
        assert!(tail.in_head(499));
        assert!(!tail.in_head(500));
        assert!(tail.ids().is_empty());

        // In-head ids and out-of-vocab ids are ignored; duplicates dedup.
        tail.note_tokens(&[0, 250, 499, VOCAB as u32, u32::MAX, 700, 701, 700]);
        assert_eq!(tail.ids(), &[700u32, 701]);
        assert!(tail.is_tail(700));
        assert!(!tail.is_tail(702));

        // Fill past the 256 cap: FIFO evicts the oldest 44 entries.
        let more: Vec<u32> = (702..1000).collect();
        tail.note_tokens(&more);
        assert_eq!(tail.ids().len(), HEAD_TAIL_MAX);
        assert!(!tail.is_tail(700));
        assert!(!tail.is_tail(743));
        assert!(tail.is_tail(744));
        assert!(tail.is_tail(999));
        // Evicted ids can be re-added.
        tail.note_tokens(&[700]);
        assert_eq!(tail.ids().len(), HEAD_TAIL_MAX);
        assert!(tail.is_tail(700));
        assert!(!tail.is_tail(744));

        tail.clear();
        assert!(tail.ids().is_empty());
        for id in 700..1000u32 {
            assert!(!tail.is_tail(id));
        }
        tail.note_tokens(&[700, 701]);
        assert_eq!(tail.ids(), &[700u32, 701]);
    }

    #[test]
    fn head49k_tail_injection_and_exact_cm() {
        // Head rescore fixtures: 3 rescored candidates + one raw non-candidate.
        let raw_vals = [2.0f32, 1.0, 0.0];
        let raw_non = 0.5f32;
        let raw_lse = logsumexp_row_f32(&[2.0, 1.0, 0.0, raw_non]);
        let rescored = [3.0f32, 0.2, -1.0];
        let mut tids = [0u32; 16];
        let mut tvals = [f32::NEG_INFINITY; 16];
        tids[0] = 10;
        tids[1] = 20;
        tids[2] = 30;
        tvals[0] = 3.0;
        tvals[1] = 0.2;
        tvals[2] = -1.0;
        let mut best_id = 10u32;
        let mut best_v = 3.0f32;
        // Out-of-head tail ids 90000, 90001 with exact I8 logits.
        let tail_ids = [90000u32, 90001];
        let tail_vals = [2.5f32, 0.8];
        merge_tail_candidates(
            &mut tids,
            &mut tvals,
            &mut best_id,
            &mut best_v,
            &tail_ids,
            &tail_vals,
        );
        assert_eq!(best_id, 10);
        assert_eq!(best_v, 3.0);
        assert_eq!(&tids[..5], &[10, 90000, 90001, 20, 30]);
        assert_eq!(&tvals[..5], &[3.0, 2.5, 0.8, 0.2, -1.0]);

        // Exact merged cm = lse_top - lse_all over head-replaced LSE + tail.
        let lse_head = rescored_full_lse(raw_lse, &raw_vals, &rescored);
        let lse_tail = logsumexp_row_f32(&tail_vals);
        let lse_all = {
            let m = lse_head.max(lse_tail);
            m + ((lse_head - m).exp() + (lse_tail - m).exp()).ln()
        };
        let lse_top = logsumexp_row_f32(&tvals);
        let want_cm = (lse_top - lse_all).min(0.0);
        let got_cm = tail_cm(raw_lse, &raw_vals, &rescored, &tvals, &tail_vals);
        assert!(got_cm <= 0.0);
        assert!((got_cm - want_cm).abs() < 1e-6, "got {got_cm} want {want_cm}");

        // Huge tail logit becomes argmax and cm stays <= 0.
        let mut tids2 = tids;
        let mut tvals2 = tvals;
        let mut bid2 = best_id;
        let mut bv2 = best_v;
        let hot_ids = [90002u32];
        let hot_vals = [50.0f32];
        merge_tail_candidates(
            &mut tids2,
            &mut tvals2,
            &mut bid2,
            &mut bv2,
            &hot_ids,
            &hot_vals,
        );
        assert_eq!(bid2, 90002);
        assert_eq!(bv2, 50.0);
        assert_eq!(tids2[0], 90002);
        let cm_hot = tail_cm(raw_lse, &raw_vals, &rescored, &tvals2, &hot_vals);
        assert!(cm_hot <= 0.0 && cm_hot > -0.01, "cm_hot={cm_hot}");
    }

    #[test]
    fn cm_stays_non_positive_without_tail_or_finite_mass() {
        let mut top = [f32::NEG_INFINITY; TOP];
        top[..3].copy_from_slice(&[9.0, 8.0, 1.0]);
        // Rescoring far above the raw logits must not push cm above zero.
        let cm = tail_cm(2.0, &[1.5, 0.5, -1.0], &[9.0, 8.0, 1.0], &top, &[]);
        assert!(cm <= 0.0 && cm > -0.01, "cm={cm}");
        // Candidates hold the entire mass: exactly zero, never NaN.
        let lse = logsumexp_row_f32(&[1.0, 0.5]);
        let cm = tail_cm(lse, &[1.0, 0.5], &[9.0, 8.0], &top, &[]);
        assert!(cm.is_finite() && cm <= 0.0 && cm > -1e-2, "cm={cm}");
    }
}
