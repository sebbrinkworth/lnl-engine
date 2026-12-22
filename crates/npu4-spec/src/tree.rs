//! Draft trees and the index tables that let one batched forward pass verify
//! every branch without touching committed state.

use npu4_cpu::conv::{CONV_HISTORY, CONV_KERNEL};

/// Node limit imposed by the `u64` ancestor masks.
pub const MAX_TREE_NODES: usize = 64;

/// A draft tree in topological order. Node 0 is the root: the last committed
/// token, not yet run through the target model.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DraftTree {
    pub tokens: Vec<u32>,
    /// Parent index, `-1` for the root.
    pub parent: Vec<i32>,
    /// Distance from the root.
    pub depth: Vec<i32>,
    /// Ancestor bitmask including the node itself; doubles as attention mask.
    pub anc: Vec<u64>,
    /// Cumulative log-probability under the drafter.
    pub score: Vec<f32>,
}

impl DraftTree {
    pub fn new(root: u32) -> Self {
        Self {
            tokens: vec![root],
            parent: vec![-1],
            depth: vec![0],
            anc: vec![1],
            score: vec![0.0],
        }
    }

    /// Linear draft: each token follows the previous one.
    pub fn chain(root: u32, draft: &[u32]) -> Self {
        let mut tree = Self::new(root);
        for (i, &t) in draft.iter().take(MAX_TREE_NODES - 1).enumerate() {
            tree.push(i, t, 0.0);
        }
        tree
    }

    /// Append a child and return its index.
    ///
    /// Panics if `parent` is not an existing node or the tree is full.
    pub fn push(&mut self, parent: usize, token: u32, score: f32) -> usize {
        let node = self.len();
        assert!(node < MAX_TREE_NODES, "draft tree is full");
        self.tokens.push(token);
        self.parent.push(parent as i32);
        self.depth.push(self.depth[parent] + 1);
        self.anc.push(self.anc[parent] | 1 << node);
        self.score.push(score);
        node
    }

    /// Node count, root included.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Absolute token positions of all nodes for a root at `base_pos`.
    pub fn positions(&self, base_pos: usize) -> Vec<i32> {
        self.depth.iter().map(|d| base_pos as i32 + d).collect()
    }

    /// Longest root path the target agrees with. See [`accept_greedy_path`].
    pub fn accept_greedy(&self, vout: &[u32]) -> Vec<usize> {
        accept_greedy_path(&self.tokens, &self.parent, vout)
    }
}

/// Greedy tree acceptance: walk from the root along children whose draft token
/// equals the target's prediction `vout[parent]`. Returns the accepted node
/// indices, root first; the bonus token is `vout[last]`.
pub fn accept_greedy_path(tokens: &[u32], parent: &[i32], vout: &[u32]) -> Vec<usize> {
    let mut path = vec![0usize];
    let mut cur = 0usize;
    while let Some(&want) = vout.get(cur) {
        let next = (cur + 1..tokens.len()).find(|&r| parent[r] == cur as i32 && tokens[r] == want);
        let Some(r) = next else { break };
        path.push(r);
        cur = r;
    }
    path
}

/// Tap table for verifying a tree through a causal width-7 short convolution.
///
/// `idx[n][k]` selects the row feeding tap `k` of node `n` from the stack
/// `[6 committed history rows; node rows]`: rows `0..6` are the inputs at
/// `base_pos - 6 .. base_pos`, row `6 + j` is node `j`. Rows of padding nodes
/// (`n >= m_real`) are all `-1`.
pub fn build_tree_conv_idx(
    m_pad: usize,
    m_real: usize,
    parent: &[i32],
    depth: &[i32],
) -> Vec<[i32; CONV_KERNEL]> {
    let mut table = Vec::new();
    build_tree_conv_idx_into(&mut table, m_pad, m_real, parent, depth);
    table
}

/// Reusable-buffer variant of [`build_tree_conv_idx`]; `table` ends up with
/// exactly `m_pad` rows.
pub fn build_tree_conv_idx_into(
    table: &mut Vec<[i32; CONV_KERNEL]>,
    m_pad: usize,
    m_real: usize,
    parent: &[i32],
    depth: &[i32],
) {
    table.clear();
    table.resize(m_pad, [-1i32; CONV_KERNEL]);
    for (n, row) in table.iter_mut().enumerate().take(m_real) {
        // Walk from the newest tap (the node itself) back to the oldest: first
        // up the ancestor chain, then into committed history.
        let mut node = n as i32;
        let mut history = CONV_HISTORY as i32;
        debug_assert!(depth[n] >= 0);
        for tap in row.iter_mut().rev() {
            if node >= 0 {
                *tap = CONV_HISTORY as i32 + node;
                node = parent[node as usize];
            } else {
                history -= 1;
                *tap = history;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use npu4_cpu::conv::{short_conv_ancestor, short_conv_chunk};

    #[test]
    fn push_and_chain_keep_masks_and_depths() {
        let mut t = DraftTree::new(7);
        let a = t.push(0, 10, -0.1);
        let b = t.push(0, 11, -0.2);
        let c = t.push(a, 12, -0.3);
        assert_eq!((a, b, c), (1, 2, 3));
        assert_eq!(t.anc, [0b1, 0b11, 0b101, 0b1011]);
        assert_eq!(t.positions(100), [100, 101, 101, 102]);
        let chain = DraftTree::chain(5, &[6, 7, 8]);
        assert_eq!(chain.parent, [-1, 0, 1, 2]);
        assert_eq!(chain.anc, [1, 3, 7, 15]);
        let long = DraftTree::chain(0, &[1; 100]);
        assert_eq!(long.len(), MAX_TREE_NODES);
        assert_eq!(long.anc[63], u64::MAX);
    }

    #[test]
    fn greedy_acceptance_follows_the_agreeing_branch() {
        // Branch: 0 -> 1 -> 2, and 0 -> 3 -> 4
        let tokens = [10u32, 20, 30, 40, 50];
        let parent = [-1i32, 0, 1, 0, 3];
        assert_eq!(accept_greedy_path(&tokens, &parent, &[20, 30, 99, 50, 88]), [0, 1, 2]);
        assert_eq!(accept_greedy_path(&tokens, &parent, &[40, 999, 999, 50, 77]), [0, 3, 4]);
        // No matching child: only the bonus token is gained.
        assert_eq!(accept_greedy_path(&tokens, &parent, &[7; 5]), [0]);
        assert_eq!(accept_greedy_path(&tokens, &parent, &[20]), [0, 1]);
    }

    #[test]
    fn tree_conv_idx_ancestor_table() {
        // tree: root0 -> 1 -> 3, root0 -> 2
        let parent = [-1i32, 0, 0, 1];
        let depth = [0i32, 1, 1, 2];
        let idx = build_tree_conv_idx(4, 4, &parent, &depth);
        assert_eq!(idx[0], [0, 1, 2, 3, 4, 5, 6]);
        assert_eq!(idx[1], [1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(idx[2], [1, 2, 3, 4, 5, 6, 8]);
        assert_eq!(idx[3], [2, 3, 4, 5, 6, 7, 9]);
        // padded node -> all -1
        assert_eq!(build_tree_conv_idx(5, 4, &parent, &depth)[4], [-1; 7]);
        // A chain deeper than the kernel no longer reaches history.
        let deep = DraftTree::chain(0, &[0; 9]);
        let idx9 = build_tree_conv_idx(10, 10, &deep.parent, &deep.depth);
        assert_eq!(idx9[9], [9, 10, 11, 12, 13, 14, 15]);
        // A reused buffer shrinks to the new round.
        let mut buf = idx9;
        build_tree_conv_idx_into(&mut buf, 1, 1, &[-1], &[0]);
        assert_eq!(buf, [[0, 1, 2, 3, 4, 5, 6]]);

        // Tree conv output equals the sequential conv along root -> 1 -> 3.
        let cols = 2usize;
        let w_soa: Vec<f32> = (0..7 * cols).map(|i| 0.1 * (i as f32 + 1.0)).collect();
        let rows: Vec<f32> = (0..(6 + 4) * cols).map(|i| (i + 1) as f32).collect();
        let mut out = vec![0f32; 4 * cols];
        short_conv_ancestor(&rows, 10, cols, &w_soa, &idx, &mut out);
        let path: Vec<f32> = [6usize, 7, 9].iter().flat_map(|r| rows[r * cols..(r + 1) * cols].to_vec()).collect();
        let mut state = rows[..6 * cols].to_vec();
        let mut seq = vec![0f32; 3 * cols];
        short_conv_chunk(&path, 3, &w_soa, &mut state, &mut seq, cols);
        for (i, node) in [0usize, 1, 3].into_iter().enumerate() {
            for c in 0..cols {
                assert!((out[node * cols + c] - seq[i * cols + c]).abs() < 1e-4);
            }
        }
    }
}
