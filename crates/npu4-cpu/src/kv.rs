//! INT8 key/value caches. Layouts are head-major so each KV head is one
//! contiguous scan: `k/v: [kv_heads][slots][128] i8`, scales `[kv_heads][slots]`.

use crate::attn::HEAD_DIM;

/// Growable cache for one full-attention layer.
#[derive(Clone)]
pub struct FullKvLayer {
    pub kv_heads: usize,
    pub cap: usize,
    pub k: Vec<i8>,
    pub v: Vec<i8>,
    pub k_scale: Vec<f32>,
    pub v_scale: Vec<f32>,
}

impl FullKvLayer {
    pub fn new(kv_heads: usize, cap: usize) -> Self {
        let cap = cap.max(8);
        let slots = kv_heads * cap;
        // No huge pages: caches fill up during decoding, and with fragmented
        // memory each first touch of one may wait 10 ms for compaction.
        Self {
            kv_heads,
            cap,
            k: vec![0i8; slots * HEAD_DIM],
            v: vec![0i8; slots * HEAD_DIM],
            k_scale: vec![0f32; slots],
            v_scale: vec![0f32; slots],
        }
    }

    pub fn bytes(&self) -> usize {
        kv_bytes(&self.k, &self.v, &self.k_scale, &self.v_scale)
    }

    /// Resize capacity, preserving positions `< keep` in every head.
    pub fn resize(&mut self, new_cap: usize, keep: usize) {
        let new_cap = new_cap.max(8).max(keep);
        if new_cap == self.cap {
            return;
        }
        let keep = keep.min(self.cap);
        let mut next = Self::new(self.kv_heads, new_cap);
        for h in 0..self.kv_heads {
            let (os, ns) = (h * self.cap, h * new_cap);
            let (od, nd, len) = (os * HEAD_DIM, ns * HEAD_DIM, keep * HEAD_DIM);
            next.k[nd..nd + len].copy_from_slice(&self.k[od..od + len]);
            next.v[nd..nd + len].copy_from_slice(&self.v[od..od + len]);
            next.k_scale[ns..ns + keep].copy_from_slice(&self.k_scale[os..os + keep]);
            next.v_scale[ns..ns + keep].copy_from_slice(&self.v_scale[os..os + keep]);
        }
        *self = next;
    }
}

/// Fixed ring cache for one sliding-window attention layer.
#[derive(Clone)]
pub struct SlidingKvLayer {
    pub kv_heads: usize,
    /// Ring length in tokens; a power of two.
    pub window: usize,
    pub k: Vec<i8>,
    pub v: Vec<i8>,
    pub k_scale: Vec<f32>,
    pub v_scale: Vec<f32>,
}

impl SlidingKvLayer {
    pub fn new(kv_heads: usize, window: usize) -> Self {
        assert!(window.is_power_of_two(), "sliding window {window} must be a power of two");
        let slots = kv_heads * window;
        Self {
            kv_heads,
            window,
            k: vec![0i8; slots * HEAD_DIM],
            v: vec![0i8; slots * HEAD_DIM],
            k_scale: vec![0f32; slots],
            v_scale: vec![0f32; slots],
        }
    }

    pub fn bytes(&self) -> usize {
        kv_bytes(&self.k, &self.v, &self.k_scale, &self.v_scale)
    }
}

/// Per-node K/V of one attention layer during tree verification. Nothing here
/// reaches the committed caches until the accepted path is known.
#[derive(Clone, Debug)]
pub struct TreeLayerKv {
    pub kv_heads: usize,
    pub m_pad: usize,
    pub k: Vec<i8>,
    pub v: Vec<i8>,
    pub k_scale: Vec<f32>,
    pub v_scale: Vec<f32>,
}

impl TreeLayerKv {
    pub fn new(kv_heads: usize, m_pad: usize) -> Self {
        let mut kv = Self {
            kv_heads,
            m_pad,
            k: Vec::new(),
            v: Vec::new(),
            k_scale: Vec::new(),
            v_scale: Vec::new(),
        };
        kv.ensure_m_pad(m_pad);
        kv
    }

    /// Reuse existing allocations when possible; does not clear because callers
    /// overwrite every real node row before reading.
    pub fn ensure_m_pad(&mut self, m_pad: usize) {
        self.m_pad = m_pad;
        let slots = self.kv_heads * m_pad;
        if self.k_scale.len() < slots {
            self.k.resize(slots * HEAD_DIM, 0);
            self.v.resize(slots * HEAD_DIM, 0);
            self.k_scale.resize(slots, 0.0);
            self.v_scale.resize(slots, 0.0);
        }
    }

    /// Append accepted `nodes` (root first) to a full cache at `base_pos..`.
    pub fn commit_full(&self, kv: &mut FullKvLayer, base_pos: usize, nodes: &[usize]) {
        assert!(kv.kv_heads == self.kv_heads && base_pos + nodes.len() <= kv.cap);
        let cap = kv.cap;
        self.commit(nodes, |h, i| h * cap + base_pos + i, &mut kv.k, &mut kv.v, &mut kv.k_scale, &mut kv.v_scale);
    }

    /// Append accepted `nodes` (root first) to a sliding ring at `base_pos..`.
    pub fn commit_sliding(&self, kv: &mut SlidingKvLayer, base_pos: usize, nodes: &[usize]) {
        assert!(kv.kv_heads == self.kv_heads);
        let win = kv.window;
        self.commit(nodes, |h, i| h * win + ((base_pos + i) & (win - 1)), &mut kv.k, &mut kv.v, &mut kv.k_scale, &mut kv.v_scale);
    }

    fn commit(
        &self,
        nodes: &[usize],
        slot: impl Fn(usize, usize) -> usize,
        k: &mut [i8],
        v: &mut [i8],
        k_scale: &mut [f32],
        v_scale: &mut [f32],
    ) {
        for h in 0..self.kv_heads {
            for (i, &node) in nodes.iter().enumerate() {
                assert!(node < self.m_pad);
                let (src, dst) = (h * self.m_pad + node, slot(h, i));
                let (s, d) = (src * HEAD_DIM, dst * HEAD_DIM);
                k[d..d + HEAD_DIM].copy_from_slice(&self.k[s..s + HEAD_DIM]);
                v[d..d + HEAD_DIM].copy_from_slice(&self.v[s..s + HEAD_DIM]);
                k_scale[dst] = self.k_scale[src];
                v_scale[dst] = self.v_scale[src];
            }
        }
    }
}

fn kv_bytes(k: &[i8], v: &[i8], ks: &[f32], vs: &[f32]) -> usize {
    k.len() + v.len() + std::mem::size_of_val(ks) + std::mem::size_of_val(vs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resize_keeps_every_head_prefix() {
        let mut kv = FullKvLayer::new(3, 8);
        for h in 0..3 {
            for p in 0..8 {
                kv.k[(h * 8 + p) * HEAD_DIM] = (h * 8 + p) as i8;
                kv.v_scale[h * 8 + p] = (h * 8 + p) as f32;
            }
        }
        kv.resize(20, 5);
        assert_eq!((kv.cap, kv.k.len()), (20, 3 * 20 * HEAD_DIM));
        for h in 0..3 {
            for p in 0..5 {
                assert_eq!(kv.k[(h * 20 + p) * HEAD_DIM], (h * 8 + p) as i8);
                assert_eq!(kv.v_scale[h * 20 + p], (h * 8 + p) as f32);
            }
            assert_eq!(kv.v_scale[h * 20 + 5], 0.0);
        }
        kv.resize(8, 5);
        assert_eq!(kv.k[(2 * 8 + 4) * HEAD_DIM], 20);
    }

    #[test]
    fn tree_commit_places_accepted_path() {
        let mut tree = TreeLayerKv::new(2, 4);
        for h in 0..2 {
            for n in 0..4 {
                tree.k[(h * 4 + n) * HEAD_DIM] = (10 * h + n) as i8;
                tree.k_scale[h * 4 + n] = (10 * h + n) as f32;
            }
        }
        let mut full = FullKvLayer::new(2, 16);
        tree.commit_full(&mut full, 5, &[0, 2, 3]);
        let mut ring = SlidingKvLayer::new(2, 8);
        tree.commit_sliding(&mut ring, 6, &[0, 2, 3]);
        for h in 0..2 {
            for (i, n) in [0usize, 2, 3].into_iter().enumerate() {
                assert_eq!(full.k[(h * 16 + 5 + i) * HEAD_DIM], (10 * h + n) as i8);
                assert_eq!(ring.k_scale[h * 8 + (6 + i) % 8], (10 * h + n) as f32);
            }
        }
    }
}
