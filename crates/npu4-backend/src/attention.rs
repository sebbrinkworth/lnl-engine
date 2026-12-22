//! Optional full-attention offload.

use npu4_cpu::attn::{AttnGeom, QkNorm};
use npu4_cpu::kv::{FullKvLayer, TreeLayerKv};
use npu4_cpu::rope::RopeTables;

use crate::Res;

/// One full-attention layer over a chunk of consecutive tokens.
pub struct FullAttention<'a> {
    /// Ordinal among the model's full-attention layers.
    pub layer: usize,
    pub geom: AttnGeom,
    /// Position of the first row; `kv` holds everything before it.
    pub pos: usize,
    pub m: usize,
    /// Fused projection `[m, qkv_dim]`, f16.
    pub qkv: &'a [u16],
    pub norm: QkNorm<'a>,
    pub rope: &'a RopeTables,
    /// Host cache. The backend must append the chunk's `m` entries exactly as
    /// `npu4_cpu::attn::attention_full` would: later runs may go to the CPU.
    pub kv: &'a mut FullKvLayer,
    /// Gated attention output `[m, q_dim]`.
    pub out: &'a mut [f32],
}

/// One full-attention layer over a draft tree. Each row sees the cached tokens
/// and its own ancestors.
pub struct TreeAttention<'a> {
    pub layer: usize,
    pub geom: AttnGeom,
    /// Position of the root; row `r` is at `pos + depth[r]`.
    pub pos: usize,
    pub m: usize,
    pub qkv: &'a [u16],
    pub norm: QkNorm<'a>,
    /// Prepared for the rows' positions.
    pub rope: &'a RopeTables,
    /// Committed tokens only; verification must not change it.
    pub kv: &'a FullKvLayer,
    pub depth: &'a [i32],
    /// Bit `i` of entry `r`: node `i` is `r` or an ancestor of it.
    pub anc: &'a [u64],
    /// Must receive the keys and values of the rows, padded to `m_pad`, as from
    /// `npu4_cpu::attn::attention_tree_prepare`: accepted rows are committed from
    /// here.
    pub tree_kv: &'a mut TreeLayerKv,
    pub m_pad: usize,
    pub out: &'a mut [f32],
}

/// Runs full attention away from the CPU, e.g. on DPU+SHAVE or an Arc 140V via
/// Vulkan compute. Worth it for wide chunks over long contexts only, so the
/// backend is asked per call.
pub trait AttentionBackend: Send {
    fn name(&self) -> &str;

    /// Whether to route `m` rows over `context` cached tokens here.
    fn accepts(&self, geom: &AttnGeom, m: usize, context: usize) -> bool;

    /// Entries of `call.kv` before `call.pos` may have been appended by the CPU
    /// since the last call; a device-side copy has to catch up with them first.
    fn attend_full(&mut self, call: FullAttention) -> Res<()>;

    /// As [`accepts`](Self::accepts), for verifying a tree of `m` nodes. This is
    /// the common case while decoding speculatively.
    fn accepts_tree(&self, _geom: &AttnGeom, _m: usize, _context: usize) -> bool {
        false
    }

    /// Only called after `accepts_tree` said yes.
    fn attend_tree(&mut self, _call: TreeAttention) -> Res<()> {
        Err(format!("{} does not run draft trees", self.name()))
    }

    /// The cache was rewound or replaced; device-side copies are stale.
    fn invalidate(&mut self);
}
