//! Optional offload of full attention over long contexts.
//!
//! The host keeps the authoritative cache and every step that touches single
//! rows. A backend takes whole blocks of keys at the front of the cache, which
//! never change, while the CPU attends over the rest.

use npu4_cpu::attn::{AttnGeom, AttnSums};
use npu4_cpu::kv::FullKvLayer;

use crate::Res;

/// Attention of some rows over the first `keys` positions of a cache.
#[derive(Clone, Copy)]
pub struct PrefixAttention<'a> {
    /// Tells caches apart: ordinal among the model's full-attention layers.
    pub layer: usize,
    pub rows: usize,
    /// Normalised and rotated queries `[rows, q_dim]`.
    pub q: &'a [f32],
    pub kv: &'a FullKvLayer,
    /// A multiple of [`AttentionBackend::block`].
    pub keys: usize,
}

/// Runs attention over complete blocks of keys away from the CPU.
///
/// The result for a row must not depend on the other rows or their number:
/// plain decoding and tree verification have to agree bit for bit.
pub trait AttentionBackend: Send {
    fn name(&self) -> &str;

    fn supports(&self, geom: &AttnGeom) -> bool;

    /// Keys per block, a multiple of 64 and at least [`REACH`].
    fn block(&self) -> usize;

    /// Shorter prefixes stay on the CPU.
    fn min_keys(&self) -> usize;

    /// Most rows per call.
    fn max_rows(&self) -> usize;

    /// Start a call. A device-side copy of the cache catches up with
    /// `call.kv` here; positions once covered by `call.keys` stay as they are
    /// until [`invalidate`](Self::invalidate).
    fn submit(&mut self, call: PrefixAttention) -> Res<()>;

    /// Wait for it and add its rows to `sums` from row `first` on.
    fn finish(&mut self, sums: &mut AttnSums, first: usize) -> Res<()>;

    /// The first `keys` positions of `kv` are complete: copy them ahead of the
    /// first call that needs them.
    fn prepare(&mut self, _layer: usize, _kv: &FullKvLayer, _keys: usize) -> Res<()> {
        Ok(())
    }

    /// The caches were rewound or replaced.
    fn invalidate(&mut self);
}

/// More than the depth of any draft tree.
pub const REACH: usize = 64;

/// How many keys a row at position `pos` leaves to `backend`. Depends on the
/// position only, so that every way to compute the row splits its keys alike,
/// and leaves out what may be uncommitted in a tree.
pub fn prefix_keys(backend: &dyn AttentionBackend, pos: usize) -> usize {
    let keys = pos.saturating_sub(REACH) / backend.block() * backend.block();
    if keys < backend.min_keys() {
        0
    } else {
        keys
    }
}

/// Run `call` on `backend`, in groups of rows if need be, while `tail` leaves the
/// attention over all later keys in `sums`.
pub fn attend_split(
    backend: &mut dyn AttentionBackend,
    call: PrefixAttention,
    sums: &mut AttnSums,
    tail: impl FnOnce(&mut AttnSums),
) -> Res<()> {
    let most = backend.max_rows();
    let q_dim = call.q.len() / call.rows;
    let group = |first: usize| {
        let rows = most.min(call.rows - first);
        PrefixAttention { rows, q: &call.q[first * q_dim..(first + rows) * q_dim], ..call }
    };
    backend.submit(group(0))?;
    tail(sums);
    backend.finish(sums, 0)?;
    for first in (most..call.rows).step_by(most) {
        backend.submit(group(first))?;
        backend.finish(sums, first)?;
    }
    Ok(())
}
