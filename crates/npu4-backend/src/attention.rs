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

    /// Most rows per call over `keys` keys.
    fn max_rows(&self, keys: usize) -> usize;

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

    /// Calls of `rows` rows over `keys` keys are about to come.
    fn plan(&mut self, _rows: usize, _keys: usize) -> Res<()> {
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

/// Get `backend` ready for calls of `rows` rows at position `pos` and after,
/// given the caches of all layers up to there.
///
/// No call uses a block before the position [`REACH`] keys past its end. The
/// work for the next block is spread over the steps in between, one of which
/// would be late otherwise.
pub fn prepare_ahead(backend: &mut dyn AttentionBackend, caches: &[FullKvLayer], rows: usize, pos: usize) -> Res<()> {
    let (now, next) = (prefix_keys(backend, pos), prefix_keys(backend, pos + REACH));
    if now > 0 {
        backend.plan(rows.min(backend.max_rows(now)), now)?;
        caches.iter().enumerate().try_for_each(|(l, kv)| backend.prepare(l, kv, now))?;
    }
    if next > now {
        // One task for the call and one per layer, all done by half of the way.
        let tasks = ((pos - next) * (caches.len() + 1)).div_ceil(REACH / 2);
        if tasks > 0 {
            backend.plan(rows.min(backend.max_rows(next)), next)?;
        }
        caches.iter().enumerate().take(tasks.saturating_sub(1)).try_for_each(|(l, kv)| backend.prepare(l, kv, next))?;
    }
    Ok(())
}

/// Run `call` on `backend`, in groups of rows if need be, while `tail` leaves the
/// attention over all later keys in `sums`.
pub fn attend_split(
    backend: &mut dyn AttentionBackend,
    call: PrefixAttention,
    sums: &mut AttnSums,
    tail: impl FnOnce(&mut AttnSums),
) -> Res<()> {
    let most = backend.max_rows(call.keys);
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Records what it is told to get ready.
    #[derive(Default)]
    struct Log(Vec<(usize, usize)>, Vec<usize>);

    impl AttentionBackend for Log {
        fn name(&self) -> &str {
            "log"
        }
        fn supports(&self, _: &AttnGeom) -> bool {
            true
        }
        fn block(&self) -> usize {
            1024
        }
        fn min_keys(&self) -> usize {
            2048
        }
        fn max_rows(&self, _: usize) -> usize {
            16
        }
        fn submit(&mut self, _: PrefixAttention) -> Res<()> {
            Ok(())
        }
        fn finish(&mut self, _: &mut AttnSums, _: usize) -> Res<()> {
            Ok(())
        }
        fn prepare(&mut self, layer: usize, _: &FullKvLayer, keys: usize) -> Res<()> {
            self.0.push((layer, keys));
            Ok(())
        }
        fn plan(&mut self, _: usize, keys: usize) -> Res<()> {
            self.1.push(keys);
            Ok(())
        }
        fn invalidate(&mut self) {}
    }

    #[test]
    fn blocks_are_ready_before_their_first_use_and_never_early() {
        let caches: Vec<FullKvLayer> = (0..6).map(|_| FullKvLayer::new(1, 1)).collect();
        for pos in 0..5000 {
            let mut log = Log::default();
            prepare_ahead(&mut log, &caches, 16, pos).unwrap();
            // Complete blocks only.
            assert!(log.0.iter().all(|&(_, keys)| keys <= pos) && log.1.iter().all(|&keys| keys <= pos));
            // Whatever a tree of the next step may use.
            for keys in (pos..pos + 16).map(|p| prefix_keys(&log, p)).filter(|&k| k > 0) {
                assert!((0..6).all(|l| log.0.contains(&(l, keys))) && log.1.contains(&keys), "{pos}: {keys}");
            }
            // Little at a time.
            let now = prefix_keys(&log, pos);
            let ahead = log.0.iter().filter(|x| x.1 > now).count();
            assert!(ahead <= pos % 1024 / 4 + 1, "{pos}: {ahead}");
        }
    }
}
