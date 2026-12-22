//! Attention over parts of the keys, computed in different places and joined.

use super::{AttnGeom, HEAD_DIM};
use crate::pool::parallel_for;
use crate::simd::*;

/// Unfinished attention. For every row and query head: the largest score `max`
/// so far, `sum = Σ exp(s - max)` and `acc = Σ exp(s - max) · v`.
#[derive(Default)]
pub struct AttnSums {
    q_heads: usize,
    acc: Vec<f32>,
    max: Vec<f32>,
    sum: Vec<f32>,
}

/// One head's attention over some keys: the mean of the values, f16, and the
/// softmax state as in [`AttnSums`].
#[derive(Clone, Copy)]
pub struct HeadPart<'a> {
    pub mean: &'a [u16],
    pub max: f32,
    pub sum: f32,
}

struct Raw(*mut f32, *mut f32, *mut f32);
// SAFETY: tasks use the entries of different heads.
unsafe impl Sync for Raw {}

impl AttnSums {
    pub fn q_heads(&self) -> usize {
        self.q_heads
    }

    /// Room for `m` rows, whose entries the caller overwrites.
    pub(super) fn start(&mut self, geom: &AttnGeom, m: usize) -> (*mut f32, *mut f32, *mut f32) {
        self.q_heads = geom.q_heads;
        let n = m * geom.q_heads;
        if self.max.len() < n {
            self.acc.resize(n * HEAD_DIM, 0.0);
            self.max.resize(n, 0.0);
            self.sum.resize(n, 0.0);
        }
        (self.acc.as_mut_ptr(), self.max.as_mut_ptr(), self.sum.as_mut_ptr())
    }

    /// Add `parts` further key ranges, in order, to rows `first..first + rows`.
    /// `part(row, head, i)` counts rows from 0; heads may have fewer parts.
    pub fn add<'a>(&mut self, first: usize, rows: usize, parts: usize, part: impl Fn(usize, usize, usize) -> Option<HeadPart<'a>> + Sync) {
        let heads = self.q_heads;
        assert!((first + rows) * heads <= self.max.len());
        let raw = Raw(self.acc.as_mut_ptr(), self.max.as_mut_ptr(), self.sum.as_mut_ptr());
        let run = |h: usize| {
            let raw = &raw;
            for r in 0..rows {
                let at = (first + r) * heads + h;
                // SAFETY: in bounds, and no other task has this head.
                let (acc, max, sum) = unsafe {
                    (std::slice::from_raw_parts_mut(raw.0.add(at * HEAD_DIM), HEAD_DIM), &mut *raw.1.add(at), &mut *raw.2.add(at))
                };
                for p in (0..parts).map_while(|i| part(r, h, i)) {
                    let new = max.max(p.max);
                    let (old_scale, new_scale) = ((*max - new).exp(), p.sum * (p.max - new).exp());
                    scale_add_f16(acc, old_scale, p.mean, new_scale);
                    *sum = *sum * old_scale + new_scale;
                    *max = new;
                }
            }
        };
        if rows * parts >= 8 {
            parallel_for(heads, run);
        } else {
            (0..heads).for_each(run);
        }
    }

    /// Gated outputs `[q_dim]` of row `r`.
    pub fn finish(&self, r: usize, gate: &[f32], out: &mut [f32]) {
        let at = r * self.q_heads;
        for (h, out) in out[..self.q_heads * HEAD_DIM].chunks_exact_mut(HEAD_DIM).enumerate() {
            // The order of operations of the kernels that finish on their own.
            let g = gate[h] / self.sum[at + h].max(1e-30);
            out.iter_mut().zip(&self.acc[(at + h) * HEAD_DIM..]).for_each(|(o, a)| *o = a * g);
        }
    }
}
