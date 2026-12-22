//! CPU half of the engine: everything the DPU cannot do, on Lunar Lake P-cores.
//!
//! All kernels are runtime-dispatched (AVX-VNNI-INT8, then AVX2/FMA/F16C, then
//! scalar) and take their dimensions as arguments; no model constants live here.
//!
//! | module | role |
//! |---|---|
//! | [`pool`] | CAS-entry worker pool, [`pool::DecodeSpinGuard`], P/E split scheduling |
//! | [`attn`], [`kv`] | tiled INT8-KV attention (full, sliding, tree) and its caches |
//! | [`norm`], [`mlp`], [`conv`], [`h64`], [`rope`] | fused DPU-output to DPU-input row ops |
//! | [`logits`], [`embed`], [`sampling`] | f16 logit scans, exact I8 rescoring, sampling |
//! | [`quant`], [`simd`], [`mem`] | shared building blocks |

pub mod attn;
pub mod conv;
pub mod embed;
pub mod h64;
pub mod kv;
pub mod logits;
pub mod mem;
pub mod mlp;
pub mod norm;
pub mod pool;
pub mod quant;
pub mod rope;
pub mod sampling;
pub mod simd;

#[cfg(test)]
mod testutil;
