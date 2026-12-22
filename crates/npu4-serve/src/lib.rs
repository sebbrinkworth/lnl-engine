//! OpenAI-compatible serving for any `npu4_backend::ModelRuntime`.
//!
//! | module | role |
//! |---|---|
//! | [`server`] | HTTP endpoints, SSE, one worker thread that owns the model |
//! | [`engine`] | one request: prefix restore, prefill, speculative decode |
//! | [`grammar`] | constrained decoding of XML tool calls |
//! | [`slots`], [`disk_cache`] | prefix caches in memory and on NVMe |
//! | [`output`] | tokens to reasoning, content and tool-call deltas |
//! | [`openai`], [`http`] | wire formats |
//! | [`metrics`], [`hud`] | telemetry and the `npu_top` terminal view |

pub mod disk_cache;
pub mod engine;
pub mod grammar;
pub mod http;
pub mod hud;
pub mod metrics;
pub mod openai;
pub mod output;
pub mod server;
pub mod slots;
#[cfg(test)]
mod testkit;
