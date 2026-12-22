//! Pluggable compute backends and the model-facing runtime interface.
//!
//! A model describes its layers as [`Stage`]s: one matmul plus the host
//! operation that follows it. Three traits decide where the work runs:
//!
//! * [`LinearBackend`]: single matmuls. [`DpuLinear`] streams packed weights
//!   through the NPU's DPUs, [`HostLinear`] is an exact CPU reference that needs
//!   no device.
//! * [`LayerBlockBackend`]: optional. Runs a whole [`BlockSpec`], every stage
//!   between two host synchronisation points, as one job.
//! * [`AttentionBackend`]: optional. Takes over the older keys of full attention.
//!
//! [`ModelRuntime`], [`ChatFormatter`] and [`TokenCodec`] are what the server and
//! the speculative decoder need from a model.
//!
//! `/dev/accel/accel0` is only opened by callers that build a [`DpuLinear`].

pub mod attention;
pub mod block;
pub mod buf;
pub mod chat;
pub mod dpu;
pub mod head;
pub mod host;
pub mod linear;
pub mod quant;
pub mod runtime;
#[doc(hidden)]
pub mod testkit;

pub use attention::{attend_split, prefix_keys, prepare_ahead, AttentionBackend, PrefixAttention};
pub use block::{BlockId, BlockIo, BlockSpec, ConvIo, LayerBlockBackend, PostOp, Stage, TapSink};
pub use buf::FloatBuf;
pub use chat::{ChatFormatter, ChatMessage, ChatOptions, TokenCodec, ToolCall, ToolDef};
pub use dpu::DpuLinear;
pub use head::{HeadTiming, HeadTop, LmHead};
pub use host::{HostAttention, HostBlocks, HostLinear};
pub use linear::{DeviceWeights, Lane, LinearBackend, LinearId, LinearInfo, LinearSpec, OutSeg, Run};
pub use npu4_core::Res;
pub use quant::QuantFormat;
pub use runtime::{
    DraftContext, DraftStats, Drafter, ForwardInput, ForwardOutput, ImageEncoder, LayerKind, ModelConfig, ModelRuntime, RunStats, TreeVerify,
};
