//! Layer descriptions and fused multi-stage execution.

use npu4_core::nnpu_format::NnpuFile;
use npu4_cpu::conv::{conv_ancestor_fused_to_f16, conv_chunk_fused_to_f16, conv_gated_rows_from_f16, CONV_HISTORY, CONV_KERNEL};
use npu4_cpu::mlp::swiglu_f16_to_f16;
use npu4_cpu::norm::res_norm_fused_rows;

use crate::buf::FloatBuf;
use crate::linear::{LinearInfo, LinearSpec};
use crate::Res;

/// Host work between one matmul and the next.
///
/// Operations that feed another matmul end with that matmul's input rotation (if
/// its weights are Hadamard-rotated) and f16 conversion.
#[derive(Clone, Debug)]
pub enum PostOp {
    /// `out[w1 | w3] -> silu(w1) * w3`.
    Swiglu,
    /// Gated causal depthwise convolution, width 7, on `out[x | c | b]`:
    /// `conv(x * b) * c`.
    GatedConv {
        /// Kernel `[7, hidden]`, oldest tap first.
        weights: Vec<f32>,
    },
    /// `x += rmsnorm(out, post)`, then `rmsnorm(x, next)` feeds the next matmul.
    ResNorm {
        post: Vec<f32>,
        /// Pre-norm of the following matmul; `None` after the last layer.
        next: Option<Vec<f32>>,
        /// Copy the updated residual to this tap slot.
        tap: Option<usize>,
    },
    /// Handled by the model itself, e.g. attention. Ends a block.
    Host,
}

/// One matmul and what follows it.
#[derive(Clone, Debug)]
pub struct Stage {
    pub linear: LinearSpec,
    pub post: PostOp,
}

/// Consecutive stages without a host synchronisation point. Only the last stage
/// may be [`PostOp::Host`] or a [`PostOp::ResNorm`] without `next`.
#[derive(Clone, Copy, Debug)]
pub struct BlockSpec<'a> {
    pub stages: &'a [Stage],
    pub hidden: usize,
    pub norm_eps: f32,
}

impl BlockSpec<'_> {
    pub fn validate(&self) -> Res<()> {
        let Some((_, body)) = self.stages.split_last() else {
            return Err("empty block".to_string());
        };
        let ends = |s: &Stage| matches!(s.post, PostOp::Host | PostOp::ResNorm { next: None, .. });
        if let Some(s) = body.iter().find(|s| ends(s)) {
            return Err(format!("{} must be the last stage of its block", s.linear.tensor));
        }
        for pair in self.stages.windows(2) {
            let (n, k) = (pair[0].linear.n, pair[1].linear.k);
            let want = match pair[0].post {
                PostOp::Swiglu => 2 * k,
                PostOp::GatedConv { .. } => 3 * k,
                _ => k,
            };
            if n != want {
                return Err(format!("{} -> {}: {n} outputs, expected {want}", pair[0].linear.tensor, pair[1].linear.tensor));
            }
        }
        Ok(())
    }

    /// Number of [`PostOp::GatedConv`] stages, i.e. of [`ConvIo`] entries.
    pub fn convs(&self) -> usize {
        self.stages.iter().filter(|s| matches!(s.post, PostOp::GatedConv { .. })).count()
    }
}

/// State of one gated convolution during a run.
pub struct ConvIo<'a> {
    /// `[6 + m, hidden]`: six committed history rows, oldest first, then the
    /// gated rows of this run, which the operation writes.
    pub window: &'a mut [f32],
    /// `None`: rows are consecutive tokens, and the last six become the history
    /// after the run. `Some`: rows are tree nodes and each
    /// entry picks the window row feeding a tap. There are `rows` entries, all
    /// valid; a backend that runs padding rows chooses their entries itself.
    pub idx: Option<&'a [[i32; CONV_KERNEL]]>,
}

/// Destination for captured residuals of `m` rows: row `r`, tap `t` goes to
/// `rows[r * stride + t * hidden ..]`.
pub struct TapSink<'a> {
    pub rows: &'a mut [f32],
    pub stride: usize,
}

/// Host-side operands of a block run.
pub struct BlockIo<'a, 'b> {
    /// Executed rows; one of the block's buckets.
    pub m: usize,
    /// Meaningful rows, `<= m`. The rest is padding and may hold anything.
    pub rows: usize,
    /// Residual stream `[m, hidden]`, updated in place.
    pub x: &'a mut [f32],
    /// One entry per [`PostOp::GatedConv`] stage, in order.
    pub convs: &'a mut [ConvIo<'b>],
    pub taps: Option<TapSink<'a>>,
}

/// Handle to a loaded block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BlockId(pub usize);

/// Runs whole blocks as one accelerator job, host operations included.
///
/// This is the extension point for SHAVE-fused segments. A model offers every
/// block to the backend at load time and falls back to stage-by-stage execution
/// for those it declines, so a backend may cover only some shapes and buckets.
///
/// Results may differ from [`PostOp`]'s host kernels by f16 rounding, not more.
pub trait LayerBlockBackend: Send {
    fn name(&self) -> &str;

    /// Compile and load `spec`, or return `None` if it is not supported.
    /// `loaded` describes the stages' matmuls in the [`crate::LinearBackend`],
    /// whose device copy of the weights a backend should share.
    fn load_block(&mut self, weights: &NnpuFile, spec: &BlockSpec, loaded: &[&LinearInfo]) -> Res<Option<BlockId>>;

    /// Zeroed memory for operands of later runs. The slices in a [`BlockIo`] must
    /// lie in such buffers, so that a device can use them in place.
    fn buffer(&mut self, len: usize) -> Res<FloatBuf> {
        Ok(FloatBuf::host(len))
    }

    /// Whether `block` can run with `m` rows.
    fn supports(&self, block: BlockId, m: usize) -> bool;

    /// First matmul input, f16 `[m, k]`, already normalised and rotated. Same
    /// buffer rules as [`crate::LinearBackend`].
    fn input(&self, block: BlockId, m: usize) -> *mut u16;

    /// Raw output of a final [`PostOp::Host`] stage, f16 `[m, n]`.
    fn output(&self, block: BlockId, m: usize) -> *const u16;

    /// Run the block; returns elapsed milliseconds.
    fn run_block(&mut self, block: BlockId, io: BlockIo) -> Res<f64>;
}

/// Where a [`PostOp`] delivers the next matmul's input.
#[derive(Clone, Copy)]
pub struct NextInput<'a> {
    pub ptr: *mut u16,
    pub signs: Option<&'a [f32]>,
}

/// Run a host [`PostOp`] on the first `rows` rows of a matmul output. `tmp` needs
/// `rows * k` values of the next matmul's input width (at least `hidden`).
///
/// # Safety
/// `out` must hold `rows` output rows and `next.ptr` room for `rows` input rows of
/// the following matmul, and neither may be in use by a device.
#[allow(clippy::too_many_arguments)]
pub unsafe fn run_post_op(
    post: &PostOp,
    out: *const u16,
    rows: usize,
    hidden: usize,
    eps: f32,
    x: &mut [f32],
    conv: Option<&mut ConvIo>,
    taps: Option<&mut TapSink>,
    next: Option<NextInput>,
    next_k: usize,
    tmp: &mut [f32],
) -> Res<()> {
    assert!(tmp.len() >= rows * next_k.max(hidden));
    let tmp = tmp.as_mut_ptr();
    match post {
        PostOp::Swiglu => {
            let next = next.ok_or("SwiGLU without a following matmul")?;
            swiglu_f16_to_f16(out, rows, next_k, next.signs, next.ptr, tmp);
        }
        PostOp::GatedConv { weights } => {
            let next = next.ok_or("convolution without a following matmul")?;
            let io = conv.ok_or("convolution without state")?;
            let used = (CONV_HISTORY + rows) * hidden;
            assert!(io.window.len() >= used);
            let (history, gated) = io.window[..used].split_at_mut(CONV_HISTORY * hidden);
            conv_gated_rows_from_f16(out, rows, gated.as_mut_ptr(), hidden);
            let c = out.add(hidden);
            match io.idx {
                Some(idx) => conv_ancestor_fused_to_f16(
                    &io.window[..used],
                    CONV_HISTORY + rows,
                    hidden,
                    weights,
                    &idx[..rows],
                    c,
                    3 * hidden,
                    next.signs,
                    next.ptr,
                    tmp,
                ),
                None => conv_chunk_fused_to_f16(gated, rows, weights, history, c, 3 * hidden, next.signs, next.ptr, tmp, hidden),
            }
        }
        PostOp::ResNorm { post, next: next_norm, tap } => {
            let (dst, signs) = match (next, next_norm) {
                (Some(n), Some(_)) => (n.ptr, n.signs),
                (None, None) => (std::ptr::null_mut(), None),
                _ => return Err("residual norm and following matmul disagree".to_string()),
            };
            res_norm_fused_rows(x, rows, hidden, out, post, eps, dst, next_norm.as_deref(), signs, tmp);
            if let (Some(t), Some(sink)) = (tap, taps) {
                for r in 0..rows {
                    let at = r * sink.stride + t * hidden;
                    sink.rows[at..at + hidden].copy_from_slice(&x[r * hidden..(r + 1) * hidden]);
                }
            }
        }
        PostOp::Host => return Err("host stage has no built-in operation".to_string()),
    }
    Ok(())
}
