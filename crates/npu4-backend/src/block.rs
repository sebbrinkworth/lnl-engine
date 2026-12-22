//! Layer descriptions and fused multi-stage execution.

use npu4_core::nnpu_format::NnpuFile;
use npu4_cpu::conv::{
    conv_ancestor_fused_to_f16, conv_chunk_fused_to_f16, conv_gated_rows_from_f16, df2_out_conv_res_norm, df2_side_conv_to_f16,
    CONV_HISTORY, CONV_KERNEL,
};
use npu4_cpu::mlp::swiglu_f16_to_f16;
use npu4_cpu::norm::{res_norm_fused_rows, rows_to_f16_with_signs};
use npu4_cpu::simd::f16_to_f32_slice;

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
    /// First half of a convolution pair whose two-tap kernels, one per group of
    /// 16 channels, the matmul just predicted: `out` is `[2 halves][2 taps]
    /// [groups]`. This half filters the matmul's own input rows:
    /// `y[r] = (base[0] + out[0][0]) * in[r] + (base[1] + out[0][1]) * in[r - 1]`.
    InputConv {
        /// `[2, hidden]`.
        base: Vec<f32>,
    },
    /// The other half, with the kernels predicted last: filters `out` into the
    /// residual, `x += y`. Then as [`PostOp::ResNorm`].
    OutputConvNorm { base: Vec<f32>, next: Option<Vec<f32>> },
    /// Handled by the model itself, e.g. attention. Ends a block.
    Host,
}

/// Width for which the host has kernels for convolution pairs.
const PAIR_HIDDEN: usize = 2048;

/// Outputs of a matmul before [`PostOp::InputConv`].
pub const fn pair_kernel_len(hidden: usize) -> usize {
    4 * (hidden / 16)
}

/// One matmul and what follows it.
#[derive(Clone, Debug)]
pub struct Stage {
    pub linear: LinearSpec,
    pub post: PostOp,
}

/// Consecutive stages without a host synchronisation point. Only the last stage
/// may be [`PostOp::Host`] or have no `next` norm.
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
        let ends = |s: &Stage| matches!(s.post, PostOp::Host | PostOp::ResNorm { next: None, .. } | PostOp::OutputConvNorm { next: None, .. });
        if let Some(s) = body.iter().find(|s| ends(s)) {
            return Err(format!("{} must be the last stage of its block", s.linear.tensor));
        }
        for pair in self.stages.windows(2) {
            let (n, k) = (pair[0].linear.n, pair[1].linear.k);
            let want = match pair[0].post {
                PostOp::Swiglu => 2 * k,
                PostOp::GatedConv { .. } => 3 * k,
                PostOp::InputConv { .. } => pair_kernel_len(k),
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
    /// Predicted kernels `[m, pair_kernel_len(hidden)]` on their way from
    /// [`PostOp::InputConv`] to [`PostOp::OutputConvNorm`], maybe of another block.
    /// Only the backend knows their format.
    pub kernels: Option<&'a mut [f32]>,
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
    /// Width of an input row.
    pub k: usize,
    pub signs: Option<&'a [f32]>,
}

/// Operands of [`run_post_op`]. The optional ones are for the operations that
/// use them.
pub struct PostIo<'a, 'b, 'c> {
    pub rows: usize,
    pub hidden: usize,
    pub eps: f32,
    /// Residual stream.
    pub x: &'a mut [f32],
    pub conv: Option<&'a mut ConvIo<'b>>,
    pub taps: Option<&'a mut TapSink<'c>>,
    pub pair: Option<PairIo<'a>>,
    /// Scratch, `rows` times the wider of `hidden` and the next matmul's input.
    pub tmp: &'a mut [f32],
}

/// State of the convolution pairs, all f32.
pub struct PairIo<'a> {
    /// `[rows, hidden]`: normalised residual, i.e. the unrotated input of the
    /// matmul that predicts kernels. Every norm updates it.
    pub normed: &'a mut [f32],
    /// `[rows, pair_kernel_len(hidden)]`.
    pub kernels: &'a mut [f32],
}

/// Run a [`PostOp`] on the host, on the first `rows` rows of a matmul output.
///
/// # Safety
/// `out` must hold `rows` output rows and `next.ptr` room for `rows` input rows of
/// the following matmul, and neither may be in use by a device.
pub unsafe fn run_post_op(post: &PostOp, out: *const u16, io: PostIo, next: Option<NextInput>) -> Res<()> {
    let PostIo { rows, hidden, eps, x, conv, taps, pair, tmp } = io;
    assert!(tmp.len() >= rows * next.map_or(0, |n| n.k).max(hidden) && x.len() >= rows * hidden);
    let target = |norm: &Option<Vec<f32>>| match (next, norm) {
        (Some(n), Some(_)) => Ok((n.ptr, n.signs)),
        (None, None) => Ok((std::ptr::null_mut(), None)),
        _ => Err("norm and following matmul disagree".to_string()),
    };
    match post {
        PostOp::Swiglu => {
            let next = next.ok_or("SwiGLU without a following matmul")?;
            swiglu_f16_to_f16(out, rows, next.k, next.signs, next.ptr, tmp.as_mut_ptr());
        }
        PostOp::GatedConv { weights } => {
            let next = next.ok_or("convolution without a following matmul")?;
            let io = conv.ok_or("convolution without state")?;
            let used = (CONV_HISTORY + rows) * hidden;
            assert!(io.window.len() >= used);
            let tmp = tmp.as_mut_ptr();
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
        PostOp::ResNorm { post, next: norm, tap } => {
            let (dst, signs) = target(norm)?;
            res_norm_fused_rows(x, rows, hidden, out, post, eps, dst, norm.as_deref(), signs, tmp.as_mut_ptr());
            if let (Some(t), Some(sink)) = (tap, taps) {
                for r in 0..rows {
                    let at = r * sink.stride + t * hidden;
                    sink.rows[at..at + hidden].copy_from_slice(&x[r * hidden..(r + 1) * hidden]);
                }
            }
        }
        PostOp::InputConv { base } => {
            let next = next.ok_or("convolution without a following matmul")?;
            let PairIo { normed, kernels } = pair.ok_or("convolution pair without state")?;
            let n = rows * pair_kernel_len(hidden);
            assert!(hidden == PAIR_HIDDEN && base.len() == 2 * hidden && normed.len() >= rows * hidden);
            f16_to_f32_slice(std::slice::from_raw_parts(out, n), &mut kernels[..n]);
            let (k, b, x) = (kernels.as_ptr(), base.as_ptr(), normed.as_ptr());
            df2_side_conv_to_f16(k, rows, b, 0, x, hidden, next.signs, next.ptr, tmp.as_mut_ptr(), None);
        }
        PostOp::OutputConvNorm { base, next: norm } => {
            let (dst, signs) = target(norm)?;
            let PairIo { normed, kernels } = pair.ok_or("convolution pair without state")?;
            let (n, ones) = (rows * hidden, vec![1.0; if norm.is_none() { hidden } else { 0 }]);
            assert!(hidden == PAIR_HIDDEN && base.len() == 2 * hidden && normed.len() >= n);
            assert!(kernels.len() >= rows * pair_kernel_len(hidden));
            f16_to_f32_slice(std::slice::from_raw_parts(out, n), &mut tmp[..n]);
            let weights = norm.as_deref().unwrap_or(&ones);
            let (k, b, y) = (kernels.as_ptr(), base.as_ptr(), tmp.as_ptr());
            df2_out_conv_res_norm(k, rows, b, y, hidden, x.as_mut_ptr(), weights, eps, normed.as_mut_ptr(), None);
            if !dst.is_null() {
                rows_to_f16_with_signs(&normed[..n], rows, hidden, signs, std::slice::from_raw_parts_mut(dst, n));
            }
        }
        PostOp::Host => return Err("host stage has no built-in operation".to_string()),
    }
    Ok(())
}
