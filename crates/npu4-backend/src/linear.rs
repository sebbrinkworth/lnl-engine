//! Matmul backends.

use std::sync::Arc;
use std::time::Instant;

use npu4_core::drm::Bo;
use npu4_core::nnpu_format::{NnpuFile, TensorDesc};

use crate::quant::QuantFormat;
use crate::Res;

/// Handle to a loaded matmul, valid for the backend that returned it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LinearId(pub(crate) usize);

impl LinearId {
    /// For backends implemented outside this crate.
    pub fn from_index(index: usize) -> Self {
        Self(index)
    }

    pub fn index(self) -> usize {
        self.0
    }
}

/// Independent I/O buffer sets, so one chunk can execute while the host works on
/// another, or two jobs can be queued back to back. Lane `B` exists only for the
/// buckets in [`LinearSpec::lane_b`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Lane {
    #[default]
    A,
    B,
}

/// What to load: tensor `[n, k]`, computing `out[m, n] = in[m, k] * W^T`.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearSpec {
    pub tensor: String,
    pub k: usize,
    pub n: usize,
    /// Row counts that will be executed. A run must use one of these.
    pub buckets: Vec<usize>,
    /// Buckets that also get a second I/O lane.
    pub lane_b: Vec<usize>,
    /// Split the outputs into this many jobs sharing one input. Needed when `n`
    /// does not fit one blob, as for LM heads.
    pub segments: usize,
}

impl LinearSpec {
    pub fn new(tensor: impl Into<String>, k: usize, n: usize, buckets: &[usize]) -> Self {
        Self { tensor: tensor.into(), k, n, buckets: buckets.to_vec(), lane_b: Vec::new(), segments: 1 }
    }

    pub fn with_lane_b(mut self, buckets: &[usize]) -> Self {
        self.lane_b = buckets.to_vec();
        self
    }

    pub fn with_segments(mut self, segments: usize) -> Self {
        self.segments = segments;
        self
    }

    /// Look the tensor up and check it against this spec.
    pub fn resolve(&self, weights: &NnpuFile) -> Res<(TensorDesc, QuantFormat)> {
        let name = &self.tensor;
        let desc = weights.tensor(name).map_err(|e| e.to_string())?.clone();
        let format = QuantFormat::from_desc(&desc)?;
        let got = (desc.rows as usize, desc.cols as usize, desc.n_experts);
        if got != (self.n, self.k, 1) {
            return Err(format!(
                "tensor {name}: got [{}, {}] x {} experts, expected [{}, {}]",
                got.0, got.1, got.2, self.n, self.k
            ));
        }
        if desc.row_stride() != format.row_stride(self.k) || desc.scale_len as usize != self.n * 4 {
            return Err(format!("tensor {name}: bad row stride or scale length"));
        }
        if self.buckets.is_empty() || self.buckets.contains(&0) || self.segments == 0 {
            return Err(format!("tensor {name}: empty bucket or segment list"));
        }
        if self.lane_b.iter().any(|m| !self.buckets.contains(m) || self.segments != 1) {
            return Err(format!("tensor {name}: lane B needs listed buckets and one segment"));
        }
        Ok((desc, format))
    }

    /// Output ranges `(start, n)` of each segment, in multiples of 16.
    pub fn segment_ranges(&self) -> Res<Vec<(usize, usize)>> {
        if self.segments == 1 {
            return Ok(vec![(0, self.n)]);
        }
        let units = self.n / 16;
        if self.n % 16 != 0 || units < self.segments {
            return Err(format!("cannot split {} outputs into {} segments", self.n, self.segments));
        }
        let (base, extra) = (units / self.segments, units % self.segments);
        let mut start = 0;
        Ok((0..self.segments)
            .map(|i| {
                let n = 16 * (base + usize::from(i < extra));
                start += n;
                (start - n, n)
            })
            .collect())
    }
}

/// One execution: which matmul, how many rows, which buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Run {
    pub id: LinearId,
    pub m: usize,
    pub lane: Lane,
}

impl Run {
    pub fn new(id: LinearId, m: usize) -> Self {
        Self { id, m, lane: Lane::A }
    }

    pub fn on(id: LinearId, m: usize, lane: Lane) -> Self {
        Self { id, m, lane }
    }
}

/// Where a backend keeps packed weights in device memory: row `r` starts at
/// `offset + r * stride`, exactly as in the weight file.
#[derive(Clone)]
pub struct DeviceWeights {
    pub bo: Arc<Bo>,
    pub offset: usize,
}

impl std::fmt::Debug for DeviceWeights {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "DeviceWeights({:#x})", self.bo.vpu_addr() + self.offset as u64)
    }
}

/// Facts about a loaded matmul.
#[derive(Clone, Debug)]
pub struct LinearInfo {
    pub tensor: String,
    pub k: usize,
    pub n: usize,
    pub format: QuantFormat,
    /// Input rotation signs `[k]` when the format is Hadamard-rotated.
    pub signs: Option<Vec<f32>>,
    /// Weight bytes streamed per execution.
    pub weight_bytes: usize,
    /// Lets fused blocks stream the same copy; `None` without a device.
    pub device: Option<DeviceWeights>,
}

/// Outputs `start..start + n` as row-major f16 `[m, n]`.
#[derive(Clone, Copy, Debug)]
pub struct OutSeg {
    pub start: usize,
    pub n: usize,
    pub ptr: *const u16,
}

/// Executes matmuls on f16 rows in backend-owned memory.
///
/// Callers write `m * k` values through [`input`](Self::input), run, then read
/// [`outputs`](Self::outputs). Handing out buffers instead of taking slices lets
/// host kernels produce the next input directly in device memory.
///
/// Buffer rules, for the same `m` and lane:
/// * matmuls of equal `(k, n, quant)` may share buffers, so fill an input only
///   after reading the output of the previous same-shape run;
/// * inputs may be write-combined memory: write sequentially, never read back;
/// * between `submit` and `wait` neither buffer may be touched.
///
/// Methods panic on a [`Run`] whose id, bucket or lane was not loaded.
pub trait LinearBackend: Send {
    fn name(&self) -> &str;

    /// Load a group of matmuls into one weight allocation.
    fn load_group(&mut self, weights: &NnpuFile, specs: &[LinearSpec]) -> Res<Vec<LinearId>>;

    fn info(&self, id: LinearId) -> &LinearInfo;

    fn input(&self, run: Run) -> *mut u16;

    /// One entry per segment, ordered by `start`.
    fn outputs(&self, run: Run) -> &[OutSeg];

    /// Whether the backend still works. After a failed or timed-out job its
    /// buffers may be in use for good, so callers check before they touch any.
    fn check(&self) -> Res<()> {
        Ok(())
    }

    /// Start a run. At most one run per lane may be in flight.
    fn submit(&mut self, run: Run) -> Res<()>;

    fn wait(&mut self, run: Run) -> Res<()>;

    /// Submit and wait; returns elapsed milliseconds.
    fn exec(&mut self, run: Run) -> Res<f64> {
        let t0 = Instant::now();
        self.submit(run)?;
        self.wait(run)?;
        Ok(t0.elapsed().as_secs_f64() * 1e3)
    }

    /// Output buffer of a single-segment matmul.
    fn output(&self, run: Run) -> *const u16 {
        let segs = self.outputs(run);
        assert_eq!(segs.len(), 1, "matmul has {} output segments", segs.len());
        segs[0].ptr
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segments_cover_outputs_in_units_of_16() {
        let spec = LinearSpec::new("output.weight", 2048, 128_000, &[1]).with_segments(3);
        let r = spec.segment_ranges().unwrap();
        assert_eq!(r, vec![(0, 42_672), (42_672, 42_672), (85_344, 42_656)]);
        assert!(LinearSpec::new("x", 64, 24, &[1]).with_segments(2).segment_ranges().is_err());
        assert_eq!(LinearSpec::new("x", 64, 24, &[1]).segment_ranges().unwrap(), vec![(0, 24)]);
    }
}
