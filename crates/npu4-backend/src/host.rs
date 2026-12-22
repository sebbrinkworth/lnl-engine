//! CPU reference backends. They define the expected results, let model code be
//! tested without a device, and make a (slow) fallback on machines without one.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use npu4_core::f16::f32_to_f16;
use npu4_core::kg::{decode_i4_set, Quant};
use npu4_core::nnpu_format::NnpuFile;
use npu4_cpu::attn::{AttnGeom, AttnSums, HeadPart, HEAD_DIM};
use npu4_cpu::pool::parallel_for;
use npu4_cpu::simd::{dot_i8_f32_row, f16_slice_to_f32, f16_to_f32_slice};

use crate::attention::{AttentionBackend, PrefixAttention};
use crate::block::{run_post_op, BlockId, BlockIo, BlockSpec, LayerBlockBackend, NextInput, PairIo, PostIo, PostOp, Stage};
use crate::linear::{Lane, LinearBackend, LinearId, LinearInfo, LinearSpec, OutSeg, Run};
use crate::Res;

/// Output rows per parallel task.
const ROWS_PER_TASK: usize = 64;

struct HostBuf {
    // Accessed through the raw pointers below, which stay valid when the vectors
    // are moved.
    _storage: [Vec<u16>; 2],
    input: *mut u16,
    segs: Vec<OutSeg>,
}

struct HostEntry {
    info: LinearInfo,
    /// `[n, k]` codes, one byte each.
    codes: Vec<u8>,
    scales: Vec<f32>,
    bufs: HashMap<(usize, Lane), HostBuf>,
}

/// Matmuls on the CPU from the same packed weights, computed in f32 and rounded
/// to f16. `submit` does all the work.
#[derive(Default)]
pub struct HostLinear {
    entries: Vec<HostEntry>,
}

// The raw pointers refer to vectors owned by the same entry.
unsafe impl Send for HostLinear {}

impl HostLinear {
    pub fn new() -> Self {
        Self::default()
    }

    fn buf(&self, run: Run) -> &HostBuf {
        let e = &self.entries[run.id.index()];
        e.bufs
            .get(&(run.m, run.lane))
            .unwrap_or_else(|| panic!("{}: no m={} lane {:?} was loaded", e.info.tensor, run.m, run.lane))
    }
}

impl LinearBackend for HostLinear {
    fn name(&self) -> &str {
        "host"
    }

    fn load_group(&mut self, weights: &NnpuFile, specs: &[LinearSpec]) -> Res<Vec<LinearId>> {
        let first = self.entries.len();
        for spec in specs {
            let (desc, format) = spec.resolve(weights)?;
            let mut raw = vec![0u8; desc.data_len as usize];
            weights.copy_data_to(&desc, &mut raw).map_err(|e| e.to_string())?;
            let mut codes = Vec::with_capacity(spec.n * spec.k);
            for row in raw.chunks_exact(format.row_stride(spec.k)).take(spec.n) {
                match format.quant {
                    Quant::I4 => codes.extend(decode_i4_set(row, spec.k).into_iter().map(|c| c as u8)),
                    Quant::I8 => codes.extend_from_slice(&row[..spec.k]),
                }
            }
            let ranges = spec.segment_ranges()?;
            let mut bufs = HashMap::new();
            let lanes = spec.buckets.iter().map(|&m| (m, Lane::A)).chain(spec.lane_b.iter().map(|&m| (m, Lane::B)));
            for (m, lane) in lanes {
                let (mut input, mut output) = (vec![0u16; m * spec.k], vec![0u16; m * spec.n]);
                let (in_ptr, base) = (input.as_mut_ptr(), output.as_mut_ptr());
                let segs = ranges
                    .iter()
                    .map(|&(start, n)| OutSeg { start, n, ptr: unsafe { base.add(m * start) } })
                    .collect();
                bufs.insert((m, lane), HostBuf { _storage: [input, output], input: in_ptr, segs });
            }
            self.entries.push(HostEntry {
                info: LinearInfo {
                    tensor: spec.tensor.clone(),
                    k: spec.k,
                    n: spec.n,
                    format,
                    signs: format.input_signs(&spec.tensor, spec.k),
                    weight_bytes: desc.data_len as usize,
                    device: None,
                },
                codes,
                scales: weights.read_scales(&desc).map_err(|e| e.to_string())?,
                bufs,
            });
        }
        Ok((first..self.entries.len()).map(LinearId::from_index).collect())
    }

    fn info(&self, id: LinearId) -> &LinearInfo {
        &self.entries[id.index()].info
    }

    fn input(&self, run: Run) -> *mut u16 {
        self.buf(run).input
    }

    fn outputs(&self, run: Run) -> &[OutSeg] {
        &self.buf(run).segs
    }

    fn submit(&mut self, run: Run) -> Res<()> {
        let e = &self.entries[run.id.index()];
        let buf = self.buf(run);
        let (k, m) = (e.info.k, run.m);
        // The caller is done writing the input: it handed it over with `submit`.
        let x = f16_slice_to_f32(unsafe { std::slice::from_raw_parts(buf.input, m * k) });
        let (codes, scales) = (&e.codes, &e.scales);
        for &OutSeg { start, n, ptr } in &buf.segs {
            let out = ptr as usize;
            parallel_for(n.div_ceil(ROWS_PER_TASK), |t| {
                for c in t * ROWS_PER_TASK..((t + 1) * ROWS_PER_TASK).min(n) {
                    let row = &codes[(start + c) * k..(start + c + 1) * k];
                    let scale = scales[start + c];
                    for r in 0..m {
                        let y = dot_i8_f32_row(row, &x[r * k..(r + 1) * k]) * scale;
                        // Column `c` of the segment belongs to this task alone.
                        unsafe { *(out as *mut u16).add(r * n + c) = f32_to_f16(y) };
                    }
                }
            });
        }
        Ok(())
    }

    fn wait(&mut self, _run: Run) -> Res<()> {
        Ok(())
    }
}

struct HostBlock {
    stages: Vec<Stage>,
    ids: Vec<LinearId>,
    hidden: usize,
    eps: f32,
}

/// Reference [`LayerBlockBackend`]: any [`LinearBackend`] plus the host kernels.
pub struct HostBlocks<L> {
    linear: L,
    blocks: Vec<HostBlock>,
    tmp: Vec<f32>,
    normed: Vec<f32>,
    rows: Option<Vec<usize>>,
}

impl<L: LinearBackend> HostBlocks<L> {
    pub fn new(linear: L) -> Self {
        Self { linear, blocks: Vec::new(), tmp: Vec::new(), normed: Vec::new(), rows: None }
    }

    /// Decline other numbers of rows, as devices may.
    pub fn with_rows(self, rows: &[usize]) -> Self {
        Self { rows: Some(rows.to_vec()), ..self }
    }
}

impl<L: LinearBackend> LayerBlockBackend for HostBlocks<L> {
    fn name(&self) -> &str {
        "host-blocks"
    }

    fn load_block(&mut self, weights: &NnpuFile, spec: &BlockSpec, _loaded: &[&LinearInfo]) -> Res<Option<BlockId>> {
        spec.validate()?;
        let specs: Vec<LinearSpec> = spec.stages.iter().map(|s| s.linear.clone()).collect();
        let ids = self.linear.load_group(weights, &specs)?;
        self.blocks.push(HostBlock { stages: spec.stages.to_vec(), ids, hidden: spec.hidden, eps: spec.norm_eps });
        Ok(Some(BlockId(self.blocks.len() - 1)))
    }

    fn supports(&self, block: BlockId, m: usize) -> bool {
        self.rows.as_ref().is_none_or(|r| r.contains(&m)) && self.blocks[block.0].stages.iter().all(|s| s.linear.buckets.contains(&m))
    }

    fn input(&self, block: BlockId, m: usize) -> *mut u16 {
        self.linear.input(Run::new(self.blocks[block.0].ids[0], m))
    }

    fn output(&self, block: BlockId, m: usize) -> *const u16 {
        let ids = &self.blocks[block.0].ids;
        self.linear.output(Run::new(ids[ids.len() - 1], m))
    }

    fn run_block(&mut self, block: BlockId, mut io: BlockIo) -> Res<f64> {
        let t0 = std::time::Instant::now();
        let Self { linear, blocks, tmp, normed, .. } = self;
        let b = &blocks[block.0];
        let mut conv = 0;
        for (i, stage) in b.stages.iter().enumerate() {
            let run = Run::new(b.ids[i], io.m);
            if i == 0 && matches!(stage.post, PostOp::InputConv { .. }) {
                if linear.info(run.id).signs.is_some() {
                    return Err("the input of a convolution pair must not be rotated".into());
                }
                normed.resize(io.m * b.hidden, 0.0);
                // SAFETY: the idle input holds `m` rows.
                f16_to_f32_slice(unsafe { std::slice::from_raw_parts(linear.input(run), io.m * b.hidden) }, normed);
            }
            linear.exec(run)?;
            if matches!(stage.post, PostOp::Host) {
                break;
            }
            let info = b.ids.get(i + 1).map(|&id| (Run::new(id, io.m), linear.info(id)));
            let next = info.map(|(r, info)| NextInput { ptr: linear.input(r), k: info.k, signs: info.signs.as_deref() });
            tmp.resize(tmp.len().max(io.rows * next.map_or(0, |n| n.k).max(b.hidden)), 0.0);
            normed.resize(io.m * b.hidden, 0.0);
            let state = match stage.post {
                PostOp::GatedConv { .. } => {
                    conv += 1;
                    io.convs.get_mut(conv - 1)
                }
                _ => None,
            };
            let post_io = PostIo {
                rows: io.rows,
                hidden: b.hidden,
                eps: b.eps,
                x: io.x,
                conv: state,
                taps: io.taps.as_mut(),
                pair: io.kernels.as_deref_mut().map(|kernels| PairIo { normed, kernels }),
                tmp,
            };
            // SAFETY: the buffers belong to `linear`, sized for `m >= rows`, and idle.
            unsafe { run_post_op(&stage.post, linear.output(run), post_io, next)? };
        }
        Ok(t0.elapsed().as_secs_f64() * 1e3)
    }
}

/// Attention over a prefix with exact dot products, for tests of the split
/// between a backend and the CPU.
pub struct HostAttention {
    block: usize,
    max_rows: usize,
    /// Results per row and head: mean, largest score, sum of weights.
    done: Vec<(Vec<u16>, f32, f32)>,
    /// Rows and keys of every call.
    pub calls: Arc<Mutex<Vec<(usize, usize)>>>,
}

impl HostAttention {
    pub fn new(block: usize, max_rows: usize) -> Self {
        Self { block, max_rows, done: Vec::new(), calls: Arc::default() }
    }
}

impl AttentionBackend for HostAttention {
    fn name(&self) -> &str {
        "host"
    }

    fn supports(&self, _: &AttnGeom) -> bool {
        true
    }

    fn block(&self) -> usize {
        self.block
    }

    fn min_keys(&self) -> usize {
        self.block
    }

    fn max_rows(&self, _: usize) -> usize {
        self.max_rows
    }

    fn submit(&mut self, call: PrefixAttention) -> Res<()> {
        self.calls.lock().unwrap().push((call.rows, call.keys));
        let (kv, heads) = (call.kv, call.q.len() / call.rows / HEAD_DIM);
        self.done.clear();
        for (i, q) in call.q.chunks_exact(HEAD_DIM).enumerate() {
            let base = i % heads / (heads / kv.kv_heads) * kv.cap;
            let row = |v: &[i8], t: usize| -> Vec<f32> { v[(base + t) * HEAD_DIM..][..HEAD_DIM].iter().map(|&x| x as f32).collect() };
            let score = |t: usize| {
                let dot: f32 = row(&kv.k, t).iter().zip(q).map(|(a, b)| a * b).sum();
                dot * kv.k_scale[base + t] / (HEAD_DIM as f32).sqrt()
            };
            let scores: Vec<f32> = (0..call.keys).map(score).collect();
            let max = scores.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let (mut mean, mut sum) = (vec![0f32; HEAD_DIM], 0.0);
            for (t, s) in scores.iter().enumerate() {
                let w = (s - max).exp();
                sum += w;
                mean.iter_mut().zip(row(&kv.v, t)).for_each(|(m, v)| *m += w * v * kv.v_scale[base + t]);
            }
            self.done.push((mean.iter().map(|m| f32_to_f16(m / sum)).collect(), max, sum));
        }
        Ok(())
    }

    fn finish(&mut self, sums: &mut AttnSums, first: usize) -> Res<()> {
        let heads = sums.q_heads();
        let part = |r: usize, h: usize, _: usize| {
            let (mean, max, sum) = &self.done[r * heads + h];
            Some(HeadPart { mean, max: *max, sum: *sum })
        };
        sums.add(first, self.done.len() / heads, 1, part);
        Ok(())
    }

    fn invalidate(&mut self) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::{ConvIo, TapSink};
    use crate::quant::QuantFormat;
    use crate::testkit::{self, noise, PackBuilder};
    use npu4_cpu::conv::{CONV_HISTORY, CONV_KERNEL};
    use npu4_cpu::h64::fwht64_signed_f32_to_f16;
    use npu4_cpu::simd::f32_to_f16_slice;

    fn write(linear: &HostLinear, run: Run, x: &[f32]) {
        let info = linear.info(run.id);
        for (r, row) in x.chunks_exact(info.k).enumerate() {
            let d = unsafe { std::slice::from_raw_parts_mut(linear.input(run).add(r * info.k), info.k) };
            match &info.signs {
                Some(s) => fwht64_signed_f32_to_f16(row, s, d),
                None => f32_to_f16_slice(row, d),
            }
        }
    }

    fn read(linear: &HostLinear, run: Run) -> Vec<f32> {
        let n = linear.info(run.id).n;
        let mut out = vec![0f32; run.m * n];
        for seg in linear.outputs(run) {
            for r in 0..run.m {
                let src = unsafe { std::slice::from_raw_parts(seg.ptr.add(r * seg.n), seg.n) };
                out[r * n + seg.start..][..seg.n].copy_from_slice(&f16_slice_to_f32(src));
            }
        }
        out
    }

    /// Every weight format approximates the same float matmul, for one or
    /// several output segments and on both lanes.
    #[test]
    fn all_formats_match_float_matmul() {
        let (k, n, m) = (128usize, 96usize, 8usize);
        let w = noise(k * n, 1);
        let mut pack = PackBuilder::new();
        for (name, quant, h64) in [
            ("blk.0.ssm_in.weight", Quant::I8, false),
            ("blk.1.ssm_in.weight", Quant::I8, true),
            ("blk.2.ssm_in.weight", Quant::I4, true),
        ] {
            pack.matrix(name, n, k, QuantFormat { quant, h64 }, &w);
        }
        let file = pack.open("formats");
        let x = noise(k * m, 2);
        for (i, tol) in [(0, 0.01), (1, 0.01), (2, 0.2)] {
            let name = format!("blk.{i}.ssm_in.weight");
            let mut linear = HostLinear::new();
            let specs = [
                LinearSpec::new(&name, k, n, &[1, m]).with_lane_b(&[m]),
                LinearSpec::new(&name, k, n, &[m]).with_segments(3),
            ];
            let ids = linear.load_group(&file, &specs).unwrap();
            let runs = [Run::new(ids[0], m), Run::on(ids[0], m, Lane::B), Run::new(ids[1], m)];
            for run in runs {
                write(&linear, run, &x);
                linear.exec(run).unwrap();
            }
            let y = read(&linear, runs[0]);
            for run in &runs[1..] {
                assert_eq!(read(&linear, *run), y);
            }
            let (mut err, mut energy) = (0f32, 0f32);
            for r in 0..m {
                for c in 0..n {
                    let want: f32 = (0..k).map(|j| w[c * k + j] * x[r * k + j]).sum();
                    err += (y[r * n + c] - want).powi(2);
                    energy += want * want;
                }
            }
            let rel = (err / energy).sqrt();
            assert!(rel < tol, "{name}: relative error {rel}");
        }
        assert!(HostLinear::new().load_group(&file, &[LinearSpec::new("blk.0.ssm_in.weight", k, 64, &[1])]).is_err());
    }

    /// Tree rows forming one chain must reproduce the streaming convolution, and
    /// only the streaming form may advance the history.
    #[test]
    fn block_runs_stream_and_tree_convolutions() {
        let (h, m) = (64usize, 8usize);
        let mut pack = PackBuilder::new();
        let fmt = |h64| QuantFormat { quant: Quant::I8, h64 };
        let scaled = |n, s| noise(n, s).iter().map(|v| v * 0.1).collect::<Vec<f32>>();
        pack.matrix("blk.0.ssm_in.weight", 3 * h, h, fmt(false), &scaled(3 * h * h, 3));
        pack.matrix("blk.0.ssm_out.weight", h, h, fmt(true), &scaled(h * h, 4));
        let file = pack.open("block");
        let stage = |t: &str, n, post| Stage { linear: LinearSpec::new(format!("blk.0.{t}.weight"), h, n, &[m]), post };
        let stages = [
            stage("ssm_in", 3 * h, PostOp::GatedConv { weights: noise(CONV_KERNEL * h, 5) }),
            stage("ssm_out", h, PostOp::ResNorm { post: vec![1.0; h], next: None, tap: Some(0) }),
        ];
        let spec = BlockSpec { stages: &stages, hidden: h, norm_eps: 1e-5 };
        let mut blocks = HostBlocks::new(HostLinear::new());
        let id = blocks.load_block(&file, &spec, &[]).unwrap().unwrap();
        assert!(blocks.supports(id, m) && !blocks.supports(id, 1));

        let history = noise(CONV_HISTORY * h, 6);
        let chain = testkit::chain_conv_idx(m);
        let mut results = Vec::new();
        for idx in [None, Some(&chain[..])] {
            let mut window = history.clone();
            window.resize((CONV_HISTORY + m) * h, 0.0);
            let mut x = noise(m * h, 7);
            let mut taps = vec![0f32; m * h];
            f32_to_f16_slice(&x, unsafe { std::slice::from_raw_parts_mut(blocks.input(id, m), m * h) });
            let io = BlockIo {
                m,
                rows: m,
                x: &mut x,
                convs: &mut [ConvIo { window: &mut window, idx }],
                taps: Some(TapSink { rows: &mut taps, stride: h }),
                kernels: None,
            };
            blocks.run_block(id, io).unwrap();
            assert_eq!(taps, x);
            let gated = &window[CONV_HISTORY * h..];
            match idx {
                None => assert_eq!(window[..CONV_HISTORY * h], gated[(m - CONV_HISTORY) * h..]),
                Some(_) => assert_eq!(window[..CONV_HISTORY * h], history[..]),
            }
            results.push((x, gated.to_vec()));
        }
        assert!(results[0] == results[1]);

        let bad = [stages[1].clone(), stages[0].clone()];
        assert!(BlockSpec { stages: &bad, ..spec }.validate().is_err());
        assert_eq!(spec.convs(), 1);
    }
}
