//! [`LinearBackend`] on the NPU's DPUs.
//!
//! One compiled blob per `(k, n, quant, m, lane)` is shared by every layer of
//! that shape. Weights stay in a per-group buffer object; before each run the
//! blob's DMA source addresses are pointed at the layer's data and KG table.

use std::collections::HashMap;
use std::sync::Arc;

use npu4_core::drm::{Bo, Device};
use npu4_core::kg::{kg_table_for_chunks, Quant, KG_ENTRY_BYTES};
use npu4_core::nnpu_format::{NnpuFile, TensorDesc};
use npu4_core::op::{input_bo_flags, Batch, NpuOp};
use npu4_core::stream::{build_stream_blob, chunk_hint_for, env_depth, plan_stream_or_auto, DynamicPlan, StreamSpec};
use npu4_core::uapi::BO_CACHED_DMA;

use crate::linear::{DeviceWeights, Lane, LinearBackend, LinearId, LinearInfo, LinearSpec, OutSeg, Run};
use crate::quant::QuantFormat;
use crate::Res;

const TIMEOUT_MS: u64 = 120_000;
const COPY_CHUNK: usize = 8 * 1024 * 1024;

fn a64(v: usize) -> usize {
    v.next_multiple_of(64)
}

/// The stream configuration used for every engine matmul: six tiles, spatial
/// W=4 for batches, patchable external weights.
pub fn engine_stream_spec(m: usize, k: usize, n: usize, quant: Quant) -> StreamSpec {
    let mut spec = StreamSpec::new(m, k, n, quant);
    spec.max_tiles = 6;
    spec.depth = env_depth(2);
    spec.chunk_hint = chunk_hint_for(quant);
    spec.spatial_w = if m >= 8 { 4 } else { 1 };
    spec.external_weights = true;
    spec
}

struct Compiled {
    blob: Vec<u8>,
    plan: DynamicPlan,
    /// Chunk-local index of every output row, for the KG table.
    locals: Vec<usize>,
}

fn compile(m: usize, k: usize, n: usize, quant: Quant) -> Res<Compiled> {
    let spec = engine_stream_spec(m, k, n, quant);
    let stream = plan_stream_or_auto(&spec).map_err(|e| format!("plan m={m} k={k} n={n} {quant:?}: {e}"))?;
    let (blob, plan) = build_stream_blob(&spec, &stream, None, &[])?;
    let plan = plan.ok_or("stream blob has no dynamic plan")?;
    Ok(Compiled { blob, plan, locals: stream.local_rows() })
}

type ShapeKey = (usize, usize, Quant, usize, Lane);

/// A blob shared by all layers of one shape, with its own I/O buffers.
struct SharedOp {
    op: NpuOp,
    plan: DynamicPlan,
    locals: Vec<usize>,
    out: [OutSeg; 1],
}

/// A matmul split along N: its jobs share an input and one command buffer, and
/// their weight addresses are fixed at load.
struct SplitOp {
    batch: Batch,
    input: Arc<Bo>,
    out: Vec<OutSeg>,
    // Keep the jobs' sections and output buffers alive.
    _ops: Vec<NpuOp>,
}

enum Exec {
    /// Indices into `shared`, plus the KG table offset for that bucket.
    Shared(HashMap<(usize, Lane), (usize, usize)>),
    Split(HashMap<usize, SplitOp>),
}

struct Entry {
    info: LinearInfo,
    bo: Arc<Bo>,
    data_off: usize,
    exec: Exec,
}

/// DPU matmul backend.
pub struct DpuLinear {
    dev: Arc<Device>,
    shapes: HashMap<ShapeKey, usize>,
    shared: Vec<SharedOp>,
    entries: Vec<Entry>,
}

// Raw buffer mappings are only touched by the owning thread.
unsafe impl Send for DpuLinear {}

impl DpuLinear {
    pub const DEVICE: &'static str = "/dev/accel/accel0";

    /// Open the NPU.
    pub fn open() -> Res<Self> {
        Ok(Self::with_device(Device::open(Self::DEVICE)?))
    }

    pub fn with_device(dev: Arc<Device>) -> Self {
        Self { dev, shapes: HashMap::new(), shared: Vec::new(), entries: Vec::new() }
    }

    pub fn device(&self) -> &Arc<Device> {
        &self.dev
    }

    fn shared_op(&mut self, key: ShapeKey) -> Res<usize> {
        if let Some(&i) = self.shapes.get(&key) {
            return Ok(i);
        }
        let (k, n, quant, m, _) = key;
        let c = compile(m, k, n, quant)?;
        let op = NpuOp::new_owned(&self.dev, &c.blob, m * k * 2, m * n * 2, Vec::new())?;
        let out = [OutSeg { start: 0, n, ptr: op.output.cpu() as *const u16 }];
        self.shared.push(SharedOp { op, plan: c.plan, locals: c.locals, out });
        self.shapes.insert(key, self.shared.len() - 1);
        Ok(self.shared.len() - 1)
    }

    fn load_split(&mut self, weights: &NnpuFile, spec: &LinearSpec, desc: &TensorDesc, format: QuantFormat) -> Res<Entry> {
        let ranges = spec.segment_ranges()?;
        let stride = format.row_stride(spec.k);
        let tables = a64(desc.data_len as usize);
        let bucket_bytes: usize = ranges.iter().map(|r| a64(r.1 * KG_ENTRY_BYTES)).sum();
        let bo = self.dev.create_bo(tables + bucket_bytes * spec.buckets.len(), BO_CACHED_DMA)?;
        copy_data(weights, desc, &bo, 0)?;
        let scales = weights.read_scales(desc).map_err(|e| e.to_string())?;
        let mut cursor = tables;
        let mut buckets = HashMap::new();
        for &m in &spec.buckets {
            let input = self.dev.create_bo(m * spec.k * 2, input_bo_flags())?;
            input.zero();
            let (mut ops, mut out) = (Vec::new(), Vec::new());
            for &(start, n) in &ranges {
                let c = compile(m, spec.k, n, format.quant)?;
                bo.write(cursor, &kg_table_for_chunks(&scales[start..start + n], stride, &c.locals));
                let out_bo = self.dev.create_bo(m * n * 2, BO_CACHED_DMA)?;
                out_bo.zero();
                let ptr = out_bo.cpu() as *const u16;
                let op = NpuOp::new_shared(&self.dev, &c.blob, input.clone(), out_bo, 0, 0, Vec::new())?;
                op.patch_dynamic(&c.plan, bo.vpu_addr() + (start * stride) as u64, bo.vpu_addr() + cursor as u64);
                cursor += a64(n * KG_ENTRY_BYTES);
                ops.push(op);
                out.push(OutSeg { start, n, ptr });
            }
            let batch = Batch::new(&self.dev, &ops.iter().collect::<Vec<_>>())?;
            buckets.insert(m, SplitOp { batch, input, out, _ops: ops });
        }
        Ok(Entry { info: info(spec, desc, format, &bo, 0), bo, data_off: 0, exec: Exec::Split(buckets) })
    }

    fn entry(&self, run: Run) -> &Entry {
        &self.entries[run.id.0]
    }

    fn missing(&self, run: Run) -> ! {
        panic!("{}: no m={} lane {:?} was loaded", self.entry(run).info.tensor, run.m, run.lane)
    }

    fn shared_for(&self, run: Run, map: &HashMap<(usize, Lane), (usize, usize)>) -> (&SharedOp, usize) {
        match map.get(&(run.m, run.lane)) {
            Some(&(op, table)) => (&self.shared[op], table),
            None => self.missing(run),
        }
    }

    fn split_for<'a>(&'a self, run: Run, map: &'a HashMap<usize, SplitOp>) -> &'a SplitOp {
        match map.get(&run.m) {
            Some(op) if run.lane == Lane::A => op,
            _ => self.missing(run),
        }
    }
}

fn info(spec: &LinearSpec, desc: &TensorDesc, format: QuantFormat, bo: &Arc<Bo>, offset: usize) -> LinearInfo {
    LinearInfo {
        tensor: spec.tensor.clone(),
        k: spec.k,
        n: spec.n,
        format,
        // Signs are seeded by the requested name, as in the packer.
        signs: format.input_signs(&spec.tensor, spec.k),
        weight_bytes: desc.data_len as usize,
        device: Some(DeviceWeights { bo: bo.clone(), offset }),
    }
}

/// Stream tensor data into a buffer object without filling the page cache.
fn copy_data(weights: &NnpuFile, desc: &TensorDesc, bo: &Bo, bo_off: usize) -> Res<()> {
    let total = desc.data_len as usize;
    let mut buf = vec![0u8; COPY_CHUNK.min(total)];
    let mut pos = 0;
    while pos < total {
        let n = (total - pos).min(COPY_CHUNK);
        weights
            .read_range_into(desc.data_off + pos as u64, &mut buf[..n])
            .map_err(|e| format!("read {}: {e}", desc.name))?;
        bo.write(bo_off + pos, &buf[..n]);
        pos += n;
    }
    Ok(())
}

impl LinearBackend for DpuLinear {
    fn name(&self) -> &str {
        "npu4-dpu"
    }

    fn load_group(&mut self, weights: &NnpuFile, specs: &[LinearSpec]) -> Res<Vec<LinearId>> {
        // Lay the whole group out first: it shares one buffer object.
        struct Slot {
            index: usize,
            desc: TensorDesc,
            format: QuantFormat,
            data_off: usize,
            map: HashMap<(usize, Lane), (usize, usize)>,
        }
        let mut entries: Vec<Option<Entry>> = specs.iter().map(|_| None).collect();
        let mut slots = Vec::new();
        let mut cursor = 0usize;
        for (index, spec) in specs.iter().enumerate() {
            let (desc, format) = spec.resolve(weights)?;
            if spec.segments > 1 {
                entries[index] = Some(self.load_split(weights, spec, &desc, format)?);
                continue;
            }
            let data_off = cursor;
            cursor = a64(cursor + desc.data_len as usize);
            let mut map = HashMap::new();
            for &m in &spec.buckets {
                let table = cursor;
                cursor = a64(cursor + spec.n * KG_ENTRY_BYTES);
                map.insert((m, Lane::A), (self.shared_op((spec.k, spec.n, format.quant, m, Lane::A))?, table));
                if spec.lane_b.contains(&m) {
                    // Same plan as lane A, so the table is shared.
                    map.insert((m, Lane::B), (self.shared_op((spec.k, spec.n, format.quant, m, Lane::B))?, table));
                }
            }
            slots.push(Slot { index, desc, format, data_off, map });
        }
        if !slots.is_empty() {
            let bo = self.dev.create_bo(cursor, BO_CACHED_DMA)?;
            for s in slots {
                let spec = &specs[s.index];
                copy_data(weights, &s.desc, &bo, s.data_off)?;
                let scales = weights.read_scales(&s.desc).map_err(|e| e.to_string())?;
                let stride = s.format.row_stride(spec.k);
                for (&(_, lane), &(op, table)) in &s.map {
                    if lane == Lane::A {
                        bo.write(table, &kg_table_for_chunks(&scales, stride, &self.shared[op].locals));
                    }
                }
                entries[s.index] = Some(Entry {
                    info: info(spec, &s.desc, s.format, &bo, s.data_off),
                    bo: bo.clone(),
                    data_off: s.data_off,
                    exec: Exec::Shared(s.map),
                });
            }
        }
        let first = self.entries.len();
        self.entries.extend(entries.into_iter().flatten());
        Ok((first..self.entries.len()).map(LinearId).collect())
    }

    fn info(&self, id: LinearId) -> &LinearInfo {
        &self.entries[id.0].info
    }

    fn input(&self, run: Run) -> *mut u16 {
        match &self.entry(run).exec {
            Exec::Shared(map) => self.shared_for(run, map).0.op.input.cpu() as *mut u16,
            Exec::Split(map) => self.split_for(run, map).input.cpu() as *mut u16,
        }
    }

    fn outputs(&self, run: Run) -> &[OutSeg] {
        match &self.entry(run).exec {
            Exec::Shared(map) => &self.shared_for(run, map).0.out,
            Exec::Split(map) => &self.split_for(run, map).out,
        }
    }

    fn check(&self) -> Res<()> {
        self.dev.check()
    }

    fn submit(&mut self, run: Run) -> Res<()> {
        self.dev.check()?;
        let e = self.entry(run);
        match &e.exec {
            Exec::Shared(map) => {
                let (s, table) = self.shared_for(run, map);
                let base = e.bo.vpu_addr();
                s.op.patch_dynamic(&s.plan, base + e.data_off as u64, base + table as u64);
                s.op.submit_bo(&e.bo)
            }
            Exec::Split(map) => self.split_for(run, map).batch.submit_bo(&self.dev, &e.bo),
        }
        .map_err(|err| format!("submit {}: {err}", e.info.tensor))
    }

    fn wait(&mut self, run: Run) -> Res<()> {
        let e = self.entry(run);
        match &e.exec {
            Exec::Shared(map) => self.shared_for(run, map).0.op.wait(TIMEOUT_MS),
            Exec::Split(map) => self.split_for(run, map).batch.wait(&self.dev, TIMEOUT_MS),
        }
        .map_err(|err| format!("{}: {err}", e.info.tensor))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Lane B reuses lane A's KG table, and every row must be addressed inside
    /// its chunk. Compiling needs no device.
    #[test]
    fn engine_shapes_compile_without_a_device() {
        for (k, n, q) in [(2048, 6144, Quant::I4), (2048, 3088, Quant::I8), (7680, 2048, Quant::I4), (2048, 42_672, Quant::I4)] {
            for m in [1usize, 16] {
                let c = compile(m, k, n, q).unwrap();
                assert_eq!(c.locals.len(), n);
                assert_eq!(c.locals, compile(m, k, n, q).unwrap().locals);
                let widest = c.plan.descs.iter().map(|d| d.chunk_n).max().unwrap();
                assert!(c.locals.iter().all(|&l| l < widest));
                let table = kg_table_for_chunks(&vec![0.5; n], q.stride(k), &c.locals);
                assert_eq!(table.len(), n * KG_ENTRY_BYTES);
                let word = |r: usize| u32::from_le_bytes(table[r * 16..r * 16 + 4].try_into().unwrap()) as usize;
                assert_eq!(word(1), 0x240 + c.locals[1] * q.stride(k));
            }
        }
    }

    /// Every job LFM3 and its DFlash2 drafter ask for, in both formats, so that a
    /// planner limit shows up before the first run on hardware.
    #[test]
    fn model_shapes_compile_without_a_device() {
        const BODY: &[usize] = &[1, 8, 16, 32, 64];
        const CONTEXT: &[usize] = &[8, 16, 32, 64];
        let jobs: &[(usize, usize, &[usize])] = &[
            (2048, 6144, BODY),
            (2048, 2048, BODY),
            (2048, 3088, BODY),
            (2048, 15_360, BODY),
            (7680, 2048, BODY),
            (2048, 42_672, &[1, 8, 16, 32]),
            (2048, 42_656, &[1, 8, 16, 32]),
            (5120, 2048, CONTEXT),
            (2048, 5120, CONTEXT),
            (2048, 512, &[16]),
            (2048, 3072, &[16]),
            (2048, 12_288, &[16]),
            (6144, 2048, &[16]),
        ];
        for &(k, n, buckets) in jobs {
            for (&m, quant) in buckets.iter().flat_map(|m| [(m, Quant::I4), (m, Quant::I8)]) {
                assert_eq!(compile(m, k, n, quant).unwrap().locals.len(), n);
            }
        }
    }
}
