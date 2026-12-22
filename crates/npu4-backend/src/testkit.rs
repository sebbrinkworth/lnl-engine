//! Synthetic weight packs for device-free tests of backends and models.

use std::sync::atomic::{AtomicU32, Ordering};

use npu4_core::kg::{pack_i4_set, pack_i8_set, Quant};
use npu4_core::nnpu_format::{write_file, NnpuFile, TensorDesc, TensorKind};
use npu4_cpu::conv::{CONV_HISTORY, CONV_KERNEL};
use npu4_cpu::embed::EmbedTable;
use npu4_cpu::h64::fwht64_signed_f32;

use crate::quant::QuantFormat;

/// Deterministic values in `[-1, 1)`.
pub fn noise(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s >> 8) as f32 / (1 << 23) as f32 - 1.0
        })
        .collect()
}

/// Convolution tap table of `m` tree nodes forming one chain.
pub fn chain_conv_idx(m: usize) -> Vec<[i32; CONV_KERNEL]> {
    (0..m).map(|n| std::array::from_fn(|k| (n + k + CONV_HISTORY + 1 - CONV_KERNEL) as i32)).collect()
}

/// Collects quantized tensors and writes them as a real `.nnpu` file.
#[derive(Default)]
pub struct PackBuilder {
    tensors: Vec<(TensorDesc, Vec<u8>, Vec<f32>)>,
}

impl PackBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Quantize the row-major float matrix `[n, k]`, rotating it first for
    /// Hadamard formats.
    pub fn matrix(&mut self, name: &str, n: usize, k: usize, format: QuantFormat, w: &[f32]) {
        assert_eq!(w.len(), n * k);
        let (kind, max) = match format.quant {
            Quant::I4 => (TensorKind::KG_I4, 7.0),
            Quant::I8 => (TensorKind::KG_I8, 127.0),
        };
        let mut desc = TensorDesc::new(name, kind, n as u32, k as u32, 1);
        desc.h64_signed = format.h64;
        let signs = format.input_signs(name, k);
        let (mut data, mut scales) = (Vec::new(), Vec::new());
        for row in w.chunks_exact(k) {
            let mut row = row.to_vec();
            if let Some(s) = &signs {
                fwht64_signed_f32(&row.clone(), s, &mut row);
            }
            let scale = row.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-9) / max;
            let codes: Vec<i8> = row.iter().map(|&v| format.quant.code(v, scale)).collect();
            let packed = match format.quant {
                Quant::I4 => pack_i4_set(&codes),
                Quant::I8 => pack_i8_set(&codes),
            };
            assert_eq!(packed.len(), desc.row_stride());
            data.extend(packed);
            scales.push(scale);
        }
        self.tensors.push((desc, data, scales));
    }

    /// I8 embedding table `[vocab, hidden]`.
    pub fn embedding(&mut self, name: &str, vocab: usize, hidden: usize, w: &[f32]) {
        let desc = TensorDesc::new(name, TensorKind::I8_EMBD, vocab as u32, hidden as u32, 1);
        let (mut data, mut scales) = (Vec::new(), Vec::new());
        for row in w.chunks_exact(hidden) {
            let scale = row.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-9) / 127.0;
            let start = data.len();
            data.extend(row.iter().map(|&v| Quant::I8.code(v, scale) as u8));
            data.resize(start + desc.row_stride(), 0);
            scales.push(scale);
        }
        self.tensors.push((desc, data, scales));
    }

    pub fn floats(&mut self, name: &str, rows: usize, cols: usize, w: &[f32]) {
        assert_eq!(w.len(), rows * cols);
        let desc = TensorDesc::new(name, TensorKind::F32, rows as u32, cols as u32, 1);
        self.tensors.push((desc, w.iter().flat_map(|v| v.to_le_bytes()).collect(), Vec::new()));
    }

    /// Write to a temporary file, open it, and unlink it again.
    pub fn open(&self, tag: &str) -> NnpuFile {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("lnl-test-{}-{tag}-{n}.nnpu", std::process::id()));
        write_file(&path, &self.tensors).expect("write test pack");
        let file = NnpuFile::open(&path).expect("open test pack");
        std::fs::remove_file(&path).expect("remove test pack");
        file
    }

    pub fn read_embedding(file: &NnpuFile, name: &str) -> EmbedTable {
        let desc = file.tensor(name).expect("embedding");
        let data = file.data(desc).to_vec();
        EmbedTable::new(desc.cols as usize, desc.row_stride(), &data, file.read_scales(desc).expect("scales")).expect("table")
    }
}
