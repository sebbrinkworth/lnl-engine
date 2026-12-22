//! Weight formats a [`crate::LinearBackend`] can be asked to load.

use npu4_core::kg::Quant;
use npu4_core::nnpu_format::{h64_seed_for_tensor, TensorDesc};
use npu4_cpu::h64::h64_make_signs;

use crate::Res;

/// Packed weight format of one matmul.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct QuantFormat {
    pub quant: Quant,
    /// Weights are stored in the signed Hadamard-64 basis, so inputs must be
    /// rotated with the tensor's sign vector first.
    pub h64: bool,
}

impl QuantFormat {
    pub fn from_desc(desc: &TensorDesc) -> Res<Self> {
        let quant = desc
            .quant()
            .ok_or_else(|| format!("tensor {} is not a quantized matrix: {:?}", desc.name, desc.kind))?;
        Ok(Self { quant, h64: desc.h64_signed })
    }

    /// Packed bytes of one output row over `k` inputs.
    pub fn row_stride(&self, k: usize) -> usize {
        self.quant.stride(k)
    }

    /// Input rotation signs for `tensor`, or `None` when it is not rotated.
    pub fn input_signs(&self, tensor: &str, k: usize) -> Option<Vec<f32>> {
        self.h64.then(|| h64_make_signs(h64_seed_for_tensor(tensor), k))
    }

    pub fn label(&self) -> &'static str {
        match (self.quant, self.h64) {
            (Quant::I4, false) => "I4",
            (Quant::I4, true) => "I4+H64s",
            (Quant::I8, false) => "I8",
            (Quant::I8, true) => "I8+H64s",
        }
    }
}
