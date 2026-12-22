//! Float buffers that a device may read and write in place.

use std::ops::{Deref, DerefMut};
use std::sync::Arc;

use npu4_core::drm::Bo;

enum Memory {
    Host(Vec<f32>),
    Device { bo: Arc<Bo>, len: usize },
}

/// A fixed-size `[f32]` in ordinary or in device-visible memory.
pub struct FloatBuf(Memory);

// SAFETY: the mapping is not tied to a thread, and shared access only reads.
unsafe impl Send for FloatBuf {}
unsafe impl Sync for FloatBuf {}

impl FloatBuf {
    /// Zeroed ordinary memory.
    pub fn host(len: usize) -> Self {
        Self(Memory::Host(vec![0.0; len]))
    }

    /// The first `len` values of `bo`, which must be mapped cached and not be
    /// written through any other handle while the buffer is borrowed.
    pub fn device(bo: Arc<Bo>, len: usize) -> Self {
        assert!(!bo.cpu().is_null() && bo.cpu() as usize % 64 == 0 && len * 4 <= bo.size());
        Self(Memory::Device { bo, len })
    }
}

impl Deref for FloatBuf {
    type Target = [f32];

    fn deref(&self) -> &[f32] {
        match &self.0 {
            Memory::Host(v) => v,
            // SAFETY: mapped and aligned for the life of `bo`; any bits are valid.
            Memory::Device { bo, len } => unsafe { std::slice::from_raw_parts(bo.cpu().cast(), *len) },
        }
    }
}

impl DerefMut for FloatBuf {
    fn deref_mut(&mut self) -> &mut [f32] {
        match &mut self.0 {
            Memory::Host(v) => v,
            // SAFETY: as above, and `self` is borrowed exclusively.
            Memory::Device { bo, len } => unsafe { std::slice::from_raw_parts_mut(bo.cpu().cast(), *len) },
        }
    }
}
