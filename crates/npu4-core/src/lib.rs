//! Bare-metal Intel NPU 4 (Lunar Lake, `/dev/accel/accel0`) core.
//!
//! Everything needed to run dense matmuls on the DPU without OpenVINO, the
//! Intel user-mode driver, or SHAVE kernels:
//!
//! | module | role |
//! |---|---|
//! | [`uapi`], [`fw`], [`drm`] | kernel ioctls, firmware command ABI, BOs, turbo queue, fence spin |
//! | [`kg`], [`dpu`] | weight-table packing, DPU invariant / variant / DMA registers |
//! | [`elf_writer`], [`loader`] | blob emission and relocation |
//! | [`stream`] | CMX streaming planner: ping-pong, broadcast input, interleaved dual-engine DMA |
//! | [`op`] | loaded ops, dynamic `src_word` patching, batched jobs |
//! | [`nnpu_format`] | `.nnpu` weight packs with O_DIRECT paging |
//! | [`idle`] | dozing on a memory word with `umwait` |
//! | [`prof`] | events and OS counters for measurements |
//! | [`power`], [`json`], [`f16`], [`env`] | small host utilities |
//!
//! This crate knows nothing about models. It also contains no SHAVE code:
//! see `npu4-backend` for the extension points.

pub mod dpu;
pub mod drm;
pub mod elf_writer;
pub mod env;
pub mod f16;
pub mod fw;
pub mod idle;
pub mod json;
pub mod kg;
pub mod loader;
pub mod nnpu_format;
pub mod op;
pub mod power;
pub mod prof;
pub mod stream;
pub mod uapi;

/// Engine-wide result type; errors are human-readable strings.
pub type Res<T> = std::result::Result<T, String>;
