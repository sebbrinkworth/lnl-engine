//! Model registry. A new model crate adds its names here.

use std::path::Path;
use std::sync::Arc;

use model_lfm3::{DFlash2, Lfm3Chat, Lfm3Model, Offload, Shapes, Tokenizer, Variant};
use npu4_backend::runtime::ModelRuntime;
use npu4_backend::{ChatFormatter, DpuLinear, HostLinear, LinearBackend, Res, TokenCodec};
use npu4_core::nnpu_format::NnpuFile;

use crate::args::{Args, Backend};

fn open_pack(path: &Path) -> Res<NnpuFile> {
    NnpuFile::open(path).map_err(|e| format!("open {}: {e}", path.display()))
}

/// Load the model named on the command line onto `backend`.
pub fn load(args: &Args, backend: Backend) -> Res<Box<dyn ModelRuntime>> {
    let cfg = Variant::parse(&args.model)?.config();
    let weights = open_pack(&args.weights)?;
    let draft = args.draft.as_deref().map(open_pack).transpose()?;
    let linear: Box<dyn LinearBackend> = match backend {
        Backend::Npu => Box::new(DpuLinear::open()?),
        Backend::Cpu => Box::new(HostLinear::new()),
    };
    // SHAVE blocks or GPU attention plug in here.
    let offload = Offload::default();
    let max_ctx = cfg.max_ctx;
    let mut model = Lfm3Model::load(&weights, cfg, &Shapes::default(), linear, offload)?;
    if let Some(draft) = draft {
        model.attach_drafter(|t| Ok(Box::new(DFlash2::load(draft, t.linear, max_ctx)?)))?;
    }
    Ok(Box::new(model))
}

/// Tokenizer and chat template of the model named on the command line.
pub fn text(args: &Args, vocab: usize) -> Res<(Arc<dyn TokenCodec>, Arc<dyn ChatFormatter>)> {
    Variant::parse(&args.model)?;
    let path = args.tokenizer.as_deref().ok_or("--tokenizer is required")?;
    Ok((Arc::new(Tokenizer::load(path, vocab)?), Arc::new(Lfm3Chat)))
}
