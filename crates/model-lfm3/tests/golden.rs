//! LFM3-VL-2B with its real weights on the CPU reference backend, against
//! activations recorded from the original float model. Needs no NPU, but about
//! 4 GB of memory:
//!
//! ```text
//! LNL_LFM3_PACK=lfm3-vl-2b-i8.nnpu LNL_LFM3_GOLDEN=weights/golden \
//!     cargo test --release -p model-lfm3 --test golden -- --ignored --nocapture
//! ```

use std::path::{Path, PathBuf};

use model_lfm3::dflash2::Trace;
use model_lfm3::{DFlash2, Lfm3Model, Offload, Shapes, Variant};
use npu4_backend::runtime::{DraftContext, Drafter, ForwardInput, ModelRuntime};
use npu4_backend::{HostLinear, LinearBackend, LmHead, Res};
use npu4_core::nnpu_format::NnpuFile;
use npu4_cpu::embed::EmbedTable;
use npu4_cpu::logits::argmax_f32;
use npu4_spec::tree::DraftTree;
use std::sync::{Arc, Mutex};

fn env(name: &str) -> PathBuf {
    std::env::var_os(name).unwrap_or_else(|| panic!("set {name}")).into()
}

fn words(dir: &Path, name: &str) -> Vec<[u8; 4]> {
    let data = std::fs::read(dir.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
    data.chunks_exact(4).map(|c| c.try_into().unwrap()).collect()
}

fn floats(dir: &Path, name: &str) -> Vec<f32> {
    words(dir, name).into_iter().map(f32::from_le_bytes).collect()
}

fn ids(dir: &Path, name: &str) -> Vec<u32> {
    words(dir, name).into_iter().map(u32::from_le_bytes).collect()
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(&x, &y)| x as f64 * y as f64).sum::<f64>();
    dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
}

/// Keeps the captured residuals.
struct Tap(Arc<Mutex<Vec<f32>>>);

impl Drafter for Tap {
    fn name(&self) -> &str {
        "tap"
    }
    fn observe(&mut self, _: DraftContext, _: usize, _: &[u32], taps: &[f32]) -> Res<()> {
        self.0.lock().unwrap().extend_from_slice(taps);
        Ok(())
    }
    fn draft(&mut self, _: DraftContext, _: u32, _: usize) -> Res<Option<DraftTree>> {
        Ok(None)
    }
    fn reset(&mut self) {
        self.0.lock().unwrap().clear();
    }
    fn save_state(&self, _: &mut Vec<u8>) -> Res<()> {
        Ok(())
    }
    fn load_state(&mut self, _: &[u8]) -> Res<()> {
        Ok(())
    }
}

#[test]
#[ignore = "needs the LFM3-VL-2B weights and golden activations"]
fn matches_the_float_model() {
    let dir = env("LNL_LFM3_GOLDEN");
    let weights = NnpuFile::open(env("LNL_LFM3_PACK")).unwrap();
    let shapes = Shapes { buckets: vec![1, 8], head_buckets: vec![1, 8], ..Shapes::default() };
    let mut m =
        Lfm3Model::load(&weights, Variant::Vl2b.config(), &shapes, Box::new(HostLinear::new()), Offload::default()).unwrap();
    let taps = Arc::new(Mutex::new(Vec::new()));
    m.attach_drafter(|_| Ok(Box::new(Tap(taps.clone())))).unwrap();

    let prompt = ids(&dir, "text_input_ids.i32.bin");
    let greedy = ids(&dir, "text_greedy_ids.i32.bin");
    let out = m.forward(ForwardInput::tokens(&prompt)).unwrap();
    let logits = cosine(&out.logits, &floats(&dir, "text_logits_last.f32.bin"));
    println!("logits cosine {logits:.6}");
    let dim = m.config().hidden;
    let (got, want) = (taps.lock().unwrap().clone(), floats(&dir, "text_taps_flat.f32.bin"));
    let layers = m.config().taps.clone();
    let mut worst: f64 = 1.0;
    for (i, layer) in layers.iter().enumerate() {
        let part = |v: &[f32]| -> Vec<f32> {
            v.chunks_exact(dim * layers.len()).flat_map(|row| row[i * dim..(i + 1) * dim].to_vec()).collect()
        };
        let c = cosine(&part(&got), &part(&want));
        println!("residual after layer {layer}: cosine {c:.6}");
        worst = worst.min(c);
    }
    assert!(logits > 0.98 && worst > 0.98);

    // Greedy continuation: one token at a time, then as one draft chain.
    let mut start = Vec::new();
    m.save_state(&mut start).unwrap();
    let first = argmax_f32(&out.logits);
    let mut got = vec![first];
    while got.len() < greedy.len() {
        let logits = m.forward(ForwardInput::tokens(&got[got.len() - 1..])).unwrap().logits;
        got.push(argmax_f32(&logits));
    }
    println!("greedy {got:?}\n  want {greedy:?}");
    assert_eq!(got, greedy);
    m.load_state(&start).unwrap();
    let tree = DraftTree::chain(first, &greedy[1..8]);
    let verified = m.verify_tree(&tree).unwrap().argmax;
    assert_eq!(verified[..7], greedy[1..8]);
}

/// The drafter alone, fed with the float model's residuals.
#[test]
#[ignore = "needs the LFM3-VL-2B and DFlash2 weights and golden activations"]
fn drafter_matches_the_float_model() {
    let dir = env("LNL_LFM3_GOLDEN");
    let target = NnpuFile::open(env("LNL_LFM3_PACK")).unwrap();
    let mut linear = HostLinear::new();
    let desc = target.tensor("token_embd.weight").unwrap();
    let embed =
        EmbedTable::new(2048, desc.row_stride(), target.data(desc).to_vec(), target.read_scales(desc).unwrap()).unwrap();
    let head = LmHead::load(&mut linear, &target, "output.weight", 2048, 128_000, 3, &[16]).unwrap();
    let mut d = DFlash2::load(NnpuFile::open(env("LNL_LFM3_DRAFT")).unwrap(), &mut linear, Offload::default(), 4096).unwrap();
    d.trace = Some(Trace::default());

    let prompt = ids(&dir, "text_input_ids.i32.bin");
    let taps = floats(&dir, "df_taps_flat.f32.bin");
    let anchor = ids(&dir, "df_block_tokens.i32.bin")[0];
    let linear: &mut dyn LinearBackend = &mut linear;
    d.observe(DraftContext { linear, embed: &embed, head: &head }, 0, &prompt, &taps).unwrap();
    let top = d.block(DraftContext { linear, embed: &embed, head: &head }, anchor).unwrap();
    let trace = d.trace.take().unwrap();
    for (name, got, least) in [
        ("df_fc_out", &trace.fc[..], 0.999),
        ("df_hidden_norm", &trace.hidden_norm, 0.999),
        ("df_ctx_kv", &trace.context, 0.999),
        ("df_block_hidden", d.hidden(), 0.99),
        ("df_selector_hp", d.pairs(), 0.99),
        ("df_selector_cm", &top.cm[1..], 0.99),
    ] {
        let want = floats(&dir, &format!("{name}.f32.bin"));
        let c = cosine(got, &want[want.len() - got.len()..]);
        println!("{name}: cosine {c:.6}");
        assert!(c > least, "{name}");
    }
    let tree = d.select(&top, anchor, 15).unwrap();
    println!("tree {:?}\n     {:?}", tree.tokens, tree.parent);
    let want = ids(&dir, "df_tree_token.i32.bin");
    let shared = tree.tokens.iter().filter(|t| want.contains(t)).count();
    println!("{shared} of {} nodes in the float model's tree", want.len());
    assert!(shared >= want.len() - 4);
}

/// Speculative decoding yields exactly the tokens of plain greedy decoding, in
/// fewer passes.
#[test]
#[ignore = "needs the LFM3-VL-2B and DFlash2 weights and golden activations"]
fn speculation_does_not_change_the_output() {
    let weights = NnpuFile::open(env("LNL_LFM3_PACK")).unwrap();
    let shapes = Shapes { buckets: vec![1, 8, 16], head_buckets: vec![1, 16], ..Shapes::default() };
    let cfg = Variant::Vl2b.config();
    let mut m = Lfm3Model::load(&weights, cfg, &shapes, Box::new(HostLinear::new()), Offload::default()).unwrap();
    let prompt = ids(&env("LNL_LFM3_GOLDEN"), "text_input_ids.i32.bin");
    const N: usize = 96;

    let mut plain = vec![argmax_f32(&m.forward(ForwardInput::tokens(&prompt)).unwrap().logits)];
    while plain.len() < N {
        let logits = m.forward(ForwardInput::tokens(&plain[plain.len() - 1..])).unwrap().logits;
        plain.push(argmax_f32(&logits));
    }

    let draft = NnpuFile::open(env("LNL_LFM3_DRAFT")).unwrap();
    let max_ctx = m.config().max_ctx;
    m.attach_drafter(|t| Ok(Box::new(DFlash2::load(draft, t.linear, Offload::default(), max_ctx)?))).unwrap();
    let mut out = vec![argmax_f32(&m.forward(ForwardInput::tokens(&prompt)).unwrap().logits)];
    let mut rounds = 0;
    while out.len() < N {
        let tree = m.draft(out[out.len() - 1], 16).unwrap().unwrap();
        let argmax = m.verify_tree(&tree).unwrap().argmax;
        let path = tree.accept_greedy(&argmax);
        m.commit_tree(&path).unwrap();
        out.extend(path[1..].iter().map(|&n| tree.tokens[n]));
        out.push(argmax[path[path.len() - 1]]);
        rounds += 1;
    }
    println!("{} tokens in {rounds} rounds: {:.2} per round", out.len() - 1, (out.len() - 1) as f64 / rounds as f64);
    assert_eq!(out[..N], plain[..]);
    assert!(rounds < N / 2);
}
