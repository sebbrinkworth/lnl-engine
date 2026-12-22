//! A tiny random LFM3 on the CPU reference backend.

use super::*;
use npu4_backend::testkit::{noise, PackBuilder};
use npu4_backend::{HostAttention, HostBlocks, HostLinear, QuantFormat};
use npu4_core::kg::Quant;
use npu4_cpu::attn::AttnGeom;
use npu4_cpu::logits::argmax_f32;
use npu4_cpu::rope::RopeSpec;

const VOCAB: usize = 96;

fn config() -> ModelConfig {
    use LayerKind::{Conv, FullAttn, SlidingAttn};
    ModelConfig {
        name: "tiny".into(),
        vocab: VOCAB,
        hidden: 512,
        inter: 128,
        layers: vec![Conv, FullAttn, Conv, SlidingAttn],
        attn: AttnGeom { q_heads: 4, kv_heads: 1, gated: true, qk_norm: true, norm_eps: 1e-5 },
        window: 16,
        rope_full: RopeSpec::new(1e6, 32),
        rope_sliding: RopeSpec::new(1e4, 64),
        norm_eps: 1e-5,
        max_ctx: 5000,
        taps: vec![1, 2],
        bos: 0,
        eos: vec![1],
        image_token: Some(2),
    }
}

fn pack(cfg: &ModelConfig) -> NnpuFile {
    let (h, inter) = (cfg.hidden, cfg.inter);
    let mut p = PackBuilder::new();
    let mut seed = 0;
    let mut weights = |n: usize, scale: f32| -> Vec<f32> {
        seed += 1;
        noise(n, seed).iter().map(|v| v * scale).collect()
    };
    let i8 = QuantFormat { quant: Quant::I8, h64: false };
    let i4 = QuantFormat { quant: Quant::I4, h64: true };
    for (i, kind) in cfg.layers.iter().enumerate() {
        let name = |s: &str| format!("blk.{i}.{s}");
        for norm in ["operator_norm", "post_operator_norm", "ffn_norm", "post_ffn_norm"] {
            let w: Vec<f32> = weights(h, 0.3).iter().map(|v| v + 1.0).collect();
            p.floats(&name(&format!("{norm}.weight")), 1, h, &w);
        }
        if *kind == LayerKind::Conv {
            p.matrix(&name("ssm_in.weight"), 3 * h, h, i4, &weights(3 * h * h, 0.1));
            p.matrix(&name("ssm_out.weight"), h, h, i8, &weights(h * h, 0.1));
            p.floats(&name("conv1d.weight"), h, CONV_KERNEL, &weights(h * CONV_KERNEL, 1.0));
        } else {
            let n = cfg.attn.qkv_dim();
            p.matrix(&name("attn_qkv"), n, h, i4, &weights(n * h, 0.1));
            p.matrix(&name("attn_output.weight"), h, h, i8, &weights(h * h, 0.1));
            for q in ["attn_q_norm.weight", "attn_k_norm.weight"] {
                p.floats(&name(q), 1, 128, &weights(128, 1.0));
            }
        }
        p.matrix(&name("ffn_up_exps.weight"), 2 * inter, h, i4, &weights(2 * inter * h, 0.1));
        p.matrix(&name("ffn_down_exps.weight"), h, inter, i4, &weights(h * inter, 0.1));
    }
    p.floats("output_norm.weight", 1, h, &weights(h, 1.0));
    p.embedding("token_embd.weight", VOCAB, h, &weights(VOCAB * h, 1.0));
    p.matrix("output.weight", VOCAB, h, i8, &weights(VOCAB * h, 0.1));
    p.open("lfm3")
}

fn shapes() -> Shapes {
    Shapes { buckets: vec![1, 4, 16], head_buckets: vec![1, 4, 8], head_segments: 2 }
}

fn model_with(offload: Offload) -> Lfm3Model {
    let cfg = config();
    Lfm3Model::load(&pack(&cfg), cfg, &shapes(), Box::new(HostLinear::new()), offload).unwrap()
}

fn model() -> Lfm3Model {
    model_with(Offload::default())
}

fn prompt(n: usize) -> Vec<u32> {
    // Stays clear of the image token.
    (0..n as u32).map(|i| 3 + i * 7919 % (VOCAB as u32 - 3)).collect()
}

fn forward(m: &mut Lfm3Model, tokens: &[u32]) -> Vec<f32> {
    m.forward(ForwardInput::tokens(tokens)).unwrap().logits
}

/// One token at a time.
fn stepwise(m: &mut Lfm3Model, tokens: &[u32]) -> Vec<f32> {
    tokens.iter().map(|&t| forward(m, &[t])).last().unwrap()
}

/// For passes that group rows differently. The VNNI attention kernel quantizes
/// the query of a row that is alone in its group (up to 512 keys) in two 8-bit
/// terms, and in one term otherwise. All other arithmetic is independent of the
/// grouping, so without VNNI results are equal.
fn assert_close(a: &[f32], b: &[f32], what: &str) {
    if !npu4_cpu::simd::has_avxvnni_int8() {
        assert!(a == b, "{what}");
        return;
    }
    assert_eq!(a.len(), b.len());
    let diff = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max);
    let size = a.iter().fold(0f32, |m, v| m.max(v.abs()));
    assert!(diff <= size * 1e-2, "{what}: difference {diff} at magnitude {size}");
}

fn saved(m: &Lfm3Model) -> Vec<u8> {
    let mut out = Vec::new();
    m.save_state(&mut out).unwrap();
    out
}

/// Every chunking of a prompt gives the same logits, padded chunks included.
#[test]
fn chunking_does_not_change_results() {
    let mut m = model();
    let tokens = prompt(53);
    let want = stepwise(&mut m, &tokens);
    assert!(want.iter().any(|v| v.abs() > 1e-3));
    let next = forward(&mut m, &[7]);
    for split in [1usize, 2, 3, 5, 15, 16, 17, 53] {
        m.reset();
        let mut got = Vec::new();
        for c in tokens.chunks(split) {
            got = forward(&mut m, c);
        }
        assert_close(&got, &want, &format!("chunks of {split}"));
        assert_close(&forward(&mut m, &[7]), &next, "following token");
        assert_eq!(m.tokens().len(), 54);
    }
}

#[test]
fn trees_only_use_rows_fused_like_single_ones() {
    let with = |rows: &[usize]| {
        let blocks = HostBlocks::new(HostLinear::new()).with_rows(rows);
        model_with(Offload { blocks: Some(Box::new(blocks)), attention: None })
    };
    let buckets = |rows: &[usize]| with(rows).tree_buckets().collect::<Vec<_>>();
    assert_eq!(model().tree_buckets().collect::<Vec<_>>(), [1, 4, 16]);
    assert_eq!(buckets(&[1, 4, 16]), [1, 4, 16]);
    assert_eq!(buckets(&[1, 16]), [1, 16]);
    assert_eq!(buckets(&[4]), [1, 16]);
    // The LM head takes 8 rows.
    assert_eq!([with(&[1, 4]).max_tree_nodes(), with(&[1, 16]).max_tree_nodes()], [4, 8]);
}

/// Port of the hardware test of the same name, on the reference backend.
#[test]
fn stagger_prefill_pair_matches_non_staggered() {
    let mut m = model();
    let tokens = prompt(STAGGER_MIN + 37);
    m.set_stagger(false);
    let want = forward(&mut m, &tokens);
    let state = saved(&m);
    m.set_stagger(true);
    m.reset();
    assert_eq!(forward(&mut m, &tokens), want);
    assert!(saved(&m) == state, "states differ");
}

#[test]
fn block_backend_matches_stages() {
    let mut plain = model();
    let blocks: Box<dyn LayerBlockBackend> = Box::new(HostBlocks::new(HostLinear::new()));
    let mut fused = model_with(Offload { blocks: Some(blocks), attention: None });
    let tokens = prompt(STAGGER_MIN + 21);
    assert_eq!(forward(&mut fused, &tokens), forward(&mut plain, &tokens));
    let tree = tree();
    assert_eq!(fused.verify_tree(&tree).unwrap().argmax, plain.verify_tree(&tree).unwrap().argmax);
    for m in [&mut fused, &mut plain] {
        m.commit_tree(&[0, 2, 4]).unwrap();
    }
    assert!(saved(&fused) == saved(&plain));
}

/// A chunk that crosses the position where rows start to split their keys
/// elsewhere computes each row as any other chunking does.
#[test]
fn chunks_across_an_offload_boundary_replay_exactly() {
    if !has_partial_sums() {
        return;
    }
    let mut cfg = config();
    // Sliding layers round single rows differently, see `assert_close`.
    cfg.layers[3] = LayerKind::FullAttn;
    let offload = Offload { blocks: None, attention: Some(Box::new(HostAttention::new(64, 4))) };
    let mut m = Lfm3Model::load(&pack(&cfg), cfg, &shapes(), Box::new(HostLinear::new()), offload).unwrap();
    let tokens = prompt(290);
    // From here on every row has an offloaded part.
    forward(&mut m, &tokens[..150]);
    let start = saved(&m);
    let want = stepwise(&mut m, &tokens[150..]);
    let state = saved(&m);
    for split in [2usize, 3, 7, 13, 16, 140] {
        m.load_state(&start).unwrap();
        let got = tokens[150..].chunks(split).map(|c| forward(&mut m, c)).last().unwrap();
        assert!(got == want, "chunks of {split}");
        assert!(saved(&m) == state, "state after chunks of {split}");
    }
}

/// Splitting the keys changes rounding only, and all ways to compute a row
/// split them alike: trees across a block boundary, too, equal decoding.
#[test]
fn offloaded_attention_is_close_and_independent_of_batching() {
    if !has_partial_sums() {
        return;
    }
    let attention = HostAttention::new(64, 4);
    let calls = attention.calls.clone();
    let mut m = model_with(Offload { blocks: None, attention: Some(Box::new(attention)) });
    let mut plain = model();
    let tokens = prompt(300);
    let (a, b) = (forward(&mut m, &tokens), forward(&mut plain, &tokens));
    let diff = a.iter().zip(&b).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    assert!(a != b && diff < 0.02, "{diff}");
    let tree = tree();
    // The root splits like the prompt's last rows, or deeper nodes differ.
    for (len, keys) in [(300, vec![192]), (318, vec![192, 256])] {
        m.reset();
        forward(&mut m, &prompt(len));
        let before = saved(&m);
        calls.lock().unwrap().clear();
        let got = m.verify_tree(&tree).unwrap().argmax;
        let expected: Vec<_> = keys.iter().flat_map(|&k| [(4, k), (2, k)]).collect();
        assert_eq!(*calls.lock().unwrap(), expected);
        m.commit_tree(&[0, 2, 4, 5]).unwrap();
        let committed = saved(&m);
        m.load_state(&before).unwrap();
        for node in [0, 2, 4, 5] {
            assert_eq!(argmax_f32(&forward(&mut m, &[tree.tokens[node]])) as u32, got[node] as u32);
        }
        assert!(saved(&m) == committed);
    }
}

///   0 ─ 1 ─ 3
///   └── 2 ─ 4 ─ 5
fn tree() -> DraftTree {
    let mut t = DraftTree::new(10);
    let a = t.push(0, 11, 0.0);
    let b = t.push(0, 12, 0.0);
    t.push(a, 13, 0.0);
    let c = t.push(b, 14, 0.0);
    t.push(c, 15, 0.0);
    t
}

/// Each node sees exactly its ancestors, verification leaves no trace, and
/// committing a path equals having decoded it.
#[test]
fn tree_verification_equals_sequential_decoding() {
    let mut m = model();
    // Below, at and beyond the sliding window.
    for len in [3, 15, 40] {
        let base = prompt(len);
        m.reset();
        forward(&mut m, &base);
        let before = saved(&m);
        let tree = tree();
        let got = m.verify_tree(&tree).unwrap().argmax;
        assert!(saved(&m) == before, "verification changed the state");
        for (node, &got) in got.iter().enumerate() {
            let mut path = vec![node];
            while tree.parent[path[0]] >= 0 {
                path.insert(0, tree.parent[path[0]] as usize);
            }
            let tokens: Vec<u32> = path.iter().map(|&n| tree.tokens[n]).collect();
            m.load_state(&before).unwrap();
            let logits = stepwise(&mut m, &tokens);
            assert_eq!(got, npu4_cpu::logits::argmax_f32(&logits), "node {node} after {len} tokens");
            let sequential = forward(&mut m, &[20, 21]);

            m.load_state(&before).unwrap();
            m.verify_tree(&tree).unwrap();
            m.commit_tree(&path).unwrap();
            assert_eq!(m.tokens(), [&base[..], &tokens].concat());
            assert_close(&forward(&mut m, &[20, 21]), &sequential, &format!("after committing {path:?}"));
        }
    }
}

#[test]
fn trees_are_checked() {
    let mut m = model();
    forward(&mut m, &[3, 4]);
    assert!(m.commit_tree(&[0]).is_err(), "nothing verified");
    m.verify_tree(&tree()).unwrap();
    assert!(m.commit_tree(&[0, 3]).is_err(), "3 is not a child of the root");
    m.verify_tree(&tree()).unwrap();
    m.commit_tree(&[0]).unwrap();
    assert!(m.commit_tree(&[0]).is_err(), "committed twice");
    m.verify_tree(&tree()).unwrap();
    forward(&mut m, &[5]);
    assert!(m.commit_tree(&[0]).is_err(), "the sequence moved on");
    assert!(m.verify_tree(&DraftTree::chain(3, &[4; 8])).is_err(), "nine nodes, eight rows");
}

#[test]
fn state_round_trip_and_rejection() {
    let mut m = model();
    let tokens = prompt(4500);
    forward(&mut m, &tokens);
    let blob = saved(&m);
    let want = forward(&mut m, &[9]);
    let mut fresh = model();
    fresh.load_state(&blob).unwrap();
    assert_eq!(fresh.tokens(), tokens);
    assert_eq!(forward(&mut fresh, &[9]), want);
    for bad in [&blob[..blob.len() - 1], &blob[1..], b"", &[&blob[..], b"x"].concat()] {
        assert!(fresh.load_state(bad).is_err());
    }
    // An error leaves nothing that a reset does not clear.
    fresh.reset();
    m.reset();
    assert_eq!(forward(&mut fresh, &[5, 6]), forward(&mut m, &[5, 6]));
}

#[test]
fn bad_input_is_an_error() {
    let mut m = model();
    let mut run = |tokens: &[u32], embeds: Option<&[f32]>| m.forward(ForwardInput { tokens, embeds }).map(|o| o.logits.len());
    assert!(run(&[], None).is_err());
    assert!(run(&[VOCAB as u32], None).is_err());
    assert!(run(&[1, 3], Some(&[0.0; 512])).is_err());
    assert!(run(&prompt(5001), None).is_err());
    assert_eq!(run(&[3], None), Ok(VOCAB));
}

#[test]
fn image_rows_replace_placeholders_in_order() {
    let mut m = model();
    let tokens = [3, 2, 4, 2];
    let rows: Vec<f32> = noise(2 * 512, 99);
    let e = m.embed(&tokens, Some(&rows)).unwrap();
    assert_eq!((&e[512..1024], &e[1536..]), (&rows[..512], &rows[512..]));
    assert_eq!(e[..512], m.embed(&[3], None).unwrap());
    assert!(m.embed(&tokens, Some(&rows[..512])).is_err());
    assert!(m.embed(&[3], Some(&rows)).is_err());
    let with = m.forward(ForwardInput { tokens: &tokens, embeds: Some(&e) }).unwrap().logits;
    m.reset();
    assert_ne!(with, forward(&mut m, &tokens));
}

/// Records what a drafter is told.
#[derive(Default)]
struct Recorder {
    seen: std::sync::Arc<std::sync::Mutex<(Vec<u32>, Vec<f32>)>>,
}

impl Drafter for Recorder {
    fn name(&self) -> &str {
        "recorder"
    }
    fn observe(&mut self, _: DraftContext, pos: usize, tokens: &[u32], taps: &[f32]) -> Res<()> {
        let mut seen = self.seen.lock().unwrap();
        assert_eq!((seen.0.len(), taps.len()), (pos, tokens.len() * 1024));
        seen.0.extend_from_slice(tokens);
        seen.1.extend_from_slice(taps);
        Ok(())
    }
    fn draft(&mut self, _: DraftContext, root: u32, max_nodes: usize) -> Res<Option<DraftTree>> {
        Ok(Some(DraftTree::chain(root, &vec![root; max_nodes - 1])))
    }
    fn reset(&mut self) {
        *self.seen.lock().unwrap() = Default::default();
    }
    fn save_state(&self, out: &mut Vec<u8>) -> Res<()> {
        out.push(42);
        Ok(())
    }
    fn load_state(&mut self, blob: &[u8]) -> Res<()> {
        if blob == [42] { Ok(()) } else { Err("bad drafter state".into()) }
    }
}

#[test]
fn drafters_see_every_committed_token_once() {
    let tokens = [prompt(STAGGER_MIN + 5), vec![10, 12, 14]].concat();
    let run = |stagger: bool, tree_commit: bool| {
        let recorder = Recorder::default();
        let seen = recorder.seen.clone();
        let mut m = model();
        m.attach_drafter(|_| Ok(Box::new(recorder))).unwrap();
        m.set_stagger(stagger);
        if tree_commit {
            forward(&mut m, &tokens[..tokens.len() - 3]);
            m.verify_tree(&tree()).unwrap();
            m.commit_tree(&[0, 2, 4]).unwrap();
        } else {
            forward(&mut m, &tokens);
        }
        assert_eq!(m.draft(5, 100).unwrap().unwrap().len(), 8);
        let blob = saved(&m);
        m.load_state(&blob).unwrap();
        assert!(model().load_state(&blob).is_err(), "drafter state must not be ignored");
        // `load_state` reset the recorder; rerun for the values.
        m.reset();
        forward(&mut m, &tokens);
        let out = seen.lock().unwrap().clone();
        assert_eq!(out.0, tokens);
        out.1
    };
    let want = run(false, false);
    assert!(want.iter().any(|v| *v != 0.0));
    assert_eq!(run(true, false), want);
    run(true, true);
}
