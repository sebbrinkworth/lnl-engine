use super::*;
use npu4_backend::testkit::{noise, PackBuilder};
use npu4_backend::{HostAttention, HostBlocks, HostLinear, LmHead, QuantFormat};
use npu4_core::kg::Quant;
use npu4_cpu::embed::EmbedTable;

const VOCAB: usize = 64;
const INTER: usize = 64;

/// A one-layer drafter with random weights and the parts it borrows. The mask
/// token lies outside the tiny vocabulary and embeds as zeros.
fn setup_with(offload: Offload) -> (HostLinear, EmbedTable, LmHead, DFlash2) {
    let mut p = PackBuilder::new();
    let mut seed = 40;
    let mut w = |n: usize, scale: f32| -> Vec<f32> {
        seed += 1;
        noise(n, seed).into_iter().map(|v| v * scale).collect()
    };
    let i8 = QuantFormat { quant: Quant::I8, h64: false };
    let i4 = QuantFormat { quant: Quant::I4, h64: true };
    for (name, n, k, format) in [
        ("fc_0.weight", HIDDEN, HALF, i8),
        ("fc_1.weight", HIDDEN, HALF, i8),
        ("ctx_kv.weight", LAYER_KV, HIDDEN, i4),
        ("selector.hidden_projection.weight", RANK, HIDDEN, i8),
        ("blk.0.attn_kernel_proj.weight", KERNEL, HIDDEN, i8),
        ("blk.0.attn_qkv", GEOM.qkv_dim(), HIDDEN, i4),
        ("blk.0.attn_output.weight", HIDDEN, HIDDEN, i8),
        ("blk.0.mlp_kernel_proj.weight", KERNEL, HIDDEN, i8),
        ("blk.0.ffn_up_exps.weight", 2 * INTER, HIDDEN, i4),
        ("blk.0.ffn_down_exps.weight", HIDDEN, INTER, i4),
        ("output.weight", VOCAB, HIDDEN, i8),
    ] {
        p.matrix(name, n, k, format, &w(n * k, 0.05));
    }
    for (name, rows, cols) in [
        ("hidden_norm.weight", 1, HIDDEN),
        ("output_norm.weight", 1, HIDDEN),
        ("blk.0.input_layernorm.weight", 1, HIDDEN),
        ("blk.0.post_attention_layernorm.weight", 1, HIDDEN),
        ("blk.0.attn_q_norm.weight", 1, HEAD_DIM),
        ("blk.0.attn_k_norm.weight", 1, HEAD_DIM),
        ("blk.0.attn_base_kernel", 4, HIDDEN),
        ("blk.0.mlp_base_kernel", 4, HIDDEN),
        ("selector.predecessor_codebook", VOCAB, RANK),
        ("selector.successor_codebook", VOCAB, RANK),
    ] {
        p.floats(name, rows, cols, &w(rows * cols, 1.0));
    }
    p.embedding("token_embd.weight", VOCAB, HIDDEN, &w(VOCAB * HIDDEN, 1.0));
    let file = p.open("dflash2");
    let mut linear = HostLinear::new();
    let embed = PackBuilder::read_embedding(&file, "token_embd.weight");
    let head = LmHead::load(&mut linear, &file, "output.weight", HIDDEN, VOCAB, 1, &[BLOCK]).unwrap();
    let drafter = DFlash2::load(file, &mut linear, offload, 4096).unwrap();
    (linear, embed, head, drafter)
}

fn setup() -> (HostLinear, EmbedTable, LmHead, DFlash2) {
    setup_with(Offload::default())
}

/// Whole spans on a block backend draft what single matmuls draft.
#[test]
fn blocks_equal_single_stages() {
    let taps = noise(20 * 2 * HALF, 7);
    let run = |(mut linear, embed, head, mut d): (HostLinear, EmbedTable, LmHead, DFlash2)| {
        d.observe(DraftContext { linear: &mut linear, embed: &embed, head: &head }, 0, &[3; 20], &taps).unwrap();
        let tree = d.draft(DraftContext { linear: &mut linear, embed: &embed, head: &head }, 9, 16).unwrap().unwrap();
        (tree, d.hidden().to_vec(), d.blocks.is_some())
    };
    let (tree, hidden, blocks) = run(setup());
    assert!(!blocks);
    let got = run(setup_with(Offload { blocks: Some(Box::new(HostBlocks::new(HostLinear::new()))), attention: None }));
    assert!(got.2);
    // Blocks see the first input in f16, so close scores may swap places.
    assert_eq!(got.0.tokens[..4], tree.tokens[..4]);
    let diff = got.1.iter().zip(&hidden).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    assert!(diff < 0.05, "{diff}");
}

#[test]
fn offloaded_attention_is_close() {
    if !has_partial_sums() {
        return;
    }
    let taps = noise(200 * 2 * HALF, 7);
    let attention = HostAttention::new(64, 16);
    let calls = attention.calls.clone();
    let run = |(mut linear, embed, head, mut d): (HostLinear, EmbedTable, LmHead, DFlash2)| {
        d.observe(DraftContext { linear: &mut linear, embed: &embed, head: &head }, 0, &[3; 200], &taps).unwrap();
        d.draft(DraftContext { linear: &mut linear, embed: &embed, head: &head }, 9, 16).unwrap().unwrap();
        d.hidden().to_vec()
    };
    let (plain, got) = (run(setup()), run(setup_with(Offload { blocks: None, attention: Some(Box::new(attention)) })));
    assert_eq!(*calls.lock().unwrap(), [(BLOCK, 128)]);
    let diff = got.iter().zip(&plain).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    assert!(diff > 0.0 && diff < 0.05, "{diff}");
}

#[test]
fn context_does_not_depend_on_how_it_arrives() {
    let (mut linear, embed, head, mut d) = setup();
    let taps = noise(90 * 2 * HALF, 7);
    let tokens = vec![3u32; 90];
    let mut run = |d: &mut DFlash2, splits: &[usize]| {
        d.reset();
        let mut pos = 0;
        for &n in splits {
            let ctx = DraftContext { linear: &mut linear, embed: &embed, head: &head };
            d.observe(ctx, pos, &tokens[pos..pos + n], &taps[pos * 2 * HALF..(pos + n) * 2 * HALF]).unwrap();
            pos += n;
        }
        let ctx = DraftContext { linear: &mut linear, embed: &embed, head: &head };
        let tree = d.draft(ctx, 9, 16).unwrap().unwrap();
        (tree, d.hidden().to_vec())
    };
    let (tree, hidden) = run(&mut d, &[90]);
    assert_eq!((tree.len(), tree.tokens[0]), (16, 9));
    assert!(tree.tokens.iter().all(|&t| (t as usize) < VOCAB));
    assert_eq!(run(&mut d, &[1, 9, 40, 40]), (tree.clone(), hidden.clone()));
    let other = run(&mut d, &[50]).1;
    assert_ne!(other, hidden, "the context must matter");

    // Save, restore into a fresh drafter, draft the same.
    run(&mut d, &[90]);
    let mut blob = Vec::new();
    d.save_state(&mut blob).unwrap();
    d.reset();
    d.load_state(&blob).unwrap();
    assert_eq!(d.len(), 90);
    let ctx = DraftContext { linear: &mut linear, embed: &embed, head: &head };
    assert_eq!(d.draft(ctx, 9, 16).unwrap().unwrap(), tree);
    assert!(d.load_state(&blob[..blob.len() - 1]).is_err());
    assert_eq!(d.len(), 0);
}

#[test]
fn misuse_is_an_error() {
    let (mut linear, embed, head, mut d) = setup();
    let taps = vec![0.5; 2 * HALF];
    macro_rules! ctx {
        () => {
            DraftContext { linear: &mut linear, embed: &embed, head: &head }
        };
    }
    assert!(d.observe(ctx!(), 1, &[3], &taps).is_err(), "gap");
    assert!(d.observe(ctx!(), 0, &[3, 4], &taps).is_err(), "missing residuals");
    assert_eq!(d.draft(ctx!(), 3, 1), Ok(None));
}
