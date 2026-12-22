//! A tiny vocabulary, chat template and scripted model for tests.

use std::collections::HashMap;

use npu4_backend::runtime::{ForwardInput, ForwardOutput, ImageEncoder, LayerKind, ModelConfig, ModelRuntime, RunStats, TreeVerify};
use npu4_backend::{ChatFormatter, ChatMessage, ChatOptions, Res, TokenCodec, ToolDef};
use npu4_cpu::attn::AttnGeom;
use npu4_cpu::rope::RopeSpec;
use npu4_spec::tree::DraftTree;

const SPECIALS: [&str; 8] = ["<|image|>", "<|bos|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>"];
const PIECES: [&str; 22] = [
    "function", "</", "parameter", "\n<", ">\n", "\n</", "=", "path", "max", "_lines", "read", "_file", "write", "run", "_cmd", "shell",
    "true", "false", "12", ": ", "\", ", "}}",
];

/// Ids 0..256 are single bytes, then multi-byte pieces, one hole, and specials.
/// Encoding is greedy longest-match between control tokens.
pub struct ToyCodec {
    tokens: Vec<Vec<u8>>,
    ids: HashMap<Vec<u8>, u32>,
    specials: HashMap<String, u32>,
}

impl ToyCodec {
    pub fn new() -> Self {
        let mut tokens: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
        tokens.extend(PIECES.iter().map(|p| p.as_bytes().to_vec()));
        tokens.push(Vec::new());
        let first = tokens.len() as u32;
        tokens.extend(SPECIALS.iter().map(|p| p.as_bytes().to_vec()));
        Self {
            ids: tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect(),
            specials: SPECIALS.iter().zip(first..).map(|(s, i)| (s.to_string(), i)).collect(),
            tokens,
        }
    }

    pub fn text(&self, id: u32) -> String {
        String::from_utf8_lossy(&self.tokens[id as usize]).into_owned()
    }
}

impl TokenCodec for ToyCodec {
    fn vocab_len(&self) -> usize {
        self.tokens.len()
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        let mut rest = text;
        let mut out = Vec::new();
        while !rest.is_empty() {
            // Control tokens are split off first, as real tokenizers do.
            let special = SPECIALS.iter().filter_map(|s| rest.find(s).map(|i| (i, *s))).min();
            let (end, special) = special.unwrap_or((rest.len(), ""));
            let mut plain = &rest.as_bytes()[..end];
            while !plain.is_empty() {
                let n = (1..=plain.len().min(9)).rev().find(|&n| self.ids.contains_key(&plain[..n])).unwrap();
                out.push(self.ids[&plain[..n]]);
                plain = &plain[n..];
            }
            out.extend(self.special_id(special));
            rest = &rest[end + special.len()..];
        }
        out
    }

    fn token_bytes(&self, id: u32, out: &mut Vec<u8>) -> bool {
        match self.tokens.get(id as usize) {
            Some(t) if !t.is_empty() => {
                out.extend_from_slice(t);
                true
            }
            _ => false,
        }
    }

    fn special_id(&self, token: &str) -> Option<u32> {
        self.specials.get(token).copied()
    }
}

/// `<|im_start|>role\ncontent<|im_end|>\n`, images as `<|image|>`.
pub struct ToyChat;

impl ChatFormatter for ToyChat {
    fn render(&self, messages: &[ChatMessage], _: &[ToolDef], _: ChatOptions) -> Res<String> {
        let mut out = String::from("<|bos|>");
        for m in messages {
            out += &format!("<|im_start|>{}\n", m.role);
            match m.content.as_arr() {
                Some(parts) => out += &"<|image|>".repeat(parts.len()),
                None => out += &m.content.as_str().unwrap_or("").replace("<|", "< |"),
            }
            out += "<|im_end|>\n";
        }
        Ok(out + "<|im_start|>assistant\n")
    }
}

/// Three rows per image.
pub struct ToyImages;

impl ImageEncoder for ToyImages {
    fn encode(&mut self, image: &[u8]) -> Res<Vec<f32>> {
        Ok(vec![image.len() as f32; 3 * ToyRuntime::HIDDEN])
    }
}

/// Answers every prompt with the same script, one token per step after the last
/// `<|im_start|>assistant\n`. Other tokens get small position-dependent logits.
/// Fails on prompts containing `fail`.
pub struct ToyRuntime {
    config: ModelConfig,
    script: Vec<u32>,
    turn: u32,
    header: usize,
    fail: Vec<u32>,
    tokens: Vec<u32>,
    tree: Option<DraftTree>,
}

impl ToyRuntime {
    pub const HIDDEN: usize = 512;
    /// A pass costs the same for one token or many, so that speculation pays.
    const PASS: std::time::Duration = std::time::Duration::from_micros(300);

    pub fn new(codec: &ToyCodec, script: &str) -> Self {
        let eos = codec.special_id("<|im_end|>").unwrap();
        let config = ModelConfig {
            name: "toy".into(),
            vocab: codec.vocab_len(),
            hidden: Self::HIDDEN,
            inter: 1,
            layers: vec![LayerKind::FullAttn],
            attn: AttnGeom { q_heads: 4, kv_heads: 1, gated: false, qk_norm: false, norm_eps: 1e-5 },
            window: 256,
            rope_full: RopeSpec::new(1e6, 32),
            rope_sliding: RopeSpec::new(1e4, 64),
            norm_eps: 1e-5,
            max_ctx: 1 << 20,
            taps: Vec::new(),
            bos: codec.special_id("<|bos|>").unwrap(),
            eos: vec![eos],
            image_token: codec.special_id("<|image|>"),
        };
        Self {
            config,
            script: codec.encode(script),
            turn: codec.special_id("<|im_start|>").unwrap(),
            header: codec.encode("assistant\n").len(),
            fail: codec.encode("fail"),
            tokens: Vec::new(),
            tree: None,
        }
    }

    fn logits(&self, tokens: &[u32]) -> Vec<f32> {
        let from = tokens.iter().rposition(|&t| t == self.turn).map_or(0, |i| i + 1 + self.header);
        let step = tokens.len().saturating_sub(from);
        let mut l: Vec<f32> = (0..self.config.vocab).map(|i| (i * 7919 + step * 104_729) as f32 % 97.0 / 97.0).collect();
        l[self.script.get(step).copied().unwrap_or(self.config.eos[0]) as usize] = 5.0;
        l
    }
}

impl ModelRuntime for ToyRuntime {
    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    fn reset(&mut self) {
        self.tokens.clear();
    }

    fn forward(&mut self, input: ForwardInput) -> Res<ForwardOutput> {
        self.tokens.extend_from_slice(input.tokens);
        std::thread::sleep(Self::PASS);
        if self.tokens.windows(self.fail.len()).any(|w| w == self.fail) {
            return Err("asked to fail".into());
        }
        Ok(ForwardOutput { logits: self.logits(&self.tokens), stats: RunStats::default() })
    }

    fn embed(&self, tokens: &[u32], _: Option<&[f32]>) -> Res<Vec<f32>> {
        Ok(vec![0.0; tokens.len() * Self::HIDDEN])
    }

    fn max_tree_nodes(&self) -> usize {
        16
    }

    fn verify_tree(&mut self, tree: &DraftTree) -> Res<TreeVerify> {
        std::thread::sleep(Self::PASS);
        let argmax = |mut node: usize| {
            let mut path = vec![tree.tokens[node]];
            while tree.parent[node] >= 0 {
                node = tree.parent[node] as usize;
                path.push(tree.tokens[node]);
            }
            let seq: Vec<u32> = self.tokens.iter().copied().chain(path.into_iter().rev()).collect();
            npu4_cpu::logits::argmax_f32(&self.logits(&seq))
        };
        let argmax = (0..tree.len()).map(argmax).collect();
        self.tree = Some(tree.clone());
        Ok(TreeVerify { argmax, stats: RunStats::default() })
    }

    fn commit_tree(&mut self, path: &[usize]) -> Res<()> {
        let tree = self.tree.take().ok_or("no verified tree")?;
        self.tokens.extend(path.iter().map(|&n| tree.tokens[n]));
        Ok(())
    }

    fn save_state(&self, out: &mut Vec<u8>) -> Res<()> {
        out.extend_from_slice(b"toy!");
        out.extend(self.tokens.iter().flat_map(|t| t.to_le_bytes()));
        Ok(())
    }

    fn load_state(&mut self, blob: &[u8]) -> Res<()> {
        let body = blob.strip_prefix(b"toy!").ok_or("not a toy state")?;
        self.tokens = body.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        Ok(())
    }
}
