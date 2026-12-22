//! The two released LFM3 text models. They share one architecture.

use npu4_backend::runtime::{LayerKind, ModelConfig};
use npu4_cpu::attn::AttnGeom;
use npu4_cpu::rope::RopeSpec;

/// Rows of the compiled matmuls. [`crate::Lfm3Model`] prefills with the largest.
pub const BUCKETS: [usize; 5] = [1, 8, 16, 32, 64];
/// Buckets of the LM head, which bound the size of draft trees.
pub const HEAD_BUCKETS: [usize; 4] = [1, 8, 16, 32];
/// The head is too wide for one job.
pub const HEAD_SEGMENTS: usize = 3;
/// Layers whose weights share one buffer.
pub const LAYERS_PER_GROUP: usize = 6;

/// Also the drafter's mask token.
pub const TOK_PAD: u32 = 124_893;
pub const TOK_BOS: u32 = 124_894;
pub const TOK_IM_END: u32 = 124_900;
pub const TOK_IMAGE: u32 = 125_030;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    /// LFM3-VL-2B: the text model of a vision-language model.
    Vl2b,
    /// LFM3-1.7B, text only.
    Text1_7b,
}

impl Variant {
    pub fn name(self) -> &'static str {
        match self {
            Variant::Vl2b => "lfm3-vl-2b",
            Variant::Text1_7b => "lfm3-1.7b",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        [Variant::Vl2b, Variant::Text1_7b]
            .into_iter()
            .find(|v| v.name() == s)
            .ok_or_else(|| format!("unknown model {s:?} (expected lfm3-vl-2b or lfm3-1.7b)"))
    }

    pub fn config(self) -> ModelConfig {
        // Attention every other layer from layer 2, full and sliding in turn.
        let kind = |i: usize| match i % 4 {
            2 => LayerKind::FullAttn,
            0 if i > 0 => LayerKind::SlidingAttn,
            _ => LayerKind::Conv,
        };
        let norm_eps = 1e-5;
        ModelConfig {
            name: self.name().to_string(),
            vocab: 128_000,
            hidden: 2048,
            inter: 7680,
            layers: (0..24).map(kind).collect(),
            attn: AttnGeom { q_heads: 16, kv_heads: 4, gated: true, qk_norm: true, norm_eps },
            window: 256,
            rope_full: RopeSpec::new(1e6, 32),
            rope_sliding: RopeSpec::new(1e4, 64),
            norm_eps,
            max_ctx: match self {
                Variant::Vl2b => 128_000,
                Variant::Text1_7b => 262_144,
            },
            taps: vec![2, 6, 10, 18, 22],
            bos: TOK_BOS,
            eos: vec![TOK_IM_END],
            image_token: (self == Variant::Vl2b).then_some(TOK_IMAGE),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_schedule() {
        let c = Variant::Vl2b.config();
        c.validate().unwrap();
        let of = |k| (0..24).filter(|&i| c.layers[i] == k).collect::<Vec<_>>();
        assert_eq!(of(LayerKind::FullAttn), [2, 6, 10, 14, 18, 22]);
        assert_eq!(of(LayerKind::SlidingAttn), [4, 8, 12, 16, 20]);
        assert_eq!(c.count(LayerKind::Conv), 13);
        assert_eq!((c.tap_dim(), c.attn.qkv_dim()), (10_240, 3088));
        assert_eq!(Variant::parse("lfm3-1.7b").unwrap().config().image_token, None);
        assert!(Variant::parse("gpt").is_err());
    }
}
