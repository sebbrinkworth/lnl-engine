//! What servers and speculative decoders need from a model.

use npu4_cpu::attn::AttnGeom;
use npu4_cpu::embed::EmbedTable;
use npu4_cpu::rope::RopeSpec;
use npu4_spec::tree::DraftTree;

use crate::head::LmHead;
use crate::linear::LinearBackend;
use crate::Res;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    /// Gated short convolution.
    Conv,
    /// Attention over the whole context.
    FullAttn,
    /// Attention over the last [`ModelConfig::window`] tokens.
    SlidingAttn,
}

/// Architecture of a hybrid convolution/attention decoder.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelConfig {
    pub name: String,
    pub vocab: usize,
    pub hidden: usize,
    /// SwiGLU inner width.
    pub inter: usize,
    pub layers: Vec<LayerKind>,
    pub attn: AttnGeom,
    pub window: usize,
    pub rope_full: RopeSpec,
    pub rope_sliding: RopeSpec,
    pub norm_eps: f32,
    pub max_ctx: usize,
    /// Layers whose output residual is captured for a drafter, ascending.
    pub taps: Vec<usize>,
    pub bos: u32,
    /// Tokens that end a turn.
    pub eos: Vec<u32>,
    /// Placeholder replaced by projected image rows, for multimodal models.
    pub image_token: Option<u32>,
}

impl ModelConfig {
    pub fn count(&self, kind: LayerKind) -> usize {
        self.layers.iter().filter(|&&k| k == kind).count()
    }

    /// Ordinal of layer `li` among the layers of its kind.
    pub fn ordinal(&self, li: usize) -> usize {
        self.layers[..li].iter().filter(|&&k| k == self.layers[li]).count()
    }

    /// Values captured per token when taps are on.
    pub fn tap_dim(&self) -> usize {
        self.taps.len() * self.hidden
    }

    pub fn validate(&self) -> Res<()> {
        self.attn.validate()?;
        if self.attn.q_dim() != self.hidden {
            return Err(format!("{}: query width {} != hidden {}", self.name, self.attn.q_dim(), self.hidden));
        }
        if self.layers.is_empty() || self.vocab == 0 || self.inter == 0 {
            return Err(format!("{}: empty architecture", self.name));
        }
        if !self.window.is_power_of_two() {
            return Err(format!("{}: window {} is not a power of two", self.name, self.window));
        }
        if self.taps.windows(2).any(|w| w[0] >= w[1]) || self.taps.last().is_some_and(|&t| t >= self.layers.len()) {
            return Err(format!("{}: bad tap layers {:?}", self.name, self.taps));
        }
        Ok(())
    }
}

/// Wall-clock milliseconds of one or more passes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RunStats {
    /// Backend jobs, submit to completion, LM head excluded.
    pub npu_ms: f64,
    pub embed_ms: f64,
    pub conv_ms: f64,
    pub attn_ms: f64,
    pub norm_ms: f64,
    pub mlp_ms: f64,
    pub head_npu_ms: f64,
    pub head_cpu_ms: f64,
    pub total_ms: f64,
}

impl RunStats {
    pub fn add(&mut self, o: &RunStats) {
        self.npu_ms += o.npu_ms;
        self.embed_ms += o.embed_ms;
        self.conv_ms += o.conv_ms;
        self.attn_ms += o.attn_ms;
        self.norm_ms += o.norm_ms;
        self.mlp_ms += o.mlp_ms;
        self.head_npu_ms += o.head_npu_ms;
        self.head_cpu_ms += o.head_cpu_ms;
        self.total_ms += o.total_ms;
    }

    /// Host work outside backend jobs.
    pub fn cpu_ms(&self) -> f64 {
        self.embed_ms + self.conv_ms + self.attn_ms + self.norm_ms + self.mlp_ms + self.head_cpu_ms
    }
}

/// Wall-clock milliseconds a drafter spent since they were last taken.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DraftStats {
    /// Conditioning on committed tokens: backend jobs, and everything.
    pub context_npu_ms: f64,
    pub context_ms: f64,
    /// Drafting: backend jobs without attention and LM head.
    pub npu_ms: f64,
    pub attn_ms: f64,
    pub head_npu_ms: f64,
    pub head_cpu_ms: f64,
    pub select_ms: f64,
    pub draft_ms: f64,
}

impl DraftStats {
    pub fn add(&mut self, o: &DraftStats) {
        self.context_npu_ms += o.context_npu_ms;
        self.context_ms += o.context_ms;
        self.npu_ms += o.npu_ms;
        self.attn_ms += o.attn_ms;
        self.head_npu_ms += o.head_npu_ms;
        self.head_cpu_ms += o.head_cpu_ms;
        self.select_ms += o.select_ms;
        self.draft_ms += o.draft_ms;
    }
}

/// Tokens to append to the live sequence.
#[derive(Clone, Copy, Debug)]
pub struct ForwardInput<'a> {
    pub tokens: &'a [u32],
    /// Input rows `[tokens, hidden]` to use instead of token embeddings.
    pub embeds: Option<&'a [f32]>,
}

impl<'a> ForwardInput<'a> {
    pub fn tokens(tokens: &'a [u32]) -> Self {
        Self { tokens, embeds: None }
    }
}

#[derive(Clone, Debug, Default)]
pub struct ForwardOutput {
    /// Logits after the last token, `[vocab]`.
    pub logits: Vec<f32>,
    pub stats: RunStats,
}

#[derive(Clone, Debug, Default)]
pub struct TreeVerify {
    /// The target's greedy next token after every node.
    pub argmax: Vec<u32>,
    pub stats: RunStats,
}

/// A loaded model with one live sequence.
///
/// After an error the sequence state is unspecified; call
/// [`reset`](Self::reset) or [`load_state`](Self::load_state).
pub trait ModelRuntime: Send {
    fn config(&self) -> &ModelConfig;

    /// Committed tokens. Their count is the next position.
    fn tokens(&self) -> &[u32];

    /// Forget the sequence.
    fn reset(&mut self);

    /// Append tokens and return the logits after the last one.
    fn forward(&mut self, input: ForwardInput) -> Res<ForwardOutput>;

    /// Embed `tokens`, replacing image placeholders by the rows of `images`
    /// (`[placeholders, hidden]`). The result feeds [`ForwardInput::embeds`].
    fn embed(&self, tokens: &[u32], images: Option<&[f32]>) -> Res<Vec<f32>>;

    /// Largest draft tree, root included, [`verify_tree`](Self::verify_tree)
    /// accepts; `0` when speculation is not supported.
    fn max_tree_nodes(&self) -> usize {
        0
    }

    /// Run a draft tree against the committed sequence without changing it. The
    /// root is the next token, already chosen but not yet forwarded.
    fn verify_tree(&mut self, tree: &DraftTree) -> Res<TreeVerify> {
        let _ = tree;
        Err(format!("{} does not support tree verification", self.config().name))
    }

    /// Commit a root path of the tree just verified. Nothing is recomputed.
    fn commit_tree(&mut self, path: &[usize]) -> Res<()> {
        let _ = path;
        Err(format!("{} does not support tree verification", self.config().name))
    }

    /// Propose a tree of at most `max_nodes` rooted at `root` with a drafter
    /// trained for this model. `None`: no drafter, use lookup drafting.
    fn draft(&mut self, root: u32, max_nodes: usize) -> Res<Option<DraftTree>> {
        let _ = (root, max_nodes);
        Ok(None)
    }

    /// Time spent by the drafter since the last call.
    fn take_draft_stats(&mut self) -> DraftStats {
        DraftStats::default()
    }

    /// Serialise the sequence state for prefix caches. Only
    /// [`load_state`](Self::load_state) of the same model has to understand it.
    fn save_state(&self, out: &mut Vec<u8>) -> Res<()>;

    /// Restore a state. Must reject blobs of another model or format.
    fn load_state(&mut self, blob: &[u8]) -> Res<()>;
}

/// Parts of the target model a drafter may share.
pub struct DraftContext<'a> {
    pub linear: &'a mut dyn LinearBackend,
    pub embed: &'a EmbedTable,
    pub head: &'a LmHead,
}

/// A small model that proposes continuations from the target's residuals, e.g.
/// DFlash2. Runs on the target's [`LinearBackend`], into which it loads its own
/// weights.
pub trait Drafter: Send {
    fn name(&self) -> &str;

    /// `tokens` were committed at `pos`. `taps` holds the target's captured
    /// residuals for them, `[tokens, config.tap_dim()]`.
    fn observe(&mut self, target: DraftContext, pos: usize, tokens: &[u32], taps: &[f32]) -> Res<()>;

    /// The sequence is about to grow to `len` tokens.
    fn reserve(&mut self, _len: usize) {}

    /// The last `observe` before the next draft is over.
    fn prepare(&mut self) -> Res<()> {
        Ok(())
    }

    /// Propose a tree of at most `max_nodes` rooted at the not yet committed
    /// token `root`; `None` to leave this step to other drafting.
    fn draft(&mut self, target: DraftContext, root: u32, max_nodes: usize) -> Res<Option<DraftTree>>;

    /// Forget the sequence.
    fn reset(&mut self);

    /// Time spent since the last call.
    fn take_stats(&mut self) -> DraftStats {
        DraftStats::default()
    }

    /// Serialise the drafter's view of the sequence.
    fn save_state(&self, out: &mut Vec<u8>) -> Res<()>;

    fn load_state(&mut self, blob: &[u8]) -> Res<()>;
}

/// Vision tower and projector of a multimodal model.
pub trait ImageEncoder: Send {
    /// Encode one image file (as uploaded) to rows `[tokens, hidden]` that
    /// replace its placeholders in the prompt.
    fn encode(&mut self, image: &[u8]) -> Res<Vec<f32>>;
}
