//! One conversation turn on a [`ModelRuntime`]: restore the longest cached
//! prefix, prefill the rest, decode with speculation and tool-call grammar.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use npu4_backend::chat::{ChatFormatter, TokenCodec};
use npu4_backend::runtime::{ForwardInput, ImageEncoder, ModelRuntime, RunStats};
use npu4_backend::Res;
use npu4_cpu::sampling::{apply_penalties, sample_logits};
use npu4_spec::bandit::SpecBandit;
use npu4_spec::lookup::{GlobalSuffixIndex, SuffixMatcher};
use npu4_spec::tree::{DraftTree, MAX_TREE_NODES};

use crate::disk_cache::{hash_prefix, DiskPrefixCache, PayloadHasher, PrefixHash};
use crate::grammar::{ToolCallGrammar, VocabIndex};
use crate::metrics::Metrics;
use crate::openai::{decode_data_url, ChatRequest, Usage};
use crate::output::{Delta, OutputStream, StreamParser};
use crate::slots::{Slot, SlotCache};

/// Tokens forwarded between cancellation checks and progress updates.
const PREFILL_CHUNK: usize = 2048;
/// Prefixes shared with an earlier prompt are checkpointed if they save at
/// least this many tokens.
const MIN_SHARED: usize = 256;
/// Shortest prompt worth a file, and fewest tokens past a stored prefix that
/// are worth another one.
const MIN_DISK: usize = 1024;
const IMAGE_CACHE: usize = 8;

pub struct EngineOptions {
    pub max_ctx: usize,
    /// Prompts kept in memory, and the bytes they may use.
    pub cache_slots: usize,
    pub cache_bytes: usize,
    /// Needs at least one memory slot.
    pub disk: Option<DiskPrefixCache>,
    /// Most rows of a draft tree, root included; below 2 turns speculation off.
    pub tree_nodes: usize,
    /// Draft from repeated text when the model has no drafter.
    pub lookup: bool,
    /// Keep measured draft timings in the user cache for the next start. Turn off
    /// for a backend whose speed says nothing about the usual one.
    pub calibrate: bool,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self { max_ctx: 32768, cache_slots: 4, cache_bytes: 2 << 30, disk: None, tree_nodes: 16, lookup: true, calibrate: true }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Finish {
    Stop,
    Length,
    ToolCalls,
    /// The client went away; nobody reads the result.
    Cancelled,
}

impl Finish {
    pub fn as_str(self) -> &'static str {
        match self {
            Finish::Stop | Finish::Cancelled => "stop",
            Finish::Length => "length",
            Finish::ToolCalls => "tool_calls",
        }
    }
}

pub struct Engine {
    pub runtime: Box<dyn ModelRuntime>,
    pub codec: Arc<dyn TokenCodec>,
    pub formatter: Arc<dyn ChatFormatter>,
    pub images: Option<Box<dyn ImageEncoder>>,
    opts: EngineOptions,
    metrics: Metrics,
    slots: SlotCache,
    /// Slots not yet written to disk.
    unsaved: Vec<usize>,
    /// Cache key of the live sequence: its tokens, with image placeholders
    /// replaced by a hash of the image. Empty when the state is unknown.
    key: Vec<u32>,
    image_cache: Vec<(PrefixHash, Arc<Vec<f32>>)>,
    vocab: Option<Arc<VocabIndex>>,
    matcher: SuffixMatcher,
    earlier: GlobalSuffixIndex,
    bandit: SpecBandit,
    history: Vec<u32>,
    rng: u64,
}

/// A tokenized prompt.
struct Prompt {
    tokens: Vec<u32>,
    key: Vec<u32>,
    /// Rows for all image placeholders, concatenated.
    image_rows: Vec<f32>,
    /// See [`Slot::base`].
    base: bool,
}

struct Turn<'a> {
    req: &'a ChatRequest,
    out: OutputStream<'a>,
    grammar: Option<ToolCallGrammar>,
    sink: &'a mut dyn FnMut(Delta) -> bool,
    eos: Vec<u32>,
    generated: Vec<u32>,
    limit: usize,
    connected: bool,
}

impl Turn<'_> {
    fn send(&mut self, deltas: Vec<Delta>) {
        for d in deltas {
            self.connected = self.connected && (self.sink)(d);
        }
    }

    /// Record the next token. Returns why the turn is over, if it is.
    fn accept(&mut self, token: u32) -> Option<Finish> {
        if self.eos.contains(&token) {
            return Some(Finish::Stop);
        }
        if let Some(g) = &mut self.grammar {
            g.observe(token);
        }
        self.generated.push(token);
        let deltas = self.out.push(token);
        self.send(deltas);
        if !self.connected {
            Some(Finish::Cancelled)
        } else if self.out.stopped() {
            Some(Finish::Stop)
        } else {
            (self.generated.len() >= self.limit).then_some(Finish::Length)
        }
    }

    fn allows(&mut self, token: u32) -> bool {
        self.grammar.as_mut().is_none_or(|g| !g.is_active() || g.token_allowed(token))
    }

    fn pick(&mut self, logits: &mut [f32], rng: &mut u64) -> u32 {
        apply_penalties(logits, &self.generated, self.req.repetition_penalty, self.req.presence_penalty);
        if let Some(g) = &mut self.grammar {
            g.mask_logits(logits);
        }
        sample_logits(logits, self.req.temperature, self.req.top_p, rng)
    }
}

impl Engine {
    pub fn new(
        runtime: Box<dyn ModelRuntime>,
        codec: Arc<dyn TokenCodec>,
        formatter: Arc<dyn ChatFormatter>,
        opts: EngineOptions,
        metrics: Metrics,
    ) -> Self {
        let mut bandit = SpecBandit::new(opts.tree_nodes.saturating_sub(1).max(1));
        if let Some(path) = SpecBandit::default_calib_path(&runtime.config().name).filter(|_| opts.lookup && opts.calibrate && !cfg!(test)) {
            bandit = bandit.with_calib_path(path);
            bandit.load_calibration();
        }
        let opts = EngineOptions { max_ctx: opts.max_ctx.min(runtime.config().max_ctx), ..opts };
        let slots = SlotCache::new(opts.cache_slots, opts.cache_bytes);
        metrics.update(|m| {
            m.model = runtime.config().name.clone();
            m.tree_nodes = opts.tree_nodes.min(runtime.max_tree_nodes());
            m.phase = "idle".into();
            m.slots = slots.metrics();
        });
        Self {
            runtime,
            codec,
            formatter,
            images: None,
            metrics,
            slots,
            unsaved: Vec::new(),
            key: Vec::new(),
            image_cache: Vec::new(),
            vocab: None,
            matcher: SuffixMatcher::new(),
            earlier: GlobalSuffixIndex::new(GlobalSuffixIndex::DEFAULT_MAX_TOKENS),
            bandit,
            history: Vec::new(),
            rng: crate::slots::now_ms() | 1,
            opts,
        }
    }

    /// Run one request, passing output to `sink` until it returns false.
    ///
    /// `Err(Reject::Request)` means the request itself was at fault.
    pub fn generate(
        &mut self,
        req: &ChatRequest,
        cancel: &AtomicBool,
        sink: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<(Finish, Usage), Reject> {
        let result = self.run(req, cancel, sink);
        if matches!(result, Err(Reject::Engine(_))) {
            // The live sequence is unspecified after an error.
            self.runtime.reset();
            self.key.clear();
        }
        let slots = self.slots.metrics();
        self.metrics.update(|m| {
            m.phase = "idle".into();
            m.slots = slots;
            m.total_requests += 1;
            if let Ok((_, usage)) = &result {
                m.total_prompt_tokens += usage.prompt_tokens as u64;
                m.total_completion_tokens += usage.completion_tokens as u64;
            }
        });
        result
    }

    fn run(
        &mut self,
        req: &ChatRequest,
        cancel: &AtomicBool,
        sink: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<(Finish, Usage), Reject> {
        self.metrics.update(|m| {
            m.phase = "prefill".into();
            (m.prefill_done, m.prefill_total, m.active_slot) = (0, 0, None);
            (m.vision_ms, m.accept_len, m.round_ms) = (0.0, 0.0, 0.0);
            m.last_preview.clear();
        });
        let text = self.formatter.render(&req.messages, &req.tools, req.options).map_err(Reject::Request)?;
        let prompt = self.prompt(&text, req).map_err(Reject::Request)?;
        let n = prompt.tokens.len();
        if n + 1 >= self.opts.max_ctx {
            return Err(Reject::Request(format!("prompt of {n} tokens exceeds the context of {}", self.opts.max_ctx)));
        }
        let grammar = self.grammar(req).map_err(Reject::Request)?;
        let (logits, cached) = self.prefill(&prompt, cancel).map_err(Reject::Engine)?;
        let mut usage = Usage { prompt_tokens: n, completion_tokens: 0, cached_tokens: cached };
        let Some(logits) = logits else { return Ok((Finish::Cancelled, usage)) };

        if let Some(seed) = req.seed {
            self.rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        }
        let codec = self.codec.clone();
        let parser = StreamParser::new(text.trim_end().ends_with("<think>"), &req.tools, self.rng ^ n as u64);
        let mut turn = Turn {
            req,
            out: OutputStream::new(&*codec, parser, &req.stop),
            grammar,
            sink,
            eos: self.runtime.config().eos.clone(),
            generated: Vec::new(),
            limit: req.max_tokens.min(self.opts.max_ctx - n),
            connected: true,
        };
        let mut finish = self.decode(&mut turn, logits, cancel).map_err(Reject::Engine)?;
        if finish != Finish::Cancelled {
            let deltas = turn.out.finish();
            turn.send(deltas);
        }
        if finish == Finish::Stop && turn.out.tool_calls() > 0 {
            finish = Finish::ToolCalls;
        }
        usage.completion_tokens = turn.generated.len();
        self.earlier.append(&turn.generated);
        // The next user turn needs it even if other requests come in between.
        self.slots.refresh_base(&self.key);
        Ok((finish, usage))
    }

    fn grammar(&mut self, req: &ChatRequest) -> Res<Option<ToolCallGrammar>> {
        if req.tools.is_empty() {
            return Ok(None);
        }
        if self.vocab.is_none() {
            // Models without tool-call tokens run unconstrained.
            let Ok(v) = VocabIndex::new(&*self.codec) else { return Ok(None) };
            self.vocab = Some(Arc::new(v));
        }
        let vocab = self.vocab.clone().expect("set above");
        ToolCallGrammar::new(ToolCallGrammar::specs(&req.tools), vocab).map(Some)
    }

    /// Tokenize and expand every image placeholder to one per image row.
    fn prompt(&mut self, text: &str, req: &ChatRequest) -> Res<Prompt> {
        let encoded = self.codec.encode(text);
        if encoded.is_empty() {
            return Err("empty prompt".into());
        }
        let (hidden, image_token) = (self.runtime.config().hidden, self.runtime.config().image_token);
        let urls = req.image_urls();
        let slots = encoded.iter().filter(|&&t| Some(t) == image_token).count();
        if slots != urls.len() {
            return Err(format!("the prompt has {slots} image placeholders for {} images", urls.len()));
        }
        let drops_reasoning = req.options.enable_thinking && !req.options.preserve_thinking;
        let base = drops_reasoning && req.messages.last().is_some_and(|m| m.role == "user");
        let mut p = Prompt { tokens: Vec::with_capacity(encoded.len()), key: Vec::new(), image_rows: Vec::new(), base };
        let mut urls = urls.into_iter();
        for t in encoded {
            if Some(t) != image_token {
                p.tokens.push(t);
                p.key.push(t);
                continue;
            }
            let (hash, rows) = self.encode_image(urls.next().unwrap_or(""))?;
            let n = rows.len() / hidden;
            if n == 0 || rows.len() % hidden != 0 {
                return Err(format!("image encoder returned {} values for width {hidden}", rows.len()));
            }
            p.tokens.extend(std::iter::repeat_n(t, n));
            // The high bit keeps these apart from real tokens.
            p.key.extend((0..n).map(|i| (hash.h1 as u32).rotate_left(i as u32 % 32) ^ hash.h2 as u32 ^ i as u32 | 1 << 31));
            p.image_rows.extend_from_slice(&rows);
        }
        Ok(p)
    }

    fn encode_image(&mut self, url: &str) -> Res<(PrefixHash, Arc<Vec<f32>>)> {
        let encoder = self.images.as_mut().ok_or("this server has no image encoder")?;
        let bytes = decode_data_url(url)?;
        let mut h = PayloadHasher::new();
        h.update(&bytes);
        let hash = hash_prefix(h.finish(), &[bytes.len() as u32]);
        if let Some(i) = self.image_cache.iter().position(|(k, _)| *k == hash) {
            let hit = self.image_cache.remove(i);
            self.image_cache.push(hit.clone());
            return Ok(hit);
        }
        let t = Instant::now();
        let rows = Arc::new(encoder.encode(&bytes)?);
        let ms = t.elapsed().as_secs_f64() * 1e3;
        self.metrics.update(|m| m.vision_ms += ms);
        if self.image_cache.len() == IMAGE_CACHE {
            self.image_cache.remove(0);
        }
        self.image_cache.push((hash, rows.clone()));
        Ok((hash, rows))
    }

    /// Make the longest cached strict prefix of `key` (or all of it, if its
    /// logits are known) the live sequence. Returns its length, its logits and
    /// the slot this prompt continues.
    fn restore(&mut self, key: &[u32]) -> (usize, Option<Vec<f32>>, Option<usize>) {
        let live = if self.key.len() < key.len() && key.starts_with(&self.key) { self.key.len() } else { 0 };
        let slot = self.slots.find(key);
        let in_memory = live.max(slot.map_or(0, |(_, n)| n));
        while let Some(ck) = self.opts.disk.as_mut().and_then(|d| d.load_longest(key, in_memory)) {
            if self.runtime.load_state(&ck.state).is_ok() && self.runtime.tokens().len() == ck.len {
                self.metrics.update(|m| m.disk_hits += 1);
                self.key = key[..ck.len].to_vec();
                return (ck.len, ck.logits.filter(|_| ck.len == key.len()), None);
            }
            self.key.clear();
            if let Some(d) = &mut self.opts.disk {
                d.discard(&key[..ck.len]);
            }
        }
        // A refused disk state has already replaced the live one.
        let live = live.min(self.key.len());
        if let Some((index, n)) = slot.filter(|&(_, n)| n > live) {
            let s = self.slots.get(index).expect("just found");
            if self.runtime.load_state(&s.state).is_ok() && self.runtime.tokens().len() == n {
                let logits = (n == key.len()).then(|| s.logits.clone());
                self.key = key[..n].to_vec();
                self.slots.touch(index);
                return (n, logits, Some(index));
            }
            self.key.clear();
        } else if live > 0 {
            return (live, None, slot.map(|(i, _)| i));
        }
        self.runtime.reset();
        self.key.clear();
        (0, None, None)
    }

    /// Bring the live sequence to the end of the prompt. Returns the logits
    /// there (`None` if cancelled) and how many tokens came from a cache.
    fn prefill(&mut self, p: &Prompt, cancel: &AtomicBool) -> Res<(Option<Vec<f32>>, usize)> {
        let n = p.key.len();
        let shared = self.slots.longest_common_prefix(&p.key);
        let (cached, mut logits, slot) = self.restore(&p.key);
        self.metrics.update(|m| {
            (m.prefill_done, m.prefill_total, m.active_slot) = (cached, n, slot);
            m.cached_tokens += cached as u64;
            *(if cached > 0 { &mut m.cache_hits } else { &mut m.cache_misses }) += 1;
        });
        if logits.is_some() {
            return Ok((logits, cached));
        }
        let hidden = self.runtime.config().hidden;
        let image_token = self.runtime.config().image_token;
        let images_in = |r: &[u32]| r.iter().filter(|&&t| Some(t) == image_token).count();
        // Two prompts with a common start, such as a system prompt, are likely
        // to be followed by more.
        let split = (shared >= cached + MIN_SHARED && shared < n).then_some(shared);
        let start = Instant::now();
        let mut stats = RunStats::default();
        for end in split.into_iter().chain([n]) {
            while self.key.len() < end {
                if cancel.load(Ordering::Relaxed) {
                    return Ok((None, cached));
                }
                let from = self.key.len();
                let to = end.min(from + PREFILL_CHUNK);
                let tokens = &p.tokens[from..to];
                let rows = images_in(&p.tokens[..from]) * hidden;
                let rows = &p.image_rows[rows..rows + images_in(tokens) * hidden];
                let embeds = if rows.is_empty() { None } else { Some(self.runtime.embed(tokens, Some(rows))?) };
                let out = self.runtime.forward(ForwardInput { tokens, embeds: embeds.as_deref() })?;
                self.key.extend_from_slice(&p.key[from..to]);
                stats.add(&out.stats);
                logits = Some(out.logits);
                let rate = (to - cached) as f64 / start.elapsed().as_secs_f64().max(1e-9);
                self.metrics.update(|m| {
                    (m.prefill_done, m.prefill_tok_s) = (to, rate);
                    (m.npu_ms, m.cpu_ms) = (stats.npu_ms + stats.head_npu_ms, stats.cpu_ms());
                });
            }
            let (shared, base) = (end != n, p.base && end == n);
            self.checkpoint(logits.as_deref().unwrap_or(&[]), slot.filter(|_| split.is_none()), shared, base)?;
        }
        Ok((logits, cached))
    }

    /// Keep the live state in a slot. Shared prefixes are not replaced by the
    /// conversations that continue them, and a user turn only by the next one,
    /// not by its own tool calls.
    fn checkpoint(&mut self, logits: &[f32], continues: Option<usize>, shared: bool, base: bool) -> Res<()> {
        if self.opts.cache_slots == 0 {
            return Ok(());
        }
        let mut state = Vec::new();
        self.runtime.save_state(&mut state)?;
        let mut slot = Slot::new(self.key.clone(), state, logits.to_vec());
        (slot.shared, slot.base) = (shared, base);
        let replace = continues.filter(|&i| self.slots.get(i).is_some_and(|s| !s.shared && (!s.base || base)));
        if let Some(index) = self.slots.store(replace, slot) {
            if !self.unsaved.contains(&index) {
                self.unsaved.push(index);
            }
        }
        let slots = self.slots.metrics();
        self.metrics.update(|m| m.slots = slots);
        Ok(())
    }

    /// Write new checkpoints to disk. Called between requests, so that no
    /// response waits for it.
    pub fn persist(&mut self) {
        for index in std::mem::take(&mut self.unsaved) {
            let (Some(disk), Some(slot)) = (&mut self.opts.disk, self.slots.get(index)) else { continue };
            let n = slot.key.len();
            if n < MIN_DISK || n < disk.longest(&slot.key) + MIN_DISK {
                continue;
            }
            if let Err(e) = disk.save(&slot.key, Some(&slot.logits), &slot.state) {
                eprintln!("prefix cache: {e}");
            }
        }
        if let Some(disk) = &self.opts.disk {
            let mb = disk.bytes() as f64 / 1e6;
            self.metrics.update(|m| m.disk_mb = mb);
        }
    }

    /// Whether [`persist`](Self::persist) has work.
    pub fn has_unsaved(&self) -> bool {
        self.opts.disk.is_some() && !self.unsaved.is_empty()
    }

    fn decode(&mut self, turn: &mut Turn, mut logits: Vec<f32>, cancel: &AtomicBool) -> Res<Finish> {
        self.metrics.update(|m| m.phase = "decode".into());
        let start = Instant::now();
        let max_tree = self.opts.tree_nodes.min(self.runtime.max_tree_nodes()).min(MAX_TREE_NODES);
        let speculate = turn.req.greedy() && max_tree >= 2;
        let (mut stats, mut draft_ms, mut passes) = (RunStats::default(), 0.0, 0u64);
        // Accepted and shown, but not yet part of the live sequence.
        let mut next = turn.pick(&mut logits, &mut self.rng);
        let mut done = turn.accept(next);
        let mut masked = false;
        while done.is_none() {
            if cancel.load(Ordering::Relaxed) {
                return Ok(Finish::Cancelled);
            }
            let room = self.opts.max_ctx - self.key.len();
            if room <= 1 {
                return Ok(Finish::Length);
            }
            let t = Instant::now();
            let nodes = max_tree.min(room - 1).min(turn.limit - turn.generated.len() + 1);
            let draft = if speculate && !masked && nodes >= 2 { self.draft(next, nodes, &turn.generated)? } else { None };
            draft_ms += t.elapsed().as_secs_f64() * 1e3;
            let t = Instant::now();
            let committed;
            if let Some((tree, from_lookup)) = draft {
                let verdict = self.runtime.verify_tree(&tree)?;
                stats.add(&verdict.stats);
                let path = tree.accept_greedy(&verdict.argmax);
                let mut keep = 0;
                for (i, &node) in path.iter().enumerate() {
                    let token = verdict.argmax[node];
                    if !turn.allows(token) {
                        // The grammar needs the other logits after `node`, so
                        // run that token again on its own.
                        masked = true;
                        break;
                    }
                    keep = i + 1;
                    next = token;
                    done = turn.accept(token);
                    if done.is_some() {
                        break;
                    }
                }
                if masked {
                    next = tree.tokens[path[keep]];
                }
                if keep > 0 {
                    self.runtime.commit_tree(&path[..keep])?;
                    self.key.extend(path[..keep].iter().map(|&n| tree.tokens[n]));
                }
                if from_lookup {
                    self.bandit.on_verify(tree.len() - 1, path.len() - 1, t.elapsed().as_secs_f64() * 1e3);
                }
                committed = keep;
                self.metrics.update(|m| {
                    m.spec_rounds += 1;
                    m.spec_accepted += keep.saturating_sub(1) as u64;
                });
            } else {
                let mut out = self.runtime.forward(ForwardInput::tokens(&[next]))?;
                stats.add(&out.stats);
                self.key.push(next);
                if speculate {
                    self.bandit.on_decode(t.elapsed().as_secs_f64());
                }
                next = turn.pick(&mut out.logits, &mut self.rng);
                done = turn.accept(next);
                self.metrics.update(|m| m.grammar_masked_steps += u64::from(masked));
                masked = false;
                committed = 1;
            }
            passes += 1;
            let elapsed = start.elapsed().as_secs_f64().max(1e-9);
            let per = |v: f64| v / passes as f64;
            let generated = turn.generated.len();
            let preview = preview(&*self.codec, &turn.generated);
            self.metrics.update(|m| {
                m.decode_tok_s = generated.saturating_sub(1) as f64 / elapsed;
                m.accept_len = per(generated.saturating_sub(1) as f64);
                m.round_ms = per(elapsed * 1e3);
                m.npu_ms = per(stats.npu_ms + stats.head_npu_ms);
                m.cpu_ms = per(stats.cpu_ms());
                m.draft_ms = per(draft_ms);
                m.last_preview = preview;
            });
            debug_assert!(committed > 0 || masked);
        }
        Ok(done.unwrap_or(Finish::Stop))
    }

    /// A tree rooted at `next`, and whether it came from repeated text.
    fn draft(&mut self, next: u32, nodes: usize, generated: &[u32]) -> Res<Option<(DraftTree, bool)>> {
        if let Some(tree) = self.runtime.draft(next, nodes)? {
            return Ok((tree.len() >= 2).then_some((tree, false)));
        }
        if !self.opts.lookup {
            return Ok(None);
        }
        self.history.clear();
        self.history.extend_from_slice(self.runtime.tokens());
        self.history.push(next);
        let mut hit = self.matcher.lookup(&self.history, nodes - 1);
        if hit.tokens.is_empty() {
            hit = self.earlier.lookup(&self.history, nodes - 1);
        }
        let k = self.bandit.choose_k(hit.match_len, hit.tokens.len(), generated).min(hit.tokens.len());
        Ok((k > 0).then(|| (DraftTree::chain(next, &hit.tokens[..k]), true)))
    }
}

/// The last few words of the output, for the HUD.
fn preview(codec: &dyn TokenCodec, tokens: &[u32]) -> String {
    let mut bytes = Vec::new();
    for &t in &tokens[tokens.len().saturating_sub(32)..] {
        codec.token_bytes(t, &mut bytes);
    }
    let text = String::from_utf8_lossy(&bytes);
    let skip = text.chars().count().saturating_sub(100);
    text.chars().skip(skip).map(|c| if c.is_control() { ' ' } else { c }).collect()
}

/// Why a request produced no response.
#[derive(Clone, Debug, PartialEq)]
pub enum Reject {
    /// The client's fault.
    Request(String),
    /// The model or device failed.
    Engine(String),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::MetricsSnapshot;
    use crate::output::{collect, ParsedAssistant};
    use crate::testkit::{ToyChat, ToyCodec, ToyImages, ToyRuntime};
    use npu4_backend::chat::{ChatMessage, ChatOptions, ToolDef};

    fn engine(script: &str, opts: EngineOptions) -> Engine {
        let codec = Arc::new(ToyCodec::new());
        let runtime = Box::new(ToyRuntime::new(&codec, script));
        Engine::new(runtime, codec, Arc::new(ToyChat), opts, Metrics::new(MetricsSnapshot::default()))
    }

    fn request(body: &str) -> ChatRequest {
        ChatRequest::parse(format!("{{{body}}}").as_bytes(), "toy", false).unwrap()
    }

    fn ask(text: &str) -> ChatRequest {
        request(&format!(r#""messages":[{{"role":"user","content":"{text}"}}]"#))
    }

    fn run(e: &mut Engine, req: &ChatRequest) -> (ParsedAssistant, Finish, Usage) {
        let mut deltas = Vec::new();
        let r = e.generate(req, &AtomicBool::new(false), &mut |d| {
            deltas.push(d);
            true
        });
        let (finish, usage) = r.unwrap();
        assert_eq!(e.runtime.tokens().len(), e.key.len());
        (collect(deltas), finish, usage)
    }

    const TOOLS: &str = r#""tools":[{"function":{"name":"run","parameters":{"properties":{}}}},
        {"function":{"name":"read_file","parameters":{"properties":{"path":{"type":"string"},"max_lines":{"type":"integer"}},"required":["path"]}}}]"#;

    #[test]
    fn speculation_does_not_change_the_output() {
        let call = "<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/a.rs\n</parameter>\n\
                    <parameter=max_lines>\n120\n</parameter>\n</function>\n</tool_call>\n";
        let scripts = [
            "one two three four. one two three four. one two three five. one two three four.".to_string(),
            format!("sure\n{call}{call}{call}done"),
            // Undeclared function: the grammar must step in.
            format!("{call}{call}").replace("read_file", "write_all"),
        ];
        let mut accepted = 0;
        for script in &scripts {
            for extra in ["", r#","max_tokens":37"#, r#","stop":["five"]"#] {
                let req = request(&format!(r#""messages":[{{"role":"user","content":"go"}}],"seed":1,{TOOLS}{extra}"#));
                let mut plain = engine(script, EngineOptions { tree_nodes: 0, ..Default::default() });
                let want = run(&mut plain, &req);
                let mut spec = engine(script, EngineOptions { tree_nodes: 8, ..Default::default() });
                assert_eq!(run(&mut spec, &req), want, "{script:?} {extra}");
                // The live sequences agree up to what was committed.
                let (a, b) = (plain.runtime.tokens(), spec.runtime.tokens());
                assert!(a.starts_with(b) || b.starts_with(a));
                accepted += spec.metrics.read().spec_accepted;
            }
        }
        assert!(accepted > 20, "only {accepted} drafts accepted");
    }

    #[test]
    fn finish_reasons_and_grammar() {
        let mut e = engine("hello", EngineOptions::default());
        let (r, finish, usage) = run(&mut e, &ask("x"));
        assert_eq!((r.content.as_str(), finish, usage.completion_tokens), ("hello", Finish::Stop, 5));
        let mut req = ask("x");
        req.max_tokens = 2;
        assert_eq!(run(&mut e, &req).1, Finish::Length);

        // `rm` is not declared; only `run` starts with `r`+anything-but-`ead`.
        let mut e = engine("<tool_call>\n<function=rm>\n</function>\n</tool_call>", EngineOptions::default());
        let req = request(&format!(r#""messages":[{{"role":"user","content":"x"}}],"max_tokens":200,{TOOLS}"#));
        let (r, _, _) = run(&mut e, &req);
        assert!(r.tool_calls.iter().all(|c| ["run", "read_file"].contains(&c.name.as_str())));
        // Without tools nothing is constrained.
        let (r, finish, _) = run(&mut e, &ask("x"));
        assert_eq!((r.tool_calls[0].name.as_str(), finish), ("rm", Finish::ToolCalls));
    }

    #[test]
    fn sampling_with_a_seed_is_reproducible() {
        let mut e = engine("abcdefgh", EngineOptions::default());
        let req = request(r#""messages":[{"role":"user","content":"x"}],"temperature":3.0,"seed":5,"max_tokens":30"#);
        let first = run(&mut e, &req).0;
        assert_eq!(run(&mut e, &req).0, first);
    }

    #[test]
    fn turns_reuse_cached_prefixes() {
        let mut e = engine("ok", EngineOptions { cache_slots: 3, ..Default::default() });
        let system = "s".repeat(400);
        let chat = |turns: &[&str]| {
            let mut m = vec![format!(r#"{{"role":"system","content":"{system}"}}"#)];
            for (i, t) in turns.iter().enumerate() {
                m.push(format!(r#"{{"role":"{}","content":"{t}"}}"#, ["user", "assistant"][i % 2]));
            }
            request(&format!(r#""messages":[{}]"#, m.join(",")))
        };
        let (_, _, u) = run(&mut e, &chat(&["first"]));
        assert_eq!(u.cached_tokens, 0);
        // The same prompt again needs no forward pass at all.
        let (r, _, u) = run(&mut e, &chat(&["first"]));
        assert_eq!((r.content.as_str(), u.cached_tokens), ("ok", u.prompt_tokens));
        // The next turn continues the live sequence, answer included.
        let (_, _, next) = run(&mut e, &chat(&["first", "ok", "more"]));
        assert!(next.cached_tokens > u.prompt_tokens);
        // Another chat shares only the system prompt: a miss that leaves a
        // checkpoint there, which later chats use and do not overwrite.
        assert_eq!(run(&mut e, &chat(&["zzz"])).2.cached_tokens, 0);
        for other in ["yyy", "xxx", "www"] {
            assert!(run(&mut e, &chat(&[other])).2.cached_tokens >= 400, "{other}");
        }
    }

    /// Like LFM3: reasoning before the last user message is left out.
    struct ThinkChat;

    impl ChatFormatter for ThinkChat {
        fn render(&self, messages: &[ChatMessage], _: &[ToolDef], o: ChatOptions) -> Res<String> {
            let last_user = messages.iter().rposition(|m| m.role == "user");
            let mut out = String::from("<|bos|>");
            for (i, m) in messages.iter().enumerate() {
                out += &format!("<|im_start|>{}\n", m.role);
                if m.role == "assistant" {
                    let keep = o.preserve_thinking || last_user.is_none_or(|u| i > u);
                    out += &format!("<think>{}</think>", m.thinking.as_deref().filter(|_| keep).unwrap_or(""));
                }
                out += &format!("{}<|im_end|>\n", m.content.as_str().unwrap_or(""));
            }
            Ok(out + "<|im_start|>assistant\n<think>")
        }
    }

    /// A user turn, `loops` tool calls, side requests, and the next user turn,
    /// whose usage is returned with that of the first.
    fn tool_loop(e: &mut Engine, options: &str, loops: usize, sides: usize) -> (Usage, Usage) {
        let mut messages = vec![format!(r#"{{"role":"user","content":"{}"}}"#, "q".repeat(500))];
        let turn = |m: &[String]| request(&format!(r#""messages":[{}],"enable_thinking":true{options}"#, m.join(",")));
        let first = run(e, &turn(&messages)).2;
        for i in 0..loops {
            messages.push(r#"{"role":"assistant","reasoning_content":"because","content":"call"}"#.into());
            messages.push(format!(r#"{{"role":"tool","content":"result {i}"}}"#));
            assert!(run(e, &turn(&messages)).2.cached_tokens >= first.prompt_tokens);
        }
        for i in 0..sides {
            run(e, &ask(&format!("{i} is a side request")));
        }
        messages.push(r#"{"role":"assistant","reasoning_content":"because","content":"done"}"#.into());
        messages.push(r#"{"role":"user","content":"next"}"#.into());
        (first, run(e, &turn(&messages)).2)
    }

    #[test]
    fn tool_calls_keep_the_checkpoint_of_the_user_turn() {
        let new = |cache_slots: usize| {
            let mut e = engine("<think>because</think>call", EngineOptions { cache_slots, ..Default::default() });
            e.formatter = Arc::new(ThinkChat);
            e
        };
        for loops in 1..4 {
            let (first, next) = tool_loop(&mut new(4), "", loops, 0);
            assert_eq!(next.cached_tokens, first.prompt_tokens, "after {loops} tool calls");
        }
        // The loop itself keeps to one more slot.
        let mut e = new(4);
        tool_loop(&mut e, "", 3, 0);
        assert_eq!(e.slots.metrics().iter().filter(|s| s.tokens > 0).count(), 2);
        // Two side requests need one slot more than is free.
        let (first, next) = tool_loop(&mut new(3), "", 2, 2);
        assert_eq!(next.cached_tokens, first.prompt_tokens, "after side requests");
        // With reasoning preserved the last tool call is the better start, and
        // one slot is enough.
        let mut e = new(4);
        let (first, next) = tool_loop(&mut e, r#","preserve_thinking":true"#, 2, 0);
        assert!(next.cached_tokens > first.prompt_tokens + 20);
        assert_eq!(e.slots.metrics().iter().filter(|s| s.tokens > 0).count(), 1);
    }

    #[test]
    fn small_extensions_of_a_stored_prompt_get_no_file() {
        let dir = std::env::temp_dir().join(format!("lnl-engine-near-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let start = || engine("ok", EngineOptions { disk: Some(DiskPrefixCache::open(&dir, 1, 1 << 30).unwrap()), ..Default::default() });
        let files = || std::fs::read_dir(&dir).unwrap().count();
        let long = "x".repeat(1100);
        let chat = |more: &str| {
            request(&format!(
                r#""messages":[{{"role":"user","content":"{long}"}},{{"role":"assistant","content":"ok"}},{{"role":"user","content":"{more}"}}]"#
            ))
        };
        let mut e = start();
        run(&mut e, &ask(&long));
        e.persist();
        assert_eq!(files(), 1);
        // After a restart the state comes from disk, not from a slot.
        let mut e = start();
        assert!(run(&mut e, &chat("more")).2.cached_tokens > 1100);
        e.persist();
        assert_eq!(files(), 1, "a file for a few more tokens");
        run(&mut e, &chat(&"y".repeat(1100)));
        e.persist();
        assert_eq!(files(), 2);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn disk_cache_survives_a_restart() {
        let dir = std::env::temp_dir().join(format!("lnl-engine-disk-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let opts = || EngineOptions { disk: Some(DiskPrefixCache::open(&dir, 1, 1 << 30).unwrap()), ..Default::default() };
        let req = ask(&"long ".repeat(400));
        let mut e = engine("ok", opts());
        run(&mut e, &req);
        assert!(e.has_unsaved());
        e.persist();
        assert!(!e.has_unsaved());
        run(&mut e, &ask("short"));
        e.persist();

        let mut e = engine("ok", opts());
        let (r, _, u) = run(&mut e, &req);
        assert_eq!((r.content.as_str(), u.cached_tokens), ("ok", u.prompt_tokens));
        assert_eq!(e.metrics.read().disk_hits, 1);
        assert_eq!(run(&mut e, &ask("short")).2.cached_tokens, 0, "too short to be stored");

        // A state the runtime refuses is dropped, not fatal.
        let mut disk = DiskPrefixCache::open(&dir, 2, 1 << 30).unwrap();
        let tokens = e.codec.encode(&ToyChat.render(&req.messages, &[], req.options).unwrap());
        disk.save(&tokens[..1500], None, b"garbage").unwrap();
        let mut e = engine("ok", EngineOptions { disk: Some(disk), ..Default::default() });
        let (r, _, u) = run(&mut e, &req);
        assert_eq!((r.content.as_str(), u.cached_tokens), ("ok", 0));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn images_are_part_of_the_cache_key() {
        let mut e = engine("ok", EngineOptions::default());
        let ask = |data: &str| {
            request(&format!(
                r#""messages":[{{"role":"user","content":[{{"type":"image_url","image_url":{{"url":"data:image/png;base64,{data}"}}}}]}}]"#
            ))
        };
        let none = AtomicBool::new(false);
        assert!(matches!(e.generate(&ask("AAAA"), &none, &mut |_| true), Err(Reject::Request(_))));
        e.images = Some(Box::new(ToyImages));
        let (_, _, u) = run(&mut e, &ask("AAAA"));
        assert_eq!(run(&mut e, &ask("AAAA")).2.cached_tokens, u.prompt_tokens);
        // Same size, other content: only the text before the image is shared.
        let (_, _, other) = run(&mut e, &ask("AAAB"));
        assert_eq!((other.prompt_tokens, other.cached_tokens), (u.prompt_tokens, 0));
    }

    #[test]
    fn cancelling_and_errors_leave_a_usable_engine() {
        let mut e = engine("hello hello hello", EngineOptions::default());
        let (finish, _) = e.generate(&ask("x"), &AtomicBool::new(true), &mut |_| true).unwrap();
        assert_eq!(finish, Finish::Cancelled);
        let mut seen = 0;
        let (finish, _) = e
            .generate(&ask("x"), &AtomicBool::new(false), &mut |_| {
                seen += 1;
                seen < 3
            })
            .unwrap();
        assert_eq!((finish, seen), (Finish::Cancelled, 3));
        let mut req = ask(&"x".repeat(5000));
        e.opts.max_ctx = 4096;
        assert!(matches!(e.generate(&req, &AtomicBool::new(false), &mut |_| true), Err(Reject::Request(_))));
        req = ask("fail");
        assert!(matches!(e.generate(&req, &AtomicBool::new(false), &mut |_| true), Err(Reject::Engine(_))));
        assert_eq!(run(&mut e, &ask("x")).0.content, "hello hello hello");
    }

    #[test]
    fn context_end_is_a_length_stop() {
        let mut e = engine(&"ab ".repeat(100), EngineOptions { max_ctx: 60, tree_nodes: 8, ..Default::default() });
        let (_, finish, u) = run(&mut e, &ask("x"));
        assert_eq!(finish, Finish::Length);
        assert!(e.runtime.tokens().len() <= 60 && u.prompt_tokens + u.completion_tokens >= 59);
    }
}
