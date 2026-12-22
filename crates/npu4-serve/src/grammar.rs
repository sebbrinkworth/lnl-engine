//! Grammar-constrained decoding of XML tool calls:
//!
//! `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>`
//!
//! Dormant until the model emits `<tool_call>`. From there to `</tool_call>` it
//! masks every token that would name an undeclared function or parameter,
//! repeat a parameter, close the call with required parameters missing, or break
//! the syntax of a typed (`integer`, `number`, `boolean`, `array`, `object`)
//! value. A text value ends at the first `\n</parameter>`, whose newline may be the
//! one that opens the value; [`output`](crate::output) splits calls by the same
//! rule. Masks are compiled once per automaton state and cached.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use npu4_backend::{TokenCodec, ToolDef};

// ---------------------------------------------------------------------------
// Schema specs
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ParamKind {
    Any,
    String,
    Integer,
    Number,
    Boolean,
    Array,
    Object,
}

impl ParamKind {
    pub fn from_type_name(s: &str) -> Self {
        match s {
            "string" => ParamKind::String,
            "integer" => ParamKind::Integer,
            "number" => ParamKind::Number,
            "boolean" => ParamKind::Boolean,
            "array" => ParamKind::Array,
            "object" => ParamKind::Object,
            _ => ParamKind::Any,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ParamSpec {
    pub name: String,
    pub kind: ParamKind,
}

impl ParamSpec {
    pub fn new(name: &str, kind: ParamKind) -> Self {
        Self {
            name: name.to_string(),
            kind,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct ToolSpec {
    pub name: String,
    pub params: Vec<ParamSpec>,
    pub required: Vec<String>,
}

impl ToolSpec {
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_string(),
            params: Vec::new(),
            required: Vec::new(),
        }
    }

    pub fn param(mut self, name: &str, kind: ParamKind) -> Self {
        self.params.push(ParamSpec::new(name, kind));
        self
    }

    pub fn required_param(mut self, name: &str, kind: ParamKind) -> Self {
        self.params.push(ParamSpec::new(name, kind));
        self.required.push(name.to_string());
        self
    }

    pub fn require(mut self, name: &str) -> Self {
        self.required.push(name.to_string());
        self
    }
}

// ---------------------------------------------------------------------------
// Vocabulary index (byte strings + 2-byte prefix buckets)
// ---------------------------------------------------------------------------

pub struct VocabIndex {
    pub len: usize,
    pub bytes: Vec<u8>,
    pub offsets: Vec<u32>,
    pub is_special: Vec<bool>,
    pub special_ids: Vec<u32>,
    /// Tokens of length 1 grouped by their only byte.
    pub single: Vec<Vec<u32>>,
    /// Tokens of length >= 2 grouped by first two bytes (b0 << 8 | b1).
    pub pairs: Vec<Vec<u32>>,
    /// `<tool_call>` and `</tool_call>`.
    pub open_id: u32,
    pub close_id: u32,
}

impl VocabIndex {
    /// Index a vocabulary. Fails if the tool-call tags are not single tokens.
    pub fn new(tk: &dyn TokenCodec) -> Result<Self, String> {
        let vocab_len = tk.vocab_len();
        let tag = |t: &str| tk.special_id(t).ok_or_else(|| format!("vocabulary has no {t} token"));
        let (open_id, close_id) = (tag("<tool_call>")?, tag("</tool_call>")?);
        let mut bytes: Vec<u8> = Vec::with_capacity(vocab_len * 7);
        let mut offsets: Vec<u32> = Vec::with_capacity(vocab_len + 1);
        offsets.push(0);
        let mut is_special = vec![false; vocab_len];
        let mut special_ids = Vec::new();
        let mut single: Vec<Vec<u32>> = (0..256).map(|_| Vec::new()).collect();
        let mut pairs: Vec<Vec<u32>> = (0..65536).map(|_| Vec::new()).collect();
        let mut buf: Vec<u8> = Vec::new();
        for id in 0..vocab_len as u32 {
            buf.clear();
            let ok = tk.token_bytes(id, &mut buf);
            if !ok {
                // Keep an empty placeholder so offsets stay aligned.
                offsets.push(bytes.len() as u32);
                continue;
            }
            let special = std::str::from_utf8(&buf).ok().and_then(|t| tk.special_id(t)) == Some(id);
            if special {
                is_special[id as usize] = true;
                special_ids.push(id);
            }
            if buf.len() == 1 {
                single[buf[0] as usize].push(id);
            } else if buf.len() >= 2 {
                let key = ((buf[0] as usize) << 8) | buf[1] as usize;
                pairs[key].push(id);
            }
            bytes.extend_from_slice(&buf);
            offsets.push(bytes.len() as u32);
        }
        Ok(Self {
            len: vocab_len,
            bytes,
            offsets,
            is_special,
            special_ids,
            single,
            pairs,
            open_id,
            close_id,
        })
    }

    #[inline]
    pub fn token(&self, id: u32) -> &[u8] {
        let i = id as usize;
        let a = self.offsets[i] as usize;
        let b = self.offsets[i + 1] as usize;
        &self.bytes[a..b]
    }
}

// ---------------------------------------------------------------------------
// Byte tries for tool names and parameter keys
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
struct TrieNode {
    edges: Vec<(u8, usize)>,
    terminal: Option<usize>,
    /// Bitmask of terminal key indices in this subtree (param trie only).
    subtree_mask: u64,
}

#[derive(Clone, Debug)]
struct Trie {
    nodes: Vec<TrieNode>,
}

impl Trie {
    fn new() -> Self {
        Self {
            nodes: vec![TrieNode::default()],
        }
    }

    fn insert(&mut self, word: &str, terminal: usize) {
        let bit = 1u64 << (terminal % 64);
        let mut cur = 0usize;
        self.nodes[0].subtree_mask |= bit;
        for &b in word.as_bytes() {
            cur = match self.edge(cur, b) {
                Some(n) => n,
                None => {
                    let n = self.nodes.len();
                    self.nodes.push(TrieNode::default());
                    self.nodes[cur].edges.push((b, n));
                    n
                }
            };
            self.nodes[cur].subtree_mask |= bit;
        }
        self.nodes[cur].terminal = Some(terminal);
    }

    #[inline]
    fn edge(&self, node: usize, b: u8) -> Option<usize> {
        self.nodes[node]
            .edges
            .iter()
            .find(|&&(c, _)| c == b)
            .map(|&(_, n)| n)
    }
}

// ---------------------------------------------------------------------------
// Grammar DFA state
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum VMode {
    // Top-level strict typed scalars / containers.
    IntStart,
    IntNeg,
    IntZero,
    IntDigits,
    NumStart,
    NumNeg,
    NumZero,
    NumInt,
    NumDot,
    NumFrac,
    NumExpStart,
    NumExpSign,
    NumExp,
    BoolStart,
    BoolTrue(u8),
    BoolFalse(u8),
    ArrStart,
    ObjStart,
    // Generic JSON (nested values / array elements / object values).
    JArrFirst,
    JArrAfter,
    JArrNext,
    JObjFirst,
    JObjKey,
    JObjKeyEsc,
    JObjKeyUni(u8),
    JObjColon,
    JObjValue,
    JObjAfter,
    JObjNextKey,
    JStr,
    JStrEsc,
    JStrUni(u8),
    JNumNeg,
    JNumZero,
    JNumInt,
    JNumDot,
    JNumFrac,
    JNumExpStart,
    JNumExpSign,
    JNumExp,
    JLitTrue(u8),
    JLitFalse(u8),
    JLitNull(u8),
    RootDoneNl,
    Text { k: u8 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ValueState {
    tool: usize,
    key: usize,
    seen: u64,
    kind: ParamKind,
    mode: VMode,
    /// Compact JSON container stack: bit 0 = top frame (1=Object, 0=Array),
    /// next frame shifted left. `stack_depth` in 0..=64 (no heap alloc).
    stack_bits: u64,
    stack_depth: u8,
}

impl ValueState {
    fn push_frame(&mut self, is_obj: bool) -> bool {
        if self.stack_depth >= 64 {
            return false;
        }
        self.stack_bits = (self.stack_bits << 1) | u64::from(is_obj);
        self.stack_depth += 1;
        true
    }
    fn pop_frame(&mut self) -> Option<bool> {
        if self.stack_depth == 0 {
            None
        } else {
            let top = (self.stack_bits & 1) != 0;
            self.stack_bits >>= 1;
            self.stack_depth -= 1;
            Some(top)
        }
    }
    fn top_is_object(&self) -> Option<bool> {
        if self.stack_depth == 0 {
            None
        } else {
            Some((self.stack_bits & 1) != 0)
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum State {
    Dormant,
    Closed,
    PreFunc { pos: u8 },
    FuncName { node: usize },
    AfterFuncGt { tool: usize },
    BodyOpen { tool: usize, seen: u64 },
    BodyBranch { tool: usize, seen: u64 },
    ParamEq { tool: usize, seen: u64, pos: u8 },
    FuncClose { tool: usize, seen: u64, pos: u8 },
    FuncAfterNl,
    /// Only the `</tool_call>` token itself is left.
    CloseCall,
    ParamName { tool: usize, node: usize, seen: u64 },
    ParamGtNl { tool: usize, key: usize, seen: u64 },
    Value(ValueState),
    AfterParamCloseNl { tool: usize, seen: u64 },
    AfterParamClose { tool: usize, seen: u64 },
    AfterParamBranch { tool: usize, seen: u64 },
    CloseParamTag { tool: usize, key: usize, seen: u64, pos: u8 },
}

const PRE_FUNC: &[u8] = b"\n<function=";
const PARAM_EQ_TAIL: &[u8] = b"arameter=";
const FUNC_CLOSE_TAIL: &[u8] = b"function>";
const CLOSE_PARAM: &[u8] = b"</parameter>";
const TEXT_DELIM: &[u8] = b"\n</parameter>";

#[inline]
fn text_advance(k: u8, b: u8) -> u8 {
    let ki = k as usize;
    if TEXT_DELIM[ki] == b {
        k + 1
    } else if b == b'\n' {
        1
    } else {
        0
    }
}

fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

#[inline]
fn is_digit(b: u8) -> bool {
    b.is_ascii_digit()
}

// ---------------------------------------------------------------------------
// Token masks
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum MaskData {
    All,
    Allowed(Vec<u32>),
    Disallowed(Vec<u32>),
    /// Bit i set => token i allowed.
    Bitset(Vec<u64>),
}

#[derive(Clone, Debug)]
struct Mask {
    data: MaskData,
}

#[inline]
fn set_neg_inf(logits: &mut [f32], idx: usize) {
    if idx < logits.len() {
        logits[idx] = f32::NEG_INFINITY;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fill_neg_inf_avx2(p: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let v = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut i = 0usize;
    while i + 8 <= n {
        _mm256_storeu_ps(p.add(i), v);
        i += 8;
    }
    while i < n {
        *p.add(i) = f32::NEG_INFINITY;
        i += 1;
    }
}

#[inline]
fn fill_neg_inf(logits: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            unsafe {
                fill_neg_inf_avx2(logits.as_mut_ptr(), logits.len());
            }
            return;
        }
    }
    logits.fill(f32::NEG_INFINITY);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn mask_bitset_avx2(p: *mut f32, bits: &[u64], n: usize) {
    use std::arch::x86_64::*;
    let vneg = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut i = 0usize;
    while i + 8 <= n {
        let word = bits.get(i / 64).copied().unwrap_or(0);
        let byte = ((word >> (i % 64)) & 0xff) as u8;
        if byte == 0xff {
            // all allowed
        } else if byte == 0 {
            _mm256_storeu_ps(p.add(i), vneg);
        } else {
            for j in 0..8 {
                if (byte >> j) & 1 == 0 {
                    *p.add(i + j) = f32::NEG_INFINITY;
                }
            }
        }
        i += 8;
    }
    while i < n {
        let allowed = (bits.get(i / 64).copied().unwrap_or(0) >> (i % 64)) & 1 != 0;
        if !allowed {
            *p.add(i) = f32::NEG_INFINITY;
        }
        i += 1;
    }
}

#[derive(Default)]
struct ApplyScratch {
    vals: Vec<f32>,
}

impl Mask {
    fn apply(&self, logits: &mut [f32], scratch: &mut ApplyScratch) {
        match &self.data {
            MaskData::All => {}
            MaskData::Disallowed(ids) => {
                for &id in ids {
                    set_neg_inf(logits, id as usize);
                }
            }
            MaskData::Allowed(ids) => {
                scratch.vals.clear();
                scratch.vals.reserve(ids.len());
                for &id in ids {
                    let i = id as usize;
                    scratch.vals.push(if i < logits.len() { logits[i] } else { f32::NEG_INFINITY });
                }
                fill_neg_inf(logits);
                for (j, &id) in ids.iter().enumerate() {
                    let i = id as usize;
                    if i < logits.len() {
                        logits[i] = scratch.vals[j];
                    }
                }
            }
            MaskData::Bitset(bits) => {
                #[cfg(target_arch = "x86_64")]
                {
                    if std::is_x86_feature_detected!("avx2") {
                        unsafe {
                            mask_bitset_avx2(logits.as_mut_ptr(), bits, logits.len());
                        }
                        return;
                    }
                }
                for i in 0..logits.len() {
                    let allowed = (bits.get(i / 64).copied().unwrap_or(0) >> (i % 64)) & 1 != 0;
                    if !allowed {
                        logits[i] = f32::NEG_INFINITY;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Public grammar masker
// ---------------------------------------------------------------------------

#[derive(Default, Clone, Debug)]
pub struct GrammarStats {
    pub mask_calls: u64,
    pub dormant_calls: u64,
    pub active_calls: u64,
    pub cache_misses: u64,
    pub compile_ns: u64,
    pub apply_ns: u64,
    pub tokens_observed: u64,
    pub tool_calls_started: u64,
    pub tool_calls_finished: u64,
    pub invalid_tokens: u64,
}

pub struct ToolCallGrammar {
    pub tools: Vec<ToolSpec>,
    func_trie: Trie,
    param_tries: Vec<Trie>,
    req_masks: Vec<u64>,
    vocab: Arc<VocabIndex>,
    state: State,
    active: bool,
    cache: HashMap<State, Arc<Mask>>,
    scratch: ApplyScratch,
    pub stats: GrammarStats,
}

impl ToolCallGrammar {
    /// Fails on declarations the automaton cannot represent: empty names, names
    /// containing `>` or a newline, a parameter declared twice, or more than 64
    /// parameters.
    pub fn new(tools: Vec<ToolSpec>, vocab: Arc<VocabIndex>) -> Result<Self, String> {
        let named = |n: &str| !n.is_empty() && !n.contains(['>', '\n']);
        let mut func_trie = Trie::new();
        let mut param_tries = Vec::with_capacity(tools.len());
        let mut req_masks = Vec::with_capacity(tools.len());
        for (ti, tool) in tools.iter().enumerate() {
            if !named(&tool.name) || tool.params.iter().any(|p| !named(&p.name)) {
                return Err(format!("tool {:?} has an unusable function or parameter name", tool.name));
            }
            if tool.params.len() > 64 {
                return Err(format!("tool {:?} has more than 64 parameters", tool.name));
            }
            func_trie.insert(&tool.name, ti);
            let mut pt = Trie::new();
            for (pi, p) in tool.params.iter().enumerate() {
                // Two bits for one name: once used, the other bit would still
                // offer a name that can no longer be finished.
                if tool.params[..pi].iter().any(|q| q.name == p.name) {
                    return Err(format!("tool {:?} declares parameter {:?} twice", tool.name, p.name));
                }
                pt.insert(&p.name, pi);
            }
            let mut req = 0u64;
            for r in &tool.required {
                if let Some(pi) = tool.params.iter().position(|p| &p.name == r) {
                    req |= 1u64 << pi;
                }
            }
            param_tries.push(pt);
            req_masks.push(req);
        }
        Ok(Self {
            tools,
            func_trie,
            param_tries,
            req_masks,
            vocab,
            state: State::Dormant,
            active: false,
            cache: HashMap::new(),
            scratch: ApplyScratch::default(),
            stats: GrammarStats::default(),
        })
    }

    /// Tool specs from OpenAI-style declarations. Parameters without a single
    /// recognised `type` accept free text. Of properties with the same name the
    /// first counts, as in [`JsonValue::get`](npu4_core::json::JsonValue::get).
    pub fn specs(tools: &[ToolDef]) -> Vec<ToolSpec> {
        let mut out = Vec::with_capacity(tools.len());
        for t in tools.iter().filter(|t| !t.name.is_empty()) {
            let mut spec = ToolSpec::new(&t.name);
            let get = |key: &str| t.parameters().and_then(|p| p.get(key));
            for (name, schema) in get("properties").and_then(|v| v.as_obj()).unwrap_or(&[]) {
                if spec.params.iter().any(|p| p.name == *name) {
                    continue;
                }
                let ty = schema.get("type").and_then(|v| v.as_str()).unwrap_or("string");
                spec = spec.param(name, ParamKind::from_type_name(ty));
            }
            for name in get("required").and_then(|v| v.as_arr()).unwrap_or(&[]).iter().filter_map(|r| r.as_str()) {
                if spec.params.iter().any(|p| p.name == name) {
                    spec = spec.require(name);
                }
            }
            out.push(spec);
        }
        out
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.active
    }

    #[inline]
    #[cfg(test)]
    fn state(&self) -> &State {
        &self.state
    }

    /// Reset to dormant (before the next `<tool_call>` token).
    pub fn reset(&mut self) {
        self.state = State::Dormant;
        self.active = false;
    }

    #[inline]
    fn has_unseen(&self, tool: usize, seen: u64) -> bool {
        (self.param_tries[tool].nodes[0].subtree_mask & !seen) != 0
    }

    #[inline]
    fn can_close(&self, tool: usize, seen: u64) -> bool {
        (self.req_masks[tool] & !seen) == 0
    }

    // -----------------------------------------------------------------------
    // Byte-level DFA transition
    // -----------------------------------------------------------------------

    fn step_value(&self, vs: &ValueState, b: u8) -> Option<State> {
        let mk = |v: ValueState| Some(State::Value(v));
        let mut v = *vs;
        match v.mode {
            // ---- top-level strict integer ----
            VMode::IntStart => match b {
                b'-' => {
                    v.mode = VMode::IntNeg;
                    mk(v)
                }
                b'0' => {
                    v.mode = VMode::IntZero;
                    mk(v)
                }
                b'1'..=b'9' => {
                    v.mode = VMode::IntDigits;
                    mk(v)
                }
                _ => None,
            },
            VMode::IntNeg => match b {
                b'0' => {
                    v.mode = VMode::IntZero;
                    mk(v)
                }
                b'1'..=b'9' => {
                    v.mode = VMode::IntDigits;
                    mk(v)
                }
                _ => None,
            },
            VMode::IntZero => {
                if b == b'\n' {
                    Some(State::CloseParamTag {
                        tool: v.tool,
                        key: v.key,
                        seen: v.seen,
                        pos: 0,
                    })
                } else {
                    None
                }
            }
            VMode::IntDigits => {
                if is_digit(b) {
                    mk(v)
                } else if b == b'\n' {
                    Some(State::CloseParamTag {
                        tool: v.tool,
                        key: v.key,
                        seen: v.seen,
                        pos: 0,
                    })
                } else {
                    None
                }
            }
            // ---- top-level strict number ----
            VMode::NumStart => match b {
                b'-' => {
                    v.mode = VMode::NumNeg;
                    mk(v)
                }
                b'0' => {
                    v.mode = VMode::NumZero;
                    mk(v)
                }
                b'1'..=b'9' => {
                    v.mode = VMode::NumInt;
                    mk(v)
                }
                _ => None,
            },
            VMode::NumNeg => match b {
                b'0' => {
                    v.mode = VMode::NumZero;
                    mk(v)
                }
                b'1'..=b'9' => {
                    v.mode = VMode::NumInt;
                    mk(v)
                }
                _ => None,
            },
            VMode::NumZero => match b {
                b'.' => {
                    v.mode = VMode::NumDot;
                    mk(v)
                }
                b'e' | b'E' => {
                    v.mode = VMode::NumExpStart;
                    mk(v)
                }
                b'\n' => Some(State::CloseParamTag {
                    tool: v.tool,
                    key: v.key,
                    seen: v.seen,
                    pos: 0,
                }),
                _ => None,
            },
            VMode::NumInt => match b {
                b'0'..=b'9' => mk(v),
                b'.' => {
                    v.mode = VMode::NumDot;
                    mk(v)
                }
                b'e' | b'E' => {
                    v.mode = VMode::NumExpStart;
                    mk(v)
                }
                b'\n' => Some(State::CloseParamTag {
                    tool: v.tool,
                    key: v.key,
                    seen: v.seen,
                    pos: 0,
                }),
                _ => None,
            },
            VMode::NumDot => {
                if is_digit(b) {
                    v.mode = VMode::NumFrac;
                    mk(v)
                } else {
                    None
                }
            }
            VMode::NumFrac => match b {
                b'0'..=b'9' => mk(v),
                b'e' | b'E' => {
                    v.mode = VMode::NumExpStart;
                    mk(v)
                }
                b'\n' => Some(State::CloseParamTag {
                    tool: v.tool,
                    key: v.key,
                    seen: v.seen,
                    pos: 0,
                }),
                _ => None,
            },
            VMode::NumExpStart => match b {
                b'+' | b'-' => {
                    v.mode = VMode::NumExpSign;
                    mk(v)
                }
                b'0'..=b'9' => {
                    v.mode = VMode::NumExp;
                    mk(v)
                }
                _ => None,
            },
            VMode::NumExpSign => {
                if is_digit(b) {
                    v.mode = VMode::NumExp;
                    mk(v)
                } else {
                    None
                }
            }
            VMode::NumExp => match b {
                b'0'..=b'9' => mk(v),
                b'\n' => Some(State::CloseParamTag {
                    tool: v.tool,
                    key: v.key,
                    seen: v.seen,
                    pos: 0,
                }),
                _ => None,
            },
            // ---- top-level strict boolean ----
            VMode::BoolStart => match b {
                b't' => {
                    v.mode = VMode::BoolTrue(1);
                    mk(v)
                }
                b'f' => {
                    v.mode = VMode::BoolFalse(1);
                    mk(v)
                }
                _ => None,
            },
            VMode::BoolTrue(pos) => {
                let lit = b"true";
                if (pos as usize) < lit.len() && b == lit[pos as usize] {
                    if pos as usize + 1 == lit.len() {
                        v.mode = VMode::RootDoneNl;
                    } else {
                        v.mode = VMode::BoolTrue(pos + 1);
                    }
                    mk(v)
                } else {
                    None
                }
            }
            VMode::BoolFalse(pos) => {
                let lit = b"false";
                if (pos as usize) < lit.len() && b == lit[pos as usize] {
                    if pos as usize + 1 == lit.len() {
                        v.mode = VMode::RootDoneNl;
                    } else {
                        v.mode = VMode::BoolFalse(pos + 1);
                    }
                    mk(v)
                } else {
                    None
                }
            }
            // ---- top-level containers ----
            VMode::ArrStart => {
                if b == b'[' && v.push_frame(false) {
                    v.mode = VMode::JArrFirst;
                    mk(v)
                } else {
                    None
                }
            }
            VMode::ObjStart => {
                if b == b'{' && v.push_frame(true) {
                    v.mode = VMode::JObjFirst;
                    mk(v)
                } else {
                    None
                }
            }
            // ---- generic JSON ----
            VMode::JArrFirst => {
                if is_ws(b) {
                    mk(v)
                } else if b == b']' {
                    self.close_container(v)
                } else {
                    self.start_json_value(v, b).map(State::Value)
                }
            }
            VMode::JArrNext => {
                if is_ws(b) {
                    mk(v)
                } else {
                    self.start_json_value(v, b).map(State::Value)
                }
            }
            VMode::JArrAfter => {
                if is_ws(b) {
                    mk(v)
                } else if b == b',' {
                    v.mode = VMode::JArrNext;
                    mk(v)
                } else if b == b']' {
                    self.close_container(v)
                } else {
                    None
                }
            }
            VMode::JObjFirst => {
                if is_ws(b) {
                    mk(v)
                } else if b == b'}' {
                    self.close_container(v)
                } else if b == b'"' {
                    v.mode = VMode::JObjKey;
                    mk(v)
                } else {
                    None
                }
            }
            VMode::JObjNextKey => {
                if is_ws(b) {
                    mk(v)
                } else if b == b'"' {
                    v.mode = VMode::JObjKey;
                    mk(v)
                } else {
                    None
                }
            }
            VMode::JObjKey => match b {
                b'"' => {
                    v.mode = VMode::JObjColon;
                    mk(v)
                }
                b'\\' => {
                    v.mode = VMode::JObjKeyEsc;
                    mk(v)
                }
                c if c >= 0x20 => mk(v),
                _ => None,
            },
            VMode::JObjKeyEsc => {
                if matches!(b, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') {
                    v.mode = VMode::JObjKey;
                    mk(v)
                } else if b == b'u' {
                    v.mode = VMode::JObjKeyUni(0);
                    mk(v)
                } else {
                    None
                }
            }
            VMode::JObjKeyUni(n) => {
                if b.is_ascii_hexdigit() {
                    if n == 3 {
                        v.mode = VMode::JObjKey;
                    } else {
                        v.mode = VMode::JObjKeyUni(n + 1);
                    }
                    mk(v)
                } else {
                    None
                }
            }
            VMode::JObjColon => {
                if is_ws(b) {
                    mk(v)
                } else if b == b':' {
                    v.mode = VMode::JObjValue;
                    mk(v)
                } else {
                    None
                }
            }
            VMode::JObjValue => {
                if is_ws(b) {
                    mk(v)
                } else {
                    self.start_json_value(v, b).map(State::Value)
                }
            }
            VMode::JObjAfter => {
                if is_ws(b) {
                    mk(v)
                } else if b == b',' {
                    v.mode = VMode::JObjNextKey;
                    mk(v)
                } else if b == b'}' {
                    self.close_container(v)
                } else {
                    None
                }
            }
            VMode::JStr => match b {
                b'"' => self.complete_json_value(v).map(State::Value),
                b'\\' => {
                    v.mode = VMode::JStrEsc;
                    mk(v)
                }
                c if c >= 0x20 => mk(v),
                _ => None,
            },
            VMode::JStrEsc => {
                if matches!(b, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') {
                    v.mode = VMode::JStr;
                    mk(v)
                } else if b == b'u' {
                    v.mode = VMode::JStrUni(0);
                    mk(v)
                } else {
                    None
                }
            }
            VMode::JStrUni(n) => {
                if b.is_ascii_hexdigit() {
                    if n == 3 {
                        v.mode = VMode::JStr;
                    } else {
                        v.mode = VMode::JStrUni(n + 1);
                    }
                    mk(v)
                } else {
                    None
                }
            }
            // Generic JSON numbers: a non-number byte terminates the value and
            // is re-fed to the parent mode.
            VMode::JNumNeg => match b {
                b'0' => {
                    v.mode = VMode::JNumZero;
                    mk(v)
                }
                b'1'..=b'9' => {
                    v.mode = VMode::JNumInt;
                    mk(v)
                }
                _ => None,
            },
            VMode::JNumZero => match b {
                b'.' => {
                    v.mode = VMode::JNumDot;
                    mk(v)
                }
                b'e' | b'E' => {
                    v.mode = VMode::JNumExpStart;
                    mk(v)
                }
                _ => {
                    let mut done = v;
                    done.mode = self.after_json_value_mode(&done);
                    self.step_value(&done, b)
                }
            },
            VMode::JNumInt => match b {
                b'0'..=b'9' => mk(v),
                b'.' => {
                    v.mode = VMode::JNumDot;
                    mk(v)
                }
                b'e' | b'E' => {
                    v.mode = VMode::JNumExpStart;
                    mk(v)
                }
                _ => {
                    let mut done = v;
                    done.mode = self.after_json_value_mode(&done);
                    self.step_value(&done, b)
                }
            },
            VMode::JNumDot => {
                if is_digit(b) {
                    v.mode = VMode::JNumFrac;
                    mk(v)
                } else {
                    None
                }
            }
            VMode::JNumFrac => match b {
                b'0'..=b'9' => mk(v),
                b'e' | b'E' => {
                    v.mode = VMode::JNumExpStart;
                    mk(v)
                }
                _ => {
                    let mut done = v;
                    done.mode = self.after_json_value_mode(&done);
                    self.step_value(&done, b)
                }
            },
            VMode::JNumExpStart => match b {
                b'+' | b'-' => {
                    v.mode = VMode::JNumExpSign;
                    mk(v)
                }
                b'0'..=b'9' => {
                    v.mode = VMode::JNumExp;
                    mk(v)
                }
                _ => None,
            },
            VMode::JNumExpSign => {
                if is_digit(b) {
                    v.mode = VMode::JNumExp;
                    mk(v)
                } else {
                    None
                }
            }
            VMode::JNumExp => match b {
                b'0'..=b'9' => mk(v),
                _ => {
                    let mut done = v;
                    done.mode = self.after_json_value_mode(&done);
                    self.step_value(&done, b)
                }
            },
            VMode::JLitTrue(pos) => {
                let lit = b"true";
                if (pos as usize) < lit.len() && b == lit[pos as usize] {
                    if pos as usize + 1 == lit.len() {
                        v.mode = self.after_json_value_mode(&v);
                    } else {
                        v.mode = VMode::JLitTrue(pos + 1);
                    }
                    mk(v)
                } else {
                    None
                }
            }
            VMode::JLitFalse(pos) => {
                let lit = b"false";
                if (pos as usize) < lit.len() && b == lit[pos as usize] {
                    if pos as usize + 1 == lit.len() {
                        v.mode = self.after_json_value_mode(&v);
                    } else {
                        v.mode = VMode::JLitFalse(pos + 1);
                    }
                    mk(v)
                } else {
                    None
                }
            }
            VMode::JLitNull(pos) => {
                let lit = b"null";
                if (pos as usize) < lit.len() && b == lit[pos as usize] {
                    if pos as usize + 1 == lit.len() {
                        v.mode = self.after_json_value_mode(&v);
                    } else {
                        v.mode = VMode::JLitNull(pos + 1);
                    }
                    mk(v)
                } else {
                    None
                }
            }
            VMode::RootDoneNl => {
                if b == b'\n' {
                    Some(State::CloseParamTag {
                        tool: v.tool,
                        key: v.key,
                        seen: v.seen,
                        pos: 0,
                    })
                } else {
                    None
                }
            }
            VMode::Text { k } => {
                let nk = text_advance(k, b);
                if nk as usize == TEXT_DELIM.len() {
                    Some(State::AfterParamCloseNl {
                        tool: v.tool,
                        seen: v.seen,
                    })
                } else {
                    v.mode = VMode::Text { k: nk };
                    mk(v)
                }
            }
        }
    }

    fn start_json_value(&self, mut v: ValueState, b: u8) -> Option<ValueState> {
        match b {
            b'[' => {
                if !v.push_frame(false) {
                    return None;
                }
                v.mode = VMode::JArrFirst;
            }
            b'{' => {
                if !v.push_frame(true) {
                    return None;
                }
                v.mode = VMode::JObjFirst;
            }
            b'"' => v.mode = VMode::JStr,
            b't' => v.mode = VMode::JLitTrue(1),
            b'f' => v.mode = VMode::JLitFalse(1),
            b'n' => v.mode = VMode::JLitNull(1),
            b'-' => v.mode = VMode::JNumNeg,
            b'0' => v.mode = VMode::JNumZero,
            b'1'..=b'9' => v.mode = VMode::JNumInt,
            _ => return None,
        }
        Some(v)
    }

    fn after_json_value_mode(&self, v: &ValueState) -> VMode {
        match v.top_is_object() {
            None => VMode::RootDoneNl,
            Some(false) => VMode::JArrAfter,
            Some(true) => VMode::JObjAfter,
        }
    }

    fn complete_json_value(&self, mut v: ValueState) -> Option<ValueState> {
        v.mode = self.after_json_value_mode(&v);
        Some(v)
    }

    fn close_container(&self, mut v: ValueState) -> Option<State> {
        v.pop_frame()?;
        v.mode = self.after_json_value_mode(&v);
        Some(State::Value(v))
    }

    fn step_byte(&self, state: &State, b: u8) -> Option<State> {
        match state {
            State::Dormant | State::Closed | State::CloseCall => None,
            State::PreFunc { pos } => {
                let p = *pos as usize;
                if p < PRE_FUNC.len() && PRE_FUNC[p] == b {
                    if p + 1 == PRE_FUNC.len() {
                        Some(State::FuncName { node: 0 })
                    } else {
                        Some(State::PreFunc { pos: pos + 1 })
                    }
                } else {
                    None
                }
            }
            State::FuncName { node } => {
                if b == b'>' {
                    self.func_trie.nodes[*node]
                        .terminal
                        .map(|tool| State::AfterFuncGt { tool })
                } else {
                    self.func_trie
                        .edge(*node, b)
                        .map(|n| State::FuncName { node: n })
                }
            }
            State::AfterFuncGt { tool } => {
                if b == b'\n' {
                    Some(State::BodyOpen {
                        tool: *tool,
                        seen: 0,
                    })
                } else {
                    None
                }
            }
            State::BodyOpen { tool, seen } => {
                if b == b'<' {
                    Some(State::BodyBranch {
                        tool: *tool,
                        seen: *seen,
                    })
                } else {
                    None
                }
            }
            State::BodyBranch { tool, seen } => match b {
                b'/' if self.can_close(*tool, *seen) => Some(State::FuncClose {
                    tool: *tool,
                    seen: *seen,
                    pos: 0,
                }),
                b'p' if self.has_unseen(*tool, *seen) => Some(State::ParamEq {
                    tool: *tool,
                    seen: *seen,
                    pos: 0,
                }),
                _ => None,
            },
            State::ParamEq { tool, seen, pos } => {
                let p = *pos as usize;
                if p < PARAM_EQ_TAIL.len() && PARAM_EQ_TAIL[p] == b {
                    if p + 1 == PARAM_EQ_TAIL.len() {
                        Some(State::ParamName {
                            tool: *tool,
                            node: 0,
                            seen: *seen,
                        })
                    } else {
                        Some(State::ParamEq {
                            tool: *tool,
                            seen: *seen,
                            pos: pos + 1,
                        })
                    }
                } else {
                    None
                }
            }
            State::ParamName { tool, node, seen } => {
                if b == b'>' {
                    if let Some(key) = self.param_tries[*tool].nodes[*node].terminal {
                        let bit = 1u64 << key;
                        if (*seen & bit) == 0 {
                            return Some(State::ParamGtNl {
                                tool: *tool,
                                key,
                                seen: *seen | bit,
                            });
                        }
                    }
                    None
                } else if let Some(ch) = self.param_tries[*tool].edge(*node, b) {
                    if (self.param_tries[*tool].nodes[ch].subtree_mask & !*seen) != 0 {
                        Some(State::ParamName {
                            tool: *tool,
                            node: ch,
                            seen: *seen,
                        })
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            State::ParamGtNl { tool, key, seen } => {
                if b == b'\n' {
                    let kind = self.tools[*tool].params[*key].kind;
                    let mode = match kind {
                        ParamKind::Integer => VMode::IntStart,
                        ParamKind::Number => VMode::NumStart,
                        ParamKind::Boolean => VMode::BoolStart,
                        ParamKind::Array => VMode::ArrStart,
                        ParamKind::Object => VMode::ObjStart,
                        // This newline may be the one before `</parameter>`.
                        ParamKind::String | ParamKind::Any => VMode::Text { k: 1 },
                    };
                    Some(State::Value(ValueState {
                        tool: *tool,
                        key: *key,
                        seen: *seen,
                        kind,
                        mode,
                        stack_bits: 0,
                        stack_depth: 0,
                    }))
                } else {
                    None
                }
            }
            State::Value(vs) => self.step_value(vs, b),
            State::CloseParamTag {
                tool,
                key,
                seen,
                pos,
            } => {
                let p = *pos as usize;
                if p < CLOSE_PARAM.len() && CLOSE_PARAM[p] == b {
                    if p + 1 == CLOSE_PARAM.len() {
                        Some(State::AfterParamCloseNl {
                            tool: *tool,
                            seen: *seen,
                        })
                    } else {
                        Some(State::CloseParamTag {
                            tool: *tool,
                            key: *key,
                            seen: *seen,
                            pos: pos + 1,
                        })
                    }
                } else {
                    None
                }
            }
            State::AfterParamCloseNl { tool, seen } => {
                if b == b'\n' {
                    Some(State::AfterParamClose {
                        tool: *tool,
                        seen: *seen,
                    })
                } else {
                    None
                }
            }
            State::AfterParamClose { tool, seen } => {
                if b == b'<' {
                    Some(State::AfterParamBranch {
                        tool: *tool,
                        seen: *seen,
                    })
                } else {
                    None
                }
            }
            State::AfterParamBranch { tool, seen } => match b {
                b'/' if self.can_close(*tool, *seen) => Some(State::FuncClose {
                    tool: *tool,
                    seen: *seen,
                    pos: 0,
                }),
                b'p' if self.has_unseen(*tool, *seen) => Some(State::ParamEq {
                    tool: *tool,
                    seen: *seen,
                    pos: 0,
                }),
                _ => None,
            },
            State::FuncClose { tool, seen, pos } => {
                let p = *pos as usize;
                if p < FUNC_CLOSE_TAIL.len() && FUNC_CLOSE_TAIL[p] == b {
                    if p + 1 == FUNC_CLOSE_TAIL.len() {
                        Some(State::FuncAfterNl)
                    } else {
                        Some(State::FuncClose {
                            tool: *tool,
                            seen: *seen,
                            pos: pos + 1,
                        })
                    }
                } else {
                    None
                }
            }
            State::FuncAfterNl => {
                if b == b'\n' {
                    Some(State::CloseCall)
                } else {
                    None
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Mask compilation
    // -----------------------------------------------------------------------

    fn simulate_token(&self, state: &State, id: u32) -> Option<State> {
        // The tag spelled out in ordinary tokens does not close a call: the
        // output parser could not tell it from the text of a value.
        if id == self.vocab.close_id {
            return (*state == State::CloseCall).then_some(State::Closed);
        }
        if *self.vocab.is_special.get(id as usize)? {
            return None;
        }
        let bytes = self.vocab.token(id);
        if bytes.is_empty() {
            return None;
        }
        let mut cur = *state;
        for &b in bytes {
            cur = self.step_byte(&cur, b)?;
        }
        Some(cur)
    }

    fn compile_text_mask(&self, vs: &ValueState) -> Mask {
        let k = match vs.mode {
            VMode::Text { k } => k as usize,
            _ => unreachable!(),
        };
        // Start with all special tokens disallowed.
        let mut disallowed: Vec<u32> = self.vocab.special_ids.clone();
        // Text is free-form: every byte is allowed unless a token completes
        // `\n</parameter>` and then violates the after-close grammar. Because
        // no vocab token contains a full `\n</parameter>`, only tokens whose
        // first byte matches the next delimiter byte (or starts with newline)
        // can possibly complete it; test those candidates.
        let state = State::Value(*vs);
        let mut seen_candidate = vec![false; self.vocab.len];
        let start_byte = TEXT_DELIM[k];
        let mut candidate_ids: Vec<u32> = Vec::new();
        for b1 in 0..=255usize {
            candidate_ids.clear();
            for &id in &self.vocab.single[b1] {
                if b1 == start_byte as usize {
                    candidate_ids.push(id);
                }
            }
            let key = ((start_byte as usize) << 8) | b1;
            for &id in &self.vocab.pairs[key] {
                candidate_ids.push(id);
            }
            for &id in &candidate_ids {
                if seen_candidate[id as usize] {
                    continue;
                }
                seen_candidate[id as usize] = true;
                if self.vocab.is_special[id as usize] {
                    continue;
                }
                if self.simulate_token(&state, id).is_none() {
                    disallowed.push(id);
                }
            }
        }
        // Also tokens starting with newline can change k to 1 and potentially
        // complete the delimiter later inside the same token; no vocab token
        // contains `</parameter>` so they cannot close, but verify tokens that
        // contain a newline and '<' just in case.
        for id in 0..self.vocab.len as u32 {
            if self.vocab.is_special[id as usize] {
                continue;
            }
            let bytes = self.vocab.token(id);
            if bytes.is_empty() {
                // Unassigned id.
                disallowed.push(id);
                continue;
            }
            if bytes.contains(&b'\n') && bytes.contains(&b'<') {
                if !seen_candidate[id as usize] {
                    seen_candidate[id as usize] = true;
                    if self.simulate_token(&state, id).is_none() {
                        disallowed.push(id);
                    }
                }
            }
        }
        disallowed.sort_unstable();
        disallowed.dedup();
        // If somehow almost everything is disallowed, fall back to full scan.
        if disallowed.len() > self.vocab.len / 2 {
            return self.compile_general_mask(&state);
        }
        Mask {
            data: MaskData::Disallowed(disallowed),
        }
    }

    fn compile_general_mask(&self, state: &State) -> Mask {
        let n = self.vocab.len;
        let mut allowed: Vec<u32> = Vec::new();
        let mut bits: Vec<u64> = vec![0u64; (n + 63) / 64];
        let push_allowed = |id: u32, allowed: &mut Vec<u32>, bits: &mut [u64]| {
            allowed.push(id);
            bits[id as usize / 64] |= 1u64 << (id as usize % 64);
        };
        for b0 in 0..=255usize {
            let s1 = match self.step_byte(state, b0 as u8) {
                Some(s) => s,
                None => continue,
            };
            // Single-byte tokens (special tokens are never 1 byte in this vocab,
            // but keep the guard explicit).
            for &id in &self.vocab.single[b0] {
                if self.vocab.is_special[id as usize] {
                    continue;
                }
                push_allowed(id, &mut allowed, &mut bits);
            }
            // Multi-byte tokens: check second byte transition first, then skip
            // whole 2-byte buckets that cannot start a valid token.
            for b1 in 0..=255usize {
                let key = (b0 << 8) | b1;
                let bucket = &self.vocab.pairs[key];
                if bucket.is_empty() {
                    continue;
                }
                let s2 = match self.step_byte(&s1, b1 as u8) {
                    Some(s) => s,
                    None => continue,
                };
                for &id in bucket {
                    if self.vocab.is_special[id as usize] {
                        continue;
                    }
                    let bytes = self.vocab.token(id);
                    let mut cur = s2;
                    let mut ok = true;
                    for &b in &bytes[2..] {
                        match self.step_byte(&cur, b) {
                            Some(next) => cur = next,
                            None => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok {
                        push_allowed(id, &mut allowed, &mut bits);
                    }
                }
            }
        }
        if self.simulate_token(state, self.vocab.close_id).is_some() {
            push_allowed(self.vocab.close_id, &mut allowed, &mut bits);
        }
        allowed.sort_unstable();
        let disallowed_count = n - allowed.len();
        if allowed.len() == n {
            Mask {
                data: MaskData::All,
            }
        } else if allowed.len() <= 4096 && allowed.len() <= disallowed_count {
            Mask {
                data: MaskData::Allowed(allowed),
            }
        } else if disallowed_count <= 4096 {
            let mut disallowed = Vec::with_capacity(disallowed_count);
            for (wi, &w) in bits.iter().enumerate() {
                for bit in 0..64usize {
                    let idx = wi * 64 + bit;
                    if idx >= n {
                        break;
                    }
                    if (w >> bit) & 1 == 0 {
                        disallowed.push(idx as u32);
                    }
                }
            }
            Mask {
                data: MaskData::Disallowed(disallowed),
            }
        } else {
            Mask {
                data: MaskData::Bitset(bits),
            }
        }
    }

    fn compile_mask(&self, state: &State) -> Mask {
        if let State::Value(vs) = state {
            if matches!(vs.mode, VMode::Text { .. }) {
                return self.compile_text_mask(vs);
            }
        }
        self.compile_general_mask(state)
    }

    #[inline]
    fn get_mask(&mut self, state: &State) -> Arc<Mask> {
        if let Some(m) = self.cache.get(state) {
            return m.clone();
        }
        let t0 = Instant::now();
        let mask = Arc::new(self.compile_mask(state));
        let ns = t0.elapsed().as_nanos() as u64;
        self.stats.cache_misses += 1;
        self.stats.compile_ns += ns;
        self.cache.insert(*state, mask.clone());
        mask
    }

    // -----------------------------------------------------------------------
    // Engine API
    // -----------------------------------------------------------------------

    /// Apply the grammar mask to `logits` in place. Returns `false` immediately
    /// (zero work) when dormant, i.e. before `<tool_call>` or after
    /// `</tool_call>`. When active, disallowed tokens are set to -inf.
    pub fn mask_logits(&mut self, logits: &mut [f32]) -> bool {
        self.stats.mask_calls += 1;
        if !self.active {
            self.stats.dormant_calls += 1;
            return false;
        }
        self.stats.active_calls += 1;
        let state = self.state;
        let mask = self.get_mask(&state);
        let t0 = Instant::now();
        mask.apply(logits, &mut self.scratch);
        self.stats.apply_ns += t0.elapsed().as_nanos() as u64;
        true
    }

    /// Observe the chosen token. Returns true if the token was valid. Before
    /// activation, only `<tool_call>` activates the grammar; all
    /// other tokens are accepted unconditionally (true). When a complete
    /// `</tool_call>` is consumed the grammar returns to dormant so a later
    /// tool call can be constrained too.
    pub fn observe(&mut self, token_id: u32) -> bool {
        self.stats.tokens_observed += 1;
        if !self.active {
            if token_id == self.vocab.open_id {
                self.active = true;
                self.state = State::PreFunc { pos: 0 };
                self.stats.tool_calls_started += 1;
                let st = self.state;
                let _ = self.get_mask(&st);
            }
            return true;
        }
        let special = token_id < self.vocab.len as u32
            && self.vocab.is_special[token_id as usize];
        if special && token_id != self.vocab.close_id {
            self.stats.invalid_tokens += 1;
            self.active = false;
            self.state = State::Dormant;
            return false;
        }
        match self.simulate_token(&self.state, token_id) {
            Some(next) => {
                if next == State::Closed {
                    self.active = false;
                    self.state = State::Dormant;
                    self.stats.tool_calls_finished += 1;
                } else {
                    self.state = next;
                    // Warm the mask for the next state now so per-token
                    // mask_logits stays a pure cached apply (<20 us).
                    let st = self.state;
                    let _ = self.get_mask(&st);
                }
                true
            }
            None => {
                self.stats.invalid_tokens += 1;
                self.active = false;
                self.state = State::Dormant;
                false
            }
        }
    }

    /// Debug helper: is `token_id` currently allowed?
    pub fn token_allowed(&mut self, token_id: u32) -> bool {
        if !self.active {
            return true;
        }
        let state = self.state;
        let mask = self.get_mask(&state);
        match &mask.data {
            MaskData::All => true,
            MaskData::Allowed(ids) => ids.binary_search(&token_id).is_ok(),
            MaskData::Disallowed(ids) => ids.binary_search(&token_id).is_err(),
            MaskData::Bitset(bits) => {
                let i = token_id as usize;
                i < self.vocab.len && (bits[i / 64] >> (i % 64)) & 1 != 0
            }
        }
    }

    /// Warm the mask cache for the active state (ignored while dormant).
    pub fn warm_current(&mut self) {
        if self.active {
            let state = self.state;
            let _ = self.get_mask(&state);
        }
    }

    /// Number of cached state masks (debug/benchmark).
    pub fn cached_masks(&self) -> usize {
        self.cache.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::ToyCodec;
    use npu4_core::json::parse_str;

    fn test_tools() -> Vec<ToolSpec> {
        vec![
            ToolSpec::new("read_file")
                .required_param("path", ParamKind::String)
                .param("max_lines", ParamKind::Integer),
            ToolSpec::new("write_file")
                .required_param("path", ParamKind::String)
                .required_param("content", ParamKind::String),
            ToolSpec::new("run_cmd")
                .required_param("cmd", ParamKind::String)
                .param("timeout", ParamKind::Number)
                .param("background", ParamKind::Boolean)
                .param("env", ParamKind::Array)
                .param("options", ParamKind::Object),
            ToolSpec::new("search")
                .required_param("query", ParamKind::String)
                .param("want_json", ParamKind::Object),
        ]
    }

    fn vocab(tk: &ToyCodec) -> Arc<VocabIndex> {
        Arc::new(VocabIndex::new(tk).unwrap())
    }

    fn run_valid_call(
        tk: &ToyCodec,
        grammar: &mut ToolCallGrammar,
        call_text: &str,
    ) -> Vec<u32> {
        // Include some leading chat text + <tool_call> itself.
        let text = format!("Let me do that.\n{}", call_text);
        let ids = tk.encode(&text);
        let mut logits = vec![0.0f32; tk.vocab_len()];
        for (i, &id) in ids.iter().enumerate() {
            if grammar.is_active() {
                for (j, x) in logits.iter_mut().enumerate() {
                    *x = if j == id as usize { 10.0 } else { 0.0 };
                }
                grammar.mask_logits(&mut logits);
                assert!(
                    logits[id as usize].is_finite(),
                    "valid token {} at step {} masked (state {:?}, tok {:?})",
                    id,
                    i,
                    grammar.state(),
                    tk.text(id)
                );
                // argmax remains the valid token.
                assert_eq!(
                    npu4_cpu::logits::argmax_f32(&logits),
                    id,
                    "argmax lost at step {} state {:?}",
                    i,
                    grammar.state()
                );
            }
            assert!(
                grammar.observe(id),
                "observe rejected valid token {} at step {} state {:?}",
                id,
                i,
                grammar.state()
            );
        }
        assert!(!grammar.is_active(), "grammar still active after call");
        ids
    }

    #[test]
    fn valid_tool_calls_pass_with_zero_false_rejections() {
        let tk = ToyCodec::new();
        let v = vocab(&tk);
        let tools = test_tools();
        let mut g = ToolCallGrammar::new(tools.clone(), v.clone()).unwrap();

        let calls = [
            "<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/rate_limit.py\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/x.py\n</parameter>\n<parameter=max_lines>\n120\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<function=write_file>\n<parameter=path>\n/tmp/a b.txt\n</parameter>\n<parameter=content>\nline one\nline two with <xml> & stuff\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<function=run_cmd>\n<parameter=cmd>\nls -la\n</parameter>\n<parameter=timeout>\n12.5e-1\n</parameter>\n<parameter=background>\ntrue\n</parameter>\n<parameter=env>\n[[\"A=1\", 2, {\"k\": true}], null, -3.25e+2]\n</parameter>\n<parameter=options>\n{\"dry_run\": false, \"n\": 3, \"arr\": [1, 2], \"nested\": {\"s\": \"hi\"}}\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<function=search>\n<parameter=query>\nhello world\n</parameter>\n</function>\n</tool_call>",
        ];
        for c in calls {
            run_valid_call(&tk, &mut g, c);
        }
    }

    #[test]
    fn dormant_before_tool_call_and_after_close() {
        let tk = ToyCodec::new();
        let v = vocab(&tk);
        let mut g = ToolCallGrammar::new(test_tools(), v).unwrap();
        let mut logits = vec![0.0f32; tk.vocab_len()];
        logits[42] = 5.0;
        assert!(!g.mask_logits(&mut logits));
        assert_eq!(logits[42], 5.0);
        assert!(!g.is_active());
        // Normal text tokens do not activate.
        let ids = tk.encode("Hello, what is 2+2?");
        for id in ids {
            assert!(g.observe(id));
            assert!(!g.is_active());
        }
        assert!(g.observe(g.vocab.open_id));
        assert!(g.is_active());
        // Invalid observe deactivates safely.
        let bad = g.observe(tk.encode("q")[0]);
        assert!(!bad);
        assert!(!g.is_active());
    }

    #[test]
    fn masks_hallucinated_function_name() {
        let tk = ToyCodec::new();
        let v = vocab(&tk);
        let mut g = ToolCallGrammar::new(test_tools(), v).unwrap();
        // Drive to just after "<tool_call>\n<function="
        let prefix = tk.encode("x<tool_call>\n<function=");
        for &id in &prefix {
            assert!(g.observe(id));
        }
        // The model wants to emit "shell_exec>" as function name.
        let bad_ids = tk.encode("shell_exec");
        assert!(!bad_ids.is_empty());
        let mut logits = vec![0.0f32; tk.vocab_len()];
        for &bid in &bad_ids {
            logits[bid as usize] = 100.0;
        }
        // Dump a token of a hallucinated name path: encode full name tail and test first token.
        let first = bad_ids[0];
        assert!(
            !g.token_allowed(first),
            "hallucinated function token {:?} should be masked",
            tk.text(first)
        );
        // Also validate a real tool name token is allowed.
        let good = tk.encode("read_file");
        assert!(g.token_allowed(good[0]), "valid function token masked");
    }

    #[test]
    fn masks_unknown_param_key_and_missing_required_close() {
        let tk = ToyCodec::new();
        let v = vocab(&tk);
        let mut g = ToolCallGrammar::new(test_tools(), v).unwrap();
        let prefix = tk.encode("x<tool_call>\n<function=read_file>\n<parameter=");
        for &id in &prefix {
            assert!(g.observe(id));
        }
        let bad = tk.encode("bogus_key")[0];
        assert!(!g.token_allowed(bad), "unknown parameter key should be masked");
        let good = tk.encode("path")[0];
        assert!(g.token_allowed(good));
        // Feed optional max_lines first; required path is still missing, so
        // closing </function> must remain masked.
        let mut g2 = ToolCallGrammar::new(test_tools(), Arc::new(VocabIndex::new(&tk).unwrap())).unwrap();
        let prefix2 = tk.encode("x<tool_call>\n<function=read_file>\n<parameter=max_lines>\n5\n</parameter>\n");
        for &id in &prefix2 {
            assert!(g2.observe(id), "failed advancing seen param path state at {:?}", tk.text(id));
        }
        let close = tk.encode("</function>");
        let first_close = close[0];
        assert!(
            !g2.token_allowed(first_close),
            "closing function before required param must be masked"
        );
        // Valid next token: starting next parameter.
        let p3 = tk.encode("<parameter=path>\nfoo\n</parameter>\n");
        for &id in &p3 {
            assert!(g2.observe(id), "failed closing required param at {:?}", tk.text(id));
        }
        // After newline following </parameter>, </function> now allowed.
        let final_tail = tk.encode("</function>\n</tool_call>");
        for &id in &final_tail {
            assert!(g2.token_allowed(id));
            assert!(g2.observe(id), "failed final close at {:?}", tk.text(id));
        }
    }

    #[test]
    fn masks_broken_json_values() {
        let tk = ToyCodec::new();
        let v = vocab(&tk);
        let mut g = ToolCallGrammar::new(test_tools(), v).unwrap();
        // run_cmd requires cmd; drive straight to options object value.
        let prefix = tk.encode(
            "x<tool_call>\n<function=run_cmd>\n<parameter=cmd>\nls\n</parameter>\n<parameter=options>\n{\"a\": [1, 2,");
        for &id in &prefix {
            assert!(g.observe(id), "prefix rejected at {:?}", tk.text(id));
        }
        // After a comma a value is required: ']' and '}' must be masked.
        let close_bracket = tk.encode("]")[0];
        let close_brace = tk.encode("}")[0];
        assert!(!g.token_allowed(close_bracket), "trailing comma ] must be masked");
        assert!(!g.token_allowed(close_brace), "trailing comma }} must be masked");
        let one = tk.encode("1")[0];
        assert!(g.token_allowed(one), "valid value token after comma allowed");
        // Test integer param rejects decimal point:
        let mut g2 = ToolCallGrammar::new(test_tools(), Arc::new(VocabIndex::new(&tk).unwrap())).unwrap();
        let p2 = tk.encode(
            "x<tool_call>\n<function=read_file>\n<parameter=path>\np\n</parameter>\n<parameter=max_lines>\n12");
        for &id in &p2 {
            assert!(g2.observe(id));
        }
        let dot = tk.encode(".")[0];
        assert!(!g2.token_allowed(dot), "integer decimal point must be masked");
        // But newline closing value is allowed.
        let nl = tk.encode("\n")[0];
        assert!(g2.token_allowed(nl));
    }

    /// With one parameter used up, no prefix leading only to it may be started:
    /// that would leave the model with every token masked.
    #[test]
    fn used_parameters_leave_no_dead_ends() {
        let tk = ToyCodec::new();
        let mut g = ToolCallGrammar::new(test_tools(), vocab(&tk)).unwrap();
        for id in tk.encode("<tool_call>\n<function=read_file>\n<parameter=path>\nx\n</parameter>\n<parameter=") {
            assert!(g.observe(id));
        }
        assert!(!g.token_allowed(tk.encode("p")[0]));
        assert!(g.token_allowed(tk.encode("m")[0]));
    }

    fn defs(json: &str) -> Vec<ToolDef> {
        parse_str(json).unwrap().as_arr().unwrap().iter().map(ToolDef::from_json).collect()
    }

    fn any_allowed(g: &mut ToolCallGrammar, tk: &ToyCodec) -> bool {
        (0..tk.vocab_len() as u32).any(|t| g.token_allowed(t))
    }

    /// The newline after `<parameter=path>` is also the one before
    /// `</parameter>`, so nothing between them is an empty value.
    #[test]
    fn a_text_value_may_be_empty() {
        let tk = ToyCodec::new();
        let mut g = ToolCallGrammar::new(test_tools(), vocab(&tk)).unwrap();
        run_valid_call(&tk, &mut g, "<tool_call>\n<function=read_file>\n<parameter=path>\n</parameter>\n</function>\n</tool_call>");
        for id in tk.encode("<tool_call>\n<function=read_file>\n<parameter=path>\n</parameter>\n<parameter=") {
            assert!(g.token_allowed(id) && g.observe(id));
        }
        assert!(!g.token_allowed(tk.encode("path")[0]), "still inside the value");
    }

    #[test]
    fn a_property_declared_twice_leaves_no_dead_end() {
        let tk = ToyCodec::new();
        let tools = defs(
            r#"[{"name":"read_file","parameters":{"properties":
                {"path":{"type":"string"},"path":{"type":"integer"},"n":{"type":"integer"}},"required":["path"]}}]"#,
        );
        let mut g = ToolCallGrammar::new(ToolCallGrammar::specs(&tools), vocab(&tk)).unwrap();
        let text = "\n<function=read_file>\n<parameter=path>\nx\n</parameter>\n<parameter=path";
        for id in std::iter::once(g.vocab.open_id).chain(text.bytes().map(u32::from)) {
            if !g.token_allowed(id) {
                // `path` is used up, so its first letter is already refused.
                assert_eq!(id, u32::from(b'p'));
                break;
            }
            assert!(g.observe(id));
            assert!(any_allowed(&mut g, &tk), "stuck");
        }
        assert!(g.is_active() && g.token_allowed(u32::from(b'n')));

        let twice = ToolSpec::new("f").param("a", ParamKind::String).param("a", ParamKind::Integer);
        assert!(ToolCallGrammar::new(vec![twice], vocab(&tk)).is_err());
    }

    #[test]
    fn only_the_token_closes_a_call() {
        let tk = ToyCodec::new();
        let mut g = ToolCallGrammar::new(test_tools(), vocab(&tk)).unwrap();
        for id in tk.encode("<tool_call>\n<function=read_file>\n<parameter=path>\nx\n</parameter>\n</function>\n") {
            assert!(g.observe(id));
        }
        let allowed: Vec<u32> = (0..tk.vocab_len() as u32).filter(|&t| g.token_allowed(t)).collect();
        assert_eq!(allowed, [g.vocab.close_id]);
        assert!(g.observe(g.vocab.close_id) && !g.is_active());
    }

    #[test]
    fn specs_come_from_json_schema_and_bad_ones_are_refused() {
        let tk = ToyCodec::new();
        let tool = |params: &str| {
            ToolDef::from_json(&parse_str(&format!(r#"{{"function":{{"name":"f","parameters":{params}}}}}"#)).unwrap())
        };
        let specs = ToolCallGrammar::specs(&[tool(
            r#"{"properties":{"n":{"type":"integer"},"s":{},"u":{"type":["string","null"]}},"required":["n","ghost"]}"#,
        )]);
        assert_eq!(specs[0].required, ["n"]);
        let kinds: Vec<_> = specs[0].params.iter().map(|p| p.kind).collect();
        assert_eq!(kinds, [ParamKind::Integer, ParamKind::String, ParamKind::String]);

        let many: Vec<String> = (0..65).map(|i| format!(r#""p{i}":{{}}"#)).collect();
        let many = format!(r#"{{"properties":{{{}}}}}"#, many.join(","));
        for bad in [many.as_str(), r#"{"properties":{"":{}}}"#, r#"{"properties":{"a>b":{}}}"#] {
            assert!(ToolCallGrammar::new(ToolCallGrammar::specs(&[tool(bad)]), vocab(&tk)).is_err());
        }
        // More tools than mask bits is fine: only parameters are tracked.
        let tools = (0..100).map(|i| ToolSpec::new(&format!("tool_{i}"))).collect();
        let mut g = ToolCallGrammar::new(tools, vocab(&tk)).unwrap();
        for id in tk.encode("<tool_call>\n<function=tool_99>\n</function>\n</tool_call>") {
            assert!(g.observe(id));
        }
        assert_eq!(g.stats.tool_calls_finished, 1);
    }
}
