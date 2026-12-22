//! Generated tokens to API deltas: reasoning, content and tool calls.

use npu4_backend::chat::{ToolCall, ToolDef};
use npu4_backend::TokenCodec;
use npu4_core::json::{parse_str, JsonValue};

#[derive(Debug, Clone, PartialEq)]
pub enum Delta {
    Reasoning(String),
    Content(String),
    ToolCall(ToolCall),
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ParsedAssistant {
    pub reasoning_content: String,
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
}

fn fnv1a(parts: &[&[u8]]) -> u64 {
    parts.iter().flat_map(|p| p.iter()).fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
}

/// The value of a tool parameter. XML carries only text; parameters declared
/// with a non-string type are converted if the text is valid JSON.
fn argument(tool: Option<&ToolDef>, key: &str, raw: &str) -> JsonValue {
    let schema = tool.and_then(|t| t.parameters()?.get("properties")?.get(key)?.get("type")?.as_str());
    if matches!(schema, Some("integer" | "number" | "boolean" | "array" | "object" | "null")) {
        let text = raw.trim();
        let digits = text.strip_prefix('-').unwrap_or(text);
        match parse_str(text) {
            // Longer integers do not survive the trip through f64, and neither
            // do numbers beyond its range.
            Ok(JsonValue::Number(_)) if digits.len() > 15 && digits.bytes().all(|b| b.is_ascii_digit()) => {}
            Ok(JsonValue::Number(n)) if !n.is_finite() => {}
            Ok(JsonValue::String(_)) | Err(_) => {}
            Ok(v) => return v,
        }
    }
    JsonValue::String(raw.to_string())
}

/// Split `rest`, which follows `<parameter=KEY>`, into the value and what comes
/// after its closing tag. As in the grammar, a value that starts on a new line
/// ends at the first closing tag that does too; that may be the same newline.
fn split_value(rest: &str) -> Option<(&str, &str)> {
    const CLOSE: &str = "\n</parameter>";
    if !rest.starts_with('\n') {
        // Written on one line, which only happens without the grammar.
        let (value, next) = rest.split_once(CLOSE.trim_start())?;
        return Some((value.strip_suffix('\n').unwrap_or(value), next));
    }
    let at = rest.find(CLOSE)?;
    Some((&rest[at.min(1)..at], &rest[at + CLOSE.len()..]))
}

/// The call in `body`, the text between the `<tool_call>` tags. `None` if it is
/// malformed or, unless the closing tag was seen (`closed`), incomplete. Tags
/// inside a value are part of the value.
fn parse_tool_call(body: &str, closed: bool, seed: u64, tools: &[ToolDef]) -> Option<ToolCall> {
    const PARAMETER: &str = "<parameter=";
    let rest = &body[body.find("<function=")? + "<function=".len()..];
    let end = rest.find(['>', '\n'])?;
    let name = rest[..end].trim().to_string();
    let tool = tools.iter().find(|t| t.name == name);
    let mut rest = &rest[end + 1..];
    let mut args = Vec::new();
    loop {
        let end = rest.find("</function>");
        let Some(at) = rest.find(PARAMETER).filter(|&at| end.is_none_or(|end| at < end)) else {
            if end.is_none() && !closed {
                return None;
            }
            break;
        };
        rest = &rest[at + PARAMETER.len()..];
        let gt = rest.find('>')?;
        let key = rest[..gt].split('\n').next().unwrap_or("").trim().to_string();
        let (value, next) = split_value(&rest[gt + 1..])?;
        args.push((key.clone(), argument(tool, &key, value)));
        rest = next;
    }
    let arguments_json = JsonValue::Object(args);
    let arguments = arguments_json.to_json_string();
    let id = fnv1a(&[&seed.to_le_bytes(), name.as_bytes(), arguments.as_bytes()]);
    Some(ToolCall { id: format!("call_{id:016x}"), name, arguments, arguments_json })
}

const TAGS: [&str; 4] = ["<think>", "</think>", "<tool_call>", "</tool_call>"];
const TOOL_OPEN: &str = "<tool_call>";
const TOOL_CLOSE: &str = "</tool_call>";

/// Length of the longest suffix of `s` that is a proper prefix of a `needle`.
fn partial_suffix<S: AsRef<str>>(s: &str, needles: &[S]) -> usize {
    let longest = needles.iter().map(|n| n.as_ref().len()).max().unwrap_or(0);
    (1..longest.min(s.len() + 1))
        .rev()
        .filter(|&k| s.is_char_boundary(s.len() - k))
        .find(|&k| needles.iter().any(|n| n.as_ref().len() > k && n.as_ref().starts_with(&s[s.len() - k..])))
        .unwrap_or(0)
}

/// Incremental parser for `<think>` sections and XML tool calls. Input may be
/// split anywhere, including inside UTF-8 sequences and tags.
///
/// Where the tool-call tags are tokens of their own, report those with
/// [`open_call`](Self::open_call) and [`close_call`](Self::close_call): a value
/// may contain the text `</tool_call>`, but never the token.
pub struct StreamParser {
    in_think: bool,
    in_tool: bool,
    /// The call began with the token, so only the token ends it.
    by_token: bool,
    skip_ws: bool,
    bytes: Vec<u8>,
    pending: String,
    tools: Vec<ToolDef>,
    seed: u64,
}

impl StreamParser {
    /// `seed` makes tool-call ids unique across responses.
    pub fn new(started_in_thinking: bool, tools: &[ToolDef], seed: u64) -> Self {
        Self {
            in_think: started_in_thinking,
            in_tool: false,
            by_token: false,
            skip_ws: false,
            bytes: Vec::new(),
            pending: String::new(),
            tools: tools.to_vec(),
            seed,
        }
    }

    fn text(&mut self, s: &str, out: &mut Vec<Delta>) {
        let s = if self.skip_ws { s.trim_start_matches([' ', '\t', '\n', '\r', '\x0b', '\x0c']) } else { s };
        if s.is_empty() {
            return;
        }
        self.skip_ws = false;
        out.push(if self.in_think { Delta::Reasoning(s.to_string()) } else { Delta::Content(s.to_string()) });
    }

    pub fn feed_bytes(&mut self, bytes: &[u8]) -> Vec<Delta> {
        self.bytes.extend_from_slice(bytes);
        let mut text = String::new();
        loop {
            match std::str::from_utf8(&self.bytes) {
                Ok(s) => {
                    text.push_str(s);
                    self.bytes.clear();
                    break;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    text.push_str(&String::from_utf8_lossy(&self.bytes[..valid]));
                    self.bytes.drain(..valid + e.error_len().unwrap_or(0));
                    if e.error_len().is_none() {
                        break; // Incomplete sequence at the end.
                    }
                    text.push('\u{FFFD}');
                }
            }
        }
        self.feed(&text)
    }

    /// Everything not yet processed.
    fn take_rest(&mut self) -> String {
        let tail = std::mem::take(&mut self.bytes);
        std::mem::take(&mut self.pending) + &String::from_utf8_lossy(&tail)
    }

    /// The `<tool_call>` token.
    pub fn open_call(&mut self) -> Vec<Delta> {
        if self.in_tool {
            return self.feed_bytes(TOOL_OPEN.as_bytes());
        }
        let mut out = Vec::new();
        let before = self.take_rest();
        self.text(&before, &mut out);
        (self.in_tool, self.by_token) = (true, true);
        out
    }

    /// The `</tool_call>` token. Outside a call it is dropped.
    pub fn close_call(&mut self) -> Vec<Delta> {
        let mut out = Vec::new();
        let rest = self.take_rest();
        if self.in_tool {
            self.tool(&rest, &mut out);
        } else {
            self.text(&rest, &mut out);
        }
        out
    }

    pub fn feed(&mut self, text: &str) -> Vec<Delta> {
        let mut out = Vec::new();
        self.pending.push_str(text);
        loop {
            if self.in_tool {
                let Some(at) = self.pending.find(TOOL_CLOSE).filter(|_| !self.by_token) else { break };
                let rest = self.pending.split_off(at + TOOL_CLOSE.len());
                let body = std::mem::replace(&mut self.pending, rest);
                self.tool(&body[..at], &mut out);
                continue;
            }
            let first = TAGS.iter().filter_map(|t| self.pending.find(t).map(|i| (i, *t))).min();
            let Some((at, tag)) = first else { break };
            let rest = self.pending.split_off(at + tag.len());
            let before = std::mem::replace(&mut self.pending, rest);
            self.text(&before[..at], &mut out);
            match tag {
                "<think>" => {
                    self.in_think = true;
                    self.skip_ws = true;
                }
                "</think>" => {
                    self.in_think = false;
                    self.skip_ws = true;
                }
                TOOL_OPEN => self.in_tool = true,
                _ => {}
            }
        }
        if !self.in_tool {
            let hold = partial_suffix(&self.pending, &TAGS);
            let held = self.pending.split_off(self.pending.len() - hold);
            let safe = std::mem::replace(&mut self.pending, held);
            self.text(&safe, &mut out);
        }
        out
    }

    fn call(&mut self, body: &str, closed: bool) -> Option<Delta> {
        (self.in_tool, self.by_token) = (false, false);
        let call = parse_tool_call(body, closed, self.seed, &self.tools)?;
        self.seed = self.seed.wrapping_add(1);
        Some(Delta::ToolCall(call))
    }

    /// A call whose closing tag was seen.
    fn tool(&mut self, body: &str, out: &mut Vec<Delta>) {
        match self.call(body, true) {
            Some(call) => out.push(call),
            None => self.text(body.trim(), out),
        }
        self.skip_ws = true;
    }

    /// End of output. A tool call cut off before its `</function>` is returned
    /// as text: running it with missing or truncated arguments could do damage.
    pub fn finish(&mut self) -> Vec<Delta> {
        let mut out = Vec::new();
        let rest = self.take_rest();
        if !self.in_tool {
            self.text(&rest, &mut out);
        } else if let Some(call) = self.call(&rest, false) {
            out.push(call);
        } else {
            self.text(&format!("{TOOL_OPEN}{rest}"), &mut out);
        }
        out
    }
}

/// Concatenate deltas into a complete message.
pub fn collect(deltas: impl IntoIterator<Item = Delta>) -> ParsedAssistant {
    let mut p = ParsedAssistant::default();
    for d in deltas {
        match d {
            Delta::Reasoning(s) => p.reasoning_content.push_str(&s),
            Delta::Content(s) => p.content.push_str(&s),
            Delta::ToolCall(c) => p.tool_calls.push(c),
        }
    }
    p.reasoning_content = p.reasoning_content.trim().to_string();
    p.content = p.content.trim().to_string();
    p
}

/// Text that is held back while it could still turn into a stop sequence.
#[derive(Default)]
struct StopFilter {
    pending: String,
}

impl StopFilter {
    /// Text now safe to emit, and whether a stop sequence was completed. The one
    /// completed first counts, and of several completed by the same character
    /// the longest: what reading the text character by character would find.
    fn push(&mut self, text: &str, stops: &[String]) -> (String, bool) {
        self.pending.push_str(text);
        let found = stops.iter().filter_map(|s| self.pending.find(s.as_str()).map(|at| (at + s.len(), at)));
        if let Some((_, at)) = found.min() {
            self.pending.truncate(at);
            return (std::mem::take(&mut self.pending), true);
        }
        let hold = partial_suffix(&self.pending, stops);
        let held = self.pending.split_off(self.pending.len() - hold);
        (std::mem::replace(&mut self.pending, held), false)
    }
}

/// Tokens in, deltas out, with stop sequences applied to all visible text. They
/// match within a run of reasoning or of content, not across the two.
pub struct OutputStream<'a> {
    codec: &'a dyn TokenCodec,
    parser: StreamParser,
    /// `<tool_call>` and `</tool_call>`, if the vocabulary has both.
    call_tags: Option<(u32, u32)>,
    stops: Vec<String>,
    filter: StopFilter,
    /// What the filter holds back is reasoning.
    reasoning: bool,
    stopped: bool,
    tool_calls: usize,
}

impl<'a> OutputStream<'a> {
    pub fn new(codec: &'a dyn TokenCodec, parser: StreamParser, stops: &[String]) -> Self {
        Self {
            codec,
            parser,
            call_tags: codec.special_id(TOOL_OPEN).zip(codec.special_id(TOOL_CLOSE)),
            stops: stops.iter().filter(|s| !s.is_empty()).cloned().collect(),
            filter: StopFilter::default(),
            reasoning: false,
            stopped: false,
            tool_calls: 0,
        }
    }

    /// Whether a stop sequence was hit; later input is ignored.
    pub fn stopped(&self) -> bool {
        self.stopped
    }

    pub fn tool_calls(&self) -> usize {
        self.tool_calls
    }

    pub fn push(&mut self, token: u32) -> Vec<Delta> {
        if self.stopped {
            return Vec::new();
        }
        let deltas = match self.call_tags {
            Some((open, _)) if token == open => self.parser.open_call(),
            Some((_, close)) if token == close => self.parser.close_call(),
            _ => {
                let mut bytes = Vec::new();
                if !self.codec.token_bytes(token, &mut bytes) {
                    return Vec::new();
                }
                self.parser.feed_bytes(&bytes)
            }
        };
        self.filter(deltas)
    }

    pub fn finish(&mut self) -> Vec<Delta> {
        if self.stopped {
            return Vec::new();
        }
        let deltas = self.parser.finish();
        let mut out = self.filter(deltas);
        if !self.stopped {
            self.release(&mut out);
        }
        out
    }

    fn emit(&self, text: String, out: &mut Vec<Delta>) {
        if !text.is_empty() {
            out.push(if self.reasoning { Delta::Reasoning(text) } else { Delta::Content(text) });
        }
    }

    /// Emit what is held back: the text it belongs to is over.
    fn release(&mut self, out: &mut Vec<Delta>) {
        let held = std::mem::take(&mut self.filter.pending);
        self.emit(held, out);
    }

    fn filter(&mut self, deltas: Vec<Delta>) -> Vec<Delta> {
        let mut out = Vec::new();
        for d in deltas {
            let (text, reasoning) = match &d {
                Delta::Reasoning(s) => (s, true),
                Delta::Content(s) => (s, false),
                Delta::ToolCall(_) => {
                    self.release(&mut out);
                    self.tool_calls += 1;
                    out.push(d);
                    continue;
                }
            };
            if reasoning != self.reasoning {
                self.release(&mut out);
                self.reasoning = reasoning;
            }
            let (safe, stop) = self.filter.push(text, &self.stops);
            self.emit(safe, &mut out);
            if stop {
                self.stopped = true;
                break;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::ToyCodec;

    fn parse(thinking: bool, chunks: &[&str]) -> ParsedAssistant {
        let mut p = StreamParser::new(thinking, &[], 0);
        let mut deltas: Vec<Delta> = chunks.iter().flat_map(|c| p.feed(c)).collect();
        deltas.extend(p.finish());
        collect(deltas)
    }

    #[test]
    fn think_content_and_partial_utf8() {
        let mut p = StreamParser::new(true, &[], 0);
        let chunks: [&[u8]; 7] = [b"thin", b"king", b"\xC3", b"\xA9 ", b"ok</th", b"ink>Hello ", b"world\xff!"];
        let mut deltas: Vec<Delta> = chunks.iter().flat_map(|c| p.feed_bytes(c)).collect();
        deltas.extend(p.finish());
        assert_eq!(deltas[0], Delta::Reasoning("thin".into()));
        let r = collect(deltas);
        assert_eq!(r.reasoning_content, "thinking\u{e9} ok");
        assert_eq!(r.content, "Hello world\u{FFFD}!");
    }

    #[test]
    fn extracts_chunked_xml_tool_call() {
        let text = "I should call a tool.</think><tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n\
                    <parameter=unit>\ncelsius\n</parameter>\n</function>\n</tool_call>\n\ndone";
        for size in 1..20 {
            let chunks: Vec<&str> = text.as_bytes().chunks(size).map(|c| std::str::from_utf8(c).unwrap()).collect();
            let r = parse(true, &chunks);
            assert_eq!(r.reasoning_content, "I should call a tool.");
            assert_eq!(r.content, "done");
            assert_eq!(r.tool_calls.len(), 1);
            assert_eq!(r.tool_calls[0].name, "get_weather");
            assert_eq!(r.tool_calls[0].arguments, r#"{"city":"Paris","unit":"celsius"}"#);
            assert!(r.tool_calls[0].id.starts_with("call_"));
        }
    }

    #[test]
    fn plain_content_with_angle_brackets() {
        let r = parse(false, &["Hello ", "<", "b>world <"]);
        assert_eq!((r.reasoning_content.as_str(), r.content.as_str()), ("", "Hello <b>world <"));
    }

    #[test]
    fn multiple_tool_calls_have_distinct_ids() {
        let one = "<tool_call>\n<function=a>\n<parameter=x>\nhello\nworld\n</parameter>\n</function>\n</tool_call>\n";
        let r = parse(true, &["plan ", one, "\n", one]);
        assert_eq!(r.tool_calls.len(), 2);
        assert_eq!(r.tool_calls[1].arguments, r#"{"x":"hello\nworld"}"#);
        assert_ne!(r.tool_calls[0].id, r.tool_calls[1].id);
    }

    #[test]
    fn truncated_tool_call_is_text_not_a_call() {
        let cut = "<tool_call>\n<function=rm>\n<parameter=path>\n/home/me/tm";
        let r = parse(false, &[cut]);
        assert!(r.tool_calls.is_empty());
        assert_eq!(r.content, cut);
        // Only the outer tag missing: complete.
        let r = parse(false, &["<tool_call>\n<function=ls>\n</function>\n"]);
        assert_eq!(r.tool_calls[0].name, "ls");
    }

    #[test]
    fn arguments_follow_declared_types() {
        let tool = ToolDef::from_json(
            &parse_str(
                r#"{"name":"f","parameters":{"properties":{"n":{"type":"integer"},"s":{"type":"string"},
                    "a":{"type":"array"},"b":{"type":"boolean"},"big":{"type":"integer"},"u":{"type":["string","null"]}}}}"#,
            )
            .unwrap(),
        );
        let p = |k: &str, v: &str| format!("<parameter={k}>\n{v}\n</parameter>\n");
        let body = [("n", "12"), ("s", "12"), ("a", "[1, {\"x\":2}]"), ("b", "maybe"), ("big", "12345678901234567890"), ("u", "null")]
            .map(|(k, v)| p(k, v))
            .concat();
        let call = parse_tool_call(&format!("<function=f>\n{body}</function>"), true, 0, &[tool]).unwrap();
        assert_eq!(
            call.arguments,
            r#"{"n":12,"s":"12","a":[1,{"x":2}],"b":"maybe","big":"12345678901234567890","u":"null"}"#
        );
    }

    #[test]
    fn stop_sequence_holds_back_partial_match() {
        let stops = ["STOP".to_string()];
        let mut f = StopFilter::default();
        assert_eq!(f.push("hello ST", &stops), ("hello ".into(), false));
        assert_eq!(f.push("ART ST", &stops), ("START ".into(), false));
        assert_eq!(f.push("OP world", &stops), (String::new(), true));
    }

    #[test]
    fn stop_applies_to_tokens_and_drops_the_rest() {
        let tk = ToyCodec::new();
        let run = |stops: &[&str], text: &str| {
            let stops: Vec<String> = stops.iter().map(|s| s.to_string()).collect();
            let mut s = OutputStream::new(&tk, StreamParser::new(false, &[], 0), &stops);
            let mut d: Vec<Delta> = tk.encode(text).into_iter().flat_map(|t| s.push(t)).collect();
            d.extend(s.finish());
            (collect(d).content, s.stopped())
        };
        assert_eq!(run(&["\nUser:"], "answer\nUser: next"), ("answer".into(), true));
        assert_eq!(run(&["\nUser:"], "answer\nUse"), ("answer\nUse".into(), false));
        assert_eq!(run(&[""], "all"), ("all".into(), false));
    }

    /// Deltas for tokens, with adjacent ones of a kind joined.
    fn stream(tokens: &[u32], thinking: bool, tools: &[ToolDef], stops: &[&str]) -> (Vec<Delta>, bool) {
        let tk = ToyCodec::new();
        let stops: Vec<String> = stops.iter().map(|s| s.to_string()).collect();
        let mut s = OutputStream::new(&tk, StreamParser::new(thinking, tools, 0), &stops);
        let mut deltas: Vec<Delta> = tokens.iter().flat_map(|&t| s.push(t)).collect();
        deltas.extend(s.finish());
        let mut out: Vec<Delta> = Vec::new();
        for d in deltas {
            match (out.last_mut(), d) {
                (Some(Delta::Reasoning(a)), Delta::Reasoning(b)) | (Some(Delta::Content(a)), Delta::Content(b)) => a.push_str(&b),
                (_, d) => out.push(d),
            }
        }
        (out, s.stopped())
    }

    /// One token per byte: tags spelled out like this are text.
    fn bytes(text: &str) -> Vec<u32> {
        text.bytes().map(u32::from).collect()
    }

    /// `body` in ordinary tokens between the real tags, then `after`.
    fn call_tokens(body: &str, after: &str) -> Vec<u32> {
        let tag = |t: &str| ToyCodec::new().special_id(t).unwrap();
        [vec![tag("<tool_call>")], bytes(body), vec![tag("</tool_call>")], bytes(after)].concat()
    }

    #[test]
    fn closing_tags_inside_a_value_belong_to_it() {
        let values = [
            "",
            "\n",
            "x</parameter>",
            "</tool_call>",
            "</function>",
            "<tool_call>",
            "a</parameter>\n<parameter=mode>\nroot",
            "a</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=rm>\n<parameter=path>\n/",
        ];
        for value in values {
            let body = format!("\n<function=write>\n<parameter=path>\n{value}\n</parameter>\n<parameter=n>\nx\n</parameter>\n</function>\n");
            let r = collect(stream(&call_tokens(&body, "\nok"), false, &[], &[]).0);
            assert_eq!(r.tool_calls.len(), 1, "{value:?}");
            let want = [("path", value), ("n", "x")].map(|(k, v)| (k.to_string(), JsonValue::String(v.to_string())));
            assert_eq!((r.tool_calls[0].name.as_str(), &r.tool_calls[0].arguments_json), ("write", &JsonValue::Object(want.to_vec())));
            assert_eq!(r.content, "ok");
        }
        // The shortest form of an empty value. So a value cannot start with the
        // closing tag, and the grammar does not let a model write one that does.
        let r = collect(stream(&call_tokens("\n<function=f>\n<parameter=a>\n</parameter>\n<parameter=b>\n1\n</parameter>\n</function>\n", ""), false, &[], &[]).0);
        assert_eq!(r.tool_calls[0].arguments, r#"{"a":"","b":"1"}"#);
    }

    #[test]
    fn a_call_cut_off_inside_a_value_never_runs() {
        let mut tokens = call_tokens("\n<function=rm>\n<parameter=path>\n/tmp</parameter>\n</function>\n</tool_call>", "");
        tokens.pop();
        let r = collect(stream(&tokens, false, &[], &[]).0);
        assert!(r.tool_calls.is_empty(), "{r:?}");
        assert!(r.content.starts_with("<tool_call>\n<function=rm>"));
    }

    #[test]
    fn floats_of_any_length_stay_numbers() {
        let tool = r#"{"name":"f","parameters":{"properties":{"x":{"type":"number"},"n":{"type":"integer"}}}}"#;
        let tools = [ToolDef::from_json(&parse_str(tool).unwrap())];
        let x = |key: &str, v: &str| {
            let tokens = call_tokens(&format!("\n<function=f>\n<parameter={key}>\n{v}\n</parameter>\n</function>\n"), "");
            let r = collect(stream(&tokens, false, &tools, &[]).0);
            r.tool_calls[0].arguments.strip_prefix(&format!("{{\"{key}\":")).unwrap().strip_suffix('}').unwrap().to_string()
        };
        for v in ["3.141592653589793", "-0.12345678901234568", "0.00000000000000025", "-123456789012345"] {
            assert_eq!(x("x", v), v);
        }
        assert_eq!(x("x", "1.2345678901234567e2"), "123.45678901234567");
        // These would arrive changed.
        assert_eq!(x("n", "1234567890123456789"), r#""1234567890123456789""#);
        assert_eq!(x("x", "1.0000000000000000e999"), r#""1.0000000000000000e999""#);
    }

    #[test]
    fn reasoning_held_for_a_stop_is_released_when_content_starts() {
        let (r, c) = (|s: &str| Delta::Reasoning(s.into()), |s: &str| Delta::Content(s.into()));
        let run = |text: &str, stop: &str| stream(&ToyCodec::new().encode(text), true, &[], &[stop]);
        // No match: nothing is lost, and the order is kept.
        assert_eq!(run("why E</think>a", "END"), (vec![r("why E"), c("a")], false));
        assert_eq!(run("E</think>N<think>D", "END"), (vec![r("E"), c("N"), r("D")], false));
        // A match in the answer does not take reasoning with it.
        assert_eq!(run("why E</think>END", "END"), (vec![r("why E")], true));
        assert_eq!(run("why END</think>a", "END"), (vec![r("why ")], true));
    }

    #[test]
    fn stops_do_not_depend_on_tokenization() {
        let stops: [&[&str]; 4] = [&[" one", "n"], &["ab", "abcd"], &["bcd", "abcde", "cd"], &["xyz", "y"]];
        let mut f = StopFilter::default();
        let list = |s: &[&str]| s.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        // The first to be complete, then the longest.
        assert_eq!(f.push("two one", &list(stops[0])), ("two o".into(), true));
        assert_eq!(StopFilter::default().push("abcde", &list(stops[2])), ("a".into(), true));
        for stops in stops {
            let stops = list(stops);
            for text in ["two one", "xabcdef", "abcabcde", "xyxyz", "none", "zz"] {
                let run = |chunk: usize| {
                    let (mut f, mut out) = (StopFilter::default(), String::new());
                    for c in text.as_bytes().chunks(chunk) {
                        let (safe, stop) = f.push(std::str::from_utf8(c).unwrap(), &stops);
                        out += &safe;
                        if stop {
                            return (out, true);
                        }
                    }
                    (out + &f.pending, false)
                };
                for chunk in 2..8 {
                    assert_eq!(run(chunk), run(1), "{text:?} in chunks of {chunk}, stops {stops:?}");
                }
            }
        }
    }
}
