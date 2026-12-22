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
        match parse_str(raw.trim()) {
            // Longer integers do not survive the trip through f64.
            Ok(JsonValue::Number(_)) if raw.trim().len() > 15 => {}
            Ok(JsonValue::String(_)) | Err(_) => {}
            Ok(v) => return v,
        }
    }
    JsonValue::String(raw.to_string())
}

fn parse_tool_call(body: &str, seed: u64, tools: &[ToolDef]) -> Option<ToolCall> {
    let rest = &body[body.find("<function=")? + "<function=".len()..];
    let end = rest.find(['>', '\n'])?;
    let name = rest[..end].trim().to_string();
    let tool = tools.iter().find(|t| t.name == name);
    let mut rest = &rest[end + 1..];
    let mut args = Vec::new();
    while let Some(at) = rest.find("<parameter=") {
        rest = &rest[at + "<parameter=".len()..];
        let Some(gt) = rest.find('>') else { break };
        let key = rest[..gt].split('\n').next().unwrap_or("").trim().to_string();
        rest = &rest[gt + 1..];
        let (value, next) = rest.split_once("</parameter>").unwrap_or((rest, ""));
        let value = value.strip_prefix('\n').unwrap_or(value);
        let value = value.strip_suffix('\n').unwrap_or(value);
        args.push((key.clone(), argument(tool, &key, value)));
        rest = next;
    }
    let arguments_json = JsonValue::Object(args);
    let arguments = arguments_json.to_json_string();
    let id = fnv1a(&[&seed.to_le_bytes(), name.as_bytes(), arguments.as_bytes()]);
    Some(ToolCall { id: format!("call_{id:016x}"), name, arguments, arguments_json })
}

const TAGS: [&str; 4] = ["<think>", "</think>", "<tool_call>", "</tool_call>"];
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
pub struct StreamParser {
    in_think: bool,
    in_tool: bool,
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

    pub fn feed(&mut self, text: &str) -> Vec<Delta> {
        let mut out = Vec::new();
        self.pending.push_str(text);
        loop {
            if self.in_tool {
                let Some(at) = self.pending.find(TOOL_CLOSE) else { break };
                let rest = self.pending.split_off(at + TOOL_CLOSE.len());
                let body = std::mem::replace(&mut self.pending, rest);
                self.tool(&body[..at], &mut out);
                self.in_tool = false;
                self.skip_ws = true;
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
                "<tool_call>" => self.in_tool = true,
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

    fn tool(&mut self, body: &str, out: &mut Vec<Delta>) {
        match parse_tool_call(body, self.seed, &self.tools) {
            Some(call) => out.push(Delta::ToolCall(call)),
            None => self.text(body.trim(), out),
        }
        self.seed = self.seed.wrapping_add(1);
    }

    /// End of output. A tool call cut off before `</function>` is returned as
    /// text: running it with missing or truncated arguments could do damage.
    pub fn finish(&mut self) -> Vec<Delta> {
        let mut out = Vec::new();
        let tail = String::from_utf8_lossy(&std::mem::take(&mut self.bytes)).into_owned();
        let rest = std::mem::take(&mut self.pending) + &tail;
        if !std::mem::take(&mut self.in_tool) {
            self.text(&rest, &mut out);
        } else if rest.contains("</function>") {
            self.tool(&rest, &mut out);
        } else {
            self.text(&format!("<tool_call>{rest}"), &mut out);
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
    /// Text now safe to emit, and whether a stop sequence was completed.
    fn push(&mut self, text: &str, stops: &[String]) -> (String, bool) {
        self.pending.push_str(text);
        if let Some(at) = stops.iter().filter_map(|s| self.pending.find(s.as_str())).min() {
            self.pending.truncate(at);
            return (std::mem::take(&mut self.pending), true);
        }
        let hold = partial_suffix(&self.pending, stops);
        let held = self.pending.split_off(self.pending.len() - hold);
        (std::mem::replace(&mut self.pending, held), false)
    }
}

/// Tokens in, deltas out, with stop sequences applied to all visible text.
pub struct OutputStream<'a> {
    codec: &'a dyn TokenCodec,
    parser: StreamParser,
    stops: Vec<String>,
    reasoning: StopFilter,
    content: StopFilter,
    stopped: bool,
    tool_calls: usize,
}

impl<'a> OutputStream<'a> {
    pub fn new(codec: &'a dyn TokenCodec, parser: StreamParser, stops: &[String]) -> Self {
        Self {
            codec,
            parser,
            stops: stops.iter().filter(|s| !s.is_empty()).cloned().collect(),
            reasoning: StopFilter::default(),
            content: StopFilter::default(),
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
        let mut bytes = Vec::new();
        if self.stopped || !self.codec.token_bytes(token, &mut bytes) {
            return Vec::new();
        }
        let deltas = self.parser.feed_bytes(&bytes);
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

    fn release(&mut self, out: &mut Vec<Delta>) {
        let (r, c) = (std::mem::take(&mut self.reasoning.pending), std::mem::take(&mut self.content.pending));
        out.extend((!r.is_empty()).then_some(Delta::Reasoning(r)));
        out.extend((!c.is_empty()).then_some(Delta::Content(c)));
    }

    fn filter(&mut self, deltas: Vec<Delta>) -> Vec<Delta> {
        let mut out = Vec::new();
        for d in deltas {
            let (channel, text, wrap): (_, _, fn(String) -> Delta) = match &d {
                Delta::Reasoning(s) => (&mut self.reasoning, s, Delta::Reasoning),
                Delta::Content(s) => (&mut self.content, s, Delta::Content),
                Delta::ToolCall(_) => {
                    self.release(&mut out);
                    self.tool_calls += 1;
                    out.push(d);
                    continue;
                }
            };
            let (safe, stop) = channel.push(text, &self.stops);
            if !safe.is_empty() {
                out.push(wrap(safe));
            }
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
        let call = parse_tool_call(&format!("<function=f>\n{body}</function>"), 0, &[tool]).unwrap();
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
}
