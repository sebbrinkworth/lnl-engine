//! OpenAI chat-completions requests and responses.

use npu4_backend::chat::{ChatMessage, ChatOptions, ToolCall, ToolDef};
use npu4_backend::Res;
use npu4_core::json::{json_escape, parse, JsonValue};

use crate::output::{Delta, ParsedAssistant};

/// A validated `/v1/chat/completions` body.
#[derive(Clone, Debug)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    /// Empty if the client sent `tool_choice: "none"`.
    pub tools: Vec<ToolDef>,
    pub options: ChatOptions,
    pub max_tokens: usize,
    /// `0` is greedy, the default: only greedy decoding is speculative.
    pub temperature: f32,
    pub top_p: f32,
    pub presence_penalty: f32,
    pub repetition_penalty: f32,
    pub seed: Option<u64>,
    pub stop: Vec<String>,
    pub stream: bool,
    pub include_usage: bool,
}

impl ChatRequest {
    pub fn parse(body: &[u8], default_model: &str, default_thinking: bool) -> Res<Self> {
        let req = parse(body).map_err(|e| format!("invalid JSON: {e}"))?;
        if !req.is_object() {
            return Err("request body must be a JSON object".into());
        }
        let number = |key: &str, default: f64, lo: f64, hi: f64| match req.get(key) {
            None | Some(JsonValue::Null) => Ok(default),
            Some(v) => match v.as_f64() {
                Some(x) if (lo..=hi).contains(&x) => Ok(x),
                _ => Err(format!("{key} must be a number from {lo} to {hi}")),
            },
        };
        let array = |key: &str| req.get(key).and_then(|v| v.as_arr()).unwrap_or(&[]);
        let messages = array("messages");
        if messages.is_empty() {
            return Err("messages must be a non-empty array".into());
        }
        if messages.iter().any(|m| !m.is_object()) {
            return Err("every message must be an object".into());
        }
        if number("n", 1.0, 1.0, 128.0)? != 1.0 {
            return Err("only n=1 is supported".into());
        }
        let no_tools = req.get("tool_choice").and_then(|v| v.as_str()) == Some("none");
        let tools = if no_tools { &[] } else { array("tools") };
        let switch = |key: &str| {
            let nested = req.get("chat_template_kwargs").and_then(|k| k.get(key));
            nested.or_else(|| req.get(key)).and_then(|v| v.as_bool())
        };
        let given = |key: &str| req.get(key).is_some_and(|v| !v.is_null());
        let limit = if given("max_completion_tokens") { "max_completion_tokens" } else { "max_tokens" };
        let stop = match req.get("stop") {
            Some(JsonValue::String(s)) => vec![s.clone()],
            Some(JsonValue::Array(a)) => a.iter().filter_map(|s| s.as_str()).map(str::to_string).collect(),
            _ => Vec::new(),
        };
        Ok(Self {
            model: req.get("model").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).unwrap_or(default_model).to_string(),
            messages: messages.iter().map(ChatMessage::from_json).collect(),
            tools: tools.iter().map(ToolDef::from_json).collect(),
            options: ChatOptions {
                enable_thinking: switch("enable_thinking").unwrap_or(default_thinking),
                preserve_thinking: switch("preserve_thinking").unwrap_or(false),
            },
            max_tokens: number(limit, 2048.0, 1.0, 1e9)? as usize,
            temperature: number("temperature", 0.0, 0.0, 100.0)? as f32,
            top_p: number("top_p", 1.0, 0.0, 1.0)? as f32,
            presence_penalty: number("presence_penalty", 0.0, -2.0, 2.0)? as f32,
            repetition_penalty: number("repetition_penalty", 1.0, 1.0, 10.0)? as f32,
            seed: req.get("seed").and_then(|v| v.as_i64()).map(|s| s as u64),
            stop: stop.into_iter().filter(|s| !s.is_empty()).collect(),
            stream: req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false),
            include_usage: req.get("stream_options").and_then(|v| v.get("include_usage")).and_then(|v| v.as_bool()).unwrap_or(false),
        })
    }

    pub fn greedy(&self) -> bool {
        self.temperature <= 0.0 && self.presence_penalty == 0.0 && self.repetition_penalty <= 1.0
    }

    /// Sources of all image parts, in prompt order.
    pub fn image_urls(&self) -> Vec<&str> {
        let parts = self.messages.iter().flat_map(|m| m.content.as_arr().unwrap_or(&[]));
        parts
            .filter_map(|p| {
                let source = p.get("image_url").or_else(|| p.get("image"))?;
                source.as_str().or_else(|| source.get("url")?.as_str())
            })
            .collect()
    }
}

/// Bytes of a `data:` URL. Other schemes are refused: fetching files or URLs
/// named by a client would let web pages read the user's disk and network.
pub fn decode_data_url(url: &str) -> Res<Vec<u8>> {
    let rest = url.strip_prefix("data:").ok_or("images must be sent as data: URLs")?;
    let (kind, data) = rest.split_once(',').ok_or("malformed data: URL")?;
    if !kind.ends_with(";base64") {
        return Err("data: URLs must be base64 encoded".into());
    }
    base64_decode(data)
}

pub fn base64_decode(input: &str) -> Res<Vec<u8>> {
    let mut out = Vec::with_capacity(input.len() / 4 * 3);
    let (mut acc, mut bits) = (0u32, 0);
    let mut padded = false;
    for c in input.bytes().filter(|c| !c.is_ascii_whitespace()) {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' => {
                padded = true;
                continue;
            }
            _ => return Err("invalid base64".into()),
        };
        if padded {
            return Err("invalid base64".into());
        }
        acc = acc << 6 | v as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    if bits == 6 {
        return Err("invalid base64".into());
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub cached_tokens: usize,
}

impl Usage {
    pub fn to_json(&self) -> String {
        format!(
            r#"{{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{},"prompt_tokens_details":{{"cached_tokens":{}}}}}"#,
            self.prompt_tokens,
            self.completion_tokens,
            self.prompt_tokens + self.completion_tokens,
            self.cached_tokens
        )
    }
}

/// Identity shared by all chunks of one response.
#[derive(Clone, Debug)]
pub struct ResponseId {
    pub id: String,
    pub model: String,
    pub created: u64,
}

impl ResponseId {
    fn head(&self, object: &str) -> String {
        format!(
            r#"{{"id":{},"object":"{object}","created":{},"model":{}"#,
            json_escape(&self.id),
            self.created,
            json_escape(&self.model)
        )
    }

    /// One `chat.completion.chunk`.
    pub fn chunk(&self, delta: &str, finish_reason: Option<&str>) -> String {
        format!(
            r#"{},"choices":[{{"index":0,"delta":{delta},"finish_reason":{}}}]}}"#,
            self.head("chat.completion.chunk"),
            finish_reason.map_or("null".to_string(), json_escape)
        )
    }

    /// Trailing chunk for `stream_options.include_usage`.
    pub fn usage_chunk(&self, usage: &Usage) -> String {
        format!(r#"{},"choices":[],"usage":{}}}"#, self.head("chat.completion.chunk"), usage.to_json())
    }

    /// Complete non-streaming response.
    pub fn completion(&self, message: &ParsedAssistant, finish_reason: &str, usage: &Usage) -> String {
        let mut m = String::from(r#"{"role":"assistant""#);
        if !message.reasoning_content.is_empty() {
            m += &format!(r#","reasoning_content":{}"#, json_escape(&message.reasoning_content));
        }
        if message.content.is_empty() && !message.tool_calls.is_empty() {
            m += r#","content":null"#;
        } else {
            m += &format!(r#","content":{}"#, json_escape(&message.content));
        }
        if !message.tool_calls.is_empty() {
            let calls: Vec<String> = message.tool_calls.iter().map(|c| c.to_json().to_json_string()).collect();
            m += &format!(r#","tool_calls":[{}]"#, calls.join(","));
        }
        format!(
            r#"{},"choices":[{{"index":0,"message":{m}}},"finish_reason":{}}}],"usage":{}}}"#,
            self.head("chat.completion"),
            json_escape(finish_reason),
            usage.to_json()
        )
    }
}

/// The `delta` object of a chunk. `tool_index` numbers the response's calls.
pub fn delta_json(delta: &Delta, tool_index: usize) -> String {
    match delta {
        Delta::Reasoning(s) => format!(r#"{{"reasoning_content":{}}}"#, json_escape(s)),
        Delta::Content(s) => format!(r#"{{"content":{}}}"#, json_escape(s)),
        Delta::ToolCall(ToolCall { id, name, arguments, .. }) => format!(
            r#"{{"tool_calls":[{{"index":{tool_index},"id":{},"type":"function","function":{{"name":{},"arguments":{}}}}}]}}"#,
            json_escape(id),
            json_escape(name),
            json_escape(arguments)
        ),
    }
}

pub fn sse_event(json: &str) -> String {
    format!("data: {json}\n\n")
}

pub fn error_json(kind: &str, message: &str) -> String {
    format!(r#"{{"error":{{"message":{},"type":{},"param":null,"code":null}}}}"#, json_escape(message), json_escape(kind))
}

#[cfg(test)]
mod tests {
    use super::*;
    use npu4_core::json::parse_str;

    fn at<'a>(v: &'a JsonValue, path: &str) -> &'a JsonValue {
        path.split('.').fold(v, |v, key| match key.parse::<usize>() {
            Ok(i) => &v.as_arr().unwrap()[i],
            Err(_) => v.get(key).unwrap_or_else(|| panic!("no {key} in {path}")),
        })
    }

    fn call() -> ToolCall {
        let arguments_json = JsonValue::Object(vec![("city".into(), JsonValue::String("Paris".into()))]);
        ToolCall { id: "call_abc".into(), name: "get_weather".into(), arguments: arguments_json.to_json_string(), arguments_json }
    }

    const USAGE: Usage = Usage { prompt_tokens: 12, completion_tokens: 5, cached_tokens: 8 };

    fn id() -> ResponseId {
        ResponseId { id: "chatcmpl-1".into(), model: "m\"".into(), created: 42 }
    }

    #[test]
    fn sse_chunks_and_tool_call_format() {
        let chunk = parse_str(&id().chunk(&delta_json(&Delta::ToolCall(call()), 1), None)).unwrap();
        assert_eq!(at(&chunk, "object").as_str(), Some("chat.completion.chunk"));
        assert_eq!(at(&chunk, "model").as_str(), Some("m\""));
        assert!(at(&chunk, "choices.0.finish_reason").is_null());
        let tc = at(&chunk, "choices.0.delta.tool_calls.0");
        assert_eq!((at(tc, "index").as_i64(), at(tc, "type").as_str()), (Some(1), Some("function")));
        assert_eq!(at(tc, "function.name").as_str(), Some("get_weather"));
        assert_eq!(at(tc, "function.arguments").as_str(), Some(r#"{"city":"Paris"}"#));

        let last = parse_str(&id().chunk("{}", Some("tool_calls"))).unwrap();
        assert_eq!(at(&last, "choices.0.finish_reason").as_str(), Some("tool_calls"));
        let usage = parse_str(&id().usage_chunk(&USAGE)).unwrap();
        assert!(at(&usage, "choices").as_arr().unwrap().is_empty());
        assert_eq!(at(&usage, "usage.total_tokens").as_f64(), Some(17.0));
        assert_eq!(at(&usage, "usage.prompt_tokens_details.cached_tokens").as_f64(), Some(8.0));

        let d = parse_str(&delta_json(&Delta::Reasoning("why\n".into()), 0)).unwrap();
        assert_eq!(at(&d, "reasoning_content").as_str(), Some("why\n"));
        let d = parse_str(&delta_json(&Delta::Content("hi \"there\"".into()), 0)).unwrap();
        assert_eq!(at(&d, "content").as_str(), Some("hi \"there\""));
        assert_eq!(sse_event("{}"), "data: {}\n\n");
    }

    #[test]
    fn nonstream_tool_response_format() {
        let message = ParsedAssistant { reasoning_content: "reason".into(), content: String::new(), tool_calls: vec![call()] };
        let v = parse_str(&id().completion(&message, "tool_calls", &USAGE)).unwrap();
        assert_eq!(at(&v, "object").as_str(), Some("chat.completion"));
        assert_eq!(at(&v, "choices.0.finish_reason").as_str(), Some("tool_calls"));
        assert_eq!(at(&v, "choices.0.message.reasoning_content").as_str(), Some("reason"));
        assert!(at(&v, "choices.0.message.content").is_null());
        assert_eq!(at(&v, "choices.0.message.tool_calls.0.function.name").as_str(), Some("get_weather"));
        assert_eq!(at(&v, "usage.prompt_tokens").as_f64(), Some(12.0));
        // Without tool calls, content is a string even when empty.
        let v = parse_str(&id().completion(&ParsedAssistant::default(), "stop", &USAGE)).unwrap();
        assert_eq!(at(&v, "choices.0.message.content").as_str(), Some(""));
    }

    #[test]
    fn requests_are_validated() {
        let p = |body: &str| ChatRequest::parse(body.as_bytes(), "dflt", true);
        let msgs = r#""messages":[{"role":"user","content":"x"}]"#;
        let r = p(&format!("{{{msgs}}}")).unwrap();
        assert_eq!((r.model.as_str(), r.max_tokens, r.stream), ("dflt", 2048, false));
        assert!(r.greedy() && r.options.enable_thinking && !r.options.preserve_thinking);
        let r = p(&format!(
            r#"{{{msgs},"max_tokens":9,"max_completion_tokens":7,"temperature":0.5,"stop":["a",""],"seed":3,
                "stream":true,"stream_options":{{"include_usage":true}},"chat_template_kwargs":{{"enable_thinking":false}},
                "tools":[{{"function":{{"name":"f"}}}}]}}"#
        ))
        .unwrap();
        assert_eq!((r.max_tokens, r.stop.len(), r.seed, r.tools.len()), (7, 1, Some(3), 1));
        assert!(!r.greedy() && r.include_usage && !r.options.enable_thinking);
        let r = p(&format!(r#"{{{msgs},"tools":[{{"name":"f"}}],"tool_choice":"none","temperature":null}}"#)).unwrap();
        assert!(r.tools.is_empty());
        for bad in [
            "nope".to_string(),
            "[]".into(),
            r#"{"messages":[]}"#.into(),
            r#"{"messages":["x"]}"#.into(),
            format!(r#"{{{msgs},"temperature":-1}}"#),
            format!(r#"{{{msgs},"top_p":"high"}}"#),
            format!(r#"{{{msgs},"max_tokens":0}}"#),
            format!(r#"{{{msgs},"n":2}}"#),
        ] {
            assert!(p(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn null_limits_count_as_absent() {
        let limit = |fields: &str| {
            let body = format!(r#"{{"messages":[{{"role":"user","content":"x"}}]{fields}}}"#);
            ChatRequest::parse(body.as_bytes(), "m", true).unwrap().max_tokens
        };
        assert_eq!(limit(r#","max_completion_tokens":null,"max_tokens":9"#), 9);
        assert_eq!(limit(r#","max_completion_tokens":7,"max_tokens":null"#), 7);
        assert_eq!(limit(r#","max_completion_tokens":null,"max_tokens":null"#), limit(""));
    }

    #[test]
    fn image_urls_in_order() {
        let body = r#"{"messages":[{"role":"user","content":[{"type":"text","text":"a"},
            {"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}},{"type":"image","image":"file:///tmp/x.png"}]}]}"#;
        let r = ChatRequest::parse(body.as_bytes(), "m", true).unwrap();
        assert_eq!(r.image_urls(), ["data:image/png;base64,AA==", "file:///tmp/x.png"]);
        assert_eq!(decode_data_url(r.image_urls()[0]).unwrap(), [0]);
        assert!(decode_data_url(r.image_urls()[1]).is_err());
    }

    #[test]
    fn base64_decode_matches_reference() {
        assert_eq!(base64_decode("").unwrap(), b"");
        assert_eq!(base64_decode("TWFu").unwrap(), b"Man");
        assert_eq!(base64_decode("SGVsbG8gTlBV").unwrap(), b"Hello NPU");
        assert_eq!(base64_decode("SGVs\nbG8=").unwrap(), b"Hello");
        for bad in ["!!!!", "A", "AA==AA"] {
            assert!(base64_decode(bad).is_err(), "{bad}");
        }
    }
}
