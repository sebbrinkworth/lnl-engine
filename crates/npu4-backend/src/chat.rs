//! Model-independent chat types and the text-side traits of a model.

use npu4_core::json::{parse_str, JsonValue};

use crate::Res;

#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// Arguments object as compact JSON text, as OpenAI clients expect it.
    pub arguments: String,
    /// The same arguments parsed; a string when the text was not valid JSON.
    pub arguments_json: JsonValue,
}

impl ToolCall {
    pub fn to_json(&self) -> JsonValue {
        let s = |v: &str| JsonValue::String(v.to_string());
        let function = vec![("name".to_string(), s(&self.name)), ("arguments".to_string(), s(&self.arguments))];
        JsonValue::Object(vec![
            ("id".to_string(), s(&self.id)),
            ("type".to_string(), s("function")),
            ("function".to_string(), JsonValue::Object(function)),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    /// `content` as sent: null, a string, or an array of content parts.
    pub content: JsonValue,
    /// Reasoning text; `Some("")` when the key was present but empty.
    pub thinking: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    pub tool_call_id: Option<String>,
    /// Non-standard flag some templates use to announce tools mid-conversation.
    pub additional_tools: bool,
}

impl ChatMessage {
    pub fn new(role: &str, content: &str) -> Self {
        Self {
            role: role.to_string(),
            content: JsonValue::String(content.to_string()),
            thinking: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            additional_tools: false,
        }
    }

    /// Read one OpenAI-style message object.
    pub fn from_json(m: &JsonValue) -> Self {
        let text = |key: &str| m.get(key).and_then(|v| v.as_str()).filter(|s| !s.is_empty()).map(str::to_string);
        let thinking = ["thinking", "reasoning", "reasoning_content"].iter().find_map(|k| m.get(k)).map(|v| match v {
            JsonValue::String(s) => s.clone(),
            JsonValue::Null => String::new(),
            other => other.to_json_string(),
        });
        let calls = m.get("tool_calls").and_then(|v| v.as_arr()).unwrap_or(&[]);
        Self {
            role: text("role").unwrap_or_else(|| "user".to_string()),
            content: m.get("content").cloned().unwrap_or(JsonValue::Null),
            thinking,
            tool_calls: calls.iter().enumerate().map(|(i, tc)| tool_call_from_json(tc, i)).collect(),
            tool_call_id: text("tool_call_id"),
            additional_tools: m.get("additional_tools").is_some_and(|v| !is_falsy(v)),
        }
    }
}

fn tool_call_from_json(tc: &JsonValue, index: usize) -> ToolCall {
    let f = tc.get("function").unwrap_or(tc);
    let str_of = |v: Option<&JsonValue>| v.and_then(|v| v.as_str()).unwrap_or("").to_string();
    let arguments_json = match f.get("arguments") {
        Some(JsonValue::String(s)) if matches!(s.trim(), "" | "{}" | "null") => JsonValue::object(),
        Some(JsonValue::String(s)) => parse_str(s.trim()).unwrap_or_else(|_| JsonValue::String(s.clone())),
        Some(v) => v.clone(),
        None => JsonValue::object(),
    };
    let arguments = match &arguments_json {
        JsonValue::String(s) => s.clone(),
        other => other.to_json_string(),
    };
    let mut id = str_of(tc.get("id"));
    if id.is_empty() {
        id = format!("call_{index}");
    }
    ToolCall { id, name: str_of(f.get("name")), arguments, arguments_json }
}

/// Jinja truthiness, negated.
pub fn is_falsy(v: &JsonValue) -> bool {
    match v {
        JsonValue::Null => true,
        JsonValue::String(s) => s.is_empty(),
        JsonValue::Array(a) => a.is_empty(),
        JsonValue::Object(o) => o.is_empty(),
        JsonValue::Bool(b) => !*b,
        JsonValue::Number(n) => *n == 0.0,
    }
}

#[derive(Debug, Clone)]
pub struct ToolDef {
    pub name: String,
    /// The tool as sent, with OpenAI's `function` wrapper removed.
    pub raw: JsonValue,
}

impl ToolDef {
    pub fn from_json(tool: &JsonValue) -> Self {
        let mut raw = tool.get("function").unwrap_or(tool).clone();
        // Keep a wrapper-level `defer_loading` visible to templates.
        if let (JsonValue::Object(fields), Some(v)) = (&mut raw, tool.get("defer_loading")) {
            if !fields.iter().any(|(k, _)| k == "defer_loading") {
                fields.push(("defer_loading".to_string(), v.clone()));
            }
        }
        let name = raw.get("name").and_then(|v| v.as_str()).unwrap_or("").to_string();
        Self { name, raw }
    }

    /// JSON schema of the arguments, if given.
    pub fn parameters(&self) -> Option<&JsonValue> {
        self.raw.get("parameters")
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ChatOptions {
    pub enable_thinking: bool,
    /// Keep reasoning of earlier turns in the prompt.
    pub preserve_thinking: bool,
}

impl Default for ChatOptions {
    fn default() -> Self {
        Self { enable_thinking: true, preserve_thinking: false }
    }
}

/// Renders conversations into a model's prompt format.
pub trait ChatFormatter: Send + Sync {
    /// Render up to and including the header of the assistant's next turn.
    ///
    /// Everything in `messages` and `tools` is untrusted: control tokens spelled
    /// out in it must not reach the tokenizer as control tokens.
    fn render(&self, messages: &[ChatMessage], tools: &[ToolDef], options: ChatOptions) -> Res<String>;
}

/// Text to token ids and back.
pub trait TokenCodec: Send + Sync {
    /// Number of ids the model can emit.
    fn vocab_len(&self) -> usize;

    /// Tokenize; control tokens spelled out in `text` become their ids.
    fn encode(&self, text: &str) -> Vec<u32>;

    /// Append the bytes of `id` to `out`; false if the id is unknown.
    fn token_bytes(&self, id: u32, out: &mut Vec<u8>) -> bool;

    /// Id of an added token such as `<tool_call>`.
    fn special_id(&self, token: &str) -> Option<u32>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_and_tools_from_openai_json() {
        let m = ChatMessage::from_json(
            &parse_str(
                r#"{"role":"assistant","content":null,"reasoning_content":"hm","tool_calls":[
                    {"type":"function","function":{"name":"f","arguments":"{\"b\":1,\"a\":[true]}"}},
                    {"id":"x","function":{"name":"g","arguments":"not json"}},
                    {"id":"y","function":{"name":"h","arguments":" {} "}}]}"#,
            )
            .unwrap(),
        );
        assert_eq!((m.role.as_str(), m.thinking.as_deref()), ("assistant", Some("hm")));
        assert!(m.content.is_null());
        assert_eq!(m.tool_calls[0].id, "call_0");
        assert_eq!(m.tool_calls[0].arguments, r#"{"b":1,"a":[true]}"#);
        assert_eq!(m.tool_calls[1].arguments_json, JsonValue::String("not json".into()));
        assert_eq!(m.tool_calls[2].arguments, "{}");

        let t = ToolDef::from_json(
            &parse_str(r#"{"type":"function","defer_loading":true,"function":{"name":"f","parameters":{"type":"object"}}}"#).unwrap(),
        );
        assert_eq!(t.name, "f");
        assert!(t.parameters().is_some());
        assert_eq!(t.raw.get("defer_loading").and_then(|v| v.as_bool()), Some(true));
    }
}
