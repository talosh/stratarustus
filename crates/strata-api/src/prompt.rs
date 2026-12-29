// Text rendering adapted from Strata terminal/serve/frontend.py and qwen4_dialect.py
// at commit 3f72fa282604d2405e00a73c928c5076bc0c0df0 (MIT), using the Qwen4 pack template.
use crate::dialect::Dialect;
use crate::tokenizer::Tokenizer;
use serde::Deserialize;
use serde_json::{json, Value};
use std::ops::Range;

const TOOL_TAGS: &[&str] = &[
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
];

/// What `effort_kwargs` of the Python server's frontend gives for one value: nothing, thinking off, or a level.
#[derive(Clone, Copy, PartialEq)]
enum Kwarg {
    Off,
    Level(&'static str),
}

/// `qwen4_dialect.effort_kwargs`: a client's word -> the template's kwargs (`None` = `{}`), for any family: a level the model lacks becomes the next
/// one up, else the next one down (`Dialect::nearest`). A word that is no effort word is a 400.
fn effort_kwargs(dialect: &Dialect, value: Option<&Value>, repr: &dyn Fn(&Value) -> String) -> Result<Option<Kwarg>, String> {
    let value = match value {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::String(s)) if s.is_empty() => return Ok(None),
        Some(Value::Bool(false)) => return Ok(Some(Kwarg::Off)),
        Some(value) => value,
    };
    let key = match value {
        Value::String(s) => s.trim().to_lowercase(),
        _ => String::new(),
    };
    Ok(Some(match key.as_str() {
        "none" | "off" | "minimal" | "disabled" | "false" => Kwarg::Off,
        word @ ("low" | "medium" | "high" | "xhigh") => Kwarg::Level(dialect.nearest(word)),
        "max" | "maximum" => Kwarg::Level(dialect.nearest("xhigh")),
        _ => {
            let (last, others) = dialect.levels.split_last().expect("a model has levels");
            return Err(format!("unknown reasoning effort {}: use {} or {last}", repr(value), others.join(", ")));
        }
    }))
}

/// The effort word the template renders (one of the dialect's levels): the Python server's `frontend.openai_to_messages` kwargs rules.
/// The top-level `reasoning_effort` (or `reasoning.effort`) first; then `chat_template_kwargs` key by key, in the order the client wrote
/// them: a falsy `enable_thinking` (false, null, 0, "") turns thinking off, a truthy one changes nothing, and `reasoning_effort` /
/// `thinking_mode` are read while thinking is not off yet (an unknown word there is a 400 only if it is read). A model that always thinks gets its
/// lowest level where the client wants thinking off.
pub fn template_effort(
    dialect: &Dialect,
    reasoning_effort: Option<&Value>,
    reasoning: Option<&Value>,
    template_kwargs: Option<&Value>,
    repr: &dyn Fn(&Value) -> String,
) -> Result<&'static str, String> {
    let given = reasoning_effort.filter(|v| !v.is_null() && **v != "");
    let from_reasoning = reasoning.and_then(Value::as_object).and_then(|o| o.get("effort"));
    let (mut off, mut level) = (false, None);
    let apply = |kw: Option<Kwarg>, off: &mut bool, level: &mut Option<&'static str>| match kw {
        Some(Kwarg::Off) => *off = true,
        Some(Kwarg::Level(l)) => *level = Some(l),
        None => {}
    };
    apply(effort_kwargs(dialect, given.or(from_reasoning), repr)?, &mut off, &mut level);
    let empty = serde_json::Map::new();
    let truthy = |v: &Value| match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    };
    let ctk = match template_kwargs {
        None => &empty,
        Some(v) if !truthy(v) => &empty,
        Some(Value::Object(o)) => o,
        Some(_) => return Err("chat_template_kwargs must be an object".into()),
    };
    for (key, value) in ctk {
        if key == "enable_thinking" && !truthy(value) {
            off = true;
            level = None;
        } else if (key == "reasoning_effort" || key == "thinking_mode") && !off {
            apply(effort_kwargs(dialect, Some(value), repr)?, &mut off, &mut level);
        }
    }
    Ok(if off { dialect.nearest("off") } else { level.unwrap_or(dialect.default) })
}

#[derive(Deserialize)]
pub struct Message {
    pub role: Role,
    #[serde(default)]
    pub content: Value,
    #[serde(default, alias = "reasoning")]
    pub reasoning_content: Value,
    #[serde(default)]
    pub tool_calls: Vec<ToolCall>,
    tool_call_id: Option<String>,
}

#[derive(Clone, Copy, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    Developer,
    User,
    Assistant,
    Tool,
}

#[derive(Deserialize)]
pub struct ToolCall {
    id: Option<String>,
    pub function: Function,
}

#[derive(Deserialize)]
pub struct Function {
    pub name: String,
    #[serde(default)]
    pub arguments: Value,
}

pub struct Prompt {
    pub text: String,
    pub plain: Vec<Range<usize>>,
    /// the sources of the pictures, in prompt order (one `IMAGE_MARKER` each in `text`)
    pub images: Vec<String>,
}

/// What the Qwen4 template writes for a picture; the server later makes the one `<|image_pad|>` as many as the picture has tokens.
pub const IMAGE_MARKER: &str = "<|vision_start|><|image_pad|><|vision_end|>";

impl Prompt {
    pub fn literal(
        &mut self,
        tokenizer: &Tokenizer,
        text: &str,
        keep: impl Fn(&str, &Range<usize>) -> bool,
    ) {
        self.plain.extend(
            tokenizer
                .protected(text)
                .filter(|m| !keep(&text[m.clone()], m))
                .map(|m| m.start + self.text.len()..m.end + self.text.len()),
        );
        self.text.push_str(text);
    }
}

pub fn json_text(value: &Value) -> String {
    fn write(value: &Value, out: &mut String) {
        match value {
            Value::Array(values) => {
                out.push('[');
                for (index, value) in values.iter().enumerate() {
                    if index != 0 {
                        out.push_str(", ");
                    }
                    write(value, out);
                }
                out.push(']');
            }
            Value::Object(values) => {
                out.push('{');
                for (index, (key, value)) in values.iter().enumerate() {
                    if index != 0 {
                        out.push_str(", ");
                    }
                    out.push_str(&serde_json::to_string(key).unwrap());
                    out.push_str(": ");
                    write(value, out);
                }
                out.push('}');
            }
            Value::Number(n) if n.is_f64() => out.push_str(&crate::normalize::py_float(n.as_f64().unwrap())),
            scalar => out.push_str(&scalar.to_string()),
        }
    }
    let mut out = String::new();
    write(value, &mut out);
    out
}

pub fn text(value: &Value, reasoning: bool) -> Result<String, &'static str> {
    Ok(match value {
        Value::Null => String::new(),
        Value::String(text) => text.clone(),
        Value::Array(parts) => {
            let mut text = String::new();
            for part in parts {
                if let Some(string) = part.as_str() {
                    text.push_str(string);
                } else if part["type"] == "text" || (reasoning && part["type"].is_null()) {
                    text.push_str(part["text"].as_str().unwrap_or_default());
                } else if reasoning {
                    text.push_str(&json_text(part));
                } else {
                    return Err("only text message parts are supported");
                }
            }
            text
        }
        other => json_text(other),
    })
}

pub fn order_messages(messages: &[Message]) -> Vec<&Message> {
    let mut messages = messages.iter().peekable();
    let mut ordered = Vec::new();
    let mut calls: &[ToolCall] = &[];
    while let Some(message) = messages.next() {
        if message.role != Role::Tool {
            ordered.push(message);
            calls = if message.role == Role::Assistant {
                &message.tool_calls
            } else {
                &[]
            };
            continue;
        }
        let start = ordered.len();
        ordered.push(message);
        while let Some(next) = messages.next_if(|message| message.role == Role::Tool) {
            ordered.push(next);
        }
        let position = |result: &Message| {
            result
                .tool_call_id
                .as_ref()
                .and_then(|id| calls.iter().position(|call| call.id.as_ref() == Some(id)))
        };
        let ranks: Option<std::collections::HashSet<_>> = ordered[start..]
            .iter()
            .map(|result| position(result))
            .collect();
        if ranks
            .is_some_and(|ranks| ranks.len() == calls.len() && ranks.len() == ordered.len() - start)
        {
            ordered[start..].sort_by_key(|result| position(result));
        }
    }
    ordered
}

/// A message's content as text, with a picture (`{"type":"image","source":S}`) as the template's marker: the text, where the markers are in it,
/// and the pictures' sources.
pub(crate) fn content_text(value: &Value) -> Result<(String, Vec<Range<usize>>, Vec<String>), &'static str> {
    if let Value::Array(parts) = value {
        if parts.iter().any(|p| p["type"] == "image") {
            let (mut out, mut spans, mut sources) = (String::new(), Vec::new(), Vec::new());
            for part in parts {
                if let Some(string) = part.as_str() {
                    out.push_str(string);
                } else if part["type"] == "text" {
                    out.push_str(part["text"].as_str().unwrap_or_default());
                } else if part["type"] == "image" {
                    let start = out.len();
                    out.push_str(IMAGE_MARKER);
                    spans.push(start..out.len());
                    sources.push(part["source"].as_str().unwrap_or_default().to_string());
                } else {
                    return Err("only text message parts are supported");
                }
            }
            return Ok((out, spans, sources));
        }
    }
    Ok((text(value, false)?, Vec::new(), Vec::new()))
}

pub fn render(
    tokenizer: &Tokenizer,
    messages: &[Message],
    tools: &[Value],
    effort: &str,
    preserve: bool,
) -> Result<Prompt, &'static str> {
    if tokenizer.nemo {
        return crate::nemo::render(tokenizer, messages, tools, effort, preserve);
    }
    let mut prompt = Prompt {
        text: format!("<|im_start|>system\nReasoning effort is set to {effort}."),
        plain: Vec::new(),
        images: Vec::new(),
    };
    if !tools.is_empty() {
        prompt.text.push_str("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for tool in tools {
            if !tool.is_object() {
                return Err("invalid function tool");
            }
            let formatted =
                json!({"type":"function", "function":tool.get("function").unwrap_or(tool)});
            prompt.literal(tokenizer, &json_text(&formatted), |_, _| false);
            prompt.text.push('\n');
        }
        prompt.text.push_str("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
    }
    prompt.text.push_str("<|im_end|>\n");
    let messages = order_messages(messages);
    let role = |index: usize, message: &Message| {
        if index > 0 && matches!(message.role, Role::System | Role::Developer) {
            Role::User
        } else {
            message.role
        }
    };
    let last_user = messages
        .iter()
        .enumerate()
        .rfind(|(index, message)| role(*index, message) == Role::User)
        .map(|(index, _)| index);
    for (index, message) in messages.iter().enumerate() {
        let (raw, markers, sources) = content_text(&message.content)?;
        let assistant = message.role == Role::Assistant;
        if assistant
            && raw.trim().is_empty()
            && message.tool_calls.is_empty()
            && index + 1 < messages.len()
        {
            continue;
        }
        prompt.text.push_str(match role(index, message) {
            Role::System | Role::Developer => "<|im_start|>system\n",
            Role::User => "<|im_start|>user\n",
            Role::Assistant => "<|im_start|>assistant\n",
            Role::Tool => "<|im_start|>tool\n",
        });
        if assistant {
            prompt.text.push_str("<think>");
            if preserve || last_user.is_none_or(|last| index >= last) {
                let reasoning = text(&message.reasoning_content, true)?;
                prompt.literal(tokenizer, reasoning.trim(), |tag, _| {
                    TOOL_TAGS.contains(&tag)
                });
            }
            prompt.text.push_str("</think>");
        }
        prompt.images.extend(sources);
        let content = if assistant { raw.trim() } else { &raw };
        // where the picture markers are in `content` (an assistant's text is trimmed): they stay the template's special tokens
        let shift = if assistant { raw.len() - raw.trim_start().len() } else { 0 };
        let markers: Vec<Range<usize>> = markers.into_iter().filter(|m| m.start >= shift).map(|m| m.start - shift..m.end - shift).collect();
        let inline_reasoning =
            assistant && content.starts_with("<think>") && content.contains("</think>");
        let wrapped_result = message.role == Role::User
            && content.trim().starts_with("<tool_response>")
            && content.trim().ends_with("</tool_response>");
        prompt.literal(tokenizer, content, |tag, span| {
            markers.iter().any(|m| m.start <= span.start && span.end <= m.end)
                || (assistant && TOOL_TAGS.contains(&tag))
                || (inline_reasoning
                    && ((tag == "<think>" && span.start == 0)
                        || (tag == "</think>" && content.find(tag) == Some(span.start))))
                || (wrapped_result
                    && ((tag == "<tool_response>" && content[..span.start].trim().is_empty())
                        || (tag == "</tool_response>" && content[span.end..].trim().is_empty())))
        });
        if assistant {
            for call in &message.tool_calls {
                let function = &call.function;
                let arguments = match &function.arguments {
                    Value::String(source) if source.trim().is_empty() => Value::Null,
                    Value::String(source) => {
                        serde_json::from_str(source).map_err(|_| "invalid tool arguments")?
                    }
                    value => value.clone(),
                };
                prompt.text.push_str("<tool_call>\n<function=");
                prompt.text.push_str(&function.name);
                prompt.text.push_str(">\n");
                if let Value::Object(arguments) = arguments {
                    for (key, value) in arguments {
                        if key.is_empty() || key.contains(['<', '>', '\r', '\n']) {
                            return Err("invalid tool parameter name");
                        }
                        prompt.text.push_str("<parameter=");
                        prompt.literal(tokenizer, &key, |_, _| false);
                        prompt.text.push_str(">\n");
                        let value = value
                            .as_str()
                            .map(str::to_owned)
                            .unwrap_or_else(|| json_text(&value));
                        prompt.literal(tokenizer, &value, |tag, _| TOOL_TAGS.contains(&tag));
                        prompt.text.push_str("\n</parameter>\n");
                    }
                } else if !arguments.is_null() {
                    return Err("tool arguments must be a JSON object");
                }
                prompt.text.push_str("</function>\n</tool_call>");
            }
        }
        if message.role == Role::Tool {
            prompt.text.push('\n');
        }
        prompt.text.push_str("<|im_end|>\n");
    }
    prompt.text.push_str("<|im_start|>assistant\n<think>");
    if effort == "off" {
        prompt.text.push_str("</think>");
    }
    Ok(prompt)
}

/// What a rendered prompt goes on with so that the reply holds no thought, at a level that has one.
pub fn no_thought() -> &'static str {
    if crate::dialect::current().name == "mistral" { "[THINK][/THINK]" } else { "</think>" }
}

/// The tokens that begin a thought and a tool call.
pub fn beginnings(tokenizer: &Tokenizer) -> Vec<u32> {
    let names = if crate::dialect::current().name == "mistral" { ["[THINK]", "[TOOL_CALLS]"] } else { ["<think>", "<tool_call>"] };
    names.iter().filter_map(|n| <[u32; 1]>::try_from(tokenizer.encode(n, &[])).ok()).map(|t| t[0]).collect()
}

pub fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_".contains(&b))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// a model that always thinks and has other levels
    const ALWAYS: Dialect = Dialect { name: "always", levels: &["low", "medium", "high"], default: "high", archs: &[] };
    fn named(family: &str) -> &'static Dialect {
        Dialect::named(family).unwrap_or(const { &ALWAYS })
    }
    fn level(family: &str, effort: Value, kwargs: Value) -> Result<&'static str, String> {
        template_effort(named(family), Some(&effort), None, Some(&kwargs), &|v| v.to_string())
    }

    #[test]
    fn every_effort_word_gets_the_nearest_level() {
        let words = [
            ("none", "off", "low"), ("off", "off", "low"), ("minimal", "off", "low"), ("disabled", "off", "low"), ("false", "off", "low"),
            ("low", "low", "low"), ("medium", "high", "medium"), ("high", "high", "high"),
            ("xhigh", "xhigh", "high"), ("max", "xhigh", "high"), ("maximum", "xhigh", "high"), (" High ", "high", "high"),
        ];
        for (word, qwen4, always) in words {
            for (family, want) in [("qwen4", qwen4), ("mistral", qwen4), ("always", always)] {
                assert_eq!(level(family, json!(word), Value::Null), Ok(want), "{family} {word}");
                assert_eq!(level(family, Value::Null, json!({"reasoning_effort": word})), Ok(want), "{family} kwargs {word}");
                let reasoning = json!({"effort": word});
                assert_eq!(template_effort(named(family), None, Some(&reasoning), None, &|v| v.to_string()), Ok(want), "{family} reasoning {word}");
            }
        }
        for (family, off) in [("qwen4", "off"), ("mistral", "off"), ("always", "low")] {
            assert_eq!(level(family, json!(false), Value::Null), Ok(off));
            assert_eq!(level(family, Value::Null, json!({"enable_thinking": false})), Ok(off));
            assert_eq!(level(family, json!("high"), json!({"enable_thinking": false})), Ok(off));
            assert_eq!(level(family, Value::Null, json!({"enable_thinking": true})), Ok("high")); // the default
            assert_eq!(level(family, Value::Null, Value::Null), Ok(named(family).default));
        }
    }

    #[test]
    fn a_word_that_is_no_effort_word_is_an_error() {
        assert_eq!(level("qwen4", json!("turbo"), Value::Null).unwrap_err(), "unknown reasoning effort \"turbo\": use off, low, high or xhigh");
        assert_eq!(level("always", json!("turbo"), Value::Null).unwrap_err(), "unknown reasoning effort \"turbo\": use low, medium or high");
        assert!(level("always", json!(3), Value::Null).is_err());
    }
}
