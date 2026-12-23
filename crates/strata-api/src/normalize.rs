// Message normalisation and the seamless hash chain, ported from the Python server so that both agree to the byte:
//   terminal/serve/frontend.py   openai_to_messages, _check_parts, _parts_of, _text_of, _image_source, tool_arguments,
//                                declared_parameters, cut_arguments / _Lenient, _order_chat_tool_results, _late_system_to_user
//   serve/seamless.py            _canon, prefix_hashes (the chain h_i = sha256(h_{i-1} + canon(m_i)))
// at Strata commit 3f72fa282604d2405e00a73c928c5076bc0c0df0 (MIT) plus our seamless.py (tools/seamless/server).
// `bench/serve/rust_chain_check.py` compares the output with the Python modules, message by message.
//
// Known gaps (Python accepts, this refuses or differs): NaN / Infinity in tool arguments, integers beyond 64 bits (they become floats),
// lone UTF-16 surrogates in JSON strings.
use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet};

type R<T> = Result<T, String>;

const TEXT_PARTS: [&str; 2] = ["text", "input_text"]; // plus a part with no type
const IMAGE_PARTS: [&str; 3] = ["image_url", "input_image", "image"];

fn is_text_part(kind: Option<&Value>) -> bool {
    match kind {
        None | Some(Value::Null) => true,
        Some(Value::String(s)) => TEXT_PARTS.contains(&s.as_str()),
        _ => false,
    }
}
fn is_image_part(kind: Option<&Value>) -> bool {
    matches!(kind, Some(Value::String(s)) if IMAGE_PARTS.contains(&s.as_str()))
}
pub(crate) fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) | Some(Value::Bool(false)) => false,
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
        Some(Value::Number(n)) => n.as_f64() != Some(0.0),
        _ => true,
    }
}

/// The value of `key`, moved out of the map (null is left in its place).
fn take(m: &mut Map<String, Value>, key: &str) -> Option<Value> {
    m.get_mut(key).map(Value::take)
}

/// A string value's text, moved; "" for anything else.
fn take_str(m: &mut Map<String, Value>, key: &str) -> String {
    match take(m, key) {
        Some(Value::String(s)) => s,
        _ => String::new(),
    }
}

/// `_object_list`: a list of objects; a string is decoded as JSON first; null / missing is empty.
pub(crate) fn object_list(value: Option<Value>, name: &str) -> R<Vec<Map<String, Value>>> {
    let value = match value {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::String(s)) => serde_json::from_str::<Value>(&s)
            .map_err(|_| format!("{name} must be a list of objects (a string was sent that is not JSON)"))?,
        Some(v) => v,
    };
    let wrong = || format!("{name} must be a list of objects");
    let Value::Array(items) = value else { return Err(wrong()) };
    items.into_iter().map(|v| if let Value::Object(o) = v { Ok(o) } else { Err(wrong()) }).collect()
}

/// `_check_parts`: content is null, a string or a list of parts; a refusal part is read as text.
pub(crate) fn check_parts(content: Option<Value>, path: impl Fn() -> String) -> R<Value> {
    match content {
        None | Some(Value::Null) => Ok(Value::Null),
        Some(text @ Value::String(_)) => Ok(text),
        Some(Value::Array(mut parts)) => {
            for (j, part) in parts.iter_mut().enumerate() {
                let Some(p) = part.as_object_mut() else { continue };
                let kind = p.get("type");
                if is_text_part(kind) && p.contains_key("text") && !p["text"].is_string() {
                    return Err(format!("{}[{j}].text must be a string", path()));
                }
                if kind.and_then(Value::as_str) == Some("refusal") {
                    let refusal = if truthy(p.get("refusal")) { p["refusal"].take() } else { Value::String(String::new()) };
                    if !refusal.is_string() {
                        return Err(format!("{}[{j}].refusal must be a string", path()));
                    }
                    let mut o = Map::new();
                    o.insert("type".into(), "text".into());
                    o.insert("text".into(), refusal);
                    *part = Value::Object(o);
                }
            }
            Ok(Value::Array(parts))
        }
        Some(_) => Err(format!("{} must be a string or an array of content parts", path())),
    }
}

/// The text of a checked content: its text parts joined. The first one's string is moved (nearly always the only one), the rest are added to it.
pub(crate) fn text_of(content: Value) -> String {
    match content {
        Value::String(s) => s,
        Value::Array(mut parts) => {
            let mut out = String::new();
            for p in parts.iter_mut().filter_map(Value::as_object_mut).filter(|p| is_text_part(p.get("type"))) {
                let text = take_str(p, "text");
                if out.is_empty() {
                    out = text;
                } else {
                    out.push_str(&text);
                }
            }
            out
        }
        _ => String::new(),
    }
}

pub(crate) fn has_image(content: &Value) -> bool {
    content.as_array().is_some_and(|a| a.iter().any(|p| p.as_object().is_some_and(|p| is_image_part(p.get("type")))))
}

fn image_source(part: &mut Map<String, Value>) -> String {
    if part.get("type").and_then(Value::as_str) == Some("image") {
        let Some(src) = part.get_mut("source").and_then(Value::as_object_mut) else { return String::new() };
        if src.get("type").and_then(Value::as_str) == Some("base64") {
            let media = src.get("media_type").and_then(Value::as_str).unwrap_or("image/png");
            return format!("data:{media};base64,{}", src.get("data").and_then(Value::as_str).unwrap_or(""));
        }
        let url = take_str(src, "url");
        return if url.is_empty() { take_str(src, "path") } else { url };
    }
    match part.get_mut("image_url") {
        Some(Value::Object(o)) => take_str(o, "url"),
        _ => take_str(part, "image_url"),
    }
}

pub(crate) fn parts_of(content: Value) -> Value {
    if !has_image(&content) {
        return Value::String(text_of(content));
    }
    let Value::Array(parts) = content else { unreachable!("has_image: an array") };
    let mut items = Vec::new();
    for part in parts {
        let Value::Object(mut p) = part else { continue };
        if is_image_part(p.get("type")) {
            let mut o = Map::new();
            o.insert("type".into(), "image".into());
            o.insert("source".into(), Value::String(image_source(&mut p)));
            items.push(Value::Object(o));
        } else if is_text_part(p.get("type")) && p.contains_key("text") {
            let mut o = Map::new();
            o.insert("type".into(), "text".into());
            o.insert("text".into(), p["text"].take());
            items.push(Value::Object(o));
        }
    }
    Value::Array(items)
}

// ---------------------------------------------------------------------------------------------------------- _Lenient

struct Lenient {
    s: Vec<char>,
    i: usize,
    cut_ok: bool,
    cut: bool,
}

impl Lenient {
    fn new(text: &str) -> Self {
        Lenient { s: text.chars().collect(), i: 0, cut_ok: false, cut: false }
    }
    fn peek(&mut self) -> Option<char> {
        while self.i < self.s.len() && matches!(self.s[self.i], ' ' | '\t' | '\r' | '\n') {
            self.i += 1;
        }
        self.s.get(self.i).copied()
    }
    fn hex_all(chars: &[char]) -> bool {
        chars.iter().all(char::is_ascii_hexdigit)
    }
    fn string(&mut self) -> R<String> {
        let q = self.s[self.i];
        self.i += 1;
        let mut out = String::new();
        while self.i < self.s.len() {
            let c = self.s[self.i];
            if c == q {
                self.i += 1;
                return Ok(out);
            }
            if c == '\\' {
                self.i += 1;
                let e = self.s.get(self.i).copied();
                let rest_after_u = if e == Some('u') { &self.s[(self.i + 1).min(self.s.len())..] } else { &[][..] };
                if self.cut_ok && (e.is_none() || (e == Some('u') && rest_after_u.len() < 4 && Self::hex_all(rest_after_u))) {
                    self.i = self.s.len();
                    self.cut = true;
                    return Ok(out);
                }
                if e == Some('u') && rest_after_u.len() >= 4 && Self::hex_all(&rest_after_u[..4]) {
                    let code = u32::from_str_radix(&rest_after_u[..4].iter().collect::<String>(), 16).unwrap();
                    out.push(char::from_u32(code).ok_or("lone surrogate")?);
                    self.i += 5;
                    continue;
                }
                match e {
                    Some('"') => out.push('"'),
                    Some('\'') => out.push('\''),
                    Some('\\') => out.push('\\'),
                    Some('/') => out.push('/'),
                    Some('b') => out.push('\u{8}'),
                    Some('f') => out.push('\u{c}'),
                    Some('n') => out.push('\n'),
                    Some('r') => out.push('\r'),
                    Some('t') => out.push('\t'),
                    _ => return Err("bad escape".into()),
                }
            } else {
                out.push(c);
            }
            self.i += 1;
        }
        if self.cut_ok {
            self.cut = true;
            return Ok(out);
        }
        Err("string not closed".into())
    }
    fn value(&mut self, depth: usize) -> R<Value> {
        if depth > 64 {
            return Err("too deep".into());
        }
        match self.peek() {
            Some('{') => self.obj(depth + 1),
            Some('[') => self.arr(depth + 1),
            Some('"') | Some('\'') => Ok(Value::String(self.string()?)),
            _ => {
                let start = self.i;
                while self.i < self.s.len() && !(self.s[self.i].is_whitespace() || matches!(self.s[self.i], ',' | ']' | '}' | ':')) {
                    self.i += 1;
                }
                if self.i == start {
                    return Err("no value".into());
                }
                let token: String = self.s[start..self.i].iter().collect();
                match token.as_str() {
                    "true" | "True" => Ok(Value::Bool(true)),
                    "false" | "False" => Ok(Value::Bool(false)),
                    "null" | "None" => Ok(Value::Null),
                    _ => serde_json::from_str::<Value>(&token).map_err(|e| e.to_string()),
                }
            }
        }
    }
    fn obj(&mut self, depth: usize) -> R<Value> {
        self.i += 1;
        let mut out = Map::new();
        loop {
            match self.peek() {
                None | Some('}') => {
                    self.i += 1;
                    return Ok(Value::Object(out));
                }
                Some(',') => self.i += 1,
                Some('"') | Some('\'') => {
                    let key = self.string()?;
                    if self.peek() == Some(':') {
                        self.i += 1;
                        let v = self.value(depth)?;
                        out.insert(key, v);
                    } else if !matches!(self.peek(), Some(',') | Some('}') | None) {
                        return Err("object member".into());
                    }
                }
                _ => return Err("object member".into()),
            }
        }
    }
    fn arr(&mut self, depth: usize) -> R<Value> {
        self.i += 1;
        let mut out = Vec::new();
        loop {
            match self.peek() {
                None | Some(']') => {
                    self.i += 1;
                    return Ok(Value::Array(out));
                }
                Some(',') => self.i += 1,
                _ => {
                    out.push(self.value(depth)?);
                    if !matches!(self.peek(), Some(',') | Some(']') | None) {
                        return Err("array element".into());
                    }
                }
            }
        }
    }
}

const LENIENT_MAX: usize = 1 << 20;

/// `lenient_json`: the JSON array or object `text` was meant to be, read past the slips of `Lenient` (None for anything else).
/// Valid JSON is not its business: callers try the strict reader first.
pub fn lenient_json(text: &str) -> Option<Value> {
    let mut t = text.trim_matches(crate::mini_re::py_space);
    let fence = crate::mini_re::Re::new("```[ \t]*(?:json)?[ \t]*\r?\n\\s*", "I");
    let owned;
    if let Some(m) = fence.match_at(t, 0) {
        let rest = t[m[0].unwrap().1..].trim_end_matches(crate::mini_re::py_space);
        owned = rest.strip_suffix("```").map_or(rest, |r| r.trim_end_matches(crate::mini_re::py_space)).to_string();
        t = &owned;
    }
    if !(t.starts_with('[') || t.starts_with('{')) || t.len() > LENIENT_MAX {
        return None;
    }
    let mut r = Lenient::new(t);
    let v = r.value(0).ok()?;
    let rest: String = r.s[r.i.min(r.s.len())..].iter().collect();
    if !rest.trim_matches(|c: char| "]}) \t\r\n".contains(c)).is_empty() {
        return None;
    }
    Some(v)
}

/// `cut_arguments`: the members a call's arguments got before the text ended inside them.
pub(crate) fn cut_arguments(text: &str) -> Option<Map<String, Value>> {
    let t = text.trim_matches(|c: char| c.is_whitespace());
    if !t.starts_with('{') || t.len() > LENIENT_MAX {
        return None;
    }
    let mut r = Lenient::new(t);
    r.cut_ok = true;
    r.i = 1;
    if let Some(first) = r.peek() {
        if first != '"' && first != '\'' {
            return None;
        }
    }
    let n = r.s.len();
    let mut out = Map::new();
    loop {
        let Some(c) = r.peek() else { break };
        if c == '}' {
            break;
        }
        if c == ',' {
            r.i += 1;
            continue;
        }
        if c != '"' && c != '\'' {
            break;
        }
        let key = match r.string() {
            Ok(k) => k,
            Err(_) => break,
        };
        if r.cut || r.peek() != Some(':') {
            break;
        }
        r.i += 1;
        let value = match r.value(0) {
            Ok(v) => v,
            Err(_) => break,
        };
        if r.cut {
            if value.is_string() {
                out.insert(key, value);
            }
            break;
        }
        if r.i >= n && !value.is_string() {
            break;
        }
        out.insert(key, value);
    }
    Some(out)
}

// ---------------------------------------------------------------------------------------------------- tool arguments

pub(crate) fn declared_parameters(tools: Option<&Value>, name: Option<&str>) -> Option<HashSet<String>> {
    for t in tools.and_then(Value::as_array).into_iter().flatten() {
        let Some(t) = t.as_object() else { continue };
        let fun = t.get("function").and_then(Value::as_object).unwrap_or(t);
        if let Some(inner) = t.get("tools").filter(|v| v.is_array()) {
            if let Some(found) = declared_parameters(Some(inner), name) {
                return Some(found);
            }
        }
        if let Some(name) = name.filter(|n| !n.is_empty()) {
            let fname = fun.get("name").and_then(Value::as_str);
            if fname == Some(name) || fname.is_some_and(|f| name.ends_with(&format!(".{f}"))) {
                let schema = [fun.get("parameters"), fun.get("input_schema")].into_iter().flatten().find(|v| truthy(Some(v)));
                let props = schema.and_then(Value::as_object).and_then(|s| s.get("properties")).and_then(Value::as_object);
                return Some(props.map(|p| p.keys().cloned().collect()).unwrap_or_default());
            }
        }
    }
    None
}

pub(crate) fn tool_arguments(raw: Option<Value>, declared: Option<&HashSet<String>>) -> Value {
    let wrap = |text: String| {
        let mut o = Map::new();
        o.insert("arguments".into(), Value::String(text));
        Value::Object(o)
    };
    match raw {
        None | Some(Value::Null) => Value::Object(Map::new()),
        Some(Value::String(s)) if s.trim().is_empty() => Value::Object(Map::new()),
        Some(v @ Value::Object(_)) => v,
        Some(Value::String(s)) => match serde_json::from_str::<Value>(&s) {
            Ok(v @ Value::Object(_)) => v,
            Ok(_) => wrap(s),
            Err(_) => {
                if declared.is_none_or(|d| !d.contains("arguments")) {
                    if let Some(cut) = cut_arguments(&s) {
                        return Value::Object(cut);
                    }
                }
                wrap(s)
            }
        },
        Some(other) => wrap(dumps(&other, false)),
    }
}

// ----------------------------------------------------------------------------------------------- the normalised list

/// `openai_to_messages` for the Qwen4 family: the messages as the template and the seamless module see them.
/// What one message becomes, and its call ids (the message's own, and its tool calls').
type PerMessage = (Value, (Value, Vec<Value>));

/// One message of the request (`openai_to_messages`' loop body). The message is used up: its strings (content, thinking, arguments) are moved into the
/// normalised message, not copied, because a chat that is re-sent whole has tens of megabytes of them.
fn normalize_one(tools: Option<&Value>, i: usize, mut m: Map<String, Value>) -> R<PerMessage> {
    let mut role = take(&mut m, "role").unwrap_or(Value::Null);
    if role.as_str() == Some("developer") {
        role = Value::String("system".into());
    }
    let images = matches!(role.as_str(), Some("user" | "tool" | "assistant"));
    let content = check_parts(take(&mut m, "content"), || format!("messages[{i}].content"))?;
    let content = if images { parts_of(content) } else { Value::String(text_of(content)) };
    let call_id = if role.as_str() == Some("tool") { take(&mut m, "tool_call_id").unwrap_or(Value::Null) } else { Value::Null };
    let mut out = Map::new();
    out.insert("role".into(), role);
    out.insert("content".into(), content);
    if truthy(m.get("reasoning_content")) {
        out.insert("reasoning_content".into(), m["reasoning_content"].take());
    }
    let mut call_ids = Vec::new();
    if truthy(m.get("tool_calls")) {
        let mut calls = Vec::new();
        for mut c in object_list(take(&mut m, "tool_calls"), "tool_calls")? {
            call_ids.push(take(&mut c, "id").unwrap_or(Value::Null));
            let mut fun = match c.get_mut("function") {
                None => c,
                Some(Value::Object(f)) => std::mem::take(f),
                Some(_) => return Err("tool_calls must be a list of objects (each with a \"function\" object)".into()),
            };
            let name = take(&mut fun, "name").unwrap_or(Value::Null);
            let declared = declared_parameters(tools, name.as_str());
            let mut f = Map::new();
            f.insert("name".into(), name);
            f.insert("arguments".into(), tool_arguments(take(&mut fun, "arguments"), declared.as_ref()));
            let mut call = Map::new();
            call.insert("function".into(), Value::Object(f));
            calls.push(Value::Object(call));
        }
        out.insert("tool_calls".into(), Value::Array(calls));
    }
    Ok((Value::Object(out), (call_id, call_ids)))
}

/// Messages this many or more are normalised on several threads (each message is independent; the order of the result and of the first error stay).
const PARALLEL_FROM: usize = 256;

/// `normalize_owned` for a request that is kept (the checks and tests): works on a copy of its messages.
pub fn normalize(req: &Value) -> R<Vec<Value>> {
    normalize_on(req.get("messages").cloned(), req.get("tools"), None)
}

/// The request's `messages` (taken out of it) and its `tools`: the normalised messages.
pub fn normalize_owned(messages: Option<Value>, tools: Option<&Value>) -> R<Vec<Value>> {
    normalize_on(messages, tools, None)
}

/// `normalize_owned`, on `workers` threads (None: as many as the history is worth).
fn normalize_on(messages: Option<Value>, tools: Option<&Value>, workers: Option<usize>) -> R<Vec<Value>> {
    let value = match messages {
        None | Some(Value::Null) => Value::Array(Vec::new()),
        Some(Value::String(text)) => {
            serde_json::from_str::<Value>(&text).map_err(|_| "messages must be a list of objects (a string was sent that is not JSON)".to_string())?
        }
        Some(other) => other,
    };
    let mut list = match value {
        Value::Array(items) if items.iter().all(Value::is_object) => items,
        _ => return Err("messages must be a list of objects".into()),
    };
    let one = |i: usize, m: &mut Value| {
        let Value::Object(m) = m.take() else { unreachable!("checked above") };
        normalize_one(tools, i, m)
    };
    let n = list.len();
    let workers = workers.unwrap_or(if n >= PARALLEL_FROM { std::thread::available_parallelism().map_or(1, |p| p.get()).min(8) } else { 1 });
    let mut done: Vec<R<PerMessage>> = Vec::with_capacity(n);
    if workers <= 1 {
        done.extend(list.iter_mut().enumerate().map(|(i, m)| one(i, m)));
    } else {
        let chunk = n.div_ceil(workers);
        let one = &one;
        let parts: Vec<Vec<R<PerMessage>>> = std::thread::scope(|scope| {
            let handles: Vec<_> = list
                .chunks_mut(chunk)
                .enumerate()
                .map(|(c, items)| scope.spawn(move || items.iter_mut().enumerate().map(|(j, m)| one(c * chunk + j, m)).collect::<Vec<_>>()))
                .collect();
            handles.into_iter().map(|h| h.join().expect("a normalise worker panicked")).collect()
        });
        done.extend(parts.into_iter().flatten());
    }
    let mut messages: Vec<Value> = Vec::with_capacity(n);
    let mut ids: Vec<(Value, Vec<Value>)> = Vec::with_capacity(n);
    for result in done {
        let (message, call) = result?;
        messages.push(message);
        ids.push(call);
    }
    order_tool_results(&mut messages, &mut ids);
    // _late_system_to_user: a system message after the first becomes a user message, in place
    for (i, m) in messages.iter_mut().enumerate() {
        if i > 0 && m["role"].as_str() == Some("system") {
            m["role"] = Value::String("user".into());
        }
    }
    environment_to_user(&mut messages);
    Ok(messages)
}

/// Config `env_to_user`: see `move_environment`.
pub fn environment_to_user(messages: &mut [Value]) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var("STRATA_API_ENV_TO_USER").as_deref() == Ok("1")) {
        move_environment(messages);
    }
}

/// `_env_to_user`: the `<env>` block some clients write near the start of the system message (the folder, the date) goes to the front of the first user
/// message, so that the long rest of the system turn is the same in every session and need not be read again.
fn move_environment(messages: &mut [Value]) {
    if messages.first().is_none_or(|m| m["role"] != "system") {
        return;
    }
    let Some(text) = messages[0]["content"].as_str() else { return };
    // `(?:[^\n]*environment you are running in:\n)?<env>\n.*?\n</env>\n?`
    let Some((open, close)) = text.match_indices("<env>\n").find_map(|(i, _)| text[i + 6..].find("\n</env>").map(|j| (i, i + 6 + j + 7))) else { return };
    let lead = "environment you are running in:\n";
    let start = if text[..open].ends_with(lead) { text[..open - lead.len()].rfind('\n').map_or(0, |i| i + 1) } else { open };
    let end = close + usize::from(text[close..].starts_with('\n'));
    let block = text[start..end].trim_end_matches('\n').to_string() + "\n\n";
    let rest = format!("{}{}", &text[..start], &text[end..]);
    let Some(user) = messages.iter().skip(1).position(|m| m["role"] == "user").map(|i| i + 1) else { return };
    match &mut messages[user]["content"] {
        Value::String(s) => s.insert_str(0, &block),
        Value::Array(parts) => parts.insert(0, serde_json::json!({"type": "text", "text": block})),
        _ => return,
    }
    messages[0]["content"] = Value::String(rest);
}

pub(crate) fn order_tool_results(messages: &mut Vec<Value>, ids: &mut Vec<(Value, Vec<Value>)>) {
    let n = messages.len();
    let mut i = 0;
    while i < n {
        if messages[i]["role"].as_str() != Some("tool") {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < n && messages[j]["role"].as_str() == Some("tool") {
            j += 1;
        }
        // the results are in their calls' order (nearly always): nothing to move, and nothing to build to find that out
        if i > 0 && messages[i - 1]["role"].as_str() == Some("assistant") && ids[i - 1].1.len() == j - i && ids[i - 1].1.iter().zip(&ids[i..j]).all(|(c, (r, _))| c == r) {
            i = j;
            continue;
        }
        let calls: Vec<Value> = if i > 0 && messages[i - 1]["role"].as_str() == Some("assistant") { ids[i - 1].1.clone() } else { Vec::new() };
        let results: Vec<Value> = ids[i..j].iter().map(|(c, _)| c.clone()).collect();
        let good = |v: &Value| v.as_str().is_some_and(|s| !s.is_empty());
        if calls.len() == results.len() && calls.iter().chain(results.iter()).all(good) {
            let cs: HashSet<&str> = calls.iter().filter_map(Value::as_str).collect();
            let rs: HashSet<&str> = results.iter().filter_map(Value::as_str).collect();
            if cs.len() == calls.len() && rs.len() == results.len() && cs == rs {
                let rank = |id: &Value| calls.iter().position(|c| c == id).unwrap();
                // nearly always in the calls' order already: nothing to do then (the results are most of a tool chat's text)
                if !results.iter().map(rank).is_sorted() {
                    let mut run: Vec<(Value, (Value, Vec<Value>))> = (i..j).map(|k| (messages[k].take(), std::mem::take(&mut ids[k]))).collect();
                    run.sort_by_key(|(_, (id, _))| rank(id));
                    for (k, (m, d)) in (i..j).zip(run) {
                        messages[k] = m;
                        ids[k] = d;
                    }
                }
            }
        }
        i = j;
    }
}

// ------------------------------------------------------------------------------------------------------------------ tools

const TOOL_ORDERS_MAX: usize = 64;
static TOOL_ORDERS: std::sync::Mutex<Vec<(Vec<String>, Vec<String>)>> = std::sync::Mutex::new(Vec::new()); // (sorted names, first order), oldest first

/// `_stable_tool_order`: the same set of tools comes back in the order it was first seen (a client's MCP servers register in varying
/// order; the template renders the tools before the system prompt, so a swap would move the shared prefix back and cost a full re-read).
pub(crate) fn stable_tool_order(tools: Vec<Value>, name_of: impl Fn(&Value) -> String) -> Vec<Value> {
    if tools.len() < 2 {
        return tools;
    }
    let names: Vec<String> = tools.iter().map(&name_of).collect();
    let mut key = names.clone();
    key.sort();
    if key.windows(2).any(|w| w[0] == w[1]) {
        return tools;
    }
    let mut orders = TOOL_ORDERS.lock().unwrap();
    match orders.iter().position(|(k, _)| *k == key) {
        None => {
            orders.push((key, names));
            if orders.len() > TOOL_ORDERS_MAX {
                orders.remove(0);
            }
            tools
        }
        Some(i) => {
            let entry = orders.remove(i);
            let pos = |n: &str| entry.1.iter().position(|x| x == n).unwrap_or(usize::MAX);
            let mut sorted = tools;
            sorted.sort_by_key(|t| pos(&name_of(t)));
            orders.push(entry);
            sorted
        }
    }
}

/// `_tool_list` + the unwrapping of `openai_to_messages`: the request's tools as the template gets them (function bodies), in their stable order.
pub fn tools_of(req: &Value) -> R<Vec<Value>> {
    let shape = "{\"type\": \"function\", \"function\": {\"name\": ..., \"parameters\": {...}}}";
    let value = req.get("tools");
    if !truthy(value) {
        return Ok(Vec::new());
    }
    let list = object_list(value.cloned(), "tools").map_err(|_| format!("tools must be a list of tool objects, each {shape}"))?;
    let mut tools = Vec::new();
    for (i, t) in list.into_iter().enumerate() {
        let function = if t.get("type").and_then(Value::as_str) == Some("function") { t.get("function").cloned().unwrap_or(Value::Object(t.clone())) } else { Value::Object(t.clone()) };
        let Some(f) = function.as_object().filter(|f| f.get("name").and_then(Value::as_str).is_some_and(|n| !n.is_empty())) else {
            return Err(format!("tools[{i}] has no name: each tool must be {shape}"));
        };
        if let Some(schema) = f.get("parameters") {
            if !schema.is_null() && !schema.is_object() {
                return Err(format!("tools[{i}] ({}): \"parameters\" must be an object (the JSON schema of its parameters), not {}", f["name"].as_str().unwrap_or(""), py_type(schema)));
            }
        }
        tools.push(function);
    }
    Ok(stable_tool_order(tools, |t| t["name"].as_str().unwrap_or("").to_string()))
}

// ------------------------------------------------------------------------------------------------------ canonical JSON

/// Python's `json.dumps(v, ensure_ascii=False, sort_keys=sort)` with the default separators.
pub fn dumps(v: &Value, sort: bool) -> String {
    let mut out = String::new();
    write_json(v, sort, &mut out);
    out
}

const NEEDS_ESCAPE: [bool; 256] = {
    let mut t = [false; 256];
    let mut i = 0;
    while i < 0x20 {
        t[i] = true;
        i += 1;
    }
    t[b'"' as usize] = true;
    t[b'\\' as usize] = true;
    t
};

fn write_str(s: &str, out: &mut String) {
    out.push('"');
    let bytes = s.as_bytes();
    let mut run = 0;
    for (i, &b) in bytes.iter().enumerate() {
        if !NEEDS_ESCAPE[b as usize] {
            continue;
        }
        let esc: Option<&str> = match b {
            b'"' => Some("\\\""),
            b'\\' => Some("\\\\"),
            b'\n' => Some("\\n"),
            b'\r' => Some("\\r"),
            b'\t' => Some("\\t"),
            8 => Some("\\b"),
            12 => Some("\\f"),
            0..=0x1f => None,
            _ => continue,
        };
        out.push_str(&s[run..i]);
        match esc {
            Some(e) => out.push_str(e),
            None => out.push_str(&format!("\\u{:04x}", b)),
        }
        run = i + 1;
    }
    out.push_str(&s[run..]);
    out.push('"');
}

/// Python's `repr(float)`.
pub fn py_float(f: f64) -> String {
    if f == 0.0 {
        return if f.is_sign_negative() { "-0.0".into() } else { "0.0".into() };
    }
    let sci = format!("{:e}", f); // shortest round-trip digits: "1.2345e-5"
    let (mant, exp) = sci.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let neg = mant.starts_with('-');
    let digits: String = mant.chars().filter(char::is_ascii_digit).collect();
    let sign = if neg { "-" } else { "" };
    if (-4..16).contains(&exp) {
        let body = if exp >= 0 {
            let e = exp as usize;
            if digits.len() <= e + 1 {
                format!("{}{}.0", digits, "0".repeat(e + 1 - digits.len()))
            } else {
                format!("{}.{}", &digits[..e + 1], &digits[e + 1..])
            }
        } else {
            format!("0.{}{}", "0".repeat((-exp - 1) as usize), digits)
        };
        format!("{sign}{body}")
    } else {
        let m = if digits.len() == 1 { digits.clone() } else { format!("{}.{}", &digits[..1], &digits[1..]) };
        format!("{sign}{m}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs())
    }
}

fn write_json(v: &Value, sort: bool, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => match (n.as_i64(), n.as_u64()) {
            (Some(i), _) => out.push_str(&i.to_string()),
            (_, Some(u)) => out.push_str(&u.to_string()),
            _ => out.push_str(&py_float(n.as_f64().unwrap())),
        },
        Value::String(s) => write_str(s, out),
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_json(x, sort, out);
            }
            out.push(']');
        }
        Value::Object(o) => {
            out.push('{');
            let mut keys: Vec<&String> = o.keys().collect();
            if sort {
                keys.sort();
            }
            for (i, k) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_str(k, out);
                out.push_str(": ");
                write_json(&o[k], sort, out);
            }
            out.push('}');
        }
    }
}

/// `seamless._canon` of a normalised message: `{"content", ["name"], "role", ["tool_call_id"], ["tool_calls"]}` in sorted key order.
pub fn canon(m: &Value) -> String {
    let mut out = String::with_capacity(64 + m.get("content").and_then(Value::as_str).map_or(256, str::len));
    out.push_str("{\"content\": ");
    write_json(m.get("content").unwrap_or(&Value::Null), true, &mut out);
    if truthy(m.get("name")) {
        out.push_str(", \"name\": ");
        write_json(&m["name"], true, &mut out);
    }
    out.push_str(", \"role\": ");
    write_json(m.get("role").unwrap_or(&Value::Null), true, &mut out);
    for k in ["tool_call_id", "tool_calls"] {
        if truthy(m.get(k)) {
            out.push_str(", \"");
            out.push_str(k);
            out.push_str("\": ");
            write_json(&m[k], true, &mut out);
        }
    }
    out.push('}');
    out
}

// ------------------------------------------------------------------------------------------------------------ SHA-256
// Portable code: no CPU extension is used (the SHA-NI path of common crates is runtime-dispatched code above SSE4.2).

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74,
    0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d,
    0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e,
    0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5,
    0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

pub struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    len: usize,
    total: u64,
}

impl Sha256 {
    pub fn new() -> Self {
        Sha256 { h: [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19], buf: [0; 64], len: 0, total: 0 }
    }
    fn block(h: &mut [u32; 8], b: &[u8]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b_, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        macro_rules! round {
            ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $i:expr) => {
                let t1 = $h
                    .wrapping_add($e.rotate_right(6) ^ $e.rotate_right(11) ^ $e.rotate_right(25))
                    .wrapping_add(($e & $f) ^ (!$e & $g))
                    .wrapping_add(K[$i])
                    .wrapping_add(w[$i]);
                let t2 = ($a.rotate_right(2) ^ $a.rotate_right(13) ^ $a.rotate_right(22)).wrapping_add(($a & $b) ^ ($a & $c) ^ ($b & $c));
                $d = $d.wrapping_add(t1);
                $h = t1.wrapping_add(t2);
            };
        }
        let mut i = 0;
        while i < 64 {
            round!(a, b_, c, d, e, f, g, hh, i);
            round!(hh, a, b_, c, d, e, f, g, i + 1);
            round!(g, hh, a, b_, c, d, e, f, i + 2);
            round!(f, g, hh, a, b_, c, d, e, i + 3);
            round!(e, f, g, hh, a, b_, c, d, i + 4);
            round!(d, e, f, g, hh, a, b_, c, i + 5);
            round!(c, d, e, f, g, hh, a, b_, i + 6);
            round!(b_, c, d, e, f, g, hh, a, i + 7);
            i += 8;
        }
        for (x, y) in h.iter_mut().zip([a, b_, c, d, e, f, g, hh]) {
            *x = x.wrapping_add(y);
        }
    }
    pub fn update(&mut self, mut data: &[u8]) {
        self.total += data.len() as u64;
        if self.len > 0 {
            let take = (64 - self.len).min(data.len());
            self.buf[self.len..self.len + take].copy_from_slice(&data[..take]);
            self.len += take;
            data = &data[take..];
            if self.len == 64 {
                let b = self.buf;
                Self::block(&mut self.h, &b);
                self.len = 0;
            }
        }
        while data.len() >= 64 {
            Self::block(&mut self.h, &data[..64]);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.len = data.len();
        }
    }
    pub fn finish(mut self) -> [u8; 32] {
        let bits = self.total * 8;
        let mut pad = vec![0x80u8];
        while (self.len + pad.len()) % 64 != 56 {
            pad.push(0);
        }
        pad.extend_from_slice(&bits.to_be_bytes());
        let total = self.total;
        self.update(&pad);
        self.total = total;
        let mut out = [0u8; 32];
        for (i, x) in self.h.iter().enumerate() {
            out[4 * i..4 * i + 4].copy_from_slice(&x.to_be_bytes());
        }
        out
    }
}

pub fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// `seamless._chain` without the cache: the hex chain of the canonical messages, starting from the digest `h0`.
pub fn chain(messages: &[Value], h0: &[u8]) -> Vec<String> {
    let mut h: Vec<u8> = h0.to_vec();
    messages
        .iter()
        .map(|m| {
            let mut s = Sha256::new();
            s.update(&h);
            s.update(canon(m).as_bytes());
            h = s.finish().to_vec();
            hex(&h)
        })
        .collect()
}

/// The hash chain of the last few conversations, so that a request which continues one only hashes what is new (`seamless._chain`,
/// T069): the entry keeps the normalised messages it hashed and their chain; the common start of a new list and a kept one is taken over.
/// Give up a history. When this was its last holder and it is long, it is freed on a thread of its own: freeing tens of megabytes in small pieces takes
/// tens of milliseconds, which a request should not wait for.
pub fn let_go(messages: std::sync::Arc<Vec<Value>>) {
    if let Some(list) = std::sync::Arc::into_inner(messages).filter(|list| list.len() >= PARALLEL_FROM) {
        std::thread::spawn(move || drop(list));
    }
}

/// How many messages at the start of the two lists are equal. A long history is compared on several threads (each finds the first difference in its part).
fn common_prefix(a: &[Value], b: &[Value]) -> usize {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let first = |a: &[Value], b: &[Value]| a.iter().zip(b).take_while(|(x, y)| x == y).count();
    // another conversation differs early: found without threads
    let head = n.min(64);
    let same = first(&a[..head], &b[..head]);
    if same < head || n < PARALLEL_FROM {
        return same + if same == head { first(&a[head..], &b[head..]) } else { 0 };
    }
    let workers = std::thread::available_parallelism().map_or(1, |p| p.get()).min(8);
    let chunk = n.div_ceil(workers);
    std::thread::scope(|scope| {
        let parts: Vec<_> = a.chunks(chunk).zip(b.chunks(chunk)).map(|(x, y)| (x.len(), scope.spawn(move || first(x, y)))).collect();
        let mut total = 0;
        for (len, part) in parts {
            let same = part.join().expect("a comparing worker panicked");
            total += same;
            if same < len {
                break;
            }
        }
        total
    })
}

pub struct ChainCache {
    keep: usize,
    entries: std::sync::Mutex<Vec<Entry>>,
}

struct Entry {
    h0: Vec<u8>,
    messages: std::sync::Arc<Vec<Value>>,
    hs: std::sync::Arc<Vec<String>>,
}

impl ChainCache {
    pub fn new(keep: usize) -> Self {
        ChainCache { keep, entries: std::sync::Mutex::new(Vec::new()) }
    }

    /// The chain of `messages` from the digest `h0`; `taken` is how many hashes came from the cache. The list is shared, not copied.
    pub fn chain(&self, messages: &std::sync::Arc<Vec<Value>>, h0: &[u8]) -> (Vec<String>, usize) {
        if self.keep == 0 || messages.len() < 16 {
            return (chain(messages, h0), 0);
        }
        let (mut out, taken, best) = {
            let entries = self.entries.lock().unwrap();
            let mut best: Option<(usize, usize)> = None; // (entry index, messages in common)
            for (k, e) in entries.iter().enumerate() {
                if e.h0 != h0 {
                    continue;
                }
                let common = if std::sync::Arc::ptr_eq(&e.messages, messages) {
                    messages.len()
                } else {
                    common_prefix(&e.messages, messages)
                };
                if common > best.map_or(0, |b| b.1) {
                    best = Some((k, common));
                }
            }
            match best {
                Some((k, n)) => (entries[k].hs[..n].to_vec(), n, Some((k, n))),
                None => (Vec::new(), 0, None),
            }
        };
        let start: Vec<u8> = match out.last() {
            Some(h) => (0..h.len() / 2).map(|i| u8::from_str_radix(&h[2 * i..2 * i + 2], 16).unwrap()).collect(),
            None => h0.to_vec(),
        };
        out.extend(chain(&messages[taken..], &start));
        let entry = Entry { h0: h0.to_vec(), messages: messages.clone(), hs: std::sync::Arc::new(out.clone()) };
        let mut entries = self.entries.lock().unwrap();
        // a continuation of a kept conversation replaces it (it shares at least half of it); another conversation takes a place of its own
        if let Some((k, n)) = best {
            if let Some(e) = entries.get(k) {
                if n * 2 >= e.messages.len() && std::sync::Arc::ptr_eq(&e.messages, &entries[k].messages) {
                    let_go(entries.remove(k).messages);
                }
            }
        }
        entries.insert(0, entry);
        while entries.len() > self.keep {
            entries.pop().map(|e| let_go(e.messages));
        }
        (out, taken)
    }
}

// ---------------------------------------------------------------------------------------------------- tools the conversation called

fn result_text(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .map(|p| match p {
                Value::Object(o) => o.get("text").and_then(Value::as_str).unwrap_or("").to_string(),
                other => other.to_string().trim_matches('"').to_string(),
            })
            .collect::<Vec<_>>()
            .join(" "),
        _ => String::new(),
    }
}

fn refusal(text: &str) -> bool {
    static R: std::sync::OnceLock<crate::mini_re::Re> = std::sync::OnceLock::new();
    R.get_or_init(|| {
        crate::mini_re::Re::new(
            r"NoSuchTool|rejected before execution|unavailable tool|unknown tool|no such tool|tool '?[\w.:-]+'? (?:does not exist|is not available|not found)",
            "I",
        )
    })
    .search(text, 0)
    .is_some()
}

/// The type of a JSON value as Python names it in an error text.
pub fn py_type(v: &Value) -> &'static str {
    match v {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(n) if n.is_f64() => "float",
        Value::Number(_) => "int",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

/// `_history_call_names`, less the names in `declared`: the tools the conversation's own assistant turns called and the request does not list, in order. A name
/// every call of which the client refused (its result says the tool does not exist) is left out (#6120). It reads the request as the client sent it, on any
/// of the three routes: `messages` (Chat Completions, Anthropic) and `input` (Responses). Nearly always every call is declared, and the results are not read.
pub fn undeclared_calls<'a>(messages: impl Iterator<Item = &'a Map<String, Value>> + Clone, input: &'a [Value], declared: &HashSet<String>) -> Vec<String> {
    let is = |v: &Value, kinds: &[&str]| v.get("type").and_then(Value::as_str).is_some_and(|k| kinds.contains(&k));
    let blocks = |m: &'a Map<String, Value>| m.get("content").and_then(Value::as_array).into_iter().flatten();
    let mut calls: Vec<(String, Option<&'a Value>)> = Vec::new();
    let mut add = |name: Option<String>, id: Option<&'a Value>| {
        if let Some(name) = name.filter(|n| !n.is_empty() && !declared.contains(n)) {
            calls.push((name, id.filter(|i| !i.is_null())));
        }
    };
    let string = |v: Option<&Value>| v.and_then(Value::as_str).map(String::from);
    for m in messages.clone().filter(|m| m.get("role").is_some_and(|r| r == "assistant")) {
        for call in m.get("tool_calls").and_then(Value::as_array).into_iter().flatten() {
            add(string(call.pointer("/function/name")), call.get("id"));
        }
        for block in blocks(m).filter(|b| is(b, &["tool_use"])) {
            add(string(block.get("name")), block.get("id"));
        }
    }
    for item in input.iter().filter(|i| is(i, &["function_call", "custom_tool_call"])) {
        let space = item.get("namespace").and_then(Value::as_str).filter(|n| !n.is_empty());
        add(string(item.get("name")).map(|n| space.map_or(n.clone(), |s| format!("{s}.{n}"))), item.get("call_id"));
    }
    if calls.is_empty() {
        return Vec::new();
    }
    // the last result of each of these calls
    let wanted: HashSet<&str> = calls.iter().filter_map(|c| c.1?.as_str()).collect();
    let mut results: HashMap<&str, &Value> = HashMap::new();
    let mut result = |id: Option<&'a Value>, content: Option<&'a Value>| {
        if let Some(id) = id.and_then(Value::as_str).filter(|i| wanted.contains(i)) {
            results.insert(id, content.unwrap_or(&Value::Null));
        }
    };
    for m in messages {
        if m.get("role").is_some_and(|r| r == "tool") {
            result(m.get("tool_call_id"), m.get("content"));
        }
        for block in blocks(m).filter(|b| is(b, &["tool_result"])) {
            result(block.get("tool_use_id"), block.get("content"));
        }
    }
    for item in input.iter().filter(|i| is(i, &["function_call_output", "custom_tool_call_output"])) {
        result(item.get("call_id"), item.get("output"));
    }
    let mut names: Vec<String> = Vec::new();
    for (name, id) in &calls {
        let refused = || id.and_then(Value::as_str).and_then(|i| results.get(i)).is_some_and(|c| refusal(&result_text(c)));
        if !names.contains(name) && !refused() {
            names.push(name.clone());
        }
    }
    // the order is the first call's, also when that one was refused
    let first = |n: &String| calls.iter().position(|c| c.0 == *n);
    names.sort_by_key(first);
    names
}

/// `with_history_tools`: a tool the conversation called earlier counts as declared even when this turn's `tools` no longer lists it
/// (nothing is added when the request declared no tools at all). The tools are flat (`name`, `parameters`).
pub fn with_history_tools(mut tools: Vec<Value>, names: &[String]) -> Vec<Value> {
    if tools.is_empty() {
        return tools;
    }
    let mut have: HashSet<String> = tools.iter().filter_map(|t| t.get("name").and_then(Value::as_str).map(String::from)).collect();
    for name in names {
        if !name.is_empty() && have.insert(name.clone()) {
            tools.push(serde_json::json!({"name": name, "parameters": {"type": "object", "properties": {}}}));
        }
    }
    tools
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// the threaded normalisation gives the same messages, in the same order, and the same first error, as the plain loop
    #[test]
    fn threaded_normalise_equals_the_loop() {
        let mut messages = vec![json!({"role": "system", "content": "be brief"})];
        for i in 0..900 {
            messages.push(match i % 6 {
                0 => json!({"role": "user", "content": format!("question {i} \u{e9}\u{4f60}")}),
                1 => json!({"role": "assistant", "content": null, "tool_calls": [{"id": format!("c{i}"), "type": "function", "function": {"name": "sh", "arguments": "{\"cmd\": \"ls\"}"}}]}),
                2 => json!({"role": "tool", "tool_call_id": format!("c{}", i - 1), "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}),
                3 => json!({"role": "developer", "content": "late rule"}),
                4 => json!({"role": "user", "content": [{"type": "text", "text": "look"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}),
                _ => json!({"role": "assistant", "content": [{"type": "refusal", "refusal": "no"}], "reasoning_content": "thought"}),
            });
        }
        let request = json!({"model": "x", "messages": messages, "tools": [{"type": "function", "function": {"name": "sh", "parameters": {"properties": {"cmd": {"type": "string"}}}}}]});
        let plain = normalize_on(request.get("messages").cloned(), request.get("tools"), Some(1)).unwrap();
        assert_eq!(plain.len(), 901);
        for workers in [2, 3, 8, 64] {
            assert_eq!(normalize_on(request.get("messages").cloned(), request.get("tools"), Some(workers)).unwrap(), plain, "{workers} workers");
        }
        // errors: the first message in order that is refused, whichever thread meets it first
        let mut bad = request.clone();
        bad["messages"][700]["content"] = json!({"not": "parts"});
        bad["messages"][100]["content"] = json!(5);
        let one = normalize_on(bad.get("messages").cloned(), bad.get("tools"), Some(1)).unwrap_err();
        assert!(one.contains("messages[100]"), "{one}");
        for workers in [2, 8] {
            assert_eq!(normalize_on(bad.get("messages").cloned(), bad.get("tools"), Some(workers)).unwrap_err(), one);
        }
    }

    #[test]
    fn sha256_known_answers() {
        let sha = |s: &[u8]| {
            let mut h = Sha256::new();
            h.update(s);
            hex(&h.finish())
        };
        assert_eq!(sha(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(sha(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(sha(&[b'a'; 1000]), "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3");
    }

    #[test]
    fn history_tools_rule() {
        let m: Vec<Value> = serde_json::from_str(r#"[
          {"role":"user","content":"go"},
          {"role":"assistant","content":null,"tool_calls":[{"id":"a","function":{"name":"edit"}},{"id":"b","function":{"name":"read"}},{"id":"c","function":{"name":"gone"}}]},
          {"role":"tool","tool_call_id":"a","content":"ok"},
          {"role":"tool","tool_call_id":"b","content":[{"type":"text","text":"fine"}]},
          {"role":"tool","tool_call_id":"c","content":"AI_NoSuchToolError: Model tried to call unavailable tool 'gone'"}]"#).unwrap();
        let names = |declared: &[&str]| undeclared_calls(m.iter().filter_map(Value::as_object), &[], &declared.iter().map(|n| n.to_string()).collect());
        assert_eq!(names(&[]), vec!["edit".to_string(), "read".to_string()]);
        assert_eq!(names(&["read"]), vec!["edit".to_string()]);
        let tools = vec![serde_json::json!({"name":"read","parameters":{}})];
        let out = with_history_tools(tools, &names(&["read"]));
        assert_eq!(out.len(), 2);
        assert_eq!(out[1]["name"], "edit");
        assert_eq!(with_history_tools(Vec::new(), &["x".to_string()]).len(), 0);
    }

    #[test]
    fn the_environment_block_moves_to_the_first_user_message() {
        let m = |system: &str, user: Value| vec![json!({"role": "system", "content": system}), json!({"role": "assistant", "content": "x"}), json!({"role": "user", "content": user})];
        let moved = |system: &str, user: Value| {
            let mut all = m(system, user);
            move_environment(&mut all);
            (all[0]["content"].clone(), all[2]["content"].clone())
        };
        let said = "Hi.\nHere is the environment you are running in:\n<env>\n  dir: /a\n</env>\nRest";
        assert_eq!(moved(said, json!("go")), (json!("Hi.\nRest"), json!("Here is the environment you are running in:\n<env>\n  dir: /a\n</env>\n\ngo")));
        assert_eq!(moved("<env>\na\n</env>", json!([])), (json!(""), json!([{"type": "text", "text": "<env>\na\n</env>\n\n"}])));
        assert_eq!(moved("no block", json!("go")), (json!("no block"), json!("go")));
    }

    #[test]
    fn python_float_repr() {
        for (f, s) in [(1.0, "1.0"), (2.5, "2.5"), (0.0001, "0.0001"), (0.00001, "1e-05"), (1e16, "1e+16"), (123456789012345680.0, "1.2345678901234568e+17"),
                       (1e15, "1000000000000000.0"), (-3.14, "-3.14"), (1.5e-7, "1.5e-07"), (100.0, "100.0")] {
            assert_eq!(py_float(f), s, "{f}");
        }
    }

    #[test]
    fn canon_sorts_and_escapes_like_python() {
        let m = json!({"role": "user", "content": "a\"b\\c\n\u{1}é😀"});
        assert_eq!(canon(&m), "{\"content\": \"a\\\"b\\\\c\\n\\u0001é😀\", \"role\": \"user\"}");
    }

    #[test]
    fn cut_arguments_keeps_complete_members() {
        let c = cut_arguments("{\"a\": 1, \"b\": \"hel").unwrap();
        assert_eq!(Value::Object(c), json!({"a": 1, "b": "hel"}));
        assert!(cut_arguments("{cut").is_none());
        assert_eq!(Value::Object(cut_arguments("{\"pa").unwrap()), json!({}));
    }

    #[test]
    fn common_prefix_equals_the_plain_count() {
        let base: Vec<Value> = (0..3000).map(|i| json!({"role": "user", "content": format!("m{i}")})).collect();
        let plain = |a: &[Value], b: &[Value]| a.iter().zip(b).take_while(|(x, y)| x == y).count();
        for at in [0, 1, 63, 64, 65, 374, 375, 376, 1500, 2998, 2999] {
            let mut other = base.clone();
            other[at]["content"] = json!("changed");
            assert_eq!(common_prefix(&base, &other), at);
            other[2999]["content"] = json!("changed too"); // the first difference counts
            assert_eq!(common_prefix(&base, &other), at);
        }
        for n in [0, 1, 64, 100, 255, 256, 257, 2999, 3000] {
            assert_eq!(common_prefix(&base, &base[..n]), plain(&base, &base[..n]));
            assert_eq!(common_prefix(&base[..n], &base), n);
        }
    }

    #[test]
    fn tool_results_go_in_their_calls_order() {
        let call = |id: &str| json!({"id": id, "function": {"name": "f", "arguments": "{}"}});
        let result = |id: &str| json!({"role": "tool", "tool_call_id": id, "content": format!("result {id}")});
        let texts = |results: &[&str]| {
            let mut m = vec![json!({"role": "user", "content": "go"}), json!({"role": "assistant", "content": null, "tool_calls": [call("a"), call("b"), call("c")]})];
            m.extend(results.iter().map(|r| result(r)));
            m.push(json!({"role": "user", "content": "next"}));
            let out = normalize(&json!({"messages": m})).unwrap();
            assert_eq!(out.last().unwrap()["content"], "next");
            out[2..out.len() - 1].iter().map(|m| m["content"].as_str().unwrap()[7..].to_string()).collect::<Vec<_>>()
        };
        assert_eq!(texts(&["a", "b", "c"]), ["a", "b", "c"]);
        assert_eq!(texts(&["c", "a", "b"]), ["a", "b", "c"]);
        assert_eq!(texts(&["c", "a"]), ["c", "a"]); // one is missing: left as sent
        assert_eq!(texts(&["b", "a", "a"]), ["b", "a", "a"]); // not the calls' ids: left as sent
        assert_eq!(texts(&["b", "a", "x"]), ["b", "a", "x"]);
    }

    #[test]
    fn chain_cache_gives_the_plain_chain_and_only_hashes_what_is_new() {
        let msgs: Vec<Value> = (0..40).map(|i| json!({"role": if i % 2 == 0 {"user"} else {"assistant"}, "content": format!("m{i}")})).collect();
        let cache = ChainCache::new(3);
        let arc = |v: &[Value]| std::sync::Arc::new(v.to_vec());
        let (first, t0) = cache.chain(&arc(&msgs[..30]), b"");
        assert_eq!((first.clone(), t0), (chain(&msgs[..30], b""), 0));
        let (next, t1) = cache.chain(&arc(&msgs), b"");
        assert_eq!(next, chain(&msgs, b""));
        assert_eq!(t1, 30);
        let (same, t2) = cache.chain(&arc(&msgs), b"");
        assert_eq!((same, t2), (next.clone(), 40));
        let mut edited = msgs.clone();
        edited[10]["content"] = json!("changed");
        let (e, t3) = cache.chain(&arc(&edited), b"");
        assert_eq!(e, chain(&edited, b""));
        assert_eq!(t3, 10);
        assert_ne!(e[39], next[39]);
        let (other, t4) = cache.chain(&arc(&msgs), &[7u8; 32]); // another start digest never shares
        assert_eq!((other, t4), (chain(&msgs, &[7u8; 32]), 0));
    }
}
