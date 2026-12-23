// OpenAI's Responses API (`POST /v1/responses`), stateless, on the chat path: the port of serve/responses.py and of `_responses` (serve/server.py).
// The input items become the chat path's normalised messages; the reply's deltas become output items and typed events. Not here: the two Codex options that
// are off unless a config turns them on (`codex_thread_titles`, `codex_compaction_cache`); `runconfig` refuses a config that does.
use super::*;
use crate::normalize::{cut_arguments, declared_parameters, dumps, parts_of, truthy as set, undeclared_calls};

type Object = Map<String, Value>;
pub type Fail = Box<Failure>;

const ENCRYPTED_PREFIX: &str = "strata.r1:"; // our own reasoning replay strings
const TOOL_SEARCH: &str = "tool_search"; // the template name of a client-side tool_search (it has none)
const UNREADABLE: &str = "[this part was encrypted by another server and cannot be read here]";

/// An error in the Responses format: `{"error": {"message", "type", "param", "code"}}`.
pub struct Failure {
    status: StatusCode,
    message: String,
    param: Option<String>,
    code: Option<&'static str>,
}

fn fail(message: impl Into<String>, param: impl Into<String>) -> Fail {
    Box::new(Failure { status: StatusCode::BAD_REQUEST, message: message.into(), param: Some(param.into()), code: None })
}

fn unsupported(message: impl Into<String>, param: impl Into<String>) -> Fail {
    Box::new(Failure { code: Some("unsupported_parameter"), ..*fail(message, param) })
}

/// An error of the shared path, as `_responses_prepare` and `_responses` name it.
impl From<ApiError> for Fail {
    fn from(error: ApiError) -> Fail {
        let other_model = error.is_other_model();
        let message = error.1.into_owned();
        let (param, code) = match error.0.as_u16() {
            400 if message.starts_with("request exceeds the context window") => (Some("input".into()), Some("context_length_exceeded")),
            400 if message.starts_with("reasoning_budget_tokens") => (Some("reasoning_budget_tokens".into()), None),
            400 if message.starts_with("stop") => (Some("stop".into()), None),
            400 if message.starts_with("unknown reasoning effort") => (Some("reasoning.effort".into()), None),
            // its message starts with the field's name
            400 => (message.split_once(':').map(|(field, _)| field).filter(|f| !f.contains(' ')).map(String::from), None),
            404 if other_model => (None, Some("model_not_found")),
            409 => (None, Some("model_busy")),
            429 => (None, if message == crate::QUEUE_FULL { Some("admission_full") } else { Some("queue_wait_timeout") }),
            500.. => (None, Some("server_error")),
            _ => (None, None),
        };
        Box::new(Failure { status: error.0, message, param, code })
    }
}

impl Failure {
    pub fn response(self) -> HttpResponse {
        let kind = if self.status.is_server_error() || [StatusCode::CONFLICT, StatusCode::TOO_MANY_REQUESTS].contains(&self.status) { "server_error" } else { "invalid_request_error" };
        json_response(self.status, json!({"error": {"message": self.message, "type": kind, "param": self.param, "code": self.code}}))
    }
}

pub fn plain(status: StatusCode, message: &str, code: Option<&'static str>) -> HttpResponse {
    Failure { status, message: message.into(), param: None, code }.response()
}

// ------------------------------------------------------------------------------------------------------------ request -> chat

fn str_of(v: Option<&mut Value>) -> String {
    match v.map(Value::take) {
        Some(Value::String(s)) => s,
        _ => String::new(),
    }
}

/// A message's (or a tool output's) content in the template's form: a string, or text and image parts.
fn content(value: Value, param: &str) -> Result<Value, Fail> {
    let parts = match value {
        Value::Null => return Ok("".into()),
        Value::String(_) => return Ok(value),
        Value::Array(parts) => parts,
        _ => return Err(fail("expected a string or an array of content parts", param)),
    };
    let text = |t: String| json!({"type": "text", "text": t});
    let mut out = Vec::with_capacity(parts.len());
    for (j, mut part) in parts.into_iter().enumerate() {
        if part.is_string() {
            out.push(json!({"type": "text", "text": part}));
            continue;
        }
        if !part.is_object() {
            return Err(fail("expected a content part object", format!("{param}[{j}]")));
        }
        out.push(match part["type"].as_str() {
            Some("input_text" | "output_text" | "text" | "summary_text" | "reasoning_text") => text(str_of(part.get_mut("text"))),
            Some("refusal") => text(str_of(part.get_mut("refusal"))),
            Some("input_image" | "image_url") => {
                if !set(part.get("image_url")) {
                    return Err(unsupported("only images given as image_url (a data: or http(s) URL) are supported; this server keeps no files", format!("{param}[{j}]")));
                }
                json!({"type": "input_image", "image_url": part["image_url"].take()})
            }
            _ => {
                return Err(unsupported(format!("content parts of type {} are not supported (text and images are)", py_repr(&part["type"])), format!("{param}[{j}].type")));
            }
        });
    }
    Ok(parts_of(Value::Array(out)))
}

/// The text one of our own sealed strings holds (`strata.r1:` + base64 of `{"text": ...}`).
fn unseal(sealed: &str) -> Option<String> {
    let bytes = crate::vision::b64decode(sealed).ok()?;
    match serde_json::from_slice::<Value>(&bytes).ok()?.get_mut("text")?.take() {
        Value::String(text) => Some(text),
        _ => None,
    }
}

fn seal(text: &str) -> String {
    const SET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let json = dumps(&json!({"text": text}), false);
    let mut out = String::from(ENCRYPTED_PREFIX);
    for c in json.as_bytes().chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        for k in 0..4 {
            out.push(if k <= c.len() { SET[(n >> (18 - 6 * k)) as usize & 63] as char } else { '=' });
        }
    }
    out
}

/// The thinking a reasoning item carries: its reasoning_text content, else our own encrypted_content.
fn reasoning_text(item: &Value, param: &str) -> Result<String, Fail> {
    let texts: Vec<&str> = item["content"].as_array().into_iter().flatten().filter(|p| p["type"] == "reasoning_text" || p["type"] == "text").map(|p| p["text"].as_str().unwrap_or("")).collect();
    if !texts.is_empty() {
        return Ok(texts.concat());
    }
    match item["encrypted_content"].as_str().and_then(|e| e.strip_prefix(ENCRYPTED_PREFIX)) {
        Some(sealed) => unseal(sealed).ok_or_else(|| {
            Box::new(Failure { code: Some("invalid_encrypted_content"), ..*fail("this reasoning item's encrypted_content is damaged", format!("{param}.encrypted_content")) })
        }),
        None => Ok(String::new()),
    }
}

/// A function_call's arguments (a JSON string) as the mapping the template renders; what is no JSON object is kept as text.
fn arguments(raw: Value, param: &str, declared: Option<&HashSet<String>>) -> Result<Value, Fail> {
    let text = match raw {
        Value::Object(_) => return Ok(raw),
        Value::Null => return Ok(json!({})),
        Value::String(s) if s.trim().is_empty() => return Ok(json!({})),
        Value::String(s) => s,
        _ => return Err(fail("function_call arguments must be a JSON string", format!("{param}.arguments"))),
    };
    Ok(match serde_json::from_str::<Value>(&text) {
        Ok(value @ Value::Object(_)) => value,
        Ok(value) => json!({"arguments": value}),
        Err(_) => match cut_arguments(&text).filter(|_| declared.is_none_or(|d| !d.contains("arguments"))) {
            Some(cut) => Value::Object(cut),
            None => json!({"arguments": text}),
        },
    })
}

fn agent_payload(part: &Value) -> String {
    let Some(enc) = part["encrypted_content"].as_str() else { return UNREADABLE.into() };
    if let Some(sealed) = enc.strip_prefix(ENCRYPTED_PREFIX) {
        return unseal(sealed).unwrap_or_else(|| UNREADABLE.into());
    }
    // another server's ciphertext (a Fernet token): named as unreadable, never passed off as text
    let token = enc.trim().strip_prefix("gAAAAA").map(|t| t.trim_end_matches('='));
    let foreign = token.is_some_and(|t| t.len() >= 60 && enc.trim().len() - t.len() - 6 <= 2 && t.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-'));
    if foreign { UNREADABLE.into() } else { enc.into() }
}

/// An `agent_message` item (Codex multi-agent) as the text of a user message.
fn agent_message(item: &Value, param: &str) -> Result<String, Fail> {
    let mut body = String::new();
    match &item["content"] {
        Value::String(text) => body.push_str(text),
        Value::Array(parts) => {
            for (j, part) in parts.iter().enumerate() {
                if !part.is_object() {
                    return Err(fail("expected a content part object", format!("{param}.content[{j}]")));
                }
                match part["type"].as_str() {
                    Some("input_text" | "output_text" | "text") => body.push_str(part["text"].as_str().unwrap_or("")),
                    Some("encrypted_content") => body.push_str(&agent_payload(part)),
                    _ => {
                        let message = format!("agent_message parts of type {} are not supported (text and encrypted_content are)", py_repr(&part["type"]));
                        return Err(unsupported(message, format!("{param}.content[{j}].type")));
                    }
                }
            }
        }
        _ => {}
    }
    if body.starts_with("Message Type:") {
        return Ok(body);
    }
    let name = |key: &str, other: &'static str| item[key].as_str().filter(|n| !n.is_empty()).unwrap_or(other).to_string();
    Ok(format!("Message from {} to {}:\n{body}", name("author", "another agent"), name("recipient", "this agent")))
}

/// A message being built, with what is dropped before the template sees it.
struct Turn {
    message: Value,
    /// the ids of its calls, in order
    calls: Vec<Value>,
    /// the call a tool result answers
    answers: Value,
    /// a tool search's result (its item's index): declared once the results are in the model's order
    found: Option<usize>,
}

impl Turn {
    fn new(role: &str, content: Value) -> Turn {
        Turn { message: json!({"role": role, "content": content}), calls: Vec::new(), answers: Value::Null, found: None }
    }
}

#[derive(Default)]
struct Turns {
    all: Vec<Turn>,
    /// thinking that waits for the assistant turn it belongs to
    thinking: String,
    /// the assistant message the next call joins
    open: Option<usize>,
    unanswered: HashSet<String>,
    /// agent messages that arrived while calls were unanswered: they follow the results
    held: Vec<Turn>,
}

impl Turns {
    fn flush(&mut self) {
        self.all.append(&mut self.held);
    }
    fn close(&mut self) {
        self.open = None;
        self.thinking.clear();
    }
    fn push(&mut self, turn: Turn) {
        self.close();
        self.all.push(turn);
    }
    fn assistant(&mut self, text: Value) -> usize {
        self.unanswered.clear();
        let mut turn = Turn::new("assistant", text);
        if !self.thinking.is_empty() {
            turn.message["reasoning_content"] = std::mem::take(&mut self.thinking).into();
        }
        self.all.push(turn);
        self.open = Some(self.all.len() - 1);
        self.all.len() - 1
    }
    fn call(&mut self, name: Value, arguments: Value, id: Value) {
        let at = self.open.filter(|_| self.thinking.is_empty()).unwrap_or_else(|| self.assistant("".into()));
        if let Some(id) = id.as_str().filter(|i| !i.is_empty()) {
            self.unanswered.insert(id.into());
        }
        let turn = &mut self.all[at];
        turn.calls.push(id);
        let call = json!({"function": {"name": name, "arguments": arguments}});
        match turn.message.get_mut("tool_calls").and_then(Value::as_array_mut) {
            Some(calls) => calls.push(call),
            None => turn.message["tool_calls"] = json!([call]),
        }
    }
}

/// `instructions` + `input` as the chat template's messages.
fn input_messages(instructions: Option<Value>, items: Option<Value>, tools: Option<&Value>) -> Result<Vec<Value>, Fail> {
    let mut t = Turns::default();
    if let Some(given) = instructions.filter(|i| !i.is_null() && *i != "") {
        t.all.push(Turn::new("system", content(given, "instructions")?));
    }
    let mut items = match items {
        None | Some(Value::Null) => {
            return Err(Box::new(Failure { code: Some("missing_required_parameter"), ..*fail("input is required: a string or an array of input items", "input") }));
        }
        Some(text @ Value::String(_)) => vec![json!({"type": "message", "role": "user", "content": text})],
        Some(Value::Array(items)) => items,
        Some(_) => return Err(fail("input must be a string or an array of input items", "input")),
    };
    const OUTPUTS: [&str; 4] = ["function_call_output", "custom_tool_call_output", "multi_agent_call_output", "tool_search_output"];
    for (i, item) in items.iter_mut().enumerate() {
        let param = format!("input[{i}]");
        if !item.is_object() {
            return Err(fail("expected an input item object", param));
        }
        let named = if set(item.get("type")) { item["type"].clone() } else if item.get("role").is_some() { "message".into() } else { item.get("type").filter(|_| false).cloned().unwrap_or_default() };
        let kind = named.as_str().unwrap_or("");
        if !t.held.is_empty() && !OUTPUTS.contains(&kind) && kind != "agent_message" {
            t.flush(); // the calls' outputs stopped coming
            t.unanswered.clear();
        }
        match kind {
            "message" => {
                let role = match item["role"].as_str() {
                    Some(role @ ("user" | "assistant" | "system" | "developer")) => role.to_string(),
                    _ => return Err(fail(format!("unknown message role {}", py_repr(&item["role"])), format!("{param}.role"))),
                };
                let said = content(item["content"].take(), &format!("{param}.content"))?;
                if role == "assistant" {
                    let text = match said {
                        Value::Array(parts) => parts.iter().filter(|p| p["type"] == "text").filter_map(|p| p["text"].as_str()).collect::<String>().into(),
                        text => text,
                    };
                    t.assistant(text);
                } else {
                    t.push(Turn::new(if role == "user" { "user" } else { "system" }, said));
                }
            }
            "reasoning" => {
                let text = reasoning_text(item, &param)?;
                if !text.is_empty() {
                    if t.open.is_some_and(|at| !t.all[at].calls.is_empty() || set(t.all[at].message.get("content"))) {
                        t.open = None; // thinking starts a new model turn
                    }
                    t.thinking.push_str(&text);
                }
            }
            "function_call" | "custom_tool_call" | "multi_agent_call" => {
                let field = if kind == "multi_agent_call" && item.get("name").is_none() { "action" } else { "name" };
                let Some(name) = item[field].as_str().filter(|n| !n.is_empty()) else { return Err(fail(format!("a {kind} needs a {field}"), format!("{param}.{field}"))) };
                let name = match item["namespace"].as_str().filter(|n| !n.is_empty()) {
                    Some(space) => format!("{space}.{name}"),
                    None => name.to_string(),
                };
                let args = if kind == "custom_tool_call" {
                    json!({"input": str_of(item.get_mut("input"))})
                } else {
                    arguments(item["arguments"].take(), &param, declared_parameters(tools, Some(&name)).as_ref())?
                };
                t.call(name.into(), args, item["call_id"].take());
            }
            "tool_search_call" => {
                let args = arguments(item["arguments"].take(), &param, None)?;
                t.call(TOOL_SEARCH.into(), args, item["call_id"].take());
            }
            _ if OUTPUTS.contains(&kind) => {
                let search = kind == "tool_search_output";
                let result = match item["output"].take() {
                    _ if search => "".into(),
                    out @ Value::Object(_) => dumps(&out, false).into(), // some clients send a JSON result as an object
                    out => content(out, &format!("{param}.output"))?,
                };
                let mut turn = Turn::new("tool", result);
                turn.answers = item["call_id"].take();
                turn.found = search.then_some(i);
                if let Some(id) = turn.answers.as_str() {
                    t.unanswered.remove(id);
                }
                t.push(turn);
                if t.unanswered.is_empty() {
                    t.flush();
                }
            }
            "agent_message" => {
                let turn = Turn::new("user", agent_message(item, &param)?.into());
                t.close();
                if t.unanswered.is_empty() { t.all.push(turn) } else { t.held.push(turn) }
            }
            "additional_tools" => {} // tools the client adds as an input item: see `request_tools`
            "compaction_trigger" => {
                if set(item.get("content")) || item.get("content").is_some_and(|c| c.is_number() || c.is_boolean() || c.is_object()) {
                    let said = content(item["content"].take(), &format!("{param}.content"))?;
                    t.push(Turn::new("user", said));
                } else if let Some(text) = ["prompt", "text"].iter().find_map(|k| item[*k].as_str().filter(|s| !s.is_empty())).filter(|s| !s.trim().is_empty()) {
                    t.push(Turn::new("user", text.into()));
                }
            }
            "item_reference" => {
                return Err(unsupported("item references need stored responses, and this server keeps none: send the items themselves", param));
            }
            _ => return Err(unsupported(format!("input items of type {} are not supported", py_repr(&named)), format!("{param}.type"))),
        }
    }
    t.flush();
    let mut turns = t.all;
    // the template places tool results by position: each run of them goes in the order of the calls of the turn before it
    let mut i = 0;
    while i < turns.len() {
        let j = (i..turns.len()).find(|j| turns[*j].message["role"] != "tool").unwrap_or(turns.len());
        if j == i {
            i += 1;
            continue;
        }
        let order: Vec<Value> = if i > 0 { turns[i - 1].calls.clone() } else { Vec::new() };
        let last = |id: &Value| order.iter().rposition(|c| set(Some(c)) && c == id).unwrap_or(order.len());
        turns[i..j].sort_by_key(|t| last(&t.answers));
        i = j;
    }
    let mut searched = HashSet::new(); // what earlier searches declared, in the order the model reads
    for turn in &mut turns {
        if let Some(at) = turn.found {
            turn.message["content"] = found_declarations(&items[at], &format!("input[{at}]"), &mut searched)?.into();
        }
    }
    let mut messages: Vec<Value> = turns.into_iter().map(|t| t.message).collect();
    // leading system / developer messages (Codex: instructions, then its developer message) become one; later ones become user messages in place
    let lead = messages.iter().take_while(|m| m["role"] == "system" && m["content"].is_string()).count();
    if lead > 1 {
        let one = messages[..lead].iter().filter_map(|m| m["content"].as_str()).collect::<Vec<_>>().join("\n\n");
        messages.splice(..lead, [json!({"role": "system", "content": one})]);
    }
    for m in messages.iter_mut().skip(1).filter(|m| m["role"] == "system") {
        m["role"] = "user".into();
    }
    Ok(messages)
}

// -------------------------------------------------------------------------------------------------------------------- tools

/// What a template name stands for in the request: (namespace, name, kind).
type Names = HashMap<String, (Option<String>, String, String)>;

#[derive(Default)]
struct Declared {
    tools: Vec<Value>,
    names: Names,
    skipped: Vec<String>,
    /// {namespace: description}, where it is said once instead of at each tool
    spaces: Option<Vec<(String, String)>>,
}

impl Declared {
    fn one(&mut self, tool: &Object, param: &str, space: Option<&str>, about: &str) -> Result<(), Fail> {
        let text = |v: Option<&Value>| v.and_then(Value::as_str).unwrap_or("").to_string();
        let kind = tool.get("type").and_then(Value::as_str).unwrap_or("function");
        let name = if kind == TOOL_SEARCH { Some(TOOL_SEARCH) } else { tool.get("name").and_then(Value::as_str).filter(|n| !n.is_empty()) };
        let Some(name) = name else { return Err(fail("a tool needs a name", format!("{param}.name"))) };
        let flat = space.map_or(name.to_string(), |s| format!("{s}.{name}"));
        let mut description = text(tool.get("description"));
        if !about.is_empty() {
            description = if description.is_empty() { about.into() } else { format!("{about}\n\n{description}") };
        }
        let parameters = if kind == "custom" {
            if let Some(f) = tool.get("format").filter(|f| f["type"] == "grammar" && set(f.get("definition"))) {
                description += &format!("\n\nThe input must follow this {} grammar:\n{}", text(f.get("syntax")), text(f.get("definition")));
            }
            json!({"type": "object", "properties": {"input": {"type": "string", "description": "the raw input"}}, "required": ["input"]})
        } else {
            tool.get("parameters").filter(|p| set(Some(p))).cloned().unwrap_or_else(|| json!({"type": "object", "properties": {}}))
        };
        self.tools.push(json!({"name": flat, "description": description, "parameters": parameters}));
        self.names.insert(flat, (space.map(String::from), name.into(), kind.into()));
        Ok(())
    }

    fn all<'a>(&mut self, given: impl Iterator<Item = &'a Value>, prefix: &str) -> Result<(), Fail> {
        for (i, tool) in given.enumerate() {
            let param = format!("{prefix}[{i}]");
            let Some(tool) = tool.as_object() else { return Err(fail("expected a tool object", param)) };
            match tool.get("type").and_then(Value::as_str) {
                Some("function" | "custom") => self.one(tool, &param, None, "")?,
                Some("namespace") => {
                    let space = tool.get("name").and_then(Value::as_str).unwrap_or("");
                    let mut about = tool.get("description").and_then(Value::as_str).unwrap_or("");
                    if let Some(spaces) = &mut self.spaces {
                        if !about.is_empty() && !spaces.iter().any(|s| s.0 == space) {
                            spaces.push((space.into(), about.into()));
                        }
                        about = "";
                    }
                    for (j, member) in tool.get("tools").and_then(Value::as_array).into_iter().flatten().enumerate() {
                        let param = format!("{param}.tools[{j}]");
                        match member.as_object() {
                            Some(m) if m.get("type").is_none_or(|t| t == "function" || t == "custom") => self.one(m, &param, Some(space).filter(|s| !s.is_empty()), about)?,
                            _ => return Err(fail("a namespace holds function tools", param)),
                        }
                    }
                }
                // the client runs this search itself, so the model gets an ordinary function to call; one is enough
                Some(TOOL_SEARCH) if tool.get("execution").is_some_and(|e| e == "client") => {
                    if !self.names.contains_key(TOOL_SEARCH) {
                        self.one(tool, &param, None, "")?;
                    }
                }
                Some(hosted) => self.skipped.push(hosted.into()), // the model cannot run OpenAI's hosted tools
                None => return Err(fail("a tool needs a type", format!("{param}.type"))),
            }
        }
        Ok(())
    }
}

/// The tools a `tool_search_output` item found.
fn found_tools(item: &Value, param: &str) -> Result<Declared, Fail> {
    let mut d = Declared { spaces: Some(Vec::new()), ..Declared::default() };
    d.all(item["tools"].as_array().into_iter().flatten(), &format!("{param}.tools"))?;
    Ok(d)
}

/// A tool search's result as the model reads it: the tools no earlier search declared; one found again is only named.
fn found_declarations(item: &Value, param: &str, searched: &mut HashSet<String>) -> Result<String, Fail> {
    let found = found_tools(item, param)?;
    if found.tools.is_empty() {
        return Ok("No tools matched this search.".into());
    }
    let name = |t: &Value| t["name"].as_str().unwrap_or("").to_string();
    let (again, new): (Vec<Value>, Vec<Value>) = found.tools.into_iter().partition(|t| searched.contains(&name(t)));
    searched.extend(new.iter().map(name));
    let mut parts = Vec::new();
    if !new.is_empty() {
        let mut head = vec!["These functions can be called from now on:".to_string()];
        for (space, about) in found.spaces.unwrap_or_default() {
            if new.iter().any(|t| name(t).starts_with(&format!("{space}."))) && searched.insert(format!("\0{space}")) {
                head.push(format!("{space}: {about}"));
            }
        }
        let lines: Vec<String> = new.iter().map(|t| dumps(t, false)).collect();
        parts.push(format!("{}\n<tools>\n{}\n</tools>", head.join("\n\n"), lines.join("\n")));
    }
    if !again.is_empty() {
        parts.push(format!("Already available: {}", again.iter().map(name).collect::<Vec<_>>().join(", ")));
    }
    Ok(parts.join("\n"))
}

/// What this stateless server cannot do, refused before anything runs.
fn check_request(req: &Object) -> Result<(), Fail> {
    for (field, message) in [
        ("previous_response_id", "this server keeps no responses (stateless): send the whole conversation in input instead of previous_response_id"),
        ("conversation", "this server keeps no conversations (stateless): send the whole conversation in input"),
        ("background", "background responses are not supported: use stream or wait for the answer"),
        ("prompt", "stored prompt templates are not supported: send instructions and input"),
    ] {
        if set(req.get(field)) {
            return Err(unsupported(message, field));
        }
    }
    let whole = |n: &Value| n.is_number() && n.as_f64().is_some_and(|f| f >= -1.0 && f.fract() == 0.0);
    if req.get("max_output_tokens").is_some_and(|n| !n.is_null() && !whole(n)) {
        return Err(fail("max_output_tokens must be a whole number, 1 or more, or -1 or 0 for no cap", "max_output_tokens"));
    }
    if req.get("reasoning").is_some_and(|r| !r.is_null() && !r.is_object()) {
        return Err(fail("reasoning must be an object", "reasoning"));
    }
    Ok(())
}

/// `text.format` as the chat path's response_format.
fn text_format(req: &Object) -> Result<Option<Value>, Fail> {
    let text = match req.get("text") {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::Object(text)) => text,
        Some(_) => return Err(fail("text must be an object", "text.format")),
    };
    let f = match text.get("format") {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::Object(f)) => f,
        Some(_) => return Err(fail("text.format must be an object", "text.format")),
    };
    let mut out = match f.get("type").unwrap_or(&Value::Null) {
        Value::Null => return Ok(None),
        t if t == "text" => return Ok(None),
        t if t == "json_object" => json!({"type": "json_object"}),
        t if t == "json_schema" => {
            let spec: Object = ["name", "schema", "strict", "description"].iter().filter_map(|k| Some((k.to_string(), f.get(*k)?.clone()))).collect();
            json!({"type": "json_schema", "json_schema": spec})
        }
        _ => return Err(fail("text.format.type must be text, json_object or json_schema", "text.format")),
    };
    if f.get("repair_latex_escapes") == Some(&Value::Bool(true)) {
        out["repair_latex_escapes"] = true.into();
    }
    Ok(Some(out))
}

struct Converted {
    request: Request,
    messages: Vec<Value>,
    /// the tools a call can name: the request's, and those its searches found
    callable: Vec<Value>,
    check: Option<structured::Check>,
    assembler: Assembler,
}

fn convert(body: &[u8]) -> Result<Converted, Fail> {
    let raw: Value = crate::jsonsplit::parse(body).map_err(|_| bad("invalid request body"))?;
    let Value::Object(mut req) = raw else { return Err(bad("send a JSON object").into()) };
    check_request(&req)?;
    let echo = echo(&req);
    let input = req.remove("input");
    // read before the input is used up: its own tools, the tools its searches found, and the tools it called
    let empty = Vec::new();
    let items = input.as_ref().and_then(Value::as_array).unwrap_or(&empty);
    let of = |kind: &'static str| items.iter().enumerate().filter(move |(_, i)| i["type"] == kind);
    let given = match req.get("tools").filter(|t| set(Some(t))) {
        None => &empty,
        Some(Value::Array(tools)) => tools,
        Some(_) => return Err(fail("tools must be an array", "tools")),
    };
    let mut declared = Declared::default();
    let tools_read = declared.all(given.iter().chain(of("additional_tools").filter_map(|(_, i)| i["tools"].as_array()).flatten()), "tools");
    let none = req.get("tool_choice").is_some_and(|c| c == "none");
    let mut callable = if none { Vec::new() } else { declared.tools.clone() };
    let mut names = declared.names;
    let mut found_names: Names = HashMap::new();
    if !callable.is_empty() {
        for (i, item) in of("tool_search_output") {
            let Ok(found) = found_tools(item, &format!("input[{i}]")) else { break }; // (an error is told below, by the messages)
            for t in found.tools {
                let name = t["name"].as_str().unwrap_or("").to_string();
                if !found_names.contains_key(&name) && !names.contains_key(&name) {
                    callable.push(t);
                }
            }
            for (name, what) in found.names {
                found_names.entry(name).or_insert(what);
            }
        }
        for (name, what) in found_names {
            names.entry(name).or_insert(what);
        }
    }
    let history = if callable.is_empty() {
        Vec::new()
    } else {
        undeclared_calls(std::iter::empty(), items, &callable.iter().filter_map(|t| t["name"].as_str().map(String::from)).collect())
    };
    let instructions = req.remove("instructions");
    let mut messages = input_messages(instructions, input, req.get("tools"))?;
    tools_read?;
    let encrypted = req.get("include").and_then(Value::as_array).is_some_and(|i| i.iter().any(|x| x == "reasoning.encrypted_content"));
    let format = text_format(&req)?;
    let check = structured::prepare(format.as_ref(), &mut messages, !callable.is_empty()).map_err(|e| fail(e.replace("response_format", "text.format"), "text.format"))?;
    note_hosted(&declared.skipped);

    // the request is also the settings of the chat path (temperature, top_p, seed, stop, ...), without what has another meaning or shape here
    let effort = req.remove("reasoning").map(|mut r| r["effort"].take()).filter(|e| !e.is_null()).or_else(|| default_effort().map(Value::from));
    if req.get("max_output_tokens").is_none_or(Value::is_null) {
        if let Some(shared) = crate::settings::shared_get("max_tokens") {
            req.insert("max_output_tokens".into(), shared);
        }
    }
    let limit = req.remove("max_output_tokens").and_then(|n| n.as_f64()).filter(|n| *n > 0.0).map(|n| n as i64);
    for key in ["chat_template_kwargs", "reasoning_effort", "max_tokens", "max_completion_tokens", "strata_seamless", "strata_base", "response_format", "logprobs", "top_logprobs", "functions", "messages", "text"] {
        req.remove(key);
    }
    if req.get("tool_choice").is_some_and(|c| c.is_object() && no_tools(Some(c))) {
        req.remove("tool_choice"); // only the word "none" hides the tools on this route
    }
    if let Some(n) = limit {
        req.insert("max_tokens".into(), n.into());
    }
    req.insert("reasoning_effort".into(), effort.unwrap_or_default());
    req.insert("tools".into(), if none { Value::Array(Vec::new()) } else { declared.tools.into() });
    let mut request = typed(req)?;
    request.history = history;
    if let Some(message) = request.late.take() {
        return Err(bad(message).into());
    }
    let assembler = Assembler { names, encrypted, json_mode: check.is_some(), seq: 0, open: None, json_text: String::new(), called: false, response: echo };
    Ok(Converted { request, messages, callable, check, assembler })
}

/// Said once per tool, not per request.
fn note_hosted(skipped: &[String]) {
    static NOTED: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let mut noted = NOTED.lock().unwrap();
    let mut new: Vec<String> = skipped.iter().filter(|s| !noted.contains(s)).cloned().collect();
    new.sort();
    new.dedup();
    if !new.is_empty() && noted.len() < 100 {
        eprintln!("[strata] /v1/responses: left out the hosted tools {} (this server cannot run them)", new.join(", "));
        noted.extend(new);
    }
}

// ------------------------------------------------------------------------------------------------------------------- output

fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// The response object as it starts: it repeats the request's settings.
fn echo(req: &Object) -> Value {
    let given = |key: &str| req.get(key).cloned().unwrap_or_default();
    let or = |key: &str, other: Value| if set(req.get(key)) { given(key) } else { other };
    let reasoning = |key: &str| req.get("reasoning").and_then(|r| r.get(key)).cloned().unwrap_or_default();
    json!({
        "id": format!("resp_{}", hex_id(32)), "object": "response", "created_at": now(), "status": "in_progress", "background": false, "error": null,
        "incomplete_details": null, "instructions": given("instructions"), "max_output_tokens": given("max_output_tokens"), "model": null, "output": [],
        "parallel_tool_calls": req.get("parallel_tool_calls").cloned().unwrap_or(Value::Bool(true)), "previous_response_id": null,
        "reasoning": {"effort": reasoning("effort"), "summary": reasoning("summary")}, "store": false, "temperature": given("temperature"),
        "text": req.get("text").filter(|t| t.is_object()).cloned().unwrap_or_else(|| json!({"format": {"type": "text"}})),
        "tool_choice": req.get("tool_choice").cloned().unwrap_or_else(|| "auto".into()), "tools": or("tools", json!([])), "top_p": given("top_p"),
        "truncation": "disabled", "usage": null, "user": null, "metadata": or("metadata", json!({}))})
}

/// One response: its output items and its typed events. The whole answer is the last event's `response`, so both modes give the same items.
struct Assembler {
    names: Names,
    encrypted: bool,
    /// structured output: the answer is held until it is checked
    json_mode: bool,
    seq: u64,
    /// the output item being written is open (the last one)
    open: Option<&'static str>,
    json_text: String,
    /// a tool call was made: this turn is not the final answer
    called: bool,
    response: Value,
}

type Events = Vec<Value>;

impl Assembler {
    fn event(&mut self, kind: &str, data: Value) -> Value {
        let mut event = json!({"type": kind, "sequence_number": self.seq});
        self.seq += 1;
        if let (Value::Object(event), Value::Object(data)) = (&mut event, data) {
            event.extend(data);
        }
        event
    }

    fn state(&mut self, kind: &str) -> Value {
        let response = self.response.clone();
        self.event(kind, json!({"response": response}))
    }

    fn start(&mut self) -> Events {
        vec![self.state("response.created"), self.state("response.in_progress")]
    }

    fn output(&mut self) -> &mut Vec<Value> {
        self.response["output"].as_array_mut().expect("an array")
    }

    fn item(&mut self) -> &mut Value {
        self.output().last_mut().expect("an open item")
    }

    fn at(&mut self) -> (Value, usize) {
        (self.item()["id"].clone(), self.output().len() - 1)
    }

    fn begin(&mut self, kind: &'static str, item: Value, out: &mut Events) {
        self.output().push(item.clone());
        self.open = Some(kind);
        let (id, index) = self.at();
        out.push(self.event("response.output_item.added", json!({"output_index": index, "item": item})));
        if kind == "message" {
            let part = json!({"type": "output_text", "text": "", "annotations": [], "logprobs": []});
            self.item()["content"] = json!([part]);
            out.push(self.event("response.content_part.added", json!({"item_id": id, "output_index": index, "content_index": 0, "part": part})));
        }
    }

    fn is_call(&self) -> bool {
        !matches!(self.open, None | Some("message" | "reasoning"))
    }

    fn close(&mut self, status: Option<&str>, out: &mut Events) {
        let Some(kind) = self.open else { return };
        let status = status.unwrap_or(if self.is_call() { "incomplete" } else { "completed" });
        self.open = None;
        let (id, index) = self.at();
        self.item()["status"] = status.into();
        let mut item = self.item().clone();
        let place = |more: Value| {
            let mut data = json!({"item_id": id, "output_index": index});
            if let (Value::Object(data), Value::Object(more)) = (&mut data, more) {
                data.extend(more);
            }
            data
        };
        match kind {
            "message" => {
                let part = &item["content"][0];
                out.push(self.event("response.output_text.done", place(json!({"content_index": 0, "text": part["text"], "logprobs": []}))));
                out.push(self.event("response.content_part.done", place(json!({"content_index": 0, "part": part}))));
            }
            "reasoning" => {
                let text = item["content"][0]["text"].clone();
                out.push(self.event("response.reasoning_text.done", place(json!({"content_index": 0, "text": text}))));
                if self.encrypted {
                    let sealed = seal(text.as_str().unwrap_or(""));
                    self.item()["encrypted_content"] = sealed.clone().into();
                    item["encrypted_content"] = sealed.into();
                }
            }
            "function_call" => out.push(self.event("response.function_call_arguments.done", place(json!({"name": item["name"], "arguments": item["arguments"]})))),
            "custom_tool_call" => out.push(self.event("response.custom_tool_call_input.done", place(json!({"input": item["input"]})))),
            _ => {}
        }
        out.push(self.event("response.output_item.done", json!({"output_index": index, "item": item})));
    }

    /// A piece of text for the open message, thinking or call.
    fn delta(&mut self, kind: &str, mut data: Value, text: String) -> Value {
        let (id, index) = self.at();
        data["item_id"] = id;
        data["output_index"] = index.into();
        data["delta"] = text.into();
        self.event(kind, data)
    }

    fn append(&mut self, pointer: &str, text: &str) {
        if let Some(Value::String(whole)) = self.item().pointer_mut(pointer) {
            whole.push_str(text);
        }
    }

    fn say(&mut self, text: String, out: &mut Events) {
        if self.open != Some("message") {
            self.close(None, out);
            let item = json!({"id": format!("msg_{}", hex_id(32)), "type": "message", "status": "in_progress", "role": "assistant", "content": []});
            self.begin("message", item, out);
        }
        self.append("/content/0/text", &text);
        out.push(self.delta("response.output_text.delta", json!({"content_index": 0, "logprobs": []}), text));
    }

    /// A held structured answer (or the words written beside a tool call) as one message item.
    fn release(&mut self, text: String, status: Option<&str>, out: &mut Events) {
        if !text.trim().is_empty() {
            self.say(text, out);
            self.close(status, out);
        }
    }

    fn call(&mut self, id: &str, name: &str, out: &mut Events) {
        self.close(None, out);
        if self.json_mode && !self.called {
            // this turn is not the final answer: what the model wrote before the call goes out as it is, ahead of it
            let text = std::mem::take(&mut self.json_text);
            self.release(text, None, out);
        }
        self.called = true;
        let (space, name, kind) = self.names.get(name).cloned().unwrap_or((None, name.into(), "function".into()));
        let new = |prefix: &str| format!("{prefix}_{}", hex_id(32));
        let (kind, mut item) = match kind.as_str() {
            "custom" => ("custom_tool_call", json!({"id": new("ctc"), "type": "custom_tool_call", "status": "in_progress", "call_id": id, "name": name, "input": ""})),
            TOOL_SEARCH => ("tool_search_call", json!({"id": new("tsc"), "type": "tool_search_call", "status": "in_progress", "call_id": id, "execution": "client", "arguments": {}})),
            _ => ("function_call", json!({"id": new("fc"), "type": "function_call", "status": "in_progress", "call_id": id, "name": name, "arguments": ""})),
        };
        if let Some(space) = space {
            item["namespace"] = space.into();
        }
        self.begin(kind, item, out);
    }

    /// The open item is the call `id`.
    fn writes(&mut self, id: &str) -> bool {
        self.open.is_some() && self.item()["call_id"] == *id
    }

    fn feed(&mut self, delta: Delta, out: &mut Events) {
        match delta {
            Delta::Text(_, text) if text.is_empty() => {}
            Delta::Text(Channel::Reasoning, text) => {
                if self.open != Some("reasoning") {
                    self.close(None, out);
                    let item = json!({"id": format!("rs_{}", hex_id(32)), "type": "reasoning", "status": "in_progress", "summary": [], "content": [{"type": "reasoning_text", "text": ""}]});
                    self.begin("reasoning", item, out);
                }
                self.append("/content/0/text", &text);
                out.push(self.delta("response.reasoning_text.delta", json!({"content_index": 0}), text));
            }
            Delta::Text(Channel::Content, text) if self.json_mode => {
                self.close(None, out);
                self.json_text.push_str(&text); // sent once it is checked
            }
            Delta::Text(Channel::Content, text) => self.say(text, out),
            Delta::ToolStart(id, name) => self.call(&id, &name, out),
            Delta::ToolArgs(id, text) => {
                if self.writes(&id) && self.open == Some("function_call") {
                    self.append("/arguments", &text);
                    out.push(self.delta("response.function_call_arguments.delta", json!({}), text));
                }
            }
            Delta::Tool(call) => {
                let arguments = Value::Object(call.arguments);
                if !self.writes(&call.id) {
                    // a call that was not announced while it was written
                    self.call(&call.id, &call.name, out);
                    if self.open == Some("function_call") {
                        let text = py_dumps(&arguments);
                        self.append("/arguments", &text);
                        out.push(self.delta("response.function_call_arguments.delta", json!({}), text));
                    }
                }
                match self.open {
                    Some("custom_tool_call") => {
                        let text = arguments["input"].as_str().map_or_else(|| py_dumps(&arguments), String::from);
                        self.item()["input"] = text.clone().into();
                        out.push(self.delta("response.custom_tool_call_input.delta", json!({}), text));
                    }
                    Some("tool_search_call") => self.item()["arguments"] = arguments,
                    _ => {}
                }
                self.close(Some("completed"), out);
            }
            Delta::Progress(_) => {}
        }
    }

    /// The end: what is open is closed, then response.completed (or .incomplete when max_output_tokens ran out).
    fn finish(&mut self, (finish, usage, timings, extras): Terminal, check: Option<structured::Check>, out: &mut Events) -> Result<(), String> {
        let length = finish == "length";
        self.close(Some(if length || self.is_call() { "incomplete" } else { "completed" }), out);
        if let Some(check) = check {
            let text = std::mem::take(&mut self.json_text);
            if self.called {
                self.release(text, None, out);
            } else if length {
                self.release(text, Some("incomplete"), out);
            } else {
                let text = structured::validated(&text, check, finish)?;
                self.release(text, None, out);
            }
        }
        let n = |pointer: &str| usage.pointer(pointer).and_then(Value::as_u64).unwrap_or(0);
        let (prompt, made) = (n("/prompt_tokens"), n("/completion_tokens"));
        self.response["usage"] = json!({"input_tokens": prompt, "input_tokens_details": {"cached_tokens": n("/prompt_tokens_details/cached_tokens").min(prompt)},
            "output_tokens": made, "output_tokens_details": {"reasoning_tokens": n("/completion_tokens_details/reasoning_tokens")}, "total_tokens": prompt + made});
        self.response.as_object_mut().expect("an object").extend(extras);
        let mut last = if length {
            self.response["status"] = "incomplete".into();
            self.response["incomplete_details"] = json!({"reason": "max_output_tokens"});
            self.state("response.incomplete")
        } else {
            self.response["status"] = "completed".into();
            self.response["completed_at"] = now().into();
            self.state("response.completed")
        };
        if let Some(timings) = timings {
            last["timings"] = timings;
        }
        out.push(last);
        Ok(())
    }

    /// response.failed: an error after the stream started.
    fn failed(&mut self, message: &str, code: &str) -> Value {
        if self.open.take().is_some() {
            self.item()["status"] = "incomplete".into();
        }
        self.response["status"] = "failed".into();
        self.response["error"] = json!({"code": code, "message": message});
        self.state("response.failed")
    }
}

pub async fn handle(api: Api, body: hyper::body::Bytes) -> Result<HttpResponse, Fail> {
    let Converted { mut request, messages, callable, check, mut assembler } =
        tokio::task::spawn_blocking(move || convert(&body)).await.map_err(|_| api_error(StatusCode::INTERNAL_SERVER_ERROR, "request parsing failed"))??;
    assembler.response["model"] = model_name(&api, &request)?.into();
    api.ready().await?;
    let tokenizer = api.tokenizer.clone().ok_or_else(unavailable)?;
    let mut prep = prepare(&tokenizer, &mut request, &messages, Some(&api)).await?;
    prep.tools = Arc::new(callable);
    let stops = stops_of(&mut request);
    let mut reader = begin(&api, &mut request, tokenizer, stops, prep, None, false)?;
    if request.stream {
        let (out, rx) = mpsc::channel(8);
        tokio::spawn(stream(reader, assembler, check, out));
        return Ok(sse_response(ReceiverStream::new(rx)));
    }
    let mut events = Vec::new();
    loop {
        let (deltas, done) = reader.next().await?;
        deltas.into_iter().for_each(|(delta, _)| assembler.feed(delta, &mut events));
        if let Some(done) = done {
            let checked = assembler.finish(done, check, &mut events);
            checked.map_err(|message| Box::new(Failure { status: StatusCode::BAD_GATEWAY, message, param: None, code: Some("structured_output_failed") }))?;
            break;
        }
        events.clear(); // only the last event is the answer
    }
    let mut last = events.pop().expect("the final event");
    let mut whole = last["response"].take();
    if let Some(timings) = last.get_mut("timings") {
        whole["timings"] = timings.take();
    }
    Ok(json_response(StatusCode::OK, whole))
}

async fn stream(mut reader: Reader, mut asm: Assembler, mut check: Option<structured::Check>, out: mpsc::Sender<Option<String>>) {
    let period = std::time::Duration::from_secs(10);
    let mut heartbeat = tokio::time::interval_at(tokio::time::Instant::now() + period, period);
    let mut ready = asm.start();
    let mut last = tokio::time::Instant::now();
    loop {
        for event in ready.drain(..) {
            let kind = event["type"].as_str().unwrap_or("");
            let end = matches!(kind, "response.completed" | "response.incomplete" | "response.failed");
            if out.send(Some(format!("event: {kind}\ndata: {event}"))).await.is_err() || end {
                return;
            }
            last = tokio::time::Instant::now();
        }
        let result = tokio::select! {
            _ = out.closed() => return,
            _ = heartbeat.tick() => {
                // Codex's idle timer counts events, not comments: while a long prompt is read, one tells it the server is still working
                if last.elapsed().as_secs() >= 15 {
                    ready.push(asm.state("response.in_progress"));
                } else if out.send(None).await.is_err() {
                    return;
                }
                continue;
            }
            result = reader.next() => result,
        };
        match result {
            Ok((deltas, done)) => {
                deltas.into_iter().for_each(|(delta, _)| asm.feed(delta, &mut ready));
                if let Some(done) = done {
                    if let Err(message) = asm.finish(done, check.take(), &mut ready) {
                        ready.push(asm.failed(&message, "structured_output_failed"));
                    }
                }
            }
            Err(error) => ready.push(asm.failed(&error.1, error.queue_code().unwrap_or("server_error"))),
        }
    }
}
