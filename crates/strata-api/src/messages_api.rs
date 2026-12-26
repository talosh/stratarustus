// Anthropic's Messages API (`/v1/messages`, `/v1/messages/count_tokens`): the request becomes the chat path's normalised messages, tools and settings, and the
// reply's deltas become Anthropic's events. A port of `anthropic_to_messages`, `anthropic_events` and `anthropic_collect` (serve/frontend.py,
// serve/server.py, serve/server_parts/anthropic_api.py) for the Qwen4 family.
use super::*;
use crate::normalize::{check_parts, declared_parameters, dumps, has_image, object_list, order_tool_results, parts_of, text_of, tool_arguments, truthy as set};

type Object = Map<String, Value>;

/// `_tool_list(value, None)`: a list of tools, each with a name, `input_schema` an object when it is there.
fn tool_list(value: Option<&Value>) -> Result<Vec<Object>, String> {
    let shape = r#"{"name": ..., "input_schema": {...}}"#;
    if !set(value) {
        return Ok(Vec::new());
    }
    let tools = object_list(value.cloned(), "tools").map_err(|_| format!("tools must be a list of tool objects, each {shape}"))?;
    for (i, t) in tools.iter().enumerate() {
        let Some(name) = t.get("name").and_then(Value::as_str).filter(|n| !n.is_empty()) else { return Err(format!("tools[{i}] has no name: each tool must be {shape}")) };
        if let Some(schema) = t.get("input_schema").filter(|s| !s.is_null() && !s.is_object()) {
            return Err(format!("tools[{i}] ({name}): \"input_schema\" must be an object (the JSON schema of its parameters), not {}", crate::normalize::py_type(schema)));
        }
    }
    let tools = tools.into_iter().map(Value::Object).collect();
    Ok(crate::normalize::stable_tool_order(tools, |t| t["name"].as_str().unwrap_or("").into()).into_iter().filter_map(|t| if let Value::Object(o) = t { Some(o) } else { None }).collect())
}

/// An Anthropic tool in the template's form, which is also what the output parser reads its schema from.
fn template_tool(t: &Object) -> Value {
    json!({"name": t["name"], "description": t.get("description").cloned().unwrap_or(json!("")), "parameters": t.get("input_schema").cloned().unwrap_or(json!({}))})
}

/// The definition a `tool_addition` block carries, when it is in the shape Claude Code sends (#5952).
fn addition(block: &Value) -> Option<&Object> {
    let tool = block.get("tool")?.as_object()?;
    let d = tool.get("definition").filter(|_| tool.get("type").is_some_and(|t| t == "tool_definition"))?.as_object()?;
    let ok = d.get("name").and_then(Value::as_str).is_some_and(|n| !n.is_empty()) && d.get("input_schema").is_none_or(Value::is_object) && d.get("description").is_none_or(Value::is_string);
    ok.then_some(d)
}

/// `pin_billing_stamp`: the parts of Claude Code's billing header that change with every request are pinned, so that the prompt's start (and the
/// conversation cache) stays.
fn pin_billing_stamp(system: String) -> String {
    const HEADER: &str = "x-anthropic-billing-header:";
    if !system.starts_with(HEADER) {
        return system;
    }
    let mut s = system.clone().into_bytes();
    let mut pin = |from: usize, to: usize| s[from..to].fill(b'f');
    let find = |what: &str, from: usize| system.get(from..).and_then(|t| t.find(what)).map(|i| i + from);
    if let Some(v) = find("cch=", HEADER.len()).filter(|c| *c <= 160).map(|c| c + 4) {
        if let Some(end) = find(";", v).filter(|e| *e > v && *e - v <= 16) {
            pin(v, end);
        }
    }
    if let Some(cv) = find("cc_version=", 0).filter(|c| *c <= 160) {
        let v = cv + "cc_version=".len();
        if let Some(end) = find(";", cv).filter(|e| v < *e && *e - v <= 64) {
            if let Some((dot, _)) = system[v..end].match_indices('.').nth(2) {
                pin(v + dot + 1, end);
            }
        }
    }
    String::from_utf8(s).unwrap_or(system) // (a pinned range that held other than ASCII: left as it was)
}

fn text_block(text: String) -> Value {
    json!({"type": "text", "text": text})
}

/// What a Messages request becomes.
struct Converted {
    request: Request,
    messages: Vec<Value>,
    /// the tools a call can name: the prompt's, the deferred ones and those added in the conversation
    callable: Vec<Value>,
    /// a client that defers tools runs a call for any of them
    deferred: bool,
    /// the request itself asked for thinking (or for none)
    asked: bool,
}

fn convert(body: &[u8]) -> Result<Converted, ApiError> {
    let raw: Value = crate::jsonsplit::parse(body).map_err(|_| bad("invalid request body"))?;
    let Value::Object(mut req) = raw else { return Err(bad("send a JSON object")) };
    super::shared_limit(&mut req);
    // the config's thinking level, where the request says nothing (`with_shared`)
    if !set(req.get("thinking")) && !set(req.get("output_config")) {
        match default_effort() {
            Some(level) if level == "none" => drop(req.insert("thinking".into(), json!({"type": "disabled"}))),
            Some(level) => drop(req.insert("output_config".into(), json!({"effort": level}))),
            None => {}
        }
    }
    let declared = tool_list(req.get("tools")).map_err(bad)?;
    let is_deferred = |t: &Object| set(t.get("defer_loading"));
    let given = object_list(req.remove("messages"), "messages").map_err(bad)?;
    // the callable tools, each name once: the top level's, then each name a system message adds, by its first definition
    let mut callable: Vec<Object> = declared.clone();
    for block in given.iter().filter(|m| m.get("role").is_some_and(|r| r == "system")).filter_map(|m| m.get("content")?.as_array()).flatten() {
        if let Some(d) = addition(block).filter(|_| block["type"] == "tool_addition") {
            if !callable.iter().any(|t| t["name"] == d["name"]) {
                callable.push(d.clone());
            }
        }
    }
    let mut shown: HashSet<String> = declared.iter().filter(|t| !is_deferred(t)).filter_map(|t| t["name"].as_str().map(String::from)).collect();
    let names: HashSet<String> = callable.iter().filter_map(|t| t["name"].as_str().map(String::from)).collect();
    let history = if callable.is_empty() { Vec::new() } else { crate::normalize::undeclared_calls(given.iter(), &[], &names) };

    let mut messages: Vec<Value> = Vec::with_capacity(given.len() + 1);
    let mut ids: Vec<(Value, Vec<Value>)> = Vec::with_capacity(given.len() + 1);
    if let Some(system) = req.remove("system").filter(|s| set(Some(s))) {
        let text = text_of(check_parts(Some(system), || "system".into()).map_err(bad)?);
        messages.push(json!({"role": "system", "content": pin_billing_stamp(text)}));
        ids.push(Default::default());
    }
    for (i, mut m) in given.into_iter().enumerate() {
        let content = check_parts(m.remove("content"), || format!("messages[{i}].content")).map_err(bad)?;
        let role = m.remove("role").ok_or_else(|| bad("the request is malformed (KeyError: 'role')"))?;
        let blocks = match content {
            Value::Array(blocks) => blocks,
            Value::String(_) => {
                messages.push(json!({"role": role, "content": content}));
                ids.push(Default::default());
                continue;
            }
            _ => Vec::new(),
        };
        let (mut text, mut reasoning, mut calls, mut call_ids, mut parts) = (String::new(), String::new(), Vec::new(), Vec::new(), Vec::new());
        let mut said = false;
        for (j, mut block) in blocks.into_iter().enumerate() {
            if !block.is_object() {
                continue;
            }
            let kind = block["type"].as_str().unwrap_or("").to_string();
            match kind.as_str() {
                "text" => {
                    text.push_str(block["text"].as_str().unwrap_or(""));
                    parts.push(block);
                }
                "image" | "image_url" | "input_image" => parts.push(block),
                "thinking" => match block.get("thinking") {
                    None => said = true,
                    Some(Value::String(t)) => {
                        said = true;
                        reasoning.push_str(t);
                    }
                    Some(_) => return Err(bad(format!("messages[{i}].content[{j}].thinking must be a string"))),
                },
                "tool_addition" => {
                    let name = addition(&block).filter(|_| role == "system").and_then(|d| d["name"].as_str());
                    if let Some(name) = name.filter(|n| shown.insert(n.to_string())) {
                        let tool = callable.iter().find(|t| t["name"] == *name).expect("collected above");
                        let added = format!("<tools>\n{}\n</tools>", dumps(&template_tool(tool), false));
                        text.push_str(&added);
                        parts.push(text_block(added));
                    }
                }
                "tool_use" => {
                    let name = block["name"].take();
                    let known = declared_parameters(req.get("tools"), name.as_str());
                    calls.push(json!({"function": {"name": name, "arguments": tool_arguments(Some(block["input"].take()), known.as_ref())}}));
                    call_ids.push(block["id"].take());
                }
                "tool_result" => {
                    let mut result = block["content"].take();
                    // a tool search's references become the definitions of the deferred tools they load
                    for part in result.as_array_mut().into_iter().flatten().filter(|p| p["type"] == "tool_reference") {
                        if let Some(t) = declared.iter().find(|t| is_deferred(t) && t["name"] == part["tool_name"]) {
                            *part = text_block(format!("<tools>\n{}\n</tools>", dumps(&template_tool(t), false)));
                        }
                    }
                    let result = parts_of(check_parts(Some(result), || format!("messages[{i}].content[{j}].content")).map_err(bad)?);
                    messages.push(json!({"role": "tool", "content": result}));
                    ids.push((block["tool_use_id"].take(), Vec::new()));
                }
                _ => {}
            }
        }
        if !parts.is_empty() || !calls.is_empty() || said {
            let parts = Value::Array(parts);
            let mut out = json!({"role": role, "content": if has_image(&parts) { parts_of(parts) } else { Value::String(text) }});
            if said {
                out["reasoning_content"] = reasoning.into();
            }
            if !calls.is_empty() {
                out["tool_calls"] = calls.into();
            }
            messages.push(out);
            ids.push((Value::Null, call_ids));
        }
    }
    order_tool_results(&mut messages, &mut ids);
    for m in messages.iter_mut().skip(1).filter(|m| m["role"] == "system") {
        m["role"] = "user".into();
    }
    crate::normalize::environment_to_user(&mut messages);

    // "thinking" and "output_config": the level, and Anthropic's budget_tokens as a real budget
    let thinking = req.remove("thinking").unwrap_or_default();
    let off = thinking["type"] == "disabled";
    let effort = req.remove("output_config").map(|mut c| c["effort"].take()).filter(|e| set(Some(e)));
    let given_budget = req.get("reasoning_budget_tokens").is_some_and(|b| !b.is_null());
    let asked = !thinking.is_null() || effort.is_some() || given_budget;
    let budget = thinking.get("budget_tokens").filter(|_| !off).cloned();
    if let Some(n) = budget.as_ref().and_then(Value::as_i64).filter(|n| *n > 0 && !given_budget) {
        req.insert("reasoning_budget_tokens".into(), n.into());
    }
    for key in ["reasoning", "chat_template_kwargs", "reasoning_effort", "strata_seamless", "strata_base", "response_format", "logprobs", "top_logprobs", "max_completion_tokens", "functions"] {
        req.remove(key);
    }
    let level = if off {
        json!("off")
    } else if let Some(effort) = effort {
        effort
    } else {
        // `budget_effort`: under 2K low, under 8K medium, else high
        match budget.as_ref().and_then(|b| b.as_i64().or_else(|| b.as_f64().map(|f| f as i64)).or_else(|| b.as_str()?.trim().parse().ok())).filter(|n| *n != 0) {
            Some(n) if n < 2048 => json!("low"),
            Some(n) if n < 8192 => json!("medium"),
            Some(_) => json!("high"),
            None => Value::Null,
        }
    };
    // config "anthropic_thinking": "on_request": no thinking that the request did not ask for
    let level = if level.is_null() && !asked && std::env::var("STRATA_API_ANTHROPIC_THINKING").as_deref() == Ok("on_request") { json!("off") } else { level };
    req.insert("reasoning_effort".into(), level);
    req.insert("tools".into(), declared.iter().filter(|t| !is_deferred(t)).map(template_tool).collect());
    let mut request = typed(req)?;
    request.history = history;
    let callable: Vec<Value> = if no_tools(request.tool_choice.as_ref()) { Vec::new() } else { callable.iter().map(template_tool).collect() };
    request.callable = callable.iter().filter_map(|t| t["name"].as_str().map(String::from)).collect();
    Ok(Converted { request, messages, callable, deferred: declared.iter().any(is_deferred), asked })
}

/// Anthropic's error body (`_json` on this route), with its types by status.
pub fn error_response(error: ApiError) -> HttpResponse {
    let status = error.0;
    let kind = match status.as_u16() {
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        409 => "conflict_error",
        413 => "request_too_large",
        429 => "rate_limit_error",
        500 => "api_error",
        code if code < 500 => "invalid_request_error",
        _ => "server_error",
    };
    let id = format!("req_{}", hex_id(12));
    let mut response = json_response(status, json!({"type": "error", "error": error.detail(kind), "request_id": id}));
    response.headers_mut().insert("request-id", id.parse().expect("ASCII"));
    response
}

/// `ContextOverflow.anthropic_text`: Anthropic's own wording first, which is what Claude Code decides to compact by.
fn overflow(error: ApiError, prompt: usize, context: usize) -> ApiError {
    if !error.1.starts_with("request exceeds the context window") {
        return error;
    }
    let room = context.saturating_sub(CTX_SLACK);
    let least = if prompt < room { FIT_MIN_ROOM.min(room / 4).max(1) } else { 1 };
    ApiError(error.0, format!("prompt is too long: {prompt} tokens > {} maximum; {}", room.saturating_sub(least), error.1).into())
}

pub async fn count_tokens(api: Api, body: hyper::body::Bytes) -> Result<HttpResponse, ApiError> {
    let tokenizer = api.tokenizer.clone().ok_or_else(unavailable)?;
    let n = tokio::task::spawn_blocking(move || {
        let Converted { mut request, messages, .. } = convert(&body)?;
        if let Some(message) = request.late.take() {
            return Err(bad(message));
        }
        let effort = prompt::template_effort(crate::dialect::current(), request.reasoning_effort.as_ref(), None, None, &py_repr).map_err(bad)?;
        let typed: Vec<Message> = serde_json::from_value(Value::Array(messages)).map_err(|_| bad("unsupported message (role, content or tool call)"))?;
        let prompt = prompt::render(&tokenizer, &typed, &request.tools, effort, true).map_err(bad)?;
        Ok(tokenizer.encode(&prompt.text, &prompt.plain).len())
    })
    .await
    .map_err(|_| api_error(StatusCode::INTERNAL_SERVER_ERROR, "prompt encoding failed"))??;
    Ok(json_response(StatusCode::OK, json!({"input_tokens": n})))
}

pub async fn handle(api: Api, body: hyper::body::Bytes) -> Result<HttpResponse, ApiError> {
    let Converted { mut request, messages, callable, deferred, asked } =
        tokio::task::spawn_blocking(move || convert(&body)).await.map_err(|_| api_error(StatusCode::INTERNAL_SERVER_ERROR, "request parsing failed"))??;
    let model = model_name(&api, &request)?;
    api.ready().await?;
    let tokenizer = api.tokenizer.clone().ok_or_else(unavailable)?;
    let mut prep = prepare(&tokenizer, &mut request, &messages, Some(&api)).await?;
    // #6460: thinking nobody asked for must not use up the little room left (Claude Code's own compaction summary runs there)
    if prep.effort != crate::dialect::current().lowest() && !asked && api.context() >= 32768 && prep.ids.len() >= (api.context() as f64 * 0.85) as usize {
        request.tools = (*prep.tools).clone();
        request.reasoning_effort = Some(json!("off"));
        prep = prepare(&tokenizer, &mut request, &messages, Some(&api)).await?;
    }
    prep.tools = Arc::new(callable);
    let n = prep.ids.len();
    let stops = stops_of(&mut request);
    let reader = begin(&api, &mut request, tokenizer, stops, prep, None, deferred).map_err(|e| overflow(e, n, api.context()))?;
    let events = Events { model, prompt: n, index: -1, open: None, streamed: HashSet::new() };
    if request.stream {
        let (out, rx) = mpsc::channel(8);
        tokio::spawn(stream(reader, events, out));
        return Ok(sse_response(ReceiverStream::new(rx)));
    }
    collect(reader, events).await
}

type Event = (&'static str, Value);

/// The reply as Anthropic's events: one content block open at a time.
struct Events {
    model: String,
    prompt: usize,
    index: i64,
    open: Option<&'static str>,
    streamed: HashSet<String>,
}

impl Events {
    fn start(&self) -> Event {
        let message = json!({"id": format!("msg_{}", hex_id(24)), "type": "message", "role": "assistant", "model": self.model, "content": [], "stop_reason": null,
            "stop_sequence": null, "usage": {"input_tokens": self.prompt, "output_tokens": 0}});
        ("message_start", json!({"type": "message_start", "message": message}))
    }

    fn close(&mut self, out: &mut Vec<Event>) {
        if self.open.take().is_some() {
            out.push(("content_block_stop", json!({"type": "content_block_stop", "index": self.index})));
        }
    }

    fn block(&mut self, kind: &'static str, block: Value, out: &mut Vec<Event>) {
        if self.open == Some(kind) && kind != "tool_use" {
            return;
        }
        self.close(out);
        self.index += 1;
        self.open = Some(kind);
        out.push(("content_block_start", json!({"type": "content_block_start", "index": self.index, "content_block": block})));
    }

    fn delta(&self, delta: Value, out: &mut Vec<Event>) {
        out.push(("content_block_delta", json!({"type": "content_block_delta", "index": self.index, "delta": delta})));
    }

    fn feed(&mut self, delta: Delta, out: &mut Vec<Event>) {
        let tool = |id: &str, name: &str| json!({"type": "tool_use", "id": id, "name": name, "input": {}});
        match delta {
            Delta::Text(Channel::Reasoning, text) => {
                self.block("thinking", json!({"type": "thinking", "thinking": "", "signature": ""}), out);
                self.delta(json!({"type": "thinking_delta", "thinking": text}), out);
            }
            Delta::Text(Channel::Content, text) => {
                self.block("text", text_block(String::new()), out);
                self.delta(json!({"type": "text_delta", "text": text}), out);
            }
            Delta::ToolStart(id, name) => {
                self.block("tool_use", tool(&id, &name), out);
                self.streamed.insert(id);
            }
            Delta::ToolArgs(_, text) => self.delta(json!({"type": "input_json_delta", "partial_json": text}), out),
            Delta::Tool(call) if self.streamed.contains(&call.id) => {}
            Delta::Tool(call) => {
                self.block("tool_use", tool(&call.id, &call.name), out);
                self.delta(json!({"type": "input_json_delta", "partial_json": py_dumps(&Value::Object(call.arguments))}), out);
            }
            Delta::Progress(_) => {}
        }
    }

    fn end(&mut self, (finish, usage, _, extras): Terminal, stop: Option<String>, out: &mut Vec<Event>) {
        self.close(out);
        let reason = match finish {
            _ if stop.is_some() => "stop_sequence",
            "tool_calls" => "tool_use",
            "length" => "max_tokens",
            _ => "end_turn",
        };
        // what was read now stays for the next request, a cache write; input_tokens keeps the last token (0 makes Claude Code count the prompt twice, #1013)
        let whole = self.prompt.max(usage["prompt_tokens"].as_u64().unwrap_or(0) as usize);
        let reused = (usage.pointer("/prompt_tokens_details/cached_tokens").and_then(Value::as_u64).unwrap_or(0) as usize).min(whole.saturating_sub(1));
        let mut delta = json!({"type": "message_delta", "delta": {"stop_reason": reason, "stop_sequence": stop}, "usage": {"input_tokens": 1,
            "cache_creation_input_tokens": whole - reused - 1, "cache_read_input_tokens": reused, "output_tokens": usage["completion_tokens"]}});
        delta.as_object_mut().expect("an event").extend(extras);
        out.push(("message_delta", delta));
        out.push(("message_stop", json!({"type": "message_stop"})));
    }
}

async fn stream(mut reader: Reader, mut events: Events, out: mpsc::Sender<Option<String>>) {
    let spell = |(name, event): Event| Some(format!("event: {name}\ndata: {event}"));
    let period = std::time::Duration::from_secs(10);
    let mut heartbeat = tokio::time::interval_at(tokio::time::Instant::now() + period, period);
    let mut ready = vec![events.start()];
    loop {
        for event in ready.drain(..) {
            let last = event.0 == "message_stop" || event.0 == "error";
            if out.send(spell(event)).await.is_err() || last {
                return;
            }
        }
        let result = tokio::select! {
            _ = out.closed() => return,
            _ = heartbeat.tick() => {
                if out.send(None).await.is_err() { return; }
                continue;
            }
            result = reader.next() => result,
        };
        match result {
            Ok((deltas, done)) => {
                deltas.into_iter().for_each(|(delta, _)| events.feed(delta, &mut ready));
                if let Some(done) = done {
                    events.end(done, reader.stop_string(), &mut ready);
                }
            }
            Err(error) => ready.push(("error", json!({"type": "error", "error": error.in_stream("api_error")}))),
        }
    }
}

/// `anthropic_collect`: the whole message, from the same events.
async fn collect(mut reader: Reader, mut events: Events) -> Result<HttpResponse, ApiError> {
    let mut message = events.start().1["message"].take();
    let mut all = Vec::new();
    loop {
        let (deltas, done) = reader.next().await?;
        deltas.into_iter().for_each(|(delta, _)| events.feed(delta, &mut all));
        if let Some(done) = done {
            events.end(done, reader.stop_string(), &mut all);
            break;
        }
    }
    let mut blocks: Vec<(Value, String)> = Vec::new();
    for (name, mut event) in all {
        match name {
            "content_block_start" => blocks.push((event["content_block"].take(), String::new())),
            "content_block_delta" => {
                let text = ["text", "thinking", "partial_json"].iter().find_map(|k| event["delta"][k].as_str()).unwrap_or("");
                blocks.last_mut().expect("an open block").1.push_str(text);
            }
            "message_delta" => {
                let Value::Object(mut event) = event else { continue };
                message["stop_reason"] = event["delta"]["stop_reason"].take();
                message["stop_sequence"] = event["delta"]["stop_sequence"].take();
                for (k, v) in event["usage"].as_object().cloned().unwrap_or_default() {
                    message["usage"][k] = v;
                }
                message.as_object_mut().expect("a message").extend(event.into_iter().filter(|(k, _)| k.starts_with("strata_")));
            }
            _ => {}
        }
    }
    let mut content: Vec<Value> = Vec::new();
    for (mut block, text) in blocks {
        match block["type"].as_str() {
            Some("tool_use") => match serde_json::from_str::<Value>(if text.is_empty() { "{}" } else { &text }) {
                Ok(input) => block["input"] = input,
                Err(_) => continue, // a call the output ended inside: it has no input to give
            },
            Some(kind) => {
                let key = kind.to_string();
                block[key] = text.into();
            }
            None => {}
        }
        content.push(block);
    }
    // a turn with no </think>: the text is the answer; it is not also a thinking block
    let trimmed = |v: &Value, key: &str| v[key].as_str().map(|t| t.trim_matches(crate::mini_re::py_space).to_string());
    if let Some(i) = content.windows(2).position(|w| w[0]["type"] == "thinking" && w[1]["type"] == "text" && trimmed(&w[0], "thinking") == trimmed(&w[1], "text")) {
        content.remove(i);
    }
    message["content"] = content.into();
    Ok(json_response(StatusCode::OK, message))
}
