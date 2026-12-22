use crate::prompt::{self, Message, TemplateOptions};
use crate::tokenizer::Tokenizer;
use crate::{
    api_error,     json_response, sse_response, submit, unavailable, Api, ApiError, Event, Generate, HttpResponse,
};
use hyper::StatusCode;
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::{mpsc, oneshot};
use tokio_stream::wrappers::ReceiverStream;

const THINK_END: &str = "</think>";
const CALL: &str = "<tool_call>";
const CALL_END: &str = "</tool_call>";
static NEXT_ID: AtomicU64 = AtomicU64::new(0);

#[derive(Deserialize)]
pub struct Request {
    model: Option<String>,
    #[serde(default)]
    messages: Vec<Message>,
    #[serde(default)]
    tools: Vec<Value>,
    tool_choice: Option<Value>,
    reasoning_effort: Option<Value>,
    reasoning: Option<Reasoning>,
    #[serde(default)]
    chat_template_kwargs: TemplateOptions,
    max_tokens: Option<i64>,
    max_completion_tokens: Option<i64>,
    #[serde(default)]
    stream: bool,
    stream_options: Option<StreamOptions>,
    stop: Option<Stops>,
    n: Option<u32>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<u32>,
    min_p: Option<f32>,
    seed: Option<u64>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    repetition_penalty: Option<f32>,
    penalty_last_n: Option<i64>,
    logit_bias: Option<BTreeMap<u32, f32>>,
    #[serde(default)]
    logprobs: bool,
    top_logprobs: Option<u8>,
    #[serde(rename = "user")]
    _user: Option<String>,
    /// every other field: ignored, as the Python server does, except the ones in `UNSUPPORTED`
    #[serde(flatten)]
    extra: Map<String, Value>,
}

#[derive(Deserialize)]
struct Reasoning {
    effort: Option<Value>,
}

#[derive(Deserialize)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Stops {
    One(String),
    Many(Vec<String>),
}

fn bad(message: impl Into<std::borrow::Cow<'static, str>>) -> ApiError {
    api_error(StatusCode::BAD_REQUEST, message)
}

fn tool_function(tool: &Value) -> &Value {
    tool.get("function").unwrap_or(tool)
}

/// `tool_choice` -> the text that opens the call the reply must make, or None (the model decides). The same rules as the Python server's
/// `frontend.forced_call` (qwen4 pack), which never refuses a request for its choice: a shape it does not know, a name that is not one
/// of the tools, or "required" with no tools act as "auto". `none` is handled by the caller (no tools offered).
fn choose_tool(choice: Option<&Value>, tools: &[Value]) -> Option<String> {
    let names: Vec<&str> = tools.iter().filter_map(|tool| tool_function(tool)["name"].as_str()).collect();
    let (kind, name): (&str, Option<&str>) = match choice {
        None => ("auto", None),
        Some(Value::String(word)) => match word.as_str() {
            "auto" | "none" | "required" => (word.as_str(), None),
            _ => ("unknown", None),
        },
        Some(Value::Object(object)) => match object.get("type").and_then(Value::as_str) {
            Some(kind @ ("auto" | "none")) => (kind, None),
            Some("any" | "required") => ("required", None),
            Some("function" | "tool") => {
                let name = object
                    .get("function")
                    .and_then(|function| function.get("name"))
                    .and_then(Value::as_str)
                    .filter(|name| !name.is_empty())
                    .or_else(|| object.get("name").and_then(Value::as_str).filter(|name| !name.is_empty()));
                match name {
                    Some(name) => ("named", Some(name)),
                    None => ("unknown", None),
                }
            }
            _ => ("unknown", None),
        },
        Some(_) => ("unknown", None),
    };
    let (kind, name) = if kind == "required" && names.len() == 1 { ("named", Some(names[0])) } else { (kind, name) };
    match kind {
        "required" if !names.is_empty() => Some(format!("{CALL}\n")),
        "named" if name.is_some_and(|name| names.contains(&name)) => Some(format!("{CALL}\n<function={}>\n", name.unwrap())),
        _ => None,
    }
}

/// What a request becomes before the engine is touched: the prompt token ids and the settings that shaped them.
/// `complete` and the `--prepare` oracle mode both call this, so the oracle checks the code that serves.
pub struct Prepared {
    pub ids: Vec<u32>,
    pub effort: &'static str,
    pub forced: Option<String>,
    pub tools: Arc<Vec<Value>>,
}

pub async fn prepare(tokenizer: &Arc<Tokenizer>, request: &mut Request, view: &[Value]) -> Result<Prepared, ApiError> {
    request.messages = serde_json::from_value(Value::Array(view.to_vec())).map_err(|_| bad("unsupported message (role, content or tool call)"))?;
    if request
        .tool_choice
        .as_ref()
        .is_some_and(|choice| *choice == "none")
    {
        request.tools.clear();
    }
    for tool in &request.tools {
        if !tool_function(tool)["name"].as_str().is_some_and(|name| !name.is_empty()) {
            return Err(bad("expected a named function tool"));
        }
    }
    let forced = choose_tool(request.tool_choice.as_ref(), &request.tools);
    let effort = request
        .chat_template_kwargs
        .effort(
            request
                .reasoning_effort
                .as_ref()
                .filter(|v| !v.is_null() && **v != "")
                .or_else(|| request.reasoning.as_ref()?.effort.as_ref()),
        )
        .map_err(bad)?;
    let thinking = effort != "off";
    let encode_with = tokenizer.clone();
    let tools = Arc::new(std::mem::take(&mut request.tools));
    let prompt_tools = tools.clone();
    // With thinking on, the call's opening is written after the thinking ends (the generation side), not into the prompt.
    let opening = forced.clone().filter(|_| !thinking);
    // The Python server does not pass `preserve_thinking` on to the template (frontend.openai_to_messages keeps only
    // enable_thinking and the effort words), so the reasoning of earlier turns is always kept. Same here, until the owner says otherwise.
    let preserve = true;
    let messages = std::mem::take(&mut request.messages);
    let ids = tokio::task::spawn_blocking(move || {
        let mut prompt = prompt::render(
            &encode_with,
            &messages,
            &prompt_tools,
            effort,
            preserve,
        )?;
        if let Some(opening) = opening {
            prompt.text.push_str(&opening);
        }
        Ok::<Vec<u32>, &'static str>(encode_with.encode(&prompt.text, &prompt.plain))
    })
    .await
    .map_err(|_| api_error(StatusCode::INTERNAL_SERVER_ERROR, "prompt encoding failed"))?
    .map_err(bad)?;
    Ok(Prepared {
        ids,
        effort,
        forced,
        tools,
    })
}

/// Fields the Python server acts on that this one does not do yet: refused, so that nothing is silently ignored.
const UNSUPPORTED: [&str; 26] = [
    "response_format", "reasoning_budget_tokens", "thinking_budget", "thinking_budget_tokens", "thinking_token_budget", "strata_default_thinking_budget",
    "strata_effort", "stop_sequences", "allowed_token_ids", "loop_passes", "ignore_eos", "n_predict", "strata_mcp", "strata_prefix",
    "strata_min_completion_tokens", "return_progress", "reserve_mib", "max_output_tokens", "functions", "function_call", "thinking", "output_config",
    "loop_cd_omega", "loop_cd_thinking", "parallel_tool_calls_required", "image_generation",
];

pub struct Parsed {
    pub request: Request,
    pub messages: Arc<Vec<Value>>,
    base: Option<Value>,
    opted_in: bool,
}

/// The body of a chat request -> typed settings, the normalised whole history, and the seamless fields. Runs off the async threads.
pub fn parse(body: &[u8]) -> Result<Parsed, ApiError> {
    let mut raw: Value = serde_json::from_slice(body).map_err(|_| bad("invalid request body"))?;
    let Some(object) = raw.as_object_mut() else { return Err(bad("invalid request body")) };
    let messages = crate::normalize::normalize(&Value::Object(object.clone())).map_err(bad)?;
    if messages.is_empty() {
        return Err(bad("messages must be a non-empty list: send at least one message"));
    }
    object.remove("messages");
    let tools = crate::normalize::tools_of(&Value::Object(object.clone())).map_err(bad)?;
    object.insert("tools".into(), Value::Array(tools));
    let base = object.remove("strata_base").filter(|b| !b.is_null());
    let opted_in = object.remove("strata_seamless").is_some_and(|v| v == true);
    let request: Request = serde_json::from_value(raw).map_err(|_| bad("invalid request body"))?;
    if let Some(field) = UNSUPPORTED.iter().find(|f| request.extra.contains_key(**f)) {
        return Err(bad(format!("the field \"{field}\" is not supported by this server yet")));
    }
    Ok(Parsed { request, messages: Arc::new(messages), base, opted_in })
}

fn base_lost(why: String) -> HttpResponse {
    json_response(
        StatusCode::CONFLICT,
        json!({"error": {"type": "strata_base_lost", "code": "strata_base_unknown", "message": why}}),
    )
}

fn with_header(mut response: HttpResponse, header: &Option<String>) -> HttpResponse {
    if let Some(value) = header.as_deref().and_then(|v| v.parse().ok()) {
        response.headers_mut().insert("X-Strata-Seamless", value);
    }
    response
}

/// A chat request from the wire: parse, seamless (view of the history), then `complete`.
pub async fn handle(api: Api, headers: hyper::HeaderMap, body: hyper::body::Bytes) -> Result<HttpResponse, ApiError> {
    let Parsed { request, messages, base, opted_in } = tokio::task::spawn_blocking(move || parse(&body))
        .await
        .map_err(|_| api_error(StatusCode::INTERNAL_SERVER_ERROR, "request parsing failed"))??;
    let header_on = headers
        .get("x-strata-seamless")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"));
    let all = std::env::var("STRATA_SEAMLESS").is_ok_and(|m| m.trim().eq_ignore_ascii_case("all"));
    let seam = api.seamless.clone().filter(|_| all || header_on || opted_in);
    let Some(seam) = seam else {
        if base.is_some() {
            return Ok(base_lost("strata_base needs seamless compaction on this server (send X-Strata-Seamless: 1) and a compaction it holds: send the whole history".into()));
        }
        return complete(api, request, messages.to_vec(), None).await;
    };
    let wrapper = json!({ "strata_base": base });
    let seam2 = seam.clone();
    let viewed = tokio::task::spawn_blocking(move || {
        let history = seam2.expand(&wrapper, messages)?;
        seam2.view(&history)
    })
    .await
    .map_err(|_| api_error(StatusCode::INTERNAL_SERVER_ERROR, "seamless view failed"))?;
    match viewed {
        Err(lost) => Ok(base_lost(lost.0)),
        Ok(view) => complete(api, request, view.messages, Some((view.replaced, view.base_key))).await,
    }
}

/// The engine request for a prepared prompt: the output limit and the sampling settings (the Python server's defaults by thinking mode).
pub fn generate_for(request: &mut Request, prompt_ids: Vec<u32>, thinking: bool, available: usize) -> Result<Generate, ApiError> {
    if available == 0 {
        return Err(bad("prompt exceeds the engine context"));
    }
    if [request.max_completion_tokens, request.max_tokens]
        .into_iter()
        .flatten()
        .any(|n| n < -1)
    {
        return Err(bad("invalid output token limit"));
    }
    let max_tokens = request
        .max_completion_tokens
        .filter(|n| *n != 0)
        .or(request.max_tokens)
        .filter(|n| *n > 0)
        .map_or(available, |n| available.min(n as usize));
    if request.top_logprobs.is_some() && !request.logprobs {
        return Err(bad("top_logprobs requires logprobs"));
    }
    Ok(Generate {
        prompt_ids,
        max_tokens,
        temperature: request
            .temperature
            .or(Some(if thinking { 1.0 } else { 0.7 })),
        top_p: request.top_p.or(Some(if thinking { 0.95 } else { 0.8 })),
        top_k: Some(match request.top_k {
            Some(1..=64) => request.top_k.unwrap() as u8,
            Some(_) => 64,
            None => 20,
        }),
        min_p: request.min_p,
        seed: request.seed,
        presence_penalty: request
            .presence_penalty
            .or(Some(if thinking { 0.0 } else { 1.5 })),
        frequency_penalty: request.frequency_penalty,
        repetition_penalty: request.repetition_penalty,
        penalty_last_n: request.penalty_last_n,
        logit_bias: request.logit_bias.take(),
        logprobs: request
            .logprobs
            .then_some(request.top_logprobs.unwrap_or(0)),
        ..Generate::default()
    })
}

pub async fn complete(api: Api, mut request: Request, view: Vec<Value>, seam: Option<(usize, String)>) -> Result<HttpResponse, ApiError> {
    if !api.loaded() {
        return Err(unavailable());
    }
    let tokenizer = api.tokenizer.clone().ok_or(api_error(
        StatusCode::SERVICE_UNAVAILABLE,
        "Qwen4 tokenizer is not loaded",
    ))?;
    // The model name in the request is not checked: the Python server serves whatever name a client sends.
    if request.n.is_some_and(|n| n != 1) || (!request.stream && request.stream_options.is_some()) {
        return Err(bad(
            "expected one choice and stream_options only when streaming",
        ));
    }
    let mut stops = match request.stop.take() {
        Some(Stops::One(stop)) => vec![stop],
        Some(Stops::Many(stops)) => stops,
        None => Vec::new(),
    };
    if stops.len() > 4 || stops.iter().any(|stop| stop.len() > 4096) {
        return Err(bad(
            "stop must contain up to four strings of at most 4096 bytes",
        ));
    }
    stops.retain(|stop| !stop.is_empty());
    let Prepared {
        ids: prompt_ids,
        effort,
        forced,
        tools,
    } = prepare(&tokenizer, &mut request, &view).await?;
    let thinking = effort != "off";
    if thinking && forced.is_some() {
        return Err(bad("forced tool_choice currently requires thinking off")); // TODO(G2): the Python server opens the call after the thinking
    }
    let seam_header = seam.as_ref().map(|(replaced, base)| crate::seamless::header(*replaced, base, prompt_ids.len(), None));
    let available = api.context().saturating_sub(prompt_ids.len());
    let generation = generate_for(&mut request, prompt_ids, thinking, available)?;
    let (events, stop) = submit(&api, &generation)?;
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let response = Completion {
        id: format!(
            "chatcmpl-{:x}-{:x}",
            created.as_nanos(),
            NEXT_ID.fetch_add(1, Ordering::Relaxed)
        ),
        created: created.as_secs(),
        model: api.model,
    };
    let mut reader = Reader {
        tokenizer,
        events,
        stop: Some(stop),
        output: Output::new(thinking, stops, tools),
        utf8: Vec::new(),
        probabilities: VecDeque::new(),
        seen: 0,
    };
    if let Some(opening) = forced {
        reader.output.push(&opening, false);
    }
    if request.stream {
        let (out, rx) = mpsc::channel(8);
        tokio::spawn(stream(
            reader,
            response,
            request.stream_options.is_some_and(|s| s.include_usage),
            out,
        ));
        Ok(with_header(sse_response(ReceiverStream::new(rx)), &seam_header))
    } else {
        let mut answer = String::new();
        let mut reasoning = String::new();
        let mut calls = Vec::new();
        let mut logprobs = Map::new();
        loop {
            let (deltas, done) = reader.next().await?;
            for (delta, entries) in deltas {
                if let (Delta::Text(channel, _), Some(entries)) = (&delta, entries) {
                    let part = logprobs.entry(channel.key()).or_insert_with(|| json!([]));
                    part.as_array_mut().unwrap().extend(entries);
                }
                match delta {
                    Delta::Text(Channel::Content, text) => answer.push_str(&text),
                    Delta::Text(Channel::Reasoning, text) => reasoning.push_str(&text),
                    Delta::Tool(call) => calls.push(response.tool(calls.len(), &call)),
                }
            }
            if let Some((finish, usage)) = done {
                let mut message = json!({"role": "assistant", "content": answer});
                if !reasoning.is_empty() {
                    message["reasoning_content"] = json!(reasoning);
                }
                if !calls.is_empty() {
                    if answer.is_empty() {
                        message["content"] = Value::Null;
                    }
                    message["tool_calls"] = json!(calls);
                }
                let mut choice = json!({"index": 0, "message": message, "finish_reason": finish});
                if request.logprobs {
                    choice["logprobs"] = Value::Object(logprobs);
                }
                return Ok(with_header(json_response(
                    StatusCode::OK,
                    json!({
                        "id": response.id, "created": response.created, "model": response.model.as_ref(),
                        "object": "chat.completion", "usage": usage, "choices": [choice]
                    }),
                ), &seam_header));
            }
        }
    }
}

struct Completion {
    id: String,
    created: u64,
    model: Arc<str>,
}

impl Completion {
    fn tool(&self, index: usize, call: &Call) -> Value {
        json!({"id": format!("call_{}_{index}", &self.id[9..]), "type": "function",
            "function": {"name": call.name, "arguments": call.arguments.to_string()}})
    }

    fn chunk(&self, choices: Value, usage: Option<Value>) -> String {
        let mut value = json!({"id": self.id, "created": self.created, "model": self.model.as_ref(),
            "object": "chat.completion.chunk", "choices": choices});
        if let Some(usage) = usage {
            value["usage"] = usage;
        }
        value.to_string()
    }

    fn delta(&self, delta: Value, finish: Option<&str>, include_usage: bool) -> String {
        self.chunk(
            json!([{"index": 0, "delta": delta, "finish_reason": finish}]),
            include_usage.then_some(Value::Null),
        )
    }
}

async fn stream(
    mut reader: Reader,
    response: Completion,
    include_usage: bool,
    out: mpsc::Sender<Option<String>>,
) {
    let mut opened = false;
    let period = std::time::Duration::from_secs(10);
    let mut heartbeat = tokio::time::interval_at(tokio::time::Instant::now() + period, period);
    heartbeat.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    let mut index = 0;
    loop {
        let result = tokio::select! {
            _ = out.closed() => return,
            _ = heartbeat.tick() => {
                if out.send(None).await.is_err() { return; }
                continue;
            }
            result = reader.next() => result,
        };
        let (deltas, done) = match result {
            Ok(result) => result,
            Err(error) => {
                let _ = out
                    .send(Some(
                        json!({"error": {"type":"server_error","message":error.1}}).to_string(),
                    ))
                    .await;
                return;
            }
        };
        if !opened && (!deltas.is_empty() || done.is_some()) {
            opened = true;
            let role = response.delta(
                json!({"role": "assistant", "content": ""}),
                None,
                include_usage,
            );
            if out.send(Some(role)).await.is_err() {
                return;
            }
        }
        for (delta, entries) in deltas {
            let logprobs = match (&delta, entries) {
                (Delta::Text(channel, _), Some(entries)) => Some(json!({(channel.key()): entries})),
                _ => None,
            };
            let delta = match delta {
                Delta::Text(Channel::Content, text) => json!({"content": text}),
                Delta::Text(Channel::Reasoning, text) => json!({"reasoning_content": text}),
                Delta::Tool(call) => {
                    let mut tool = response.tool(index, &call);
                    tool["index"] = json!(index);
                    index += 1;
                    json!({"tool_calls": [tool]})
                }
            };
            let mut choice = json!({"index": 0, "delta": delta, "finish_reason": null});
            if let Some(logprobs) = logprobs {
                choice["logprobs"] = logprobs;
            }
            if out
                .send(Some(
                    response.chunk(json!([choice]), include_usage.then_some(Value::Null)),
                ))
                .await
                .is_err()
            {
                return;
            }
        }
        if let Some((finish, usage)) = done {
            if out
                .send(Some(response.delta(json!({}), Some(finish), include_usage)))
                .await
                .is_ok()
            {
                if include_usage
                    && out
                        .send(Some(response.chunk(json!([]), Some(usage))))
                        .await
                        .is_err()
                {
                    return;
                }
                let _ = out.send(Some("[DONE]".into())).await;
            }
            return;
        }
    }
}

struct Reader {
    tokenizer: Arc<Tokenizer>,
    events: mpsc::Receiver<Event>,
    stop: Option<oneshot::Sender<()>>,
    output: Output,
    utf8: Vec<u8>,
    probabilities: VecDeque<(String, Value)>,
    /// token events read so far
    seen: usize,
}

type Terminal = (&'static str, Value);
type AnnotatedDelta = (Delta, Option<Vec<Value>>);

impl Reader {
    async fn next(&mut self) -> Result<(Vec<AnnotatedDelta>, Option<Terminal>), ApiError> {
        match self.events.recv().await.ok_or_else(unavailable)? {
            Event::Token {
                id: 248044 | 248046,
                ..
            } => Ok((Vec::new(), None)),
            Event::Token { id, probabilities } => {
                if !self.output.stopped {
                    self.seen += 1;
                }
                let bytes = self.tokenizer.bytes(id).ok_or(api_error(
                    StatusCode::BAD_GATEWAY,
                    "engine returned an invalid token",
                ))?;
                self.utf8.extend_from_slice(bytes);
                let (text, consumed) = decode_prefix(&self.utf8);
                self.utf8.drain(..consumed);
                if let Some(probabilities) =
                    probabilities.filter(|_| !self.output.tool && !self.output.stopped)
                {
                    let alternatives: Vec<_> = probabilities.alternatives.into_iter()
                        .filter_map(|(id, value)| {
                            let bytes = self.tokenizer.bytes(id)?;
                            Some(json!({"token": String::from_utf8_lossy(bytes), "bytes": bytes, "logprob": value}))
                        }).collect();
                    self.probabilities.push_back((text.clone(), json!({
                        "token": text, "bytes": bytes, "logprob": probabilities.logprob, "top_logprobs": alternatives
                    })));
                }
                let deltas = self.output.push(&text, false);
                if self.output.stopped {
                    if let Some(stop) = self.stop.take() {
                        let _ = stop.send(());
                    }
                }
                let deltas = self.annotate(deltas);
                if self.output.tool || self.output.stopped {
                    self.probabilities.clear();
                }
                Ok((deltas, None))
            }
            Event::Done {
                completion_tokens,
                prompt_tokens,
                reused_tokens,
                finish_reason,
            } => {
                if finish_reason == "cancel" && !self.output.stopped {
                    return Err(api_error(
                        StatusCode::BAD_GATEWAY,
                        "engine cancelled generation",
                    ));
                }
                let deltas = self.output.push(&String::from_utf8_lossy(&self.utf8), true);
                // a stop string ends the reply where it was found: the tokens read so far are the reply's (the engine may have made more before the STOP arrived)
                let completion_tokens = if self.output.stopped { self.seen } else { completion_tokens };
                let finish = if self.output.calls > 0 {
                    "tool_calls"
                } else if self.output.truncated {
                    "length"
                } else if self.output.stopped || finish_reason != "length" {
                    "stop"
                } else {
                    "length"
                };
                Ok((
                    self.annotate(deltas),
                    Some((
                        finish,
                        json!({
                            "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens,
                            "prompt_tokens_details": {"cached_tokens": reused_tokens}
                        }),
                    )),
                ))
            }
            Event::Error { message } => Err(api_error(StatusCode::BAD_GATEWAY, message)),
        }
    }
    fn annotate(&mut self, deltas: Vec<Delta>) -> Vec<AnnotatedDelta> {
        deltas
            .into_iter()
            .map(|delta| {
                let entries = match &delta {
                    Delta::Text(_, text) => self.take_probabilities(text),
                    Delta::Tool(_) => None,
                };
                (delta, entries)
            })
            .collect()
    }

    // Delimiters and stop holdback can consume source tokens without emitting them.
    // Attach entries only when their decoded pieces spell the entire outgoing delta.
    fn take_probabilities(&mut self, text: &str) -> Option<Vec<Value>> {
        if self.probabilities.is_empty() {
            return None;
        }
        let mut source = String::new();
        let mut offsets = Vec::new();
        for (piece, _) in &self.probabilities {
            offsets.push(source.len());
            source.push_str(piece);
        }
        for (offset, _) in source.match_indices(text) {
            if let Some(start) = offsets.iter().position(|&n| n == offset) {
                let stop = offset + text.len();
                let end = if stop == source.len() {
                    Some(offsets.len())
                } else {
                    offsets.iter().position(|&n| n == stop)
                };
                if let Some(end) = end {
                    return Some(
                        self.probabilities
                            .drain(..end)
                            .skip(start)
                            .map(|(_, value)| value)
                            .collect(),
                    );
                }
            }
        }
        self.probabilities.clear();
        None
    }
}

fn decode_prefix(bytes: &[u8]) -> (String, usize) {
    let mut consumed = 0;
    let mut text = String::new();
    while consumed < bytes.len() {
        match std::str::from_utf8(&bytes[consumed..]) {
            Ok(valid) => {
                text.push_str(valid);
                consumed = bytes.len();
            }
            Err(error) => {
                let end = consumed + error.valid_up_to();
                text.push_str(std::str::from_utf8(&bytes[consumed..end]).unwrap());
                consumed = end;
                if let Some(length) = error.error_len() {
                    text.push('\u{fffd}');
                    consumed += length;
                } else {
                    break;
                }
            }
        }
    }
    (text, consumed)
}

#[derive(Clone, Copy)]
enum Channel {
    Reasoning,
    Content,
}

impl Channel {
    fn key(self) -> &'static str {
        match self {
            Self::Reasoning => "reasoning_content",
            Self::Content => "content",
        }
    }
}

enum Delta {
    Text(Channel, String),
    Tool(Call),
}

struct Call {
    name: String,
    arguments: Value,
}

struct Output {
    buffer: String,
    channel: Channel,
    tool: bool,
    parse_tools: bool,
    tools: Arc<Vec<Value>>,
    stops: Vec<String>,
    stopped: bool,
    calls: usize,
    /// the newlines right after `</think>` or a finished call are not part of the answer (the Python parser's `lead`)
    lead: bool,
    /// the turn ended inside a call: it is dropped from the answer and the finish reason is `length`
    truncated: bool,
}

impl Output {
    fn new(thinking: bool, stops: Vec<String>, tools: Arc<Vec<Value>>) -> Self {
        Self {
            buffer: String::new(),
            channel: if thinking {
                Channel::Reasoning
            } else {
                Channel::Content
            },
            tool: false,
            parse_tools: !tools.is_empty(),
            tools,
            stops,
            stopped: false,
            calls: 0,
            lead: false,
            truncated: false,
        }
    }

    fn push(&mut self, text: &str, end: bool) -> Vec<Delta> {
        let mut deltas = Vec::new();
        if self.stopped {
            return deltas;
        }
        self.buffer.push_str(text);
        loop {
            if self.tool {
                if let Some(close) = self.buffer.find(CALL_END) {
                    if let Some(call) = parse_call(&self.buffer[..close], &self.tools) {
                        self.calls += 1;
                        deltas.push(Delta::Tool(call));
                    } else {
                        deltas.push(Delta::Text(
                            self.channel,
                            format!("{CALL}{}", &self.buffer[..close + CALL_END.len()]),
                        ));
                    }
                    self.buffer.drain(..close + CALL_END.len());
                    self.tool = false;
                    self.lead = true;
                    continue;
                }
                if end {
                    self.truncated = true;
                    self.buffer.clear();
                }
                break;
            }
            if self.lead && matches!(self.channel, Channel::Content) {
                let stripped = self.buffer.trim_start_matches('\n').len();
                let cut = self.buffer.len() - stripped;
                self.buffer.drain(..cut);
                if self.buffer.is_empty() {
                    break;
                }
                self.lead = false;
            }
            // `<think>` is plain text wherever it appears (the prompt already opened the thinking); `</think>` ends the reasoning only while
            // reasoning (the Python parser's stray-tag rule for a second one in the answer is not ported: it is kept as text here)
            let mut markers: Vec<(usize, &str)> = Vec::new();
            if matches!(self.channel, Channel::Reasoning) {
                markers.push((1, THINK_END));
            }
            if self.parse_tools {
                markers.push((2, CALL));
            }
            if matches!(self.channel, Channel::Content) {
                markers.extend(self.stops.iter().map(|s| (3, s.as_str())));
            }
            let found = markers
                .iter()
                .filter_map(|(kind, marker)| self.buffer.find(marker).map(|index| (index, *kind, marker.len())))
                .min();
            if let Some((start, kind, length)) = found {
                // the newlines before a call are dropped (a streamed answer and a whole one must agree, so they are held back until it is known)
                let before = if kind == 2 && matches!(self.channel, Channel::Content) { self.buffer[..start].trim_end_matches('\n') } else { &self.buffer[..start] };
                if !before.is_empty() {
                    deltas.push(Delta::Text(self.channel, before.into()));
                }
                self.buffer.drain(..start + length);
                match kind {
                    1 => {
                        self.channel = Channel::Content;
                        self.lead = true;
                    }
                    2 if self.parse_tools => self.tool = true,
                    _ => {
                        self.buffer.clear();
                        self.stopped = true;
                        break;
                    }
                }
                continue;
            }
            let held = if end {
                0
            } else {
                markers
                    .iter()
                    .map(|(_, marker)| *marker)
                    .flat_map(|marker| {
                        marker
                            .char_indices()
                            .skip(1)
                            .map(move |(n, _)| &marker[..n])
                    })
                    .filter(|prefix| self.buffer.ends_with(prefix))
                    .map(str::len)
                    .max()
                    .unwrap_or(0)
            };
            let mut held = held;
            if !end && self.parse_tools && matches!(self.channel, Channel::Content) {
                held += self.buffer[..self.buffer.len() - held].len() - self.buffer[..self.buffer.len() - held].trim_end_matches('\n').len();
            }
            let emit = self.buffer.len() - held;
            if emit > 0 {
                deltas.push(Delta::Text(
                    self.channel,
                    self.buffer.drain(..emit).collect(),
                ));
            }
            break;
        }
        deltas
    }
}

fn parse_call(body: &str, tools: &[Value]) -> Option<Call> {
    let (name, mut params) = body.trim().strip_prefix("<function=")?.split_once('>')?;
    let name = name.trim();
    let schema = tools
        .iter()
        .map(tool_function)
        .find(|tool| tool["name"] == name)?;
    let mut args = Map::new();
    loop {
        params = params.trim_start();
        if params.trim_end() == "</function>" {
            break;
        }
        let (key, tail) = params.strip_prefix("<parameter=")?.split_once('>')?;
        let (raw, rest) = tail.split_once("</parameter>")?;
        params = rest;
        let raw = raw.strip_prefix('\n').unwrap_or(raw);
        let raw = raw.strip_suffix('\n').unwrap_or(raw);
        let key = key.trim();
        let is_string = schema["parameters"]["properties"][key]["type"] == "string";
        let value = if is_string {
            Value::String(raw.into())
        } else {
            serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.into()))
        };
        args.insert(key.into(), value);
    }
    Some(Call {
        name: name.into(),
        arguments: Value::Object(args),
    })
}

#[cfg(test)]
#[test]
#[ignore = "requires the Q6 pack and the pinned Python oracle"]
fn qwen4_prompt_oracle() {
    #[derive(Deserialize)]
    struct Fixture {
        request: Request,
        rendered: String,
        ids: Vec<u32>,
        decoded: Vec<u8>,
    }

    let pack = std::env::var_os("STRATA_API_TOKENIZER").unwrap();
    let tokenizer = Tokenizer::load(std::path::Path::new(&pack)).unwrap();
    let fixture = std::env::var_os("STRATA_API_PROMPT_ORACLE").unwrap();
    let fixtures: Vec<Fixture> = serde_json::from_slice(&std::fs::read(fixture).unwrap()).unwrap();
    for (index, fixture) in fixtures.into_iter().enumerate() {
        let request = fixture.request;
        let opts = request.chat_template_kwargs;
        let effort = opts.effort(request.reasoning_effort.as_ref()).unwrap();
        let rendered = prompt::render(
            &tokenizer,
            &request.messages,
            &request.tools,
            effort,
            opts.preserve_thinking.unwrap_or(true),
        )
        .unwrap();
        assert_eq!(rendered.text, fixture.rendered, "prompt {index}");
        let encoded = tokenizer.encode(&rendered.text, &rendered.plain);
        assert_eq!(encoded, fixture.ids, "token IDs {index}");
        let decoded: Vec<_> = encoded
            .into_iter()
            .flat_map(|id| tokenizer.bytes(id).unwrap().iter().copied())
            .collect();
        assert_eq!(decoded, fixture.decoded, "decoded bytes {index}");
    }
}
