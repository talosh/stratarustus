use crate::{markup, structured};
use crate::prompt::{self, Message};
use crate::seamless::{History, Seamless};
use crate::tokenizer::Tokenizer;
use crate::{
    api_error,     json_response, sse_response, submit_pass, unavailable, Api, ApiError, Event, Generate, HttpResponse, Turn,
};
use hyper::StatusCode;
use serde::Deserialize;
use serde_json::{json, Map, Value};
use crate::toolparse::{py_dumps, Call, Ev, Parser};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::{mpsc, oneshot};
use tokio_stream::wrappers::ReceiverStream;

#[path = "responses_api.rs"]
pub mod responses_api;
#[path = "messages_api.rs"]
pub mod messages_api;

const THINK_END: &str = "</think>";
/// What the model is made to write when its thinking reaches the budget (serve/server_parts/base.py `REASONING_WRAP_UP`).
const REASONING_WRAP_UP: &str = "\n\nI have thought about this long enough; time to give my answer.\n</think>\n\n";
/// A run of one token this long is a degenerate output, not an answer (`repeat_stop_tokens`, #606).
const REPEAT_STOP_TOKENS: usize = 256;
/// No progress chunk for the last tokens of a prompt read (`PP_DONE_TAIL`).
const PP_DONE_TAIL: usize = 64;
/// The smallest max_tokens that gets the answer-room budget, and the answer's least reserve (ANSWER_ROOM_MIN_CAP, ANSWER_RESERVE_MIN).
const ANSWER_ROOM_MIN_CAP: usize = 1024;
const ANSWER_RESERVE_MIN: usize = 512;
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
    reasoning: Option<Value>,
    chat_template_kwargs: Option<Value>,
    max_tokens: Option<Value>,
    max_completion_tokens: Option<Value>,
    #[serde(default)]
    stream: bool,
    stream_options: Option<StreamOptions>,
    stop: Option<Stops>,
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
    /// every other field: most are ignored, as the Python server does
    #[serde(flatten)]
    extra: Map<String, Value>,
    /// a 400 the Python server raises after the token limits (a logit_bias this engine cannot do, a bad stop, a sampling field of the wrong type): kept
    /// until `generate_for` has checked the limits, so that a request with two faults gets the message Python gives
    #[serde(skip)]
    late: Option<String>,
    /// `response_format`: the answer is checked before it is delivered
    #[serde(skip)]
    check: Option<structured::Check>,
    /// the tools the conversation called and the request does not list: a call of one is a call (`with_history_tools`)
    #[serde(skip)]
    history: Vec<String>,
    /// tools that can be called without being in the prompt's list (Anthropic: deferred ones, and those added in the conversation)
    #[serde(skip)]
    callable: Vec<String>,
    /// a prompt that no later request extends by itself (live text): its encoding is not kept
    #[serde(skip)]
    passing: bool,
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
fn choose_tool(choice: Option<&Value>, tools: &[Value], callable: &[String]) -> Option<String> {
    // a set, as in Python: two tools of one name are one name
    let names: Vec<&str> = tools.iter().filter_map(|tool| tool_function(tool)["name"].as_str()).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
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
        "named" if name.is_some_and(|name| names.contains(&name) || callable.iter().any(|c| c == name)) => Some(format!("{CALL}\n<function={}>\n", name.unwrap())),
        _ => None,
    }
}

/// `tool_choice` "none" (a word, or an object of that type): no tools are offered.
fn no_tools(choice: Option<&Value>) -> bool {
    choice.is_some_and(|c| *c == "none" || c.get("type").is_some_and(|t| t == "none"))
}

/// Python `repr` of a JSON value, for the error text of a bad budget.
pub fn py_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".into(),
        Value::Bool(b) => if *b { "True" } else { "False" }.into(),
        Value::Number(n) => n.to_string(),
        Value::String(text) => {
            let quote = if text.contains('\'') && !text.contains('"') { '"' } else { '\'' };
            let mut out = String::from(quote);
            for c in text.chars() {
                match c {
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    c if c == quote => {
                        out.push('\\');
                        out.push(c)
                    }
                    c => out.push(c),
                }
            }
            out.push(quote);
            out
        }
        Value::Array(items) => format!("[{}]", items.iter().map(py_repr).collect::<Vec<_>>().join(", ")),
        Value::Object(map) => format!("{{{}}}", map.iter().map(|(k, v)| format!("{}: {}", py_repr(&Value::String(k.clone())), py_repr(v))).collect::<Vec<_>>().join(", ")),
    }
}

/// The request's own thinking budget (Python `reasoning_budget`): `reasoning_budget_tokens`, else the first of the other names that is set;
/// a whole number, 0 or less meaning none. A 400 for anything else.
fn explicit_budget(extra: &Map<String, Value>) -> Result<Option<usize>, ApiError> {
    let mut value = extra.get("reasoning_budget_tokens").filter(|v| !v.is_null());
    for alias in ["thinking_token_budget", "thinking_budget", "thinking_budget_tokens"] {
        if value.is_none() {
            value = extra.get(alias).filter(|v| !v.is_null());
        }
    }
    let Some(value) = value else { return Ok(default_budget()) };
    let whole = match value {
        Value::Number(n) => n.as_i64().or_else(|| n.as_f64().filter(|f| f.fract() == 0.0 && f.abs() < 9e18).map(|f| f as i64)),
        _ => None,
    };
    let Some(whole) = whole else {
        return Err(bad(format!("reasoning_budget_tokens={}: expected a whole number of tokens (0: no budget)", py_repr(value))));
    };
    Ok((whole > 0).then_some(whole as usize))
}

/// Python truthiness of a JSON value (`bool(req.get(..))`)
fn truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|f| f != 0.0),
        Some(Value::String(text)) => !text.is_empty(),
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::Object(map)) => !map.is_empty(),
    }
}

/// `answer_room` (the run config's switch, default on): STRATA_API_ANSWER_ROOM=0 turns the answer-room budget off.
/// `repeat_stop_tokens` of the config; 0 turns it off.
fn repeat_stop() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| match std::env::var("STRATA_API_REPEAT_STOP").ok().and_then(|n| n.parse().ok()) {
        Some(0) => usize::MAX,
        Some(n) => n,
        None => REPEAT_STOP_TOKENS,
    })
}

fn fit_max_tokens() -> bool {
    std::env::var("STRATA_API_FIT").as_deref() != Ok("0")
}

/// The thinking budget of a request that names none: the shared Chat setting, else the config's `reasoning_budget_tokens`.
fn default_budget() -> Option<usize> {
    let shared = crate::settings::shared_get("reasoning_budget_tokens").and_then(|b| b.as_u64());
    shared.or_else(|| std::env::var("STRATA_API_THINKING_BUDGET").ok()?.parse().ok()).filter(|b| *b > 0).map(|b| b as usize)
}

fn answer_room() -> bool {
    !matches!(std::env::var("STRATA_API_ANSWER_ROOM").as_deref(), Ok("0" | "off" | "false"))
}

/// The most thinking tokens a reply may write before it is closed (Python `_run`): the request's budget, or, when it has none and max_tokens is
/// large enough, whatever leaves the answer a quarter of max_tokens; never so large that the answer has no room (#984).
fn thinking_budget(explicit: Option<usize>, max_new: usize, answer_room: bool) -> Option<usize> {
    let reserve = |m: usize| (ANSWER_RESERVE_MIN.max(m / 4)).min(m / 2);
    let mut budget = explicit;
    if budget.is_none() && answer_room && max_new >= ANSWER_ROOM_MIN_CAP {
        budget = Some(max_new - reserve(max_new));
    }
    budget.map(|b| if max_new > 0 && b > max_new - reserve(max_new) { (max_new - reserve(max_new)).max(1) } else { b })
}

/// What a request becomes before the engine is touched: the prompt token ids and the settings that shaped them.
/// `complete` and the `--prepare` oracle mode both call this, so the oracle checks the code that serves.
pub struct Prepared {
    pub ids: Vec<u32>,
    pub effort: &'static str,
    pub forced: Option<String>,
    pub tools: Arc<Vec<Value>>,
    /// the request's pictures: their combined embeddings file and keys (the `GENI` line); the file goes when the reply ends
    pub pictures: Option<Arc<crate::vision::Embeddings>>,
}

/// The engine's turn, for the picture reader: the reader and the engine must not run on the GPU at the same time (a picture encoded during a running
/// request left that request stuck reading its prompt), so a picture takes its turn in the same queue as the requests. Python `_turn`.
async fn take_turn(api: &Api) -> Result<tokio::sync::OwnedSemaphorePermit, ApiError> {
    let wait = crate::queue_wait();
    match tokio::time::timeout(wait, api.slot.clone().acquire_owned()).await {
        Ok(Ok(permit)) => Ok(permit),
        _ => Err(api_error(StatusCode::TOO_MANY_REQUESTS, crate::QUEUE_LATE)),
    }
}

/// The pictures of `sources` read by the reader (downloads first, outside the turn: a slow server held every other request for as long as it took).
async fn read_pictures(api: &Api, sources: &[String]) -> Result<Vec<crate::vision::Encoded>, ApiError> {
    let Some(vision) = api.vision.clone() else {
        return Err(bad("this server was started without the vision encoder (run setup again and choose 'vision'), so it cannot read images"));
    };
    let mut datas = Vec::with_capacity(sources.len());
    for source in sources {
        datas.push(crate::vision::load(source).await.map_err(bad)?);
    }
    let _turn = take_turn(api).await?;
    vision.encode_all(datas).await.map_err(bad)
}

/// A picture a tool returned (Claude Code's Read of an image file) that this server cannot read - it has no image encoder, or the reader refuses
/// that picture - becomes a short note in its place instead of a 400: clients resend the whole history every turn, so one unreadable tool picture
/// would fail every later request of the conversation. A picture the user sends keeps the 400. (Python `_unreadable_tool_pictures`.)
async fn leave_out_unreadable_tool_pictures(api: Option<&Api>, messages: &mut [Value]) {
    for message in messages.iter_mut() {
        if message["role"] != "tool" {
            continue;
        }
        let Some(parts) = message.get_mut("content").and_then(Value::as_array_mut) else { continue };
        for part in parts.iter_mut() {
            if part["type"] != "image" {
                continue;
            }
            let source = part["source"].as_str().unwrap_or_default().to_string();
            let why = match api {
                Some(api) if api.vision.is_some() => read_pictures(api, std::slice::from_ref(&source)).await.err().map(|e| e.1.to_string()),
                _ => Some("this server has no image encoder".to_string()),
            };
            if let Some(why) = why {
                eprintln!("[strata] a picture a tool returned was left out of the prompt: {why}");
                *part = json!({"type": "text", "text": format!("[image omitted: {why}]")});
            }
        }
    }
}

/// A picture part whose source is a file of this computer.
fn is_local_picture(part: &Value) -> bool {
    part["type"] == "image" && !part["source"].as_str().is_some_and(|s| ["data:", "http://", "https://"].iter().any(|p| s.starts_with(p)))
}

/// One `<|image_pad|>` per picture becomes one per image token, and the pictures' embeddings go into one file.
async fn expand_pictures(api: &Api, tokenizer: &Tokenizer, ids: Vec<u32>, images: &[String]) -> Result<(Vec<u32>, Option<Arc<crate::vision::Embeddings>>), ApiError> {
    if images.is_empty() {
        return Ok((ids, None));
    }
    let encoded = read_pictures(api, images).await?;
    let id = |t: &str| tokenizer.token_id(t).ok_or_else(|| bad(format!("the tokenizer has no {t}")));
    let pad = id(if tokenizer.nemo { crate::nemo::IMG } else { "<|image_pad|>" })?;
    // NemoChonk: the picture's grid row by row, [IMG_BREAK] behind each row and [IMG_END] behind the last
    let grid = if tokenizer.nemo { Some((id("[IMG_BREAK]")?, id("[IMG_END]")?)) } else { None };
    let mut out = Vec::with_capacity(ids.len() + encoded.iter().map(|e| e.tokens).sum::<usize>());
    let mut k = 0;
    for id in ids {
        if id == pad {
            let Some(e) = encoded.get(k) else { return Err(bad("the prompt and its images do not match")) };
            match grid {
                Some((brk, end)) => {
                    for _ in 0..e.tokens / e.nx.max(1) {
                        out.extend(std::iter::repeat_n(pad, e.nx));
                        out.push(brk);
                    }
                    *out.last_mut().expect("rows") = end;
                }
                None => out.extend(std::iter::repeat_n(pad, e.tokens)),
            }
            k += 1;
        } else {
            out.push(id);
        }
    }
    if k != encoded.len() {
        return Err(bad("the prompt and its images do not match"));
    }
    let pictures = api.vision.as_ref().expect("vision").combine(&encoded).map_err(bad)?;
    Ok((out, Some(Arc::new(pictures))))
}

pub async fn prepare(tokenizer: &Arc<Tokenizer>, request: &mut Request, view: &[Value], api: Option<&Api>) -> Result<Prepared, ApiError> {
    let mut clock = std::time::Instant::now();
    let mut view = view.to_vec();
    lap("  prepare: copy of the view", &mut clock);
    if api.is_some_and(|a| a.foreign) && view.iter().filter_map(|m| m["content"].as_array()).flatten().any(is_local_picture) {
        return Err(bad("a web page of another origin cannot have a file on this computer read as an image: send it as a data: URL (or add the page's origin to the config's trusted_origins)"));
    }
    if view.iter().any(|m| m["role"] == "tool" && m["content"].as_array().is_some_and(|p| p.iter().any(|x| x["type"] == "image"))) {
        leave_out_unreadable_tool_pictures(api, &mut view).await;
    }
    request.messages = serde_json::from_value(Value::Array(view)).map_err(|_| bad("unsupported message (role, content or tool call)"))?;
    lap("  prepare: typed messages", &mut clock);
    if no_tools(request.tool_choice.as_ref()) {
        request.tools.clear();
    }
    for tool in &request.tools {
        if !tool_function(tool)["name"].as_str().is_some_and(|name| !name.is_empty()) {
            return Err(bad("expected a named function tool"));
        }
    }
    let forced = choose_tool(request.tool_choice.as_ref(), &request.tools, &request.callable).map(|f| if tokenizer.nemo { crate::nemo::opening(&f) } else { f });
    let effort = prompt::template_effort(crate::dialect::current(), request.reasoning_effort.as_ref(), request.reasoning.as_ref(), request.chat_template_kwargs.as_ref(), &py_repr).map_err(bad)?;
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
    let keep = !request.passing;
    let (mut ids, images) = tokio::task::spawn_blocking(move || {
        let mut clock = std::time::Instant::now();
        let mut prompt = prompt::render(
            &encode_with,
            &messages,
            &prompt_tools,
            effort,
            preserve,
        )?;
        lap("  prepare: render to text", &mut clock);
        if let Some(opening) = opening {
            prompt.text.push_str(&opening);
        }
        let ids = encode_with.encode_prompt(&prompt.text, &prompt.plain, keep);
        lap("  prepare: encode", &mut clock);
        Ok::<(Vec<u32>, Vec<String>), &'static str>((ids, prompt.images))
    })
    .await
    .map_err(|_| api_error(StatusCode::INTERNAL_SERVER_ERROR, "prompt encoding failed"))?
    .map_err(bad)?;
    let mut pictures = None;
    if !images.is_empty() {
        let Some(api) = api else { return Err(bad("pictures need the running server")) };
        (ids, pictures) = expand_pictures(api, tokenizer, ids, &images).await?;
    }
    Ok(Prepared {
        ids,
        effort,
        forced,
        tools,
        pictures,
    })
}

/// The Python server's `check_request_sampling` and the rules its `sampling_keys` applies after it: a sampling field is a number (an int or a float, never
/// a bool) or, for top_k, penalty_last_n and seed, an integer (never a bool or a float); some clients send numbers as strings, which are read; anything else
/// is a 400 that names the field. Ranges are not checked here: a seed or window of 0 or less is unset, a negative top_k is the engine's own 64, and the rest
/// reach the engine as they are (`Generate::command` leaves out what the engine's defaults already say).
fn check_request_sampling(object: &mut Map<String, Value>) -> Result<(), String> {
    if object.get("repeat_penalty").is_some_and(|v| !v.is_null()) && object.get("repetition_penalty").is_none_or(Value::is_null) {
        object.insert("repetition_penalty".into(), object["repeat_penalty"].clone());
    }
    if let Some(window) = object.get("repeat_last_n").and_then(Value::as_i64).filter(|n| *n > 0 && !object["repeat_last_n"].is_boolean()) {
        if object.get("penalty_last_n").is_none_or(Value::is_null) {
            object.insert("penalty_last_n".into(), window.into());
        }
    }
    for (key, integer) in [
        ("temperature", false), ("top_p", false), ("min_p", false), ("presence_penalty", false), ("frequency_penalty", false), ("repetition_penalty", false),
        ("top_k", true), ("penalty_last_n", true), ("seed", true),
    ] {
        let Some(value) = object.get(key).filter(|v| !v.is_null()).cloned() else { continue };
        let what = if integer { "an integer" } else { "a number" };
        let mut value = value;
        if let Value::String(text) = &value {
            if !text.trim().is_empty() {
                let text = text.trim();
                let number: f64 = text.parse().map_err(|_| format!("{key}: {what}"))?;
                if !number.is_finite() {
                    return Err(format!("{key}: {what}"));
                }
                let whole = text.strip_prefix(['+', '-']).unwrap_or(text).bytes().all(|b| b.is_ascii_digit());
                value = if whole {
                    text.parse::<i64>().map(Value::from).or_else(|_| text.parse::<u64>().map(Value::from)).map_err(|_| format!("{key}: {what}"))?
                } else if integer {
                    if number != number.trunc() {
                        return Err(format!("{key}: {what}"));
                    }
                    Value::from(number as i64)
                } else {
                    Value::from(number)
                };
            }
        }
        let ok = match &value {
            Value::Number(n) if integer => n.is_i64() || n.is_u64(),
            Value::Number(_) => true,
            _ => false,
        };
        if !ok {
            return Err(format!("{key}: {what}"));
        }
        if integer {
            let n = value.as_i64().unwrap_or(i64::MAX);
            match key {
                "top_k" => value = Value::from(n.clamp(0, 1000)),
                _ if n <= 0 => {
                    object.remove(key);
                    continue;
                }
                _ => {}
            }
        } else if value.as_f64().is_some_and(|f| !f.is_finite()) {
            return Err(format!("{key}: a finite number"));
        }
        object.insert(key.into(), value);
    }
    Ok(())
}

/// The rest of the Python server's request reading that is lenient or has its own message: `stream` is whatever is truthy; `stream_options` counts only as an
/// object with a truthy `include_usage`; `n` and `user` are ignored; `stop` (or Anthropic's `stop_sequences`) is a string or up to four strings (a list of any
/// length for `stop_sequences`), the empty ones dropped; `logprobs` is `true` (with `top_logprobs` 0..20, anything else 0) or a whole number from 0 (the
/// legacy form), and nothing else asks for them; `logit_bias` is `logit_bias.normalize`.
fn check_request_shapes(object: &mut Map<String, Value>, bias: std::collections::BTreeMap<u32, f64>) -> Option<String> {
    let mut late: Option<String> = None;
    fn truthy(v: &Value) -> bool {
        match v {
            Value::Null => false,
            Value::Bool(b) => *b,
            Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
            Value::String(s) => !s.is_empty(),
            Value::Array(a) => !a.is_empty(),
            Value::Object(o) => !o.is_empty(),
        }
    }
    let stream = object.get("stream").is_some_and(truthy);
    object.insert("stream".into(), stream.into());
    let usage = object.get("stream_options").and_then(Value::as_object).is_some_and(|o| o.get("include_usage").is_some_and(truthy));
    match object.get("stream_options").map(Value::is_object) {
        Some(true) => {
            object.insert("stream_options".into(), json!({ "include_usage": usage }));
        }
        _ => {
            object.remove("stream_options");
        }
    }
    object.remove("n");
    object.remove("user");

    // stop_strings (server_parts/core.py)
    let stop = match (object.remove("stop").filter(|v| !v.is_null()), object.remove("stop_sequences").filter(|v| !v.is_null())) {
        (Some(stop), _) => {
            let list = match stop {
                Value::String(one) => vec![Value::String(one)],
                Value::Array(list) => list,
                _ => Vec::from([Value::Null]),
            };
            if !list.iter().all(Value::is_string) {
                late = Some("stop must be a string or a list of strings".into());
                Vec::new()
            } else if list.len() > 4 {
                late = Some("stop takes at most 4 strings".into());
                Vec::new()
            } else {
                list
            }
        }
        (None, Some(Value::Array(list))) if list.iter().all(Value::is_string) => list,
        (None, Some(_)) => {
            late = Some("stop_sequences must be a list of strings".into());
            Vec::new()
        }
        (None, None) => Vec::new(),
    };
    let stop_error = late.take();
    object.insert("stop".into(), Value::Array(stop.into_iter().filter(|s| s.as_str() != Some("")).collect()));

    // core.top_logprobs
    let k = match object.remove("logprobs") {
        Some(Value::Bool(true)) => Some(match object.get("top_logprobs") {
            Some(Value::Number(n)) if n.is_i64() || n.is_u64() => n.as_i64().unwrap_or(i64::MAX).clamp(0, 20),
            _ => 0,
        }),
        Some(Value::Number(n)) if n.is_i64() || n.is_u64() => n.as_i64().filter(|n| *n >= 0).map(|n| n.min(20)),
        _ => None,
    };
    object.insert("logprobs".into(), k.is_some().into());
    object.insert("top_logprobs".into(), k.map_or(Value::Null, Value::from));

    // logit_bias: Python checks the shape at the start (`normalize_logit_bias`, called by `parse`) and that the engine can do it after the token limits
    object.remove("logit_bias");
    if !bias.is_empty() {
        if !crate::engine::info_lines().iter().any(|line| line.split_whitespace().any(|w| w == "logit_bias=1")) {
            // (Python raises this before the stop check)
            late = Some("logit_bias: this engine does not support token biases; use a supporting CUDA/HIP build".into());
        } else {
            object.insert("logit_bias".into(), Value::Object(bias.into_iter().map(|(id, b)| (id.to_string(), json!(b))).collect()));
        }
    }
    late.or(stop_error)
}

/// the model's vocabulary size for `logit_bias` (the tokenizer's token count, set when it is loaded)
pub static VOCAB_FOR_BIAS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// `logit_bias._normalize`: an object of token id -> bias, or a list of [token id, bias] pairs (where `false` bans); token ids are digits (a string or an
/// integer), unique and inside the vocabulary; biases are finite numbers from -100 to 100.
fn normalize_logit_bias(value: &Value, vocab: usize) -> Result<std::collections::BTreeMap<u32, f64>, String> {
    let entries: Vec<(Value, Value)> = match value {
        Value::Object(o) => o.iter().map(|(k, v)| (Value::String(k.clone()), v.clone())).collect(),
        Value::Array(list) => {
            let mut out = Vec::with_capacity(list.len());
            for entry in list {
                match entry.as_array().map(Vec::as_slice) {
                    Some([token, bias]) => out.push((token.clone(), bias.clone())),
                    _ => return Err("logit_bias: each entry must be [token_id, bias]".into()),
                }
            }
            out
        }
        _ => return Err("logit_bias: expected an object or a list of [token_id, bias] pairs".into()),
    };
    let pairs = value.is_array();
    let mut out = std::collections::BTreeMap::new();
    for (token, bias) in entries {
        let digits = match &token {
            Value::String(text) => text.clone(),
            Value::Number(n) if n.is_i64() || n.is_u64() => n.to_string(),
            _ => return Err("logit_bias: token IDs must be non-negative integers".into()),
        };
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return Err("logit_bias: token IDs must be non-negative integers".into());
        }
        let trimmed = digits.trim_start_matches('0');
        let id = if trimmed.len() > 10 { u64::MAX } else { trimmed.parse::<u64>().unwrap_or(0) };
        if id > 2147483647 || (vocab > 0 && id >= vocab as u64) {
            return Err("logit_bias: token ID outside the model vocabulary".into());
        }
        let id = id as u32;
        if out.contains_key(&id) {
            return Err("logit_bias: duplicate token ID".into());
        }
        let bias = if pairs && bias == Value::Bool(false) { json!(-100.0) } else { bias };
        let ok = match &bias {
            Value::Number(n) => n.as_f64().filter(|b| b.is_finite() && (-100.0..=100.0).contains(b)),
            _ => None,
        };
        let Some(b) = ok else {
            return Err("logit_bias: biases must be finite numbers between -100 and 100; false is a pair-list ban".into());
        };
        out.insert(id, b);
    }
    if vocab > 0 && out.values().filter(|b| **b == -100.0).count() == vocab {
        return Err("logit_bias: cannot ban the entire vocabulary".into());
    }
    Ok(out)
}

pub struct Parsed {
    pub request: Request,
    pub messages: Arc<Vec<Value>>,
    base: Option<Value>,
    opted_in: bool,
}

/// The body of a chat request -> typed settings, the normalised whole history, and the seamless fields. Runs off the async threads.
/// `STRATA_API_TIMING=1`: one stderr line per stage of the request path (parse, normalise, seamless view, prepare), for finding where a long history spends its time.
pub fn timing_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("STRATA_API_TIMING").is_ok_and(|v| !v.is_empty() && v != "0"))
}

/// Print the time since `*since` under `label` and restart the clock.
pub fn lap(label: &str, since: &mut std::time::Instant) {
    if timing_on() {
        eprintln!("[timing] {label}: {:.1} ms", since.elapsed().as_secs_f64() * 1e3);
        *since = std::time::Instant::now();
    }
}

/// The thinking level of a request that names none: the run config's (`runconfig`), as a `reasoning_effort` word.
/// The Chat settings shared with other apps come first.
fn default_effort() -> Option<String> {
    crate::settings::shared_get("reasoning_effort").and_then(|v| v.as_str().map(String::from)).or_else(|| config_effort().map(String::from))
}

fn config_effort() -> Option<&'static str> {
    static LEVEL: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    LEVEL.get_or_init(|| std::env::var("STRATA_API_EFFORT").ok().filter(|v| !v.is_empty())).as_deref()
}

/// The settings of a request whose messages are taken out, its tools in the template's flat form.
fn typed(mut object: Map<String, Value>) -> Result<Request, ApiError> {
    let bias = match object.remove("logit_bias").filter(|v| !v.is_null()) {
        Some(value) => normalize_logit_bias(&value, VOCAB_FOR_BIAS.load(std::sync::atomic::Ordering::Relaxed)).map_err(bad)?,
        None => Default::default(),
    };
    typed_with(object, bias)
}

fn typed_with(mut object: Map<String, Value>, bias: std::collections::BTreeMap<u32, f64>) -> Result<Request, ApiError> {
    let mut late = check_request_shapes(&mut object, bias);
    if let Err(message) = check_request_sampling(&mut object) {
        // the request is refused (when its turn comes), so the sampling fields are not read; what is left must still read for the typed request
        for key in ["temperature", "top_p", "top_k", "min_p", "seed", "presence_penalty", "frequency_penalty", "repetition_penalty", "penalty_last_n"] {
            object.remove(key);
        }
        late = late.or(Some(message));
    }
    // an engine without the Loop runs one pass: any other number is a 400 (`validate_loop_request`)
    if let Some(passes) = object.get("loop_passes").filter(|p| !p.is_null() && p.as_f64() != Some(1.0) && **p != true) {
        late = late.or(Some(format!("loop_passes: engine was started without --loop-adapter (only 1 is valid, got {})", py_repr(passes))));
    }
    let mut request: Request = serde_json::from_value(Value::Object(object)).map_err(|_| bad("invalid request body"))?;
    request.late = late;
    Ok(request)
}

/// The name the reply carries; a 404 when the request names another Strata model.
fn model_name(api: &Api, request: &Request) -> Result<String, ApiError> {
    match crate::models::mismatch(&api.model, request.model.as_deref()) {
        Some(message) => Err(api_error(StatusCode::NOT_FOUND, message)),
        None => Ok(crate::models::answer_name(&api.model, request.model.as_deref())),
    }
}

/// The request's stop strings, taken out of it.
fn stops_of(request: &mut Request) -> Vec<String> {
    let mut stops = match request.stop.take() {
        Some(Stops::One(stop)) => vec![stop],
        Some(Stops::Many(stops)) => stops,
        None => Vec::new(),
    };
    stops.retain(|stop| !stop.is_empty());
    stops
}

/// `n` random hexadecimal digits (up to 32), for an id.
pub fn hex_id(n: usize) -> String {
    use std::hash::{BuildHasher, Hasher};
    let half = || std::collections::hash_map::RandomState::new().build_hasher().finish();
    format!("{:016x}{:016x}", half(), half() ^ NEXT_ID.fetch_add(1, Ordering::Relaxed) as u64)[..n].into()
}

pub fn parse(body: &[u8]) -> Result<Parsed, ApiError> {
    let mut clock = std::time::Instant::now();
    let mut raw: Value = crate::jsonsplit::parse(body).map_err(|_| bad("invalid request body"))?;
    lap("json parse", &mut clock);
    if !raw.is_object() {
        return Err(bad("invalid request body"));
    }
    // Python reads the logit_bias first of all (its shape; whether the engine can do it comes after the token limits)
    let bias = match raw.get("logit_bias").filter(|v| !v.is_null()) {
        Some(value) => normalize_logit_bias(value, VOCAB_FOR_BIAS.load(std::sync::atomic::Ordering::Relaxed)).map_err(bad)?,
        None => Default::default(),
    };
    let Some(object) = raw.as_object_mut() else { return Err(bad("invalid request body")) };
    // the parsed messages are used up: their strings move into the normalised ones (66 MB at the scale of a long chat)
    let given = object.remove("messages");
    let history = match crate::normalize::tools_of(&json!({"tools": object.get("tools")})) {
        Ok(tools) if !tools.is_empty() => {
            let names = tools.iter().filter_map(|t| t["name"].as_str().map(String::from)).collect();
            crate::normalize::undeclared_calls(given.iter().filter_map(Value::as_array).flatten().filter_map(Value::as_object), &[], &names)
        }
        _ => Vec::new(),
    };
    let mut messages = crate::normalize::normalize_owned(given, object.get("tools")).map_err(bad)?;
    lap("normalise", &mut clock);
    if messages.is_empty() {
        return Err(bad("messages must be a non-empty list: send at least one message"));
    }
    let tools = crate::normalize::tools_of(&Value::Object(object.clone())).map_err(bad)?;
    let format = object.remove("response_format");
    let check = structured::prepare(format.as_ref(), &mut messages, !tools.is_empty() && !no_tools(object.get("tool_choice"))).map_err(bad)?;
    object.insert("tools".into(), Value::Array(tools));
    let base = object.remove("strata_base").filter(|b| !b.is_null());
    let opted_in = object.remove("strata_seamless").is_some_and(|v| v == true);
    shared_limit(object);
    if !["reasoning_effort", "reasoning"].iter().any(|k| truthy(object.get(*k))) && !object.get("chat_template_kwargs").and_then(Value::as_object).is_some_and(|k| k.contains_key("enable_thinking") || k.contains_key("reasoning_effort")) {
        if let Some(level) = default_effort() {
            object.insert("reasoning_effort".into(), level.into());
        }
    }
    let Value::Object(object) = raw else { unreachable!("checked above") };
    let mut request = typed_with(object, bias)?;
    request.check = check;
    request.history = history;
    lap("tools and request fields", &mut clock);
    Ok(Parsed { request, messages: Arc::new(messages), base, opted_in })
}

/// The shared Chat setting for the answer's length, for a request that names none (`with_shared`).
fn shared_limit(object: &mut Map<String, Value>) {
    if !truthy(object.get("max_tokens")) && !truthy(object.get("max_completion_tokens")) {
        if let Some(limit) = crate::settings::shared_get("max_tokens") {
            object.insert("max_tokens".into(), limit);
        }
    }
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

/// The compaction store for a request that asks for it (its header, or the body's `strata_seamless`), and how many replies' thinking it wants kept.
fn wants_seamless(api: &Api, headers: &hyper::HeaderMap, opted_in: bool) -> (Option<Arc<Seamless>>, Option<usize>) {
    let header_on = headers
        .get("x-strata-seamless")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"));
    let all = std::env::var("STRATA_SEAMLESS").is_ok_and(|m| m.trim().eq_ignore_ascii_case("all"));
    // `X-Strata-Keep-Thoughts: n` (digits only, under 7): the thinking of the newest n replies stays; 0 keeps all (`Seamless.wanted`)
    let keep_header = headers
        .get("x-strata-keep-thoughts")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|k| !k.is_empty() && k.len() < 7 && k.bytes().all(|b| b.is_ascii_digit()))
        .and_then(|k| k.parse::<usize>().ok());
    (api.seamless.clone().filter(|_| all || header_on || opted_in), keep_header)
}

/// The prompt of a `/v1/feed` request: the chat request that will follow, whose last message is the user's and may still grow.
pub async fn feed_prompt(api: &Api, headers: &hyper::HeaderMap, body: hyper::body::Bytes) -> Result<Vec<u32>, ApiError> {
    let Parsed { mut request, messages, base, opted_in } =
        tokio::task::spawn_blocking(move || parse(&body)).await.map_err(|_| api_error(StatusCode::INTERNAL_SERVER_ERROR, "request parsing failed"))??;
    let last = messages.last().map_or(&Value::Null, |m| &m["role"]);
    if *last != "user" || messages.iter().any(|m| m["content"].as_array().is_some_and(|c| c.iter().any(|p| p["type"] == "image"))) {
        return Err(bad("feed: text only, and the last message must be the user's"));
    }
    let view = match wants_seamless(api, headers, opted_in) {
        (Some(seam), keep) => {
            let keep = keep.unwrap_or_else(|| seam.keep_default());
            let read = move || {
                let history = seam.expand(&json!({ "strata_base": base }), messages)?;
                seam.view_kept(&history, keep).map(|v| v.messages)
            };
            let viewed = tokio::task::spawn_blocking(read).await.map_err(|_| api_error(StatusCode::INTERNAL_SERVER_ERROR, "seamless view failed"))?;
            viewed.map_err(|lost: crate::seamless::BaseLost| api_error(StatusCode::CONFLICT, lost.0))?
        }
        (None, _) => messages.to_vec(),
    };
    let tokenizer = api.tokenizer.clone().ok_or_else(|| api_error(StatusCode::SERVICE_UNAVAILABLE, "Qwen4 tokenizer is not loaded"))?;
    request.passing = true;
    Ok(prepare(&tokenizer, &mut request, &view, Some(api)).await?.ids)
}

/// `allowed_token_ids` (vLLM): whole numbers of 0 or more; anything else in the list, or a value that is no list, is passed over.
fn allowed_ids(extra: &Map<String, Value>, vocabulary: usize) -> Result<Vec<u32>, String> {
    let ids: Vec<u64> = extra.get("allowed_token_ids").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_u64).collect();
    match ids.iter().find(|id| **id >= vocabulary as u64) {
        Some(id) => Err(format!("allowed_token_ids: {id} is outside the vocabulary (0..{})", vocabulary - 1)),
        None => Ok(ids.into_iter().map(|id| id as u32).collect()),
    }
}

/// `allowed_token_ids`: only the named tokens stay, and their probabilities add up to 1 (`LogprobEntries._renormalise`). The engine's line never repeats the
/// chosen token among the others, so it is put back when it is a named one. Nothing named was listed: the token keeps its own, without alternatives.
fn only_allowed(allowed: &[u32], chosen: u32, own: f64, mut listed: Vec<(u32, f64)>) -> (f64, Vec<(u32, f64)>) {
    if allowed.is_empty() {
        return (own, listed);
    }
    listed.retain(|(id, _)| allowed.contains(id));
    let named = allowed.contains(&chosen);
    if named {
        listed.insert(0, (chosen, own));
    }
    if listed.is_empty() {
        return (own, listed);
    }
    let most = listed.iter().map(|x| x.1).fold(f64::NEG_INFINITY, f64::max);
    let whole = most + listed.iter().map(|x| (x.1 - most).exp()).sum::<f64>().ln();
    listed.iter_mut().for_each(|x| x.1 -= whole);
    listed.sort_by(|a, b| b.1.total_cmp(&a.1));
    (if named { own - whole } else { own }, listed)
}

/// A chat request from the wire: parse, seamless (view of the history), then `complete`.
pub async fn handle(api: Api, headers: hyper::HeaderMap, body: hyper::body::Bytes) -> Result<HttpResponse, ApiError> {
    let mut clock = std::time::Instant::now();
    let Parsed { request, messages, base, opted_in } = tokio::task::spawn_blocking(move || parse(&body))
        .await
        .map_err(|_| api_error(StatusCode::INTERNAL_SERVER_ERROR, "request parsing failed"))??;
    lap("parse (whole, with the hand-over to the pool)", &mut clock);
    model_name(&api, &request)?;
    let (seam, keep_header) = wants_seamless(&api, &headers, opted_in);
    let Some(seam) = seam else {
        if base.is_some() {
            return Ok(base_lost("strata_base needs seamless compaction on this server (send X-Strata-Seamless: 1) and a compaction it holds: send the whole history".into()));
        }
        return complete(api, request, messages.to_vec(), None).await;
    };
    let keep = keep_header.unwrap_or_else(|| seam.keep_default());
    let seq = seam.arrived();
    let wrapper = json!({ "strata_base": base });
    let seam2 = seam.clone();
    let viewed = tokio::task::spawn_blocking(move || {
        let history = Arc::new(seam2.expand(&wrapper, messages)?);
        let view = seam2.view_kept(&history, keep)?;
        Ok::<_, crate::seamless::BaseLost>((history, view))
    })
    .await
    .map_err(|_| api_error(StatusCode::INTERNAL_SERVER_ERROR, "seamless view failed"))?;
    lap("seamless expand + view", &mut clock);
    match viewed {
        Err(lost) => Ok(base_lost(lost.0)),
        Ok((history, view)) => {
            let sc = SeamCtx { seam: seam.clone(), history, replaced: view.replaced, base_key: view.base_key, keep, seq };
            complete(api, request, view.messages, Some(sc)).await
        }
    }
}

/// The engine request for a prepared prompt: the output limit and the sampling settings (the Python server's defaults by thinking mode).
pub fn generate_for(request: &mut Request, prompt_ids: Vec<u32>, thinking: bool, context: usize) -> Result<Generate, ApiError> {
    // both are checked, whichever is used (Python: max_completion_tokens first, and it wins when it is not 0 or -1)
    let limit_new = token_limit(request.max_completion_tokens.as_ref(), "max_completion_tokens")?;
    let limit_old = token_limit(request.max_tokens.as_ref(), "max_tokens")?;
    if let Some(message) = request.late.take() {
        return Err(bad(message));
    }
    // What fits (Python `Service.prepare`, "fit_max_tokens"): the room is the context less the engine's margin and the prompt; no limit asked for is the
    // whole room; a limit over the room is shortened to it, unless the room is less than an answer needs (thinking plus an answer or a call: 1,024
    // tokens, at most a quarter of a small context): then it is a 400 that says so, which is what makes a client compact its conversation (#5924).
    let n = prompt_ids.len();
    let room = context as i64 - CTX_SLACK as i64 - n as i64;
    let no_room = || bad(format!("request exceeds the context window: prompt ({n} tokens) leaves no room to answer in the context ({context}); requests are never truncated"));
    // Python: `limit_new or limit_old or 0`: -1 is a limit that means the rest, and it wins over a later one
    let asked = [limit_new, limit_old].into_iter().flatten().find(|n| *n != 0).filter(|n| *n > 0).map(|n| n as usize);
    let max_tokens = match asked {
        // (a limit that is not shortened gets the message below, which names it)
        _ if room < 1 && (asked.is_none() || fit_max_tokens()) => return Err(no_room()),
        None => room as usize,
        Some(m) if m as i64 > room => {
            if !fit_max_tokens() {
                return Err(bad(format!(
                    "request exceeds the context window: prompt ({n} tokens) + max tokens ({m}) exceeds the context ({context}); requests are never truncated. Send a \
                     smaller max_tokens (at most {} here), or add \"fit_max_tokens\": true to the model's strata-<model>.json to shorten it to the room left (#545)",
                    room.max(0)
                )));
            }
            let floor = FIT_MIN_ROOM.min(context.saturating_sub(CTX_SLACK) / 4).max(1);
            // a client that knows how much its answer needs can ask for more than that, up to a quarter of the context
            let wanted = request.extra.get("strata_min_completion_tokens").and_then(Value::as_i64).filter(|w| *w > 0).map_or(0, |w| w as usize);
            let floor = floor.max(wanted.min(floor.max(context / 4)));
            if (room as usize) < floor {
                return Err(bad(format!(
                    "request exceeds the context window: the prompt ({n} tokens) leaves {room} of the {context}-token context, fewer than the {floor} an answer needs; \
                     Strata never truncates requests. Shorten the conversation, or send max_tokens {room} or less"
                )));
            }
            eprintln!("[strata] max_tokens {m} shortened to {room}: the prompt ({n} tokens) leaves that much of the context ({context}); \"fit_max_tokens\": false answers 400 instead");
            room as usize
        }
        Some(m) => m,
    };
    // the model card's sampling, then the config's (`sampling`, `sampling_thinking`); the request's own fields win
    let defaults = crate::runconfig::defaults(thinking, request.temperature).map_err(|e| api_error(StatusCode::INTERNAL_SERVER_ERROR, e))?;
    Ok(Generate {
        // the engine's PP lines are always read (`/metrics` shows the prompt's progress); only a stream that asked sends them on (`Passes::progress`)
        progress: true,
        // "strata_checkpoint": false - a one-shot call whose turn no later request extends: no conversation checkpoint for it (#830)
        no_checkpoint: request.extra.get("strata_checkpoint") == Some(&Value::Bool(false)),
        pin: request.extra.get("strata_prefix").and_then(|p| p["tokens"].as_u64()).filter(|n| *n > 0),
        prompt_ids,
        max_tokens,
        temperature: request.temperature.or(defaults.temperature),
        top_p: request.top_p.or(defaults.top_p),
        top_k: match request.top_k {
            Some(k @ 1..=64) => Some(k as u8),
            Some(_) => Some(64),
            None => defaults.top_k.map(|k| k as u8),
        },
        min_p: request.min_p.or(defaults.min_p),
        seed: request.seed.or(defaults.seed),
        presence_penalty: request.presence_penalty.or(defaults.presence_penalty),
        frequency_penalty: request.frequency_penalty.or(defaults.frequency_penalty),
        repetition_penalty: request.repetition_penalty.or(defaults.repetition_penalty),
        penalty_last_n: request.penalty_last_n.or(defaults.penalty_last_n),
        logit_bias: request.logit_bias.take(),
        logprobs: request
            .logprobs
            .then_some(request.top_logprobs.unwrap_or(0)),
        ..Generate::default()
    })
}

/// The seamless side of a request: what `complete` needs to plan a compaction and to wait for one.
pub struct SeamCtx {
    pub seam: Arc<Seamless>,
    pub history: Arc<History>,
    pub replaced: usize,
    pub base_key: String,
    pub keep: usize,
    /// this request's number: a read-ahead is for the gap after it, so it is dropped when the next one has come
    pub seq: u64,
}

pub async fn complete(api: Api, mut request: Request, view: Vec<Value>, seam: Option<SeamCtx>) -> Result<HttpResponse, ApiError> {
    api.ready().await?;
    let tokenizer = api.tokenizer.clone().ok_or(api_error(
        StatusCode::SERVICE_UNAVAILABLE,
        "Qwen4 tokenizer is not loaded",
    ))?;
    // The model name in the request is not checked: the Python server serves whatever name a client sends.
    let stops = stops_of(&mut request);
    let mut clock = std::time::Instant::now();
    let prep = prepare(&tokenizer, &mut request, &view, Some(&api)).await?;
    lap("prepare (render, encode, pictures)", &mut clock);
    let Some(sc) = seam else {
        return Ok(finish(&api, request, tokenizer, stops, prep, None, None, None).await?.expect("a response"));
    };
    // `Seamless.prepared`: plan a compaction from this prompt; a prompt that is nearly or entirely too long waits for the compaction of
    // its conversation and is prepared again from the result
    let n = prep.ids.len();
    let landed;
    {
        let (s, h, v, had, t, e, keep) = (sc.seam.clone(), sc.history.clone(), view.clone(), sc.replaced, prep.tools.clone(), prep.effort, sc.keep);
        landed = tokio::task::spawn_blocking(move || s.observe(&h, &v, had, &t, e, n, keep)).await.unwrap_or(false);
    }
    lap("seamless observe", &mut clock);
    if !landed && n < sc.seam.hold() && n < api.context() {
        let header = Some((sc.replaced, sc.base_key.clone(), sc.seam.clone()));
        return Ok(finish(&api, request, tokenizer, stops, prep, header, follow(&sc), None).await?.expect("a response"));
    }
    if !landed && request.stream && sc.seam.wait_begin(&sc.history).is_some() {
        // the stream is opened now, so that the client sees the wait; what comes after is written into it (errors as SSE error events)
        let (out, rx) = mpsc::channel(8);
        let _ = out.send(Some(": strata-seamless waiting 0".into())).await;
        tokio::spawn(async move {
            let tail = async {
                // the headers are out already ("on; job=waiting"), so the compaction's own header cannot be sent
                let (_, prep, _) = settle(&api, &mut request, &tokenizer, &sc, view, prep, Some(&out)).await?;
                finish(&api, request, tokenizer, stops, prep, None, follow(&sc), Some(out.clone())).await
            };
            if let Err(error) = tail.await {
                let _ = out.send(Some(json!({"error": error.in_stream("server_error")}).to_string())).await;
                let _ = out.send(Some("[DONE]".into())).await;
            }
        });
        return Ok(with_header(sse_response(ReceiverStream::new(rx)), &Some("on; job=waiting".to_string())));
    }
    let (_, prep, header) = settle(&api, &mut request, &tokenizer, &sc, view, prep, None).await?;
    Ok(finish(&api, request, tokenizer, stops, prep, header.map(|(r, b)| (r, b, sc.seam.clone())), follow(&sc), None).await?.expect("a response"))
}

/// The wait for the conversation's job and the newer view and prompt it gives (`Seamless.prepared`'s second half). Returns the view and
/// prompt to answer, and the (replaced, base key) of the compaction they come from. `beat` is where the wait is shown (SSE comments).
async fn settle(
    api: &Api,
    request: &mut Request,
    tokenizer: &Arc<Tokenizer>,
    sc: &SeamCtx,
    view: Vec<Value>,
    prep: Prepared,
    beat: Option<&mpsc::Sender<Option<String>>>,
) -> Result<(Vec<Value>, Prepared, Option<(usize, String)>), ApiError> {
    let had = sc.replaced;
    let keep = sc.keep;
    let viewed = |s: Arc<Seamless>, h: Arc<History>| async move { tokio::task::spawn_blocking(move || s.view_kept(&h, keep)).await.ok().and_then(Result::ok) };
    let mut newer = viewed(sc.seam.clone(), sc.history.clone()).await; // a job may have finished while this prompt was rendered
    if newer.as_ref().is_none_or(|v| v.replaced == had) {
        if let Some(mut wait) = sc.seam.wait_begin(&sc.history) {
            let mut last_beat = std::time::Instant::now();
            let done = loop {
                let gone = beat.is_some_and(|out| out.is_closed());
                if let Some(done) = sc.seam.wait_poll(&mut wait, gone) {
                    break done;
                }
                if last_beat.elapsed().as_secs_f64() >= 5.0 {
                    last_beat = std::time::Instant::now();
                    if let Some(out) = beat {
                        let _ = out.send(Some(format!(": strata-seamless waiting {}", wait.seconds() as u64))).await;
                    }
                }
                tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            };
            if done {
                newer = viewed(sc.seam.clone(), sc.history.clone()).await;
            }
        }
    }
    match newer {
        Some(v) if v.replaced != had => {
            // the compaction landed: the prompt is made again from it
            let mut prep = prep;
            request.tools = (*prep.tools).clone();
            let again = prepare(tokenizer, request, &v.messages, Some(api)).await?;
            let n = again.ids.len();
            let (s, h, vm, now, t, e, keep) = (sc.seam.clone(), sc.history.clone(), v.messages.clone(), v.replaced, again.tools.clone(), again.effort, sc.keep);
            let _ = tokio::task::spawn_blocking(move || s.observe(&h, &vm, now, &t, e, n, keep)).await;
            prep = again;
            Ok((v.messages, prep, Some((v.replaced, v.base_key))))
        }
        _ => Ok((view, prep, Some((sc.replaced, sc.base_key.clone())))),
    }
}

/// A reply's token limit (Python `token_limit`, #4037): a whole number, 1 or more, or -1 / 0 for no cap. A whole number written as a float (4096.0) or as
/// a string of digits with an optional sign ("1024") is converted; a boolean, a fraction, any other string or type is refused. None (absent or null) stays None.
fn token_limit(value: Option<&Value>, name: &str) -> Result<Option<i64>, ApiError> {
    let refuse = || bad(format!("{name} must be a whole number, 1 or more, or -1 or 0 for no cap"));
    let number = match value {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::Number(n)) => n.as_i64().or_else(|| n.as_f64().filter(|f| f.fract() == 0.0 && f.abs() < 9.0e18).map(|f| f as i64)),
        Some(Value::String(text)) => {
            let digits = text.strip_prefix(['+', '-']).unwrap_or(text);
            if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
                None
            } else {
                text.parse::<i64>().ok()
            }
        }
        Some(_) => None,
    };
    match number {
        Some(n) if n >= -1 => Ok(Some(n)),
        _ => Err(refuse()),
    }
}

/// `CTX_SLACK` and `FIT_MIN_ROOM` of the Python server (server_parts/base.py)
const CTX_SLACK: usize = 8;
const FIT_MIN_ROOM: usize = 1024;

/// The engine request for a prepared prompt and its answer: a JSON body, or (`out` given) the stream written into `out`.
async fn finish(
    api: &Api,
    mut request: Request,
    tokenizer: Arc<Tokenizer>,
    stops: Vec<String>,
    prep: Prepared,
    seam: Option<(usize, String, Arc<Seamless>)>,
    follow: Option<Follow>,
    out: Option<mpsc::Sender<Option<String>>>,
) -> Result<Option<HttpResponse>, ApiError> {
    let seam_header = seam.as_ref().map(|(replaced, base, s)| s.header_for(*replaced, base, prep.ids.len()));
    let mut reader = begin(api, &mut request, tokenizer, stops, prep, follow, false)?;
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
        model: crate::models::answer_name(&api.model, request.model.as_deref()).into(),
    };
    if request.stream {
        let include_usage = request.stream_options.is_some_and(|s| s.include_usage);
        if let Some(out) = out {
            // the stream is open already (the wait): this is its body
            stream_reply(reader, response, include_usage, request.check, out).await;
            return Ok(None);
        }
        let (out, rx) = mpsc::channel(8);
        tokio::spawn(stream_reply(reader, response, include_usage, request.check, out));
        Ok(Some(with_header(sse_response(ReceiverStream::new(rx)), &seam_header)))
    } else {
        // The Python server builds this reply from the same chunks the stream sends (`openai_collect`): the calls are merged by index, a
        // call the output ended inside is dropped unless the turn is `tool_calls`, and reasoning equal to the answer is not sent twice.
        let mut answer = String::new();
        let mut reasoning = String::new();
        let mut calls: Vec<(String, String, String)> = Vec::new();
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
                    Delta::ToolStart(id, name) => calls.push((id, name, String::new())),
                    Delta::ToolArgs(id, text) => {
                        if let Some(c) = calls.iter_mut().find(|c| c.0 == id) {
                            c.2.push_str(&text);
                        }
                    }
                    Delta::Tool(call) => {
                        if !calls.iter().any(|c| c.0 == call.id) {
                            let args = py_dumps(&Value::Object(call.arguments.clone()));
                            calls.push((call.id, call.name, args));
                        }
                    }
                    Delta::Progress(_) => {}
                }
            }
            if let Some((finish, usage, timed, extras)) = done {
                let called = !calls.is_empty();
                if finish != "tool_calls" {
                    calls.retain(|c| serde_json::from_str::<Value>(&c.2).is_ok());
                }
                if !reasoning.trim().is_empty() && reasoning.trim() == answer.trim() {
                    reasoning.clear();
                }
                let mut logprobs = Some(Value::Object(logprobs)).filter(|_| request.logprobs);
                if let Some(check) = request.check.filter(|_| !called) {
                    let entries = logprobs.take().and_then(|l| l.as_object().cloned()).unwrap_or_default();
                    match checked_answer(&answer, entries, check, finish) {
                        Ok((content, kept)) => (answer, logprobs) = (content, kept),
                        Err(why) => {
                            let error = json!({"error": {"type": "structured_output_failed", "code": "structured_output_failed", "message": why}});
                            return Ok(Some(with_header(json_response(StatusCode::BAD_GATEWAY, error), &seam_header)));
                        }
                    }
                }
                let mut message = json!({"role": "assistant", "content": if answer.is_empty() && !calls.is_empty() { Value::Null } else { json!(answer) }});
                if !reasoning.is_empty() {
                    message["reasoning_content"] = json!(reasoning);
                }
                if !calls.is_empty() {
                    let tool_calls: Vec<Value> = calls
                        .iter()
                        .map(|(id, name, args)| json!({"id": id, "type": "function", "function": {"name": name, "arguments": args}}))
                        .collect();
                    message["tool_calls"] = json!(tool_calls);
                }
                let mut choice = json!({"index": 0, "message": message, "finish_reason": finish});
                if let Some(logprobs) = logprobs {
                    choice["logprobs"] = logprobs;
                }
                let mut body = json!({
                    "id": response.id, "created": response.created, "model": response.model.as_ref(),
                    "object": "chat.completion", "usage": usage, "choices": [choice]
                });
                if let Some(timed) = timed {
                    body["timings"] = timed;
                }
                body.as_object_mut().expect("a reply").extend(extras);
                return Ok(Some(with_header(json_response(StatusCode::OK, body), &seam_header)));
            }
        }
    }
}

/// The request goes to the engine: the reader of its reply. `deferred`: a call for a name the request does not declare is a call too.
#[allow(clippy::too_many_arguments)]
fn begin(
    api: &Api,
    request: &mut Request,
    tokenizer: Arc<Tokenizer>,
    stops: Vec<String>,
    prep: Prepared,
    follow: Option<Follow>,
    deferred: bool,
) -> Result<Reader, ApiError> {
    let Prepared { ids: prompt_ids, effort, forced, tools, pictures } = prep;
    let thinking = effort != "off";
    let mut generation = generate_for(request, prompt_ids, thinking, api.context())?;
    generation.embeddings = pictures;
    // the thinking budget (a 400 for a bad one, before the request is queued), and the forced call's opening: with thinking on it is written
    // after the thinking, a pass later (without thinking the prompt ends with it)
    let max_new = generation.max_tokens;
    let asked = explicit_budget(&request.extra)?;
    let budget = if thinking { thinking_budget(asked, max_new, answer_room()) } else { None };
    let (turn_tx, turn_rx) = oneshot::channel();
    // `/metrics`: this request is the running one from the moment it has the engine's turn (see `submit_pass`)
    let live = api.metrics.prepare();
    generation.metrics_id = Some(live.id());
    generation.budget = budget;
    if request.logprobs {
        generation.allowed = allowed_ids(&request.extra, tokenizer.len()).map_err(bad)?;
    }
    let (events, stop) = submit_pass(api, &generation, true, Turn::Share(turn_tx))?;
    let ahead = follow.map(|f| Ahead { api: api.clone(), tokenizer: tokenizer.clone(), follow: f, tools: tools.clone(), effort, reply: Reply::default() });
    let mut reader = Reader {
        ahead,
        tokenizer,
        events,
        stop: Some(stop),
        output: Output::new(thinking, stops, tools, &request.history, deferred),
        utf8: Vec::new(),
        probabilities: VecDeque::new(),
        seen: 0,
        thinking: 0,
        carry: Vec::new(),
        ended: false,
        passes: Passes {
            api: api.clone(),
            live,
            generation,
            max_new,
            count: 0,
            seg: Vec::new(),
            budget,
            thought: 0,
            force: forced.clone().filter(|_| thinking),
            tail: String::new(),
            run: None,
            end: None,
            turn: Some(turn_rx),
            slot: None,
            first: None,
            done: 0,
            progress: request.stream && truthy(request.extra.get("return_progress")),
            spent: Spent::default(),
        },
    };
    if let Some(opening) = forced.filter(|_| !thinking) {
        // without thinking the prompt ends where the forced call opens: the parser reads it as if the model had written it
        let deltas = reader.output.push(&opening);
        reader.output.opened = reader.output.started.len();
        reader.carry = deltas.into_iter().map(|d| (d, None)).collect();
    }
    Ok(reader)
}

struct Completion {
    id: String,
    created: u64,
    model: Arc<str>,
}

impl Completion {
    fn tool(&self, call: &Call) -> Value {
        json!({"id": call.id, "type": "function",
            "function": {"name": call.name, "arguments": py_dumps(&Value::Object(call.arguments.clone()))}})
    }

    fn chunk_value(&self, choices: Value, usage: Option<Value>) -> Value {
        let mut value = json!({"id": self.id, "created": self.created, "model": self.model.as_ref(),
            "object": "chat.completion.chunk", "choices": choices});
        if let Some(usage) = usage {
            value["usage"] = usage;
        }
        value
    }

    fn chunk(&self, choices: Value, usage: Option<Value>) -> String {
        self.chunk_value(choices, usage).to_string()
    }

    fn delta(&self, delta: Value, finish: Option<&str>) -> String {
        self.chunk(json!([{"index": 0, "delta": delta, "finish_reason": finish}]), None)
    }
}

/// The stream of a reply: as it is written or, with a JSON format, once it is checked (`structured_chunks`). A turn that calls a tool is not the final
/// answer: from its first call on, what was held goes out as it is and the rest is not checked.
async fn stream_reply(reader: Reader, response: Completion, include_usage: bool, check: Option<structured::Check>, out: mpsc::Sender<Option<String>>) {
    let Some(check) = check else { return stream(reader, response, include_usage, out).await };
    let (inner, mut chunks) = mpsc::channel(8);
    let writer = tokio::spawn(stream(reader, response, false, inner));
    let mut held: Option<Vec<Value>> = Some(Vec::new());
    let mut last = std::time::Instant::now();
    // the usage rides in its own last chunk when the client asked for that
    let spell = |mut chunk: Value| -> Vec<Option<String>> {
        match chunk.get("usage").filter(|_| include_usage).cloned() {
            Some(usage) => {
                chunk.as_object_mut().expect("a chunk").remove("usage");
                let tail = json!({"id": chunk["id"], "object": chunk["object"], "created": chunk["created"], "model": chunk["model"], "choices": [], "usage": usage});
                vec![Some(chunk.to_string()), Some(tail.to_string())]
            }
            None => vec![Some(chunk.to_string())],
        }
    };
    while let Some(item) = chunks.recv().await {
        let mut now: Vec<Option<String>> = Vec::new();
        match item {
            None => now.push(None),
            Some(done) if done == "[DONE]" => {
                if let Some(chunks) = held.take() {
                    match checked_chunks(chunks, check) {
                        Ok(chunks) => now.extend(chunks.into_iter().flat_map(spell)),
                        Err(why) => now.push(Some(json!({"error": {"type": "structured_output_failed", "code": "structured_output_failed", "message": why}}).to_string())),
                    }
                }
                now.push(Some(done));
            }
            Some(text) => {
                let chunk: Value = serde_json::from_str(&text).expect("our own chunk");
                let failed = chunk.get("error").is_some();
                if failed || chunk.pointer("/choices/0/delta/tool_calls").is_some() {
                    let before = held.take().unwrap_or_default();
                    now.extend(before.into_iter().filter(|_| !failed).flat_map(spell));
                }
                match held.as_mut().filter(|_| chunk.get("prompt_progress").is_none()) {
                    Some(held) => held.push(chunk),
                    None => now.extend(spell(chunk)),
                }
            }
        }
        if now.is_empty() && last.elapsed().as_secs() >= 1 {
            now.push(None); // the answer is being written and held: the client hears that the server is alive
        }
        for piece in now {
            last = std::time::Instant::now();
            if out.send(piece).await.is_err() {
                writer.abort();
                return;
            }
        }
    }
}

/// The chunks of a whole answer in a JSON format: the role, the checked answer in one piece, the end.
fn checked_chunks(chunks: Vec<Value>, check: structured::Check) -> Result<Vec<Value>, String> {
    let (mut answer, mut reasoning, mut logprobs) = (String::new(), String::new(), Map::new());
    for chunk in &chunks {
        let choice = &chunk["choices"][0];
        answer.push_str(choice["delta"]["content"].as_str().unwrap_or(""));
        reasoning.push_str(choice["delta"]["reasoning_content"].as_str().unwrap_or(""));
        for (key, entries) in choice["logprobs"].as_object().into_iter().flatten() {
            logprobs.entry(key.clone()).or_insert_with(|| json!([])).as_array_mut().expect("a list").extend(entries.as_array().into_iter().flatten().cloned());
        }
    }
    let (Some(first), Some(end)) = (chunks.first().cloned(), chunks.last().cloned()) else { return Err("the reply is empty".into()) };
    let (content, logprobs) = checked_answer(&answer, logprobs, check, end["choices"][0]["finish_reason"].as_str().unwrap_or(""))?;
    let mut delta = json!({"content": content});
    if !reasoning.is_empty() && reasoning.trim() != answer.trim() {
        delta["reasoning_content"] = json!(reasoning);
    }
    let mut piece = first.clone();
    piece["choices"] = json!([{"index": 0, "delta": delta, "finish_reason": null}]);
    if let Some(logprobs) = logprobs {
        piece["choices"][0]["logprobs"] = logprobs;
    }
    Ok(vec![first, piece, end])
}

/// The checked answer, with the logprobs of the tokens that spell it (`_structured_logprobs`): the canonical form when a run of tokens spells that, else
/// the model's own form of the same JSON, else none.
fn checked_answer(raw: &str, mut logprobs: Map<String, Value>, check: structured::Check, finish: &str) -> Result<(String, Option<Value>), String> {
    let content = structured::validated(raw, check, finish)?;
    let Some(Value::Array(entries)) = logprobs.remove("content") else { return Ok((content, None)) };
    let span = |text: &str| {
        let (mut spelled, mut starts) = (String::new(), Vec::new());
        for entry in &entries {
            starts.push(spelled.len());
            spelled.push_str(entry["token"].as_str().unwrap_or(""));
        }
        starts.push(spelled.len());
        spelled.match_indices(text).find_map(|(i, _)| Some(entries[starts.binary_search(&i).ok()?..starts.binary_search(&(i + text.len())).ok()?].to_vec()))
    };
    let own = structured::extract(raw);
    let found = span(&content).map(|e| (content.clone(), e)).or_else(|| {
        let same = serde_json::from_str::<Value>(own).ok()? == serde_json::from_str::<Value>(&content).ok()?;
        span(own).filter(|_| same).map(|e| (own.to_string(), e))
    });
    Ok(match found {
        Some((text, entries)) => {
            let mut kept = json!({"content": entries});
            if let Some(thought) = logprobs.remove("reasoning_content") {
                kept["reasoning_content"] = thought;
            }
            (text, Some(kept))
        }
        None => (content, None),
    })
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
    let mut streamed: HashMap<String, usize> = HashMap::new();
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
                        json!({"error": error.in_stream("server_error")}).to_string(),
                    ))
                    .await;
                let _ = out.send(Some("[DONE]".into())).await;
                return;
            }
        };
        if !opened && (!deltas.is_empty() || done.is_some()) {
            opened = true;
            let role = response.delta(json!({"role": "assistant", "content": ""}), None);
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
                Delta::ToolStart(id, name) => {
                    streamed.insert(id.clone(), index);
                    index += 1;
                    json!({"tool_calls": [{"index": index - 1, "id": id, "type": "function", "function": {"name": name, "arguments": ""}}]})
                }
                Delta::ToolArgs(id, text) => match streamed.get(&id) {
                    Some(n) => json!({"tool_calls": [{"index": n, "function": {"arguments": text}}]}),
                    None => continue,
                },
                // a call that was streamed is finished; its arguments went out in pieces
                Delta::Tool(call) if streamed.contains_key(&call.id) => continue,
                Delta::Tool(call) => {
                    let mut tool = response.tool(&call);
                    tool["index"] = json!(index);
                    index += 1;
                    json!({"tool_calls": [tool]})
                }
                Delta::Progress(progress) => {
                    // an empty delta with llama.cpp's field beside the choices
                    let mut chunk = response.chunk_value(json!([{"index": 0, "delta": {}, "finish_reason": null}]), None);
                    chunk["prompt_progress"] = progress;
                    if out.send(Some(chunk.to_string())).await.is_err() {
                        return;
                    }
                    continue;
                }
            };
            let mut choice = json!({"index": 0, "delta": delta, "finish_reason": null});
            if let Some(logprobs) = logprobs {
                choice["logprobs"] = logprobs;
            }
            if out
                .send(Some(
                    response.chunk(json!([choice]), None),
                ))
                .await
                .is_err()
            {
                return;
            }
        }
        if let Some((finish, usage, timed, extras)) = done {
            // the finish chunk carries llama.cpp's `timings`; the usage rides on it too unless the client asked for its own chunk (stream_options)
            let mut last = response.chunk_value(json!([{"index": 0, "delta": {}, "finish_reason": finish}]), None);
            if !include_usage {
                last["usage"] = usage.clone();
            }
            if let Some(timed) = timed {
                last["timings"] = timed;
            }
            last.as_object_mut().expect("a chunk").extend(extras);
            if out.send(Some(last.to_string())).await.is_ok() {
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

/// What a reply followed by a read-ahead needs of its request.
struct Follow {
    seam: Arc<Seamless>,
    history: Arc<History>,
    keep: usize,
    seq: u64,
}

fn follow(sc: &SeamCtx) -> Option<Follow> {
    sc.seam.prewarm().then(|| Follow { seam: sc.seam.clone(), history: sc.history.clone(), keep: sc.keep, seq: sc.seq })
}

/// The reply as the client will send it back (Python `reply_message`).
#[derive(Default)]
struct Reply {
    content: String,
    reasoning: String,
    calls: Vec<(String, String, String)>,
}

impl Reply {
    fn add(&mut self, delta: &Delta) {
        match delta {
            Delta::Text(Channel::Content, text) => self.content.push_str(text),
            Delta::Text(Channel::Reasoning, text) => self.reasoning.push_str(text),
            Delta::ToolStart(..) | Delta::ToolArgs(..) | Delta::Progress(_) => {}
            // the finished call, also of one that was streamed in pieces
            Delta::Tool(call) => self.calls.push((call.id.clone(), call.name.clone(), py_dumps(&Value::Object(call.arguments.clone())))),
        }
    }

    fn message(self) -> Value {
        let mut m = json!({"role": "assistant", "content": self.content});
        if !self.reasoning.is_empty() {
            m["reasoning_content"] = json!(self.reasoning);
        }
        if !self.calls.is_empty() {
            m["tool_calls"] = self.calls.into_iter().map(|(id, name, args)| json!({"id": id, "type": "function", "function": {"name": name, "arguments": args}})).collect();
        }
        m
    }
}

/// The read-ahead after a reply (`STRATA_SEAMLESS_PREWARM`, Python `_followed` and `_read_ahead`): once a reply is complete the engine reads what the
/// next request's prompt will start with, so that its first token does not wait for the thoughts that request leaves out.
struct Ahead {
    api: Api,
    tokenizer: Arc<Tokenizer>,
    follow: Follow,
    tools: Arc<Vec<Value>>,
    effort: &'static str,
    reply: Reply,
}

impl Ahead {
    async fn run(self) {
        if let Err(why) = self.read().await {
            crate::jobs::log(&format!("read ahead failed: {why}")); // only a head start is lost
        }
    }

    async fn read(self) -> Result<(), String> {
        let Ahead { api, tokenizer, follow: f, tools, effort, reply } = self;
        let (seam, seq) = (f.seam.clone(), f.seq);
        let encode_with = tokenizer.clone();
        let (ids, cut, images) = tokio::task::spawn_blocking(move || {
            let reply = reply.message();
            let call = reply["tool_calls"][0]["id"].clone();
            // two probe messages after the reply: the prompts are the same up to where the next message's own text begins
            let mut view = f.seam.view(&f.history).map_err(|e| e.0)?.messages;
            view.extend(crate::normalize::normalize_owned(Some(json!([{"role": "user", "content": "-"}, reply])), None)?.pop());
            let probe = |text: &str| {
                let mut messages = view.clone();
                messages.push(match call.as_str() {
                    Some(id) => json!({"role": "tool", "tool_call_id": id, "content": text}),
                    None => json!({"role": "user", "content": text}),
                });
                let messages = f.seam.trimmed(&messages, f.keep);
                let typed: Vec<Message> = serde_json::from_value(Value::Array(messages)).map_err(|e| format!("unsupported message: {e}"))?;
                let prompt = prompt::render(&encode_with, &typed, &tools, effort, true).map_err(|e| e.to_string())?;
                Ok::<_, String>((encode_with.encode(&prompt.text, &prompt.plain), prompt.images))
            };
            let ((a, images), (b, _)) = (probe("a")?, probe("b")?);
            let same = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
            Ok::<_, String>((a, same.saturating_sub(2), images))
        })
        .await
        .map_err(|e| e.to_string())??;
        if cut < 2 || seam.arrivals() != seq {
            return Ok(());
        }
        // the probe's tail after the cut holds no picture, so with pictures the cut is the same count from the end
        let tail = ids.len() - cut;
        let (mut ids, pictures) = expand_pictures(&api, &tokenizer, ids, &images).await.map_err(|e| e.1.to_string())?;
        ids.truncate(ids.len() - tail);
        if ids.len() >= api.context() {
            return Ok(());
        }
        let slot = Arc::new(api.slot.clone().acquire_owned().await.map_err(|e| e.to_string())?);
        if seam.arrivals() != seq {
            return Ok(()); // the next request is here already: it reads for itself
        }
        let began = std::time::Instant::now();
        let (n, with) = (ids.len(), if pictures.is_some() { " (with pictures)" } else { "" });
        let generation = Generate { prompt_ids: ids, prefill_only: true, embeddings: pictures, ..Generate::default() };
        let (mut events, _stop) = submit_pass(&api, &generation, true, Turn::Held(slot)).map_err(|e| e.1.to_string())?;
        while let Some(event) = events.recv().await {
            match event {
                Event::Done { reused_tokens, .. } => {
                    let read = n.saturating_sub(1 + reused_tokens);
                    crate::jobs::log(&format!("read ahead: {n} tokens, {read} read, {:.2} s{with}", began.elapsed().as_secs_f64()));
                    return Ok(());
                }
                Event::Error { message } => return Err(message.into()),
                Event::Refused { message } => return Err(message),
                _ => {}
            }
        }
        Err("the engine went away".into())
    }
}

struct Reader {
    ahead: Option<Ahead>,
    tokenizer: Arc<Tokenizer>,
    events: mpsc::Receiver<Event>,
    stop: Option<oneshot::Sender<()>>,
    output: Output,
    utf8: Vec<u8>,
    probabilities: VecDeque<(String, Value)>,
    /// token events read so far
    seen: usize,
    /// tokens written while thinking (Python: counted as the token arrives, so the `</think>` token counts too)
    thinking: usize,
    /// deltas made before the first token (the opening of a forced call), sent with the first read
    carry: Vec<AnnotatedDelta>,
    /// a stop token (`<|im_end|>`, `<|endoftext|>`) was read: the Python server's finish is "stop" only then, "length" otherwise
    ended: bool,
    /// a reply can take several engine passes (Python `_run`'s loop): the thinking closed at its budget, a forced call opened after the thinking
    passes: Passes,
}

/// Why the current pass is being ended by the reader (the engine is told to stop, and its remaining tokens are read and dropped).
#[derive(Clone, Copy, PartialEq, Debug)]
enum End {
    /// the thinking budget is reached at a clean point: write the wrap-up (and the forced call's opening), then go on
    Wrap,
    /// the thinking is over and a forced call is due: write its opening, then go on
    Opens,
    /// one token repeated `REPEAT_STOP_TOKENS` times: the reply ends here as "length"
    Repeated,
}

/// The state `Reader` keeps to run a reply over several passes, and to count it as one (Python's `n`, `thought`, `seg`, `force`, `tail`).
struct Passes {
    api: Api,
    /// this request as `/metrics` shows it while it runs, and its record when it ends
    live: crate::metrics::Running,
    /// the pass being read: its prompt (grown by each pass's tokens and the extra ones written between passes) and its limit
    generation: Generate,
    max_new: usize,
    /// tokens of the whole reply (Python `n`): read from the engine, and written by the server between passes
    count: usize,
    /// this pass's tokens that the reply keeps (the stop token and what the engine made after a STOP are not in it)
    seg: Vec<u32>,
    budget: Option<usize>,
    /// thinking tokens counted against the budget
    thought: usize,
    /// the opening of a forced call, still to write once the thinking is over
    force: Option<String>,
    /// the last two characters written (the newlines before a forced call's opening)
    tail: String,
    run: Option<(u32, usize)>,
    end: Option<End>,
    /// the engine's turn, handed over by the first pass's submit and then held until the reply ends
    turn: Option<oneshot::Receiver<Arc<tokio::sync::OwnedSemaphorePermit>>>,
    slot: Option<Arc<tokio::sync::OwnedSemaphorePermit>>,
    /// the first pass's prompt and reused tokens: what the usage reports (a later pass reads the earlier ones' output as prompt)
    first: Option<(usize, usize)>,
    done: usize,
    /// `return_progress` on a stream: the engine's PP lines become `prompt_progress` chunks
    progress: bool,
    /// what the engine's DONE lines add up to over the passes (llama.cpp's `timings`)
    spent: Spent,
}

/// The engine's own clock summed over a reply's passes (Python `request_stats`).
#[derive(Default)]
struct Spent {
    prompt_ms: f64,
    decode_ms: f64,
    generated: usize,
    drafted: usize,
    accepted: usize,
}

/// Python `round(x, digits)` for the figures of `timings`
fn round_to(x: f64, digits: i32) -> f64 {
    let m = 10f64.powi(digits);
    (x * m).round() / m
}

/// llama.cpp's `timings` for the reply (Python `request_timings`): `prompt_tokens` and the reused prefix are the first pass's, `predicted_n` is
/// the reply's token count, the clocks and the engine's own count of tokens are summed over the passes.
fn timings(prompt_tokens: usize, cache_n: usize, predicted_n: usize, spent: &Spent) -> Value {
    let prompt_n = prompt_tokens.saturating_sub(cache_n);
    let (prompt_ms, decode_ms) = (spent.prompt_ms, spent.decode_ms);
    let per = |n: usize, ms: f64, digits: i32| (n > 0).then(|| json!(round_to(ms / n as f64, digits))).unwrap_or(Value::Null);
    let rate = |n: usize, ms: f64| (n > 0 && ms > 0.0).then(|| json!(round_to(n as f64 / (ms / 1000.0), 1))).unwrap_or(Value::Null);
    json!({
        "cache_n": cache_n, "prompt_n": prompt_n, "prompt_ms": round_to(prompt_ms, 1),
        "prompt_per_token_ms": per(prompt_n, prompt_ms, 3), "prompt_per_second": rate(prompt_n, prompt_ms),
        "predicted_n": predicted_n, "predicted_ms": round_to(decode_ms, 1),
        "predicted_per_token_ms": per(spent.generated, decode_ms, 3), "predicted_per_second": rate(spent.generated, decode_ms),
        "draft_n": spent.drafted, "draft_n_accepted": spent.accepted,
    })
}

/// The end of a reply: its finish reason, usage, llama.cpp's timings, and what the server says about tool calls that were none.
type Terminal = (&'static str, Value, Option<Value>, Map<String, Value>);
type AnnotatedDelta = (Delta, Option<Vec<Value>>);

impl Reader {
    /// The next deltas and, when the reply is over, its end. A reply that fails (the engine died or refused) is recorded as an error for `/metrics`.
    async fn next(&mut self) -> Result<(Vec<AnnotatedDelta>, Option<Terminal>), ApiError> {
        let result = self.next_inner().await;
        match &result {
            Err(_) => self.passes.live.finish(crate::metrics::Ended { finish: "error", ..Default::default() }),
            Ok((deltas, done)) => {
                if let Some(ahead) = &mut self.ahead {
                    deltas.iter().for_each(|(delta, _)| ahead.reply.add(delta));
                }
                if let Some((finish, ..)) = done {
                    let ahead = self.ahead.take();
                    if matches!(*finish, "stop" | "tool_calls") {
                        ahead.map(|a| tokio::spawn(a.run()));
                    }
                }
            }
        }
        result
    }

    async fn next_inner(&mut self) -> Result<(Vec<AnnotatedDelta>, Option<Terminal>), ApiError> {
        if !self.carry.is_empty() {
            return Ok((std::mem::take(&mut self.carry), None));
        }
        match self.events.recv().await.ok_or_else(unavailable)? {
            Event::Token { id, .. } if self.passes.end.is_some() => {
                // after the reader's own decision to end the pass: what the engine made before it read the STOP is dropped
                let _ = id;
                Ok((Vec::new(), None))
            }
            Event::Token {
                id,
                ..
            } if self.tokenizer.ends(id) => {
                self.passes.count += 1;
                self.passes.live.token(self.passes.count);
                if self.passes.force.is_some() && self.output.parser.holds_think_end() {
                    // #537: the held `</think>` was the end of the thinking: the call opens there
                    self.passes.end = Some(End::Opens);
                } else {
                    self.ended = true;
                }
                let _ = id;
                Ok((Vec::new(), None))
            }
            Event::Token { id, probabilities } => {
                self.passes.count += 1;
                self.passes.live.token(self.passes.count);
                if !self.output.stopped {
                    self.seen += 1;
                    if self.output.reasoning_now() {
                        self.thinking += 1;
                    }
                }
                self.passes.seg.push(id);
                // #606: a run of one token
                let run = match self.passes.run {
                    Some((token, n)) if token == id => n + 1,
                    _ => 1,
                };
                self.passes.run = Some((id, run));
                if run >= repeat_stop() {
                    self.passes.end = Some(End::Repeated);
                    self.send_stop();
                    return Ok((Vec::new(), None));
                }
                let bytes = self.tokenizer.bytes(id).ok_or(api_error(
                    StatusCode::BAD_GATEWAY,
                    "engine returned an invalid token",
                ))?;
                let tag = if self.tokenizer.nemo { crate::nemo::piece(id) } else { None };
                self.utf8.extend_from_slice(tag.map_or(bytes, str::as_bytes));
                let (text, consumed) = decode_prefix(&self.utf8);
                self.utf8.drain(..consumed);
                self.passes.tail = format!("{}{}", self.passes.tail, text).chars().rev().take(2).collect::<Vec<_>>().into_iter().rev().collect();
                if let Some(probabilities) =
                    probabilities.filter(|_| !self.output.in_call() && !self.output.stopped && tag.is_none())
                {
                    let (own, listed) = only_allowed(&self.passes.generation.allowed, id, probabilities.logprob, probabilities.alternatives);
                    let alternatives: Vec<_> = listed.into_iter()
                        .filter_map(|(id, value)| {
                            let bytes = self.tokenizer.bytes(id)?;
                            Some(json!({"token": String::from_utf8_lossy(bytes), "bytes": bytes, "logprob": value}))
                        }).collect();
                    self.probabilities.push_back((text.clone(), json!({
                        "token": text, "bytes": bytes, "logprob": own, "top_logprobs": alternatives
                    })));
                }
                let deltas = self.output.push(&text);
                if self.output.stopped {
                    self.send_stop();
                } else {
                    let clean = self.output.parser.clean() && self.utf8.is_empty();
                    // the thinking budget: counted after the token is read, closed at a clean point
                    if self.passes.budget.is_some() && self.output.parser.is_reasoning() {
                        self.passes.thought += 1;
                        if self.passes.thought >= self.passes.budget.unwrap_or(usize::MAX) && clean {
                            self.passes.end = Some(End::Wrap);
                        }
                    }
                    if self.passes.end.is_none() && self.passes.force.is_some() {
                        if deltas.iter().any(|d| matches!(d, Delta::ToolStart(..) | Delta::Tool(_))) {
                            self.passes.force = None; // the model is writing a call of its own
                        } else if self.output.parser.is_content() && clean {
                            self.passes.end = Some(End::Opens);
                        }
                    }
                    if self.passes.end.is_some() {
                        self.send_stop();
                    }
                }
                for delta in &deltas {
                    match delta {
                        Delta::Text(Channel::Reasoning, text) => self.passes.live.doing("thinking", None, text),
                        Delta::Text(_, text) => self.passes.live.doing("answering", None, text),
                        Delta::ToolStart(_, name) => self.passes.live.doing(&format!("writing a tool call: {name}"), Some(name), ""),
                        Delta::Tool(_) => self.passes.live.doing("tool call complete", None, ""),
                        _ => {}
                    }
                }
                let deltas = self.annotate(deltas);
                if self.output.in_call() || self.output.stopped {
                    self.probabilities.clear();
                }
                Ok((deltas, None))
            }
            Event::Progress { read, total, cache, ms, rate } => {
                self.passes.live.progress(read, total, cache, rate);
                // Python `prompt_progress`: nothing to say before the first line or for the last 64 tokens of the read
                if !self.passes.progress || total == 0 || total - read.min(total) <= PP_DONE_TAIL {
                    return Ok((Vec::new(), None));
                }
                Ok((vec![(Delta::Progress(json!({"total": total, "cache": cache, "processed": read, "time_ms": ms})), None)], None))
            }
            Event::Done {
                completion_tokens,
                prompt_tokens,
                reused_tokens,
                finish_reason,
                prompt_ms,
                decode_ms,
                drafted,
                accepted,
            } => {
                self.passes.spent.prompt_ms += prompt_ms;
                self.passes.spent.decode_ms += decode_ms;
                self.passes.spent.generated += completion_tokens;
                self.passes.spent.drafted += drafted;
                self.passes.spent.accepted += accepted;
                self.passes.done += 1;
                if self.passes.first.is_none() {
                    self.passes.first = Some((prompt_tokens, reused_tokens));
                }
                if finish_reason == "cancel" && !self.output.stopped && self.passes.end.is_none() {
                    return Err(api_error(
                        StatusCode::BAD_GATEWAY,
                        "engine cancelled generation",
                    ));
                }
                let mut deltas = Vec::new();
                // the pass was ended by the reader to write something into the reply: do that and read the next pass
                if matches!(self.passes.end, Some(End::Wrap | End::Opens)) && !self.output.stopped {
                    if self.continue_reply(&mut deltas)? {
                        return Ok((self.annotate(deltas), None));
                    }
                }
                // the engine's reason, or "stop" when a stop string ended the reply
                let reason = if self.output.stopped || self.ended { "stop" } else { "length" };
                if !self.utf8.is_empty() {
                    let rest = String::from_utf8_lossy(&self.utf8).into_owned();
                    deltas.extend(self.output.push(&rest));
                }
                deltas.extend(self.output.finish(reason));
                let extras = self.output.extras();
                // a stop string ends the reply where it was found: the tokens read so far are the reply's (the engine may have made more before the STOP arrived).
                // A reply of several passes, or one the reader ended itself, counts the tokens it read and wrote (Python `n`).
                let completion_tokens = if self.passes.done > 1 || self.passes.end.is_some() {
                    self.passes.count
                } else if self.output.stopped {
                    self.seen
                } else {
                    completion_tokens
                };
                // later passes read the earlier ones' output as prompt: the usage keeps the first pass's figures
                let (prompt_tokens, reused_tokens) = self.passes.first.unwrap_or((prompt_tokens, reused_tokens));
                let timed = timings(prompt_tokens, reused_tokens, completion_tokens, &self.passes.spent);
                // the turn is given up here, not when the client has read the last chunk
                self.passes.slot = None;
                // Python: "tool_calls" only for a turn that ended on its own with every announced call finished; a call cut off keeps the engine's reason
                let finish = if self.output.whole() && reason == "stop" { "tool_calls" } else if reason == "cancel" { "stop" } else { reason };
                let finish: &'static str = match finish {
                    "tool_calls" => "tool_calls",
                    "length" => "length",
                    _ => "stop",
                };
                self.passes.live.finish(crate::metrics::Ended {
                    // the record keeps the engine's word (Python's `finish`); "tool_calls" is only what the reply tells the client
                    finish: if finish == "tool_calls" { "stop" } else { finish },
                    prompt_tokens: Some(prompt_tokens),
                    reused: Some(reused_tokens),
                    completion_tokens: Some(completion_tokens),
                    prompt_ms: self.passes.spent.prompt_ms,
                    decode_ms: self.passes.spent.decode_ms,
                    generated: self.passes.spent.generated,
                    drafted: self.passes.spent.drafted,
                    accepted: self.passes.spent.accepted,
                    cancelled: false,
                    engine_gen: Some(self.passes.api.engine_gen.load(Ordering::Acquire)),
                    timings: Some(timed.clone()),
                });
                Ok((
                    self.annotate(deltas),
                    Some((
                        finish,
                        json!({
                            "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens,
                            "prompt_tokens_details": {"cached_tokens": reused_tokens},
                            "completion_tokens_details": {"reasoning_tokens": self.thinking}
                        }),
                        Some(timed),
                        extras,
                    )),
                ))
            }
            Event::Error { message } => Err(crate::event_error(message)),
            Event::Refused { message } => Err(crate::refused(message)),
        }
    }
    /// The stop string that ended the reply.
    fn stop_string(&self) -> Option<String> {
        self.output.matcher.as_ref().and_then(|m| m.hit.clone())
    }

    fn send_stop(&mut self) {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
    }

    /// Write what the reader ended the pass for (the wrap-up that closes the thinking, or a forced call's opening) as if the model had written it,
    /// and send the next pass: the same prompt, the tokens of this pass, and the extra ones. Returns false when the reply ends instead: no room
    /// left to answer (it ends as "length", as without a budget), or a stop string was met in the extra text. Nothing here awaits, so a read that
    /// is dropped (the stream's heartbeat) cannot leave it half done.
    fn continue_reply(&mut self, deltas: &mut Vec<Delta>) -> Result<bool, ApiError> {
        let wrap = self.passes.end == Some(End::Wrap);
        let text = if wrap {
            self.passes.budget = None;
            format!("{}{}", if self.tokenizer.nemo { crate::nemo::WRAP_UP } else { REASONING_WRAP_UP }, self.passes.force.take().unwrap_or_default())
        } else if self.tokenizer.nemo {
            self.passes.force.take().unwrap_or_default()
        } else {
            let newlines = self.passes.tail.chars().rev().take_while(|c| *c == '\n').count();
            format!("{}{}", "\n".repeat(2usize.saturating_sub(newlines)), self.passes.force.take().unwrap_or_default())
        };
        self.passes.force = None;
        let extra = self.tokenizer.encode(&text, &[]);
        if (self.passes.max_new as i64) - (self.passes.count as i64) - (extra.len() as i64) < 1 {
            return Ok(false); // no room left to answer
        }
        for &token in &extra {
            self.passes.count += 1;
            if self.output.reasoning_now() {
                self.thinking += 1;
            }
            let bytes = self.tokenizer.bytes(token).ok_or(api_error(StatusCode::BAD_GATEWAY, "engine returned an invalid token"))?;
            let tag = if self.tokenizer.nemo { crate::nemo::piece(token) } else { None };
            deltas.extend(self.output.push(&tag.map_or_else(|| String::from_utf8_lossy(bytes), Into::into)));
        }
        if self.output.stopped {
            return Ok(false);
        }
        self.next_pass(&extra)?;
        Ok(true)
    }

    /// The next pass reads everything so far, and `extra`, as its prompt; the engine's own cache has most of it.
    fn next_pass(&mut self, extra: &[u32]) -> Result<(), ApiError> {
        let passes = &mut self.passes;
        passes.generation.prompt_ids.append(&mut passes.seg);
        passes.generation.prompt_ids.extend_from_slice(extra);
        passes.generation.max_tokens = passes.max_new - passes.count;
        passes.end = None;
        passes.run = None;
        if passes.slot.is_none() {
            passes.slot = passes.turn.take().and_then(|mut turn| turn.try_recv().ok());
        }
        let slot = passes.slot.clone().ok_or_else(unavailable)?;
        let (events, stop) = submit_pass(&passes.api, &passes.generation, true, Turn::Held(slot))?;
        self.events = events;
        self.stop = Some(stop);
        self.ended = false;
        Ok(())
    }

    fn annotate(&mut self, deltas: Vec<Delta>) -> Vec<AnnotatedDelta> {
        deltas
            .into_iter()
            .map(|delta| {
                let entries = match &delta {
                    Delta::Text(_, text) => self.take_probabilities(text),
                    _ => None,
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
    /// stream_tools: the model has started writing a call
    ToolStart(String, String),
    /// stream_tools: a piece of that call's JSON arguments
    ToolArgs(String, String),
    Tool(Call),
    /// llama.cpp's `prompt_progress` (only when the client asked with `return_progress`): the prompt is being read
    Progress(Value),
}

/// The Python server's `StopMatcher`: the answer's text cut at the first stop string; what could still be the start of one is held back.
struct StopMatcher {
    stops: Vec<String>,
    held: String,
    /// the stop string that ended the answer
    hit: Option<String>,
}

impl StopMatcher {
    fn push(&mut self, text: &str) -> String {
        if self.hit.is_some() {
            return String::new();
        }
        let buf = format!("{}{}", self.held, text);
        let first = self.stops.iter().filter_map(|s| buf.find(s.as_str()).map(|i| (i, s))).min_by_key(|(i, _)| *i);
        if let Some((i, stop)) = first {
            self.held.clear();
            self.hit = Some(stop.clone());
            return buf[..i].to_string();
        }
        let mut keep = 0;
        for s in &self.stops {
            let max = s.len().saturating_sub(1).min(buf.len());
            for k in (keep + 1..=max).rev() {
                if s.is_char_boundary(k) && buf.is_char_boundary(buf.len() - k) && buf.ends_with(&s[..k]) {
                    keep = k;
                    break;
                }
            }
        }
        self.held = buf[buf.len() - keep..].to_string();
        buf[..buf.len() - keep].to_string()
    }

    fn flush(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

/// The reply as the client sees it: the parser's events (reasoning, answer, tool calls), the answer cut at a stop string.
struct Output {
    parser: Parser,
    matcher: Option<StopMatcher>,
    stopped: bool,
    /// calls announced (`ToolStart`) and calls finished (`Call`), by id: a turn is `tool_calls` only when every announced call finished
    started: Vec<String>,
    finished: HashSet<String>,
    calls: usize,
    /// the names a call can have: the request's tools, and those its history called
    declared: Vec<String>,
    /// how many of `started` this server announced itself (a forced call's opening)
    opened: usize,
    /// the answer's text as it was sent (`strata_unread_tool_markup` is about its end)
    sent: String,
}

impl Output {
    fn new(thinking: bool, stops: Vec<String>, tools: Arc<Vec<Value>>, history: &[String], deferred: bool) -> Self {
        // the parser takes flat tool dicts (name, parameters), as the Python server hands them over: the declared tools and
        // the ones the conversation called before (a client's tool set changes between turns)
        let flat: Vec<Value> = tools.iter().map(|t| tool_function(t).clone()).collect();
        let flat = crate::normalize::with_history_tools(flat, history);
        let declared: Vec<String> = flat.iter().filter_map(|t| t["name"].as_str().map(String::from)).collect();
        Self {
            parser: {
                let p = Parser::new(thinking, &flat, true, true, deferred).streaming();
                if crate::nemo::served() { p.for_nemo(thinking) } else { p }
            },
            declared,
            opened: 0,
            sent: String::new(),
            matcher: (!stops.is_empty()).then(|| StopMatcher { stops, held: String::new(), hit: None }),
            stopped: false,
            started: Vec::new(),
            finished: HashSet::new(),
            calls: 0,
        }
    }

    /// Reasoning is being written (counted when a token arrives, before it is fed: the `</think>` token counts).
    fn reasoning_now(&self) -> bool {
        self.parser.reasoning_now()
    }

    fn in_call(&self) -> bool {
        self.parser.in_call()
    }

    fn cut(&mut self, events: Vec<Ev>) -> Vec<Delta> {
        let mut deltas = Vec::new();
        for event in events {
            if self.stopped {
                break;
            }
            match event {
                Ev::Content(text) => {
                    let text = match self.matcher.as_mut() {
                        Some(m) => {
                            let out = m.push(&text);
                            self.stopped = m.hit.is_some();
                            out
                        }
                        None => text,
                    };
                    if !text.is_empty() {
                        self.sent.push_str(&text);
                        deltas.push(Delta::Text(Channel::Content, text));
                    }
                }
                other => {
                    // a stop string does not run across a tool call or thinking
                    if let Some(held) = self.matcher.as_mut().map(StopMatcher::flush).filter(|h| !h.is_empty()) {
                        self.sent.push_str(&held);
                        deltas.push(Delta::Text(Channel::Content, held));
                    }
                    match other {
                        Ev::Reasoning(text) => {
                            if !text.is_empty() {
                                deltas.push(Delta::Text(Channel::Reasoning, text))
                            }
                        }
                        Ev::ToolStart { id, name } => {
                            self.started.push(id.clone());
                            self.calls += 1;
                            deltas.push(Delta::ToolStart(id, name));
                        }
                        Ev::ToolArgs { id, text } => deltas.push(Delta::ToolArgs(id, text)),
                        Ev::Call(call) => {
                            if !self.started.contains(&call.id) {
                                self.calls += 1;
                            }
                            self.finished.insert(call.id.clone());
                            deltas.push(Delta::Tool(call));
                        }
                        Ev::Content(_) => unreachable!(),
                    }
                }
            }
        }
        deltas
    }

    fn push(&mut self, text: &str) -> Vec<Delta> {
        if self.stopped {
            return Vec::new();
        }
        let events = self.parser.feed(text);
        self.cut(events)
    }

    /// The end of the turn: what the parser and the stop matcher still hold.
    fn finish(&mut self, reason: &str) -> Vec<Delta> {
        let mut deltas = Vec::new();
        if !self.stopped {
            let events = self.parser.finish(Some(reason));
            deltas.extend(self.cut(events));
        }
        if !self.stopped {
            if let Some(held) = self.matcher.as_mut().map(StopMatcher::flush).filter(|h| !h.is_empty()) {
                self.sent.push_str(&held);
                deltas.push(Delta::Text(Channel::Content, held));
            }
        }
        deltas
    }

    /// What the reply says about tool calls that were none (`strata_rejected_tool_calls`, `strata_unread_tool_markup`).
    fn extras(&self) -> Map<String, Value> {
        let mut out = Map::new();
        let rejected = markup::rejected(&self.parser.unread_names, &self.declared);
        if !self.declared.is_empty() {
            // a call that was announced and cut off is in no text: the client still hears of it
            let cut = || self.started.iter().skip(self.opened).any(|id| !self.finished.contains(id)).then(|| json!({"reason": "cut_off", "chars": 0}));
            if let Some(unread) = markup::unread_tail(&self.sent, &rejected).or_else(cut) {
                out.insert("strata_unread_tool_markup".into(), unread);
            }
        }
        if !rejected.is_empty() {
            out.insert("strata_rejected_tool_calls".into(), Value::Array(rejected));
        }
        out
    }

    /// Python: `tool_calls` only when the turn ended on its own and every call that was announced was finished.
    fn whole(&self) -> bool {
        self.calls > 0 && self.started.iter().all(|id| self.finished.contains(id))
    }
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
        let effort = prompt::template_effort(crate::dialect::current(), request.reasoning_effort.as_ref(), request.reasoning.as_ref(), request.chat_template_kwargs.as_ref(), &py_repr).unwrap();
        let rendered = prompt::render(
            &tokenizer,
            &request.messages,
            &request.tools,
            effort,
            true,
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

/// `strata-api --parse`: the output parser alone, for the differential check against the Python server's OutputParser
/// (bench/serve/parser_oracle.py). One JSON object per line in (`text`, `tools`, `thinking`, `finish`), one out (`got`).
pub fn parse_lines(input: &str) -> String {
    let mut out = String::new();
    for line in input.lines().filter(|l| !l.trim().is_empty()) {
        let row: Value = serde_json::from_str(line).expect("a JSON line");
        let tools: Vec<Value> = row["tools"].as_array().cloned().unwrap_or_default();
        let thinking = row["thinking"].as_bool().unwrap_or(false);
        let text = row["text"].as_str().unwrap_or("");
        let finish = row["finish"].as_str().unwrap_or("stop");
        let w = crate::toolparse::parse_whole(text, &tools, thinking, finish);
        let calls: Vec<Value> = w.calls.into_iter().map(|c| json!([c.name, Value::Object(c.arguments)])).collect();
        let mut got = json!({"content": w.content, "reasoning": w.reasoning, "calls": calls, "unread": w.unread, "notes": w.notes});
        if std::env::var("PARSE_STREAM").is_ok_and(|v| v == "1") {
            got["announced"] = json!(w.announced.iter().map(|(n, a)| json!([n, a])).collect::<Vec<_>>());
        }
        out.push_str(&json!({"name": row["name"], "got": got}).to_string());
        out.push('\n');
    }
    out
}
