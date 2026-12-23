mod chat;
mod engine;
mod prompt;
mod runconfig;
mod mini_re;
mod normalize;
mod markup;
mod models;
mod jobs;
mod jsonsplit;
mod seamless;
mod structured;
mod tokenizer;
mod toolparse;
mod metrics;
mod vision;

use engine::{Engine, Event, Job};
use http_body_util::{combinators::UnsyncBoxBody, BodyExt, Full, Limited, StreamBody};
use hyper::body::{Bytes, Frame, Incoming};
use hyper::header::{CACHE_CONTROL, CONTENT_TYPE};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{HeaderMap, Method, Request, Response, StatusCode};
use hyper_util::rt::{TokioIo, TokioTimer};
use serde::Deserialize;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::env;
use std::fmt::Write;
use std::io;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;
use subtle::ConstantTimeEq;
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::TcpListener;
use tokio::signal::unix::{signal, SignalKind};
use tokio::sync::{mpsc, watch, Semaphore};
use tokio_stream::{wrappers::ReceiverStream, StreamExt};

const VOCAB_SIZE: u32 = 248320; // Qwen4, strata-wm/src/serve.rs
// A conversation is sent whole until the client uses `strata_base`: 75 MB / 28k messages has been measured in use.
const BODY_LIMIT: usize = 1024 * 1024 * 1024;

#[derive(Clone)]
struct Api {
    model: Arc<str>,
    key: Arc<str>,
    /// no API key configured (`STRATA_API_KEY` unset, as the Python server: loopback only): every request is let in
    keyless: bool,
    context: Arc<AtomicUsize>,
    tokenizer: Option<Arc<tokenizer::Tokenizer>>,
    seamless: Option<Arc<seamless::Seamless>>,
    /// the picture reader (`STRATA_API_VISION`: a run config's vision section); None = text only, pictures are refused
    vision: Option<Arc<vision::Vision>>,
    started: u64,
    jobs: mpsc::Sender<Job>,
    shutdown: watch::Sender<bool>,
    slot: Arc<Semaphore>,
    /// lines for the engine's background jobs (`JOB`, `JSTOP`, `JSHARE`, `JSTAT`), and the job lines it sends back (taken once by the job worker)
    bg: mpsc::UnboundedSender<String>,
    job_lines: Arc<std::sync::Mutex<Option<mpsc::UnboundedReceiver<String>>>>,
    /// counts the engine processes started: a job belongs to one of them
    engine_gen: Arc<std::sync::atomic::AtomicU64>,
    /// what `/metrics` shows: the running request, the last ones, the totals
    metrics: Arc<metrics::Metrics>,
}

impl Api {
    fn authorize(&self, headers: &HeaderMap) -> Result<(), ApiError> {
        if self.keyless {
            return Ok(());
        }
        let bearer = headers
            .get("authorization")
            .and_then(|value| value.to_str().ok())
            .filter(|value| value.get(..7).is_some_and(|b| b.eq_ignore_ascii_case("bearer ")))
            .map(|value| value[7..].trim());
        let key = headers
            .get("x-api-key")
            .and_then(|value| value.to_str().ok());
        if [bearer, key]
            .into_iter()
            .flatten()
            .any(|value| bool::from(value.as_bytes().ct_eq(self.key.as_bytes())))
        {
            Ok(())
        } else {
            Err(api_error(StatusCode::UNAUTHORIZED, "missing or wrong API key"))
        }
    }

    fn loaded(&self) -> bool {
        self.context() > 0
    }

    fn context(&self) -> usize {
        self.context.load(Ordering::Acquire)
    }

    /// llama.cpp's `/props` (Python `_props`): the context, the model card's sampling for a thinking request, one slot, the chat template
    fn props(&self) -> Value {
        let mut props = json!({
            "default_generation_settings": {"n_ctx": self.context(), "params": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "n_predict": -1}},
            "total_slots": 1,
            "model_alias": self.model.as_ref(),
            "chat_template": include_str!("../qwen4_chat_template.jinja").replace("\r\n", "\n"), // Python reads the file in text mode: LF
            "chat_template_caps": {"supports_tools": true, "supports_tool_calls": true, "supports_system_role": true,
                                   "supports_parallel_tool_calls": true, "supports_preserve_reasoning": true},
            "modalities": {"vision": self.vision.is_some()},
            "models_autoload": true,
            "is_sleeping": false,
        });
        if let Ok(path) = env::var("STRATA_API_MODEL_PATH") {
            props["model_path"] = json!(path);
        }
        props
    }

    fn model(&self) -> Value {
        let context = self.context();
        json!({
            "id": self.model.as_ref(), "object": "model", "created": self.started, "owned_by": "strata",
            "status": { "value": "loaded" },
            "max_model_len": context, "context_length": context, "max_context_length": context,
            "limit": {"context": context, "output": context.saturating_sub(8)},
            "meta": {"n_ctx": context, "llamaswap": {"max_output_tokens": context.saturating_sub(8)}},
            "architecture": {"input_modalities": if self.vision.is_some() { json!(["text", "image"]) } else { json!(["text"]) }, "output_modalities": ["text"]}
        })
    }
}

pub(crate) struct ApiError(StatusCode, std::borrow::Cow<'static, str>);

/// An error with a fixed or a built message.
pub(crate) fn api_error(status: StatusCode, message: impl Into<std::borrow::Cow<'static, str>>) -> ApiError {
    ApiError(status, message.into())
}

type HttpResponse = Response<UnsyncBoxBody<Bytes, Infallible>>;

fn text_response(body: String) -> HttpResponse {
    let mut response = Response::new(Full::new(Bytes::from(body)).boxed_unsync());
    response.headers_mut().insert(CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8".parse().unwrap());
    response
}

fn json_response(status: StatusCode, body: Value) -> HttpResponse {
    let mut response = Response::new(Full::new(Bytes::from(body.to_string())).boxed_unsync());
    *response.status_mut() = status;
    response
        .headers_mut()
        .insert(CONTENT_TYPE, "application/json".parse().unwrap());
    response
}

impl ApiError {
    fn response(self) -> HttpResponse {
        let kind = if self.0 == StatusCode::UNAUTHORIZED {
            "authentication_error"
        } else if self.0.is_server_error() {
            "server_error"
        } else {
            "invalid_request_error"
        };
        json_response(
            self.0,
            json!({ "error": self.detail(kind) }),
        )
    }

    /// The `error` object, with the field and code a client can act on where there are any.
    fn detail(self, kind: &str) -> Value {
        let mut error = json!({"type": kind, "message": self.1});
        if self.is_other_model() {
            error["param"] = "model".into();
            error["code"] = "model_not_found".into();
        }
        error
    }

    fn is_other_model(&self) -> bool {
        self.0 == StatusCode::NOT_FOUND && self.1.starts_with("The model '")
    }
}

fn health(api: &Api) -> HttpResponse {
    let context = api.context();
    let loaded = context > 0;
    let (status, label) = if loaded {
        (StatusCode::OK, "ok")
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, "unavailable")
    };
    json_response(
        status,
        json!({
            "status": label, "model": api.model.as_ref(), "max_context": context,
            "loaded": loaded, "family": "qwen4", "api_key": !api.keyless, "service": "strata",
            // what this server does (the Python server's fields): no pictures yet, the seamless view and `strata_base` yes
            "images": api.vision.is_some(), "image_generation": false,
            "seamless": if api.seamless.is_some() { "opt-in" } else { "off" },
            "seamless_base": api.seamless.is_some(),
            // the compaction jobs (an oversize request admitted while one runs, a request waiting for one) are not in the Rust server yet
            "seamless_oversize": api.seamless.is_some(),
            "seamless_wait": api.seamless.is_some(),
        }),
    )
}

async fn route(api: Api, request: Request<Incoming>) -> Result<HttpResponse, ApiError> {
    let path = request.uri().path();
    match (request.method(), path) {
        (&Method::GET, "/health" | "/api/health") => Ok(health(&api)),
        (&Method::GET, "/v1/seamless") => Ok(json_response(
            StatusCode::OK,
            match &api.seamless {
                Some(seam) => seam.status(),
                None => json!({"mode": env::var("STRATA_SEAMLESS").unwrap_or_else(|_| "opt-in".into()), "started": false}),
            },
        )),
        (&Method::GET, "/props") => {
            api.authorize(request.headers())?;
            // `?model=NAME`: only the served model (Python: svc.model_names())
            let asked = request.uri().query().and_then(|q| q.split('&').find_map(|p| p.strip_prefix("model="))).map(str::to_owned);
            if asked.as_deref().is_some_and(|m| !models::known(&api.model, m)) {
                return Err(api_error(StatusCode::NOT_FOUND, "model not found"));
            }
            if !api.loaded() {
                return Err(api_error(StatusCode::SERVICE_UNAVAILABLE, "the engine is not running"));
            }
            Ok(json_response(StatusCode::OK, api.props()))
        }
        (&Method::GET, "/metrics") => {
            api.authorize(request.headers())?;
            let query = request.uri().query().unwrap_or("");
            let accept = request.headers().get("accept").and_then(|v| v.to_str().ok()).unwrap_or("");
            api.metrics.set_info(&engine::info_lines());
            let (context, generation) = (api.context(), api.engine_gen.load(std::sync::atomic::Ordering::Acquire));
            // a scraper (Accept: text/plain or openmetrics, or ?format=prometheus) gets the text with vLLM's names; anything else the JSON
            if query.contains("format=prometheus") || accept.contains("openmetrics") || accept.contains("text/plain") {
                return Ok(text_response(api.metrics.prometheus_vllm(&api.model, context, api.vision.is_some(), generation)));
            }
            Ok(json_response(StatusCode::OK, api.metrics.json(&api.model, context, api.vision.is_some(), generation, query.contains("requests=all"))))
        }
        (&Method::GET, "/metrics/prometheus") => {
            api.authorize(request.headers())?;
            Ok(text_response(api.metrics.prometheus_llamacpp(api.loaded())))
        }
        (&Method::GET, "/v1/models" | "/models") => {
            api.authorize(request.headers())?;
            let data = if api.loaded() {
                vec![api.model()]
            } else {
                vec![]
            };
            Ok(json_response(
                StatusCode::OK,
                json!({ "object": "list", "data": data }),
            ))
        }
        (&Method::GET, path) if path.starts_with("/v1/models/") || path.starts_with("/models/") => {
            api.authorize(request.headers())?;
            let id = path.split_once("/models/").unwrap().1;
            if api.loaded() && models::known(&api.model, id) {
                Ok(json_response(StatusCode::OK, api.model()))
            } else {
                Err(api_error(StatusCode::NOT_FOUND, "model not found"))
            }
        }
        (&Method::POST, "/internal/generate") => {
            generate(api.clone(), request_json(&api, request).await?).await
        }
        (&Method::POST, "/v1/chat/completions" | "/chat/completions") => {
            let (headers, body) = read_body(&api, request).await?;
            chat::handle(api.clone(), headers, body).await
        }
        // an Anthropic client given ".../v1" as its base posts /v1/v1/messages
        (&Method::POST, "/v1/messages" | "/v1/v1/messages") => {
            let reply = async { chat::messages_api::handle(api.clone(), read_body(&api, request).await?.1).await };
            Ok(reply.await.unwrap_or_else(chat::messages_api::error_response))
        }
        (&Method::POST, "/v1/messages/count_tokens" | "/v1/v1/messages/count_tokens") => {
            let reply = async { chat::messages_api::count_tokens(api.clone(), read_body(&api, request).await?.1).await };
            Ok(reply.await.unwrap_or_else(chat::messages_api::error_response))
        }
        (&Method::POST, "/v1/responses") => {
            let reply = async { chat::responses_api::handle(api.clone(), read_body(&api, request).await?.1).await };
            Ok(reply.await.unwrap_or_else(|e| e.response()))
        }
        // retrieve, delete, cancel, compact: nothing is stored
        (&Method::POST, path) if path.starts_with("/v1/responses/") => {
            read_body(&api, request).await?;
            Ok(chat::responses_api::plain(StatusCode::NOT_FOUND, "this server keeps no responses (stateless); send the whole conversation to POST /v1/responses", Some("not_found")))
        }
        _ => Err(api_error(StatusCode::NOT_FOUND, "not found")),
    }
}

async fn request_json<T: serde::de::DeserializeOwned>(
    api: &Api,
    request: Request<Incoming>,
) -> Result<T, ApiError> {
    let (_, body) = read_body(api, request).await?;
    serde_json::from_slice(&body).map_err(|_| api_error(StatusCode::BAD_REQUEST, "invalid request body"))
}

async fn read_body(api: &Api, request: Request<Incoming>) -> Result<(HeaderMap, Bytes), ApiError> {
    api.authorize(request.headers())?;
    let headers = request.headers().clone();
    // read straight into one buffer of the announced size (a chat re-sent whole is tens of megabytes: no second copy of it); an announced size is
    // believed up to 256 MB, past that the buffer grows with what arrives
    let announced = headers.get(hyper::header::CONTENT_LENGTH).and_then(|v| v.to_str().ok()?.parse::<usize>().ok()).unwrap_or(0).min(256 << 20);
    let body = tokio::time::timeout(Duration::from_secs(120), async {
        let mut body = Limited::new(request.into_body(), BODY_LIMIT);
        let mut buffer = Vec::with_capacity(announced);
        while let Some(frame) = body.frame().await {
            if let Ok(data) = frame?.into_data() {
                buffer.extend_from_slice(&data);
            }
        }
        Ok::<_, Box<dyn std::error::Error + Send + Sync>>(buffer)
    })
    .await
    .map_err(|_| api_error(StatusCode::REQUEST_TIMEOUT, "request body timed out"))?
    .map_err(|err| {
        if err.is::<http_body_util::LengthLimitError>() {
            api_error(StatusCode::PAYLOAD_TOO_LARGE, "request body too large")
        } else {
            api_error(StatusCode::BAD_REQUEST, "could not read request body")
        }
    })?;
    Ok((headers, body.into()))
}

async fn serve_connection(api: Api, io: impl AsyncRead + AsyncWrite + Unpin) {
    let service = service_fn(|request| {
        let api = api.clone();
        async move { Ok::<_, Infallible>(route(api, request).await.unwrap_or_else(ApiError::response)) }
    });
    let _ = http1::Builder::new()
        .timer(TokioTimer::new())
        .header_read_timeout(Duration::from_secs(10))
        .serve_connection(TokioIo::new(io), service)
        .await;
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct Generate {
    prompt_ids: Vec<u32>,
    max_tokens: usize,
    #[serde(default)]
    stream: bool,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<u8>,
    min_p: Option<f32>,
    seed: Option<u64>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    repetition_penalty: Option<f32>,
    penalty_last_n: Option<i64>,
    logit_bias: Option<std::collections::BTreeMap<u32, f32>>,
    logprobs: Option<u8>,
    /// the `/metrics` guard of this request, started when it has the engine's turn (the first pass of a reply only)
    #[serde(skip)]
    metrics_id: Option<String>,
    /// ask the engine for the prompt's progress (`return_progress` on a stream)
    #[serde(skip)]
    progress: bool,
    /// `strata_checkpoint: false`: a one-shot call whose turn no later request extends, so the engine keeps no conversation checkpoint for it
    #[serde(skip)]
    no_checkpoint: bool,
    /// read the prompt and make no token (the read-ahead after a reply)
    #[serde(skip)]
    prefill_only: bool,
    /// the request's pictures (`GENI`): the embeddings file and the key of each; the file is removed with the last holder of this
    #[serde(skip)]
    embeddings: Option<Arc<vision::Embeddings>>,
}

impl Generate {
    fn command(&self, context: usize) -> Result<String, ApiError> {
        let bad = |msg| api_error(StatusCode::BAD_REQUEST, msg);
        if self.prompt_ids.is_empty() || self.prompt_ids.iter().any(|id| *id >= VOCAB_SIZE) {
            return Err(bad("expected nonempty Qwen4 prompt token IDs"));
        }
        if (self.max_tokens == 0) != self.prefill_only || self.max_tokens > context.saturating_sub(self.prompt_ids.len()) {
            return Err(bad("prompt and output must fit in the engine context"));
        }
        // What the Python server's `sampling_keys` writes, under the same conditions, so that a value it would leave out (a temperature of 0 or less,
        // a top_p of 1 or more, a min_p outside (0, 1], a seed of 0) is left out here too and the engine uses its own default; the rest reaches the
        // engine as it is, and the engine's `ERR` for a value it refuses is a 400 (`Reader`), as with the Python server.
        let mut line = format!("GEN {}", self.max_tokens);
        if self.prefill_only {
            line.push_str(" prefill=1");
        }
        if let Some(t) = self.temperature.filter(|t| *t > 0.0) {
            write!(line, " temperature={t}").unwrap();
        }
        if let Some(p) = self.top_p.filter(|p| *p < 1.0) {
            write!(line, " top_p={p}").unwrap();
        }
        if let Some(k) = self.top_k {
            write!(line, " top_k={k}").unwrap();
        }
        if let Some(m) = self.min_p.filter(|m| *m > 0.0 && *m <= 1.0) {
            write!(line, " min_p={m}").unwrap();
        }
        if let Some(seed) = self.seed.filter(|s| *s > 0) {
            write!(line, " seed={seed}").unwrap();
        }
        let presence = self.presence_penalty.unwrap_or(0.0);
        let frequency = self.frequency_penalty.unwrap_or(0.0);
        let repetition = self.repetition_penalty.unwrap_or(1.0);
        for (key, value) in [("penalty_present", presence), ("penalty_freq", frequency)] {
            if value != 0.0 {
                write!(line, " {key}={value}").unwrap();
            }
        }
        if repetition != 1.0 {
            write!(line, " penalty_repeat={repetition}").unwrap();
        }
        let last_n = self.penalty_last_n.filter(|n| *n > 0).unwrap_or(64);
        if last_n != 64 {
            write!(line, " penalty_last_n={last_n}").unwrap();
        }
        if self.no_checkpoint {
            line.push_str(" ckpt=0");
        }
        if let Some(k) = self.logprobs {
            if k > 20 {
                return Err(bad("top_logprobs must be between 0 and 20"));
            }
            write!(line, " logprobs={k}").unwrap();
        }
        if let Some(biases) = self.logit_bias.as_ref().filter(|values| !values.is_empty()) {
            if biases
                .iter()
                .any(|(&id, value)| id >= VOCAB_SIZE || !(-100.0..=100.0).contains(value))
                || (biases.len() == VOCAB_SIZE as usize
                    && biases.values().all(|&value| value == -100.0))
            {
                return Err(bad("invalid logit_bias"));
            }
            line.push_str(" logit_bias=");
            for (index, (id, value)) in biases.iter().enumerate() {
                if index != 0 {
                    line.push(',');
                }
                write!(line, "{id}:{value}").unwrap();
            }
        }
        if let Some(pictures) = &self.embeddings {
            // #2228: the pictures' keys (hex, in prompt order): the engine matches a picture by them, not by its embeddings
            write!(line, " img_keys={}", pictures.keys.join(",")).unwrap();
            write!(line, " {}", pictures.path.display()).unwrap();
            line.replace_range(0..3, "GENI");
        }
        line.push(' ');
        for (index, id) in self.prompt_ids.iter().enumerate() {
            if index > 0 {
                line.push(',');
            }
            write!(line, "{id}").unwrap();
        }
        line.push('\n');
        Ok(line)
    }
}

fn unavailable() -> ApiError {
    api_error(StatusCode::SERVICE_UNAVAILABLE, "engine unavailable")
}

/// Where a pass gets the engine's turn.
pub enum Turn {
    /// wait for it and release it when the job ends (a request of one pass)
    Own,
    /// wait for it, and hand it to the caller too (through the channel) so that later passes of the reply keep it
    Share(tokio::sync::oneshot::Sender<Arc<tokio::sync::OwnedSemaphorePermit>>),
    /// a later pass of a reply that holds the turn already
    Held(Arc<tokio::sync::OwnedSemaphorePermit>),
}

/// Queue a generation for the engine: like the Python server's single request turn, a request waits for the one before
/// it (a stream sends keep-alive comments meanwhile) and a client that goes away while queued never takes the turn.
fn submit(
    api: &Api,
    request: &Generate,
    queue: bool,
) -> Result<(mpsc::Receiver<Event>, tokio::sync::oneshot::Sender<()>), ApiError> {
    submit_pass(api, request, queue, Turn::Own)
}

/// One pass of a reply (see `Turn`).
fn submit_pass(
    api: &Api,
    request: &Generate,
    queue: bool,
    turn: Turn,
) -> Result<(mpsc::Receiver<Event>, tokio::sync::oneshot::Sender<()>), ApiError> {
    let context = api.context();
    if context == 0 {
        return Err(unavailable());
    }
    let command = request.command(context)?;
    // the internal route does not queue: a busy engine is a 429 at once
    let early = if queue || matches!(turn, Turn::Held(_)) {
        None
    } else {
        Some(api.slot.clone().try_acquire_owned().map_err(|_| api_error(StatusCode::TOO_MANY_REQUESTS, "engine busy"))?)
    };
    let (events, rx) = mpsc::channel(32);
    let (stop, stop_request) = tokio::sync::oneshot::channel();
    let logprobs = request.logprobs.is_some();
    let progress = request.progress;
    let (metrics_id, prompt_len, max_tokens) = (request.metrics_id.clone(), request.prompt_ids.len(), request.max_tokens);
    let api = api.clone();
    tokio::spawn(async move {
        let wait = Duration::from_secs(
            env::var("STRATA_API_QUEUE_S").ok().and_then(|v| v.parse().ok()).unwrap_or(3600),
        );
        let slot = match turn {
            Turn::Held(slot) => slot,
            turn => {
                let slot = match early {
                    Some(slot) => slot,
                    None => {
                        let _waiting = metrics::Waiting::new(&api.metrics);
                        tokio::select! {
                        slot = api.slot.clone().acquire_owned() => match slot {
                            Ok(slot) => slot,
                            Err(_) => return,
                        },
                        _ = events.closed() => return,
                        _ = tokio::time::sleep(wait) => {
                            let _ = events.send(Event::Error { message: "engine busy" }).await;
                            return;
                        }
                        }
                    }
                };
                let slot = Arc::new(slot);
                if let Some(id) = &metrics_id {
                    api.metrics.start(id, prompt_len, max_tokens);
                }
                if let Turn::Share(to) = turn {
                    let _ = to.send(slot.clone());
                }
                slot
            }
        };
        let abandoned: Option<Arc<dyn Fn(&Event) + Send + Sync>> = metrics_id.clone().map(|id| {
                    let metrics = api.metrics.clone();
                    Arc::new(move |done: &Event| metrics.amend(&id, done)) as Arc<dyn Fn(&Event) + Send + Sync>
                });
                let job = Job { command, logprobs, events: events.clone(), progress, slot, stop_request, abandoned };
        tokio::select! {
            sent = api.jobs.send(job) => {
                if sent.is_err() {
                    let _ = events.send(Event::Error { message: "engine unavailable" }).await;
                }
            }
            _ = events.closed() => {}
        }
    });
    Ok((rx, stop))
}

/// `None` is a keep-alive comment; `Some(text)` is a data event, except that text starting with ": " (never JSON, never `[DONE]`) is
/// written as the comment it is (the seamless wait: `: strata-seamless waiting 5`).
fn sse_response(
    stream: impl tokio_stream::Stream<Item = Option<String>> + Send + 'static,
) -> HttpResponse {
    let stream = stream.map(|data| {
        let bytes = match data {
            // a comment, or a named event with its own data line (no JSON text starts with either)
            Some(whole) if whole.starts_with(": ") || whole.starts_with("event: ") => Bytes::from(format!("{whole}\n\n")),
            Some(data) => Bytes::from(format!("data: {data}\n\n")),
            None => Bytes::from_static(b": keep-alive\n\n"),
        };
        Ok(Frame::data(bytes))
    });
    let mut response = Response::new(StreamBody::new(stream).boxed_unsync());
    response
        .headers_mut()
        .insert(CONTENT_TYPE, "text/event-stream".parse().unwrap());
    response
        .headers_mut()
        .insert(CACHE_CONTROL, "no-cache".parse().unwrap());
    response
}

async fn generate(api: Api, request: Generate) -> Result<HttpResponse, ApiError> {
    let (mut rx, _stop) = submit(&api, &request, false)?;
    if request.stream {
        return Ok(sse_response(
            ReceiverStream::new(rx).map(|event| Some(event_json(&event))),
        ));
    }
    let mut token_ids = Vec::new();
    let mut probabilities = Vec::new();
    while let Some(event) = rx.recv().await {
        match event {
            Event::Token {
                id,
                probabilities: token_probs,
            } => {
                token_ids.push(id);
                if request.logprobs.is_some() {
                    probabilities.push(token_probs);
                }
            }
            done @ Event::Done { .. } => {
                let mut body = json!({ "token_ids": token_ids, "result": done });
                if request.logprobs.is_some() {
                    body["probabilities"] = json!(probabilities);
                }
                return Ok(json_response(StatusCode::OK, body));
            }
            Event::Error { message } => return Err(api_error(StatusCode::BAD_GATEWAY, message)),
            Event::Refused { message } => return Err(api_error(StatusCode::BAD_REQUEST, message)),
            Event::Progress { .. } => {} // only a job that asked gets them; this route does not
        }
    }
    Err(unavailable())
}

fn event_json(event: &Event) -> String {
    serde_json::to_string(event).expect("engine event is serializable")
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args_os().skip(1);
    if env::args_os().nth(1).as_deref() == Some(std::ffi::OsStr::new("--parse")) {
        let mut input = String::new();
        io::Read::read_to_string(&mut io::stdin(), &mut input)?;
        print!("{}", chat::parse_lines(&input));
        return Ok(());
    }
    if env::args_os().nth(1).as_deref() == Some(std::ffi::OsStr::new("--prepare")) {
        return prepare_mode().await;
    }
    if env::args_os().nth(1).as_deref() == Some(std::ffi::OsStr::new("--chain")) {
        return chain_mode();
    }
    if env::args_os().nth(1).as_deref() == Some(std::ffi::OsStr::new("--seam")) {
        return seam_mode();
    }
    if env::args_os().nth(1).as_deref() == Some(std::ffi::OsStr::new("--bench-chain")) {
        return bench_chain(env::args_os().nth(2).ok_or_else(|| io::Error::other("--bench-chain FILE"))?);
    }
    if env::args_os().nth(1).as_deref() == Some(std::ffi::OsStr::new("--config")) {
        return Err(runconfig::run(env::args_os().skip(2)).into());
    }
    runconfig::sampling().map_err(io::Error::other)?;
    let usage = || {
        io::Error::other(
        "usage: strata-api --config FILE [--host H] [--port N] | strata-api <loopback-address:port> <model-id> -- <engine> [args...] (STRATA_API_KEY required, STRATA_API_TOKENIZER points to the pack tokenizer directory for chat)"
    )
    };
    let bind: SocketAddr = args
        .next()
        .and_then(|arg| arg.into_string().ok())
        .ok_or_else(usage)?
        .parse()?;
    let model = args
        .next()
        .and_then(|arg| arg.into_string().ok())
        .filter(|id| {
            !id.is_empty()
                && id
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"-._".contains(&b))
        })
        .ok_or_else(usage)?;
    if !bind.ip().is_loopback() || args.next().as_deref() != Some(std::ffi::OsStr::new("--")) {
        return Err(usage().into());
    }
    let program = args.next().ok_or_else(usage)?;
    // unset: keyless (the address is loopback, checked above); set but empty: a mistake, as in the Python server
    let key = match env::var("STRATA_API_KEY") {
        Ok(value) if value.trim().is_empty() => return Err(usage().into()),
        Ok(value) => value,
        Err(_) => String::new(),
    };
    let listener = TcpListener::bind(bind).await?;
    let tokenizer = env::var_os("STRATA_API_TOKENIZER")
        .map(|dir| tokenizer::Tokenizer::load(std::path::Path::new(&dir)).map(Arc::new))
        .transpose()?;
    if let Some(tokenizer) = &tokenizer {
        chat::VOCAB_FOR_BIAS.store(tokenizer.len(), std::sync::atomic::Ordering::Relaxed);
    }
    let mut term = signal(SignalKind::terminate())?;
    let mut interrupt = signal(SignalKind::interrupt())?;
    let mut args = args.collect::<Vec<_>>();
    // Pictures: the reader starts first (as in the Python server), and a reader that does not start leaves the server text only
    let vision = match env::var_os("STRATA_API_VISION") {
        Some(path) => match vision::VisionConfig::load(std::path::Path::new(&path)).and_then(|c| vision::Vision::new(c).map_err(|e| e.to_string())) {
            Ok(v) => match v.warm().await {
                Ok(()) => {
                    if !args.iter().any(|a| a == "--vision") {
                        args.push("--vision".into()); // the engine takes GENI embeddings
                    }
                    eprintln!("[strata] pictures: the reader is running");
                    Some(Arc::new(v))
                }
                Err(why) => {
                    eprintln!("[strata] the picture reader did not start ({why}); text only");
                    v.shutdown().await;
                    None
                }
            },
            Err(why) => return Err(io::Error::other(format!("STRATA_API_VISION: {why}")).into()),
        },
        None => None,
    };
    let (mut api, worker) = tokio::select! {
        result = start_api(model, key, &program, &args, Some(Duration::from_secs(1))) => result?,
        _ = term.recv() => return Ok(()),
        _ = interrupt.recv() => return Ok(()),
    };
    api.tokenizer = tokenizer;
    api.vision = vision;
    api.seamless = match env::var_os("STRATA_SEAMLESS_DIR") {
        Some(dir) if env::var("STRATA_SEAMLESS").map_or(true, |m| m.trim().to_ascii_lowercase() != "off") => {
            let hash_keep = env::var("STRATA_SEAMLESS_HASH_KEEP").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
            let store = Arc::new(seamless::Seamless::open(dir.into(), hash_keep, api.context.load(std::sync::atomic::Ordering::Acquire))?);
            eprintln!("[seamless] {} records", store.record_count());
            // the compaction jobs need the tokenizer (they render prompts) and the engine's job lines
            if let Some(tokenizer) = api.tokenizer.clone() {
                if let Some(lines) = api.job_lines.lock().unwrap().take() {
                    store.start_worker(
                        jobs::Env { tokenizer, bg: api.bg.clone(), engine_gen: api.engine_gen.clone(), slot: api.slot.clone() },
                        lines,
                    );
                }
            }
            Some(store)
        }
        _ => None,
    };
    eprintln!("strata-api listening on {}", listener.local_addr()?);
    let result = loop {
        tokio::select! {
            _ = term.recv() => break Ok(()),
            _ = interrupt.recv() => break Ok(()),
            accepted = listener.accept() => match accepted {
                Ok((connection, _)) => { tokio::spawn(serve_connection(api.clone(), connection)); }
                Err(error) => break Err(error),
            }
        }
    };
    drop(listener);
    api.shutdown.send_replace(true);
    worker.await?;
    if let Some(v) = &api.vision {
        v.shutdown().await;
    }
    result?;
    Ok(())
}

async fn start_api(
    model: String,
    key: String,
    program: &std::ffi::OsString,
    args: &[std::ffi::OsString],
    restart_delay: Option<Duration>,
) -> io::Result<(Api, tokio::task::JoinHandle<()>)> {
    let (engine, context) = Engine::start(program, args).await?;
    let (jobs, rx) = mpsc::channel(1);
    let (shutdown, stopping) = watch::channel(false);
    let context = Arc::new(AtomicUsize::new(context));
    let restart = restart_delay.map(|delay| (program.clone(), args.to_vec(), delay));
    let (bg, commands) = mpsc::unbounded_channel();
    let (lines, job_lines) = mpsc::unbounded_channel();
    let engine_gen = Arc::new(std::sync::atomic::AtomicU64::new(1));
    let worker = tokio::spawn(engine::supervise(
        engine,
        rx,
        engine::Side { commands, lines },
        engine_gen.clone(),
        context.clone(),
        restart,
        stopping,
    ));
    let api = Api {
        model: model.into(),
        keyless: key.is_empty(),
        key: key.into(),
        context,
        tokenizer: None,
        seamless: None,
        vision: None,
        started: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()),
        jobs,
        shutdown,
        slot: Arc::new(Semaphore::new(1)),
        bg,
        job_lines: Arc::new(std::sync::Mutex::new(Some(job_lines))),
        engine_gen,
        metrics: metrics::Metrics::new(),
    };
    Ok((api, worker))
}

#[cfg(test)]
mod smoke;

/// `strata-api --prepare`: the oracle mode. Reads one chat request per line (JSON) on stdin, prepares each one with the code that
/// serves (`chat::prepare`) and prints `{"ids":[...],"effort":"..","forced":..}` or `{"error":".."}` per line. No engine, no port.
/// STRATA_API_TOKENIZER points to the pack's tokenizer directory. `bench/serve/rust_corpus_check.py` compares this with the GEN lines
/// the Python server sent to the mock engine.
async fn prepare_mode() -> Result<(), Box<dyn std::error::Error>> {
    use std::io::{BufRead, Write};
    let dir = env::var_os("STRATA_API_TOKENIZER").ok_or_else(|| io::Error::other("STRATA_API_TOKENIZER is not set"))?;
    let tokenizer = Arc::new(tokenizer::Tokenizer::load(std::path::Path::new(&dir))?);
    let stdin = io::stdin();
    let mut out = io::stdout().lock();
    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let answer = match chat::parse(line.as_bytes()) {
            Err(err) => serde_json::json!({"error": err.1}),
            Ok(parsed) => {
                let mut request = parsed.request;
                let t = std::time::Instant::now();
                let r = chat::prepare(&tokenizer, &mut request, &parsed.messages, None).await;
                let took = t.elapsed();
                match r {
                    Ok(p) => {
                        let thinking = p.effort != "off";
                        let line = chat::generate_for(&mut request, p.ids.clone(), thinking, 147456).and_then(|g| g.command(147456));
                        match line {
                            Ok(l) => serde_json::json!({"ids": p.ids, "effort": p.effort, "forced": p.forced, "gen": l.trim_end().rsplit_once(' ').map(|x| x.0).unwrap_or(""), "ms": took.as_secs_f64() * 1e3}),
                            Err(err) => serde_json::json!({"ids": p.ids, "effort": p.effort, "forced": p.forced, "gen_error": err.1, "ms": took.as_secs_f64() * 1e3}),
                        }
                    }
                    Err(err) => serde_json::json!({"error": err.1}),
                }
            }
        };
        writeln!(out, "{answer}")?;
    }
    Ok(())
}

/// `strata-api --chain`: one chat request (JSON) per stdin line -> `{"messages": [...normalised...], "chain": [hex...]}` or `{"error": ".."}`.
/// `bench/serve/rust_chain_check.py` compares both with the Python server's `openai_to_messages` and `seamless.prefix_hashes`.
fn chain_mode() -> Result<(), Box<dyn std::error::Error>> {
    use std::io::{BufRead, Write};
    let stdin = io::stdin();
    let mut out = io::stdout().lock();
    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let answer = match serde_json::from_str::<serde_json::Value>(&line) {
            Err(err) => serde_json::json!({"error": format!("request: {err}")}),
            Ok(request) => match normalize::normalize(&request).and_then(|m| normalize::tools_of(&request).map(|_| m)) {
                Ok(messages) => {
                    let started = std::time::Instant::now();
                    let chain = normalize::chain(&messages, b"");
                    serde_json::json!({"messages": messages, "chain": chain, "chain_ms": started.elapsed().as_secs_f64() * 1e3})
                }
                Err(err) => serde_json::json!({"error": err}),
            },
        };
        writeln!(out, "{answer}")?;
    }
    Ok(())
}

/// `strata-api --bench-chain FILE`: the cost of a big request body (parse, normalise, hash chain) in this process, three passes.
fn bench_chain(file: std::ffi::OsString) -> Result<(), Box<dyn std::error::Error>> {
    let raw = std::fs::read(&file)?;
    println!("body {:.1} MB", raw.len() as f64 / 1e6);
    let cache = normalize::ChainCache::new(3);
    for pass in 0..4 {
        let t = std::time::Instant::now();
        let mut request: serde_json::Value = serde_json::from_slice(&raw)?;
        let parse = t.elapsed();
        if pass >= 2 {
            // the next turn of a tool loop: the same history parsed anew, plus what the last step added
            let list = request["messages"].as_array_mut().unwrap();
            for k in 0..2 * (pass - 1) {
                list.push(serde_json::json!({"role": if k % 2 == 0 { "assistant" } else { "user" }, "content": format!("step {pass} {k}")}));
            }
        }
        let t = std::time::Instant::now();
        let messages = Arc::new(normalize::normalize(&request).map_err(io::Error::other)?);
        let norm = t.elapsed();
        let t = std::time::Instant::now();
        let (chain, taken) = cache.chain(&messages, b"");
        let hash = t.elapsed();
        println!(
            "pass {pass}: parse {:.3} s  normalise {:.3} s  chain {:.3} s (from cache: {taken} of {})  last {}",
            parse.as_secs_f64(), norm.as_secs_f64(), hash.as_secs_f64(), messages.len(), &chain[chain.len() - 1][..12]
        );
    }
    Ok(())
}

/// `strata-api --seam`: stdin is one JSON scenario `{"records": [...], "cases": [{"request": {...}}]}`; per case the view the model would be
/// sent, the replaced count and the base key, or `{"error": "BaseLost"}`. `bench/serve/rust_seam_check.py` compares with the Python module.
fn seam_mode() -> Result<(), Box<dyn std::error::Error>> {
    use std::io::Read;
    let mut text = String::new();
    io::stdin().read_to_string(&mut text)?;
    let scenario: serde_json::Value = serde_json::from_str(&text)?;
    let records: Vec<seamless::Record> = serde_json::from_value(scenario["records"].clone())?;
    let seam = seamless::Seamless::with_records(records, 3);
    let mut out = Vec::new();
    for case in scenario["cases"].as_array().ok_or_else(|| io::Error::other("cases"))? {
        let request = &case["request"];
        let answer = match normalize::normalize(request) {
            Err(err) => serde_json::json!({"error": err}),
            Ok(messages) => match seam.expand(request, Arc::new(messages)).and_then(|h| seam.view(&h)) {
                Ok(v) => serde_json::json!({"view": v.messages, "replaced": v.replaced, "base_key": v.base_key,
                                            "header": seamless::header(v.replaced, &v.base_key, 1234, None)}),
                Err(e) => serde_json::json!({"error": "BaseLost", "why": e.0}),
            },
        };
        out.push(answer);
    }
    println!("{}", serde_json::to_string(&out)?);
    Ok(())
}
