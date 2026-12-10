mod engine;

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
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;
use subtle::ConstantTimeEq;
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, Semaphore};
use tokio_stream::{wrappers::ReceiverStream, StreamExt};

const VOCAB_SIZE: u32 = 248320; // Qwen4, strata-wm/src/serve.rs
const BODY_LIMIT: usize = 2 * 1024 * 1024;

#[derive(Clone)]
struct Api {
    model: Arc<str>,
    key: Arc<str>,
    context: usize,
    ready: Arc<AtomicBool>,
    jobs: mpsc::Sender<Job>,
    slot: Arc<Semaphore>,
}

impl Api {
    fn authorize(&self, headers: &HeaderMap) -> Result<(), ApiError> {
        let bearer = headers
            .get("authorization")
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.strip_prefix("Bearer "));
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
            Err(ApiError(StatusCode::UNAUTHORIZED, "invalid API key"))
        }
    }

    fn loaded(&self) -> bool {
        self.ready.load(Ordering::Acquire)
    }

    fn model(&self) -> Value {
        json!({
            "id": self.model.as_ref(), "object": "model", "owned_by": "strata",
            "max_model_len": self.context, "context_length": self.context,
            "status": { "value": "loaded" }
        })
    }
}

struct ApiError(StatusCode, &'static str);

type HttpResponse = Response<UnsyncBoxBody<Bytes, Infallible>>;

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
        let kind = if self.0.is_server_error() {
            "server_error"
        } else {
            "invalid_request_error"
        };
        json_response(
            self.0,
            json!({ "error": { "type": kind, "message": self.1 } }),
        )
    }
}

fn health(api: &Api) -> HttpResponse {
    let loaded = api.loaded();
    let (status, label) = if loaded {
        (StatusCode::OK, "ok")
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, "unavailable")
    };
    json_response(
        status,
        json!({
            "status": label, "model": api.model.as_ref(), "max_context": api.context,
            "loaded": loaded, "family": "qwen4", "api_key": true, "service": "strata"
        }),
    )
}

async fn route(api: Api, request: Request<Incoming>) -> Result<HttpResponse, ApiError> {
    let path = request.uri().path();
    match (request.method(), path) {
        (&Method::GET, "/health" | "/api/health") => Ok(health(&api)),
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
            if api.loaded() && id == api.model.as_ref() {
                Ok(json_response(StatusCode::OK, api.model()))
            } else {
                Err(ApiError(StatusCode::NOT_FOUND, "model not found"))
            }
        }
        (&Method::POST, "/internal/generate") => {
            api.authorize(request.headers())?;
            let body = tokio::time::timeout(
                Duration::from_secs(10),
                Limited::new(request.into_body(), BODY_LIMIT).collect(),
            )
            .await
            .map_err(|_| ApiError(StatusCode::REQUEST_TIMEOUT, "request body timed out"))?
            .map_err(|err| {
                if err.is::<http_body_util::LengthLimitError>() {
                    ApiError(StatusCode::PAYLOAD_TOO_LARGE, "request body too large")
                } else {
                    ApiError(StatusCode::BAD_REQUEST, "could not read request body")
                }
            })?;
            let request = serde_json::from_slice::<Generate>(&body.to_bytes()).map_err(|_| {
                ApiError(StatusCode::BAD_REQUEST, "invalid generation request body")
            })?;
            generate(api, request).await
        }
        _ => Err(ApiError(StatusCode::NOT_FOUND, "route not found")),
    }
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

#[derive(Deserialize)]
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
}

impl Generate {
    fn command(&self, context: usize) -> Result<String, ApiError> {
        let bad = |msg| ApiError(StatusCode::BAD_REQUEST, msg);
        if self.prompt_ids.is_empty() || self.prompt_ids.iter().any(|id| *id >= VOCAB_SIZE) {
            return Err(bad("expected nonempty Qwen4 prompt token IDs"));
        }
        if self.max_tokens == 0 || self.max_tokens > context.saturating_sub(self.prompt_ids.len()) {
            return Err(bad("prompt and output must fit in the engine context"));
        }
        let temperature = self.temperature.unwrap_or(0.0);
        let top_p = self.top_p.unwrap_or(1.0);
        let top_k = self.top_k.unwrap_or(64);
        let min_p = self.min_p.unwrap_or(0.0);
        if !(0.0..=2.0).contains(&temperature)
            || !(0.0 < top_p && top_p <= 1.0)
            || !(1..=64).contains(&top_k)
            || !(0.0..=1.0).contains(&min_p)
        {
            return Err(bad("sampling parameter out of range"));
        }
        let mut line = format!(
            "GEN {} temperature={temperature} top_p={top_p} top_k={top_k} min_p={min_p} seed={} ",
            self.max_tokens,
            self.seed.unwrap_or(0)
        );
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

async fn generate(api: Api, request: Generate) -> Result<HttpResponse, ApiError> {
    let command = request.command(api.context)?;
    let unavailable = || ApiError(StatusCode::SERVICE_UNAVAILABLE, "engine unavailable");
    if !api.loaded() {
        return Err(unavailable());
    }
    let slot = api
        .slot
        .clone()
        .try_acquire_owned()
        .map_err(|_| ApiError(StatusCode::TOO_MANY_REQUESTS, "engine busy"))?;
    let (events, mut rx) = mpsc::channel(32);
    api.jobs
        .try_send(Job {
            command,
            events,
            slot,
        })
        .map_err(|_| unavailable())?;
    if request.stream {
        let stream = ReceiverStream::new(rx).map(|event| {
            let payload = serde_json::to_string(&event).expect("engine event is serializable");
            Ok(Frame::data(Bytes::from(format!("data: {payload}\n\n"))))
        });
        let mut response = Response::new(StreamBody::new(stream).boxed_unsync());
        response
            .headers_mut()
            .insert(CONTENT_TYPE, "text/event-stream".parse().unwrap());
        response
            .headers_mut()
            .insert(CACHE_CONTROL, "no-cache".parse().unwrap());
        return Ok(response);
    }
    let mut token_ids = Vec::new();
    while let Some(event) = rx.recv().await {
        match event {
            Event::Token { id } => token_ids.push(id),
            done @ Event::Done { .. } => {
                return Ok(json_response(
                    StatusCode::OK,
                    json!({ "token_ids": token_ids, "result": done }),
                ));
            }
            Event::Error { message } => return Err(ApiError(StatusCode::BAD_GATEWAY, message)),
        }
    }
    Err(unavailable())
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args_os().skip(1);
    let usage = || {
        io::Error::other(
        "usage: strata-api <loopback-address:port> <model-id> -- <engine> [args...] (STRATA_API_KEY required)"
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
    let key = env::var("STRATA_API_KEY")
        .ok()
        .filter(|value| !value.trim().is_empty())
        .ok_or_else(usage)?;
    let listener = TcpListener::bind(bind).await?;
    let api = start_api(model, key, &program, &args.collect::<Vec<_>>()).await?;
    eprintln!("strata-api listening on {}", listener.local_addr()?);
    loop {
        let (connection, _) = listener.accept().await?;
        tokio::spawn(serve_connection(api.clone(), connection));
    }
}

async fn start_api(
    model: String,
    key: String,
    program: &std::ffi::OsString,
    args: &[std::ffi::OsString],
) -> io::Result<Api> {
    let (engine, context) = Engine::start(program, args).await?;
    let (jobs, rx) = mpsc::channel(1);
    let ready = Arc::new(AtomicBool::new(true));
    tokio::spawn(engine.run(rx, ready.clone()));
    Ok(Api {
        model: model.into(),
        key: key.into(),
        context,
        ready,
        jobs,
        slot: Arc::new(Semaphore::new(1)),
    })
}

#[cfg(test)]
mod smoke;
