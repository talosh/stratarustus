//! OpenAI-compatible HTTP front end (hyper + tokio, like crates/strata-api):
//! POST /v1/embeddings (/embeddings), GET /health (/v1/health), GET /v1/models (/models).
use crate::config::Config;
use http_body_util::{BodyExt, Full, Limited};
use hyper::body::{Bytes, Incoming};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{HeaderMap, Method, Request, Response, StatusCode};
use hyper_util::rt::{TokioIo, TokioTimer};
use serde_json::{json, Value};
use std::convert::Infallible;
use std::sync::Arc;
use std::time::{Duration, Instant};
use crate::service::Service;
use subtle::ConstantTimeEq;
use tokio::net::TcpListener;
use tokio::signal::unix::{signal, SignalKind};

struct App {
    svc: Service,
    alias: String,
    key: Option<String>,
    max_inputs: usize,
    max_body: usize,
    max_tokens: usize,
    truncate: bool,
    normalize: bool,
    started: Instant,
}

type Resp = Response<Full<Bytes>>;

fn reply(code: StatusCode, v: Value) -> Resp {
    Response::builder()
        .status(code)
        .header("content-type", "application/json")
        .body(Full::new(Bytes::from(serde_json::to_vec(&v).unwrap_or_default())))
        .unwrap()
}

fn err(code: StatusCode, kind: &str, msg: impl Into<String>) -> Resp {
    reply(code, json!({"error": {"message": msg.into(), "type": kind, "code": code.as_u16()}}))
}

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn base64(b: &[u8]) -> String {
    let mut s = String::with_capacity(b.len().div_ceil(3) * 4);
    for c in b.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        for i in 0..4 {
            if i <= c.len() {
                s.push(B64[(n >> (18 - 6 * i) & 63) as usize] as char);
            } else {
                s.push('=');
            }
        }
    }
    s
}

/// Token ids as the model reads them: [CLS] .. [SEP]. Ids that already carry the specials (HF BertTokenizer's output) are used as they are, ids
/// without them get them, a cut keeps the closing [SEP]. (llama.cpp used token ids exactly as sent, so a client that sends [CLS] .. [SEP] got
/// the right vectors from it.) Returns the ids and whether they were cut to `max_tokens`.
fn with_specials(ids: &[u32], cls: u32, sep: u32, max_tokens: usize) -> (Vec<u32>, bool) {
    let lead = ids.first() == Some(&cls);
    let trail = ids.len() > usize::from(lead) && ids.last() == Some(&sep);
    let body = &ids[usize::from(lead)..ids.len() - usize::from(trail)];
    let room = max_tokens.saturating_sub(2);
    let mut v = Vec::with_capacity(body.len().min(room) + 2);
    v.push(cls);
    v.extend_from_slice(&body[..body.len().min(room)]);
    v.push(sep);
    (v, body.len() > room)
}

/// Sets the flag when dropped: hyper drops a handler whose client has gone, and the blocking task it started cannot be aborted.
struct CancelOnDrop(Arc<std::sync::atomic::AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, std::sync::atomic::Ordering::Release);
    }
}

impl App {
    fn authorized(&self, h: &HeaderMap) -> bool {
        let Some(key) = &self.key else { return true };
        let bearer = h.get("authorization").and_then(|v| v.to_str().ok()).and_then(|v| v.strip_prefix("Bearer "));
        let xkey = h.get("x-api-key").and_then(|v| v.to_str().ok());
        [bearer, xkey].into_iter().flatten().any(|v| bool::from(v.as_bytes().ct_eq(key.as_bytes())))
    }

    fn health(&self) -> Resp {
        let s = self.svc.status.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let alive = self.svc.worker_alive();
        reply(
            if alive { StatusCode::OK } else { StatusCode::SERVICE_UNAVAILABLE },
            json!({
                "status": if alive { "ok" } else { "error" },
                "worker": alive,
                "queued": self.svc.queued(),
                "model": self.alias,
                "loaded": s.loaded,
                "device": s.device,
                "vram_arena_mib": (s.arena_bytes as f64 / 1048576.0 * 10.0).round() / 10.0,
                "loads": s.loads,
                "releases": s.releases,
                "requests": s.requests,
                "last_error": s.last_error,
                "uptime_s": self.started.elapsed().as_secs(),
            }),
        )
    }

    fn models(&self) -> Resp {
        let hp = &self.svc.model.hp;
        reply(
            StatusCode::OK,
            json!({"object": "list", "data": [{
                "id": self.alias, "object": "model", "owned_by": "strata-embed",
                "meta": {"n_embd": hp.hidden, "n_ctx": hp.ctx, "n_layer": hp.n_layer}
            }]}),
        )
    }

    async fn embeddings(self: Arc<Self>, body: Bytes) -> Resp {
        let v: Value = match serde_json::from_slice(&body) {
            Ok(v) => v,
            Err(e) => return err(StatusCode::BAD_REQUEST, "invalid_request_error", format!("invalid JSON: {e}")),
        };
        // input: string | [string] | [int] | [[int]]
        enum In {
            Text(String),
            Ids(Vec<u32>),
        }
        let ids_of = |a: &Vec<Value>| -> Option<Vec<u32>> { a.iter().map(|x| x.as_u64().and_then(|n| u32::try_from(n).ok())).collect() };
        let inputs: Vec<In> = match v.get("input").or_else(|| v.get("content")) {
            Some(Value::String(s)) => vec![In::Text(s.clone())],
            Some(Value::Array(a)) if a.is_empty() => vec![],
            Some(Value::Array(a)) if a.iter().all(Value::is_string) => a.iter().map(|x| In::Text(x.as_str().unwrap().to_string())).collect(),
            Some(Value::Array(a)) if a.iter().all(Value::is_number) => match ids_of(a) {
                Some(ids) => vec![In::Ids(ids)],
                None => return err(StatusCode::BAD_REQUEST, "invalid_request_error", "token ids must be non-negative integers"),
            },
            Some(Value::Array(a)) if a.iter().all(Value::is_array) => {
                let mut out = Vec::new();
                for x in a {
                    match ids_of(x.as_array().unwrap()) {
                        Some(ids) => out.push(In::Ids(ids)),
                        None => return err(StatusCode::BAD_REQUEST, "invalid_request_error", "token ids must be non-negative integers"),
                    }
                }
                out
            }
            _ => return err(StatusCode::BAD_REQUEST, "invalid_request_error", "'input' must be a string, an array of strings, or token ids"),
        };
        if inputs.len() > self.max_inputs {
            return err(StatusCode::BAD_REQUEST, "invalid_request_error", format!("{} inputs; at most {}", inputs.len(), self.max_inputs));
        }
        let b64 = match v.get("encoding_format").and_then(Value::as_str) {
            None | Some("float") => false,
            Some("base64") => true,
            Some(f) => return err(StatusCode::BAD_REQUEST, "invalid_request_error", format!("encoding_format '{f}' (float, base64)")),
        };
        let hidden = self.svc.model.hp.hidden;
        if let Some(d) = v.get("dimensions").and_then(Value::as_u64) {
            if d as usize != hidden {
                return err(StatusCode::BAD_REQUEST, "invalid_request_error", format!("dimensions must be {hidden} for this model"));
            }
        }
        let app = self.clone();
        // set when this handler is dropped (the client went away): the worker skips the job, or stops between chunks of it
        let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let _gone = CancelOnDrop(cancel.clone());
        let res = tokio::task::spawn_blocking(move || {
            let tok = &app.svc.model.tok;
            let vocab = app.svc.model.tok_embd.rows as u32;
            let mut seqs = Vec::with_capacity(inputs.len());
            for (i, inp) in inputs.into_iter().enumerate() {
                let (ids, cut) = match inp {
                    In::Text(s) => tok.encode(&s, app.max_tokens),
                    In::Ids(ids) => {
                        if ids.iter().any(|&t| t >= vocab) {
                            return Err((StatusCode::BAD_REQUEST, format!("input {i}: token id out of range")));
                        }
                        with_specials(&ids, tok.cls, tok.sep, app.max_tokens)
                    }
                };
                if cut && !app.truncate {
                    return Err((StatusCode::BAD_REQUEST, format!("input {i} is longer than {} tokens", app.max_tokens)));
                }
                seqs.push(ids);
            }
            let n_tok: usize = seqs.iter().map(Vec::len).sum();
            if seqs.is_empty() {
                return Ok((Vec::new(), 0, String::new()));
            }
            app.svc
                .embed(seqs, app.normalize, cancel)
                .map(|o| (o.vectors, n_tok, o.backend))
                .map_err(|e| (StatusCode::SERVICE_UNAVAILABLE, e))
        })
        .await;
        let (vecs, n_tok, backend) = match res {
            Ok(Ok(r)) => r,
            Ok(Err((code, msg))) => return err(code, if code == StatusCode::BAD_REQUEST { "invalid_request_error" } else { "server_error" }, msg),
            Err(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, "server_error", format!("worker: {e}")),
        };
        let data: Vec<Value> = vecs
            .into_iter()
            .enumerate()
            .map(|(i, e)| {
                let emb = if b64 {
                    let bytes: Vec<u8> = e.iter().flat_map(|f| f.to_le_bytes()).collect();
                    Value::String(base64(&bytes))
                } else {
                    Value::Array(e.into_iter().map(|f| json!(f)).collect())
                };
                json!({"object": "embedding", "index": i, "embedding": emb})
            })
            .collect();
        let mut r = reply(
            StatusCode::OK,
            json!({"object": "list", "data": data, "model": self.alias,
                   "usage": {"prompt_tokens": n_tok, "total_tokens": n_tok}}),
        );
        if let Ok(h) = backend.parse() {
            r.headers_mut().insert("x-embed-backend", h);
        }
        r
    }

    async fn handle(self: Arc<Self>, req: Request<Incoming>) -> Result<Resp, Infallible> {
        let path = req.uri().path().to_string();
        let method = req.method().clone();
        let t0 = Instant::now();
        let resp = match (&method, path.as_str()) {
            (&Method::GET, "/health" | "/v1/health") => self.health(),
            _ if !self.authorized(req.headers()) => err(StatusCode::UNAUTHORIZED, "authentication_error", "invalid API key"),
            (&Method::GET, "/v1/models" | "/models") => self.models(),
            (&Method::POST, "/v1/embeddings" | "/embeddings" | "/embedding") => {
                match Limited::new(req.into_body(), self.max_body).collect().await {
                    Ok(b) => self.clone().embeddings(b.to_bytes()).await,
                    Err(_) => err(StatusCode::PAYLOAD_TOO_LARGE, "invalid_request_error", format!("body over {} bytes", self.max_body)),
                }
            }
            _ => err(StatusCode::NOT_FOUND, "invalid_request_error", format!("no route {method} {path}")),
        };
        if method == Method::POST {
            eprintln!("[embed] {method} {path} -> {} in {:.1} ms", resp.status().as_u16(), t0.elapsed().as_secs_f64() * 1e3);
        }
        Ok(resp)
    }
}

/// Serve until SIGTERM / Ctrl-C (`signals`), or for the life of the process (hosted in the engine, which owns
/// signal handling).
pub fn run(cfg: Config, svc: Service, signals: bool) -> Result<(), String> {
    let key = if cfg.server.api_key_env.is_empty() {
        None
    } else {
        Some(std::env::var(&cfg.server.api_key_env).map_err(|_| format!("server.api_key_env: ${} is not set", cfg.server.api_key_env))?)
    };
    let ctx = svc.model.hp.ctx;
    let max_tokens = if cfg.model.max_tokens == 0 { ctx } else { cfg.model.max_tokens.clamp(3, ctx) };
    let alias = if cfg.server.model_alias.is_empty() { svc.model.name.clone() } else { cfg.server.model_alias.clone() };
    let app = Arc::new(App {
        svc,
        alias,
        key,
        max_inputs: cfg.server.max_inputs,
        max_body: cfg.server.max_body_bytes,
        max_tokens,
        truncate: cfg.model.truncate,
        normalize: cfg.model.normalize,
        started: Instant::now(),
    });
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .max_blocking_threads(4)
        .enable_all()
        .build()
        .map_err(|e| e.to_string())?;
    rt.block_on(async move {
        let listener = TcpListener::bind(&cfg.server.listen).await.map_err(|e| format!("bind {}: {e}", cfg.server.listen))?;
        eprintln!("[embed] listening on http://{} (model {})", cfg.server.listen, app.alias);
        let mut term = if signals { Some(signal(SignalKind::terminate()).map_err(|e| e.to_string())?) } else { None };
        loop {
            let (sock, _) = if let Some(term) = term.as_mut() {
                tokio::select! {
                    r = listener.accept() => match r { Ok(x) => x, Err(e) => { eprintln!("[embed] accept: {e}"); continue; } },
                    _ = term.recv() => break,
                    _ = tokio::signal::ctrl_c() => break,
                }
            } else {
                match listener.accept().await {
                    Ok(x) => x,
                    Err(e) => {
                        eprintln!("[embed] accept: {e}");
                        continue;
                    }
                }
            };
            let app = app.clone();
            tokio::spawn(async move {
                let svc = service_fn(move |req| app.clone().handle(req));
                let _ = http1::Builder::new()
                    .timer(TokioTimer::new())
                    .header_read_timeout(Duration::from_secs(30))
                    .serve_connection(TokioIo::new(sock), svc)
                    .await;
            });
        }
        eprintln!("[embed] shutting down");
        Ok::<(), String>(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_ids_get_the_specials_only_when_missing() {
        let (cls, sep) = (101, 102);
        assert_eq!(with_specials(&[5, 6], cls, sep, 512), (vec![101, 5, 6, 102], false)); // none: added
        assert_eq!(with_specials(&[101, 5, 6, 102], cls, sep, 512), (vec![101, 5, 6, 102], false)); // both: as sent
        assert_eq!(with_specials(&[101, 5, 6], cls, sep, 512), (vec![101, 5, 6, 102], false)); // [SEP] missing
        assert_eq!(with_specials(&[5, 6, 102], cls, sep, 512), (vec![101, 5, 6, 102], false)); // [CLS] missing
        assert_eq!(with_specials(&[101], cls, sep, 512), (vec![101, 102], false)); // a lone [CLS]
        assert_eq!(with_specials(&[], cls, sep, 512), (vec![101, 102], false));
        assert_eq!(with_specials(&[101, 1, 2, 3, 4, 102], cls, sep, 5), (vec![101, 1, 2, 3, 102], true)); // a cut keeps the [SEP]
    }

    #[test]
    fn b64() {
        assert_eq!(super::base64(b"foobar"), "Zm9vYmFy");
        assert_eq!(super::base64(b"fooba"), "Zm9vYmE=");
        assert_eq!(super::base64(b"foob"), "Zm9vYg==");
    }
}
