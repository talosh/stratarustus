// What the server does around the replies: starting and stopping the model on request, reading text ahead of a question (`/v1/feed`), and the routes for the
// web page and for monitors (Python: `Service.load`, `unload`, `ensure_loaded`, `_feed`, and the handlers of serve/server.py).
use crate::engine::Control;
use crate::{api_error, json_response, settings, submit_pass, web, Api, ApiError, Event, Generate, HttpResponse};
use hyper::{HeaderMap, StatusCode};
use serde_json::{json, Value};
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};
use tokio::sync::{oneshot, OwnedSemaphorePermit};

/// `POST /unload?wait=1` waits this long for the running reply.
const UNLOAD_WAIT_S: f64 = 300.0;

/// An error object without a type, as the Python server writes its plain ones.
pub fn plain(status: u16, message: impl Into<String>) -> HttpResponse {
    json_response(StatusCode::from_u16(status).expect("a status of ours"), json!({"error": {"message": message.into()}}))
}

fn number(name: &str) -> Option<f64> {
    std::env::var(name).ok()?.parse().ok()
}

fn failed(message: String) -> ApiError {
    api_error(StatusCode::SERVICE_UNAVAILABLE, message)
}

/// `before_load` (STRATA_API_BEFORE_LOAD, the config's value as JSON): a command to run before the model takes the card. `Err`: why it failed, and its own reason.
async fn before_load() -> Result<(), (String, String)> {
    let Some(command) = std::env::var("STRATA_API_BEFORE_LOAD").ok().and_then(|v| serde_json::from_str::<Value>(&v).ok()) else { return Ok(()) };
    let mut run = match &command {
        Value::String(line) => {
            let mut c = tokio::process::Command::new("/bin/sh");
            c.args(["-c", line]);
            c
        }
        other => {
            let mut words = other.as_array().into_iter().flatten().filter_map(Value::as_str);
            let mut c = tokio::process::Command::new(words.next().unwrap_or_default());
            c.args(words);
            c
        }
    };
    let limit = number("STRATA_API_BEFORE_LOAD_S").unwrap_or(120.0);
    let run = run.stdin(std::process::Stdio::null()).kill_on_drop(true).env_remove("STRATA_API_KEY").output();
    match tokio::time::timeout(Duration::from_secs_f64(limit), run).await {
        Err(_) => Err((format!("it did not finish in {limit} s (before_load_timeout_s)"), String::new())),
        Ok(Err(e)) => Err((format!("it could not run ({e})"), String::new())),
        Ok(Ok(out)) => {
            let (said, errors) = (String::from_utf8_lossy(&out.stdout).into_owned(), String::from_utf8_lossy(&out.stderr).into_owned());
            eprint!("{said}{errors}");
            if out.status.success() {
                return Ok(());
            }
            // its last line, of the errors first, made safe for a message
            let last = |text: &str| {
                text.lines().rev().map(|l| l.replace(char::is_control, " ").split_whitespace().collect::<Vec<_>>().join(" ")).find(|l| !l.is_empty())
            };
            let reason: String = last(&errors).or_else(|| last(&said)).unwrap_or_default().chars().take(300).collect();
            Err((format!("it exited with code {}", out.status.code().unwrap_or(-1)), reason))
        }
    }
}

impl Api {
    /// Start the engine if it is not running: unloaded, or it died. The caller holds the engine's turn.
    async fn ensure_loaded(&self) -> Result<(), ApiError> {
        if self.loaded() {
            return Ok(());
        }
        let is = |name: &str| std::env::var(name).as_deref() == Ok("1");
        let (strict, ignore) = (is("STRATA_API_BEFORE_LOAD_STRICT"), is("STRATA_API_BEFORE_LOAD_IGNORE"));
        let hook = before_load().await.err();
        if let Some((why, reason)) = &hook {
            eprintln!("[strata] the before_load command failed ({why})");
            if strict && !ignore {
                let general = format!("the before_load command failed ({why}): the GPU was not given back, so the model was not loaded; try again in a moment");
                return Err(failed(if reason.is_empty() { general } else { reason.clone() }));
            }
        }
        if let Some(need) = number("STRATA_API_MIN_FREE_VRAM_MIB").filter(|n| *n > 0.0 && !(hook.is_some() && ignore)) {
            // memory another process just gave back can take a moment
            let until = Instant::now() + Duration::from_secs(15);
            while let Some(free) = crate::hardware::free_vram_mib(self.gpus.first().copied().unwrap_or(0)).filter(|f| (*f as f64) < need) {
                if Instant::now() >= until {
                    let hook = hook.map_or(String::new(), |(why, _)| format!("; the before_load command failed ({why})"));
                    return Err(failed(format!(
                        "the GPU is in use by another program: {free} MiB of VRAM free, the model needs {need} (min_free_vram_mib) - it stays unloaded until that is free{hook}"
                    )));
                }
                tokio::time::sleep(Duration::from_millis(500)).await;
            }
        }
        if let Some(vision) = &self.vision {
            // first, as at a start: a reader on the card takes its memory before the engine sizes its own
            vision.warm().await.map_err(|e| failed(format!("the vision encoder failed to start: {e}")))?;
        }
        eprintln!("[strata] {} (a minute or two) ...", if self.unloaded.load(Ordering::Acquire) { "loading the model" } else { "the engine had stopped; starting it again" });
        let (reply, answer) = oneshot::channel();
        let gone = || api_error(StatusCode::SERVICE_UNAVAILABLE, "engine unavailable");
        self.control.send(Control::Load(reply)).await.map_err(|_| gone())?;
        answer.await.map_err(|_| gone())?.map_err(|e| failed(format!("the engine did not start: {e}")))?;
        self.metrics.set_info(&crate::engine::info_lines());
        Ok(())
    }

    /// The model, loaded: what every request asks for first. Waits for the engine's turn only when there is something to start.
    pub async fn ready(&self) -> Result<(), ApiError> {
        if self.loaded() {
            return Ok(());
        }
        let _waiting = crate::metrics::Waiting::new(&self.metrics);
        let _turn = self.turn().await?;
        self.metrics.touch(); // the idle unload must not come between this and the request's own start
        self.ensure_loaded().await
    }

    async fn turn(&self) -> Result<OwnedSemaphorePermit, ApiError> {
        self.slot.clone().acquire_owned().await.map_err(|_| api_error(StatusCode::SERVICE_UNAVAILABLE, "engine unavailable"))
    }

    /// Stop the engine between requests: "unloaded", "not loaded" or "busy". `idle_for`: only when nothing has run for that long.
    pub async fn unload(&self, idle_for: Option<f64>) -> &'static str {
        let Ok(_turn) = self.slot.clone().try_acquire_owned() else { return "busy" };
        if !self.loaded() {
            return "not loaded";
        }
        if self.metrics.queued.load(Ordering::Relaxed) > 0 || idle_for.is_some_and(|s| self.metrics.idle_s() < s) {
            return "busy";
        }
        let (reply, answer) = oneshot::channel();
        if self.control.send(Control::Unload(reply)).await.is_err() || answer.await.is_err() {
            return "not loaded";
        }
        if let Some(vision) = &self.vision {
            vision.unload().await;
        }
        eprintln!("[strata] model unloaded{}; the next request loads it again", idle_for.map_or(String::new(), |s| format!(" after {s:.0} s idle")));
        "unloaded"
    }

    /// `?wait=`: a running or queued request is waited for instead of answering "busy".
    async fn unload_waiting(&self, query: &str) -> &'static str {
        let wait = match query.split('&').find_map(|p| p.strip_prefix("wait=")).map(|v| v.trim().to_lowercase()).as_deref() {
            None | Some("" | "0" | "false" | "no" | "off") => 0.0,
            Some("1" | "true" | "yes" | "on") => UNLOAD_WAIT_S,
            Some(v) => v.parse::<f64>().ok().filter(|s| s.is_finite()).map_or(UNLOAD_WAIT_S, |s| s.clamp(0.0, 3600.0)),
        };
        let until = Instant::now() + Duration::from_secs_f64(wait);
        loop {
            let done = self.unload(None).await;
            if done != "busy" || Instant::now() >= until {
                return done;
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
    }

    /// `idle_unload_s`: the model gives the card back after that long without requests.
    pub fn watch_idle(&self) {
        let Some(limit) = number("STRATA_API_IDLE_UNLOAD_S").filter(|s| *s > 0.0) else { return };
        eprintln!("[strata] the model unloads after {limit} s without requests");
        let api = self.clone();
        tokio::spawn(async move {
            let mut stop = api.shutdown.subscribe();
            loop {
                tokio::select! {
                    _ = stop.wait_for(|s| *s) => return,
                    _ = tokio::time::sleep(Duration::from_secs_f64((limit / 4.0).clamp(1.0, 30.0))) => {}
                }
                api.unload(Some(limit)).await;
            }
        });
    }

    pub fn facts(&self) -> crate::metrics::Facts {
        crate::metrics::Facts {
            model: self.model.to_string(),
            context: self.reported_context(),
            images: self.vision.is_some(),
            engine_gen: self.engine_gen.load(Ordering::Acquire),
            loaded: self.loaded(),
            started: self.started,
            gpus: self.gpus.to_vec(),
            layer_split: self.layer_split.as_deref().map(str::to_string),
        }
    }
}

fn conflict(why: &str) -> HttpResponse {
    json_response(StatusCode::CONFLICT, json!({"error": {"type": "model_busy", "message": why}}))
}

fn busy() -> HttpResponse {
    conflict("a request is running or queued")
}

/// `POST /load`, `/unload` and their `/v1` forms (which name the model and answer with the whole status).
pub async fn load_or_unload(api: Api, path: &str, query: &str, headers: &HeaderMap, body: &[u8]) -> Result<HttpResponse, ApiError> {
    let versioned = path.starts_with("/v1/");
    if !versioned && body.len() > 65536 {
        return Ok(plain(413, "control request body is limited to 64 KiB"));
    }
    if let Some((status, why)) = api.rules.own_page(headers, "the model can be loaded or unloaded") {
        return Ok(plain(status, why));
    }
    if versioned && object(body)?.get("model").is_some_and(|m| !m.is_null() && *m != *api.model) {
        return Ok(plain(404, "model not found"));
    }
    let done = if path.ends_with("/unload") {
        api.unload_waiting(query).await
    } else if versioned {
        let Ok(_turn) = api.slot.clone().try_acquire_owned() else { return Ok(busy()) };
        api.ensure_loaded().await?;
        api.metrics.touch();
        "loaded"
    } else {
        api.ready().await?;
        "loaded"
    };
    if !versioned {
        return Ok(json_response(if done == "busy" { StatusCode::CONFLICT } else { StatusCode::OK }, json!({"status": done})));
    }
    if done == "busy" {
        return Ok(busy());
    }
    let mut answer = json!({"status": done});
    answer.as_object_mut().unwrap().extend(api.metrics.v1_status(&api.facts()).as_object().unwrap().clone());
    Ok(json_response(StatusCode::OK, answer))
}

/// A request's JSON object; an empty body is an empty one.
pub fn object(body: &[u8]) -> Result<Value, ApiError> {
    if body.is_empty() {
        return Ok(json!({}));
    }
    match serde_json::from_slice(body) {
        Ok(v @ Value::Object(_)) => Ok(v),
        Ok(_) => Err(api_error(StatusCode::BAD_REQUEST, "send a JSON object")),
        Err(_) => Err(api_error(StatusCode::BAD_REQUEST, "invalid request body")),
    }
}

/// `POST /v1/vram`: this engine keeps the memory it took at its start; the request is checked all the same.
pub fn vram(api: &Api, headers: &HeaderMap, body: &[u8]) -> Result<HttpResponse, ApiError> {
    if let Some((status, why)) = api.rules.own_page(headers, "the VRAM reserve can be changed") {
        return Ok(plain(status, why));
    }
    let req = object(body)?;
    let (reserve, device) = (&req["reserve_mib"], &req["device"]);
    let bad = |v: &Value| !v.is_null() && !v.is_u64();
    let why = if bad(reserve) {
        "reserve_mib: a whole number of MiB (0 or more), or null for the start's"
    } else if bad(device) {
        "device: a CUDA device index (0 or more), or null for every card"
    } else if !device.is_null() && reserve.is_null() {
        "device needs an explicit reserve_mib to free"
    } else {
        "this engine cannot resize its VRAM use"
    };
    Err(api_error(StatusCode::BAD_REQUEST, why))
}

/// `POST /settings` and `POST /config`.
pub fn change(api: &Api, path: &str, headers: &HeaderMap, body: &[u8]) -> HttpResponse {
    let bad = |why: String| json_response(StatusCode::BAD_REQUEST, json!({"error": {"type": "invalid_request_error", "message": why}}));
    let what = if path == "/settings" { "settings can be changed" } else { "the run config can be changed" };
    if let Some((status, why)) = api.rules.own_page(headers, what) {
        return plain(status, why);
    }
    let req: Value = match if body.is_empty() { Ok(json!({})) } else { serde_json::from_slice(body) } {
        Ok(v) => v,
        Err(_) => return bad("invalid request body".into()),
    };
    if path == "/settings" {
        return settings::set_shared(&req).map_or_else(bad, |now| json_response(StatusCode::OK, now));
    }
    let Some(file) = settings::config_path() else { return plain(404, "this server was started without a run config") };
    let broken = |why: String| json_response(StatusCode::INTERNAL_SERVER_ERROR, json!({"error": {"type": "server_error", "message": why}}));
    match settings::edit(file, &req) {
        Ok(changed) => match settings::view(file) {
            Ok(mut view) => {
                view["changed"] = json!(changed);
                json_response(StatusCode::OK, view)
            }
            Err(why) => broken(why),
        },
        Err((true, why)) => broken(why),
        Err((false, why)) => bad(why),
    }
}

pub fn config() -> HttpResponse {
    let Some(file) = settings::config_path() else { return plain(404, "this server was started without a run config") };
    match settings::view(file) {
        Ok(view) => json_response(StatusCode::OK, view),
        Err(why) => json_response(StatusCode::INTERNAL_SERVER_ERROR, json!({"error": {"type": "server_error", "message": why}})),
    }
}

/// A file of the web page, or a 404.
pub fn page(path: &str) -> Option<HttpResponse> {
    use http_body_util::{BodyExt, Full};
    Some(match web::asset(path)? {
        None => plain(404, "not found"),
        Some(asset) => {
            let mut response = HttpResponse::new(Full::new(hyper::body::Bytes::from(asset.body)).boxed_unsync());
            let headers = response.headers_mut();
            headers.insert("content-type", asset.kind.parse().unwrap());
            for (name, value) in asset.headers {
                headers.insert(*name, value.parse().unwrap());
            }
            response
        }
    })
}

/// `POST /v1/feed`: live text (speech) into the context without an answer. The last tokens are left out: the next words may split differently. 409 while a
/// request runs, or when another conversation is in the context and the request does not say `start`.
pub async fn feed(api: Api, headers: HeaderMap, body: hyper::body::Bytes) -> Result<HttpResponse, ApiError> {
    let start = object(&body)?["start"] == true;
    let mut ids = crate::chat::feed_prompt(&api, &headers, body).await?;
    let tokenizer = api.tokenizer.clone().ok_or_else(|| api_error(StatusCode::SERVICE_UNAVAILABLE, "Qwen4 tokenizer is not loaded"))?;
    let (opening, close) = if tokenizer.nemo { ("[INST]", "[/INST]") } else { ("<|im_start|>user", "<|im_end|>") };
    let (opening, close) = (tokenizer.encode(opening, &[]), tokenizer.encode(close, &[]));
    let at = ids.windows(opening.len()).rposition(|w| w == opening).unwrap_or(0);
    let end = ids[at..].iter().position(|id| Some(id) == close.first()).map_or(ids.len(), |n| at + n);
    ids.truncate(end.saturating_sub(2));
    let Ok(turn) = api.slot.clone().try_acquire_owned() else { return Ok(busy()) };
    api.ensure_loaded().await?;
    api.metrics.touch();
    let clock = Instant::now();
    let context = ids.len();
    let generate = Generate { prompt_ids: ids, prefill_only: true, feed: Some(start), ..Generate::default() };
    let (mut events, _stop) = submit_pass(&api, &generate, true, crate::Turn::Held(std::sync::Arc::new(turn)))?;
    loop {
        match events.recv().await {
            Some(Event::Done { reused_tokens, .. }) => {
                let ms = (clock.elapsed().as_secs_f64() * 1e4).round() / 10.0;
                return Ok(json_response(StatusCode::OK, json!({"fed": context.saturating_sub(1 + reused_tokens), "context": context, "ms": ms})));
            }
            Some(Event::Refused { message }) if message.contains("not a continuation") => {
                return Ok(conflict("another conversation is in the context; send start: true to replace it"));
            }
            Some(Event::Refused { message }) => return Err(api_error(StatusCode::BAD_REQUEST, message)),
            Some(Event::Error { message }) => return Err(api_error(StatusCode::BAD_GATEWAY, message)),
            Some(_) => {}
            None => return Err(api_error(StatusCode::SERVICE_UNAVAILABLE, "engine unavailable")),
        }
    }
}
