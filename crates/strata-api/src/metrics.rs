// What the Python server's `/metrics` shows (Service.metrics, serve/prometheus.py): the engine's facts, what it is doing now, the last requests,
// the totals since start, and the same in Prometheus text (vLLM's metric names, plus llama.cpp's under `/metrics/prometheus`).
// Also `/status`, `/v1/status`, `/slots` and `/v1/telemetry`. The hardware readings come from `hardware`; there are no batch slots, replicas or parked
// conversations in this engine, so those parts say what Python says without them.
use serde_json::{json, Map, Value};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// requests kept (Python: `collections.deque(maxlen=500)`), and how many `/metrics` shows without `?requests=all`
const KEPT: usize = 500;
const SHOWN: usize = 12;
/// the window the live decode rate is read over (Python `RATE_WINDOW_S`)
const RATE_WINDOW_S: f64 = 2.0;
/// younger than this there is no rate yet: the mean so far, with the span floored here
const RATE_MIN_SPAN_S: f64 = 0.25;
/// vLLM's buckets for the request latencies (seconds)
const BUCKETS: [f64; 22] = [
    0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0, 20.0, 40.0, 80.0, 160.0, 640.0, 2560.0,
];

fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

/// Python `round(x, digits)`
fn round(x: f64, digits: i32) -> f64 {
    let m = 10f64.powi(digits);
    (x * m).round() / m
}

#[derive(Default, Clone)]
struct Histogram {
    counts: [u64; 22],
    sum: f64,
    n: u64,
}

impl Histogram {
    fn observe(&mut self, value: Option<f64>, times: u64) {
        let Some(v) = value.filter(|_| times > 0) else { return };
        for (i, b) in BUCKETS.iter().enumerate() {
            if v <= *b {
                self.counts[i] += times;
            }
        }
        self.sum += v * times as f64;
        self.n += times;
    }
}

#[derive(Default)]
struct Totals {
    requests: u64,
    prompt_tokens: u64,
    reused: u64,
    output_tokens: u64,
    prompt_ms: f64,
    decode_ms: f64,
    drafts_offered: u64,
    drafts_accepted: u64,
    tool_calls_unread: u64,
}

/// The running request (one at a time: the engine's turn is taken by one reply).
#[derive(Default)]
struct Live {
    busy: bool,
    id: String,
    started: Option<Instant>,
    started_unix: f64,
    first_token: Option<Instant>,
    prompt_tokens: usize,
    max_tokens: usize,
    generated: usize,
    reused: usize,
    read: Option<(usize, usize)>,
    /// the engine's mean prompt speed over the newly read tokens
    read_rate: Option<f64>,
    phase: String,
    tool: Option<String>,
    /// the end of the answer so far (`/status`), at most `TAIL` characters
    tail: String,
    budget: Option<usize>,
    /// (time, tokens generated) of the recent tokens, for the rate over `RATE_WINDOW_S`
    rate: VecDeque<(Instant, usize)>,
}

const TAIL: usize = 600;

impl Live {
    /// tok/s over the last `RATE_WINDOW_S`, and the mean since the first token; zeros while nothing is generating
    fn rates(&self) -> (f64, f64) {
        let Some(first) = self.first_token.filter(|_| self.busy) else { return (0.0, 0.0) };
        let now = Instant::now();
        let since = now.duration_since(first).as_secs_f64();
        let mean = self.generated as f64 / since.max(1e-6);
        let oldest = self.rate.iter().find(|(t, _)| now.duration_since(*t).as_secs_f64() <= RATE_WINDOW_S);
        let rate = match (oldest, self.rate.back()) {
            (Some((t0, n0)), Some((t1, n1))) if t1.duration_since(*t0).as_secs_f64() >= RATE_MIN_SPAN_S => n1.saturating_sub(*n0) as f64 / t1.duration_since(*t0).as_secs_f64(),
            _ => self.generated as f64 / since.max(RATE_MIN_SPAN_S),
        };
        (rate, mean)
    }
}

/// What `/v1/telemetry` shows of a request that has not ended (no text, no client).
struct Active {
    id: String,
    state: &'static str,
    queued_at: f64,
    admitted_at: Option<f64>,
    prompt_tokens: usize,
}

#[derive(Default)]
struct Inner {
    live: Live,
    active: Vec<Active>,
    events: VecDeque<Value>,
    event_seq: u64,
    disconnects: u64,
    queue_timeouts: u64,
    last_timings: Option<Value>,
    last_request_at: Option<f64>,
    /// the last request as `/status` and `/slots` still show it
    kept: Option<(usize, usize, usize, Option<usize>, String)>,
    history: VecDeque<Value>,
    totals: Totals,
    ttft: Histogram,
    itl: Histogram,
    e2e: Histogram,
    /// the engine's `INFO key=value` facts of its last start
    info: Map<String, Value>,
    /// scrape bucket of `/metrics/prometheus` (llama.cpp's two gauges are averages over the window between two scrapes)
    scrape: (f64, f64, f64, f64),
}

pub struct Metrics {
    inner: Mutex<Inner>,
    /// requests waiting for the engine's turn
    pub queued: AtomicUsize,
    seq: AtomicU64,
    since: f64,
    instance: String,
    pub hardware: std::sync::OnceLock<Arc<crate::hardware::Hardware>>,
}

/// What the server knows about itself, for the views.
pub struct Facts {
    pub model: String,
    /// the context the endpoints report: the last known one while the engine is not running
    pub context: usize,
    pub images: bool,
    pub engine_gen: u64,
    pub loaded: bool,
    pub started: u64,
    pub gpus: Vec<u32>,
    pub layer_split: Option<String>,
}

impl Metrics {
    pub fn new() -> Arc<Self> {
        Arc::new(Self { inner: Mutex::new(Inner::default()), queued: AtomicUsize::new(0), seq: AtomicU64::new(0), since: now(), instance: crate::chat::hex_id(32), hardware: std::sync::OnceLock::new() })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// The engine's INFO facts, as `key=value` words (what the Monitor tab shows under `engine`).
    /// What the engine calls itself.
    pub fn version(&self) -> Option<String> {
        self.lock().info.get("version").and_then(Value::as_str).map(String::from)
    }

    pub fn set_info(&self, lines: &[String]) {
        let mut info = Map::new();
        for line in lines {
            for word in line.split_whitespace().skip(1) {
                if let Some((k, v)) = word.split_once('=') {
                    info.insert(k.to_string(), v.parse::<i64>().map(Value::from).or_else(|_| v.parse::<f64>().map(Value::from)).unwrap_or_else(|_| Value::String(v.to_string())));
                }
            }
        }
        // an engine that says what it is is its own version; no `--mtp` option was given to it, so the server drafts nothing
        if let Some(engine) = info.get("engine").map(|e| e.as_str().map_or_else(|| e.to_string(), String::from)) {
            info.insert("version".into(), engine.into());
        }
        info.insert("drafting".into(), "off".into());
        info.insert("drafting_note".into(), "".into());
        self.lock().info = info;
    }

    /// A request that will be run: its guard. It is not the running one until `start` (the engine's turn), so a request that waits changes nothing.
    pub fn prepare(self: &Arc<Self>) -> Running {
        self.seq.fetch_add(1, Ordering::Relaxed);
        Running { metrics: self.clone(), id: crate::chat::hex_id(12), done: false }
    }

    /// The request waits for the engine's turn from now on.
    pub fn enter(&self, id: &str, prompt_tokens: usize) {
        let mut inner = self.lock();
        inner.active.push(Active { id: id.into(), state: "queued", queued_at: now(), admitted_at: None, prompt_tokens });
        inner.event(id, "queued", None);
    }

    /// Seconds since the last request began or ended (or since the start): what idle unloading counts.
    pub fn idle_s(&self) -> f64 {
        now() - self.lock().last_request_at.unwrap_or(self.since)
    }

    pub fn touch(&self) {
        self.lock().last_request_at = Some(now());
    }

    pub fn queue_timeout(&self) {
        self.lock().queue_timeouts += 1;
    }

    /// The server's own series in the hardware history.
    pub fn speeds(&self) -> Map<String, Value> {
        let inner = self.lock();
        let (rate, mean) = inner.live.rates();
        let reading = inner.live.busy && inner.live.first_token.is_none();
        let prefill = if reading { json!(inner.live.read_rate) } else { json!(0.0) };
        [("tok_s", json!(rate)), ("tok_s_mean", json!(mean)), ("prefill_tok_s_mean", prefill)].into_iter().map(|(k, v)| (k.to_string(), v)).collect()
    }

    fn hardware(&self) -> (Value, Value, Value) {
        self.hardware.get().map_or_else(|| (json!({}), json!({}), json!({})), |h| h.snapshot())
    }

    /// The request got the engine's turn: it is the running one until its guard ends.
    pub fn start(&self, id: &str, prompt_tokens: usize, max_tokens: usize, budget: Option<usize>) {
        let mut inner = self.lock();
        inner.last_request_at = Some(now());
        if let Some(a) = inner.active.iter_mut().find(|a| a.id == id) {
            (a.state, a.admitted_at) = ("admitted", Some(now()));
        }
        inner.event(id, "admitted", None);
        inner.live = Live {
            busy: true,
            phase: "reading the prompt".into(),
            budget,
            id: id.to_string(),
            started: Some(Instant::now()),
            started_unix: now(),
            prompt_tokens,
            max_tokens,
            ..Live::default()
        };
    }

    fn token(&self, id: &str, generated: usize) {
        let mut inner = self.lock();
        if inner.live.id != id {
            return;
        }
        let at = Instant::now();
        if inner.live.first_token.is_none() {
            inner.live.first_token = Some(at);
            inner.event(id, "first_token", None);
        }
        inner.live.generated = generated;
        inner.live.rate.push_back((at, generated));
        while inner.live.rate.front().is_some_and(|(t, _)| at.duration_since(*t).as_secs_f64() > RATE_WINDOW_S * 2.0) && inner.live.rate.len() > 2 {
            inner.live.rate.pop_front();
        }
    }

    fn progress(&self, id: &str, read: usize, total: usize, reused: usize, rate: Option<f64>) {
        let mut inner = self.lock();
        if inner.live.id == id {
            if inner.live.read.is_none() {
                inner.event(id, "reading", None);
            }
            inner.live.read = Some((read, total));
            inner.live.reused = reused;
            inner.live.read_rate = rate;
        }
    }

    /// What the reply is doing (`/status`): its phase, the tool it is calling, and the end of its text.
    fn doing(&self, id: &str, phase: &str, tool: Option<&str>, text: &str) {
        let mut inner = self.lock();
        let live = &mut inner.live;
        if live.id != id {
            return;
        }
        if live.phase != phase {
            live.phase = phase.into();
        }
        if tool.is_some() {
            live.tool = tool.map(str::to_string);
        }
        live.tail.push_str(text);
        // cut now and then, not at every token
        if live.tail.len() > 8 * TAIL {
            live.tail = last_chars(&live.tail, TAIL).to_string();
        }
    }


    fn end(&self, id: &str, end: Ended) {
        let mut inner = self.lock();
        inner.active.retain(|a| a.id != id);
        let (event, outcome) = match end.finish {
            "cancel" => ("cancelled", "cancel"),
            "disconnect" => ("disconnected", "disconnect"),
            "error" => ("error", "error"),
            "length" => ("finished", "length"),
            _ => ("finished", "stop"),
        };
        inner.event(id, event, Some(outcome));
        inner.disconnects += u64::from(event == "disconnected");
        if inner.live.id != id {
            return; // it never had the engine's turn
        }
        let live = std::mem::take(&mut inner.live);
        inner.last_request_at = Some(now());
        inner.kept = Some((live.prompt_tokens, end.completion_tokens.unwrap_or(live.generated), live.max_tokens, live.budget, live.phase.clone()));
        if end.timings.is_some() {
            inner.last_timings = end.timings.clone().map(|mut t| {
                t["at"] = json!(now() as u64);
                t
            });
        }
        let started = live.started_unix;
        let duration = live.started.map_or(0.0, |s| s.elapsed().as_secs_f64());
        let ttft = live.first_token.zip(live.started).map(|(f, s)| f.duration_since(s).as_secs_f64());
        let n = end.completion_tokens.unwrap_or(live.generated);
        // a request that ended without the engine's own count (the client left, the engine died) read its whole prompt, as far as anyone knows
        let seen = end.prompt_tokens.unwrap_or(live.prompt_tokens);
        let decode_tok_s = (n > 0 && end.generated >= 2 && end.decode_ms > 0.0).then(|| round(end.generated as f64 / (end.decode_ms / 1000.0), 1));
        let record = json!({
            "id": live.id, "projection": Value::Null, "time": started, "duration_s": round(duration, 1), "finish": end.finish,
            "gen": end.engine_gen, "prompt_tokens": seen, "reused": end.reused, "output_tokens": n,
            "first_engine_token_s": ttft.map(|t| round(t, 3)),
            "prompt_total": live.prompt_tokens, "prompt_read": Value::Null,
            "reasoning_recoveries": 0, "reasoning_repeat_coverage": 0.0, "engine_generated": end.generated,
            "prompt_ms": end.prompt_ms, "decode_ms": end.decode_ms, "decode_tok_s": decode_tok_s,
            "hit_rate": Value::Null, "pcie_share": Value::Null, "ram_blobs": Value::Null, "file_blobs": Value::Null, "file_mb": Value::Null,
            "drafts_offered": end.drafted, "drafts_accepted": end.accepted,
        });
        if inner.history.len() >= KEPT {
            inner.history.pop_front();
        }
        inner.history.push_back(record);
        {
            let t = &mut inner.totals;
            t.requests += 1;
            t.prompt_tokens += seen as u64;
            t.reused += end.reused.unwrap_or(0) as u64;
            t.output_tokens += n as u64;
            t.prompt_ms += end.prompt_ms;
            t.decode_ms += end.decode_ms;
            t.drafts_offered += end.drafted as u64;
            t.drafts_accepted += end.accepted as u64;
        }
        inner.ttft.observe(ttft, 1);
        if n > 1 && end.decode_ms > 0.0 {
            inner.itl.observe(Some(end.decode_ms / 1000.0 / (n - 1) as f64), (n - 1) as u64);
        }
        inner.e2e.observe(Some(duration), 1);
    }

    /// The engine's DONE line of a request whose client had left (its record was written when the reader went away, without the engine's figures).
    pub fn amend(&self, id: &str, done: &crate::engine::Event) {
        let crate::engine::Event::Done { completion_tokens, prompt_tokens, reused_tokens, prompt_ms, decode_ms, drafted, accepted, .. } = done else { return };
        let mut inner = self.lock();
        let Some(record) = inner.history.iter_mut().rev().find(|r| r["id"] == id) else { return };
        if !record["reused"].is_null() {
            return;
        }
        let before = (record["prompt_tokens"].as_u64().unwrap_or(0), record["output_tokens"].as_u64().unwrap_or(0));
        record["prompt_tokens"] = json!(prompt_tokens);
        record["reused"] = json!(reused_tokens);
        record["output_tokens"] = json!(completion_tokens);
        record["engine_generated"] = json!(completion_tokens);
        record["prompt_ms"] = json!(prompt_ms);
        record["decode_ms"] = json!(decode_ms);
        record["drafts_offered"] = json!(drafted);
        record["drafts_accepted"] = json!(accepted);
        record["decode_tok_s"] = if *completion_tokens >= 2 && *decode_ms > 0.0 { json!(round(*completion_tokens as f64 / (*decode_ms / 1000.0), 1)) } else { Value::Null };
        let t = &mut inner.totals;
        t.prompt_tokens = t.prompt_tokens - before.0.min(t.prompt_tokens) + *prompt_tokens as u64;
        t.output_tokens = t.output_tokens - before.1.min(t.output_tokens) + *completion_tokens as u64;
        t.reused += *reused_tokens as u64;
        t.prompt_ms += prompt_ms;
        t.decode_ms += decode_ms;
        t.drafts_offered += *drafted as u64;
        t.drafts_accepted += *accepted as u64;
    }

    /// `GET /metrics`: `all` = every request kept, not the last 12.
    pub fn json(&self, facts: &Facts, all: bool) -> Value {
        let (hardware, fixed, history) = self.hardware();
        let inner = self.lock();
        let live = &inner.live;
        let queued = self.queued.load(Ordering::Relaxed);
        let running = live.busy;
        let state = match running {
            true if live.first_token.is_none() => "reading",
            true => "generating",
            false if !facts.loaded => "unloaded",
            false => "idle",
        };
        let generating = state == "generating";
        let (rate, mean) = live.rates();
        let mut live_json = json!({
            "state": state, "queued": queued, "phase": running.then_some(&live.phase),
            "prompt_tokens": running.then_some(live.prompt_tokens), "prompt_read": Value::Null, "prompt_total": Value::Null,
            "generated": running.then_some(live.generated), "max_tokens": running.then_some(live.max_tokens),
            "elapsed_s": live.started.filter(|_| running).map(|s| round(s.elapsed().as_secs_f64(), 1)),
            "tok_s": generating.then(|| round(rate, 1)), "tok_s_mean": generating.then(|| round(mean, 1)),
            "prefill_tok_s_mean": live.read_rate.filter(|_| running),
            "reused": running.then_some(live.reused), "tok_s_window_s": generating.then_some(RATE_WINDOW_S),
        });
        if let Some((read, total)) = live.read.filter(|_| state == "reading") {
            live_json["prompt_read"] = json!(read);
            live_json["prompt_total"] = json!(total);
        }
        let mut engine = json!({"model": facts.model, "max_context": facts.context, "images": facts.images, "gen": facts.engine_gen});
        for (k, v) in &inner.info {
            engine[k.as_str()] = v.clone();
        }
        let shown: Vec<&Value> = inner.history.iter().rev().take(if all { KEPT } else { SHOWN }).collect();
        let t = &inner.totals;
        let last = inner.history.back();
        let mut totals = json!({
            "since": self.since, "requests": t.requests, "prompt_tokens": t.prompt_tokens, "reused": t.reused, "output_tokens": t.output_tokens,
            "prompt_ms": t.prompt_ms, "decode_ms": t.decode_ms, "drafts_offered": t.drafts_offered, "drafts_accepted": t.drafts_accepted,
        });
        if t.tool_calls_unread > 0 {
            totals["tool_calls_unread"] = json!(t.tool_calls_unread);
        }
        json!({
            "engine": engine, "live": live_json, "requests": shown,
            "conversation_cache": {
                "enabled": false, "budget_mib": null, "slots": null, "parked": 0, "bytes": 0, "evictions": 0, "parks": 0, "restores": 0,
                "last_event": null, "last_tokens": null, "last_at": null, "refused": {}, "refused_total": 0, "last_refused": null, "disk_on": false,
                "disk_files": 0, "disk_mib": 0.0, "disk_cap_mib": 0.0, "disk_writes": 0, "disk_reads": 0, "requests": inner.history.len(),
                "requests_reused": inner.history.iter().filter(|r| r["reused"].as_u64().unwrap_or(0) > 0).count(),
                "reused_tokens": t.reused, "prompt_tokens": t.prompt_tokens,
                "last_reused": last.map(|r| &r["reused"]), "last_prompt": last.map(|r| &r["prompt_tokens"]),
            },
            "requests_kept": inner.history.len(), "totals": totals,
            "hardware": hardware, "hardware_static": fixed, "history": history, "time": now(),
        })
    }

    /// `GET /status`: what the model is doing right now.
    pub fn status(&self) -> Value {
        let inner = self.lock();
        let (live, queued) = (&inner.live, self.queued.load(Ordering::Relaxed));
        if !live.busy {
            return match &inner.kept {
                None => json!({"busy": false, "queued": queued}),
                Some((prompt, made, limit, budget, phase)) => json!({
                    "busy": false, "queued": queued, "phase": phase, "prompt_tokens": prompt, "generated": made, "max_tokens": limit,
                    "reasoning_recoveries": 0, "thinking_budget": budget,
                }),
            };
        }
        let mut out = json!({
            "busy": true, "queued": queued, "phase": live.phase, "prompt_tokens": live.prompt_tokens, "generated": live.generated, "tool": live.tool,
            "tail": last_chars(&live.tail, TAIL), "max_tokens": live.max_tokens, "reasoning_recoveries": 0, "thinking_budget": live.budget,
            "elapsed_s": live.started.map(|s| round(s.elapsed().as_secs_f64(), 1)),
        });
        if live.first_token.is_some() {
            let (rate, mean) = live.rates();
            out["tokens_per_s"] = json!(round(rate, 1));
            out["tokens_per_s_mean"] = json!(round(mean, 1));
        }
        out
    }

    /// `GET /slots` (llama.cpp): the one slot. Its prompt's size stays after the request: the context still holds it.
    pub fn slots(&self, facts: &Facts) -> Value {
        if !facts.loaded {
            return json!([]);
        }
        let inner = self.lock();
        let held = if inner.live.busy { inner.live.prompt_tokens } else { inner.kept.as_ref().map_or(0, |k| k.0) };
        json!([{"id": 0, "n_ctx": facts.context, "is_processing": inner.live.busy, "n_prompt_tokens": held}])
    }

    /// `GET /v1/status`: what this server is and does.
    pub fn v1_status(&self, facts: &Facts) -> Value {
        let (hw, fixed, _) = self.hardware();
        let inner = self.lock();
        let running = u64::from(inner.live.busy);
        let mib = |v: &Value| v.as_f64().map(|b| round(b / 1048576.0, 0));
        let gib = |v: &Value| v.as_f64().map(|b| round(b / 1073741824.0, 1));
        let gpu = (!fixed["gpu_name"].is_null()).then(|| json!({
            "name": fixed["gpu_name"], "used_mib": mib(&hw["gpu_mem_used"]), "total_mib": mib(&hw["gpu_mem_total"]),
            "util_pct": hw["gpu_util"], "temp_c": hw["gpu_temp"], "power_w": hw["gpu_power"],
        }));
        let ram = hw["ram_total"].is_u64().then(|| json!({"used_gib": gib(&hw["ram_used"]), "total_gib": gib(&hw["ram_total"])}));
        json!({
            "service": "strata", "model": facts.model, "loaded": facts.loaded, "auto_load": true,
            "structured_output": {"formats": ["json_object", "json_schema"], "method": "prompt_and_validate", "constrained_decoding": false, "stream_buffered": true},
            "engine": inner.info.get("version"), "started": facts.started, "uptime_s": (now() - self.since) as u64,
            "cache_max_tokens": facts.context, "context": {"native": facts.context, "max_positions": facts.context},
            "concurrency": {"serving": 1, "requested": 1},
            "dialects": ["/v1/chat/completions", "/v1/messages", "/v1/responses"],
            "vision": {"enabled": facts.images, "available": facts.images, "error": null},
            "image_generation": {"enabled": false},
            "activity": {"requests": inner.totals.requests + running, "in_flight": running + self.queued.load(Ordering::Relaxed) as u64,
                         "last_request_at": inner.last_request_at.map(|t| t as u64)},
            "last_timings": inner.last_timings, "vram": {"elastic": false},
            "machine": {"at": now() as u64, "gpu": gpu, "ram": ram},
        })
    }

    /// `GET /v1/telemetry`: the terminal monitor's versioned snapshot (strata_cli/client.py `normalize_legacy` and what the server adds to it). No text of a
    /// request or an answer is in it.
    pub fn telemetry(&self, facts: &Facts) -> Value {
        let all = self.json(facts, false);
        let (live, hw, fixed) = (&all["live"], &all["hardware"], &all["hardware_static"]);
        const CARD: [&str; 12] = ["index", "name", "mem_used", "mem_total", "util", "temp", "power", "power_limit", "pcie_gen", "pcie_gen_max", "pcie_width", "pcie_width_max"];
        let pick = |row: &Value, keys: &[&str]| -> Value { keys.iter().map(|k| (k.to_string(), row[*k].clone())).collect::<Map<_, _>>().into() };
        let mut devices: Vec<Value> = hw["gpus"].as_array().map(|g| g.iter().take(16).map(|c| pick(c, &CARD)).collect()).unwrap_or_default();
        if devices.is_empty() && fixed["gpu_count"] == 1 && !fixed["gpu_name"].is_null() {
            let mut one = Map::from_iter([("index".to_string(), json!(0)), ("name".to_string(), fixed["gpu_name"].clone())]);
            one.extend(CARD[2..].iter().map(|k| (k.to_string(), hw[format!("gpu_{k}").as_str()].clone())));
            devices.push(one.into());
        }
        let per_device = if devices.is_empty() { "unavailable" } else { "measured" };
        for index in &facts.gpus {
            if !devices.iter().any(|d| d["index"] == *index) {
                devices.push(json!({"index": index, "name": null, "mem_used": null, "mem_total": null, "util": null, "temp": null, "power": null}));
            }
        }
        const RECENT: [&str; 10] = ["id", "time", "duration_s", "finish", "prompt_tokens", "reused", "output_tokens", "prompt_ms", "decode_ms", "first_engine_token_s"];
        let recent: Vec<Value> = all["requests"].as_array().unwrap().iter().map(|r| pick(r, &RECENT)).collect();
        let inner = self.lock();
        let waiting = |a: &&Active| a.state == "queued";
        let requests: Vec<Value> = inner
            .active
            .iter()
            .take(50)
            .map(|a| {
                json!({"id": a.id, "state": a.state, "queued_at": a.queued_at, "admitted_at": a.admitted_at, "prompt_tokens": a.prompt_tokens,
                       "slot": null, "group": null, "replica": null, "generated": null, "prompt_read": null})
            })
            .collect();
        let oldest = inner.active.iter().filter(waiting).map(|a| (now() - a.queued_at).max(0.0)).reduce(f64::max);
        let generated = if inner.live.busy { inner.live.generated as u64 } else { 0 };
        let mode = if facts.layer_split.is_some() { "layer split (configured)" } else { "single GPU or CPU" };
        json!({
            "schema_version": 1, "source": "server-v1", "sampled_at": all["time"],
            "instance": {"boot_time": facts.started, "server": "strata", "id": self.instance, "state": "ready"},
            "model": {"id": facts.model, "loaded": facts.loaded, "context": facts.context},
            "work": {
                "slots_requested": 1, "slots_effective": 1, "active": u64::from(inner.live.busy), "occupied_slots": null, "queued": live["queued"], "waiting": null,
                "outside_slots": null, "slots": [], "groups": null, "effective_rows_window": null, "batch_active_rows_window": null, "batch_sample_windows": null,
                "batch_sample_rows": null, "batch_sample_active_rows": null, "batch_sample_span_s": null, "batch_sample_age_s": null, "stage_in_flight": [],
                "stage_sample_span_s": null, "stage_sample_age_s": null, "requests": requests, "requests_omitted": inner.active.len().saturating_sub(50),
                "max_queue": null, "admission_limit": null, "admission_reserved": inner.active.len(), "admission_rejected": 0,
                "oldest_queue_s": oldest.map_or(json!(0), |s| json!(s)), "queue_timeout_s": null, "queue_timeouts": inner.queue_timeouts,
                "client_disconnect_cancels": inner.disconnects,
            },
            "rates": {"answer_tok_s": live["tok_s"], "answer_window_s": live["tok_s_window_s"], "prefill_tok_s": live["prefill_tok_s_mean"],
                      "output_tokens_server_counter": inner.totals.output_tokens + generated},
            "topology": {"mode": mode, "stages": [], "selected_devices": facts.gpus, "replica_devices": [], "replica_stages": [],
                         "configured_split": facts.layer_split, "resolved": false, "source": null},
            "devices": devices, "ram": {"used": hw["ram_used"], "total": hw["ram_total"]}, "recent": recent,
            "totals": pick(&all["totals"], &["since", "requests", "prompt_tokens", "output_tokens"]),
            "quality": {"request_correlation": "reported", "batch_window_rows": "unavailable", "batch_window_source": null, "stage_in_flight": "unavailable",
                        "stage_in_flight_source": null, "per_device": per_device, "placement": "unavailable"},
            "activity": {"last_seq": inner.event_seq, "events": inner.events},
        })
    }

    /// `GET /metrics` for a scraper (`Accept: text/plain`, `?format=prometheus`): vLLM's names (serve/prometheus.py `render`).
    pub fn prometheus_vllm(&self, facts: &Facts) -> String {
        let (model, context) = (&facts.model, facts.context);
        let m = self.json(facts, false);
        let inner = self.lock();
        let label = format!("model_name=\"{}\"", model.replace('\\', "\\\\").replace('"', "\\\""));
        let live = &m["live"];
        let totals = &m["totals"];
        let num = |v: &Value| v.as_f64().unwrap_or(0.0);
        let mut out: Vec<String> = Vec::new();
        let mut metric = |name: &str, kind: &str, help: &str, value: String| out.push(format!("# HELP {name} {help}\n# TYPE {name} {kind}\n{name}{{{label}}} {value}"));
        let busy = matches!(live["state"].as_str(), Some("reading" | "generating"));
        let used = if busy { num(&live["prompt_tokens"]) + num(&live["generated"]) } else { 0.0 };
        metric("vllm:num_requests_running", "gauge", "Requests reading their prompt or generating.", (busy as u8).to_string());
        metric("vllm:num_requests_waiting", "gauge", "Requests waiting for their turn.", num(&live["queued"]).to_string());
        metric("vllm:kv_cache_usage_perc", "gauge", "The running request's share of the context (1 = full).",
            if context > 0 { round((used / context as f64).min(1.0), 4).to_string() } else { "0".into() });
        metric("vllm:prompt_tokens_total", "counter", "Prompt tokens of the finished requests.", num(&totals["prompt_tokens"]).to_string());
        metric("vllm:generation_tokens_total", "counter", "Generated tokens.", num(&totals["output_tokens"]).to_string());
        metric("vllm:request_success_total", "counter", "Finished requests.", num(&totals["requests"]).to_string());
        metric("vllm:prefix_cache_queries_total", "counter", "Prompt tokens looked up in the prompt cache.", num(&totals["prompt_tokens"]).to_string());
        metric("vllm:prefix_cache_hits_total", "counter", "Prompt tokens the prompt cache already held.", num(&totals["reused"]).to_string());
        metric("vllm:spec_decode_num_draft_tokens_total", "counter", "MTP draft tokens offered.", num(&totals["drafts_offered"]).to_string());
        metric("vllm:spec_decode_num_accepted_tokens_total", "counter", "MTP draft tokens accepted.", num(&totals["drafts_accepted"]).to_string());
        metric("vllm:num_preemptions_total", "counter", "Preempted requests (Strata does not preempt).", "0".into());
        for (name, h, help) in [
            ("vllm:time_to_first_token_seconds", &inner.ttft, "Time to the first token."),
            ("vllm:inter_token_latency_seconds", &inner.itl, "Time between two tokens."),
            ("vllm:e2e_request_latency_seconds", &inner.e2e, "A request from start to end."),
        ] {
            out.push(format!("# HELP {name} {help}\n# TYPE {name} histogram"));
            for (b, c) in BUCKETS.iter().zip(h.counts.iter()) {
                out.push(format!("{name}_bucket{{{label},le=\"{b:?}\"}} {c}"));
            }
            out.push(format!("{name}_bucket{{{label},le=\"+Inf\"}} {}", h.n));
            out.push(format!("{name}_sum{{{label}}} {}\n{name}_count{{{label}}} {}", round(h.sum, 6), h.n));
        }
        // what vLLM has no name for, under `strata:` and the JSON's key
        let mut typed = std::collections::HashSet::new();
        let mut strata = |name: &str, kind: &str, help: &str, value: Option<f64>, labels: &str| {
            let Some(value) = value else { return };
            if typed.insert(name.to_string()) {
                out.push(format!("# HELP strata:{name} {help}\n# TYPE strata:{name} {kind}"));
            }
            out.push(format!("strata:{name}{{{label}{labels}}} {value}"));
        };
        for state in ["unloaded", "idle", "reading", "generating"] {
            strata("live_state", "gauge", "1 for what the engine is doing (live.state).", Some((live["state"] == state) as u8 as f64), &format!(",state=\"{state}\""));
        }
        strata("live_tok_s", "gauge", "Decode rate over the last seconds (live.tok_s).", Some(live["tok_s"].as_f64().unwrap_or(0.0)), "");
        strata("live_prefill_tok_s_mean", "gauge", "Prompt reading rate of the running request (live.prefill_tok_s_mean).", Some(0.0), "");
        strata("live_prompt_read", "gauge", "Prompt tokens read so far by the running request (live.prompt_read).", Some(live["prompt_read"].as_f64().unwrap_or(0.0)), "");
        strata("engine_max_context", "gauge", "The engine's context (engine.max_context).", Some(context as f64), "");
        strata("totals_prompt_seconds_total", "counter", "Time spent reading prompts (totals.prompt_ms).", Some(round(num(&totals["prompt_ms"]) / 1000.0, 3)), "");
        strata("totals_decode_seconds_total", "counter", "Time spent generating (totals.decode_ms).", Some(round(num(&totals["decode_ms"]) / 1000.0, 3)), "");
        let last = m["requests"].get(0);
        strata("last_decode_tok_s", "gauge", "The last request's decode rate (requests[0].decode_tok_s).", last.and_then(|r| r["decode_tok_s"].as_f64()), "");
        out.join("\n") + "\n"
    }

    /// `GET /metrics/prometheus`: the totals and what is running under llama-server's names (`Service.prometheus`).
    pub fn prometheus_llamacpp(&self, model_loaded: bool) -> String {
        let mut inner = self.lock();
        let t = &inner.totals;
        let running = inner.live.busy as u8;
        let prompt_n = t.prompt_tokens.saturating_sub(t.reused) as f64;
        let (prompt_s, decode_s) = (t.prompt_ms / 1000.0, t.decode_ms / 1000.0);
        let predicted = t.output_tokens as f64;
        let (was_prompt_n, was_prompt_s, was_predicted_n, was_decode_s) = inner.scrape;
        let (d_prompt_n, d_prompt_s) = (prompt_n - was_prompt_n, prompt_s - was_prompt_s);
        let (d_predicted_n, d_decode_s) = (predicted - was_predicted_n, decode_s - was_decode_s);
        let rows: Vec<(&str, &str, &str, String)> = vec![
            ("llamacpp:prompt_tokens_total", "counter", "Prompt tokens read", prompt_n.to_string()),
            ("llamacpp:prompt_tokens_cached_total", "counter", "Prompt tokens the conversation cache already held", t.reused.to_string()),
            ("llamacpp:prompt_seconds_total", "counter", "Prompt read time", prompt_s.to_string()),
            ("llamacpp:tokens_predicted_total", "counter", "Tokens generated", t.output_tokens.to_string()),
            ("llamacpp:tokens_predicted_seconds_total", "counter", "Generation time", decode_s.to_string()),
            ("llamacpp:prompt_tokens_seconds", "gauge", "Average prompt read throughput in tokens/s, since the last scrape",
                (if d_prompt_s > 0.0 { d_prompt_n / d_prompt_s } else { 0.0 }).to_string()),
            ("llamacpp:predicted_tokens_seconds", "gauge", "Average generation throughput in tokens/s, since the last scrape",
                (if d_decode_s > 0.0 { d_predicted_n / d_decode_s } else { 0.0 }).to_string()),
            ("llamacpp:requests_processing", "gauge", "Requests running", running.to_string()),
            ("llamacpp:requests_deferred", "gauge", "Requests waiting their turn", self.queued.load(Ordering::Relaxed).to_string()),
            ("strata:requests_total", "counter", "Requests finished", t.requests.to_string()),
            ("strata:drafts_offered_total", "counter", "Speculative draft tokens offered", t.drafts_offered.to_string()),
            ("strata:drafts_accepted_total", "counter", "Speculative draft tokens accepted", t.drafts_accepted.to_string()),
            ("strata:tool_calls_unread_total", "counter", "<tool_call> blocks returned as text (an undeclared name or a form the template does not use)", t.tool_calls_unread.to_string()),
            ("strata:model_loaded", "gauge", "1 while the model is loaded", (model_loaded as u8).to_string()),
        ];
        let text: String = rows.iter().map(|(name, kind, help, value)| format!("# HELP {name} {help}\n# TYPE {name} {kind}\n{name} {value}\n")).collect();
        inner.scrape = (prompt_n, prompt_s, predicted, decode_s);
        text
    }
}

impl Inner {
    fn event(&mut self, id: &str, event: &str, outcome: Option<&str>) {
        self.event_seq += 1;
        let mut row = json!({"seq": self.event_seq, "at": now(), "request_id": id, "event": event});
        if let Some(outcome) = outcome {
            row["outcome"] = outcome.into();
        }
        if self.events.len() >= 32 {
            self.events.pop_front();
        }
        self.events.push_back(row);
    }
}

fn last_chars(text: &str, n: usize) -> &str {
    text.char_indices().rev().nth(n - 1).map_or(text, |(at, _)| &text[at..])
}

/// How a request ended, for its record and the totals.
#[derive(Default)]
pub struct Ended {
    pub finish: &'static str,
    pub prompt_tokens: Option<usize>,
    pub reused: Option<usize>,
    pub completion_tokens: Option<usize>,
    pub prompt_ms: f64,
    pub decode_ms: f64,
    pub generated: usize,
    pub drafted: usize,
    pub accepted: usize,
    pub cancelled: bool,
    pub engine_gen: Option<u64>,
    /// the reply's `timings`, for `/v1/status`
    pub timings: Option<Value>,
}

/// The running request. Dropped without `finish`, it is recorded as "disconnect": the client left (Python: `GeneratorExit`).
pub struct Running {
    metrics: Arc<Metrics>,
    id: String,
    done: bool,
}

impl Running {
    pub fn id(&self) -> String {
        self.id.clone()
    }

    pub fn token(&self, generated: usize) {
        self.metrics.token(&self.id, generated);
    }

    pub fn progress(&self, read: usize, total: usize, reused: usize, rate: Option<f64>) {
        self.metrics.progress(&self.id, read, total, reused, rate);
    }

    pub fn doing(&self, phase: &str, tool: Option<&str>, text: &str) {
        self.metrics.doing(&self.id, phase, tool, text);
    }

    pub fn finish(&mut self, end: Ended) {
        if !self.done {
            self.done = true;
            self.metrics.end(&self.id, end);
        }
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        self.finish(Ended { finish: "disconnect", cancelled: true, ..Ended::default() });
    }
}

/// Counts a request as waiting while it is alive (the engine's turn is taken, or it gave up).
pub struct Waiting(pub Arc<Metrics>);

impl Waiting {
    pub fn new(metrics: &Arc<Metrics>) -> Self {
        metrics.queued.fetch_add(1, Ordering::Relaxed);
        Waiting(metrics.clone())
    }
}

impl Drop for Waiting {
    fn drop(&mut self) {
        self.0.queued.fetch_sub(1, Ordering::Relaxed);
    }
}
