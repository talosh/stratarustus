// What the Python server's `/metrics` shows (Service.metrics, serve/prometheus.py): the engine's facts, what it is doing now, the last requests,
// the totals since start, and the same in Prometheus text (vLLM's metric names, plus llama.cpp's under `/metrics/prometheus`).
// Not here: the hardware telemetry (GPU / CPU / RAM series), the conversation-cache view and the batch slots (nothing in this server).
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
    /// (time, tokens generated) of the recent tokens, for the rate over `RATE_WINDOW_S`
    rate: VecDeque<(Instant, usize)>,
}

#[derive(Default)]
struct Inner {
    live: Live,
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
}

impl Metrics {
    pub fn new() -> Arc<Self> {
        Arc::new(Self { inner: Mutex::new(Inner::default()), queued: AtomicUsize::new(0), seq: AtomicU64::new(0), since: now() })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// The engine's INFO facts, as `key=value` words (what the Monitor tab shows under `engine`).
    pub fn set_info(&self, lines: &[String]) {
        let mut info = Map::new();
        for line in lines {
            for word in line.split_whitespace().skip(1) {
                if let Some((k, v)) = word.split_once('=') {
                    info.insert(k.to_string(), v.parse::<i64>().map(Value::from).or_else(|_| v.parse::<f64>().map(Value::from)).unwrap_or_else(|_| Value::String(v.to_string())));
                }
            }
        }
        self.lock().info = info;
    }

    /// A request that will be run: its guard. It is not the running one until `start` (the engine's turn), so a request that waits changes nothing.
    pub fn prepare(self: &Arc<Self>) -> Running {
        let id = format!("{:x}", self.seq.fetch_add(1, Ordering::Relaxed) + 1);
        Running { metrics: self.clone(), id, done: false }
    }

    /// The request got the engine's turn: it is the running one until its guard ends.
    pub fn start(&self, id: &str, prompt_tokens: usize, max_tokens: usize) {
        self.lock().live = Live {
            busy: true,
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
        inner.live.first_token.get_or_insert(at);
        inner.live.generated = generated;
        inner.live.rate.push_back((at, generated));
        while inner.live.rate.front().is_some_and(|(t, _)| at.duration_since(*t).as_secs_f64() > RATE_WINDOW_S * 2.0) && inner.live.rate.len() > 2 {
            inner.live.rate.pop_front();
        }
    }

    fn progress(&self, id: &str, read: usize, total: usize) {
        let mut inner = self.lock();
        if inner.live.id == id {
            inner.live.read = Some((read, total));
        }
    }

    fn end(&self, id: &str, end: Ended) {
        let mut inner = self.lock();
        if inner.live.id != id {
            return;
        }
        let live = std::mem::take(&mut inner.live);
        let started = live.started_unix;
        let duration = live.started.map_or(0.0, |s| s.elapsed().as_secs_f64());
        let ttft = live.first_token.zip(live.started).map(|(f, s)| f.duration_since(s).as_secs_f64());
        let n = end.completion_tokens.unwrap_or(live.generated);
        // a request that ended without the engine's own count (the client left, the engine died) read its whole prompt, as far as anyone knows
        let seen = end.prompt_tokens.unwrap_or(live.prompt_tokens);
        let decode_tok_s = (n > 0 && end.generated >= 2 && end.decode_ms > 0.0).then(|| round(end.generated as f64 / (end.decode_ms / 1000.0), 1));
        let record = json!({
            "id": live.id, "projection": Value::Null, "time": started, "duration_s": round(duration, 1), "finish": end.finish,
            "gen": Value::Null, "prompt_tokens": seen, "reused": end.reused, "output_tokens": n,
            "first_engine_token_s": ttft.map(|t| round(t, 3)),
            "prompt_total": live.prompt_tokens, "prompt_read": (!end.cancelled).then(|| seen.saturating_sub(end.reused.unwrap_or(0))),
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
        record["prompt_read"] = json!(prompt_tokens.saturating_sub(*reused_tokens));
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
    pub fn json(&self, model: &str, context: usize, images: bool, engine_gen: u64, all: bool) -> Value {
        let inner = self.lock();
        let live = &inner.live;
        let queued = self.queued.load(Ordering::Relaxed);
        let (state, running) = if live.busy && live.first_token.is_none() {
            ("reading", true)
        } else if live.busy {
            ("generating", true)
        } else if context == 0 {
            ("unloaded", false)
        } else {
            ("idle", false)
        };
        let now_i = Instant::now();
        let elapsed = live.started.map(|s| now_i.duration_since(s).as_secs_f64());
        // tok/s over the last RATE_WINDOW_S seconds, and the mean since the first token
        let (rate, mean) = match (state, live.first_token) {
            ("generating", Some(first)) => {
                let since = now_i.duration_since(first).as_secs_f64();
                let recent: Vec<_> = live.rate.iter().filter(|(t, _)| now_i.duration_since(*t).as_secs_f64() <= RATE_WINDOW_S).collect();
                let rate = match (recent.first(), recent.last()) {
                    (Some((t0, n0)), Some((t1, n1))) if t1 > t0 => (*n1 - *n0) as f64 / t1.duration_since(*t0).as_secs_f64(),
                    _ => 0.0,
                };
                (Some(round(rate, 1)), Some(round(if since > 0.0 { live.generated as f64 / since } else { 0.0 }, 1)))
            }
            _ => (None, None),
        };
        let mut live_json = json!({
            "state": state, "queued": queued, "phase": running.then_some(state),
            "prompt_tokens": running.then_some(live.prompt_tokens), "prompt_read": Value::Null, "prompt_total": Value::Null,
            "generated": running.then_some(live.generated), "max_tokens": running.then_some(live.max_tokens),
            "elapsed_s": elapsed.filter(|_| running).map(|e| round(e, 1)),
            "tok_s": rate, "tok_s_mean": mean, "prefill_tok_s_mean": Value::Null,
            "reused": running.then_some(live.reused), "tok_s_window_s": rate.map(|_| RATE_WINDOW_S),
        });
        if state == "reading" {
            if let Some((read, total)) = live.read {
                live_json["prompt_read"] = json!(read);
                live_json["prompt_total"] = json!(total);
            }
        }
        let mut engine = json!({"model": model, "max_context": context, "images": images, "gen": engine_gen});
        for (k, v) in &inner.info {
            engine[k.as_str()] = v.clone();
        }
        let shown: Vec<&Value> = inner.history.iter().rev().take(if all { KEPT } else { SHOWN }).collect();
        let t = &inner.totals;
        json!({
            "engine": engine, "live": live_json, "requests": shown,
            "conversation_cache": {"parked": 0, "parks": 0, "restores": 0, "evictions": 0, "refused": {}},
            "requests_kept": inner.history.len(),
            "totals": {
                "since": self.since, "requests": t.requests, "prompt_tokens": t.prompt_tokens, "reused": t.reused, "output_tokens": t.output_tokens,
                "prompt_ms": t.prompt_ms, "decode_ms": t.decode_ms, "drafts_offered": t.drafts_offered, "drafts_accepted": t.drafts_accepted,
            },
            "hardware": {}, "hardware_static": {}, "history": {}, "time": now(),
        })
    }

    /// `GET /metrics` for a scraper (`Accept: text/plain`, `?format=prometheus`): vLLM's names (serve/prometheus.py `render`).
    pub fn prometheus_vllm(&self, model: &str, context: usize, images: bool, engine_gen: u64) -> String {
        let m = self.json(model, context, images, engine_gen, false);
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

    pub fn progress(&self, read: usize, total: usize) {
        self.metrics.progress(&self.id, read, total);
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
