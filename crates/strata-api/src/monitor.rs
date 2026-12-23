// The request monitor (`"api_monitor": true` in the config, off otherwise): the last 100 requests with their prompts and answers, in memory only, for the
// page at /api-monitor and `/api/requests` (serve/server.py `begin_request`, `_captured`). No headers and no keys are kept.
use crate::{json_response, HttpResponse};
use http_body_util::{BodyExt, StreamBody};
use hyper::body::{Bytes, Frame};
use hyper::StatusCode;
use serde_json::{json, Map, Value};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokio_stream::StreamExt;

const KEPT: usize = 100;
/// characters kept of each text
const LIMIT: usize = 262_144;

struct Record {
    shown: Map<String, Value>,
    clock: Instant,
}

#[derive(Default)]
pub struct Monitor(Mutex<VecDeque<Arc<Mutex<Record>>>>);

fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

fn millis(clock: Instant) -> f64 {
    (clock.elapsed().as_secs_f64() * 1e3).round() / 1e3
}

/// The text, cut to `LIMIT` characters, and whether it was cut.
fn bounded(text: String) -> (String, bool) {
    match text.char_indices().nth(LIMIT) {
        Some((at, _)) => (text[..at].to_string(), true),
        None => (text, false),
    }
}

impl Record {
    fn add(&mut self, name: &str, text: &str) {
        if text.is_empty() {
            return;
        }
        let Some(Value::String(have)) = self.shown.get_mut(name) else { return };
        let room = LIMIT.saturating_sub(have.chars().count());
        let cut = text.char_indices().nth(room).map_or(text.len(), |(at, _)| at);
        have.push_str(&text[..cut]);
        if cut < text.len() {
            self.shown.insert(format!("{name}_truncated"), json!(true));
        }
        if self.shown["first_token_s"].is_null() {
            let s = millis(self.clock);
            self.shown.insert("first_token_s".into(), json!(s));
        }
    }

    /// One event of a stream, of any of the three APIs.
    fn event(&mut self, e: &Value) {
        let text = |v: &Value| v.as_str().unwrap_or("").to_string();
        let kind = e["type"].as_str().unwrap_or("");
        let delta = if kind.is_empty() { &e["choices"][0]["delta"] } else { &e["delta"] };
        let (output, reasoning) = match kind {
            "" => (text(&delta["content"]), text(&delta["reasoning_content"])),
            "response.output_text.delta" => (text(delta), String::new()),
            "response.reasoning_text.delta" => (String::new(), text(delta)),
            _ => (text(&delta["text"]), text(&delta["thinking"])),
        };
        self.add("output", &output);
        self.add("reasoning", &reasoning);
        self.facts(e);
        if !e["response"].is_null() {
            self.facts(&e["response"]);
        }
    }

    fn facts(&mut self, body: &Value) {
        for key in ["usage", "timings", "error"] {
            if !body[key].is_null() {
                self.shown.insert(key.into(), body[key].clone());
            }
        }
    }

    fn end(&mut self) {
        if self.shown["state"] == "running" {
            let state = if self.shown.contains_key("error") { "error" } else { "completed" };
            self.shown.insert("state".into(), json!(state));
            self.shown.insert("wallclock_s".into(), json!(millis(self.clock)));
            self.shown.insert("finished_at".into(), json!(now()));
        }
    }
}

/// A record ends with its response's body, also when the client leaves in the middle.
struct Open(Arc<Mutex<Record>>, bool);

impl Drop for Open {
    fn drop(&mut self) {
        let mut record = self.0.lock().unwrap_or_else(|p| p.into_inner());
        if !self.1 && record.shown["state"] == "running" {
            record.shown.insert("outcome".into(), json!("disconnected"));
            record.shown.insert("state".into(), json!("disconnected"));
            let s = millis(record.clock);
            record.shown.insert("wallclock_s".into(), json!(s));
            record.shown.insert("finished_at".into(), json!(now()));
        }
        record.end();
    }
}

impl Monitor {
    /// The request as it came: the handle its response is given to.
    pub fn begin(&self, path: &str, model: &str, body: &[u8]) -> impl FnOnce(HttpResponse) -> HttpResponse {
        let request: Value = serde_json::from_slice(body).unwrap_or(Value::Null);
        let (input, cut) = bounded(serde_json::to_string_pretty(&request).unwrap_or_default());
        let shown = json!({
            "id": crate::chat::hex_id(12), "path": path, "model": request["model"].as_str().unwrap_or(model), "started_at": now(), "state": "running",
            "stream": request["stream"] == true, "response_format": request["response_format"]["type"], "input": input, "input_truncated": cut,
            "output": "", "reasoning": "", "output_truncated": false, "reasoning_truncated": false, "queue_s": 0.0, "load_s": 0.0, "first_token_s": null,
        });
        let Value::Object(shown) = shown else { unreachable!() };
        let record = Arc::new(Mutex::new(Record { shown, clock: Instant::now() }));
        let mut all = self.0.lock().unwrap_or_else(|p| p.into_inner());
        if all.len() >= KEPT {
            all.pop_front();
        }
        all.push_back(record.clone());
        move |response| watch(record, response)
    }

    /// `GET /api/requests[?id=]`: one request whole, or all without their texts, the newest first.
    pub fn view(&self, query: &str, loaded: bool) -> HttpResponse {
        let id = query.split('&').find_map(|p| p.strip_prefix("id=")).filter(|i| !i.is_empty());
        let all = self.0.lock().unwrap_or_else(|p| p.into_inner());
        let read = |r: &Arc<Mutex<Record>>| {
            let r = r.lock().unwrap_or_else(|p| p.into_inner());
            (r.shown.clone(), millis(r.clock))
        };
        if let Some(id) = id {
            return match all.iter().map(read).find(|r| r.0["id"] == *id) {
                Some((shown, _)) => json_response(StatusCode::OK, shown.into()),
                None => crate::service::plain(404, "request no longer retained"),
            };
        }
        let rows: Vec<Value> = all
            .iter()
            .rev()
            .map(read)
            .map(|(mut shown, age)| {
                shown.retain(|k, _| !["input", "output", "reasoning", "response"].contains(&k.as_str()));
                shown.entry("wallclock_s").or_insert(json!(age));
                shown.into()
            })
            .collect();
        json_response(StatusCode::OK, json!({"requests": rows, "retention": KEPT, "persistent": false, "loaded": loaded, "auto_load": true}))
    }
}

/// The same response, read on its way out.
fn watch(record: Arc<Mutex<Record>>, response: HttpResponse) -> HttpResponse {
    let (parts, body) = response.into_parts();
    let stream = parts.headers.get("content-type").is_some_and(|t| t.as_bytes().starts_with(b"text/event-stream"));
    record.lock().unwrap_or_else(|p| p.into_inner()).shown.insert("http_status".into(), json!(parts.status.as_u16()));
    let mut open = Open(record, false);
    let mut pending: Vec<u8> = Vec::new();
    let frames = body.into_data_stream().map(Some).chain(tokio_stream::once(None)).filter_map(move |chunk| {
        let mut record = open.0.lock().unwrap_or_else(|p| p.into_inner());
        let Some(chunk) = chunk else {
            if !stream {
                let text = String::from_utf8_lossy(&pending).into_owned();
                if let Ok(body) = serde_json::from_str::<Value>(&text) {
                    let message = &body["choices"][0]["message"];
                    let part = |kind: &str, key: &str| -> String {
                        let items = body["content"].as_array().or(body["output"].as_array());
                        let inner = items.into_iter().flatten().flat_map(|i| std::iter::once(i).chain(i["content"].as_array().into_iter().flatten()));
                        inner.filter(|i| i["type"] == *kind).filter_map(|i| i[key].as_str()).collect()
                    };
                    let output = message["content"].as_str().map_or_else(|| part("text", "text") + &part("output_text", "text"), str::to_string);
                    let reasoning = message["reasoning_content"].as_str().map_or_else(|| part("thinking", "thinking") + &part("reasoning_text", "text"), str::to_string);
                    record.add("output", &output);
                    record.add("reasoning", &reasoning);
                    record.facts(&body);
                }
                let (text, cut) = bounded(text);
                record.shown.insert("response".into(), json!(text));
                record.shown.insert("response_truncated".into(), json!(cut));
            }
            record.end();
            drop(record);
            open.1 = true;
            return None;
        };
        let bytes: Bytes = chunk.unwrap_or_else(|never| match never {});
        pending.extend_from_slice(&bytes);
        if stream {
            while let Some(end) = pending.iter().position(|b| *b == b'\n') {
                let line: Vec<u8> = pending.drain(..=end).collect();
                if let Some(event) = line.strip_prefix(b"data: ").and_then(|data| serde_json::from_slice::<Value>(data).ok()) {
                    record.event(&event);
                }
            }
        }
        Some(Ok(Frame::data(bytes)))
    });
    hyper::Response::from_parts(parts, StreamBody::new(frames).boxed_unsync())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn events_of_every_api_add_up() {
        let mut r = Record { shown: json!({"output": "", "reasoning": "", "first_token_s": null, "state": "running"}).as_object().unwrap().clone(), clock: Instant::now() };
        r.event(&json!({"choices": [{"delta": {"content": "a", "reasoning_content": "r"}}]}));
        r.event(&json!({"type": "response.output_text.delta", "delta": "b"}));
        r.event(&json!({"type": "content_block_delta", "delta": {"type": "text_delta", "text": "c"}}));
        r.event(&json!({"type": "response.completed", "response": {"usage": {"n": 1}}}));
        r.end();
        assert_eq!((&r.shown["output"], &r.shown["reasoning"], &r.shown["usage"], &r.shown["state"]), (&json!("abc"), &json!("r"), &json!({"n": 1}), &json!("completed")));
        assert!(r.shown["first_token_s"].is_number());
    }

    #[test]
    fn a_long_text_is_cut_and_said_to_be() {
        assert_eq!(bounded("é".repeat(LIMIT + 1)), ("é".repeat(LIMIT), true));
        assert!(!bounded("é".repeat(LIMIT)).1);
    }
}
