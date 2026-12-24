// The request side of seamless compaction, ported from tools/seamless/server/seamless.py (this repository):
//   Seamless.expand, Seamless.view / _compacted, strip_thoughts, header, and the records file (records.json).
// The background jobs (observe's planning, the worker, the engine's J* lines) are in jobs.rs, as more methods of `Seamless`.
// `bench/serve/rust_seam_check.py` compares view, replaced count and base key with the Python module on scenarios built from real
// record shapes, including the strata_base protocol (docs/SEAMLESS_BASE_PROTOCOL.md).
use crate::jobs::{Config, Machine};
use crate::normalize::ChainCache;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

/// marks the stub messages that stand for a base (T069)
pub const BASE_FIELD: &str = "_strata_base";

/// the working-memory prompt (tools/seamless/server/seamless_memory.md); STRATA_SEAMLESS_PROMPT_FILE replaces it
pub fn memory_prompt() -> String {
    std::env::var_os("STRATA_SEAMLESS_PROMPT_FILE")
        .and_then(|f| std::fs::read_to_string(f).ok())
        .unwrap_or_else(|| include_str!("../../../tools/seamless/server/seamless_memory.md").to_string())
}

/// 409 `strata_base_unknown`: the request builds on a compaction this server does not hold.
#[derive(Debug, PartialEq)]
pub struct BaseLost(pub String);

#[derive(Clone, Serialize, Deserialize)]
pub struct Record {
    pub key: String,
    pub k: usize,
    #[serde(default)]
    pub strip_to: usize,
    pub replacement: Vec<Value>,
    /// created, used, n, memory_tokens, shadow_tokens, ...: kept as they are
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// The conversation of a request: `stubs` messages standing for a base, then the messages sent. The hash of the last stub is the
/// base's key, so a hash chain over the whole equals the chain of the history the client keeps.
pub struct History {
    pub stubs: usize,
    pub key: String,
    pub messages: Arc<Vec<Value>>,
}

impl Drop for History {
    fn drop(&mut self) {
        crate::normalize::let_go(std::mem::take(&mut self.messages));
    }
}

pub struct View {
    pub messages: Vec<Value>,
    pub replaced: usize,
    pub base_key: String,
}

pub struct Seamless {
    dir: PathBuf,
    records: Mutex<Vec<Record>>,
    cache: ChainCache,
    pub(crate) machine: Machine,
}

impl Seamless {
    pub fn open(dir: PathBuf, hash_keep: usize, context: usize) -> std::io::Result<Self> {
        std::fs::create_dir_all(&dir)?;
        let records = std::fs::read(dir.join("records.json")).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
        Ok(Seamless { dir, records: Mutex::new(records), cache: ChainCache::new(hash_keep), machine: Machine::new(Config::from_env(context, memory_prompt())) })
    }

    pub fn with_records(records: Vec<Record>, hash_keep: usize) -> Self {
        Seamless {
            dir: PathBuf::new(),
            records: Mutex::new(records),
            cache: ChainCache::new(hash_keep),
            machine: Machine::new(Config::from_env(131072, memory_prompt())),
        }
    }

    pub(crate) fn dir_path(&self) -> &std::path::Path {
        &self.dir
    }

    pub(crate) fn records_lock(&self) -> std::sync::MutexGuard<'_, Vec<Record>> {
        self.records.lock().unwrap()
    }

    /// A finished compaction: it replaces the record with the same key and length, then the file is written.
    pub(crate) fn replace_record(&self, rec: Record) {
        self.records.lock().unwrap().retain(|r| !(r.key == rec.key && r.k == rec.k));
        self.records.lock().unwrap().push(rec);
        if !self.dir.as_os_str().is_empty() {
            if let Err(e) = self.save() {
                crate::jobs::log(&format!("records.json not written: {e}"));
            }
        }
    }

    pub fn record_count(&self) -> usize {
        self.records.lock().unwrap().len()
    }

    pub fn save(&self) -> std::io::Result<()> {
        let mut records = self.records.lock().unwrap();
        // newest use first, at most 64 (as the Python module)
        let stamp = |r: &Record| r.extra.get("used").or_else(|| r.extra.get("created")).and_then(Value::as_f64).unwrap_or(0.0);
        records.sort_by(|a, b| stamp(b).partial_cmp(&stamp(a)).unwrap_or(std::cmp::Ordering::Equal));
        records.truncate(64);
        let tmp = self.dir.join("records.json.tmp");
        std::fs::write(&tmp, serde_json::to_vec(&*records).map_err(std::io::Error::other)?)?;
        std::fs::rename(tmp, self.dir.join("records.json"))
    }

    /// `Seamless.expand`: the messages of a request, with the stand-ins of its `strata_base` in front.
    pub fn expand(&self, request: &Value, messages: Arc<Vec<Value>>) -> Result<History, BaseLost> {
        let Some(base) = request.get("strata_base").filter(|b| !b.is_null()) else {
            return Ok(History { stubs: 0, key: String::new(), messages });
        };
        let key = base.get("key").and_then(Value::as_str).filter(|k| k.len() == 64);
        let k = base.get("k").and_then(Value::as_u64).filter(|k| *k > 0 && base["k"].is_u64());
        let (Some(key), Some(k)) = (key, k) else {
            return Err(BaseLost("strata_base must be {\"key\": <64 hex digits>, \"k\": <number of messages it replaces>}".into()));
        };
        let k = k as usize;
        if !self.records.lock().unwrap().iter().any(|r| r.key == key && r.k == k) {
            return Err(BaseLost("this server holds no compaction with that key (it restarted, or the memory was replaced): send the whole history".into()));
        }
        Ok(History { stubs: k, key: key.to_string(), messages })
    }

    /// `prefix_hashes` of a history: None for the stand-ins before the last one.
    pub(crate) fn hashes(&self, h: &History) -> Vec<Option<String>> {
        if h.stubs == 0 {
            return self.cache.chain(&h.messages, b"").0.into_iter().map(Some).collect();
        }
        let start: Vec<u8> = (0..32).map(|i| u8::from_str_radix(&h.key[2 * i..2 * i + 2], 16).unwrap_or(0)).collect();
        let mut out = vec![None; h.stubs - 1];
        out.push(Some(h.key.clone()));
        out.extend(self.cache.chain(&h.messages, &start).0.into_iter().map(Some));
        out
    }

    /// How many messages the newest compaction of this history replaces (0: none): `view`'s choice, without making the view.
    pub fn replaced_now(&self, h: &History) -> usize {
        let hs = self.hashes(h);
        let records = self.records.lock().unwrap();
        records.iter().filter(|r| r.k >= 1 && r.k <= hs.len() && hs[r.k - 1].as_deref() == Some(r.key.as_str())).map(|r| r.k).max().unwrap_or(0)
    }

    /// UR5K-7: the length this history had right after its newest compaction (0: none, or not known).
    pub(crate) fn compacted_len(&self, h: &History) -> usize {
        let hs = self.hashes(h);
        let records = self.records.lock().unwrap();
        let newest = records.iter().filter(|r| r.k >= 1 && r.k <= hs.len() && hs[r.k - 1].as_deref() == Some(r.key.as_str())).max_by_key(|r| r.k);
        newest.and_then(|r| r.extra.get("shadow_tokens")).and_then(Value::as_u64).unwrap_or(0) as usize
    }

    /// `Seamless.view` / `_compacted`: what the model is sent for the history (the newest record its original prefix starts with).
    pub fn view(&self, h: &History) -> Result<View, BaseLost> {
        let gone = || BaseLost("the compaction this request builds on is gone: send the whole history".into());
        let mut records = self.records.lock().unwrap();
        if records.is_empty() {
            return if h.stubs > 0 { Err(gone()) } else { Ok(View { messages: (*h.messages).clone(), replaced: 0, base_key: String::new() }) };
        }
        let hs = self.hashes(h);
        let mut best: Option<usize> = None;
        for (i, r) in records.iter().enumerate() {
            if r.k >= 1 && r.k <= hs.len() && hs[r.k - 1].as_deref() == Some(r.key.as_str()) && best.is_none_or(|b| r.k > records[b].k) {
                best = Some(i);
            }
        }
        let Some(b) = best else {
            return if h.stubs > 0 { Err(gone()) } else { Ok(View { messages: (*h.messages).clone(), replaced: 0, base_key: String::new() }) };
        };
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0);
        records[b].extra.insert("used".into(), serde_json::json!(now));
        self.machine.counted_rewrite();
        let r = &records[b];
        // kept = strip_thoughts(whole, k, strip_to)[k:]; the whole list is the stand-ins and `messages`
        let from = r.k - h.stubs;
        let lo = from;
        let hi = r.strip_to.saturating_sub(h.stubs).min(h.messages.len());
        let mut out: Vec<Value> = r.replacement.clone();
        for (i, m) in h.messages.iter().enumerate().skip(from) {
            if i >= lo && i < hi && m.get("role").and_then(Value::as_str) == Some("assistant") {
                let mut m = m.clone();
                if let Some(o) = m.as_object_mut() {
                    o.remove("reasoning_content");
                    o.remove("reasoning");
                }
                out.push(m);
            } else {
                out.push(m.clone());
            }
        }
        Ok(View { messages: out, replaced: r.k, base_key: r.key.clone() })
    }
}

/// `Seamless.header`: the response's X-Strata-Seamless.
pub fn header(replaced: usize, base_key: &str, n_tokens: usize, job_state: Option<&str>) -> String {
    let mut parts = vec!["on".to_string()];
    if replaced > 0 {
        parts = vec!["compacted".into(), format!("replaced={replaced}"), format!("prompt={n_tokens}")];
        if !base_key.is_empty() {
            parts.push(format!("base={base_key}"));
        }
    }
    if let Some(state) = job_state {
        parts.push(format!("job={}", state.to_lowercase()));
    }
    parts.join("; ")
}
