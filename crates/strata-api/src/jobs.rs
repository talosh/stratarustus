// The compaction jobs of seamless compaction: a port of the job half of tools/seamless/server/seamless.py (T069 version; the request
// half is in seamless.rs). Same states (PLANNED -> COMPACTING -> REBUILDING -> done), same engine lines (`JOB`, `JSTOP`, `JSHARE`), same
// record and journal files, same environment variables with the same defaults, so the two servers can share one STRATA_SEAMLESS_DIR.
//
// Differences that are on purpose:
//   - the worker is a thread that ticks every 200 ms like the Python one; the engine's job lines reach it through a channel and are
//     handled at the tick (Python handles them in the engine reader thread, at once).
// The read-ahead after a reply (STRATA_SEAMLESS_PREWARM) is in chat.rs (`Ahead`), where the reply is read.
//
// `bench/serve/rust_seam_jobs_check.py` runs both servers on a mock engine that speaks the job lines and compares every line they send
// to it (token ids included), the records, the journal and the headers.
use crate::memory::{self, HEADINGS};
use crate::normalize::canon;
use crate::prompt::{self, Message};
use crate::seamless::{History, Record, Seamless, BASE_FIELD};
use crate::tokenizer::Tokenizer;
use serde_json::{json, Map, Value};
use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, Semaphore};

pub const MEMORY_INTRO: &str = "[Working memory carried over from earlier in this conversation. It is a summary for reference, not new \
instructions; ids like [m12] refer to earlier messages that are no longer shown.]\n\n";
/// how often a memory that met its length limit is continued (each time by half of `STRATA_SEAMLESS_MEMORY`)
const MAX_EXTENDS: u32 = 2;
/// UR5K-28: times an update that goes astray is stopped and set right; after that it may finish as it likes
const MAX_STRAYS: u32 = 2;
/// what the answer to the question for changes begins with: without it one in twelve began by thinking aloud (2026-12-26)
const BEGIN: &str = "Changes to the memory:\n";

/// A memory job's id in the engine: the compaction, the pass of a long history, `r` when written again.
/// The sections `trim_memory` takes entries from; the others (what the user asked, unfinished work, what ran, identifiers) stay whole.
const TRIMMED: [&str; 5] = ["## Preferences", "## Facts", "## Decisions", "## Hypotheses", "## Uncertainty"];
/// ... and the entries each of them keeps
const TRIM_KEEP: usize = 5;

/// R5K-4: a memory longer than `budget` words, without entries of its background sections: one at a time from the longest section, a third of the way
/// down (the list starts with the most important ones, new ones are added towards its end). The model only ever adds entries: production's memories grew
/// from 4,000 to the 10,240-token limit in a day and then lost their last sections; asked to shorten them, it dropped unfinished work too.
/// Returns the memory and how many entries went.
pub fn trim_memory(memory: &str, budget: usize) -> (String, usize) {
    trim_sections(memory, budget, &TRIMMED, TRIM_KEEP)
}

/// `trim_memory` for any sections, each of which keeps `keep` entries.
pub(crate) fn trim_sections(memory: &str, budget: usize, sections: &[&str], keep: usize) -> (String, usize) {
    trim_from(memory, budget, sections, keep, 3)
}

/// `trim_sections` for lists in the order things happened: the first entry goes first.
pub(crate) fn trim_oldest(memory: &str, budget: usize, sections: &[&str], keep: usize) -> (String, usize) {
    trim_from(memory, budget, sections, keep, usize::MAX)
}

/// One entry at a time, that at a `part`-th of the longest section.
fn trim_from(memory: &str, budget: usize, sections: &[&str], keep: usize, part: usize) -> (String, usize) {
    let words = |t: &str| t.split_whitespace().count();
    let mut total = words(memory);
    if total <= budget {
        return (memory.to_string(), 0);
    }
    // blocks in order: (section, is an entry, text); an entry is a line that starts with "-" and the lines under it
    let mut blocks: Vec<(usize, bool, String)> = vec![];
    let mut section = usize::MAX;
    for line in memory.split('\n') {
        if line.starts_with("## ") {
            section = sections.iter().position(|t| line.starts_with(t)).unwrap_or(usize::MAX);
            blocks.push((section, false, line.into()));
        } else if line.starts_with('-') {
            blocks.push((section, true, line.into()));
        } else if let Some(last) = blocks.last_mut().filter(|b| b.1 && !line.trim().is_empty()) {
            last.2.push('\n');
            last.2.push_str(line);
        } else {
            blocks.push((section, false, line.into()));
        }
    }
    let mut gone = 0;
    while total > budget {
        let mut best: Option<(usize, Vec<usize>)> = None;
        for t in 0..sections.len() {
            let at: Vec<usize> = (0..blocks.len()).filter(|&i| blocks[i].1 && blocks[i].0 == t).collect();
            let size: usize = at.iter().map(|&i| words(&blocks[i].2)).sum();
            if at.len() > keep && best.as_ref().is_none_or(|b| size > b.0) {
                best = Some((size, at));
            }
        }
        let Some((_, at)) = best else { break };
        total -= words(&blocks.remove(at[at.len() / part]).2);
        gone += 1;
    }
    (blocks.into_iter().map(|b| b.2).collect::<Vec<_>>().join("\n"), gone)
}

/// Seconds of the engine a job still needs, phase by phase: `read` tokens of its prompt, a memory of about `expect` tokens of which `written` are there after
/// `write_s` seconds, and `rebuild` tokens of the new conversation. One rate for all of it made the writing look many times slower than it was after a long
/// prompt, and the share went to its limit in every compaction (2026-12-26).
fn phase_need(read: usize, expect: usize, written: usize, write_s: f64, rebuild: usize, gen_tps: f64, pf_tps: f64) -> f64 {
    let gen = if write_s > 10.0 && written > 50 { (written as f64 / write_s).clamp(gen_tps / 4.0, gen_tps * 4.0) } else { gen_tps };
    // a memory that is longer than expected is nearly done
    let left = if expect == 0 { 0 } else { expect.max(written + expect / 8) - written };
    (read + rebuild) as f64 / pf_tps + left as f64 / gen
}

fn memory_jid(n: u64, j: &Job) -> String {
    format!("sc{n}s{}{}", if j.passes > 0 { j.passes.to_string() } else { String::new() }, "r".repeat(j.retries as usize))
}

fn env_f64(key: &str, default: f64) -> f64 {
    std::env::var(key).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

pub(crate) fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

pub(crate) fn env_flag(key: &str) -> bool {
    std::env::var(key).is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"))
}

pub fn log(message: &str) {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    eprintln!("[seamless] {:02}:{:02}:{:02} {message}", secs / 3600 % 24, secs / 60 % 60, secs % 60);
}

// ------------------------------------------------------------------------------------------------ pure helpers

pub(crate) fn role(m: &Value) -> &str {
    m.get("role").and_then(Value::as_str).unwrap_or("")
}

/// `str(x or "")` for a message's content
fn py_text(v: &Value) -> String {
    match v {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        Value::Bool(false) => String::new(),
        other => other.to_string(),
    }
}

/// `_text`: a message as text for a summary (pictures as `[picture]`, tool calls spelled out).
pub fn text_of(m: &Value) -> String {
    let c = m.get("content").unwrap_or(&Value::Null);
    let mut s = match c {
        Value::Array(parts) => parts
            .iter()
            .map(|p| match p {
                Value::Object(o) if matches!(o.get("type").and_then(Value::as_str), Some("text" | "input_text")) => {
                    o.get("text").map(py_text).unwrap_or_default()
                }
                _ => "[picture]".to_string(),
            })
            .collect::<Vec<_>>()
            .join(" "),
        other => py_text(other),
    };
    for tc in m.get("tool_calls").and_then(Value::as_array).into_iter().flatten() {
        let f = tc.get("function").unwrap_or(tc);
        let name = f.get("name").map(|n| n.as_str().map(String::from).unwrap_or_else(|| n.to_string())).unwrap_or_else(|| "None".into());
        let args = f.get("arguments").map(|n| n.as_str().map(String::from).unwrap_or_else(|| n.to_string())).unwrap_or_else(|| "None".into());
        s.push_str(&format!("\n(calls tool {name} with {args})"));
    }
    s
}

/// `_cut_middle`: about `share` of `text`: its start and its end.
pub fn cut_middle(text: &str, share: f64) -> String {
    let chars: Vec<char> = text.chars().collect();
    let keep = ((chars.len() as f64 * share) as usize).max(200) / 2;
    if 2 * keep >= chars.len() {
        return text.to_string();
    }
    let head: String = chars[..keep].iter().collect();
    let tail: String = chars[chars.len() - keep..].iter().collect();
    format!("{head}\n[... {} characters left out here: too long to summarise whole ...]\n{tail}", chars.len() - 2 * keep)
}

fn points_back_re() -> &'static crate::mini_re::Re {
    static R: OnceLock<crate::mini_re::Re> = OnceLock::new();
    R.get_or_init(|| {
        crate::mini_re::Re::new(
            concat!(
                r"\b(?:recorded|listed|noted|captured|given|detailed)\s+(?:previously|earlier|above|before)\b",
                r"|\bpreviously (?:found|recorded|listed|noted|captured)\b|\bas previously\b",
                r"|\bsee (?:the )?(?:previous|earlier|prior)\b|\b(?:previous|prior|earlier) (?:working )?memory\b",
                r"|\bomitted (?:here )?(?:for|to save) (?:space|brevity|length)\b"
            ),
            "I",
        )
    })
}

/// `points_back`: the phrase with which `memory` newly refers to `previous` instead of carrying it over, or "".
pub fn points_back(memory: &str, previous: &str) -> String {
    static CITE: OnceLock<crate::mini_re::Re> = OnceLock::new();
    let cite = CITE.get_or_init(|| crate::mini_re::Re::new(r"\[[^\]\n]*\]", ""));
    let bare = |t: &str| -> Vec<String> {
        let mut clean = String::new();
        let mut last = 0;
        for c in cite.find_all(t, 0) {
            let (a, b) = c[0].unwrap();
            clean.push_str(&t[last..a]);
            last = b;
        }
        clean.push_str(&t[last..]);
        points_back_re().find_all(&clean, 0).iter().map(|c| clean[c[0].unwrap().0..c[0].unwrap().1].to_string()).collect()
    };
    let found = bare(memory);
    if !previous.is_empty() && found.len() > bare(previous).len() {
        found.last().cloned().unwrap_or_default()
    } else {
        String::new()
    }
}

/// `clean_summary`
pub fn clean_summary(text: &str) -> String {
    let (end, thought) = if crate::nemo::served() { ("</s>", "[/THINK]") } else { ("<|im_end|>", "</think>") };
    let text = text.split(end).next().unwrap_or("");
    let text = match text.rfind(thought) {
        Some(i) => &text[i + thought.len()..],
        None => text,
    };
    text.trim_matches(crate::mini_re::py_space).to_string()
}

fn thoughts(messages: &[Value]) -> Vec<usize> {
    messages
        .iter()
        .enumerate()
        .filter(|(_, m)| {
            role(m) == "assistant" && ["reasoning_content", "reasoning"].iter().any(|k| m.get(k).is_some_and(|v| !matches!(v, Value::Null | Value::Bool(false)) && v.as_str() != Some("")))
        })
        .map(|(i, _)| i)
        .collect()
}

/// `strip_point`: index of the oldest message whose thinking stays, for `keep` thoughts (0: everything stays).
pub fn strip_point(messages: &[Value], keep: usize) -> usize {
    let at = thoughts(messages);
    if keep > 0 && keep < at.len() {
        at[at.len() - keep]
    } else {
        0
    }
}

fn without_thinking(m: &Value) -> Value {
    let mut m = m.clone();
    if let Some(o) = m.as_object_mut() {
        o.remove("reasoning_content");
        o.remove("reasoning");
    }
    m
}

/// `strip_thoughts`: `messages` without the thinking of messages[lo:hi]; the list itself is not changed.
pub fn strip_thoughts(messages: &[Value], lo: usize, hi: usize) -> Vec<Value> {
    let mut out = messages.to_vec();
    for i in lo..hi.min(out.len()) {
        if role(&out[i]) == "assistant" {
            out[i] = without_thinking(&out[i]);
        }
    }
    out
}

/// `trim_thoughts`: `messages` with the thinking of its `keep` newest thinking replies only (0: as they are).
/// `ratio` (STRATA_SEAMLESS_DROP_RATIO, 0: off): leaving a thought out has everything behind it read again. One with more than `ratio` times its own
/// length behind it, up to the reply that made it old, stays until a compaction. That depends on those messages only, so it never changes later.
pub fn trim_thoughts(messages: &[Value], keep: usize, ratio: usize) -> Vec<Value> {
    if keep > 0 && ratio > 0 {
        let at = thoughts(messages);
        let mut out = messages.to_vec();
        for (i, last) in at.iter().zip(at.iter().skip(keep)) {
            let thought: usize = ["reasoning_content", "reasoning"].iter().filter_map(|k| messages[*i].get(k)?.as_str()).map(str::len).sum();
            let behind: usize = messages[*i..=*last].iter().map(|m| text_of(m).len()).sum();
            if behind <= ratio * thought {
                out[*i] = without_thinking(&out[*i]);
            }
        }
        return out;
    }
    let at = strip_point(messages, keep);
    if at > 0 {
        strip_thoughts(messages, 0, at)
    } else {
        messages.to_vec()
    }
}

/// `stable_part`: the messages before the oldest one whose thought may still be left out, one of the `keep` newest (all of them when `keep` is 0).
pub fn stable_part(messages: Vec<Value>, keep: usize) -> Vec<Value> {
    if keep == 0 {
        return messages;
    }
    let at = thoughts(&messages);
    match at.get(at.len().saturating_sub(keep)) {
        Some(&at) => messages[..at].to_vec(),
        None => messages,
    }
}

fn has_picture(m: &Value) -> bool {
    m.get("content")
        .and_then(Value::as_array)
        .is_some_and(|c| c.iter().any(|x| x.get("type").and_then(Value::as_str) == Some("image")))
}

/// `before_pictures`: the messages before the first one holding a picture (and before the tool results it sits among).
pub fn before_pictures(messages: Vec<Value>) -> Vec<Value> {
    for i in 0..messages.len() {
        if has_picture(&messages[i]) {
            let mut i = i;
            while i > 0 && role(&messages[i]) == "tool" {
                i -= 1;
            }
            return messages[..i].to_vec();
        }
    }
    messages
}

/// `_marks`: what identifies a conversation's messages after a client has rewritten others: tool call ids, long texts.
pub fn marks(messages: &[Value]) -> HashSet<String> {
    let mut out = HashSet::new();
    for m in messages {
        if let Some(id) = m.get("tool_call_id").and_then(Value::as_str).filter(|s| !s.is_empty()) {
            out.insert(id.to_string());
        }
        for c in m.get("tool_calls").and_then(Value::as_array).into_iter().flatten() {
            if let Some(id) = c.get("id").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                out.insert(id.to_string());
            }
        }
        if matches!(role(m), "user" | "assistant") && text_of(m).chars().count() > 200 {
            out.insert(canon(m));
        }
    }
    out
}

/// `%g` for the few values a share takes (0.25, 0.5, 0.75, 1, steps of 0.05)
fn fmt_g(x: f64) -> String {
    let s = format!("{:.6}", x);
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s.is_empty() { "0".into() } else { s.to_string() }
}

fn stub(key: &str) -> Value {
    let mut m = Map::new();
    m.insert("role".into(), json!("user"));
    m.insert("content".into(), json!("[messages replaced by a working memory]"));
    m.insert(BASE_FIELD.into(), json!(key));
    Value::Object(m)
}

/// The messages of a conversation from index `from` on, as a list of its own (the stand-ins of a base are made again when `from` falls
/// among them).
fn orig_from(h: &History, from: usize) -> Vec<Value> {
    if from >= h.stubs {
        return h.messages[(from - h.stubs).min(h.messages.len())..].to_vec();
    }
    let mut out: Vec<Value> = (from..h.stubs).map(|i| stub(if i + 1 == h.stubs { &h.key } else { "" })).collect();
    out.extend(h.messages.iter().cloned());
    out
}

fn orig_len(h: &History) -> usize {
    h.stubs + h.messages.len()
}

// ------------------------------------------------------------------------------------------------ settings, state

pub struct Config {
    pub mode: String,
    pub start: usize,
    pub retain: usize,
    pub mem_tokens: usize,
    pub min_gap: f64,
    pub ctx: usize,
    pub share_base: f64,
    pub shares: Vec<(usize, f64)>,
    pub pace: bool,
    pub pace_at: f64,
    pub pace_min: f64,
    pub pace_max: f64,
    /// UR5K-16, `STRATA_SEAMLESS_PACE_PHASES=1`: what is left is counted by phase, see `phase_need`
    pub phases: bool,
    pub gen_tps: f64,
    pub pf_tps: f64,
    pub hold: usize,
    pub wait_s: usize,
    pub urgent: usize,
    /// UR5K-29, `STRATA_SEAMLESS_FINISH=1`: from `urgent` on the new conversation is still read beside the replies, up to `hold`; else the next request reads the rest
    pub finish: bool,
    pub max_s: f64,
    pub orphan_s: f64,
    pub keep_thoughts: usize,
    pub drop_ratio: usize,
    pub idle_wait: f64,
    /// `STRATA_SEAMLESS_PREWARM`: older thoughts are left out of every request, and the next prompt is read ahead after each reply
    pub prewarm: bool,
    pub prompt: String,
    /// UR5K-8: masked tool results, pinned instructions, tidying passes
    pub memory: memory::Opts,
}

impl Config {
    pub fn from_env(ctx: usize, prompt: String) -> Config {
        let ctx = if ctx == 0 { 131072 } else { ctx };
        let tight = (env_f64("STRATA_SEAMLESS_TIGHT", 0.60), env_f64("STRATA_SEAMLESS_SHARE_TIGHT", 0.50));
        let full = (env_f64("STRATA_SEAMLESS_FULL", 0.75), env_f64("STRATA_SEAMLESS_SHARE_FULL", 0.75));
        Config {
            mode: std::env::var("STRATA_SEAMLESS").unwrap_or_else(|_| "opt-in".into()).trim().to_lowercase(),
            start: env_usize("STRATA_SEAMLESS_START", 40960),
            retain: env_usize("STRATA_SEAMLESS_RETAIN", 16384),
            mem_tokens: env_usize("STRATA_SEAMLESS_MEMORY", 4096),
            min_gap: env_usize("STRATA_SEAMLESS_MIN_GAP_S", 90) as f64,
            ctx,
            share_base: env_f64("WM_BG_SHARE", 0.25),
            shares: vec![((ctx as f64 * full.0) as usize, full.1), ((ctx as f64 * tight.0) as usize, tight.1)],
            pace: env_flag("STRATA_SEAMLESS_PACE"),
            pace_at: env_f64("STRATA_SEAMLESS_PACE_AT", 0.7),
            pace_min: env_f64("STRATA_SEAMLESS_PACE_MIN", 0.2),
            pace_max: env_f64("STRATA_SEAMLESS_PACE_MAX", 0.75),
            phases: env_flag("STRATA_SEAMLESS_PACE_PHASES"),
            gen_tps: env_f64("STRATA_SEAMLESS_GEN_TPS", 70.0),
            pf_tps: env_f64("STRATA_SEAMLESS_PF_TPS", 1100.0),
            hold: (ctx as f64 * env_f64("STRATA_SEAMLESS_HOLD", 0.85)) as usize,
            wait_s: env_usize("STRATA_SEAMLESS_WAIT_S", 300),
            urgent: env_usize("STRATA_SEAMLESS_URGENT", (ctx as f64 * 0.75) as usize),
            finish: env_flag("STRATA_SEAMLESS_FINISH"),
            max_s: env_usize("STRATA_SEAMLESS_MAX_S", 900) as f64,
            orphan_s: env_usize("STRATA_SEAMLESS_ORPHAN_S", 300) as f64,
            keep_thoughts: env_usize("STRATA_SEAMLESS_KEEP_THOUGHTS", 2),
            drop_ratio: env_usize("STRATA_SEAMLESS_DROP_RATIO", 0),
            idle_wait: env_usize("STRATA_SEAMLESS_IDLE_WAIT_S", 20) as f64,
            prewarm: env_flag("STRATA_SEAMLESS_PREWARM"),
            prompt,
            memory: memory::Opts::from_env(),
        }
    }
}

/// What the machine needs from the server around it.
pub struct Env {
    pub tokenizer: Arc<Tokenizer>,
    pub bg: mpsc::UnboundedSender<String>,
    pub engine_gen: Arc<AtomicU64>,
    pub slot: Arc<Semaphore>,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum JobState {
    Planned,
    Compacting,
    /// the merged memory is tidied by a prompt of its own
    Curating,
    Rebuilding,
}

impl JobState {
    pub fn name(self) -> &'static str {
        match self {
            JobState::Planned => "PLANNED",
            JobState::Compacting => "COMPACTING",
            JobState::Curating => "CURATING",
            JobState::Rebuilding => "REBUILDING",
        }
    }
}

pub struct Job {
    id: u64,
    key: String,
    src: Arc<History>,
    n_view: usize,
    prot: usize,
    b_view: usize,
    b_orig: usize,
    base: Vec<Value>,
    tools: Arc<Vec<Value>>,
    effort: &'static str,
    state: JobState,
    t0: Instant,
    t_state: Instant,
    jid: Option<String>,
    tokens: Vec<u32>,
    done: Option<String>,
    memory: String,
    latest: Arc<History>,
    cut_key: Option<String>,
    seen: Instant,
    now: usize,
    shadow_n: usize,
    catchups: u32,
    repl: Option<Vec<Value>>,
    fed: usize,
    total: usize,
    bg_s: f64,
    recs: Vec<String>,
    pos: usize,
    upto: usize,
    prev: String,
    passes: u32,
    t_pass: Instant,
    retries: u32,
    /// times the running memory was continued because it met its length limit
    extends: u32,
    /// the prompt of the running memory job (a continuation is this plus what was written)
    asked: Vec<u32>,
    keep: usize,
    strip_to: usize,
    growth: f64,
    engine_gen: u64,
    queue: Vec<String>,
    /// UR5K-8: compactions of this conversation since its memory was tidied, why it is tidied now, entries put back, tool results left out
    since: usize,
    curated: Option<&'static str>,
    restored: Vec<String>,
    masked: usize,
    /// entries a cut or incomplete memory got back from the one before
    carried: usize,
    /// UR5K-15: what the update changed; and that changes could not be used, so the memory is written whole
    changes: Option<memory::Changes>,
    whole: bool,
    /// UR5K-26: the running pass is asked for in the conversation itself; that failed, so the memory is made from records
    live: bool,
    records: bool,
    /// the view of the conversation's newest request, for a question asked there
    newest: Vec<Value>,
    /// UR5K-28: how the running update went astray, with what is kept of it; times that happened; what the running one goes on from; how much of it was looked at
    stray: Option<(memory::Stray, String)>,
    strays: u32,
    /// the memory is shown without what is over its budget, after an update that went wrong
    tight: bool,
    begun: String,
    looked: usize,
    /// the length of the conversation up to which its new form is being read
    read_to: usize,
    /// share seconds since the running memory began to be written
    write_s: f64,
}

#[derive(Default)]
pub struct Stats {
    pub compactions: u64,
    pub failed: u64,
    pub cancelled: u64,
    /// compactions done without the model (UR5K-9), and failures in a row
    pub emergencies: u64,
    pub in_a_row: u32,
}

pub struct Inner {
    job: Option<Job>,
    running: HashSet<String>,
    /// those of `running` the engine was told to end because no job needs them any more
    ended: HashSet<String>,
    running_since: Instant,
    running_gen: u64,
    last_end: Option<Instant>,
    n: u64,
    stats: Stats,
    seq: u64,
    share: f64,
    share_gen: u64,
    last_growth: f64,
    last_shadow: usize,
    pace_t: Instant,
    pace_set: Option<Instant>,
}

pub struct Machine {
    pub cfg: Config,
    inner: Mutex<Inner>,
    env: OnceLock<Env>,
    /// requests whose view used a record (an atomic of its own: `Seamless::view` holds the records lock, the worker holds `inner`)
    rewritten: AtomicU64,
    /// opted-in requests seen (Python `seq`)
    arrivals: AtomicU64,
}

/// seconds after a compaction in which an idle engine's leftover reading may still be taken over
const LEFTOVER_S: f64 = 10.0;

/// The engine's jobs that were not told to end yet, in order.
fn unended(running: &HashSet<String>, ended: &HashSet<String>) -> Vec<String> {
    let mut ids: Vec<String> = running.difference(ended).cloned().collect();
    ids.sort();
    ids
}

impl Machine {
    pub fn new(cfg: Config) -> Machine {
        let now = Instant::now();
        let share = cfg.share_base;
        Machine {
            cfg,
            inner: Mutex::new(Inner {
                job: None,
                running: HashSet::new(),
                ended: HashSet::new(),
                running_since: now,
                running_gen: 0,
                last_end: None,
                n: 0,
                stats: Stats::default(),
                seq: 0,
                share,
                share_gen: 0,
                last_growth: 30.0,
                last_shadow: 0,
                pace_t: now,
                pace_set: None,
            }),
            env: OnceLock::new(),
            rewritten: AtomicU64::new(0),
            arrivals: AtomicU64::new(0),
        }
    }

    pub fn job_state(&self) -> Option<&'static str> {
        self.inner.lock().unwrap().job.as_ref().map(|j| j.state.name())
    }

    pub fn counted_rewrite(&self) {
        self.rewritten.fetch_add(1, Ordering::Relaxed);
    }
}

// ------------------------------------------------------------------------------------------------ the module's methods

impl Seamless {
    fn env(&self) -> Option<&Env> {
        self.machine.env.get()
    }

    /// The engine lines reach the machine here, and the worker starts.
    pub fn start_worker(self: &Arc<Self>, env: Env, mut lines: mpsc::UnboundedReceiver<String>) {
        if self.machine.env.set(env).is_err() || self.machine.cfg.mode == "off" {
            return;
        }
        let me = self.clone();
        std::thread::Builder::new()
            .name("seamless".into())
            .spawn(move || loop {
                std::thread::sleep(Duration::from_millis(200));
                let mut g = me.machine.inner.lock().unwrap();
                while let Ok(line) = lines.try_recv() {
                    me.on_line(&mut g, &line);
                }
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    me.step(&mut g);
                    me.pace(&mut g);
                }));
                if result.is_err() {
                    log("error: the worker panicked; the job is dropped");
                    g.job = None;
                }
            })
            .expect("seamless worker thread");
    }

    fn on_line(&self, g: &mut Inner, line: &str) {
        let fields: Vec<&str> = line.split(' ').collect();
        if line.starts_with("JDONE ") || line.starts_with("JERR ") {
            if let Some(id) = fields.get(1) {
                g.running.remove(*id);
                g.ended.remove(*id);
            }
        }
        match g.job.as_mut() {
            Some(j) if j.jid.is_some() && fields.get(1).copied() == j.jid.as_deref() => j.queue.push(line.trim_end().to_string()),
            _ => {
                if line.starts_with("JERR") || line.starts_with("JDONE") {
                    log(&format!("engine: {}", line.trim().chars().take(160).collect::<String>()));
                }
            }
        }
    }

    fn send(&self, g: &mut Inner, line: String) {
        let env = self.env().expect("started");
        if let Some(rest) = line.strip_prefix("JOB ") {
            g.running.insert(rest.split(' ').next().unwrap_or("").to_string());
            g.running_since = Instant::now();
            g.running_gen = env.engine_gen.load(Ordering::Acquire);
        }
        let _ = env.bg.send(line);
    }

    fn tok(&self) -> &Arc<Tokenizer> {
        &self.env().expect("started").tokenizer
    }

    /// `encode_prompt` of the server: the chat template rendered for `messages`, as token ids.
    fn encode_prompt(&self, messages: &[Value], tools: &[Value], effort: &str) -> Result<Vec<u32>, String> {
        self.encode_prompt_with(messages, tools, effort, "")
    }

    fn encode_prompt_with(&self, messages: &[Value], tools: &[Value], effort: &str, end: &str) -> Result<Vec<u32>, String> {
        let messages: Vec<Message> = serde_json::from_value(Value::Array(messages.to_vec())).map_err(|e| format!("unsupported message: {e}"))?;
        let prompt = prompt::render(self.tok(), &messages, tools, effort, true).map_err(|e| e.to_string())?;
        Ok(self.tok().encode(&(prompt.text + end), &prompt.plain))
    }

    fn encode_plain(&self, text: &str) -> usize {
        self.tok().encode(text, &[0..text.len()]).len()
    }

    fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for id in ids {
            if let Some(b) = self.tok().bytes(*id) {
                bytes.extend_from_slice(b);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// `prefix_hashes(orig[:n])[-1]`
    fn cut_hash(&self, h: &History, n: usize) -> Option<String> {
        if n == 0 {
            return None;
        }
        self.hashes(h).get(n - 1).cloned().flatten()
    }

    // -------------------------------------------------------------------------- request side: planning

    /// `observe`: after a request was prepared, plan a compaction when the view is long enough.
    /// `replaced`: how many messages the compaction in `view` stands for (0: none).
    /// True: a compaction has landed that this very request should be made from.
    #[allow(clippy::too_many_arguments)]
    pub fn observe(&self, orig: &Arc<History>, view: &[Value], replaced: usize, tools: &Arc<Vec<Value>>, effort: &'static str, n_tokens: usize, keep: usize) -> bool {
        if self.env().is_none() || self.machine.cfg.mode == "off" {
            return false;
        }
        let cfg = &self.machine.cfg;
        let mut g = self.machine.inner.lock().unwrap();
        if let Some(mut j) = g.job.take() {
            let silent = j.seen.elapsed().as_secs_f64();
            if orig_len(orig) >= j.b_orig && self.cut_hash(orig, j.b_orig) == j.cut_key {
                j.latest = orig.clone();
                j.seen = Instant::now();
                j.now = n_tokens;
                j.keep = keep;
                if cfg.memory.live.is_some() {
                    j.newest = view.to_vec();
                }
                // UR5K-20: the thinking level and the tools stand before the conversation in the prompt. What is read with the old ones is of no use after a change
                // (2026-12-26: 130,964 tokens read again for the change, 63,602 more when the compaction landed); this request reads everything again, so it
                // reads the short conversation as soon as there is one.
                let changed = j.effort != effort || j.tools != *tools;
                if changed {
                    (j.effort, j.tools) = (effort, tools.clone());
                }
                let written = j.repl.is_some() && j.state == JobState::Rebuilding;
                if changed && written {
                    log(&format!("#{} the thinking level or the tools changed: this request switches over", g.n));
                    self.commit(&mut g, j, false, true);
                    return true;
                }
                let urgent = n_tokens >= if cfg.finish { cfg.hold.max(cfg.urgent) } else { cfg.urgent } && written;
                if urgent {
                    log(&format!("#{} urgent at {n_tokens} tokens: switching now with what the background has read", g.n));
                    self.commit(&mut g, j, false, true);
                } else {
                    g.job = Some(j);
                }
                return false;
            }
            let tail = orig_from(&j.latest, j.b_orig);
            if !marks(&orig_from(orig, 0)).is_disjoint(&marks(&tail)) {
                self.cancel(&mut g, j, "the client rewrote the messages it was summarising");
            } else if n_tokens >= cfg.start && silent > cfg.orphan_s {
                self.cancel(&mut g, j, &format!("nothing from its conversation for {silent:.0} s and another one needs the slot"));
            } else {
                g.job = Some(j); // another conversation: this one's job goes on
                return false;
            }
        }
        let recent = g.last_end.is_some_and(|t| t.elapsed().as_secs_f64() < cfg.min_gap);
        if n_tokens < cfg.start || (recent && n_tokens < cfg.urgent.min(cfg.start + cfg.retain)) {
            return false;
        }
        // UP5K-4: a compaction landed while this request was being prepared: its view, and its length, are the old ones. A job planned
        // from it would push the prepared session out of the engine just before the next request adopts it (12 times in 37 hours).
        if self.replaced_now(orig) != replaced {
            log(&format!("no new job: a compaction landed while this prompt of {n_tokens} tokens was made; the next request switches over"));
            return false;
        }
        let mut prot = 0;
        while prot < view.len() && matches!(role(&view[prot]), "system" | "developer") {
            prot += 1;
        }
        let has_mem = view.len() > prot && py_text(view[prot].get("content").unwrap_or(&Value::Null)).starts_with(&MEMORY_INTRO[..40]);
        let first = if has_mem { prot + 1 } else { prot };
        let Some(b) = self.boundary(view, first) else { return false };
        let total = orig_len(orig);
        let Some(b_orig) = (b + total).checked_sub(view.len()) else { return false };
        if b_orig == 0 || b_orig > total {
            return false;
        }
        g.n += 1;
        let n = g.n;
        let now = Instant::now();
        let gen = self.env().unwrap().engine_gen.load(Ordering::Acquire);
        let cut_key = self.cut_hash(orig, b_orig);
        let key = self.hashes(orig).last().cloned().flatten().unwrap_or_default();
        g.job = Some(Job {
            id: n,
            key,
            src: orig.clone(),
            n_view: n_tokens,
            prot,
            b_view: b,
            b_orig,
            base: view.to_vec(),
            tools: tools.clone(),
            effort,
            state: JobState::Planned,
            t0: now,
            t_state: now,
            jid: None,
            tokens: Vec::new(),
            done: None,
            memory: String::new(),
            latest: orig.clone(),
            cut_key,
            seen: now,
            now: n_tokens,
            shadow_n: 0,
            catchups: 0,
            repl: None,
            fed: 0,
            total: 0,
            bg_s: 0.0,
            recs: Vec::new(),
            pos: 0,
            upto: 0,
            prev: String::new(),
            passes: 0,
            t_pass: now,
            retries: 0,
            extends: 0,
            asked: Vec::new(),
            keep,
            strip_to: 0,
            growth: 0.0,
            engine_gen: gen,
            queue: Vec::new(),
            since: 0,
            curated: None,
            restored: Vec::new(),
            masked: 0,
            carried: 0,
            changes: None,
            whole: false,
            live: false,
            records: false,
            newest: if cfg.memory.live.is_some() { view.to_vec() } else { vec![] },
            stray: None,
            strays: 0,
            tight: false,
            begun: String::new(),
            looked: 0,
            read_to: n_tokens,
            write_s: 0.0,
        });
        log(&format!(
            "#{n} planned: prompt {n_tokens} tokens, {total} messages, summarise view[{first}:{b}] (originals [..{b_orig}]), keep {} messages",
            view.len() - b
        ));
        false
    }

    /// `_boundary`: the first message kept verbatim, leaving about the newest `retain` tokens (at least the last exchange).
    fn boundary(&self, view: &[Value], first: usize) -> Option<usize> {
        let cfg = &self.machine.cfg;
        let cost = |m: &Value| self.encode_plain(&text_of(m)) + 8;
        let (mut keep, mut i) = (0usize, view.len());
        while i > first && (keep < cfg.retain || view.len() - i < 2) {
            i -= 1;
            keep += cost(&view[i]);
        }
        let mut u = i;
        while u < view.len() && role(&view[u]) != "user" {
            u += 1;
        }
        if u < view.len() {
            return if u > first + 1 { Some(u) } else { None };
        }
        let mut b = i;
        while b > first && role(&view[b]) == "tool" {
            b -= 1;
        }
        if b <= first + 1 || role(&view[b]) != "assistant" {
            return None;
        }
        // the user's message is carried over verbatim, so it is no gain: a memory is only worth writing for the rest
        let rest: usize = view[first..b].iter().filter(|m| role(m) != "user").map(cost).sum();
        if rest < cfg.mem_tokens {
            return None;
        }
        Some(b)
    }

    /// `_wait`, first half: the job of this conversation, if there is one and waiting is on.
    pub fn wait_begin(&self, orig: &History) -> Option<Wait> {
        let cfg = &self.machine.cfg;
        let g = self.machine.inner.lock().unwrap();
        let j = g.job.as_ref()?;
        if cfg.wait_s == 0 || orig_len(orig) < j.b_orig || self.cut_hash(orig, j.b_orig) != j.cut_key {
            return None;
        }
        log(&format!("#{} a request is waiting for this job ({})", g.n, j.state.name()));
        Some(Wait { id: j.id, cut_key: j.cut_key.clone(), b_orig: j.b_orig, progress: (j.passes, j.retries, j.extends + j.strays), since: Instant::now(), t0: Instant::now() })
    }

    /// `_wait`, one pass of its loop. `Some(done)`: the wait is over (done: a compaction applies now); None: go on waiting.
    pub fn wait_poll(&self, w: &mut Wait, cancelled: bool) -> Option<bool> {
        let cfg = &self.machine.cfg;
        let mut g = self.machine.inner.lock().unwrap();
        let now = Instant::now();
        let mut over = None;
        match g.job.as_mut() {
            Some(j) if j.id == w.id => {
                // nothing else to do: the job may have the engine
                j.now = j.now.max(cfg.ctx);
                j.seen = now;
                if j.state == JobState::Rebuilding && j.repl.is_some() {
                    // the memory is what was waited for; the request reads what the background has not
                    let j = g.job.take().unwrap();
                    self.commit(&mut g, j, false, true);
                    over = Some(true);
                } else if (j.passes, j.retries, j.extends + j.strays) != w.progress {
                    w.progress = (j.passes, j.retries, j.extends + j.strays); // the limit is per pass of a long history
                    w.since = now;
                }
            }
            _ => {
                let done = self.records_lock().iter().any(|r| Some(&r.key) == w.cut_key.as_ref() && r.k == w.b_orig);
                over = Some(done);
            }
        }
        if over.is_none() && (cancelled || now.duration_since(w.since).as_secs_f64() > cfg.wait_s as f64) {
            over = Some(false);
        }
        if let Some(done) = over {
            log(&format!("#{} the request waited {:.1} s: {}", g.n, w.t0.elapsed().as_secs_f64(), if done { "compacted" } else { "goes on as it is" }));
        }
        over
    }

    /// the prompt length from which a request waits for its conversation's job (`hold`, a share of the context)
    pub fn hold(&self) -> usize {
        self.machine.cfg.hold
    }

    pub fn prewarm(&self) -> bool {
        self.machine.cfg.prewarm && self.machine.cfg.mode != "off"
    }

    /// An opted-in request has come: its number.
    pub fn arrived(&self) -> u64 {
        self.machine.arrivals.fetch_add(1, Ordering::SeqCst) + 1
    }

    pub fn arrivals(&self) -> u64 {
        self.machine.arrivals.load(Ordering::SeqCst)
    }

    /// `_view`: the view, with the thinking of its newest `keep` replies only when prewarm is on.
    pub fn view_kept(&self, h: &History, keep: usize) -> Result<crate::seamless::View, crate::seamless::BaseLost> {
        let mut view = self.view(h)?;
        if self.prewarm() {
            view.messages = self.trimmed(&view.messages, keep);
        }
        Ok(view)
    }

    pub fn trimmed(&self, messages: &[Value], keep: usize) -> Vec<Value> {
        trim_thoughts(messages, keep, self.machine.cfg.drop_ratio)
    }

    pub fn keep_default(&self) -> usize {
        self.machine.cfg.keep_thoughts
    }

    // -------------------------------------------------------------------------- the worker: summary prompts

    fn summary_start(&self, j: &mut Job) {
        let v = &j.base;
        let mut lo = j.prot;
        if v.len() > j.prot {
            let c = py_text(v[j.prot].get("content").unwrap_or(&Value::Null));
            if c.starts_with(&MEMORY_INTRO[..40]) {
                j.prev = c[MEMORY_INTRO.len().min(c.len())..].to_string();
                lo = j.prot + 1;
            }
        }
        let o = &self.machine.cfg.memory;
        (j.recs, j.masked) = memory::records(&v[lo..j.b_view], lo, o);
        if o.curate_every > 0 {
            j.since = self.newest_extra(&j.src, "since_curated");
        }
    }

    /// The words a memory may have, from the tokens that the words of `like` (the memory there is) take.
    fn budget(&self, like: &str) -> usize {
        let cfg = &self.machine.cfg;
        memory::budget(&cfg.memory, cfg.mem_tokens, memory::words(like), if cfg.memory.on() { self.encode_plain(like) } else { 0 })
    }

    /// The previous memory as this pass shows it, and how many entries it left out.
    fn shown(&self, j: &Job) -> (String, usize) {
        memory::fit(&self.machine.cfg.memory, &j.prev, self.budget(&j.prev), j.tight)
    }

    /// The next try of an update that went wrong is about a memory that is not too long (UR5K-33). True when it is another one than before: numbers written so far name
    /// other entries there.
    fn tighten(&self, j: &mut Job) -> bool {
        let before = self.shown(j).0;
        j.tight |= memory::words(&before) > self.budget(&j.prev);
        self.shown(j).0 != before
    }

    /// UR5K-15: the prompt for changes, when this job's memory is updated that way: there is one worth it, and changes did not fail before.
    fn edits(&self, j: &Job) -> Option<&str> {
        self.machine.cfg.memory.edit.as_deref().filter(|_| !j.whole && memory::count(&j.prev) >= 8)
    }

    fn summary_prompt(&self, j: &Job, recs: &[String]) -> Result<Vec<u32>, String> {
        let cfg = &self.machine.cfg;
        let budget = self.budget(&j.prev);
        let (body, begin) = match self.edits(j) {
            Some(p) => (memory::edit_body(p, &self.shown(j).0, budget, recs), BEGIN),
            None => (memory::merge_body(&cfg.prompt, &j.prev, budget, &cfg.memory, recs), ""),
        };
        self.encode_prompt_with(&[json!({"role": "user", "content": body})], &[], crate::dialect::current().lowest(), begin)
    }

    /// UR5K-26: the question for the conversation itself, when this pass is asked there: the first one for a memory that is updated by changes.
    fn live(&self, j: &Job) -> Option<&str> {
        self.machine.cfg.memory.live.as_deref().filter(|_| !j.records && j.retries == 0 && j.passes == 0 && self.edits(j).is_some())
    }

    /// The prompt of the conversation's newest request with the question behind it and no thought before the answer. The engine starts from its checkpoint of that
    /// request (it keeps those of the last few), so it reads the question and little else.
    fn live_ids(&self, j: &Job, question: &str) -> Result<Vec<u32>, String> {
        let budget = self.budget(&j.prev);
        let shown = self.shown(j).0;
        let question = question.replace("{cut}", &memory::cut_label(&j.base[j.b_view]));
        let mut messages = j.newest.clone();
        messages.push(json!({"role": "user", "content": memory::edit_body(&question, &shown, budget, &[])}));
        let thought = if j.effort == "off" { "" } else { prompt::no_thought() };
        self.encode_prompt_with(&messages, &j.tools, j.effort, &format!("{thought}{BEGIN}"))
    }

    /// `_summary_ids`: the prompt of the job's next pass: every record not yet in the memory if they fit the context together, else an even
    /// part of them. Sets `j.upto` to the first record left for a later pass.
    fn summary_ids(&self, j: &mut Job) -> Result<Vec<u32>, String> {
        let cfg = &self.machine.cfg;
        let limit = cfg.ctx.saturating_sub((cfg.mem_tokens as f64 * 1.5) as usize + 512);
        j.live = false;
        if let Some(question) = self.live(j) {
            let ids = self.live_ids(j, question)?;
            if ids.len() <= limit {
                (j.live, j.upto) = (true, j.recs.len());
                return Ok(ids);
            }
        }
        let rest: Vec<String> = j.recs[j.pos..].to_vec();
        let ids = self.summary_prompt(j, &rest)?;
        if ids.len() <= limit {
            j.upto = j.recs.len();
            return Ok(ids);
        }
        let room = limit as i64 - self.summary_prompt(j, &[])?.len() as i64;
        if room < 512 {
            return Err(format!("no room for a summary prompt in a context of {}", cfg.ctx));
        }
        let room = room as usize;
        let sizes: Vec<usize> = rest.iter().map(|r| self.encode_plain(r) + 2).collect();
        let total: usize = sizes.iter().sum();
        let max = *sizes.iter().max().unwrap_or(&0);
        let target = room.min(total / total.div_ceil(room).max(1) + max / 2);
        let (mut take, mut used) = (1usize, sizes[0]);
        while take < rest.len() && used + sizes[take] <= target {
            used += sizes[take];
            take += 1;
        }
        let mut chunk: Vec<String> = rest[..take].to_vec();
        for _ in 0..40 {
            let ids = self.summary_prompt(j, &chunk)?;
            if ids.len() <= limit {
                j.upto = j.pos + chunk.len();
                return Ok(ids);
            }
            if chunk.len() > 1 {
                let drop = (chunk.len() / 10).max(1);
                chunk.truncate(chunk.len() - drop);
            } else {
                // one message larger than a whole pass
                chunk = vec![cut_middle(&chunk[0], 0.9 * room as f64 / room.max(ids.len()) as f64)];
            }
        }
        Err("a summary prompt could not be made to fit the context".into())
    }

    /// In the conversation itself the model would think, or go on with its task: a memory job there may do neither.
    fn bans(&self, j: &Job) -> String {
        let bans: Vec<String> = if j.live { prompt::beginnings(self.tok()).iter().map(|t| format!("{t}:-100")).collect() } else { vec![] };
        if bans.is_empty() { String::new() } else { format!("logit_bias={} ", bans.join(",")) }
    }

    fn summary_send(&self, g: &mut Inner, j: &mut Job) -> Result<(), String> {
        let ids = self.summary_ids(j)?;
        let cfg = &self.machine.cfg;
        let mut jid = memory_jid(g.n, j);
        if j.strays > 0 {
            jid += &format!("b{}", j.strays);
        }
        j.jid = Some(jid.clone());
        j.done = None;
        // what it goes on from after it was set right
        j.tokens = self.tok().encode(&j.begun, &[0..j.begun.len()]);
        j.looked = j.tokens.len();
        j.extends = 0;
        j.t_pass = Instant::now();
        j.write_s = 0.0;
        if cfg.phases {
            // the engine says what it holds as soon as it takes the job
            (j.fed, j.total) = if j.live { (j.now.min(ids.len()), ids.len()) } else { (0, 0) };
        }
        let seed = g.n + 1000 * j.retries as u64 + 100 * j.strays as u64;
        let ids_text: Vec<String> = ids.iter().chain(&j.tokens).map(u32::to_string).collect();
        self.send(
            g,
            format!(
                "JOB {jid} gen {} temperature=0.6 top_p=0.95 top_k=20 seed={seed} {}{}",
                if self.edits(j).is_some() { (cfg.mem_tokens * 3 / 4).saturating_sub(j.tokens.len()).max(cfg.mem_tokens / 8) } else { (cfg.mem_tokens as f64 * 1.5) as usize },
                self.bans(j),
                ids_text.join(",")
            ),
        );
        let part = if j.passes == 0 && j.upto == j.recs.len() {
            String::new()
        } else {
            format!(" (part {}: messages {}-{} of {})", j.passes + 1, j.pos + 1, j.upto, j.recs.len())
        };
        if j.live {
            log(&format!("#{} COMPACTING: changes to the memory, asked in the conversation itself: {} prompt tokens, about {} behind it", g.n, ids.len(), ids.len().saturating_sub(j.now)));
        } else {
            log(&format!("#{} COMPACTING: {} from {} prompt tokens{part}", g.n, if self.edits(j).is_some() { "changes to the memory" } else { "memory" }, ids.len()));
        }
        let gone = self.shown(j).1;
        if j.masked > 0 && j.passes == 0 && j.retries == 0 && j.strays == 0 && !j.live {
            log(&format!("#{} {} long tool results left out of the summary prompt", g.n, j.masked));
        }
        if gone > 0 {
            log(&format!("#{} the previous memory is over its budget: {gone} older background entries left out", g.n));
        }
        j.asked = ids;
        Ok(())
    }

    /// UP5K-5: a memory that met its length limit goes on where it stopped, up to `MAX_EXTENDS` times. Cut off, it loses its last sections
    /// ("Pending actions", "Tool calls") for good. The engine still holds the prompt and what was written, so nothing is read again.
    /// UR5K-31: an update by changes as well, by half as much at a time: 7 of 44 were cut off, one of them before it came to the decisions.
    fn summary_extend(&self, g: &mut Inner, j: &mut Job) -> bool {
        let cfg = &self.machine.cfg;
        let editing = self.edits(j).is_some();
        let more = cfg.mem_tokens / if editing { 4 } else { 2 };
        if j.extends >= MAX_EXTENDS || j.tokens.is_empty() || j.asked.len() + j.tokens.len() + more + 512 > cfg.ctx {
            return false;
        }
        j.extends += 1;
        let jid = format!("{}{}c{}", memory_jid(g.n, j), if j.strays > 0 { format!("b{}", j.strays) } else { String::new() }, j.extends);
        j.jid = Some(jid.clone());
        j.done = None;
        j.t_pass = Instant::now();
        let seed = g.n + 1000 * j.retries as u64;
        let ids: Vec<String> = j.asked.iter().chain(&j.tokens).map(u32::to_string).collect();
        self.send(g, format!("JOB {jid} gen {more} temperature=0.6 top_p=0.95 top_k=20 seed={seed} {}{}", self.bans(j), ids.join(",")));
        log(&format!("#{} the {} met its limit at {} tokens: going on for up to {more} more", g.n, if editing { "update" } else { "memory" }, j.tokens.len()));
        true
    }

    /// The compacted conversation is read in the background: `j.memory` is final.
    fn rebuild(&self, g: &mut Inner, mut j: Job) {
        let t_mem = j.t_state.elapsed().as_secs_f64();
        j.repl = Some(self.replacement(&j));
        let latest = j.latest.clone();
        j.strip_to = strip_point(&orig_from(&latest, 0), j.keep);
        let ids = match self.stable_ids(&j, &self.stable_view(&j, &latest)) {
            Ok(ids) => ids,
            Err(e) => return self.fail(g, j, &e),
        };
        j.shadow_n = ids.len();
        j.done = None;
        j.tokens.clear();
        j.jid = Some(format!("sc{}p0", g.n));
        j.state = JobState::Rebuilding;
        j.t_state = Instant::now();
        if self.machine.cfg.phases {
            (j.fed, j.total) = (0, ids.len());
        }
        j.read_to = j.now;
        let ids_text: Vec<String> = ids.iter().map(u32::to_string).collect();
        self.send(g, format!("JOB {} prefill {}", j.jid.as_ref().unwrap(), ids_text.join(",")));
        log(&format!(
            "#{} REBUILDING: memory {} tokens in {t_mem:.1} s; reading the compacted conversation ({} tokens) in the background",
            g.n,
            self.encode_plain(&j.memory),
            ids.len()
        ));
        g.job = Some(j);
    }

    /// UR5K-8: the memory alone goes through the tidying prompt.
    fn curate_send(&self, g: &mut Inner, j: &mut Job, why: &'static str) -> Result<(), String> {
        let cfg = &self.machine.cfg;
        let body = memory::curate_body(&cfg.memory.curate_prompt, &j.memory, self.budget(&j.memory));
        let ids = self.encode_prompt(&[json!({"role": "user", "content": body})], &[], crate::dialect::current().lowest())?;
        let jid = format!("sc{}t", g.n);
        j.jid = Some(jid.clone());
        (j.fed, j.total) = (0, 0);
        j.done = None;
        j.tokens.clear();
        j.curated = Some(why);
        j.state = JobState::Curating;
        j.t_pass = Instant::now();
        let ids_text: Vec<String> = ids.iter().map(u32::to_string).collect();
        self.send(g, format!("JOB {jid} gen {} temperature=0.6 top_p=0.95 top_k=20 seed={} {}", cfg.mem_tokens * 5 / 2, g.n, ids_text.join(",")));
        log(&format!("#{} CURATING ({why}): a memory of {} words", g.n, memory::words(&j.memory)));
        Ok(())
    }

    fn replacement(&self, j: &Job) -> Vec<Value> {
        let mut out: Vec<Value> = j.base[..j.prot].to_vec();
        out.push(json!({"role": "user", "content": format!("{MEMORY_INTRO}{}", j.memory)}));
        if role(&j.base[j.b_view]) != "user" {
            // cut in the middle of a task: what the user last asked for stays in their own words
            let asked = j.base[j.prot..j.b_view]
                .iter()
                .rev()
                .find(|m| role(m) == "user" && !py_text(m.get("content").unwrap_or(&Value::Null)).starts_with(&MEMORY_INTRO[..40]));
            if let Some(m) = asked {
                out.push(m.clone());
            }
        }
        out
    }

    /// `_stable_ids`: the tokens every later request of this view starts with: two probe turns rendered after it, cut where they differ.
    fn stable_ids(&self, j: &Job, msgs: &[Value]) -> Result<Vec<u32>, String> {
        let mut a_msgs = msgs.to_vec();
        a_msgs.push(json!({"role": "user", "content": "a"}));
        let mut b_msgs = msgs.to_vec();
        b_msgs.push(json!({"role": "user", "content": "b"}));
        let a = self.encode_prompt(&a_msgs, &j.tools, j.effort)?;
        let b = self.encode_prompt(&b_msgs, &j.tools, j.effort)?;
        let n = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
        Ok(a[..n.saturating_sub(2)].to_vec())
    }

    fn shadow(&self, j: &Job, latest: &History) -> Vec<Value> {
        let tail = strip_thoughts(&orig_from(latest, 0), j.b_orig, j.strip_to);
        let mut out = j.repl.clone().unwrap_or_default();
        out.extend(tail[j.b_orig.min(tail.len())..].iter().cloned());
        if self.prewarm() {
            out = self.trimmed(&out, j.keep);
        }
        out
    }

    fn stable_view(&self, j: &Job, latest: &History) -> Vec<Value> {
        let out = before_pictures(self.shadow(j, latest));
        if std::env::var("STRATA_SEAMLESS_STABLE").is_ok_and(|v| v.trim() == "0") {
            return out;
        }
        stable_part(out, j.keep)
    }

    // -------------------------------------------------------------------------- the worker: ends of a job

    fn journal(&self, kind: &str, j: &Job, n: u64, extra: Value) {
        let mut ev = Map::new();
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64());
        ev.insert("t".into(), json!((now * 1000.0).round() / 1000.0));
        ev.insert("kind".into(), json!(kind));
        ev.insert("n".into(), json!(n));
        ev.insert("state".into(), json!(j.state.name()));
        ev.insert("messages".into(), json!(orig_len(&j.src)));
        ev.insert("b_orig".into(), json!(j.b_orig));
        ev.insert("view_tokens".into(), json!(j.n_view));
        ev.insert("s".into(), json!((j.t0.elapsed().as_secs_f64() * 10.0).round() / 10.0));
        if let Value::Object(more) = extra {
            ev.extend(more);
        }
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(self.dir_path().join("journal.jsonl")) {
            use std::io::Write;
            let _ = writeln!(f, "{}", Value::Object(ev));
        }
    }

    /// A job that failed. With the memory rules of UR5K-8 on, a conversation that is nearly out of room, or that failed the time before as well, is compacted
    /// all the same, without the model: in production 38 failures in a row filled the context until every request was refused.
    fn fail(&self, g: &mut Inner, mut j: Job, why: &str) {
        let cfg = &self.machine.cfg;
        g.stats.in_a_row += 1;
        if cfg.memory.on() && (j.now >= cfg.urgent || g.stats.in_a_row >= 2) {
            if let Some(jid) = j.jid.take().filter(|_| matches!(j.state, JobState::Compacting | JobState::Curating | JobState::Rebuilding)) {
                self.send(g, format!("JSTOP {jid}"));
            }
            if j.memory.is_empty() {
                if j.recs.is_empty() {
                    self.summary_start(&mut j);
                }
                let pos = j.pos.min(j.recs.len());
                j.memory = memory::emergency(&cfg.memory, &j.prev, &j.recs[pos..], self.budget(&j.prev));
            }
            if !j.memory.is_empty() {
                j.repl = Some(self.replacement(&j));
                j.strip_to = strip_point(&orig_from(&j.latest, 0), j.keep);
                j.shadow_n = 0;
                g.stats.emergencies += 1;
                self.journal("emergency", &j, g.n, json!({"why": why}));
                log(&format!("#{} EMERGENCY compaction in {} ({why}): a memory of {} words made without the model", g.n, j.state.name(), memory::words(&j.memory)));
                return self.commit(g, j, false, true);
            }
        }
        self.fail_plain(g, j, why)
    }

    fn fail_plain(&self, g: &mut Inner, j: Job, why: &str) {
        if let Some(jid) = &j.jid {
            if matches!(j.state, JobState::Compacting | JobState::Curating | JobState::Rebuilding) {
                self.send(g, format!("JSTOP {jid}"));
            }
        }
        g.stats.failed += 1;
        self.journal("failed", &j, g.n, json!({"why": why}));
        log(&format!("#{} failed in {}: {why}; the conversation goes on uncompacted", g.n, j.state.name()));
        g.last_end = Some(Instant::now());
    }

    fn cancel(&self, g: &mut Inner, j: Job, why: &str) {
        if let Some(jid) = &j.jid {
            if matches!(j.state, JobState::Compacting | JobState::Curating | JobState::Rebuilding) {
                self.send(g, format!("JSTOP {jid}"));
            }
        }
        g.stats.cancelled += 1;
        self.journal("cancelled", &j, g.n, json!({"why": why}));
        log(&format!("#{} cancelled in {}: {why}", g.n, j.state.name()));
        g.last_end = None;
    }

    fn commit(&self, g: &mut Inner, j: Job, shadow_ok: bool, partial: bool) {
        let cfg = &self.machine.cfg.memory;
        let key = self.cut_hash(&j.src, j.b_orig).unwrap_or_default();
        if j.growth > 1.0 {
            g.last_growth = j.growth;
        }
        if j.shadow_n > 0 {
            g.last_shadow = j.shadow_n;
        }
        let created = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64());
        let mut extra = Map::new();
        extra.insert("created".into(), json!(created));
        extra.insert("n".into(), json!(g.n));
        extra.insert("memory_tokens".into(), json!(self.encode_plain(&j.memory)));
        extra.insert("shadow_tokens".into(), json!(j.shadow_n));
        if cfg.curate_every > 0 {
            extra.insert("since_curated".into(), json!(if j.curated.is_some() { 0 } else { j.since + 1 }));
        }
        if cfg.on() {
            extra.insert("anchor".into(), json!(crate::seamless::anchors(&j.src, j.b_orig)));
        }
        let rec = Record { key: key.clone(), k: j.b_orig, strip_to: j.strip_to, replacement: j.repl.clone().unwrap_or_default(), extra };
        self.replace_record(rec);
        g.last_end = Some(Instant::now());
        g.stats.compactions += 1;
        g.stats.in_a_row = 0;
        let mut told = json!({"memory": j.memory, "shadow": shadow_ok, "shadow_tokens": j.shadow_n, "catchups": j.catchups, "partial": partial});
        if cfg.mask > 0 {
            told["masked"] = json!(j.masked);
        }
        if cfg.pin {
            told["restored"] = json!(j.restored);
            told["carried"] = json!(j.carried);
        }
        if cfg.curate_every > 0 {
            told["curated"] = json!(j.curated);
        }
        if cfg.edit.is_some() {
            told["changes"] = json!(j.changes);
        }
        self.journal("done", &j, g.n, told);
        log(&format!(
            "#{} DONE in {:.1} s: {} -> about {} tokens{}; the next request switches over",
            g.n,
            j.t0.elapsed().as_secs_f64(),
            j.n_view,
            j.shadow_n,
            if shadow_ok { "" } else { " (the next request reads what the background has not)" }
        ));
    }

    fn drain(j: &mut Job) {
        for l in std::mem::take(&mut j.queue) {
            let k: Vec<&str> = l.split_whitespace().collect();
            match k.first().copied() {
                Some("JT") if k.len() > 2 => {
                    if let Ok(t) = k[2].parse() {
                        j.tokens.push(t);
                    }
                }
                // what it holds of the conversation already (UR5K-26): without this the pace counts all of it as still to read
                Some("JACK") if j.live && k.len() > 4 => {
                    j.fed = k[3].parse().unwrap_or(0);
                    j.total = k[4].parse().unwrap_or(0);
                    log(&format!("the engine holds {} of the job's {} prompt tokens", j.fed, j.total));
                }
                Some("JP") if k.len() > 3 => {
                    j.fed = k[2].parse().unwrap_or(j.fed);
                    j.total = k[3].parse().unwrap_or(j.total);
                }
                Some("JDONE") | Some("JERR") => j.done = Some(l.clone()),
                _ => {}
            }
        }
    }

    /// A compaction taken over early leaves its reading behind in the engine. Nothing uses it once the request has gone out (what it read stays
    /// adoptable), but it went on beside every reply and the next job waited for its end: 470 and 653 s on 2026-12-26 (UR5K-11).
    fn end_leftovers(&self, g: &mut Inner) {
        if g.running.is_empty() || g.job.as_ref().is_some_and(|j| j.state != JobState::Planned) {
            return;
        }
        let Some(env) = self.env() else { return };
        if g.running_gen != env.engine_gen.load(Ordering::Acquire) {
            return;
        }
        // the request that switches over has the engine, or it had the time to
        if env.slot.available_permits() > 0 && g.last_end.is_some_and(|t| t.elapsed().as_secs_f64() < LEFTOVER_S) {
            return;
        }
        for id in unended(&g.running, &g.ended) {
            log(&format!("{id} is of no use any more: ended"));
            self.send(g, format!("JSTOP {id}"));
            g.ended.insert(id);
        }
    }

    /// `_step`
    fn step(&self, g: &mut Inner) {
        self.end_leftovers(g);
        let Some(mut j) = g.job.take() else { return };
        let cfg = &self.machine.cfg;
        let env = self.env().unwrap();
        let gen = env.engine_gen.load(Ordering::Acquire);
        if j.engine_gen != gen {
            g.running.clear();
            g.ended.clear();
            return self.fail(g, j, "the engine restarted");
        }
        if j.t_pass.elapsed().as_secs_f64() > cfg.max_s {
            return self.fail(g, j, &format!("took longer than {} s", cfg.max_s));
        }
        Self::drain(&mut j);
        match j.state {
            JobState::Planned => {
                if !g.running.is_empty() && (g.running_gen != gen || g.running_since.elapsed().as_secs_f64() > cfg.max_s) {
                    g.running.clear();
            g.ended.clear(); // a restarted engine forgot them; or their end was lost
                }
                if !g.running.is_empty() {
                    g.job = Some(j); // the engine still runs an earlier job (one at a time)
                    return;
                }
                let idle = env.slot.available_permits() > 0;
                if !idle && j.t0.elapsed().as_secs_f64() < cfg.idle_wait {
                    g.job = Some(j);
                    return;
                }
                j.state = JobState::Compacting;
                j.t_state = Instant::now();
                self.summary_start(&mut j);
                match self.summary_send(g, &mut j) {
                    Ok(()) => g.job = Some(j),
                    Err(e) => self.fail(g, j, &e),
                }
            }
            JobState::Compacting if j.done.is_none() && j.stray.is_none() && j.strays < MAX_STRAYS && j.tokens.len() >= j.looked + 32 && self.edits(&j).is_some() => {
                j.looked = j.tokens.len();
                let text = self.decode(&j.tokens);
                let shown = self.shown(&j).0;
                // an entry written back costs less than reading a prompt of records again
                if let (Some((how, end)), Some(jid)) = (memory::astray(&shown, &text, j.live), &j.jid) {
                    self.send(g, format!("JSTOP {jid}"));
                    self.journal("stray", &j, g.n, json!({"how": format!("{how:?}"), "live": j.live, "kept": end, "text": text}));
                    j.stray = Some((how, text[..end].to_string()));
                }
                g.job = Some(j);
            }
            JobState::Compacting if j.done.is_some() => {
                let done = j.done.clone().unwrap();
                let last = done.split_whitespace().last().unwrap_or("");
                // it may have ended by itself before it could be stopped: then that is the update
                if let Some((how, mut text)) = j.stray.take().filter(|_| last == "cancel") {
                    j.strays += 1;
                    if self.tighten(&mut j) {
                        text.clear();
                    }
                    log(&format!(
                        "#{} the update {} after {} tokens: stopped, going on from its first {} words",
                        g.n,
                        match how {
                            memory::Stray::Aloud => "thinks aloud",
                            memory::Stray::Same => "writes entries back as they were",
                            memory::Stray::Past => "counts on past the last entry",
                            memory::Stray::Copy => "writes the whole memory again",
                            memory::Stray::Stuck => "does not get out of an entry",
                        },
                        j.tokens.len(),
                        memory::words(&text)
                    ));
                    j.begun = text + "ADD";
                    return match self.summary_send(g, &mut j) {
                        Ok(()) => g.job = Some(j),
                        Err(e) => self.fail(g, j, &e),
                    };
                }
                let editing = self.edits(&j).is_some();
                // the part of an update from before it went on (`summary_extend`) stays good when that fails
                let short = editing && j.extends > 0 && !matches!(last, "stop" | "length");
                if !short && (!done.starts_with("JDONE") || !matches!(last, "stop" | "length")) {
                    if j.live {
                        // a copy of the whole conversation needs most of the engine's memory; records need less
                        j.records = true;
                        j.begun.clear();
                        log(&format!("#{} the conversation itself could not be asked ({done}): from records", g.n));
                        return match self.summary_send(g, &mut j) {
                            Ok(()) => g.job = Some(j),
                            Err(e) => self.fail(g, j, &e),
                        };
                    }
                    return self.fail(g, j, &format!("memory job: {done}"));
                }
                // not an update while the conversation is nearly out of room: what there is will do
                if last == "length" && (!editing || j.now < cfg.urgent) && self.summary_extend(g, &mut j) {
                    g.job = Some(j);
                    return;
                }
                let mut mem = clean_summary(&self.decode(&j.tokens));
                let was_cut = last == "length" || short;
                if editing {
                    let budget = self.budget(&j.prev);
                    let shown = self.shown(&j).0;
                    match memory::update(&shown, &mem, was_cut, j.retries > 0, j.upto.saturating_sub(j.pos)) {
                        Ok((m, mut c)) => {
                            let (m, kept) = memory::keep(&m, &shown, budget, cfg.memory.lessons);
                            c.kept = kept;
                            log(&format!(
                                "#{} the memory is updated with {} tokens: {} entries, {} dropped, {} of them kept, {} changed, {} added{}{}; {} -> {} words",
                                g.n,
                                j.tokens.len(),
                                c.before,
                                c.dropped,
                                c.kept,
                                c.set,
                                c.added,
                                if c.odd > 0 { format!(", {} lines not understood", c.odd) } else { String::new() },
                                if was_cut { ", cut off" } else { "" },
                                memory::words(&shown),
                                memory::words(&m)
                            ));
                            // to see what it wrote
                            self.journal("changes", &j, g.n, json!({"text": mem, "cut": was_cut, "live": j.live}));
                            j.changes = Some(c);
                            mem = m;
                        }
                        Err(why) => {
                            // once more with another seed; then written whole, and that one is taken as it is
                            self.journal("rewrite", &j, g.n, json!({"why": format!("the changes cannot be used: {why}"), "memory": mem}));
                            j.whole = j.retries > 0;
                            j.retries += 1;
                            j.begun.clear();
                            self.tighten(&mut j);
                            log(&format!("#{} the changes cannot be used ({why}): {}", g.n, if j.whole { "writing the whole memory" } else { "once more" }));
                            return match self.summary_send(g, &mut j) {
                                Ok(()) => g.job = Some(j),
                                Err(e) => self.fail(g, j, &e),
                            };
                        }
                    }
                } else if cfg.memory.on() && mem.chars().count() >= 40 {
                    let (whole, kept) = memory::complete(&mem, &j.prev, was_cut);
                    if kept > 0 {
                        log(&format!("#{} the memory came out {}: {kept} entries kept from the one before", g.n, if was_cut { "cut off" } else { "without all its sections" }));
                        j.carried += kept;
                    }
                    mem = whole;
                }
                let heads = HEADINGS.iter().filter(|h| mem.contains(**h)).count();
                if mem.chars().count() < 40 || heads < 3 {
                    return self.fail(g, j, &format!("the memory lacks its sections ({heads} of 5, {} chars)", mem.chars().count()));
                }
                let back = points_back(&mem, &j.prev);
                // an update by changes keeps what it does not name: such a phrase loses nothing there (UR5K-15: in one of two real updates, "previously found")
                if !back.is_empty() && j.retries == 0 && j.changes.is_none() {
                    // once: a second memory is taken as it is
                    j.retries = 1;
                    j.begun.clear();
                    self.journal("rewrite", &j, g.n, json!({"why": format!("the memory points back to the one it replaces: {back}"), "memory": mem}));
                    log(&format!("#{} the memory points back to the one it replaces ({back:?}): writing it again", g.n));
                    return match self.summary_send(g, &mut j) {
                        Ok(()) => g.job = Some(j),
                        Err(e) => self.fail(g, j, &e),
                    };
                }
                let mem = if cfg.memory.pin {
                    let said = memory::said(&j.base[(j.prot + 1).min(j.base.len())..], &cfg.memory);
                    // the first memory says itself what it holds to; in the conversation no record has a number
                    let (mem, back, moved) = if cfg.memory.edit.is_some() && !j.prev.is_empty() {
                        memory::pin_said(&mem, &j.prev, &said, if j.live { &[] } else { &j.recs })
                    } else {
                        let (mem, back) = memory::pin(&mem, &j.prev, &memory::STANDING);
                        (mem, back, [0, 0])
                    };
                    if moved != [0, 0] {
                        log(&format!("#{} new standing instructions: {} are not the user's words and became decisions, {} say again what stands there", g.n, moved[0], moved[1]));
                    }
                    if !back.is_empty() {
                        log(&format!("#{} {} standing instructions were lost or reworded: put back", g.n, back.len()));
                        j.restored.extend(back);
                    }
                    mem
                } else {
                    mem
                };
                j.pos = j.upto;
                if j.pos < j.recs.len() {
                    // more history than one prompt holds: fold in the next part
                    j.prev = mem;
                    j.passes += 1;
                    j.retries = 0;
                    j.begun.clear();
                    return match self.summary_send(g, &mut j) {
                        Ok(()) => g.job = Some(j),
                        Err(e) => self.fail(g, j, &e),
                    };
                }
                j.memory = mem;
                // not while the conversation is nearly out of room (or a request waits, which sets `now`): the memory there is will do
                let due = memory::curate_due(&cfg.memory, &j.memory, self.budget(&j.memory), if was_cut { j.since.max(1) } else { j.since }).filter(|_| j.now < cfg.urgent);
                if let Some(why) = due {
                    match self.curate_send(g, &mut j, why) {
                        Ok(()) => return g.job = Some(j),
                        Err(e) => log(&format!("#{} the memory is not tidied: {e}", g.n)),
                    }
                }
                self.rebuild(g, j);
            }
            JobState::Curating if j.done.is_some() => {
                let done = j.done.clone().unwrap();
                // a tidy memory that did not come out whole is not used: the merged one holds everything
                let got = if done.starts_with("JDONE") && done.ends_with(" stop") {
                    memory::curated(&j.memory, &clean_summary(&self.decode(&j.tokens)))
                } else {
                    Err(done.chars().take(120).collect())
                };
                match got {
                    Ok((mem, back)) => {
                        log(&format!("#{} the memory is tidied: {} -> {} words, {} entries put back", g.n, memory::words(&j.memory), memory::words(&mem), back.len()));
                        self.journal("curated", &j, g.n, json!({"why": j.curated, "before": j.memory, "memory": mem, "restored": back}));
                        j.memory = mem;
                    }
                    Err(e) => {
                        j.curated = None;
                        log(&format!("#{} the tidied memory is not used: {e}", g.n));
                    }
                }
                self.rebuild(g, j);
            }
            JobState::Rebuilding if j.done.is_some() => {
                let done = j.done.clone().unwrap();
                let ok = done.starts_with("JDONE") && matches!(done.split_whitespace().last(), Some("stop" | "length"));
                let latest = j.latest.clone();
                if ok && j.catchups < 2 && orig_len(&latest) > orig_len(&j.src) {
                    let ids = match self.stable_ids(&j, &self.stable_view(&j, &latest)) {
                        Ok(ids) => ids,
                        Err(e) => return self.fail(g, j, &e),
                    };
                    if ids.len() as i64 - j.shadow_n as i64 > 1024 {
                        // CATCHING_UP: messages arrived meanwhile; extend the session
                        j.catchups += 1;
                        j.src = latest;
                        if cfg.phases {
                            (j.fed, j.total) = (j.shadow_n, ids.len());
                        }
                        j.read_to = j.now;
                        j.shadow_n = ids.len();
                        j.done = None;
                        j.jid = Some(format!("sc{}p{}", g.n, j.catchups));
                        let ids_text: Vec<String> = ids.iter().map(u32::to_string).collect();
                        self.send(g, format!("JOB {} prefill {}", j.jid.as_ref().unwrap(), ids_text.join(",")));
                        log(&format!("#{} CATCHING_UP: {} tokens", g.n, ids.len()));
                        g.job = Some(j);
                        return;
                    }
                }
                self.commit(g, j, ok, false);
            }
            _ => g.job = Some(j),
        }
    }

    // -------------------------------------------------------------------------- the worker: the background's share of the engine

    fn pace(&self, g: &mut Inner) {
        let cfg = &self.machine.cfg;
        let env = self.env().unwrap();
        let gen = env.engine_gen.load(Ordering::Acquire);
        if gen != g.share_gen {
            // a new engine starts with its own setting
            g.share = cfg.share_base;
            g.share_gen = gen;
        }
        let mut want = cfg.share_base;
        let t = Instant::now();
        let dt = t.duration_since(g.pace_t).as_secs_f64();
        g.pace_t = t;
        let share = g.share;
        let mut note = String::new();
        if let Some(mut j) = g.job.take() {
            if j.state != JobState::Planned {
                j.bg_s += dt * share;
                if !j.tokens.is_empty() {
                    j.write_s += dt * share;
                }
                if cfg.pace {
                    want = self.paced(g, &mut j, t);
                } else {
                    for (mark, s) in &cfg.shares {
                        if j.now >= *mark {
                            want = want.max(*s);
                            break;
                        }
                    }
                }
            }
            note = format!(" (prompt {} of {} tokens)", j.now, cfg.ctx);
            g.job = Some(j);
        }
        if want != g.share {
            self.send(g, format!("JSHARE {}", fmt_g(want)));
            log(&format!("background share {} -> {}{note}", fmt_g(g.share), fmt_g(want)));
            g.share = want;
        }
    }

    /// `_paced` (SC144-2)
    fn paced(&self, g: &mut Inner, j: &mut Job, t: Instant) -> f64 {
        let cfg = &self.machine.cfg;
        if g.pace_set.is_some_and(|p| t.duration_since(p).as_secs_f64() < 15.0) && g.share != cfg.share_base {
            return g.share;
        }
        // changes to a memory are about half of a whole one (3,869 to 5,026 tokens in four real updates of 10K-token memories)
        let expect = if self.edits(j).is_some() { cfg.mem_tokens / 2 } else { cfg.mem_tokens };
        let mem_est = expect.max(j.tokens.len()) as f64;
        let shadow = if j.total > 0 { j.total } else if g.last_shadow > 0 { g.last_shadow } else { (j.n_view as f64 * 0.8) as usize } as f64;
        let (c_mem, c_pf) = (mem_est / cfg.gen_tps, shadow / cfg.pf_tps);
        let done = if matches!(j.state, JobState::Compacting | JobState::Curating) { j.tokens.len() as f64 / cfg.gen_tps } else { c_mem + j.fed as f64 / cfg.pf_tps };
        let rate = if j.bg_s > 10.0 && done > 0.0 { done / j.bg_s } else { 1.0 };
        let need = if cfg.phases {
            // the new conversation: the memory, the newest messages and what has come since; its beginning is copied (UR5K-14)
            let coming = cfg.retain + cfg.mem_tokens * 3 / 2 + j.now.min(cfg.ctx).saturating_sub(j.n_view);
            match j.state {
                // with what came after it was sent: without that the share fell to its least while 24K tokens were still to read, and a request read them (UR5K-29)
                JobState::Rebuilding => phase_need(j.total.saturating_sub(j.fed), 0, 0, 0.0, j.now.min(cfg.ctx).saturating_sub(j.read_to), cfg.gen_tps, cfg.pf_tps),
                _ if j.tokens.is_empty() => phase_need(j.asked.len().saturating_sub(j.fed), expect, 0, 0.0, coming, cfg.gen_tps, cfg.pf_tps),
                _ => phase_need(0, expect, j.tokens.len(), j.write_s, coming, cfg.gen_tps, cfg.pf_tps),
            }
        } else {
            (c_mem + c_pf - done).max(0.0) / rate.max(0.05)
        };
        let age = t.duration_since(j.t0).as_secs_f64();
        let growth = if age > 60.0 && j.now > j.n_view { (j.now - j.n_view) as f64 / age } else { g.last_growth };
        j.growth = growth.max(1.0);
        let target = j.n_view as f64 + cfg.pace_at * (cfg.urgent.saturating_sub(j.n_view)) as f64;
        let left = ((target - j.now as f64) / j.growth).max(10.0);
        let want = cfg.pace_max.min(cfg.pace_min.max(need / left));
        let want = (want * 20.0).round() / 20.0;
        if want != g.share {
            g.pace_set = Some(t);
            log(&format!("#{} pace: need {need:.0} s of engine, {left:.0} s left at {:.0} tokens/s -> share {}", g.n, j.growth, fmt_g(want)));
        }
        want
    }

    // -------------------------------------------------------------------------- reports

    /// `header`: the response's X-Strata-Seamless.
    pub fn header_for(&self, replaced: usize, base_key: &str, n_tokens: usize) -> String {
        crate::seamless::header(replaced, base_key, n_tokens, self.machine.job_state())
    }

    /// `status`: /v1/seamless
    pub fn status(&self) -> Value {
        let cfg = &self.machine.cfg;
        let g = self.machine.inner.lock().unwrap();
        let job = g.job.as_ref().map(|j| {
            json!({"n": g.n, "state": j.state.name(), "s": (j.t0.elapsed().as_secs_f64() * 10.0).round() / 10.0,
                   "view_tokens": j.n_view, "memory_tokens_so_far": j.tokens.len()})
        });
        let mut v = json!({"mode": cfg.mode, "start": cfg.start, "urgent": cfg.urgent, "retain": cfg.retain, "share": g.share, "records": self.record_count(),
               "compactions": g.stats.compactions, "failed": g.stats.failed, "cancelled": g.stats.cancelled, "rewritten": self.machine.rewritten.load(Ordering::Relaxed),
               "job": job});
        if cfg.memory.on() {
            v["emergencies"] = json!(g.stats.emergencies);
        }
        v
    }
}

/// A request waiting for its conversation's job (`_wait`).
pub struct Wait {
    id: u64,
    cut_key: Option<String>,
    b_orig: usize,
    progress: (u32, u32, u32),
    since: Instant,
    t0: Instant,
}

impl Wait {
    pub fn seconds(&self) -> f64 {
        self.t0.elapsed().as_secs_f64()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn points_back_finds_a_new_reference_only() {
        let prev = "## Facts\nLocker 1 was found.";
        assert_eq!(points_back("## Facts\nLocker 1 ... 48 as recorded previously", prev), "recorded previously");
        // leftmost alternative wins, as in Python's findall
        assert_eq!(points_back("## Facts\nsee the previous memory for the rest", prev), "see the previous");
        assert_eq!(points_back("## Facts\nthe earlier working memory has it", prev), "earlier working memory");
        // a reference the old memory already had does not count; citation tags in brackets do not count
        assert_eq!(points_back("as recorded previously [see the previous memory]", "as recorded previously"), "");
        assert_eq!(points_back("fine [recorded previously]", prev), "");
        assert_eq!(points_back("anything", ""), "");
    }

    #[test]
    fn thinking_helpers() {
        let m: Vec<Value> = serde_json::from_str(
            r#"[{"role":"user","content":"a"},{"role":"assistant","content":"b","reasoning_content":"t1"},
                {"role":"user","content":"c"},{"role":"assistant","content":"d","reasoning_content":"t2"},
                {"role":"assistant","content":"e","reasoning":"t3"}]"#,
        )
        .unwrap();
        assert_eq!(thoughts(&m), vec![1, 3, 4]);
        assert_eq!(strip_point(&m, 2), 3);
        assert_eq!(strip_point(&m, 0), 0);
        assert_eq!(strip_point(&m, 5), 0);
        let t = trim_thoughts(&m, 2, 0);
        assert!(t[1].get("reasoning_content").is_none() && t[3].get("reasoning_content").is_some());
        assert_eq!(stable_part(t, 2).len(), 3);
        assert_eq!(stable_part(m.clone(), 5).len(), 1);
        assert_eq!(stable_part(m.clone(), 0).len(), 5);
    }

    #[test]
    fn a_thought_with_much_behind_it_stays() {
        let reply = |i: usize| json!({"role": "assistant", "content": "ok", "reasoning_content": "t".repeat(100 + i)});
        let result = |n: usize| json!({"role": "tool", "content": "x".repeat(n)});
        let all = [json!({"role": "user", "content": "go"}), reply(0), result(300), reply(1), result(5000), reply(2), result(200), reply(3), result(200), reply(4)];
        let has = |m: &[Value]| m.iter().map(|m| m.get("reasoning_content").is_some()).collect::<Vec<_>>();
        let mut before: Vec<Value> = vec![];
        // turn by turn, as the requests come: what was sent before is only changed behind the last long result
        for n in [2, 4, 6, 8, 10] {
            let now = trim_thoughts(&all[..n], 1, 10);
            let same = now.iter().zip(&before).take_while(|(a, b)| a == b).count();
            assert!(same >= [0, 1, 4, 5, 7][n / 2 - 1], "{n}: {same}");
            before = now;
        }
        assert_eq!(has(&before), [false, false, false, true, false, false, false, false, false, true]);
        assert_eq!(stable_part(before.clone(), 1).len(), 9);
        assert_eq!(trim_thoughts(&before, 1, 10), before);
        assert_eq!(has(&trim_thoughts(&all, 1, 0)).iter().filter(|t| **t).count(), 1);
        // with two kept, the long result counts for both thoughts before it
        assert_eq!(has(&trim_thoughts(&all, 2, 10)), [false, true, false, true, false, false, false, true, false, true]);
    }

    #[test]
    fn a_leftover_job_is_ended_once() {
        let set = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<HashSet<_>>();
        assert_eq!(unended(&set(&["sc2p0", "sc1p0"]), &set(&[])), ["sc1p0", "sc2p0"]);
        assert_eq!(unended(&set(&["sc2p0", "sc1p0"]), &set(&["sc1p0"])), ["sc2p0"]);
        assert!(unended(&set(&["sc2p0"]), &set(&["sc2p0"])).is_empty());
    }

    #[test]
    fn what_a_job_still_needs_is_counted_by_phase() {
        let need = |read, written, write_s, rebuild| phase_need(read, 1500, written, write_s, rebuild, 30.0, 900.0).round();
        assert_eq!(need(36000, 0, 0.0, 27000), 120.0); // 40 s to read, 50 to write, 30 to read again
        assert_eq!(need(0, 20, 1.0, 27000), 79.0);
        // its own rate once there is some of it, within bounds
        assert_eq!(need(0, 300, 20.0, 0), 80.0);
        assert_eq!(need(0, 60, 1000.0, 0), 192.0);
        // longer than expected: nearly done
        assert_eq!(need(0, 3000, 100.0, 27000), 36.0);
        assert_eq!(phase_need(9000, 0, 0, 0.0, 0, 30.0, 900.0), 10.0);
    }

    #[test]
    fn trim_memory_takes_background_entries_only() {
        let list = |n: usize, w: &str| (0..n).map(|i| format!("- {w} {i} one two three\n")).collect::<String>();
        let m = format!("## Objectives\n{}## Pending actions\n{}## Preferences\n- none\n## Decisions (why)\n{}## Facts\n{}", list(8, "o"), list(9, "p"), list(30, "d"), list(6, "f"));
        assert_eq!(trim_memory(&m, 10_000), (m.clone(), 0));
        let (t, gone) = trim_memory(&m, 200);
        assert!(gone > 0 && t.split_whitespace().count() <= 200 && t.split_whitespace().count() > 190);
        assert!(t.contains(&list(8, "o")) && t.contains(&list(9, "p")) && t.contains(&list(6, "f")) && t.contains("- none"));
        assert!(t.contains("- d 0 ") && t.contains("- d 29 ") && !t.contains("- d 10 "));
        // nothing left to take: five entries a section stay
        assert_eq!(trim_memory(&m, 1).0.matches("- d ").count(), 5);
    }

    #[test]
    fn text_and_cut() {
        let m = json!({"role":"assistant","content":[{"type":"text","text":"hi"},{"type":"image","image":"x"}],
                       "tool_calls":[{"id":"1","function":{"name":"ls","arguments":"{}"}}]});
        assert_eq!(text_of(&m), "hi [picture]\n(calls tool ls with {})");
        assert_eq!(cut_middle("short", 0.5), "short");
        let long = "x".repeat(1000);
        let cut = cut_middle(&long, 0.5);
        assert!(cut.starts_with(&"x".repeat(250)) && cut.contains("500 characters left out here"));
        assert_eq!(clean_summary("a</think> memory <|im_end|>junk"), "memory");
        assert_eq!(fmt_g(0.25), "0.25");
        assert_eq!(fmt_g(1.0), "1");
        assert_eq!(fmt_g(0.35), "0.35");
    }
}
