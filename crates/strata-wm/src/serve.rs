//! `strata-wm --serve`: the Strata engine line protocol (upstream `terminal/serve/server.py`, StrataEngine; the same
//! protocol as upstream's `q4lite/q4_serve.hpp`). The tokenizer, chat template, tool-call parsing and HTTP APIs stay in
//! the Python server: ids in, ids out.
//!
//!   stdout, at start:    INFO engine=strata-wm-serve-0 ... then READY <max_context> stop
//!   stdin, per request:  GEN <max_new> [temperature=F top_p=F top_k=N min_p=F seed=N penalty_repeat=F penalty_freq=F
//!                        penalty_present=F penalty_last_n=N pen_from=N logit_bias=ID:V,... logprobs=K allowed=ID,...
//!                        prefill=1; accepted and ignored: thinking ckpt pin cvec and other engines' tuning keys] id,id,...
//!   stdout, per request: [RESUME n] PP <done> <total> <ms> <tok/s> (per prefill chunk), T <id> (per token), STAT ...,
//!                        DONE <made> <prompt_tokens> <prompt_ms> <decode_ms> <stop|length|cancel> <accepted> <drafted> <reused> 0 0
//!   stdin, any time:     STOP (ends the running request: DONE ... cancel), QUIT or EOF (exit)
//!   with --vision (V1):  GENI <max_new> [key=value ... img_keys=HEX,...] <embeddings file> <id,id,...>: pictures as
//!                        strata-vision SVE1 records on their <|image_pad|> runs (src/vision.rs, upstream generate.cpp)
//!   errors:              ERR <text> (bad request: the engine stays up); refused keys: image, hold
//!   with logprobs=K:     after each `T <id>` an `LP <logprob> [id:logprob ...]` line (upstream emit_lp_line: raw logits,
//!                        before bias, penalties and temperature; such a request runs the host-logits path)
//!
//! Only protocol lines go to stdout; everything else goes to stderr.
//!
//! Decoding: greedy without penalties runs the device argmax path with MTP verify windows (bitwise the `generate`
//! path). Sampling (or penalties) downloads the logits and samples on the host with upstream's rules (top-k <= 64,
//! temperature, min-p, top-p); with MTP it verifies the drafter's greedy drafts by speculative sampling, which is exact
//! for a point-mass draft: draft d is kept with probability p(d), otherwise the token is drawn from p without d.
//!
//! Prefix reuse: the state stays between requests. A prompt that extends the tokens fed so far continues from there
//! (RESUME n). Q6F-I1: a prompt also leaves checkpoints just after the <|im_start|> of its last replies, the one it asks
//! for included (host copies of the recurrent and ring state, ~40-80 MiB each, the last `WM_CKPT_KEEP` kept, default 4):
//! a client that leaves out all but the k newest thoughts edits the reply k+1 back at every step, and resumes there with
//! k+1 or more kept. A prompt that diverges after a checkpoint (a template
//! that rewrites the previous assistant turn, e.g. dropping its reasoning) rewinds there and feeds only the rest
//! (RESUME p). Anything else starts a fresh state. `WM_CKPT=0` disables checkpoints.
use std::collections::VecDeque;
use std::io::{BufRead, Write};
use std::sync::mpsc;
use std::time::Instant;
use wm_core::gguf::GgufFile;
use wm_engine::{nemo::{Want, Wish}, sample::{self, draw, draw_rest, Rng}, AnyEngine, AnyState};

#[path = "serve_bg.rs"]
mod bg;

/// What the server knows of the model's tokens.
struct Lang {
    /// tokens that end a reply
    eos: &'static [u32],
    vocab: usize,
    arch: &'static str,
    /// Mistral's turns (`nemo_turns`), not Qwen's
    nemo: bool,
}
/// Qwen4: <|im_end|>, <|endoftext|> (generation_config.json)
const QWEN: Lang = Lang { eos: &[248046, 248044], vocab: 248320, arch: "qwen4exp_q4_lite", nemo: false };
/// NemoChonk: </s>
const NEMO: Lang = Lang { eos: &[2], vocab: 262144, arch: "nemochonk", nemo: true };
static LANG: std::sync::OnceLock<&'static Lang> = std::sync::OnceLock::new();
/// The loaded model's (set once, before the first request).
fn lang() -> &'static Lang {
    LANG.get().copied().unwrap_or(&QWEN)
}
/// Where a Mistral prompt (`[INST] .. [/INST] reply </s>`, `[TOOL_RESULTS] .. [/TOOL_RESULTS]`) asks for a reply: the last token before each one, ascending, with
/// whether it starts with a thought. A checkpoint there leaves a prompt row to follow it, and the next request repeats everything up to it.
fn nemo_turns(ids: &[u32]) -> Vec<(usize, bool)> {
    let (inst, inst_end, results, results_end, think) = (3, 4, 7, 8, 34);
    let ends = |i: usize| (ids[i] == inst_end || ids[i] == results_end) && !ids.get(i + 1).is_some_and(|&t| t == inst || t == results);
    (1..ids.len()).filter(|&i| ends(i)).map(|i| (i - 1, ids.get(i + 1) == Some(&think))).collect()
}
/// Q6F-I1: <|im_start|>; prompt-end checkpoints sit just after a prompt's last one.
const IM_START: u32 = 248045;
/// Q6F-I1: rows a request must feed before its checkpoint position for a checkpoint to be taken.
const CKPT_MIN: usize = 0;
/// T028: prompt pieces of up to this many tokens go through decode's windows (`WM_SHORT_ROWS`; 0: always the prompt pass,
/// which sets up and releases its scratch around every piece).
fn short_rows(en: &AnyEngine) -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("WM_SHORT_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or_else(|| en.short_rows()))
}
/// T028c: the prompt's last tokens and the first answer token in one window (`WM_TAIL_WIN=0` reverts).
fn tail_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("WM_TAIL_WIN").as_deref() != Ok("0"))
}
/// SC144-11 (opt-in off the P5000 line): background jobs may demote the foreground's KV between decode steps
/// (`WM_BG_FG_DEMOTE=0`: no). On by default where `wm_engine::tight()` says memory is short.
fn bg_fg_demote() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("WM_BG_FG_DEMOTE").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => bg::tight(),
    })
}
/// Q6F-I1: `WM_CKPT=0` disables prompt-end checkpoints.
fn ckpt_off() -> bool {
    std::env::var("WM_CKPT").as_deref() == Ok("0")
}

/// How many checkpoints are kept (`WM_CKPT_KEEP`, default 4).
fn ckpt_keep() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("WM_CKPT_KEEP").ok().and_then(|v| v.parse().ok()).unwrap_or(4).clamp(1, 32))
}
const THINK: u32 = 248068;
const THINK_END: u32 = 248069;
/// The newest replies with a thought whose checkpoints are kept, however many replies without one came since.
const CKPT_THOUGHTS: usize = 4;
/// The positions just after the <|im_start|> of the prompt's last `CKPT_THOUGHTS` replies that hold a thought
/// (`<|im_start|>assistant\n<think>` not closed at once), ascending. A client that keeps only its newest thoughts will
/// edit the prompt at one of these.
fn thought_positions(ids: &[u32]) -> Vec<usize> {
    let n = ids.len();
    if lang().nemo {
        let mut at: Vec<usize> = nemo_turns(ids).into_iter().rev().filter(|t| t.1).take(CKPT_THOUGHTS).map(|t| t.0).collect();
        at.reverse();
        return at;
    }
    let mut at: Vec<usize> = (0..n.saturating_sub(5)).rev().filter(|&i| ids[i] == IM_START && ids[i + 3] == THINK && ids[i + 4] != THINK_END).take(CKPT_THOUGHTS).map(|i| i + 1).collect();
    at.reverse();
    at
}
/// The shortest leading block worth an anchor checkpoint (tokens).
const CKPT_ANCHOR_MIN: usize = 2048;
/// The anchor: just after the <|im_start|> of the first turn whose role differs from the first turn's (the end of the
/// leading system block: system prompt and tools), when that block holds at least `CKPT_ANCHOR_MIN` tokens. Conversations
/// that share a system prompt, and a conversation and its compacted form (protected system messages, then the memory),
/// diverge just after it; it is kept while it is valid, so a switch between them reads only what follows it.
fn anchor_position(ids: &[u32]) -> Option<usize> {
    if lang().nemo {
        // behind the system prompt and the tools, whichever comes last before the first user turn
        let end = ids.iter().position(|&t| t == 3).unwrap_or(0);
        return ids[..end].iter().rposition(|&t| t == 18 || t == 6).map(|i| i + 1).filter(|&p| p >= CKPT_ANCHOR_MIN);
    }
    if ids.len() < 2 || ids[0] != IM_START {
        return None;
    }
    let role = ids[1];
    let i = (1..ids.len().saturating_sub(1)).find(|&i| ids[i] == IM_START && ids[i + 1] != role)?;
    (i + 1 >= CKPT_ANCHOR_MIN).then_some(i + 1)
}
/// The checkpoints eviction spares: the anchor and those at the newest thoughts.
fn ckpt_spared(ids: &[u32]) -> Vec<usize> {
    let mut v = thought_positions(ids);
    v.extend(anchor_position(ids));
    v
}
/// The same with `WM_CKPT_ANCHOR=0` heeded. Both feeding paths evict by it: the one for short requests left the anchor out, so a few short
/// turns dropped it and the next switch read the system block again (28,359 tokens, 2026-12-26; UR5K-12).
fn ckpt_kept(ids: &[u32]) -> Vec<usize> {
    if anchor_off() { thought_positions(ids) } else { ckpt_spared(ids) }
}
/// Where a request that has `fed` tokens already takes its checkpoints, ascending: just after the <|im_start|> of each of
/// the prompt's last `keep` turns of the same role as its last one (the reply asked for) and of its last replies with a
/// thought, and at the anchor, at least one row before the end.
fn ckpt_positions(ids: &[u32], fed: usize, keep: usize) -> Vec<usize> {
    let n = ids.len();
    if lang().nemo {
        let mut at: Vec<usize> = nemo_turns(ids).into_iter().rev().take(keep).map(|t| t.0).collect();
        at.extend(thought_positions(ids));
        if !anchor_off() {
            at.extend(anchor_position(ids));
        }
        at.sort_unstable();
        at.dedup();
        at.retain(|&p| p > fed + CKPT_MIN && p + 1 < n);
        return at;
    }
    let Some(last) = ids[..n.saturating_sub(1)].iter().rposition(|&t| t == IM_START) else {
        return vec![];
    };
    let role = ids[last + 1];
    let mut at: Vec<usize> = (0..=last).rev().filter(|&i| ids[i] == IM_START && ids[i + 1] == role).take(keep).map(|i| i + 1).collect();
    at.extend(thought_positions(ids));
    if !anchor_off() {
        at.extend(anchor_position(ids));
    }
    at.sort_unstable();
    at.dedup();
    at.retain(|&p| p > fed + CKPT_MIN && p + 1 < n);
    at
}
/// `WM_CKPT_ANCHOR=0`: no anchor checkpoint (as before).
fn anchor_off() -> bool {
    std::env::var("WM_CKPT_ANCHOR").as_deref() == Ok("0")
}
/// Which held checkpoint makes room for a new one (None: there is room): the oldest that is not spared (anchor, thoughts).
fn ckpt_evict(held: &[usize], thoughts: &[usize], keep: usize) -> Option<usize> {
    if held.len() < keep + thoughts.len() {
        return None;
    }
    Some(held.iter().position(|p| !thoughts.contains(p)).unwrap_or(0))
}

#[cfg(test)]
mod ckpt_tests {
    use super::{anchor_position, ckpt_evict, ckpt_positions, thought_positions, CKPT_ANCHOR_MIN, IM_START as S, THINK as T, THINK_END as E};
    const A: u32 = 1; // assistant
    const U: u32 = 2; // user (tool results)
    /// system, user, then `replies` x (assistant, tool result), then the header of the reply asked for
    fn prompt(replies: usize) -> (Vec<u32>, Vec<usize>) {
        let mut ids = vec![S, 3, 9, S, U, 9];
        let mut heads = vec![];
        for _ in 0..replies {
            heads.push(ids.len() + 1);
            ids.extend([S, A, 9, 9, S, U, 9]);
        }
        heads.push(ids.len() + 1);
        ids.extend([S, A, 9, 9]);
        (ids, heads)
    }
    #[test]
    fn the_last_replies_only_oldest_first() {
        let (ids, heads) = prompt(8);
        assert_eq!(ckpt_positions(&ids, 0, 4), heads[5..]);
        assert_eq!(ckpt_positions(&ids, 0, 1), heads[8..]);
    }
    #[test]
    fn nothing_that_is_fed_already() {
        let (ids, heads) = prompt(8);
        assert_eq!(ckpt_positions(&ids, heads[6], 4), heads[7..]);
        assert_eq!(ckpt_positions(&ids, ids.len(), 4), Vec::<usize>::new());
    }
    /// replies with (true) or without a thought, then the header of the reply asked for
    fn thinking(replies: &[bool]) -> (Vec<u32>, Vec<usize>) {
        let mut ids = vec![S, 3, 9, S, U, 9];
        let mut heads = vec![];
        for &t in replies {
            heads.push(ids.len() + 1);
            ids.extend(if t { [S, A, 7, T, 9, E, S, U, 9] } else { [S, A, 7, T, E, 9, S, U, 9] });
        }
        heads.push(ids.len() + 1);
        ids.extend([S, A, 7, T, 7]);
        (ids, heads)
    }
    #[test]
    fn a_thought_keeps_its_checkpoint_past_replies_without_one() {
        let mut r = vec![true, true];
        r.extend([false; 9]);
        let (ids, heads) = thinking(&r);
        assert_eq!(thought_positions(&ids), heads[..2]);
        let at = ckpt_positions(&ids, 0, 4);
        assert!(at.contains(&heads[0]) && at.contains(&heads[1]));
        assert_eq!(at.len(), 6);
    }
    #[test]
    fn only_the_newest_thoughts() {
        let (ids, heads) = thinking(&[true; 9]);
        assert_eq!(thought_positions(&ids), heads[5..9]);
    }
    /// system block of `sys` tokens (two system turns), then a user turn and replies
    fn with_system(sys: usize) -> (Vec<u32>, usize) {
        let mut ids = vec![S, 3];
        ids.extend(std::iter::repeat(9).take(sys / 2));
        ids.extend([S, 3]);
        ids.extend(std::iter::repeat(9).take(sys - sys / 2));
        let anchor = ids.len() + 1;
        ids.extend([S, U, 9, S, A, 7, T, 9, E, S, U, 9, S, A, 7]);
        (ids, anchor)
    }
    #[test]
    fn anchor_after_the_system_block() {
        let (ids, a) = with_system(CKPT_ANCHOR_MIN + 100);
        assert_eq!(anchor_position(&ids), Some(a));
        assert!(ckpt_positions(&ids, 0, 4).contains(&a));
        assert!(!ckpt_positions(&ids, a, 4).contains(&a), "not when it is fed already");
        let (short, _) = with_system(100);
        assert_eq!(anchor_position(&short), None, "a short system block gets none");
        assert_eq!(anchor_position(&[9, 9, 9]), None);
        // a compacted form (same system block, then a memory turn) diverges after the anchor
        let (mut b, ab) = with_system(CKPT_ANCHOR_MIN + 100);
        b.truncate(ab);
        b.extend([4, 4, 4, S, A, 7]);
        assert_eq!(anchor_position(&b), Some(a));
    }
    #[test]
    fn eviction_spares_the_anchor() {
        assert_eq!(ckpt_evict(&[3000, 20000, 30000, 40000, 50000], &[3000], 4), Some(1));
    }
    #[test]
    fn eviction_spares_the_thoughts() {
        assert_eq!(ckpt_evict(&[10, 20, 30, 40], &[10], 4), None);
        assert_eq!(ckpt_evict(&[10, 20, 30, 40, 50], &[10], 4), Some(1));
        assert_eq!(ckpt_evict(&[10, 20, 30, 40, 50, 60], &[10, 20], 4), Some(2));
        assert_eq!(ckpt_evict(&[10, 20, 30, 40], &[], 4), Some(0));
    }
    #[test]
    fn short_prompts() {
        assert!(ckpt_positions(&[], 0, 4).is_empty());
        assert!(ckpt_positions(&[9, 9, 9], 0, 4).is_empty());
        let (ids, heads) = prompt(1);
        assert_eq!(ckpt_positions(&ids, 0, 4), heads);
    }
    /// The case it is for: with k thoughts kept, the reply edited at the next step is k+1 back and must still be held.
    #[test]
    fn covers_the_reply_that_loses_its_thought() {
        for k in 1..=3 {
            let (ids, heads) = prompt(10);
            assert!(ckpt_positions(&ids, 0, 4).contains(&heads[10 - k]), "k={k}");
        }
    }
}

#[derive(Clone, Debug)]
struct Req {
    max_new: usize,
    temperature: f32,
    top_p: f32,
    top_k: usize,
    min_p: f32,
    seed: u64,
    pen_repeat: f32,
    pen_freq: f32,
    pen_present: f32,
    pen_last_n: i64,
    pen_from: i64,
    prefill_only: bool,
    feed: usize,             // feed=N: read the prompt without an answer or a checkpoint; up to N new tokens go through decode windows
    feed_start: bool,        // start=1: a feed may replace the resident conversation (default: it only continues it)
    bias: Vec<(u32, f32)>,   // logit_bias=id:v,...: added to the logits before penalties; -100 bans (upstream parse_logit_bias)
    logprobs: i64,           // logprobs=K (0..20): an `LP` line after each `T` (-1: none)
    allowed: Vec<u32>,       // allowed=a,b,...: the LP line lists these ids instead of the top K
    mtp_depth: Option<usize>, // Q6F-D: mtp_depth=N (0 = no drafts) for this request (default: the engine's)
    mtp_min: Option<f32>,     // Q6F-D: mtp_min=F chain cut for this request
    lenient: Option<f32>,     // T043: lenient=F also keep a draft the model rates at least F x its top token (lossy; default 0.3, 0 = exact)
    spec: Option<bool>,       // T035: spec=0/1 drafts drawn from the drafter's distribution (sampled requests)
    draft_t: Option<f32>,     // T035: draft_t=F temperature factor of that distribution
    copy: Option<bool>,       // AQ3: copy=0/1 drafts copied from the text
    emb_file: Option<String>, // V1: GENI's embeddings file (pictures)
    img_keys: Vec<u64>,       // V1: img_keys=HEX,...: the server's key of each picture (prompt order)
    ids: Vec<u32>,
}

impl Req {
    fn has_penalty(&self) -> bool {
        self.pen_repeat != 1.0 || self.pen_freq != 0.0 || self.pen_present != 0.0
    }
    fn greedy(&self) -> bool {
        self.temperature <= 0.0
    }
    /// the logits must be changed before the pick (penalties, bias)
    fn edits_logits(&self) -> bool {
        self.has_penalty() || !self.bias.is_empty()
    }
    /// the device argmax path (no logits on the host) serves this request
    fn fast(&self) -> bool {
        self.greedy() && !self.edits_logits() && self.logprobs < 0
    }
}

/// upstream `parse_logit_bias`: id:value pairs, ids in the vocabulary and unique, values in -100..100 (-100 = never)
fn parse_bias(v: &str) -> Result<Vec<(u32, f32)>, String> {
    let mut out: Vec<(u32, f32)> = vec![];
    for kv in v.split(',') {
        let (i, b) = kv.split_once(':').ok_or("logit_bias: expected id:value,...")?;
        let i: u32 = i.parse().map_err(|_| "logit_bias: invalid token id")?;
        let b: f32 = b.parse().map_err(|_| "logit_bias: invalid value")?;
        if i as usize >= lang().vocab || out.iter().any(|x| x.0 == i) {
            return Err("logit_bias: id outside the vocabulary or duplicated".into());
        }
        if !b.is_finite() || !(-100.0..=100.0).contains(&b) {
            return Err("logit_bias: invalid value (expected -100..100)".into());
        }
        out.push((i, if b == -100.0 { f32::NEG_INFINITY } else { b }));
    }
    if out.iter().filter(|x| x.1 == f32::NEG_INFINITY).count() == lang().vocab {
        return Err("logit_bias bans the entire vocabulary".into());
    }
    Ok(out)
}

/// upstream `emit_lp_line`: the emitted token's log-probability under the raw logits (before bias, penalties and
/// temperature), then the top K ids (or the `allowed` ids) with theirs
fn lp_line(row: &[f32], token: u32, k: i64, allowed: &[u32]) -> String {
    let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = mx + row.iter().map(|&v| (v as f64 - mx).exp()).sum::<f64>().ln();
    let mut s = format!("LP {:.6}", row[token as usize] as f64 - lse);
    if !allowed.is_empty() {
        for &id in allowed {
            if id != token && (id as usize) < row.len() {
                s += &format!(" {id}:{:.6}", row[id as usize] as f64 - lse);
            }
        }
    } else if k > 0 {
        let mut ord: Vec<u32> = (0..row.len() as u32).collect();
        let kk = (k as usize).min(row.len());
        ord.select_nth_unstable_by(kk - 1, |&a, &b| row[b as usize].total_cmp(&row[a as usize]).then(a.cmp(&b)));
        ord.truncate(kk);
        ord.sort_by(|&a, &b| row[b as usize].total_cmp(&row[a as usize]).then(a.cmp(&b)));
        for id in ord {
            s += &format!(" {id}:{:.6}", row[id as usize] as f64 - lse);
        }
    }
    s
}

fn parse_gen(line: &str) -> Result<Req, String> {
    let w: Vec<&str> = line.split_whitespace().collect();
    let geni = w.first() == Some(&"GENI");
    if w.len() < if geni { 4 } else { 3 } || !(w[0] == "GEN" || geni) {
        return Err("expected: GEN <max_new> [key=value ...] <ids> or GENI <max_new> [key=value ...] <file> <ids>".into());
    }
    // GENI: the embeddings file is the token before the ids (upstream: the first token without '=')
    let keys_end = if geni { w.len() - 2 } else { w.len() - 1 };
    let mut r = Req {
        max_new: w[1].parse().map_err(|_| "bad max_new")?,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 64,
        min_p: 0.0,
        seed: 0,
        pen_repeat: 1.0,
        pen_freq: 0.0,
        pen_present: 0.0,
        pen_last_n: 64,
        pen_from: -1,
        prefill_only: false,
        feed: 0,
        feed_start: false,
        bias: vec![],
        logprobs: -1,
        allowed: vec![],
        mtp_depth: None,
        mtp_min: None,
        lenient: None,
        spec: None,
        draft_t: None,
        copy: None,
        emb_file: if geni { Some(w[w.len() - 2].to_string()) } else { None },
        img_keys: vec![],
        ids: vec![],
    };
    for kv in &w[2..keys_end] {
        let (k, v) = kv.split_once('=').ok_or(format!("bad key {kv}"))?;
        let f = || v.parse::<f64>().map_err(|_| format!("bad value {kv}"));
        match k {
            "temperature" => r.temperature = f()? as f32,
            "top_p" => r.top_p = f()? as f32,
            "top_k" => {
                let t = f()? as i64;
                r.top_k = if t <= 0 || t > 64 { 64 } else { t as usize };
            }
            "min_p" => r.min_p = f()? as f32,
            "seed" => r.seed = v.parse().map_err(|_| format!("bad value {kv}"))?,
            "penalty_repeat" => r.pen_repeat = f()? as f32,
            "penalty_freq" => r.pen_freq = f()? as f32,
            "penalty_present" => r.pen_present = f()? as f32,
            "penalty_last_n" => r.pen_last_n = f()? as i64,
            "pen_from" => r.pen_from = f()? as i64,
            "prefill" => r.prefill_only = f()? != 0.0,
            "start" => r.feed_start = f()? != 0.0,
            "feed" => {
                r.feed = f()?.max(0.0) as usize;
                r.prefill_only |= r.feed > 0;
            }
            "image" => return Err("image: this engine takes pictures as GENI embeddings (strata-vision), not image= paths".into()),
            "img_keys" => {
                for h in v.split(',').filter(|h| !h.is_empty()) {
                    r.img_keys.push(u64::from_str_radix(h, 16).map_err(|_| format!("bad value {kv}"))?);
                }
            }
            "logprobs" => {
                let k = v.parse().map_err(|_| "logprobs: expected an integer in 0..20")?;
                if !(0..=20).contains(&k) {
                    return Err("logprobs: 0..20".into());
                }
                r.logprobs = k;
            }
            "allowed" => {
                for t in v.split(',').filter(|t| !t.is_empty()) {
                    r.allowed.push(t.parse().map_err(|_| format!("bad value {kv}"))?);
                }
            }
            "logit_bias" => r.bias = parse_bias(v)?,
            "mtp_depth" => r.mtp_depth = Some((f()? as usize).min(7)),
            "mtp_min" => r.mtp_min = Some(f()? as f32),
            "lenient" => r.lenient = Some(f()? as f32),
            "spec" => r.spec = Some(f()? != 0.0),
            "copy" => r.copy = Some(f()? != 0.0),
            "draft_t" => r.draft_t = Some((f()? as f32).max(0.05)),
            "hold" => return Err("hold: not supported by strata-wm (READY does not offer it)".into()),
            // hints only (the conversation checkpoint, the shared-prefix pin, the speed-projection vector): no effect on
            // what is computed here, so accepted and ignored
            "ckpt" | "pin" | "cvec" => {}
            // not ours: the template is Python-side; tuning keys of other engines
            "thinking" | "pcie_frac" | "spec_min_p" | "prefill_pipe" | "loop_passes" | "loop_cd_omega" | "loop_cd_thinking" => {}
            _ => return Err(format!("unsupported key {k}")),
        }
    }
    for s in w[w.len() - 1].split(',').filter(|s| !s.is_empty()) {
        let t: u32 = s.parse().map_err(|_| "bad token id list")?;
        if t as usize >= lang().vocab {
            return Err(format!("token id {t} out of range"));
        }
        r.ids.push(t);
    }
    if r.ids.is_empty() {
        return Err("empty prompt".into());
    }
    Ok(r)
}

/// splitmix64: the request's random stream (seed 0: from the clock)
/// llama-style penalties over the window of the sequence so far (upstream `apply_penalties`)
fn apply_penalties(lg: &mut [f32], q: &Req, seq: &[u32]) {
    if !q.has_penalty() || q.pen_last_n == 0 {
        return;
    }
    let n = seq.len() as i64;
    let mut lo = if q.pen_last_n < 0 { 0 } else { (n - q.pen_last_n).max(0) };
    if q.pen_from >= 0 {
        lo = lo.max(q.pen_from.min(n));
    }
    let mut c: Vec<u32> = seq[lo as usize..].to_vec();
    c.sort_unstable();
    let mut a = 0;
    while a < c.len() {
        let mut b = a;
        while b < c.len() && c[b] == c[a] {
            b += 1;
        }
        let x = &mut lg[c[a] as usize];
        if q.pen_repeat != 1.0 {
            *x = if *x > 0.0 { *x / q.pen_repeat } else { *x * q.pen_repeat };
        }
        *x -= q.pen_freq * (b - a) as f32 + q.pen_present;
        a = b;
    }
}

/// The request's distribution over the next token (upstream `pick`): greedy = the first maximum with probability 1;
/// sampling = the top-k (<= 64, by logit, ties by index), softmax(/T), the min-p and top-p cuts (the crossing token is
/// kept), renormalised. Returns (token, probability), most likely first.
fn dist(lg_in: &[f32], q: &Req, seq: &[u32]) -> Vec<(u32, f64)> {
    let mut owned;
    let lg: &[f32] = if q.edits_logits() {
        owned = lg_in.to_vec();
        for &(i, b) in &q.bias {
            owned[i as usize] += b;
        }
        apply_penalties(&mut owned, q, seq);
        &owned
    } else {
        lg_in
    };
    if q.greedy() {
        let mut best = 0;
        for i in 1..lg.len() {
            if lg[i] > lg[best] {
                best = i;
            }
        }
        return vec![(best as u32, 1.0)];
    }
    dist_top(&host_topk(lg, q.top_k.clamp(1, 64)), q)
}

/// The top-k of a logits row by value, ties by lower index (`cu::topk_rows` + `cu::topk_merge` return the same).
fn host_topk(lg: &[f32], k: usize) -> Vec<(f32, u32)> {
    let mut top: Vec<(f32, u32)> = Vec::with_capacity(k + 1);
    for (i, &x) in lg.iter().enumerate() {
        if top.len() == k && !(x > top[k - 1].0) {
            continue;
        }
        let mut p = if top.len() < k {
            top.push((x, i as u32));
            top.len() - 1
        } else {
            k - 1
        };
        while p > 0 && top[p - 1].0 < x {
            top[p] = top[p - 1];
            p -= 1;
        }
        top[p] = (x, i as u32);
    }
    top
}

/// `dist` after the top-k: softmax(/T) over the top-k (most likely first), then the min-p and top-p cuts.
fn dist_top(top: &[(f32, u32)], q: &Req) -> Vec<(u32, f64)> {
    sample::dist(top, &sample::Cut { temperature: q.temperature, top_k: top.len(), top_p: q.top_p, min_p: q.min_p })
}

/// RC2-G2: device top-k size for a request: its top-k (1 when greedy), plus the ids its edits touch and one, at most 128.
fn dev_k(q: &Req, seq: &[u32]) -> usize {
    let k = if q.greedy() { 1 } else { q.top_k.clamp(1, 64) };
    // + 1: with every edited id listed, the k-th unedited one must sit strictly above the last listed value
    (k + if q.edits_logits() { edit_ids(q, seq).len() + 1 } else { 0 }).min(wm_engine::TOPK_MAX)
}

/// How far below the best logit a token can be and still be drawn: below min-p nothing counts, unless something else than the kept tokens does (0: no such limit).
fn near(q: &Req) -> f32 {
    if q.greedy() || !(q.min_p > 0.0) || q.top_p < 1.0 || q.edits_logits() || q.logprobs >= 0 {
        return 0.0;
    }
    // a thousandth more for the rounding of the comparison in `sample::dist`
    -q.min_p.ln() * q.temperature + 1e-3
}

/// The ids `dist`'s edits touch (bias ids, then penalty-window ids with their counts, as `apply_penalties` groups them).
fn edit_ids(q: &Req, seq: &[u32]) -> Vec<u32> {
    let mut v: Vec<u32> = q.bias.iter().map(|b| b.0).collect();
    v.extend(pen_counts(q, seq).iter().map(|x| x.0));
    v.sort_unstable();
    v.dedup();
    v
}

/// `apply_penalties`'s (id, occurrences) over its window, ascending ids (empty when it changes nothing).
fn pen_counts(q: &Req, seq: &[u32]) -> Vec<(u32, usize)> {
    if !q.has_penalty() || q.pen_last_n == 0 {
        return vec![];
    }
    let n = seq.len() as i64;
    let mut lo = if q.pen_last_n < 0 { 0 } else { (n - q.pen_last_n).max(0) };
    if q.pen_from >= 0 {
        lo = lo.max(q.pen_from.min(n));
    }
    let mut c: Vec<u32> = seq[lo as usize..].to_vec();
    c.sort_unstable();
    let mut out = vec![];
    let mut a = 0;
    while a < c.len() {
        let mut b = a;
        while b < c.len() && c[b] == c[a] {
            b += 1;
        }
        out.push((c[a], b - a));
        a = b;
    }
    out
}

/// RC2-G2: `dist` from the device top-K (value descending, ties by lower index) of the raw logits, or None when it
/// cannot decide exactly. With edits (bias, penalties) every edit must only lower a logit (bias <= 0, repeat >= 1,
/// frequency / presence >= 0): the listed values are edited with `dist`'s own expressions in its order, and the result
/// stands when the request's k-th edited value is strictly above the K-th raw value (every unlisted logit, edited or
/// not, is at most that).
fn top_dist(t: &[(f32, u32)], q: &Req, seq: &[u32]) -> Option<Vec<(u32, f64)>> {
    let k = if q.greedy() { 1 } else { q.top_k.clamp(1, 64) };
    if !q.edits_logits() {
        return if q.greedy() { Some(vec![(t[0].1, 1.0)]) } else { Some(dist_top(&t[..t.len().min(k)], q)) };
    }
    if q.bias.iter().any(|b| !(b.1 <= 0.0)) || (q.has_penalty() && !(q.pen_repeat >= 1.0 && q.pen_freq >= 0.0 && q.pen_present >= 0.0)) {
        return None;
    }
    if t.len() <= k {
        return None;
    }
    let floor = t[t.len() - 1].0;
    let pc = pen_counts(q, seq);
    let mut ed: Vec<(f32, u32)> = t
        .iter()
        .map(|&(raw, id)| {
            let mut x = raw;
            for &(i, b) in &q.bias {
                if i == id {
                    x += b;
                }
            }
            if let Ok(j) = pc.binary_search_by_key(&id, |p| p.0) {
                if q.pen_repeat != 1.0 {
                    x = if x > 0.0 { x / q.pen_repeat } else { x * q.pen_repeat };
                }
                x -= q.pen_freq * pc[j].1 as f32 + q.pen_present;
            }
            (x, id)
        })
        .collect();
    if ed.iter().any(|x| x.0.is_nan()) {
        return None;
    }
    ed.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
    if !(ed[k - 1].0 > floor) {
        return None;
    }
    if q.greedy() {
        return Some(vec![(ed[0].1, 1.0)]);
    }
    Some(dist_top(&ed[..k], q))
}

/// T035: sampled requests draw their drafts from the drafter's own distribution, cut as the request cuts the model's
/// instead of always proposing its most likely token (accepted with the model's probability of it). Exact either way. On from
/// temperature 0.95 (T036: +3% there, nothing at 0.7); `WM_SPEC_SAMPLE=0` / `1`: never / always.
fn spec_sample(temperature: f32) -> bool {
    static V: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    V.get_or_init(|| std::env::var("WM_SPEC_SAMPLE").ok().map(|v| v != "0")).unwrap_or(temperature >= 0.95)
}
/// Whether a request's drafts are drawn.
fn drawn_drafts(q: &Req) -> bool {
    !q.greedy() && q.spec.unwrap_or_else(|| spec_sample(q.temperature))
}
/// T035: the requests that drafts are drawn as, the server's own (`Drafts`) and those the engine makes inside its windows: the request's cuts, its temperature scaled by `draft_t` or
/// WM_DRAFT_T. What the engine draws is kept most often from a slightly sharper distribution than the drafter's own (NM113).
fn drafts_as(q: &Req, inside: bool) -> (Option<Req>, Option<Req>) {
    static DT: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    let r = drawn_drafts(q).then(|| Req { temperature: q.temperature * q.draft_t.unwrap_or_else(|| envf_once(&DT, "WM_DRAFT_T", if inside { 0.8 } else { 1.0 })), ..q.clone() });
    if inside { (None, r) } else { (r, None) }
}
/// T043: the lossy acceptance threshold of requests that name none (`WM_SPEC_LENIENT`, 0: exact).
fn lenient_default() -> f32 {
    static LN: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    // 0.3 is the owner's decision for the RTX line; the P5000 line samples exactly unless asked
    envf_once(&LN, "WM_SPEC_LENIENT", if wm_engine::after_pascal() { 0.3 } else { 0.0 })
}
fn envf_once(v: &'static std::sync::OnceLock<f32>, name: &str, d: f32) -> f32 {
    *v.get_or_init(|| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(d))
}
/// Row r of the last head (the window's when `win`) as the request samples from it.
fn row_dist(en: &AnyEngine, st: &mut AnyState, q: &Req, row: &wm_engine::TopRow, win: bool, r: usize, seq: &[u32]) -> Result<Vec<(u32, f64)>, String> {
    Ok(match row {
        wm_engine::TopRow::Top(t) => match top_dist(t, q, seq) {
            Some(d) => d,
            None => dist(&en.logits_row(st, win, r)?, q, seq),
        },
        wm_engine::TopRow::Full(lg) => dist(lg, q, seq),
    })
}
/// T043: what lossy acceptance did over a request.
#[derive(Default)]
struct Lenient {
    pos: usize,
    fired: usize,
    tv: f64,
}
/// How a request's drafts are verified (the foreground's requests and, T050, background jobs).
/// One request's part in a window of two: `win` = its last token and copied drafts, or with `own` > 0 that many of the drafter's to come, which are added.
struct Half<'x> {
    spec: &'x Spec<'x>,
    st: &'x mut AnyState,
    win: &'x mut Vec<u32>,
    own: usize,
    seq: &'x [u32],
    /// the distributions `win`'s drafts were drawn from, if they were
    qd: &'x [Vec<(u32, f64)>],
    rng: &'x mut Rng,
    ln: &'x mut Lenient,
}
struct Spec<'a> {
    q: &'a Req,
    fast: bool,
    dev_top: bool,
    /// logits rows are wanted back (logprobs)
    lp: bool,
    lenient: f64,
    /// temperature the drafts were drawn at (for `WM_SPEC_LOG`)
    draft_temp: f32,
    /// drafts that the engine makes inside its windows are drawn as this request draws (NM113); none: they are the drafter's best ones
    draws: Option<&'a Req>,
}
impl Spec<'_> {
    /// One window over `win` = the last token and its drafts (or, with `own` > 0, up to that many the engine drafts itself, which are added to `win`): the emitted tokens (accepted drafts, then the correction
    /// or bonus token; cut after an EOS) and, with logprobs, their rows. The state is left holding `win[..tokens]`.
    /// `seq`: prompt and emitted tokens before this window (penalties); `qd`: the drawn drafts' distributions.
    #[allow(clippy::too_many_arguments)]
    fn window(&self, en: &AnyEngine, st: &mut AnyState, win: &mut Vec<u32>, own: usize, seq: &[u32], qd_all: &[Vec<(u32, f64)>], rng: &mut Rng, ln: &mut Lenient, spec_log: &mut Option<std::fs::File>, prof: &mut [f64; 4]) -> Result<(Vec<u32>, Vec<Vec<f32>>), String> {
        let q = self.q;
        let tf = Instant::now();
        let mut drawing = sample::Drawing::default();
        let (best, rows, trows) = if self.fast {
            let p = if own > 0 {
                let (w, p, _) = en.window_drafting(st, win[0], own, Want::Best, None)?;
                *win = w;
                p
            } else {
                en.forward_window_greedy(st, win)?
            };
            (p, vec![], vec![])
        } else {
            let kw = self.lists(seq, win.len(), own);
            if own > 0 {
                let mut choose = self.chooser(&mut drawing, rng);
                let by = if self.draws.is_some() { Some(&mut choose as wm_engine::nemo::Choose) } else { None };
                let (w, _, r) = en.window_drafting(st, win[0], own, if self.dev_top { Want::Top(kw, near(q)) } else { Want::All }, by)?;
                *win = w;
                if self.dev_top { (vec![], vec![], r) } else { (vec![], r.into_iter().filter_map(|r| if let wm_engine::TopRow::Full(l) = r { Some(l) } else { None }).collect(), vec![]) }
            } else if self.dev_top { (vec![], vec![], en.forward_window_topk(st, win, kw, near(q))?) } else { (vec![], en.forward_window_pending(st, win)?, vec![]) }
        };
        prof[0] += if self.fast { 0.0 } else { tf.elapsed().as_secs_f64() * 1e3 };
        let qd_all = if drawing.from.is_empty() { qd_all } else { &drawing.from[..] };
        self.judge(en, st, win, best, rows, trows, seq, qd_all, rng, ln, spec_log, prof)
    }
    /// How many likely tokens each row of a window needs: the penalty window grows by up to win.len() - 1 accepted drafts within the window.
    fn lists(&self, seq: &[u32], rows: usize, own: usize) -> usize {
        if self.dev_top { (dev_k(self.q, seq) + if self.q.has_penalty() { rows.max(own + 1) } else { 0 }).min(wm_engine::TOPK_MAX) } else { 0 }
    }
    /// Draws the drafts of a window.
    fn chooser<'x>(&'x self, drawing: &'x mut sample::Drawing, rng: &'x mut Rng) -> impl FnMut(&[(f32, u32)], f32) -> (Option<u32>, bool) + 'x {
        let q = self.q;
        move |top, best| drawing.next(dist_top(&top[..top.len().min(q.top_k.clamp(1, 64))], self.draws.unwrap_or(q)), best, rng)
    }
    /// One window for two requests (NM126), each as in `window`; the tokens each emits. Neither may want logprobs.
    fn joint(en: &AnyEngine, a: Half, b: Half) -> Result<[Vec<u32>; 2], String> {
        let (mut da, mut db) = (sample::Drawing::default(), sample::Drawing::default());
        if !en.drafts_inside() {
            // AQ4: Qwen4, whose drafts are all there already
            let k = |h: &Half| if h.spec.fast { 0 } else { h.spec.lists(h.seq, h.win.len(), 0) };
            let (ka, kb) = (k(&a), k(&b));
            let [x, y] = en.window_two(a.st, a.win, ka, b.st, b.win, kb)?;
            let one = |h: Half, (best, rows)| h.spec.judge(en, h.st, h.win, best, vec![], rows, h.seq, h.qd, h.rng, h.ln, &mut None, &mut [0f64; 4]).map(|r| r.0);
            return Ok([one(a, x)?, one(b, y)?]);
        }
        let want = |h: &Half| if h.spec.fast { Want::Best } else { Want::Top(h.spec.lists(h.seq, h.win.len(), h.own), near(h.spec.q)) };
        let (wa, wb) = (want(&a), want(&b));
        let [x, y] = {
            let (mut ca, mut cb) = (a.spec.chooser(&mut da, a.rng), b.spec.chooser(&mut db, b.rng));
            let ba = if a.spec.draws.is_some() && a.own > 0 { Some(&mut ca as wm_engine::nemo::Choose) } else { None };
            let bb = if b.spec.draws.is_some() && b.own > 0 { Some(&mut cb as wm_engine::nemo::Choose) } else { None };
            en.windows_drafting(Wish { st: &mut *a.st, given: a.win, drafts: a.own, want: wa, by: ba }, Wish { st: &mut *b.st, given: b.win, drafts: b.own, want: wb, by: bb })?
        };
        let mut out = [vec![], vec![]];
        for (o, (h, (d, (w, best, rows)))) in out.iter_mut().zip([(a, (da, x)), (b, (db, y))].into_iter()) {
            *h.win = w;
            *o = h.spec.judge(en, h.st, h.win, best, vec![], rows, h.seq, &d.from, h.rng, h.ln, &mut None, &mut [0f64; 4])?.0;
        }
        Ok(out)
    }
    /// What a window emits: `best`, or `rows` or `trows`, are what its rows say of the next token.
    #[allow(clippy::too_many_arguments)]
    fn judge(&self, en: &AnyEngine, st: &mut AnyState, win: &[u32], best: Vec<u32>, rows: Vec<Vec<f32>>, trows: Vec<wm_engine::TopRow>, seq: &[u32], qd_all: &[Vec<(u32, f64)>], rng: &mut Rng, ln: &mut Lenient,
             spec_log: &mut Option<std::fs::File>, prof: &mut [f64; 4]) -> Result<(Vec<u32>, Vec<Vec<f32>>), String> {
        let (q, lenient) = (self.q, self.lenient);
        let mut toks: Vec<u32> = Vec::with_capacity(win.len());
        let mut rows_lp = vec![];
        if self.fast {
            let a = win[1..].iter().zip(&best).take_while(|(d, p)| d == p).count();
            toks.extend_from_slice(&best[..=a]);
        } else {
            let drafts = &win[1..];
            let th = Instant::now();
            prof[3] += win.len() as f64;
            // T117: only penalties read the sequence; a copy per window is 0.4 MB at 100K tokens
            let mut s2 = if q.has_penalty() { seq.to_vec() } else { vec![] };
            // T102: every row's distribution with the drafts' own (one JSON line per window), for offline policy studies
            if let (Some(f), true) = (spec_dump(), !qd_all.is_empty()) {
                let mut s3 = seq.to_vec();
                let mut p = vec![];
                for i in 0..win.len() {
                    p.push(if self.dev_top { row_dist(en, st, q, &trows[i], true, i, &s3)? } else { dist(&rows[i], q, &s3) });
                    s3.extend(drafts.get(i));
                }
                let js = |v: &[(u32, f64)]| v.iter().map(|x| format!("[{},{:.6}]", x.0, x.1)).collect::<Vec<_>>().join(",");
                let all = |v: &[Vec<(u32, f64)>]| v.iter().map(|d| format!("[{}]", js(d))).collect::<Vec<_>>().join(",");
                let _ = writeln!(f.lock().unwrap(), "{{\"x\":{drafts:?},\"c\":{:?},\"p\":[{}],\"q\":[{}]}}", CONF.lock().unwrap(), all(&p), all(&qd_all[..drafts.len()]));
            }
            for i in 0..win.len() {
                let d = if self.dev_top { row_dist(en, st, q, &trows[i], true, i, &s2)? } else { dist(&rows[i], q, &s2) };
                if i < drafts.len() {
                    let pd = d.iter().find(|x| x.0 == drafts[i]).map_or(0.0, |x| x.1);
                    let qd = qd_all.get(i);
                    let qx = qd.map_or(1.0, |q| q.iter().find(|x| x.0 == drafts[i]).map_or(1.0, |x| x.1));
                    let mut ok = rng.uniform() * qx < pd;
                    if lenient > 0.0 {
                        // T043: kept whatever the draw when the model rates it near its own top token; the emitted
                        // token's distribution is then the draft alone: total variation 1 - p(draft) against exact
                        let pmax = d.iter().fold(0.0f64, |m, x| m.max(x.1 as f64));
                        ln.pos += 1;
                        if pd as f64 >= lenient * pmax {
                            ln.tv += 1.0 - pd as f64;
                            if !ok {
                                ln.fired += 1;
                            }
                            ok = true;
                        }
                    }
                    if let (Some(f), Some(q)) = (spec_log.as_mut(), qd) {
                        let both: f64 = d.iter().map(|&(t, a)| a.min(q.iter().find(|x| x.0 == t).map_or(0.0, |x| x.1))).sum();
                        let top = q.first().map_or(0, |x| x.0);
                        let ptop = d.iter().find(|x| x.0 == top).map_or(0.0, |x| x.1);
                        let _ = writeln!(f, "{i} {} {qx:.4} {:.4} {pd:.4} {both:.4} {ptop:.4} {} {:.3}", drafts.len(), q[0].1, ok as u8, self.draft_temp);
                    }
                    if ok {
                        toks.push(drafts[i]);
                        if q.has_penalty() {
                            s2.push(drafts[i]);
                        }
                        continue;
                    }
                    toks.push(match qd {
                        Some(q) => draw_rest(&d, q, rng),
                        None => draw(&d, rng, Some(drafts[i])),
                    });
                    break;
                }
                toks.push(draw(&d, rng, None));
            }
            prof[1] += th.elapsed().as_secs_f64() * 1e3;
            if self.lp {
                rows_lp = rows.into_iter().take(toks.len()).collect();
            }
        }
        // an EOS ends the window there: keep only the rows that produced the emitted tokens
        let cut = toks.iter().position(|t| lang().eos.contains(t)).map_or(toks.len(), |j| j + 1);
        toks.truncate(cut);
        en.window_accept(st, toks.len())?;
        Ok((toks, rows_lp))
    }
}
/// T102: `WM_SPEC_DUMP=<file>`; CONF: the drafter's top probability behind each draft of the next window.
static CONF: std::sync::Mutex<Vec<f32>> = std::sync::Mutex::new(vec![]);
fn spec_dump() -> Option<&'static std::sync::Mutex<std::fs::File>> {
    static F: std::sync::OnceLock<Option<std::sync::Mutex<std::fs::File>>> = std::sync::OnceLock::new();
    F.get_or_init(|| std::env::var("WM_SPEC_DUMP").ok().and_then(|p| std::fs::OpenOptions::new().create(true).append(true).open(p).ok()).map(std::sync::Mutex::new)).as_ref()
}
/// Window sizes for copied drafts that emit no more than `room` tokens.
fn copy_rows(en: &AnyEngine, room: usize) -> &'static [usize] {
    let v = en.copy_rows();
    &v[..v.iter().take_while(|&&n| n <= room).count()]
}
/// How far a request's drafts go: at most `depth` per window; the chain ends once the product of the drafter's top probabilities falls
/// below `min_p` or, with `rule`, where `StopRule` ends it.
#[derive(Clone, Copy)]
struct Limits {
    depth: usize,
    min_p: f32,
    rule: bool,
}
impl Limits {
    /// `drawn`: the request's drafts are drawn (T035); `depth`, `min_p`: the engine's settings. What a request names itself always counts.
    fn of(q: &Req, drawn: bool, depth: usize, min_p: f32) -> Self {
        static MS: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
        static RULE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static DEPTH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let ms = *MS.get_or_init(|| std::env::var("WM_MTP_MIN_S").ok().and_then(|v| v.parse().ok()));
        // T110: from sm_70 on (its thresholds follow the cost of a window row there); `WM_MTP_RULE=0` or a cut set by hand: the plain cut
        let rule = drawn && q.mtp_min.is_none() && *RULE.get_or_init(|| std::env::var("WM_MTP_RULE").map_or_else(|_| ms.is_none() && wm_engine::after_pascal(), |v| v != "0"));
        let own = *DEPTH.get_or_init(|| std::env::var_os("WM_MTP_DEPTH").is_some());
        Limits {
            depth: q.mtp_depth.unwrap_or(if rule && !own { 7 } else { depth }),
            min_p: q.mtp_min.unwrap_or(if rule { 0.0 } else if drawn { ms.unwrap_or(0.9) } else { min_p }),
            rule,
        }
    }
}
/// T110: when to stop drafting for a sampled request. A draft joins the window only if the predicted chance that it is reached and kept is at
/// least `KEEP` (the first always does); another drafter pass runs only if the chance to reach its draft is at least `MORE`. Fitted offline on
/// 8,057 recorded windows of 72 replies (T 1, top-k 20, top-p 0.95): bench/dflash/rule.py with FEATS=logp.
struct StopRule {
    /// drafts so far, and the predicted chance that all of them are kept
    n: usize,
    reach: f64,
    f: [f64; 4],
}
impl Default for StopRule {
    fn default() -> Self {
        StopRule { n: 0, reach: 1.0, f: [0.0; 4] }
    }
}
impl StopRule {
    const KEEP: f64 = 0.25;
    const MORE: f64 = 0.55;
    /// Chance that a draft is kept, before its token is drawn: 1, logit of the drafter's top probability, first draft, draft / 6.
    const F: [f64; 4] = [-0.5065, 0.4315, 0.4373, -0.6819];
    /// And after: the same, then the log of the token's share of the distribution it was drawn from and whether it is the most likely one.
    const G: [f64; 6] = [0.0137, 0.3843, 0.4415, -0.6669, 0.3477, -0.2684];
    fn chance(w: &[f64], f: &[f64]) -> f64 {
        1.0 / (1.0 + (-w.iter().zip(f).map(|(a, b)| a * b).sum::<f64>()).exp())
    }
    /// `c`: the drafter's top probability over its whole vocabulary.
    fn keep(&mut self, c: f32) -> bool {
        let c = (c as f64).min(0.9999);
        self.f = [1.0, (c.max(1e-4) / (1.0 - c)).ln(), (self.n == 0) as u8 as f64, self.n as f64 / 6.0];
        self.n == 0 || self.reach * Self::chance(&Self::F, &self.f) >= Self::KEEP
    }
    /// The draft `keep` let in is token `t` of `d`: whether another pass pays.
    fn more(&mut self, d: &[(u32, f64)], t: u32) -> bool {
        let top = d.iter().fold(0.0f64, |m, x| m.max(x.1));
        let qt = d.iter().find(|x| x.0 == t).map_or(1e-9, |x| x.1).max(1e-9);
        let [a, b, c, e] = self.f;
        self.n += 1;
        self.reach *= Self::chance(&Self::G, &[a, b, c, e, qt.ln(), (qt >= top - 1e-9) as u8 as f64]);
        self.reach >= Self::MORE
    }
}
/// The next window's drafts; for a sampled request also the distribution each was drawn from.
#[derive(Default)]
struct Drafts {
    toks: Vec<(u32, f32)>,
    qd: Vec<Vec<(u32, f64)>>,
    /// AQ3: copied from the text instead; the drafter has only followed
    copied: Vec<u32>,
}
impl Drafts {
    /// AQ3: `next`, or what `copier` gives, where it is worth more, for a window that may emit `room` tokens.
    #[allow(clippy::too_many_arguments)]
    fn next_or_copy(&mut self, en: &AnyEngine, st: &mut AnyState, win: &[u32], keep: usize, cur: u32, lim: Limits, by: Option<&Req>, rng: &mut Rng, copier: Option<&mut wm_engine::copy::Copier>, room: usize) -> Result<(), String> {
        self.copied = copier.map_or(vec![], |c| c.next(copy_rows(en, room)));
        if self.copied.is_empty() {
            return self.next(en, st, win, keep, cur, lim, by, rng);
        }
        self.toks.clear();
        self.qd.clear();
        en.mtp_follow(st, win, keep, cur)
    }
    /// `by`: the request when its drafts are drawn (T035), else the most likely tokens.
    #[allow(clippy::too_many_arguments)]
    fn next(&mut self, en: &AnyEngine, st: &mut AnyState, win: &[u32], keep: usize, cur: u32, lim: Limits, by: Option<&Req>, rng: &mut Rng) -> Result<(), String> {
        self.qd.clear();
        self.toks = match by {
            None => en.mtp_drafts(st, win, keep, cur, lim.depth, lim.min_p)?,
            Some(q) => {
                let qd = &mut self.qd;
                let mut rule = StopRule::default();
                let mut f = |top: &[(f32, u32)], c: f32| {
                    let d = dist_top(top, q);
                    // T110: whether the draft stays is decided before its token is drawn
                    if lim.rule && !rule.keep(c) {
                        return (None, false);
                    }
                    let t = draw(&d, rng, None);
                    let more = !lim.rule || rule.more(&d, t);
                    qd.push(d);
                    (Some(t), more)
                };
                en.mtp_drafts_by(st, win, keep, cur, lim.depth, lim.min_p, Some((q.top_k.clamp(1, 64), &mut f)))?
            }
        };
        if spec_dump().is_some() {
            *CONF.lock().unwrap() = self.toks.iter().map(|x| x.1).collect();
        }
        Ok(())
    }
}

enum Ctl {
    Line(String),
    Eof,
}

fn poll(rx: &mpsc::Receiver<Ctl>, pending: &mut VecDeque<String>, quit: &mut bool) -> bool {
    let mut stop = false;
    while let Ok(c) = rx.try_recv() {
        if std::env::var_os("WM_SERVE_TRACE").is_some() {
            if let Ctl::Line(l) = &c {
                eprintln!("[serve] poll: {}", l.chars().take(40).collect::<String>());
            }
        }
        match c {
            Ctl::Line(l) if l.trim() == "STOP" => stop = true,
            Ctl::Line(l) if l.trim() == "QUIT" => {
                *quit = true;
                stop = true;
            }
            Ctl::Line(l) => pending.push_back(l),
            Ctl::Eof => {
                *quit = true;
                stop = true;
            }
        }
    }
    stop
}

struct Out(std::io::Stdout);
impl Out {
    fn line(&mut self, s: &str) {
        let mut o = self.0.lock();
        let _ = writeln!(o, "{s}");
        let _ = o.flush();
    }
    fn lines(&mut self, v: &[String]) {
        let mut o = self.0.lock();
        for s in v {
            let _ = writeln!(o, "{s}");
        }
        let _ = o.flush();
    }
}

/// `WM_FG_FAULT=oom:N` (tests): the next N request attempts end as a failed device allocation.
fn fg_fault() -> Option<String> {
    static LEFT: std::sync::OnceLock<std::sync::atomic::AtomicUsize> = std::sync::OnceLock::new();
    let left = LEFT.get_or_init(|| {
        std::env::var("WM_FG_FAULT").ok().and_then(|v| v.strip_prefix("oom:").and_then(|n| n.parse().ok())).unwrap_or(0).into()
    });
    let o = std::sync::atomic::Ordering::Relaxed;
    #[allow(deprecated)] // `try_update` on newer toolchains
    left.fetch_update(o, o, |n| n.checked_sub(1)).ok().map(|_| "cuda error 2: out of memory (WM_FG_FAULT)".into())
}

struct Server<'a> {
    en: AnyEngine<'a>,
    st: Option<AnyState>,
    resident: Vec<u32>, // tokens fed into `st`
    /// V1: the pictures among `resident` (a picture's cells all hold the pad id: the prefix reuse compares these too)
    spans: Vec<crate::vision::Span>,
    /// V1: --vision given and the engine takes pictures
    vision: bool,
    pad: u32,
    /// Q6F-I1: checkpoints of `st` (oldest first, at most `ckpt_keep()`), each valid while `resident` keeps its prefix
    ckpts: Vec<wm_engine::TpCheckpoint>,
    max_ctx: usize,
    mtp: bool,
    depth: usize,
    chain_min: f32,
    rx: mpsc::Receiver<Ctl>,
    pending: VecDeque<String>,
    quit: bool,
    /// UR5K-41: a background piece between two tokens has met the end of the reply (STOP) among the lines
    halted: bool,
    /// R5K-3: the request being answered has given a token out
    started: bool,
    out: Out,
    /// SC-2: background sessions and jobs
    bg: bg::Bg,
}

impl Server<'_> {
    /// Non-blocking look at stdin during a request: true when the request should stop.
    fn poll_stop(&mut self) -> bool {
        std::mem::take(&mut self.halted) | poll(&self.rx, &mut self.pending, &mut self.quit)
    }

    fn fresh_state(&mut self) -> Result<(), String> {
        let kept = match self.st.as_mut() {
            Some(st) => self.en.reset(st)?, // T029
            None => false,
        };
        if !kept {
            self.st = None; // free the old state's buffers first
            self.st = Some(self.en.new_state_ctx(self.max_ctx)?);
        }
        self.resident.clear();
        self.spans.clear();
        self.ckpts.clear();
        Ok(())
    }

    /// R5K-3: a request that runs out of device memory does not end the engine. The conversation in the context is dropped (its state
    /// stopped in the middle of a step) with the parked ones, and the prompt is read again; a second time every idle session and
    /// the background jobs go too. After the third, or when part of the answer is out, the request alone fails.
    fn run_or_make_room(&mut self, q: Req) -> Result<(), String> {
        for round in 0.. {
            self.started = false;
            let m = match self.run(q.clone()) {
                Err(m) if wm_engine::is_oom(&m) => m,
                r => return r,
            };
            (self.st, self.resident, self.spans, self.ckpts) = (None, vec![], vec![], vec![]);
            let _ = self.en.sync();
            let gone = self.bg_drop_idle(round > 0);
            let again = !self.started && round < 2;
            eprintln!("[serve] {m}: the conversation in the context and {gone} idle ones are dropped; {}", if again { "reading the prompt again" } else { "the request fails" });
            if !again {
                self.out.line("ERR out of memory: the graphics cards had no room for this request; it can be sent again");
                return Ok(());
            }
        }
        unreachable!()
    }

    fn run(&mut self, q: Req) -> Result<(), String> {
        if let Some(m) = fg_fault() {
            return Err(m);
        }
        let t_req = Instant::now();
        self.halted = false;
        let n = q.ids.len();
        if n + 1 > self.max_ctx {
            self.out.line(&format!("ERR context: the prompt has {n} tokens, the context holds {}", self.max_ctx));
            return Ok(());
        }
        // V1: the request's pictures on their pad runs (rows, spans, the M-RoPE table of every reachable cell)
        let placed = match &q.emb_file {
            None => None,
            Some(_) if !self.vision => {
                self.out.line("ERR this engine was started without --vision");
                return Ok(());
            }
            Some(f) => {
                let cells = self.max_ctx.div_ceil(4) * 4;
                match crate::vision::read_sve(f).and_then(|p| crate::vision::place(&q.ids, self.pad, p, &q.img_keys, cells)) {
                    Ok(p) => Some(p),
                    Err(e) => {
                        self.out.line(&format!("ERR {e}"));
                        return Ok(());
                    }
                }
            }
        };
        let no_spans = vec![];
        let req_spans = placed.as_ref().map_or(&no_spans, |p| &p.spans);
        // SC-2: a background session that holds more of this prompt than the foreground becomes the foreground
        // (a job's session holds text only: it is used when the request's pictures all come after it)
        self.bg_take_lines();
        self.bg_new_request();
        self.bg_reserve_sync(); // SC144-11: the reserve held after a generation job expires here
        let adopted = self.bg_adopt(&q.ids, req_spans);
        // prefix reuse: continue when the prompt extends what the state holds (V1: pictures compare by key)
        let common = self.resident.iter().zip(&q.ids).take_while(|(a, b)| a == b).count();
        let common = crate::vision::common_cells(common, &self.spans, req_spans);
        let reuse = !self.resident.is_empty() && n > self.resident.len() && common == self.resident.len();
        // Q6F-I1: a prompt that leaves the fed tokens after a checkpoint rewinds to the latest checkpoint at or before
        // the divergence (at least one prompt row must follow it: the prompt pass rebuilds a paged state's pool)
        let ck = if reuse || self.st.is_none() || ckpt_off() {
            None
        } else {
            self.ckpts.iter().rposition(|c| c.pos <= common && c.pos + 1 < n)
        };
        eprintln!(
            "[serve] GEN prompt {n} max_new {} {} resident {} common {common} -> {}",
            q.max_new,
            if q.greedy() { "greedy".to_string() } else { format!("T={} top_k={} top_p={} min_p={}", q.temperature, q.top_k, q.top_p, q.min_p) },
            self.resident.len(),
            if adopted.is_some() { "adopt".to_string() } else if reuse { "resume".to_string() } else if let Some(i) = ck { format!("restore {}", self.ckpts[i].pos) } else { "fresh".to_string() }
        );
        if !reuse && !self.resident.is_empty() && std::env::var_os("WM_SERVE_TRACE").is_some() {
            let w = |v: &[u32]| v.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",");
            let lo = common.saturating_sub(4);
            eprintln!("[serve]   resident[{lo}..]: {}", w(&self.resident[lo..(common + 12).min(self.resident.len())]));
            eprintln!("[serve]   prompt[{lo}..]:   {}", w(&q.ids[lo..(common + 12).min(n)]));
        }
        if q.feed > 0 {
            if common == n && n <= self.resident.len() {
                // all of it is in the context already
                self.out.line(&format!("RESUME {n}"));
                self.out.line(&format!("DONE 0 {n} 0.0 0.0 length 0 0 {n} 0 0"));
                return Ok(());
            }
            if !reuse && ck.is_none() && !self.resident.is_empty() && !q.feed_start {
                self.out.line("ERR feed: not a continuation of the conversation in the context");
                return Ok(());
            }
        }
        if let Some(i) = ck {
            let t_r = Instant::now();
            let p = self.ckpts[i].pos;
            self.en.restore(self.st.as_mut().unwrap(), &self.ckpts[i])?;
            self.ckpts.truncate(i + 1);
            self.resident.truncate(p);
            crate::vision::truncate(&mut self.spans, p);
            eprintln!("[serve] checkpoint restored at {p} (common {common}) in {:.1} ms", t_r.elapsed().as_secs_f64() * 1e3);
        } else if !reuse || self.st.is_none() {
            // SC144-9: the conversation this request leaves is parked, not dropped, when it is worth keeping; a new
            // state that does not fit next to it costs the parked one, never the request
            self.bg_park(common);
            let mut r = self.fresh_state();
            while let Err(m) = r {
                if !self.bg_unpark() {
                    return Err(m);
                }
                r = self.fresh_state();
            }
        }
        if let Some(st) = self.st.as_mut() {
            self.en.fit(st, n)?;
        }
        let start = self.resident.len();
        if start > 0 {
            self.out.line(&format!("RESUME {start}"));
        }
        // V1: the positions (pictures: the request's table; text: the identity) and the picture rows of this prompt
        let req_spans = req_spans.clone();
        match placed {
            Some(p) => {
                eprintln!("[serve] GENI: {} picture(s), {} picture rows", p.spans.len(), p.rows.rows.len() / crate::vision::D);
                self.en.set_mrope(self.st.as_mut().unwrap(), Some(&p.table))?;
                self.en.set_images(self.st.as_mut().unwrap(), Some(p.rows))?;
            }
            None => self.en.set_mrope(self.st.as_mut().unwrap(), None)?,
        }
        let has_img = !req_spans.is_empty();
        // prefill: everything but the last prompt token in one engine call (C8c), PP lines and STOP between the
        // engine's chunks
        let mut st = self.st.take().unwrap();
        let mut fed = start;
        let mut cancelled = false;
        // Q6F-I1: the checkpoint position: just after the prompt's last <|im_start|> (the turn header the next request
        // repeats even when the template rewrites this turn), when it leaves at least one row for a second pass
        let cpos = if ckpt_off() || q.feed > 0 { vec![] } else { ckpt_positions(&q.ids, fed, ckpt_keep()) };
        let mut pieces = vec![];
        if fed + 1 < n {
            let mut a = fed;
            for p in cpos {
                pieces.push((a, p, true));
                a = p;
            }
            pieces.push((a, n - 1, false));
        }
        // T028: no picture cell among a..b (windows read token embeddings only)
        let pad = self.pad;
        let text_only = |a: usize, b: usize| !has_img || !q.ids[a..b].contains(&pad);
        // T028c: tokens held back for the window that also gives the first answer token
        let mut tail = 0usize;
        for (a, b, take_ck) in pieces {
            if cancelled {
                break;
            }
            let win = if b - a <= short_rows(&self.en) && text_only(a, b) && q.feed == 0 { self.en.short_window(&st) } else { None };
            if let Some(w) = win {
                let held = if b == n - 1 && tail_on() && q.logprobs < 0 && !q.prefill_only && q.max_new > 0 { (b - a).min(w - 1) } else { 0 };
                if b - held > a {
                    self.en.feed_rows(&mut st, &q.ids[a..b - held], q.ids[b - held], w)?;
                    self.resident.extend_from_slice(&q.ids[a..b - held]);
                }
                fed = b - held;
                tail = held;
                if take_ck {
                    let t_c = Instant::now();
                    if let Some(c) = self.en.checkpoint(&mut st)? {
                        while let Some(i) = ckpt_evict(&self.ckpts.iter().map(|c| c.pos).collect::<Vec<_>>(), &ckpt_kept(&q.ids), ckpt_keep()) {
                            self.ckpts.remove(i);
                        }
                        self.ckpts.push(c);
                        eprintln!("[serve] checkpoint at {fed} in {:.1} ms", t_c.elapsed().as_secs_f64() * 1e3);
                    }
                }
                cancelled = self.poll_stop();
                continue;
            }
            if reuse && q.feed >= b - a && !has_img {
                self.en.feed(&mut st, &q.ids[a..b], q.ids[b])?;
                self.resident.extend_from_slice(&q.ids[a..b]);
                fed = b;
                continue;
            }
            let (en, out, rx, pending, quit) = (&self.en, &mut self.out, &self.rx, &mut self.pending, &mut self.quit);
            let got = en.prefill_progress(&mut st, &q.ids[a..b], q.ids[b], &mut |k| {
                let ms = t_req.elapsed().as_secs_f64() * 1e3;
                out.line(&format!("PP {} {n} {ms:.0} {:.1}", a + k, (a + k - start) as f64 / (ms / 1e3).max(1e-9)));
                let stop = poll(rx, pending, quit);
                cancelled |= stop;
                !stop
            })?;
            self.resident.extend_from_slice(&q.ids[a..a + got]);
            fed = a + got;
            if let Some((t, blocks)) = en.given_up(&mut st) {
                eprintln!("[serve] a piece of {t} tokens at {fed} given up after {blocks} blocks");
            }
            if take_ck && fed == b && !cancelled {
                let t_c = Instant::now();
                if let Some(c) = self.en.checkpoint(&mut st)? {
                    while let Some(i) = ckpt_evict(&self.ckpts.iter().map(|c| c.pos).collect::<Vec<_>>(), &ckpt_kept(&q.ids), ckpt_keep()) {
                        self.ckpts.remove(i);
                    }
                    self.ckpts.push(c);
                    eprintln!("[serve] checkpoint at {fed} in {:.1} ms", t_c.elapsed().as_secs_f64() * 1e3);
                }
            }
        }
        // V1: the rows are in the KV now; the state holds the request's pictures up to what was fed
        if has_img {
            self.en.set_images(&mut st, None)?;
            self.spans = req_spans;
            crate::vision::truncate(&mut self.spans, self.resident.len());
        }
        if fed > start {
            let ms = t_req.elapsed().as_secs_f64() * 1e3;
            self.out.line(&format!("PP {fed} {n} {ms:.0} {:.1}", (fed - start) as f64 / (ms / 1e3).max(1e-9)));
            if !cancelled && self.poll_stop() {
                cancelled = true;
            }
        }
        if cancelled || q.prefill_only || q.max_new == 0 {
            let ms = t_req.elapsed().as_secs_f64() * 1e3;
            self.st = Some(st);
            let fin = if cancelled { "cancel" } else { "length" };
            self.out.line(&format!("DONE 0 {n} {ms:.1} 0.0 {fin} 0 0 {start} 0 0"));
            return Ok(());
        }
        let max_new = q.max_new.min(self.max_ctx - n);
        let fast = q.fast();
        let lp = q.logprobs >= 0;
        // RC2-G2: requests without logprobs select the top-k on the device (default; `WM_GPU_TOPK=0` reverts); edits are applied to
        // the selected values on the host, and a row the selection cannot decide exactly is downloaded whole
        let dev_top = !fast && !lp && std::env::var("WM_GPU_TOPK").as_deref() != Ok("0");
        let mut rng = Rng(if q.seed != 0 { q.seed } else { t_req.elapsed().as_nanos() as u64 ^ std::process::id() as u64 ^ 0x5eed });
        let mut seq: Vec<u32> = q.ids.clone(); // prompt + emitted (penalty window)
        // the last prompt token: the first emitted token
        let last = q.ids[n - 1];
        let mut rows_lp: Vec<Vec<f32>> = vec![]; // with logprobs: the logits row of each token about to be emitted
        // G0: `WM_SERVE_PROF=1`: decode time split into engine calls returning logits (incl. the download) and host
        // sampling, written to stderr at the end of the request
        let mut prof = [0f64; 4]; // forward+download ms, host dist/draw ms, drafter ms, logits rows
        // the window that ends the prompt (its rows go to the drafter with the first draft)
        let head: Vec<u32> = q.ids[n - 1 - tail..].to_vec();
        let first = if tail > 0 {
            let t = if fast {
                *self.en.forward_window_greedy(&mut st, &head)?.last().unwrap()
            } else if dev_top {
                let r = self.en.forward_window_topk(&mut st, &head, dev_k(&q, &seq), near(&q))?;
                draw(&row_dist(&self.en, &mut st, &q, &r[tail], true, tail, &seq)?, &mut rng, None)
            } else {
                let r = self.en.forward_window_pending(&mut st, &head)?;
                draw(&dist(&r[tail], &q, &seq), &mut rng, None)
            };
            self.en.window_accept(&mut st, head.len())?;
            self.resident.extend_from_slice(&head[..tail]);
            t
        } else if fast {
            self.en.forward_greedy(&mut st, last)?
        } else if dev_top {
            let r = self.en.forward_topk(&mut st, last, dev_k(&q, &seq))?;
            draw(&row_dist(&self.en, &mut st, &q, &r, false, 0, &seq)?, &mut rng, None)
        } else {
            let lg = self.en.forward(&mut st, last)?.logits;
            let d = dist(&lg, &q, &seq);
            let t = draw(&d, &mut rng, None);
            if lp {
                rows_lp.push(lg);
            }
            t
        };
        self.resident.push(last);
        let prompt_ms = t_req.elapsed().as_secs_f64() * 1e3;
        let t_dec = Instant::now();
        let mut made = 0usize;
        let mut finish = "length";
        let (mut accepted, mut drafted) = (0usize, 0usize);
        let mut cur = first;
        let emit = |s: &mut Self, toks: &[u32], made: &mut usize, seq: &mut Vec<u32>, rows: &mut Vec<Vec<f32>>| -> bool {
            // true when the request ends at an EOS among `toks` (written up to and including it); with logprobs, each
            // `T` is followed by its `LP` line from `rows` (row j produced toks[j])
            let mut lines = Vec::with_capacity(toks.len());
            let mut eos = false;
            for (j, &t) in toks.iter().enumerate() {
                lines.push(format!("T {t}"));
                if q.logprobs >= 0 {
                    lines.push(rows.get(j).map_or("LP nan".to_string(), |r| lp_line(r, t, q.logprobs, &q.allowed)));
                }
                *made += 1;
                seq.push(t);
                if lang().eos.contains(&t) {
                    eos = true;
                    break;
                }
            }
            s.started = true;
            s.out.lines(&lines);
            rows.clear();
            eos
        };
        let ended = emit(self, &[cur], &mut made, &mut seq, &mut rows_lp);
        // AQ10: the first token is out; the prompt's checkpoints go to RAM behind it
        for c in &self.ckpts {
            c.send()?;
        }
        if ended {
            finish = "stop";
        }
        let mut nd = Drafts::default();
        let (dq, dr) = drafts_as(&q, self.en.drafts_inside());
        let mut spec_log = std::env::var("WM_SPEC_LOG").ok().and_then(|p| std::fs::OpenOptions::new().create(true).append(true).open(p).ok());
        // V1: WM_VISION_MTP=0 decodes picture requests without drafts (MTP stays exact either way: drafts are verified)
        let mut lim = Limits::of(&q, dq.is_some(), self.depth, self.chain_min);
        if has_img && std::env::var("WM_VISION_MTP").as_deref() == Ok("0") {
            lim.depth = 0;
        }
        // T043: lossy acceptance (sampled requests only). Default 0.3 (owner's decision 2026-12-16: +8.7% decode, no
        // measurable quality loss); WM_SPEC_LENIENT=0 or the request key lenient=0 gives exact sampling.
        let lenient = q.lenient.unwrap_or_else(|| if lang().nemo { 0.0 } else { lenient_default() }).clamp(0.0, 1.0) as f64;
        let mut ln = Lenient::default();
        // copied drafts belong to speculation: a request without it gets none
        let mut copier = if lim.depth > 0 && !lp { self.en.copier(&seq, q.copy) } else { None };
        let use_mtp = self.mtp && lim.depth > 0;
        if finish != "stop" && made < max_new && use_mtp {
            let (w, keep): (&[u32], usize) = if tail > 0 { (&head, head.len()) } else { (&[], 0) };
            nd.next_or_copy(&self.en, &mut st, w, keep, cur, lim, dq.as_ref(), &mut rng, copier.as_mut(), max_new - made)?;
        }
        let mut mark = Instant::now();
        let mut joined = false; // a background job wrote in the last window
        while finish != "stop" && made < max_new {
            if self.poll_stop() {
                finish = "cancel";
                break;
            }
            // SC-2: a background slice between decode steps, within its share of the time. SC144-11: the state is
            // back in `self.st` meanwhile, so a job that needs memory can demote its promoted KV (it decodes on from
            // paged KV; demotion drops the captured graphs). `WM_BG_FG_DEMOTE=0`: as before (refused mid-reply).
            // NM126: a job that writes gets its tokens in the reply's windows, and no slices of its own; UR5K-43: but where a window had no room for it (long copies, no drafts),
            // it gets its share of that window's time. Time in shared windows counts for neither
            let shared = !lp && (fast || dev_top) && self.bg_joins(&st);
            if std::mem::take(&mut joined) && shared {
                self.bg_take_lines();
                self.bg.last_fg = Instant::now();
            } else if bg_fg_demote() || lang().nemo {
                self.st = Some(st);
                self.bg_between(mark.elapsed().as_secs_f64());
                st = self.st.take().ok_or("the foreground state went away during a background slice")?;
            } else {
                self.bg_between(mark.elapsed().as_secs_f64());
            }
            mark = Instant::now();
            let room = max_new - made; // tokens still allowed; a window of d drafts emits up to d + 1
            let mut copied = false; // AQ3: a window of copied drafts beside a drafter between windows: judged exactly
            let mut drafts: Vec<u32> = std::mem::take(&mut nd.toks).into_iter().map(|x| x.0).collect();
            drafts.truncate(room.saturating_sub(1).min(lim.depth));
            let mut own = if self.en.drafts_inside() { room.saturating_sub(1).min(lim.depth) } else { 0 };
            if !nd.copied.is_empty() {
                drafts = std::mem::take(&mut nd.copied);
                copied = true;
            } else if let (Some(c), false) = (&mut copier, use_mtp) {
                let v = c.next(copy_rows(&self.en, room));
                if !v.is_empty() {
                    (drafts, own) = (v, 0);
                }
            }
            if drafts.is_empty() && own == 0 {
                // single token
                let nx = if fast {
                    self.en.forward_greedy(&mut st, cur)?
                } else if dev_top {
                    let tf = Instant::now();
                    let r = self.en.forward_topk(&mut st, cur, dev_k(&q, &seq))?;
                    let th = Instant::now();
                    let t = draw(&row_dist(&self.en, &mut st, &q, &r, false, 0, &seq)?, &mut rng, None);
                    prof[0] += (th - tf).as_secs_f64() * 1e3;
                    prof[1] += th.elapsed().as_secs_f64() * 1e3;
                    prof[3] += 1.0;
                    t
                } else {
                    let tf = Instant::now();
                    let lg = self.en.forward(&mut st, cur)?.logits;
                    let th = Instant::now();
                    let t = draw(&dist(&lg, &q, &seq), &mut rng, None);
                    prof[0] += (th - tf).as_secs_f64() * 1e3;
                    prof[1] += th.elapsed().as_secs_f64() * 1e3;
                    prof[3] += 1.0;
                    if lp {
                        rows_lp.push(lg);
                    }
                    t
                };
                self.resident.push(cur);
                cur = nx;
                if let Some(c) = &mut copier {
                    c.push(&[nx]);
                }
                if emit(self, &[nx], &mut made, &mut seq, &mut rows_lp) {
                    finish = "stop";
                    break;
                }
                if use_mtp && made < max_new {
                    let td = Instant::now();
                    nd.next_or_copy(&self.en, &mut st, &[], 0, cur, lim, dq.as_ref(), &mut rng, copier.as_mut(), max_new - made)?;
                    prof[2] += td.elapsed().as_secs_f64() * 1e3;
                }
                continue;
            }
            let mut win = vec![cur];
            win.extend_from_slice(&drafts);
            let lenient = if copied { 0.0 } else { lenient };
            let spec = Spec { q: &q, fast, dev_top, lp, lenient, draft_temp: dq.as_ref().map_or(0.0, |r| r.temperature), draws: dr.as_ref() };
            let both = if shared && (own > 0 || win.len() + 2 <= wm_engine::nemo::JOINT) {
                self.bg_joint(Half { spec: &spec, st: &mut st, win: &mut win, own, seq: &seq, qd: if copied { &[] } else { &nd.qd }, rng: &mut rng, ln: &mut ln })?
            } else {
                None
            };
            joined = both.is_some();
            let (toks, rows) = match both {
                Some(t) => (t, vec![]),
                None => spec.window(&self.en, &mut st, &mut win, own, &seq, &nd.qd, &mut rng, &mut ln, &mut spec_log, &mut prof)?,
            };
            rows_lp = rows;
            let keep = toks.len(); // row j predicts toks[j]; rows 0..keep are fed
            self.resident.extend_from_slice(&win[..keep]);
            accepted += keep - 1;
            drafted += win.len() - 1;
            cur = *toks.last().unwrap();
            if let Some(c) = &mut copier {
                c.learn(keep - 1, win.len() - 1);
                c.push(&toks);
            }
            if emit(self, &toks, &mut made, &mut seq, &mut rows_lp) {
                finish = "stop";
                break;
            }
            if use_mtp && made < max_new {
                let td = Instant::now();
                nd.next_or_copy(&self.en, &mut st, &win, keep, cur, lim, dq.as_ref(), &mut rng, copier.as_mut(), max_new - made)?;
                prof[2] += td.elapsed().as_secs_f64() * 1e3;
            }
        }
        if std::env::var("WM_SERVE_PROF").as_deref() == Ok("1") {
            let s: Vec<f64> = wm_engine::STEPS.iter().map(|x| x.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 10.0).collect();
            let (w, d) = ((s[7] * 10.0).max(1.0), (s[8] * 10.0).max(1.0));
            eprintln!(
                "[serve] steps: {made} tokens in {:.1} ms; {w} windows, us each: stage {:.0} launch {:.0} wait {:.0} accept {:.0}; {d} drafter passes: stage {:.0} launch {:.0} wait {:.0}",
                t_dec.elapsed().as_secs_f64() * 1e3, s[0] / w, s[1] / w, s[2] / w, s[3] / w, s[4] / d, s[5] / d, s[6] / d
            );
            eprintln!("[serve] prof logits_fwd_ms={:.1} host_sample_ms={:.1} drafter_ms={:.1} logits_rows={}", prof[0], prof[1], prof[2], prof[3]);
        }
        self.st = Some(st);
        if std::env::var("WM_SERVE_TRACE").as_deref() == Ok("ids") {
            // the request's ids for the API smoke's greedy check (bench/serve/api_smoke.py): prompt, then what was emitted
            let w = |v: &[u32]| v.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",");
            eprintln!("[serve] ids prompt={} out={} finish={finish}", w(&q.ids), w(&seq[n..]));
        }
        let dec_ms = t_dec.elapsed().as_secs_f64() * 1e3;
        self.out.line(&format!(
            "STAT prefetch_hit=0 h2d_mb_per_tok=0 ssd_mb_per_tok=0 decode_tps={:.2} prefill_tps={:.1}",
            if made > 1 { (made - 1) as f64 / (dec_ms / 1e3).max(1e-9) } else { 0.0 },
            (n - start) as f64 / (prompt_ms / 1e3).max(1e-9)
        ));
        if lenient > 0.0 {
            eprintln!("[spec] lenient {lenient}: {} draft positions, {} kept only by the rule, distortion {:.4} per token ({made} tokens)", ln.pos, ln.fired, ln.tv / made.max(1) as f64);
        }
        if bg::trace_on() {
            eprintln!("[serve] DONE {made} tokens, prompt {n} ({prompt_ms:.0} ms), decode {dec_ms:.0} ms, {finish}, drafts {accepted}/{drafted}");
        }
        self.out.line(&format!("DONE {made} {n} {prompt_ms:.1} {dec_ms:.1} {finish} {accepted} {drafted} {start} 0 0"));
        Ok(())
    }
}

/// EM6: host the embedding service (crates/strata-embed) in this process: the model on the CPU side, its device
/// state on card `gpu` (default: the engine's second card) inside the engine's CUDA context, loaded on demand and
/// released after idle, and given back whenever the engine is short of memory (`wm_cuda::guest_register`). HTTP on
/// its own threads (default 127.0.0.1:8095, as llama-chat's `[servers.embed]`). Failures leave the engine running.
fn start_embed(cfg_path: Option<&str>, args: &[String], gpu: i32) -> Result<(), String> {
    use strata_embed::{config::Config, model::Model, service::Service};
    let mut cfg = Config::load(cfg_path)?;
    // the engine's second card unless the file or a flag names one
    if cfg_path.is_none() && std::env::var_os("STRATA_EMBED_CONFIG").is_none() {
        cfg.device.gpu = gpu;
    }
    let rest = cfg.apply_args(args)?;
    if !rest.is_empty() {
        return Err(format!("unknown embed arguments {rest:?}"));
    }
    if !cfg.enabled {
        return Err("disabled in the configuration (enabled = false)".into());
    }
    let t0 = Instant::now();
    let model = Model::load(std::path::Path::new(&cfg.model.path), cfg.pooling()?)?;
    let mut opt = cfg.options(model.hp.ctx)?;
    opt.shared_context = true;
    let on_gpu = opt.backend == strata_embed::service::Backend::Cuda;
    if on_gpu {
        eprintln!(
            "[embed] {} loaded in {:.0} ms; cuda:{} {} (act {}, weights {}), cpu fallback {}",
            model.name,
            t0.elapsed().as_secs_f64() * 1e3,
            opt.gpu,
            if opt.residency == strata_embed::service::Residency::Resident { "resident" } else { "on demand" },
            opt.act.name(),
            opt.weights.name(),
            opt.cpu_fallback
        );
    } else {
        // EM7: CPU only (the default): no CUDA state, nothing on the cards
        eprintln!("[embed] {} loaded in {:.0} ms; CPU only ({} threads, kernel {})", model.name, t0.elapsed().as_secs_f64() * 1e3, opt.cpu_threads, if opt.cpu_sse { "sse" } else { "reference" });
    }
    let dev = opt.gpu;
    let svc = Service::start(std::sync::Arc::new(model), opt);
    if on_gpu {
        wm_cuda::guest_register(dev, Box::new(svc.releaser()));
    }
    std::thread::Builder::new()
        .name("embed-http".into())
        .spawn(move || {
            if let Err(e) = strata_embed::server::run(cfg, svc, false) {
                eprintln!("[embed] server stopped: {e}");
            }
        })
        .map_err(|e| e.to_string())?;
    Ok(())
}

pub fn serve(args: &[String]) -> Result<(), String> {
    let mut gpus = vec![0i32, 1];
    let mut files = vec![];
    let mut model_name = String::from("qwen4-35b-a3b");
    let mut max_ctx = wm_cuda::ATTN_MAX_CTX;
    // EM6: the embedding service in this process (on by default; `--no-embed` or WM_EMBED=off turns it off)
    let mut embed_on = std::env::var("WM_EMBED").as_deref() != Ok("off");
    let mut embed_cfg_path: Option<String> = None;
    let mut embed_args: Vec<String> = vec![];
    // V1: --vision (the Python server adds it for a config with a "vision" section): GENI requests carry pictures
    let mut vision = false;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let v = args.get(i + 1).cloned().unwrap_or_default();
        match a {
            "--gpus" => {
                gpus = v.split(',').map(|d| d.parse().map_err(|_| "--gpus 0,1")).collect::<Result<_, _>>()?;
                i += 2;
            }
            "--model-name" => {
                model_name = v;
                i += 2;
            }
            "--max-context" => {
                max_ctx = v.parse::<usize>().map_err(|_| "--max-context")?;
                i += 2;
            }
            "--vision" => {
                vision = true;
                i += 1;
            }
            "--no-embed" => {
                embed_on = false;
                i += 1;
            }
            "--embed-config" => {
                embed_cfg_path = Some(v);
                i += 2;
            }
            "--embed-port" => {
                let p: u16 = v.parse().map_err(|_| "--embed-port N")?;
                embed_args.extend(["--listen".to_string(), format!("127.0.0.1:{p}")]);
                i += 2;
            }
            "--embed-listen" | "--embed-model" | "--embed-gpu" | "--embed-act" | "--embed-residency" | "--embed-idle-release" | "--embed-min-free-mib" | "--embed-backend" | "--embed-cpu-threads" | "--embed-cpu-nice" | "--embed-cpu-kernel" => {
                let k = match a {
                    "--embed-backend" => "--backend",
                    "--embed-cpu-threads" => "--cpu-threads",
                    "--embed-cpu-nice" => "--cpu-nice",
                    "--embed-cpu-kernel" => "--cpu-kernel",
                    "--embed-listen" => "--listen",
                    "--embed-model" => "--model",
                    "--embed-gpu" => "--gpu",
                    "--embed-act" => "--act",
                    "--embed-residency" => "--residency",
                    "--embed-idle-release" => "--idle-release",
                    _ => "--min-free-mib",
                };
                embed_args.extend([k.to_string(), v]);
                i += 2;
            }
            "--chunk" => {
                // C8c: the prompt goes to the engine in one call (it plans its own chunk; WM_PREFILL_CHUNK caps it)
                eprintln!("[strata-wm] --chunk {v} ignored: the engine plans its prefill chunk (WM_PREFILL_CHUNK caps it)");
                i += 2;
            }
            _ if a.starts_with("--") => {
                // a flag the Python server adds for other engines: ignore it (and its value)
                eprintln!("[strata-wm] ignoring {a}");
                i += if args.get(i + 1).is_some_and(|n| !n.starts_with("--") && !n.ends_with(".gguf")) { 2 } else { 1 };
            }
            _ => {
                files.push(a.to_string());
                i += 1;
            }
        }
    }
    if files.len() < 2 || gpus.len() != 2 {
        return Err("usage: strata-wm --serve [--gpus 0,1] [--max-context N] [--model-name S] <trunk.gguf> <ple-shard.gguf>".into());
    }
    // MTP by default when <model dir>/mtp-rt exists (as `generate`); WM_SPEC=off disables
    if std::env::var("WM_SPEC").as_deref() != Ok("off") && std::env::var_os("WM_MTP").is_none() {
        if let Some(d) = std::path::Path::new(&files[0]).parent().map(|d| d.join("mtp-rt")) {
            if d.join("dense.txt").exists() && d.join("experts.bin").exists() {
                std::env::set_var("WM_MTP", &d);
            }
        }
    }
    let t0 = Instant::now();
    let ggufs: Vec<GgufFile> = files.iter().map(|p| GgufFile::open(p).map_err(|e| format!("{p}: {e}"))).collect::<Result<_, _>>()?;
    // E103: WM_PLE_PRELOAD=1 reads the PLE n-gram table (21.8 GB) once in the background, so its hashed rows are in
    // the page cache before prompts and decode touch them (cold rows: ~2 ms per prompt token, ~5% of decode)
    if std::env::var("WM_PLE_PRELOAD").as_deref() == Ok("1") {
        for g in &ggufs {
            if let Some(ti) = g.tensor("per_layer_token_embd.weight") {
                let (path, off, len) = (g.path.clone(), g.data_offset + ti.offset, ti.size);
                std::thread::spawn(move || {
                    use std::io::{Read, Seek, SeekFrom};
                    let t = Instant::now();
                    let Ok(mut f) = std::fs::File::open(&path) else { return };
                    if f.seek(SeekFrom::Start(off)).is_err() {
                        return;
                    }
                    let mut buf = vec![0u8; 8 << 20];
                    let mut left = len;
                    while left > 0 {
                        let n = buf.len().min(left as usize);
                        if f.read_exact(&mut buf[..n]).is_err() {
                            return;
                        }
                        left -= n as u64;
                    }
                    eprintln!("[strata-wm] PLE table preloaded: {:.1} GB in {:.0} s", len as f64 / 1e9, t.elapsed().as_secs_f64());
                });
            }
        }
    }
    let pl = wm_engine::Placement { split: vec![(gpus[0], 0), (gpus[1], 21)], resident_experts: true };
    let nemo = ggufs[0].meta_str("general.architecture") == Some("nemochonk");
    if !nemo && files.len() != 2 {
        return Err("one trunk and one PLE file".into());
    }
    let _ = LANG.set(if nemo { &NEMO } else { &QWEN });
    // NemoChonk: which experts earlier runs used, so that the right ones start in VRAM
    let uses_at = std::env::var("WM_NEMO_USES").ok().filter(|_| nemo);
    let mut en = if nemo {
        let known: Vec<f32> = uses_at.as_ref().and_then(|p| std::fs::read(p).ok()).map_or(vec![], |b| b.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect());
        AnyEngine::Nemo(wm_engine::nemo::Nemo::load(&ggufs, [gpus[0], gpus[1]], max_ctx, &known)?)
    } else {
        AnyEngine::load(&ggufs, pl, Some([gpus[0], gpus[1]]))?
    };
    en.set_taps(false);
    let mtp = en.has_mtp() && std::env::var("WM_SPEC").as_deref() != Ok("off");
    if embed_on {
        if let Err(e) = start_embed(embed_cfg_path.as_deref(), &embed_args, gpus[1]) {
            eprintln!("[embed] not started: {e}");
        }
    }
    eprintln!("[strata-wm] engine: {}; loaded in {:.1} s; mtp {mtp}", en.describe(), t0.elapsed().as_secs_f64());
    let envf = |k: &str, d: f32| std::env::var(k).ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(d);
    let depth: usize = std::env::var("WM_MTP_DEPTH").ok().and_then(|v| v.parse().ok()).unwrap_or_else(|| if nemo { 4 } else { wm_engine::mtp_depth_default() }).clamp(1, if nemo { wm_engine::nemo::DRAFTS } else { 7 });
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let stdin = std::io::stdin();
        for l in stdin.lock().lines() {
            match l {
                Ok(l) => {
                    if tx.send(Ctl::Line(l)).is_err() {
                        return;
                    }
                }
                Err(_) => break,
            }
        }
        let _ = tx.send(Ctl::Eof);
    });
    let vision = vision && en.images_ok();
    let pad = crate::vision::image_pad(&ggufs);
    if vision {
        eprintln!("[strata-wm] pictures on: GENI embeddings (strata-vision SVE1), image pad {pad}, M-RoPE");
    }
    let mut s = Server {
        en,
        st: None,
        resident: vec![],
        spans: vec![],
        vision,
        pad,
        ckpts: vec![],
        max_ctx,
        mtp,
        depth,
        chain_min: envf("WM_MTP_MIN", 0.8), // Q6F-D2 (main.rs)
        rx,
        pending: VecDeque::new(),
        quit: false, halted: false, started: false,
        out: Out(std::io::stdout()),
        bg: bg::Bg::new(),
    };
    if nemo {
        s.bg.cfg.for_nemo();
    }
    s.fresh_state()?;
    s.out.line(&format!(
        "INFO engine=strata-wm-serve-0 arch={} backend=cuda model={model_name} layers=40 vocab={} chunk=2048 logit_bias=1 logprobs=1 session_reuse=1 tier=A vram_ranks=2 host_ranks=0 spec={} images={} loop=0 bg_sessions={} bg_jobs=1",
        lang().arch,
        lang().vocab,
        if mtp || s.en.drafts_inside() { "mtp" } else { "off" },
        vision as u8,
        s.bg.cfg.sessions
    ));
    s.out.line(&format!("READY {max_ctx} stop"));
    // AQ7: from here on nobody waits for the SSD in the middle of a reply (`WM_PLE_WARM=0` reverts)
    if std::env::var("WM_PLE_WARM").as_deref() != Ok("0") && s.en.reference().and_then(|m| wm_ref::ple_warm(m, 8 << 30)).is_none() {
        eprintln!("[ple] the table stays on disk: no table, or too little free memory");
    }
    let mut saved = Instant::now();
    while !s.quit {
        if saved.elapsed().as_secs() >= 300 {
            save_uses(&uses_at, &s.en);
            saved = Instant::now();
        }
        // SC-2: while the foreground is idle, background jobs run until a line arrives
        let idle = if s.pending.is_empty() { s.bg_idle() } else { None };
        let line = match idle {
            Some(Ctl::Line(l)) => l,
            Some(Ctl::Eof) => break,
            None => match s.pending.pop_front() {
                Some(l) => l,
                None => match s.rx.recv() {
                    Ok(Ctl::Line(l)) => l,
                    Ok(Ctl::Eof) | Err(_) => break,
                },
            },
        };
        let l = line.trim();
        match l {
            "" | "STOP" => continue,
            "QUIT" => break,
            _ if bg::is_job_line(l) => s.bg_line(l),
            _ if l.starts_with("GEN ") || l.starts_with("GENI ") => match parse_gen(l) {
                Ok(q) => {
                    if let Err(e) = s.run_or_make_room(q) {
                        s.out.line(&format!("ERR forward: {e}"));
                        return Err(e);
                    }
                }
                Err(e) => s.out.line(&format!("ERR {e}")),
            },
            _ => s.out.line(&format!("ERR unknown command {}", l.split_whitespace().next().unwrap_or(""))),
        }
    }
    save_uses(&uses_at, &s.en);
    Ok(())
}
/// UR5K-13: which experts NemoChonk used, for the next start (`WM_NEMO_USES`). Also every few minutes: a service is ended by a signal, not by `QUIT`.
fn save_uses(at: &Option<String>, en: &AnyEngine) {
    if let (Some(p), AnyEngine::Nemo(en)) = (at, en) {
        let part = format!("{p}.part");
        let bytes: Vec<u8> = en.uses().iter().flat_map(|v| v.to_le_bytes()).collect();
        if let Err(e) = std::fs::write(&part, bytes).and_then(|()| std::fs::rename(&part, p)) {
            eprintln!("[strata-wm] {p}: {e}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(t: f32, k: usize, p: f32, m: f32) -> Req {
        let mut r = parse_gen("GEN 4 1,2").unwrap();
        r.temperature = t;
        r.top_k = k;
        r.top_p = p;
        r.min_p = m;
        r
    }

    #[test]
    fn parse() {
        let r = parse_gen("GEN 16 temperature=0.6 top_p=0.95 top_k=20 seed=7 thinking=1 5,6,7").unwrap();
        assert_eq!((r.max_new, r.top_k, r.seed, r.ids.clone()), (16, 20, 7, vec![5, 6, 7]));
        assert!(parse_gen("GEN 1 bogus=1 5").is_err());
        assert!(parse_gen("GEN x 5").is_err());
    }

    #[test]
    fn mistral_turns() {
        // <s> [INST] a [/INST] [THINK] b [/THINK] c </s> [INST] d [/INST] [TOOL_CALLS] e </s> [TOOL_RESULTS] f [/TOOL_RESULTS] [TOOL_RESULTS] g [/TOOL_RESULTS]
        let ids = [1, 3, 100, 4, 34, 101, 35, 102, 2, 3, 103, 4, 9, 104, 2, 7, 105, 8, 7, 106, 8];
        assert_eq!(nemo_turns(&ids), vec![(2, true), (10, false), (19, false)]);
        assert!(nemo_turns(&[1, 100]).is_empty());
    }

    #[test]
    fn dist_cuts() {
        let lg = [0.0f32, 3.0, 1.0, 2.0, 3.0];
        assert_eq!(dist(&lg, &req(0.0, 64, 1.0, 0.0), &[]), vec![(1, 1.0)]);
        let d = dist(&lg, &req(1.0, 2, 1.0, 0.0), &[]);
        assert_eq!(d.iter().map(|x| x.0).collect::<Vec<_>>(), vec![1, 4]); // ties by index
        assert!((d[0].1 - 0.5).abs() < 1e-12);
        let d = dist(&lg, &req(1.0, 64, 0.3, 0.0), &[]); // p(1) = 1 / (2 + e^-1 + e^-2 + e^-3) = 0.39 crosses 0.3
        assert_eq!(d.len(), 1);
        let s: f64 = dist(&lg, &req(0.7, 64, 1.0, 0.0), &[]).iter().map(|x| x.1).sum();
        assert!((s - 1.0).abs() < 1e-12);
    }

    #[test]
    fn bias_and_lp() {
        let r = parse_gen("GEN 4 logit_bias=5:2.5,7:-100 logprobs=2 1,2").unwrap();
        assert_eq!(r.bias, vec![(5, 2.5), (7, f32::NEG_INFINITY)]);
        assert!(!r.fast());
        assert!(parse_gen("GEN 4 logit_bias=5:2,5:1 1").is_err());
        assert!(parse_gen("GEN 4 logit_bias=5:101 1").is_err());
        assert!(parse_gen("GEN 4 logprobs=21 1").is_err());
        assert!(parse_gen("GEN 4 logprobs=1.5 1").is_err());
        assert!(parse_gen("GEN 4 ckpt=0 pin=3 1").unwrap().fast());
        let lg = [0.0f32, 3.0, 1.0, 2.0, 3.0];
        let d = dist(&lg, &parse_gen("GEN 4 logit_bias=1:-100 1").unwrap(), &[]);
        assert_eq!(d, vec![(4, 1.0)]);
        let d = dist(&lg, &parse_gen("GEN 4 logit_bias=0:5 1").unwrap(), &[]);
        assert_eq!(d, vec![(0, 1.0)]);
        let l = lp_line(&[0.0, 0.0, f32::ln(2.0)], 2, 2, &[]);
        assert_eq!(l, "LP -0.693147 2:-0.693147 0:-1.386294");
        assert_eq!(lp_line(&[0.0, 0.0], 0, 0, &[1]), "LP -0.693147 1:-0.693147");
    }

    /// Speculative sampling with a point-mass draft reproduces the target distribution.
    #[test]
    fn spec_exact() {
        let d = vec![(0u32, 0.5), (1, 0.3), (2, 0.2)];
        let mut rng = Rng(42);
        let mut c = [0usize; 3];
        let n = 200_000;
        for _ in 0..n {
            let draft = 1u32;
            let pd = 0.3;
            let t = if rng.uniform() < pd { draft } else { draw(&d, &mut rng, Some(draft)) };
            c[t as usize] += 1;
        }
        for (i, &(_, p)) in d.iter().enumerate() {
            assert!((c[i] as f64 / n as f64 - p).abs() < 0.005, "{c:?}");
        }
    }

    /// T110: a certain drafter is followed for several drafts, a doubtful one ends the chain after the first, which always joins.
    #[test]
    fn stop_rule() {
        let (sure, flat): (Vec<(u32, f64)>, Vec<(u32, f64)>) = (vec![(1, 0.999), (2, 0.001)], (0..20).map(|t| (t, 0.05)).collect());
        let mut r = StopRule::default();
        let mut n = 0;
        while n < 7 && r.keep(0.999) {
            n += 1;
            if !r.more(&sure, 1) {
                break;
            }
        }
        assert!(n >= 5 && r.reach < 1.0, "{n} drafts, {}", r.reach);
        let mut r = StopRule::default();
        assert!(r.keep(0.05));
        assert!(!r.more(&flat, 3));
        assert!(!r.keep(0.05));
        // the more certain the drafter, the longer the chain may get
        assert!((1..100).all(|i| StopRule::chance(&StopRule::F, &[1.0, i as f64 / 10.0, 0.0, 0.5]) < StopRule::chance(&StopRule::F, &[1.0, i as f64 / 10.0 + 0.1, 0.0, 0.5])));
    }
    /// T035: drafts drawn from q (tokens p lacks, and the other way round), accepted with min(1, p / q), else redrawn from
    /// the rest: the result follows p.
    #[test]
    fn spec_sample_exact() {
        let p = vec![(0u32, 0.5), (1, 0.3), (2, 0.2)];
        let mut rng = Rng(7);
        for q in [vec![(1u32, 0.6), (3, 0.3), (0, 0.1)], vec![(0, 0.5), (1, 0.3), (2, 0.2)], vec![(2, 1.0)], vec![(9, 1.0)]] {
            let (mut c, n) = ([0usize; 3], 200_000);
            for _ in 0..n {
                let x = draw(&q, &mut rng, None);
                let (px, qx) = (p.iter().find(|v| v.0 == x).map_or(0.0, |v| v.1), q.iter().find(|v| v.0 == x).unwrap().1);
                let t = if rng.uniform() * qx < px { x } else { draw_rest(&p, &q, &mut rng) };
                c[t as usize] += 1;
            }
            for (i, &(_, a)) in p.iter().enumerate() {
                assert!((c[i] as f64 / n as f64 - a).abs() < 0.005, "{q:?}: {c:?}");
            }
        }
    }

    /// RC2-G2: `top_dist` on the exact top-K (as the device returns it) == `dist` on the full row, or None; with
    /// penalties, bias, greedy and heavy ties; and None for edits that can raise a logit.
    #[test]
    fn top_dist_matches_dist() {
        let mut seed = 7u64;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 40) as f32 / (1u64 << 24) as f32
        };
        let (mut decided, mut undecided) = (0, 0);
        for case in 0..400 {
            let n = 5000;
            let coarse = case % 3 == 0;
            let lg: Vec<f32> = (0..n).map(|_| { let v = rnd() * 20.0 - 5.0; if coarse { (v * 2.0).round() / 2.0 } else { v } }).collect();
            let mut q = req(if case % 4 == 0 { 0.0 } else { 0.8 }, [20, 40, 64][case % 3], if case % 2 == 0 { 0.9 } else { 1.0 }, if case % 5 == 0 { 0.05 } else { 0.0 });
            // the sequence repeats likely tokens so the penalties hit the top of the distribution
            let mut order: Vec<u32> = (0..n as u32).collect();
            order.sort_by(|a, b| lg[*b as usize].partial_cmp(&lg[*a as usize]).unwrap());
            let seq: Vec<u32> = (0..80).map(|i| order[(i * 7 + case) % 50]).collect();
            match case % 4 {
                0 => q.pen_repeat = 1.3,
                1 => (q.pen_freq, q.pen_present) = (0.4, 0.2),
                2 => q.bias = vec![(order[0], -100.0), (order[3], -1.5), (order[3], -0.25)],
                _ => (q.pen_repeat, q.pen_freq, q.bias) = (1.1, 0.1, vec![(order[1], -2.0)]),
            }
            let want = dist(&lg, &q, &seq);
            let kk = dev_k(&q, &seq);
            let top = host_topk(&lg, kk);
            match top_dist(&top, &q, &seq) {
                Some(d) => {
                    decided += 1;
                    assert_eq!(d.len(), want.len(), "case {case}");
                    for (a, b) in d.iter().zip(&want) {
                        assert_eq!(a.0, b.0, "case {case}");
                        assert_eq!(a.1.to_bits(), b.1.to_bits(), "case {case}");
                    }
                }
                None => {
                    // only rows with ties at the K-th value (the coarse ones) may need the full row
                    assert!(coarse, "case {case}: undecided without ties");
                    undecided += 1
                }
            }
        }
        assert!(decided >= 266, "decided {decided} undecided {undecided}");
        // raising edits are refused
        let lg: Vec<f32> = (0..100).map(|i| i as f32 * 0.1).collect();
        let mut q = req(0.8, 20, 1.0, 0.0);
        q.bias = vec![(3, 5.0)];
        assert!(top_dist(&host_topk(&lg, 40), &q, &[]).is_none());
        let mut q = req(0.8, 20, 1.0, 0.0);
        q.pen_repeat = 0.9;
        assert!(top_dist(&host_topk(&lg, 40), &q, &[99, 98]).is_none());
    }
}
