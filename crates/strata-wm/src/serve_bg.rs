//! SC-2: background sessions for seamless context compaction (docs/SEAMLESS_COMPACTION.md).
//!
//! The model is loaded once; besides the foreground state the server keeps a small pool of background sessions,
//! each with its own KV, recurrent, ring and PLE state (`wm_engine::StateOpts::background`: KV paged to the host, no
//! drafter). Background jobs run in slices: back to back while the foreground is idle, and between foreground decode
//! steps within a share of the time (never inside a foreground prompt read). Pascal has no useful kernel preemption
//! for this, so a slice is bounded by size: one prompt piece of `WM_BG_CHUNK` rows, or one generated token.
//!
//!   stdin:   JOB <id> prefill [chunk=N] id,id,...            a session that holds exactly these tokens (as GEN
//!                                                            prefill=1: all but the last are fed); it extends the
//!                                                            pool session with the longest exact prefix (catch-up)
//!            JOB <id> gen <max_new> [GEN's sampling keys] id,...   generation in the background (a summary)
//!            JSTOP <id>                                      end a job (JDONE ... cancel)
//!            JSTAT                                           one JS line
//!            JPIECE <rows> <chunk> <ms> [<drafts>]           how a prompt is read between the foreground's tokens (`WM_BG_WIN_ROWS`, `WM_BG_CHUNK`, `WM_BG_GAP_MS`)
//!            JSHARE <f>                                      the background share from now on (the controller's
//!                                                            rebalancing: more when the context runs out); a JS line
//!   stdout:  JACK <id> <session> <reused> <total>            accepted; `reused` tokens were already in the session
//!            JP <id> <fed> <total> <ms>                      prompt progress, per slice
//!            JT <id> <token>                                 a generated token
//!            JDONE <id> <made> <held> <ms> <stop|length|cancel>
//!            JERR <id> <text>                                the job failed; its session is dropped, the foreground
//!                                                            is never touched (RECOVERY)
//!            JS mode=<..> fg=<held> pool=<s>:<held>[:busy],... jobs=<n> share=<f> free=<MiB>,<MiB> ...
//!
//! Commit: a GEN whose prompt agrees with a pool session for more tokens than with the foreground (and its
//! checkpoints) adopts that session at the request boundary: it becomes the foreground (only the rest of the prompt
//! is read) and the old foreground state is released (`WM_BG_KEEP_OLD=1`: it goes to the pool instead). A job still
//! running on that session is stopped at its last complete slice first. Only exact token prefixes are reused.
use super::*;

/// Logical runtime modes (diagnostics; the scheduler acts on jobs, not on the label).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    FullSpeed,
    Compacting,
    Rebuilding,
    CatchingUp,
    Recovery,
}
impl Mode {
    fn name(self) -> &'static str {
        match self {
            Mode::FullSpeed => "FULL_SPEED",
            Mode::Compacting => "COMPACTING",
            Mode::Rebuilding => "REBUILDING",
            Mode::CatchingUp => "CATCHING_UP",
            Mode::Recovery => "RECOVERY",
        }
    }
}

/// A background session: a state of its own on the shared weights.
pub(super) struct Sess {
    pub st: AnyState,
    /// tokens fed into `st`
    pub held: Vec<u32>,
    /// V1: the pictures among them (a parked conversation's; empty for the sessions jobs fill, which hold text only)
    pub spans: Vec<crate::vision::Span>,
    pub id: u64,
    pub used: Instant,
    /// SC144-9: a foreground conversation set aside for an unrelated request (adopted when it comes back); it does not
    /// count against `sessions`, never hosts a job, and goes first when memory is short
    pub parked: bool,
    /// SC144-9: the parked conversation's own checkpoints (valid for `st`)
    pub ckpts: Vec<wm_engine::TpCheckpoint>,
}

pub(super) enum Work {
    /// feed `ids[..ids.len() - 1]`, `chunk` rows per slice (0: the configured sizes)
    Prefill { chunk: usize },
    /// feed the prompt, then generate; `nd`: the drafts for the next step (T050)
    Gen { q: Req, seq: Vec<u32>, cur: Option<u32>, made: usize, rng: Rng, nd: Drafts, copier: Option<wm_engine::copy::Copier> },
}

/// AQ4: Qwen4 jobs that write share the foreground's windows (`WM_BG_JOINT=0`: slices of their own; not tried on Pascal, off there).
fn joint_qwen() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| wm_cuda::turing("WM_BG_JOINT"))
}
/// What a job wrote with a window `win`: its session holds the rows that count, the job its new tokens; why it ends, if it does.
fn wrote(held: &mut Vec<u32>, win: &[u32], toks: &[u32], (q, seq, cur, made, copier): (&Req, &mut Vec<u32>, &mut Option<u32>, &mut usize, &mut Option<wm_engine::copy::Copier>), max_ctx: usize) -> Option<&'static str> {
    let keep = toks.len();
    held.extend_from_slice(&win[..keep]);
    seq.extend_from_slice(toks);
    if let Some(c) = copier {
        c.learn(keep - 1, win.len() - 1);
        c.push(toks);
    }
    let tok = *toks.last().unwrap();
    *cur = Some(tok);
    *made += keep;
    if lang().eos.contains(&tok) {
        Some("stop")
    } else if *made >= q.max_new || held.len() + 2 > max_ctx {
        Some("length")
    } else {
        None
    }
}
pub(super) struct Job {
    pub id: String,
    pub ids: Vec<u32>,
    pub work: Work,
    /// the pool session it runs on
    pub sess: u64,
    pub t0: Instant,
    pub catch_up: bool,
}

/// Settings, from the environment.
#[derive(Clone, Debug)]
pub(super) struct Cfg {
    /// share of wall time background slices may take while the foreground decodes (0: none; idle time is always used)
    pub share: f64,
    /// NM126, NemoChonk: a job that writes takes part in the foreground's windows (`WM_BG_JOINT=0`: slices of its own); with so many drafts
    pub joint: bool,
    pub joint_drafts: usize,
    /// NM127, NemoChonk: beside a reply a prompt is read in pieces of up to so many tokens that wait after any block, and one that a request interrupts goes on later (`WM_BG_LONG=0`:
    /// pieces of `chunk` tokens in one go, and an interrupted one is dropped)
    pub long: usize,
    /// background generation drafts and verifies like the foreground's
    pub spec: bool,
    /// prompt rows per background slice while the foreground decodes
    pub chunk: usize,
    /// ... and while it is idle (a GEN that arrives waits for at most one such slice)
    pub chunk_idle: usize,
    /// rows per background call at most, whatever a job asks
    pub chunk_max: usize,
    /// between foreground tokens, a session with resident KV reads this many rows through decode's windows (8 rows
    /// each) instead of a prompt chunk: no chunk setup (0: always prompt chunks)
    pub win_rows: usize,
    /// background sessions at most
    pub sessions: usize,
    /// free device memory (MiB, every card) a new background session needs
    pub min_free_mb: usize,
    /// SC144-7: while a job is queued, KV promotion and growth of the foreground leave this much free (MiB, every
    /// card; default `min_free_mb`; 0: off)
    pub reserve_mb: usize,
    /// SC144-7: a session refused for memory demotes a promoted foreground KV to paged before giving up
    pub demote: bool,
    /// SC144-9: park the foreground conversation instead of dropping it when an unrelated request needs a fresh state
    pub park: bool,
    /// SC144-9: ... when it holds at least this many tokens
    pub park_min: usize,
    /// SC144-11: the reserve stays this long after a generation job ends (its compacted conversation's read follows)
    pub reserve_hold_s: f64,
    /// SC144-11: parked conversations kept at most (the main one and a side conversation)
    pub park_slots: usize,
    /// a GEN adopts a pool session only when it agrees with it for at least this many tokens more
    pub adopt_min: usize,
    /// keep the old foreground state in the pool after an adoption
    pub keep_old: bool,
    /// fault injection: create | slice | adopt
    pub fault: String,
    /// between two foreground decode steps, background slices stop once they took this long (the gap they add)
    pub gap_ms: f64,
    /// T065: a request's share accounting starts with the background's overshoot of the previous requests (a slice runs
    /// whole, so the first slice of every request was free: 512 rows cost a short reply a third of its speed), and slices
    /// run while the foreground is idle do not count against it (`WM_BG_CARRY=0` reverts; sm_70+ only)
    pub carry: bool,
    /// T066: while the foreground is idle, the first `ramp_s` seconds after its last decode step feed the job through
    /// 8-row windows (a request that follows at once waits about 10 ms, not a whole slice), then `chunk_idle` rows, and
    /// after `far_s` quiet seconds `chunk_far` rows. Needs `carry` (sm_70+); `WM_BG_RAMP=0` turns the ramp off
    pub ramp_s: f64,
    pub far_s: f64,
    pub chunk_far: usize,
}
impl Cfg {
    pub fn from_env() -> Self {
        let num = |k: &str, d: f64| std::env::var(k).ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(d);
        Cfg {
            share: num("WM_BG_SHARE", 0.25).clamp(0.0, 0.9),
            joint: std::env::var("WM_BG_JOINT").as_deref() != Ok("0"),
            joint_drafts: num("WM_BG_JOINT_DRAFTS", 2.0) as usize,
            long: num("WM_BG_LONG", 16384.0) as usize,
            // T050: speculative decoding for background jobs; on after Pascal (`WM_BG_SPEC=0` / `1`: never / always)
            spec: std::env::var("WM_BG_SPEC").ok().map_or(wm_engine::after_pascal(), |v| v != "0"),
            // T064: sm_70+ feeds a job in 512-row slices while the foreground decodes (4.2x the rows per decode tax of the
            // 8-row windows; a slice pauses the foreground for about 250 ms); Pascal keeps 128 rows and the windows
            chunk: num("WM_BG_CHUNK", if wm_engine::after_pascal() { 512.0 } else { 128.0 }).clamp(8.0, 4096.0) as usize,
            chunk_idle: num("WM_BG_CHUNK_IDLE", 512.0).clamp(8.0, 8192.0) as usize,
            chunk_max: num("WM_BG_CHUNK_MAX", 8192.0).clamp(8.0, 8192.0) as usize,
            win_rows: num("WM_BG_WIN_ROWS", if wm_engine::after_pascal() { 0.0 } else { 8.0 }).clamp(0.0, 256.0) as usize,
            sessions: num("WM_BG_SESSIONS", 1.0).clamp(0.0, 8.0) as usize,
            // 16 GB cards: 492 MiB, what a background session needs there (P5000 line, SC144-1 / SC144-7 measurement); 24 GB: 1536
            min_free_mb: num("WM_BG_MIN_FREE_MB", if tight() { 492.0 } else { 1536.0 }) as usize,
            // SC144-11: the threshold plus 64 MiB (small allocations after promotion took the margin: 483-487 MiB free
            // against 492 in production 2026-12-21)
            reserve_mb: num("WM_BG_RESERVE_MB", num("WM_BG_MIN_FREE_MB", if tight() { 492.0 } else { 1536.0 }) + if tight() { 64.0 } else { 0.0 }) as usize,
            reserve_hold_s: num("WM_BG_RESERVE_HOLD_S", if tight() { 120.0 } else { 0.0 }),
            park_slots: num("WM_PARK_SLOTS", if tight() { 2.0 } else { 1.0 }) as usize,
            demote: std::env::var("WM_BG_DEMOTE").as_deref() != Ok("0"),
            park: std::env::var("WM_PARK").as_deref() != Ok("0"),
            park_min: num("WM_PARK_MIN", 8192.0) as usize,
            adopt_min: num("WM_BG_ADOPT_MIN", 64.0) as usize,
            keep_old: std::env::var("WM_BG_KEEP_OLD").as_deref() == Ok("1"),
            fault: std::env::var("WM_BG_FAULT").unwrap_or_default(),
            gap_ms: num("WM_BG_GAP_MS", 40.0).clamp(1.0, 1000.0),
            carry: std::env::var("WM_BG_CARRY").as_deref() != Ok("0") && wm_engine::after_pascal(),
            ramp_s: if std::env::var("WM_BG_RAMP").as_deref() == Ok("0") { 0.0 } else { num("WM_BG_RAMP_S", 0.3) },
            far_s: num("WM_BG_FAR_S", 5.0),
            chunk_far: num("WM_BG_CHUNK_FAR", 1024.0).clamp(8.0, 8192.0) as usize,
        }
    }
}
impl Cfg {
    /// NemoChonk (NM46): sessions live in the experts' slots and the engine says itself when there is room; pieces of a prompt cost it other times: 8 rows between
    /// the foreground's tokens 30 ms. While the foreground is idle a piece is given up within a block when a request comes (NM94), so it may be long: 32,768 rows take 7 s.
    pub fn for_nemo(&mut self) {
        (self.min_free_mb, self.reserve_mb, self.reserve_hold_s, self.demote) = (1, 0, 0.0, false);
        self.park_slots = self.park_slots.max(2);
        // UR5K-41: pieces between a reply's tokens may be as long as the others: a chunk copies the experts it lacks once, whatever its length
        if let Some(v) = std::env::var("WM_BG_CHUNK").ok().and_then(|v| v.parse::<usize>().ok()) {
            self.chunk = v.clamp(8, PIECE);
        }
        for (k, v, to) in [("WM_BG_CHUNK_IDLE", 8192, &mut self.chunk_idle), ("WM_BG_CHUNK_FAR", 32768, &mut self.chunk_far), ("WM_BG_CHUNK_MAX", 32768, &mut self.chunk_max), ("WM_BG_WIN_ROWS", 8, &mut self.win_rows)] {
            if std::env::var(k).is_err() {
                *to = v;
            }
        }
    }
}

/// The longest piece of a prompt NemoChonk reads at once.
const PIECE: usize = 32768;
/// UR5K-41: a question (a job that writes) from this length on is kept when its answer is stopped (`Server::bg_back`).
const KEEP_FROM: usize = 8192;

/// Background scheduling state.
pub(super) struct Bg {
    pub cfg: Cfg,
    pub pool: Vec<Sess>,
    pub jobs: VecDeque<Job>,
    pub next_sess: u64,
    pub mode: Mode,
    /// foreground and background busy time while a foreground request runs (s), for the share
    pub fg_s: f64,
    pub bg_s: f64,
    /// counters for JS
    pub slices: u64,
    /// windows shared with the foreground
    pub joint: u64,
    pub adopted: u64,
    pub failed: u64,
    /// SC144-7: the reserve last given to the engine (bytes)
    pub reserve_set: usize,
    /// NM94: rows of an idle slice at most, halved whenever a request made the engine drop one: however often that happens, a job gets on
    pub piece: usize,
    /// T066: when the foreground last decoded or began a request
    pub last_fg: Instant,
    /// SC144-11: the reserve is kept until then (a generation job ended; its prefill job comes next)
    pub reserve_until: Option<Instant>,
}

impl Bg {
    pub fn new() -> Self {
        Bg { cfg: Cfg::from_env(), pool: vec![], jobs: VecDeque::new(), next_sess: 1, mode: Mode::FullSpeed, fg_s: 0.0, bg_s: 0.0, slices: 0, joint: 0, adopted: 0, failed: 0, reserve_set: 0, piece: usize::MAX, last_fg: Instant::now(), reserve_until: None }
    }
    fn sess_mut(&mut self, id: u64) -> Option<&mut Sess> {
        self.pool.iter_mut().find(|s| s.id == id)
    }
    fn busy(&self, id: u64) -> bool {
        self.jobs.iter().any(|j| j.sess == id)
    }
    fn label(&self) -> Mode {
        match self.jobs.front() {
            None if self.mode == Mode::Recovery => Mode::Recovery,
            None => Mode::FullSpeed,
            Some(j) if matches!(j.work, Work::Gen { .. }) => Mode::Compacting,
            Some(j) if j.catch_up => Mode::CatchingUp,
            Some(_) => Mode::Rebuilding,
        }
    }
}

/// SC144-11 as an option: memory is short on the cards (16 GB Turing, Pascal), so background jobs may demote the
/// foreground's KV mid-reply (`WM_BG_FG_DEMOTE`), the reserve gets 64 MiB of slack and stays 120 s after a generation
/// job (`WM_BG_RESERVE_HOLD_S`), and two conversations are parked (`WM_PARK_SLOTS`). `WM_TIGHT=1` / `0` forces it on /
/// off; unset: on for Pascal (the P5000 line's production setting) and for any card of 20 GiB or less, off for the 24 GB
/// RTX 6000 (no memory pressure there: 0 refusals in a day; the demotion drops the captured graphs).
pub(super) fn tight() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let total = wm_cuda::mem_info().1;
        let on = match std::env::var("WM_TIGHT").as_deref() {
            Ok("1") => true,
            Ok("0") => false,
            _ => !wm_engine::after_pascal() || total <= 20usize << 30,
        };
        eprintln!("[bg] WM_TIGHT {} ({} GiB per card; mid-reply demotion, reserve slack + hold, two parking slots)", if on { "on" } else { "off" }, total >> 30);
        on
    })
}

/// May a background slice run now? `fg_s` / `bg_s`: busy seconds of each since the foreground request began.
pub(super) fn may_run(share: f64, fg_s: f64, bg_s: f64) -> bool {
    share > 0.0 && bg_s <= share / (1.0 - share) * fg_s
}

/// The length of the common prefix of two token runs.
pub(super) fn common(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Which pool session a GEN should adopt: the one agreeing with the prompt for the most tokens, if that beats
/// `fg` (what the foreground or its checkpoints give) by `min` tokens. A session holding tokens past the agreement
/// cannot be used (only exact prefixes are reused, and a state cannot be cut back without a checkpoint).
pub(super) fn pick_adopt(prompt: &[u32], pool: &[(u64, &[u32])], fg: usize, min: usize) -> Option<(u64, usize)> {
    pool.iter()
        .filter(|(_, h)| !h.is_empty() && h.len() < prompt.len() && common(h, prompt) == h.len())
        .map(|(id, h)| (*id, h.len()))
        .max_by_key(|x| x.1)
        .filter(|x| x.1 >= fg + min)
}

/// NM152: why a prompt that agrees with a session of `held` tokens for `same` of them (`cells` when pictures count too) does not take it over, when that would have
/// saved at least `min` tokens over `fg`. None: nothing was lost. Numbers only, no text.
pub(super) fn why_not(prompt: usize, held: usize, same: usize, cells: usize, fg: usize, min: usize) -> Option<String> {
    if held == 0 || same < fg + min {
        return None;
    }
    Some(if cells < same {
        format!("{same} tokens agree, but a picture at {cells} is not the same")
    } else if same == prompt {
        format!("the prompt ends inside it or with it, at {prompt}")
    } else if same < held {
        format!("the texts part at {same}, {} tokens before its end", held - same)
    } else {
        format!("all {held} tokens agree")
    })
}

/// SC144-9: the checkpoint (of `ckpts`) from which a parked conversation of `held` tokens takes up a prompt that shares its first `common` ones: the last one in
/// the common part with a token of the prompt behind it. None for a prompt that goes on from all of it (`pick_adopt`); one that is exactly as long leaves nothing to
/// feed there and comes back this way too (UR5K-35: 100,215 tokens were read again).
pub(super) fn pick_parked(prompt: usize, held: usize, common: usize, ckpts: impl Iterator<Item = usize>) -> Option<usize> {
    ckpts.filter(|&p| p <= common && p + 1 < prompt).max().filter(|_| common < held || prompt <= held)
}

/// UP5K-5: whether a generation job that ended with `fin` leaves its session for a continuation.
fn keeps_session(fin: &str) -> bool {
    fin == "length"
}

/// UP5K-3: of an exact prefix (`exact`) and a parked conversation's checkpoint (`parked`), the one that leaves less to read.
/// The exact prefix used to win always: a compaction job that had read 13K tokens of the returning conversation was adopted
/// (and so cancelled) although the parked conversation held a checkpoint near the end of its 76K.
pub(super) fn better(exact: Option<(u64, usize)>, parked: Option<(u64, usize)>) -> Option<(u64, usize)> {
    match (exact, parked) {
        (Some(e), Some(p)) if p.1 > e.1 => Some(p),
        (e, p) => e.or(p),
    }
}

/// `JOB <id> prefill ids` / `JOB <id> gen <max_new> [keys] ids` -> (id, work, ids)
pub(super) fn parse_job(line: &str) -> Result<(String, Work, Vec<u32>), (String, String)> {
    let mut f = line.split_whitespace();
    f.next(); // JOB
    let id = f.next().ok_or(("?".to_string(), "JOB needs an id".to_string()))?.to_string();
    let err = |m: String| (id.clone(), m);
    match f.next() {
        Some("prefill") => {
            let mut chunk = 0;
            let mut last = "";
            for w in f {
                if let Some(v) = w.strip_prefix("chunk=") {
                    chunk = v.parse::<usize>().map_err(|_| err(format!("bad value {w}")))?.clamp(8, 8192);
                } else {
                    last = w;
                }
            }
            let ids = parse_ids(last).map_err(err)?;
            if ids.len() < 2 {
                return Err(err("prefill needs at least two tokens".into()));
            }
            Ok((id.clone(), Work::Prefill { chunk }, ids))
        }
        Some("gen") => {
            let rest: Vec<&str> = f.collect();
            let q = parse_gen(&format!("GEN {}", rest.join(" "))).map_err(err)?;
            if q.logprobs >= 0 {
                return Err(err("logprobs: not for background jobs".into()));
            }
            let ids = q.ids.clone();
            let rng = Rng(if q.seed != 0 { q.seed } else { 0x5eed ^ std::process::id() as u64 ^ Instant::now().elapsed().as_nanos() as u64 });
            Ok((id.clone(), Work::Gen { seq: ids.clone(), q, cur: None, made: 0, rng, nd: Drafts::default(), copier: None }, ids))
        }
        Some(k) => Err(err(format!("unknown job kind {k}"))),
        None => Err(err("JOB needs a kind".into())),
    }
}

fn parse_ids(s: &str) -> Result<Vec<u32>, String> {
    s.split(',').filter(|x| !x.is_empty()).map(|x| x.parse::<u32>().map_err(|_| format!("bad token id {x}"))).collect()
}

/// Is this stdin line for the background scheduler?
pub(super) fn is_job_line(l: &str) -> bool {
    let l = l.trim_start();
    ["JOB ", "JSTOP ", "JSHARE ", "JPIECE "].iter().any(|p| l.starts_with(p)) || l == "JSTAT"
}

impl Server<'_> {
    /// Take the job lines out of `pending` (keeping the order of the rest) and handle them.
    pub(super) fn bg_take_lines(&mut self) {
        if !self.pending.iter().any(|l| is_job_line(l)) {
            return;
        }
        let all: Vec<String> = self.pending.drain(..).collect();
        for l in all {
            if is_job_line(&l) {
                self.bg_line(l.trim());
            } else {
                self.pending.push_back(l);
            }
        }
    }

    pub(super) fn bg_line(&mut self, l: &str) {
        if l == "JSTAT" {
            let s = self.bg_stat();
            self.out.line(&s);
        } else if let Some(v) = l.strip_prefix("JSHARE ") {
            match v.trim().parse::<f64>() {
                Ok(f) if f.is_finite() => {
                    self.bg.cfg.share = f.clamp(0.0, 0.9);
                    eprintln!("[bg] share {}", self.bg.cfg.share);
                    let s = self.bg_stat();
                    self.out.line(&s);
                }
                _ => self.out.line(&format!("JERR - bad share {v}")),
            }
        } else if let Some(v) = l.strip_prefix("JPIECE ") {
            // <rows in windows, 0: prompt chunks> <rows of a chunk> <ms added between two tokens> [drafts of a writing job in the reply's windows, 0: slices of its own]: to compare them in one run
            if let [w, c, g, ref joint @ ..] = v.split_whitespace().filter_map(|x| x.parse::<usize>().ok()).collect::<Vec<_>>()[..] {
                let most = if lang().nemo { PIECE } else { 8192 };
                (self.bg.cfg.win_rows, self.bg.cfg.chunk, self.bg.cfg.gap_ms) = (w.min(256), c.clamp(8, most), g.clamp(1, 1000) as f64);
                if let Some(&j) = joint.first() {
                    (self.bg.cfg.joint, self.bg.cfg.joint_drafts) = (j > 0, j);
                }
            }
            let s = self.bg_stat();
            self.out.line(&s);
        } else if let Some(id) = l.strip_prefix("JSTOP ") {
            let id = id.trim();
            if let Some(i) = self.bg.jobs.iter().position(|j| j.id == id) {
                let j = self.bg.jobs.remove(i).unwrap();
                self.bg_finish(j, "cancel");
            } else {
                self.out.line(&format!("JERR {id} no such job"));
            }
        } else {
            match parse_job(l) {
                Ok((id, work, ids)) => self.bg_accept(id, work, ids),
                Err((id, m)) => self.out.line(&format!("JERR {id} {m}")),
            }
        }
    }

    pub(super) fn bg_stat(&mut self) -> String {
        let free = self.en.free_mem().unwrap_or_default().iter().map(|b| (b >> 20).to_string()).collect::<Vec<_>>().join(",");
        let pool = self
            .bg
            .pool
            .iter()
            .map(|s| format!("{}:{}{}", s.id, s.held.len(), if self.bg.busy(s.id) { ":busy" } else { "" }))
            .collect::<Vec<_>>()
            .join(",");
        format!(
            "JS mode={} fg={} pool={} jobs={} share={} chunk={} free={free} slices={} adopted={} failed={} joint={}",
            self.bg.label().name(),
            self.resident.len(),
            if pool.is_empty() { "-".into() } else { pool },
            self.bg.jobs.len(),
            self.bg.cfg.share,
            self.bg.cfg.chunk,
            self.bg.slices,
            self.bg.adopted,
            self.bg.failed,
            self.bg.joint
        )
    }

    fn bg_accept(&mut self, id: String, work: Work, ids: Vec<u32>) {
        if self.bg.jobs.iter().any(|j| j.id == id) {
            self.out.line(&format!("JERR {id} a job with this id is running"));
            return;
        }
        if ids.len() + 1 > self.max_ctx {
            self.out.line(&format!("JERR {id} context: {} tokens, the context holds {}", ids.len(), self.max_ctx));
            return;
        }
        // catch-up: the idle pool session whose tokens the job extends the furthest
        let best = self
            .bg
            .pool
            .iter()
            .filter(|s| !s.parked && s.spans.is_empty() && !self.bg.busy(s.id) && s.held.len() < ids.len() && common(&s.held, &ids) == s.held.len())
            .max_by_key(|s| s.held.len())
            .map(|s| s.id);
        let sess = match best {
            Some(s) => s,
            None => match self.bg_new_session() {
                Ok(s) => s,
                Err(m) => {
                    self.bg.failed += 1;
                    self.bg.mode = Mode::Recovery;
                    eprintln!("[bg] job {id} refused: {m}");
                    self.out.line(&format!("JERR {id} {m}"));
                    return;
                }
            },
        };
        let mut reused = self.bg.sess_mut(sess).map_or(0, |s| s.held.len());
        let new = match &work {
            Work::Gen { q, .. } => q.max_new,
            Work::Prefill { .. } => 0,
        };
        match self.bg_prepare(sess, &ids, new) {
            Ok(n) => reused = reused.max(n),
            Err(m) => {
                self.bg.pool.retain(|s| s.id != sess);
                self.bg.failed += 1;
                self.bg.mode = Mode::Recovery;
                eprintln!("[bg] job {id} refused: {m}");
                self.out.line(&format!("JERR {id} {m}"));
                return;
            }
        }
        self.out.line(&format!("JACK {id} {sess} {reused} {}", ids.len()));
        eprintln!("[bg] job {id} on session {sess}: {} tokens, {reused} held", ids.len());
        self.bg.jobs.push_back(Job { id, ids, work, sess, t0: Instant::now(), catch_up: reused > 0 });
        self.bg_reserve_sync();
    }

    /// NemoChonk: room for the job's prompt and what it writes, at once; and an empty session starts from the longest checkpoint of the foreground conversation that
    /// the prompt agrees with: its caches are copied on the cards instead of read again (UR5K-14; a compacted conversation shares the system prompt and the tools:
    /// 28,359 tokens, 30 s of the engine, in production). Returns the tokens it then holds. `WM_BG_SEED=0`: it reads them.
    fn bg_prepare(&mut self, sess: u64, ids: &[u32], new: usize) -> Result<usize, String> {
        if !lang().nemo {
            return Ok(0);
        }
        let Some(s) = self.bg.pool.iter_mut().find(|s| s.id == sess) else { return Ok(0) };
        self.en.fit(&mut s.st, ids.len() + new)?;
        if !s.held.is_empty() || std::env::var("WM_BG_SEED").as_deref() == Ok("0") {
            return Ok(0);
        }
        let Some(from) = self.st.as_mut() else { return Ok(0) };
        let same = crate::vision::common_cells(common(&self.resident, ids), &self.spans, &[]);
        let Some(ck) = self.ckpts.iter().rev().find(|c| c.pos <= same && c.pos + 1 < ids.len() && c.pos >= super::CKPT_ANCHOR_MIN) else { return Ok(0) };
        let t = Instant::now();
        if !self.en.seed(&mut s.st, from, ck)? {
            return Ok(0);
        }
        s.held = ids[..ck.pos].to_vec();
        eprintln!("[bg] session {sess} starts with {} tokens of the foreground conversation, copied in {:.0} ms", ck.pos, t.elapsed().as_secs_f64() * 1e3);
        Ok(ck.pos)
    }

    /// SC144-9: instead of dropping the foreground conversation for a request that shares little of it (`common`
    /// tokens), set it aside as a parked pool session (one at most) with its checkpoints. True: it was parked and
    /// `self.st` is empty; false: nothing changed (too short, parking off, or the state cannot be parked).
    pub(super) fn bg_park(&mut self, common: usize) -> bool {
        let n = self.resident.len();
        if !self.bg.cfg.park || n < self.bg.cfg.park_min || common * 2 >= n {
            return false;
        }
        let Some(st) = self.st.take() else { return false };
        let (held, ckpts, spans) = (std::mem::take(&mut self.resident), std::mem::take(&mut self.ckpts), std::mem::take(&mut self.spans));
        match self.bg_park_state(st, held, spans, ckpts, "foreground conversation") {
            Ok(()) => true,
            Err(Some((st, held, spans, ckpts))) => {
                self.st = Some(st);
                self.resident = held;
                self.spans = spans;
                self.ckpts = ckpts;
                false
            }
            Err(None) => true, // dropped (parking failed); `self.st` is empty, as after parking
        }
    }

    /// SC144-9 / SC144-11: park a state with its tokens and checkpoints (the oldest parked one goes when
    /// `park_slots` are taken). Err(Some(..)): it cannot be parked, given back unchanged; Err(None): parking failed
    /// and the state was dropped.
    #[allow(clippy::type_complexity)]
    fn bg_park_state(&mut self, mut st: AnyState, held: Vec<u32>, spans: Vec<crate::vision::Span>, ckpts: Vec<wm_engine::TpCheckpoint>, what: &str) -> Result<(), Option<(AnyState, Vec<u32>, Vec<crate::vision::Span>, Vec<wm_engine::TpCheckpoint>)>> {
        let t = Instant::now();
        match self.en.park(&mut st) {
            Ok(true) => {}
            Ok(false) => return Err(Some((st, held, spans, ckpts))),
            Err(m) => {
                // the state is in an unknown condition: dropped, as without parking
                eprintln!("[bg] parking failed ({m}); the conversation is dropped");
                return Err(None);
            }
        }
        while self.bg.pool.iter().filter(|s| s.parked).count() >= self.bg.cfg.park_slots.max(1) {
            let i = (0..self.bg.pool.len()).filter(|&i| self.bg.pool[i].parked).min_by_key(|&i| self.bg.pool[i].used).unwrap();
            let old = self.bg.pool.remove(i);
            eprintln!("[bg] parked session {} released ({} tokens): a newer conversation is parked", old.id, old.held.len());
        }
        let id = self.bg.next_sess;
        self.bg.next_sess += 1;
        eprintln!("[bg] {what} parked as session {id}: {} tokens, {} checkpoints, in {:.0} ms", held.len(), ckpts.len(), t.elapsed().as_secs_f64() * 1e3);
        self.bg.pool.push(Sess { st, held, spans, id, used: Instant::now(), parked: true, ckpts });
        Ok(())
    }

    /// SC144-9: drop the parked conversation (its memory is needed now).
    pub(super) fn bg_unpark(&mut self) -> bool {
        let Some(i) = (0..self.bg.pool.len()).filter(|&i| self.bg.pool[i].parked).min_by_key(|&i| self.bg.pool[i].used) else { return false };
        let old = self.bg.pool.remove(i);
        eprintln!("[bg] parked session {} released for memory ({} tokens)", old.id, old.held.len());
        drop(old);
        let _ = self.en.sync();
        true
    }

    /// R5K-3: the parked conversations go; with `all`, the background jobs (the server plans them again) and every session.
    pub(super) fn bg_drop_idle(&mut self, all: bool) -> usize {
        while all && !self.bg.jobs.is_empty() {
            self.bg_fail("the conversation needs the memory".into());
        }
        let n = self.bg.pool.len();
        self.bg.pool.retain(|s| !(all || s.parked));
        let _ = self.en.sync();
        n - self.bg.pool.len()
    }

    /// SC144-7: the engine keeps `reserve_mb` free from the foreground's KV promotion and growth while a job is queued.
    pub(super) fn bg_reserve_sync(&mut self) {
        let hold = self.bg.reserve_until.is_some_and(|t| Instant::now() < t);
        let want = if self.bg.jobs.is_empty() && !hold { 0 } else { self.bg.cfg.reserve_mb << 20 };
        if want != self.bg.reserve_set {
            self.en.set_reserve(want);
            self.bg.reserve_set = want;
            eprintln!("[bg] foreground KV reserve {} MiB", want >> 20);
        }
    }

    /// A new pool session, when there is room (sessions and device memory); else the idle least recently used one is
    /// released first.
    fn bg_new_session(&mut self) -> Result<u64, String> {
        if self.bg.cfg.fault == "create" {
            return Err("fault injection: create".into());
        }
        if self.bg.cfg.sessions == 0 {
            return Err("background sessions are off (WM_BG_SESSIONS=0)".into());
        }
        if self.bg.pool.iter().filter(|s| !s.parked).count() >= self.bg.cfg.sessions {
            let Some(i) = (0..self.bg.pool.len()).filter(|&i| !self.bg.pool[i].parked && !self.bg.busy(self.bg.pool[i].id)).min_by_key(|&i| self.bg.pool[i].used) else {
                return Err("every background session is busy".into());
            };
            let old = self.bg.pool.remove(i);
            eprintln!("[bg] session {} released ({} tokens)", old.id, old.held.len());
            drop(old);
        }
        // memory: every card needs the room; idle sessions are released for it, least recently used first (16 GB
        // cards: the sessions of earlier jobs can hold what a new one needs)
        let need = self.bg.cfg.min_free_mb << 20;
        let mut demoted = false;
        let free = loop {
            let free = self.en.free_mem()?;
            let Some(f) = free.iter().copied().find(|&f| f < need) else {
                break free;
            };
            // the foreground's small prompt scratch costs 15 ms to make again
            if self.st.as_mut().is_some_and(|st| self.en.shed(st)) {
                self.en.sync()?;
                continue;
            }
            // SC144-9: a parked conversation goes first (it saves a re-read only if it comes back)
            let Some(i) = (0..self.bg.pool.len()).filter(|&i| !self.bg.busy(self.bg.pool[i].id)).min_by_key(|&i| (!self.bg.pool[i].parked, self.bg.pool[i].used)) else {
                // SC144-7: a promoted foreground KV gives its memory back (it decodes from paged KV until a later
                // prompt can promote it again with the reserve left free)
                if self.bg.cfg.demote && !demoted {
                    if let Some(st) = self.st.as_mut() {
                        if self.en.demote(st)? {
                            demoted = true;
                            self.en.sync()?;
                            eprintln!("[bg] foreground KV demoted to paged for a background session ({} MiB free on a card before)", f >> 20);
                            continue;
                        }
                    }
                }
                return Err(format!("memory: {} MiB free on a card, a background session needs {} MiB (WM_BG_MIN_FREE_MB)", f >> 20, need >> 20));
            };
            let old = self.bg.pool.remove(i);
            eprintln!("[bg] session {} released for memory ({} tokens; {} MiB free on a card)", old.id, old.held.len(), f >> 20);
            drop(old);
            self.en.sync()?;
        };
        self.en.mem_log("before a background session");
        let st = self.en.new_state_opts(self.max_ctx, wm_engine::StateOpts::background())?;
        let id = self.bg.next_sess;
        self.en.mem_log(&format!("with background session {id}"));
        self.bg.next_sess += 1;
        let after = self.en.free_mem()?;
        eprintln!(
            "[bg] session {id} created: {} MiB of device memory per card",
            free.iter().zip(&after).map(|(a, b)| (a.saturating_sub(*b) >> 20).to_string()).collect::<Vec<_>>().join(" / ")
        );
        self.bg.pool.push(Sess { st, held: vec![], spans: vec![], id, used: Instant::now(), parked: false, ckpts: vec![] });
        Ok(id)
    }

    fn bg_finish(&mut self, j: Job, fin: &str) {
        if let Some(s) = self.bg.pool.iter_mut().find(|s| s.id == j.sess) {
            if let Err(m) = self.en.settle(&mut s.st) {
                eprintln!("[bg] session {} dropped: {m}", j.sess);
                self.bg.pool.retain(|s| s.id != j.sess);
            }
        }
        let (made, held) = match (&j.work, self.bg.sess_mut(j.sess)) {
            (Work::Gen { made, .. }, s) => (*made, s.map_or(0, |s| s.held.len())),
            (Work::Prefill { .. }, s) => (0, s.map_or(0, |s| s.held.len())),
        };
        let ms = j.t0.elapsed().as_secs_f64() * 1e3;
        // a generation's session holds a conversation nobody continues: give it back. Not when it met its limit: the server may go on
        // where it stopped (UP5K-5, a job whose prompt is this one's and what it wrote), without reading the prompt again. Idle, it is
        // the first to go when another session needs the place or the memory.
        if matches!(j.work, Work::Gen { .. }) {
            if keeps_session(fin) || fin == "cancel" && self.bg_back(j.sess) {
                if let Some(s) = self.bg.pool.iter_mut().find(|s| s.id == j.sess) {
                    s.used = Instant::now();
                    // NM46: idle, it would hold slots of the experts; it comes back by itself when it is needed
                    if lang().nemo {
                        if let Err(m) = self.en.park(&mut s.st) {
                            eprintln!("[bg] session {} dropped: {m}", j.sess);
                            self.bg.pool.retain(|s| s.id != j.sess);
                        }
                    }
                }
            } else {
                eprintln!("[bg] session {} released: its job has ended ({held} tokens)", j.sess);
                self.bg.pool.retain(|s| s.id != j.sess);
            }
            if fin != "cancel" && self.bg.cfg.reserve_hold_s > 0.0 {
                self.bg.reserve_until = Some(Instant::now() + std::time::Duration::from_secs_f64(self.bg.cfg.reserve_hold_s));
            }
        } else if matches!(j.work, Work::Prefill { .. }) && self.bg.reserve_until.is_some() {
            self.bg.reserve_until = None;
        } else if std::env::var("WM_BG_TRIM").as_deref() == Ok("0") {
        } else if let Some(i) = self.bg.pool.iter().position(|s| s.id == j.sess) {
            let s = &mut self.bg.pool[i];
            self.en.trim(&mut s.st);
        }
        self.out.line(&format!("JDONE {} {made} {held} {ms:.0} {fin}", j.id));
        eprintln!("[bg] job {} {fin}: {made} made, {held} held, {ms:.0} ms", j.id);
        if self.bg.jobs.is_empty() && self.bg.mode != Mode::Recovery {
            self.bg.mode = Mode::FullSpeed;
        }
        self.bg_reserve_sync();
    }

    /// UR5K-41: a job was stopped while it wrote, mostly because its answer went astray, and the server asks the same again with another beginning. Its session goes back to the
    /// end of the question, so that only what comes behind is read (a compaction's question: 45,000 tokens, half of its engine time). False: nothing to go back to.
    fn bg_back(&mut self, sess: u64) -> bool {
        let Some(s) = self.bg.pool.iter_mut().find(|s| s.id == sess) else { return false };
        let Some(ck) = s.ckpts.first().filter(|c| c.pos <= s.held.len() && self.en.checkpoint_fits(&mut s.st, c)) else { return false };
        if let Err(m) = self.en.restore(&mut s.st, ck) {
            eprintln!("[bg] session {sess} cannot go back to its question: {m}");
            return false;
        }
        s.held.truncate(ck.pos);
        eprintln!("[bg] session {sess} goes back to the end of its question, {} tokens", ck.pos);
        true
    }

    fn bg_fail(&mut self, m: String) {
        let j = self.bg.jobs.pop_front().unwrap();
        self.bg.pool.retain(|s| s.id != j.sess);
        self.bg.failed += 1;
        self.bg.mode = Mode::Recovery;
        self.out.line(&format!("JERR {} {m}", j.id));
        eprintln!("[bg] job {} failed: {m}; its session is dropped, the foreground is untouched", j.id);
        self.bg_reserve_sync();
    }

    /// One slice of the first job (`idle`: the foreground is idle). Returns true when there was work.
    pub(super) fn bg_slice(&mut self, idle: bool) -> bool {
        if self.bg.jobs.is_empty() {
            return false;
        }
        let t = Instant::now();
        let at = self.bg.jobs.front().and_then(|j| self.bg.pool.iter().find(|s| s.id == j.sess)).map_or(0, |s| s.held.len());
        if let Err(m) = self.bg_slice_inner(idle) {
            self.bg_fail(m);
        }
        if trace_on() {
            eprintln!("[bg] slice at {at} idle={idle} {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
            if self.bg.slices % 32 == 0 {
                let free = self.en.free_mem().unwrap_or_default().iter().map(|b| (b >> 20).to_string()).collect::<Vec<_>>().join(",");
                eprintln!("[bg] state: mode {} jobs {} pool {} free {free} MiB, slices {}", self.bg.label().name(), self.bg.jobs.len(), self.bg.pool.len(), self.bg.slices);
            }
        }
        self.bg.slices += 1;
        if !(idle && self.bg.cfg.carry) {
            self.bg.bg_s += t.elapsed().as_secs_f64();
        }
        true
    }

    fn bg_slice_inner(&mut self, idle: bool) -> Result<(), String> {
        if self.bg.cfg.fault == "slice" {
            return Err("fault injection: slice".into());
        }
        // the foreground's work is finished before a background session uses the shared kernel scratch
        self.en.sync()?;
        let asked = matches!(self.bg.jobs.front().map(|j| &j.work), Some(Work::Prefill { chunk }) if *chunk > 0);
        // T066: how long the foreground has been quiet (idle slices only, with `carry`)
        let quiet = self.bg.last_fg.elapsed().as_secs_f64();
        let ramp = idle && self.bg.cfg.carry && self.bg.cfg.ramp_s > 0.0;
        let chunk = match self.bg.jobs.front().map(|j| &j.work) {
            Some(Work::Prefill { chunk }) if *chunk > 0 => *chunk,
            _ if idle && ramp && quiet >= self.bg.cfg.far_s => self.bg.cfg.chunk_far,
            _ if idle => self.bg.cfg.chunk_idle,
            _ => self.bg.cfg.chunk,
        }
        .min(self.bg.cfg.chunk_max);
        // windows: between foreground tokens (`win_rows`), or just after the foreground's last one (the ramp)
        let (use_win, win_n) = if idle { (ramp && quiet < self.bg.cfg.ramp_s, 8) } else { (self.bg.cfg.win_rows > 0, self.bg.cfg.win_rows) };
        let en = &self.en;
        let bg = &mut self.bg;
        let job = bg.jobs.front_mut().unwrap();
        let sess = bg.pool.iter_mut().find(|s| s.id == job.sess).ok_or("the job's session is gone")?;
        sess.used = Instant::now();
        let n = job.ids.len();
        let fed = sess.held.len();
        // the prompt: all but its last token
        if fed + 1 < n {
            // between foreground tokens: decode's windows where the session allows them (resident KV), else a chunk
            // a piece that can wait after a block needs neither (and a window would drop it)
            let parts = !asked && bg.cfg.long > 0 && en.reads_parts();
            let win = if asked || !use_win || parts { None } else { en.short_window(&sess.st) };
            let b = match win {
                Some(w) => {
                    let b = (fed + win_n).min(n - 1);
                    en.feed_rows(&mut sess.st, &job.ids[fed..b], job.ids[b], w)?;
                    b
                }
                None if parts => {
                    let (rx, pending, quit) = (&self.rx, &mut self.pending, &mut self.quit);
                    // beside a reply after every block; else for a request, or the end of this very job
                    let mut stop = || !idle || poll(rx, pending, quit) || pending.iter().any(|l| !is_job_line(l) || l.trim().strip_prefix("JSTOP ").is_some_and(|v| v.trim() == job.id));
                    let most = if idle && lang().nemo { chunk } else { bg.cfg.long };
                    let got = en.prefill_part(&mut sess.st, &job.ids[fed..n - 1], job.ids[n - 1], most, &mut stop)?.unwrap_or(0);
                    if got == 0 {
                        // the host still gathers the piece's rows: nothing to run, and no news
                        if en.staging(&sess.st) {
                            if idle {
                                std::thread::sleep(std::time::Duration::from_micros(200));
                            }
                            return Ok(());
                        }
                        let at = fed + en.reading(&sess.st).map_or(0, |r| r.1);
                        self.out.line(&format!("JP {} {at} {n} {:.0}", job.id, job.t0.elapsed().as_secs_f64() * 1e3));
                        return Ok(());
                    }
                    fed + got
                }
                None if lang().nemo => {
                    let most = if idle { chunk.min(bg.piece) } else { chunk };
                    let b = (fed + most).min(n - 1);
                    let (rx, pending, quit) = (&self.rx, &mut self.pending, &mut self.quit);
                    // a request, or the end of this very job; other lines about jobs wait. While a reply is written: its end (UR5K-41), which `poll` takes from the lines
                    let mut halt = false;
                    let mut stop = || {
                        halt |= poll(rx, pending, quit);
                        halt || pending.iter().any(|l| idle && !is_job_line(l) || l.trim().strip_prefix("JSTOP ").is_some_and(|v| v.trim() == job.id))
                    };
                    let got = en.prefill_until(&mut sess.st, &job.ids[fed..b], job.ids[b], &mut stop)?;
                    self.halted |= halt && !idle;
                    if let Some((t, blocks)) = en.given_up(&mut sess.st) {
                        eprintln!("[bg] job {}: a piece of {t} tokens at {} given up after {blocks} blocks", job.id, fed + got);
                    }
                    if idle {
                        bg.piece = if fed + got < b { (most / 2).max(1024) } else { most.saturating_mul(2) };
                    }
                    fed + got
                }
                None => {
                    let b = (fed + chunk).min(n - 1);
                    en.prefill(&mut sess.st, &job.ids[fed..b], job.ids[b])?;
                    b
                }
            };
            if b == fed {
                return en.sync();
            }
            sess.held.extend_from_slice(&job.ids[fed..b]);
            if b + 1 == n && n >= KEEP_FROM && sess.ckpts.is_empty() && lang().nemo && matches!(job.work, Work::Gen { .. }) && std::env::var("WM_BG_KEEP_ASKED").as_deref() != Ok("0") {
                sess.ckpts.extend(en.checkpoint(&mut sess.st)?);
            }
            let line = format!("JP {} {b} {n} {:.0}", job.id, job.t0.elapsed().as_secs_f64() * 1e3);
            en.sync()?;
            self.out.line(&line);
            if b + 1 == n && matches!(self.bg.jobs.front().unwrap().work, Work::Prefill { .. }) {
                let j = self.bg.jobs.pop_front().unwrap();
                self.bg_finish(j, "length");
            }
            return Ok(());
        }
        let Work::Gen { q, seq, cur, made, rng, nd, copier } = &mut job.work else {
            let j = bg.jobs.pop_front().unwrap();
            self.bg_finish(j, "length");
            return Ok(());
        };
        // one step: a generated token (the first from the prompt's last one) or, with drafts, one verified window
        // (T050: the foreground's speculative step and its accept rule)
        let st = &mut sess.st;
        let fast = q.fast();
        let dev_top = !fast && q.logprobs < 0 && std::env::var("WM_GPU_TOPK").as_deref() != Ok("0");
        let (dq, dr) = drafts_as(q, en.drafts_inside());
        let mut lim = Limits::of(q, dq.is_some(), self.depth, self.chain_min);
        let inside = en.drafts_inside();
        if !(bg.cfg.spec && (inside || self.mtp && en.state_has_mtp(st))) {
            lim.depth = 0;
        }
        // tokens this step may still emit: the request's, and the context's
        let room = (q.max_new - *made).min(self.max_ctx.saturating_sub(sess.held.len() + 2)).max(1);
        let feed = cur.unwrap_or(job.ids[n - 1]);
        let mut drafts: Vec<u32> = std::mem::take(&mut nd.toks).into_iter().map(|x| x.0).collect();
        drafts.truncate((room - 1).min(lim.depth));
        // drafts the engine makes inside its window
        let mut own = if inside { (room - 1).min(lim.depth) } else { 0 };
        let copied = !nd.copied.is_empty();
        if copied {
            drafts = std::mem::take(&mut nd.copied);
        } else if lim.depth > 0 && q.logprobs < 0 && cur.is_some() && inside {
            if copier.is_none() {
                *copier = en.copier(seq, q.copy);
            }
            let v = copier.as_mut().map_or(vec![], |c| c.next(copy_rows(en, room)));
            if !v.is_empty() {
                (drafts, own) = (v, 0);
            }
        }
        let mut win = vec![feed];
        win.extend_from_slice(&drafts);
        let toks = if drafts.is_empty() && own == 0 {
            let tok = if fast {
                en.forward_greedy(st, feed)?
            } else if dev_top {
                let r = en.forward_topk(st, feed, dev_k(q, seq))?;
                draw(&row_dist(en, st, q, &r, false, 0, seq)?, rng, None)
            } else {
                let lg = en.forward(st, feed)?.logits;
                draw(&dist(&lg, q, seq), rng, None)
            };
            vec![tok]
        } else {
            let lenient = if copied { 0.0 } else { q.lenient.unwrap_or_else(|| if lang().nemo { 0.0 } else { lenient_default() }).clamp(0.0, 1.0) as f64 };
            let spec = Spec { q, fast, dev_top, lp: false, lenient, draft_temp: dq.as_ref().map_or(0.0, |r| r.temperature), draws: dr.as_ref() };
            spec.window(en, st, &mut win, own, seq, &nd.qd, rng, &mut Lenient::default(), &mut None, &mut [0f64; 4])?.0
        };
        let keep = toks.len(); // the state holds win[..keep]
        let tok = *toks.last().unwrap();
        let end = wrote(&mut sess.held, &win, &toks, (q, seq, cur, made, copier), self.max_ctx);
        if end.is_none() && lim.depth > 0 && !inside {
            let w: &[u32] = if drafts.is_empty() { &[] } else { &win };
            if copier.is_none() && q.logprobs < 0 {
                *copier = en.copier(seq, q.copy);
            }
            let room = (q.max_new - *made).min(self.max_ctx.saturating_sub(sess.held.len() + 2)).max(1);
            nd.next_or_copy(en, st, w, if drafts.is_empty() { 0 } else { keep }, tok, lim, dq.as_ref(), rng, copier.as_mut(), room)?;
        }
        en.sync()?;
        let lines: Vec<String> = toks.iter().map(|t| format!("JT {} {t}", job.id)).collect();
        self.out.lines(&lines);
        if let Some(fin) = end {
            let j = self.bg.jobs.pop_front().unwrap();
            self.bg_finish(j, fin);
        }
        Ok(())
    }

    /// Whether the job in front writes and may do so in the foreground's windows (NM126).
    pub(super) fn bg_joins(&self, fg: &AnyState) -> bool {
        let (b, topk) = (&self.bg, std::env::var("WM_GPU_TOPK").as_deref() != Ok("0"));
        b.cfg.joint && b.cfg.share > 0.0 && (self.en.drafts_inside() || joint_qwen()) && b.jobs.front().is_some_and(|j| match &j.work {
            Work::Gen { q, cur: Some(_), .. } => {
                q.logprobs < 0 && (q.fast() || topk) && b.pool.iter().any(|s| s.id == j.sess && (self.en.drafts_inside() || self.en.can_join(fg, &s.st)))
            }
            _ => false,
        })
    }
    /// One window for the foreground's `fg` and the job in front; the foreground's tokens. None: there is no job that could join.
    pub(super) fn bg_joint(&mut self, fg: Half) -> Result<Option<Vec<u32>>, String> {
        if !self.bg_joins(fg.st) {
            return Ok(None);
        }
        let en = &self.en;
        let bg = &mut self.bg;
        let job = bg.jobs.front_mut().unwrap();
        let sess = bg.pool.iter_mut().find(|s| s.id == job.sess).unwrap();
        sess.used = Instant::now();
        let Work::Gen { q, seq, cur, made, rng, nd, copier } = &mut job.work else { return Ok(None) };
        let inside = en.drafts_inside();
        let (fast, (dq, dr)) = (q.fast(), drafts_as(q, inside));
        let room = (q.max_new - *made).min(self.max_ctx.saturating_sub(sess.held.len() + 2)).max(1);
        let rows = wm_engine::nemo::JOINT - fg.win.len() - fg.own;
        let lim = Limits::of(q, dq.is_some(), self.depth, self.chain_min);
        let depth = if bg.cfg.spec && (inside || self.mtp && en.state_has_mtp(&sess.st)) { lim.depth } else { 0 };
        let mut win = vec![cur.unwrap()];
        let copied = !nd.copied.is_empty();
        if !inside {
            let d = if copied { std::mem::take(&mut nd.copied) } else { std::mem::take(&mut nd.toks).into_iter().map(|x| x.0).collect() };
            win.extend(d.into_iter().take((room - 1).min(rows - 1)));
        } else if depth > 0 {
            if copier.is_none() {
                *copier = en.copier(seq, q.copy);
            }
            let sizes: Vec<usize> = [3, 4, 6].into_iter().filter(|&n| n <= rows.min(room)).collect();
            win.extend(copier.as_mut().map_or(vec![], |c| c.next(&sizes)));
        }
        let own = if inside && win.len() == 1 { (room - 1).min(depth).min(bg.cfg.joint_drafts) } else { 0 };
        let lenient = if copied { 0.0 } else { q.lenient.unwrap_or_else(|| if inside { 0.0 } else { lenient_default() }).clamp(0.0, 1.0) as f64 };
        let spec = Spec { q, fast, dev_top: !fast, lp: false, lenient, draft_temp: 0.0, draws: dr.as_ref() };
        let [mine, toks] = Spec::joint(en, fg, Half { spec: &spec, st: &mut sess.st, win: &mut win, own, seq, qd: if copied { &[] } else { &nd.qd }, rng, ln: &mut Lenient::default() })?;
        let end = wrote(&mut sess.held, &win, &toks, (q, seq, cur, made, copier), self.max_ctx);
        bg.joint += 1;
        if let (None, Some(tok), true, false) = (end, *cur, depth > 0, inside) {
            if copier.is_none() {
                *copier = en.copier(seq, q.copy);
            }
            let room = (q.max_new - *made).min(self.max_ctx.saturating_sub(sess.held.len() + 2)).max(1);
            nd.next_or_copy(en, &mut sess.st, &win, toks.len(), tok, lim, dq.as_ref(), rng, copier.as_mut(), room)?;
        }
        let lines: Vec<String> = toks.iter().map(|t| format!("JT {} {t}", job.id)).collect();
        self.out.lines(&lines);
        if let Some(fin) = end {
            let j = self.bg.jobs.pop_front().unwrap();
            self.bg_finish(j, fin);
        }
        Ok(Some(mine))
    }

    /// A foreground request begins: the busy-time counters restart (T065: with `carry`, the background's overshoot of the
    /// share so far, at most a second, is the new request's starting debt).
    pub(super) fn bg_new_request(&mut self) {
        // a job that gets nothing beside a reply must not keep the experts' slots meanwhile
        if self.bg.cfg.share <= 0.0 {
            for s in &mut self.bg.pool {
                let _ = self.en.settle(&mut s.st);
            }
        }
        let b = &mut self.bg;
        let ratio = b.cfg.share / (1.0 - b.cfg.share);
        b.bg_s = if b.cfg.carry { (b.bg_s - ratio * b.fg_s).clamp(0.0, 1.0) } else { 0.0 };
        b.fg_s = 0.0;
        b.last_fg = Instant::now();
    }

    /// Between foreground decode steps: a background slice if the share allows it. `fg`: the foreground's busy time
    /// since the last call.
    pub(super) fn bg_between(&mut self, fg: f64) {
        self.bg_take_lines();
        self.bg.fg_s += fg;
        self.bg.last_fg = Instant::now();
        // as many slices as the share allows, until they add `gap_ms` to the foreground's token gap
        let t = Instant::now();
        while !self.bg.jobs.is_empty()
            && may_run(self.bg.cfg.share, self.bg.fg_s, self.bg.bg_s)
            && t.elapsed().as_secs_f64() * 1e3 < self.bg.cfg.gap_ms
        {
            // AQ8: the first job's piece waits for the host, not for the cards
            if self.bg.jobs.front().and_then(|j| self.bg.pool.iter().find(|s| s.id == j.sess)).is_some_and(|s| self.en.staging(&s.st)) {
                break;
            }
            self.bg_slice(false);
        }
    }

    /// While the foreground is idle: slices back to back until a line arrives. Returns that line, if any.
    pub(super) fn bg_idle(&mut self) -> Option<Ctl> {
        loop {
            self.bg_take_lines();
            if let Some(l) = self.pending.pop_front() {
                return Some(Ctl::Line(l));
            }
            match self.rx.try_recv() {
                Ok(Ctl::Line(l)) if is_job_line(&l) => {
                    self.bg_line(l.trim());
                    continue;
                }
                Ok(c) => return Some(c),
                Err(mpsc::TryRecvError::Disconnected) => return Some(Ctl::Eof),
                Err(mpsc::TryRecvError::Empty) => {}
            }
            if !self.bg_slice(true) {
                return None;
            }
            // `QUIT`, or the end of the input, came during a slice
            if self.quit {
                return Some(Ctl::Eof);
            }
        }
    }

    /// COMMITTING: at a GEN, adopt the pool session that agrees with the prompt the furthest, when that beats what
    /// the foreground can reuse. Returns the adopted session's held length.
    pub(super) fn bg_adopt(&mut self, prompt: &[u32], req_spans: &[crate::vision::Span]) -> Option<usize> {
        let fg_common = crate::vision::common_cells(common(&self.resident, prompt), &self.spans, req_spans);
        let fg = if fg_common == self.resident.len() && prompt.len() > self.resident.len() {
            fg_common
        } else {
            self.ckpts.iter().map(|c| c.pos).filter(|&p| p <= fg_common && p + 1 < prompt.len()).max().unwrap_or(0)
        };
        // SC144-9: a parked conversation that the prompt leaves inside: adopted when one of its own checkpoints lies in
        // the common part (the request then restores it, as it would have without the unrelated request in between)
        let parked = self.bg.pool.iter().filter(|s| s.parked).filter_map(|s| {
            let c = crate::vision::common_cells(common(&s.held, prompt), &s.spans, req_spans);
            let p = pick_parked(prompt.len(), s.held.len(), c, s.ckpts.iter().map(|k| k.pos))?;
            (p >= fg + self.bg.cfg.adopt_min).then_some((s.id, p))
        }).max_by_key(|x| x.1);
        // V1: a session whose pictures are not the request's (same place, same picture) cannot be used
        let cand: Vec<(u64, &[u32])> = self.bg.pool.iter()
            .filter(|s| crate::vision::common_cells(s.held.len(), &s.spans, req_spans) == s.held.len())
            .map(|s| (s.id, s.held.as_slice()))
            .collect();
        let Some((sid, held)) = better(pick_adopt(prompt, &cand, fg, self.bg.cfg.adopt_min), parked) else {
            // NM152: a prepared conversation that is of no use says why (in service one was passed over without a word, 14 s of reading)
            for s in &self.bg.pool {
                let same = common(&s.held, prompt);
                if let Some(m) = why_not(prompt.len(), s.held.len(), same, crate::vision::common_cells(same, &s.spans, req_spans), fg, self.bg.cfg.adopt_min) {
                    eprintln!("[bg] session {} ({} tokens{}) not taken over: {m}; the prompt has {}, the foreground gives {fg}", s.id, s.held.len(), if s.parked { ", parked" } else { "" }, prompt.len());
                }
            }
            return None;
        };
        if self.bg.cfg.fault == "adopt" {
            eprintln!("[bg] fault injection: adopt refused; the foreground goes on as before");
            return None;
        }
        // a job on that session stops at its last complete slice (its held tokens are exact); a piece that waits there is finished first if the prompt has all of it
        let mut held = held;
        if let Some(i) = self.bg.jobs.iter().position(|j| j.sess == sid) {
            let j = self.bg.jobs.remove(i).unwrap();
            if let Some(s) = self.bg.pool.iter_mut().find(|s| s.id == sid) {
                let at = s.held.len();
                match self.en.reading(&s.st) {
                    Some((t, _)) if at == held && at + t < prompt.len() && common(prompt, &j.ids) >= at + t => match self.en.prefill_part(&mut s.st, &j.ids[at..at + t], prompt[at + t], t, &mut || false) {
                        Ok(got) => {
                            s.held.extend_from_slice(&j.ids[at..at + got.unwrap_or(0)]);
                            held = s.held.len();
                        }
                        Err(m) => {
                            eprintln!("[bg] session {sid} dropped: {m}");
                            self.bg_finish(j, "cancel");
                            self.bg.pool.retain(|s| s.id != sid);
                            return None;
                        }
                    },
                    Some(_) => _ = self.en.settle(&mut s.st),
                    None => {}
                }
            }
            self.bg_finish(j, "cancel");
        }
        if self.en.sync().is_err() {
            return None;
        }
        let i = self.bg.pool.iter().position(|s| s.id == sid)?;
        let s = self.bg.pool.remove(i);
        let (was_parked, own_ckpts) = (s.parked, s.ckpts);
        let old_st = std::mem::replace(&mut self.st, Some(s.st));
        let old_held = std::mem::replace(&mut self.resident, s.held);
        let old_spans = std::mem::replace(&mut self.spans, s.spans);
        // SC144-8: a checkpoint at a position both states hold is a state of that prefix, valid for the adopted state
        // too (the anchor after the system block: a later switch away and back restores it instead of reading the
        // whole prompt); the others go. `WM_CKPT_KEEP_ADOPT=0`: none kept, as before.
        // V1: ... and only before the first picture the two do not share
        let keep_to = if std::env::var("WM_CKPT_KEEP_ADOPT").as_deref() == Ok("0") { 0 } else { crate::vision::common_cells(common(&old_held, &self.resident), &old_spans, &self.spans) };
        let (before, mut kept) = (self.ckpts.len(), vec![]);
        // SC144-11: when a parked conversation comes back, the one it replaces (a side conversation) is parked in turn,
        // with all its checkpoints (those both hold are copied for the adopted state)
        let park_old = was_parked && self.bg.cfg.park && self.bg.cfg.park_slots >= 2 && old_st.is_some() && old_held.len() >= self.bg.cfg.park_min && !self.bg.cfg.keep_old;
        let old_ckpts = if park_old { self.ckpts.iter().filter_map(|c| c.try_clone()).collect() } else { vec![] };
        if let Some(st) = self.st.as_mut() {
            for c in std::mem::take(&mut self.ckpts) {
                if c.pos > 0 && c.pos <= keep_to && self.en.checkpoint_fits(st, &c) {
                    kept.push(c);
                }
            }
        }
        if before > 0 {
            eprintln!("[bg] adoption keeps {} of {before} checkpoints (at or below {keep_to})", kept.len());
        }
        self.ckpts = kept;
        // SC144-9: a parked conversation's own checkpoints come back with it
        if !own_ckpts.is_empty() {
            let n = own_ckpts.len();
            for c in own_ckpts {
                if !self.ckpts.iter().any(|k| k.pos == c.pos) {
                    self.ckpts.push(c);
                }
            }
            self.ckpts.sort_by_key(|c| c.pos);
            eprintln!("[bg] the parked conversation comes back with {n} checkpoints of its own");
        }
        if park_old {
            // parked before the adopted state is promoted: its memory is back first
            let st = old_st.unwrap();
            if let Err(Some((st, ..))) = self.bg_park_state(st, old_held, old_spans, old_ckpts, "the conversation left for a parked one") {
                drop(st);
            }
        } else if self.bg.cfg.keep_old {
            if let Some(st) = old_st {
                let id = self.bg.next_sess;
                self.bg.next_sess += 1;
                self.bg.pool.push(Sess { st, held: old_held, spans: old_spans, id, used: Instant::now(), parked: false, ckpts: vec![] });
            }
        } else {
            drop(old_st); // released: its memory goes back before the new foreground reads the rest of the prompt
        }
        // its KV goes resident now when it fits (the old foreground's memory is back)
        let t = Instant::now();
        let promoted = match self.st.as_mut().map(|st| self.en.adopt(st)) {
            Some(Ok(p)) => p,
            Some(Err(m)) => {
                eprintln!("[bg] adopted session {sid} could not be promoted ({m}); it decodes from paged KV");
                false
            }
            None => false,
        };
        self.bg.adopted += 1;
        eprintln!(
            "[bg] adopted {}session {sid}: {held} of {} prompt tokens held (foreground could reuse {fg}); KV promoted {promoted} in {:.0} ms",
            if was_parked { "parked " } else { "" },
            prompt.len(),
            t.elapsed().as_secs_f64() * 1e3
        );
        Some(held)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn share_budget() {
        assert!(!may_run(0.0, 10.0, 0.0));
        assert!(may_run(0.25, 0.3, 0.09)); // 0.09 <= 0.1
        assert!(!may_run(0.25, 0.3, 0.2));
        assert!(may_run(0.5, 1.0, 1.0));
    }

    #[test]
    fn a_session_passed_over_says_why() {
        // the numbers of the case in service: 54,873 tokens held, a prompt of 60,310, 16,488 in the foreground
        let w = |same, cells| why_not(60310, 54873, same, cells, 16488, 64);
        assert!(w(54870, 54870).unwrap().contains("part at 54870, 3 tokens before its end"));
        assert!(w(54873, 20000).unwrap().contains("a picture at 20000"));
        assert_eq!(w(16500, 16500), None); // hardly more than the foreground gives: nothing lost
        assert_eq!(why_not(100, 0, 0, 0, 0, 0), None);
        assert!(why_not(54873, 54873, 54873, 54873, 0, 64).unwrap().contains("ends inside it or with it"));
    }

    #[test]
    fn adopt_picks_the_longest_exact_prefix() {
        let prompt: Vec<u32> = (0..100).collect();
        let a: Vec<u32> = (0..80).collect();
        let b: Vec<u32> = (0..90).chain([7]).collect(); // diverges: unusable
        let c: Vec<u32> = (0..40).collect();
        let pool = [(1, a.as_slice()), (2, b.as_slice()), (3, c.as_slice())];
        assert_eq!(pick_adopt(&prompt, &pool, 0, 10), Some((1, 80)));
        assert_eq!(pick_adopt(&prompt, &pool, 75, 10), None); // the foreground is nearly as good
        // production 2026-12-23: a job's 13,312 tokens against the parked conversation's checkpoint at 73,264
        assert_eq!(better(Some((138, 13312)), Some((137, 73264))), Some((137, 73264)));
        assert_eq!(better(Some((1, 80)), Some((2, 40))), Some((1, 80)));
        assert_eq!(better(Some((1, 80)), Some((2, 80))), Some((1, 80))); // equal: the exact prefix needs no restore
        assert_eq!((better(None, Some((2, 40))), better(Some((1, 80)), None), better(None, None)), (Some((2, 40)), Some((1, 80)), None));
        assert_eq!(pick_adopt(&prompt[..80], &pool, 0, 10), Some((3, 40))); // a session must leave a prompt token to feed: not `a`
    }

    #[test]
    fn a_parked_conversation_takes_up_a_prompt_of_its_own_length() {
        let pick = |prompt, held, common| pick_parked(prompt, held, common, [97_567, 97_829, 99_858].into_iter());
        assert_eq!(pick(100_215, 100_215, 100_215), Some(99_858)); // UR5K-35, production 2026-12-27 01:43: read again from the start, 70 s
        assert_eq!(pick(100_300, 100_215, 100_215), None); // goes on from all of it: the exact prefix
        assert_eq!(pick(98_500, 100_215, 98_000), Some(97_829)); // leaves it inside
        assert_eq!(pick(99_859, 100_215, 99_859), Some(97_829)); // one token has to be left to feed
        assert_eq!(pick(50_000, 100_215, 50_000), None);
    }

    #[test]
    fn parse_jobs() {
        let (id, w, ids) = parse_job("JOB a1 prefill 1,2,3").ok().unwrap();
        assert!(id == "a1" && matches!(w, Work::Prefill { chunk: 0 }) && ids == [1, 2, 3]);
        let (_, w, _) = parse_job("JOB a2 prefill chunk=256 1,2,3").ok().unwrap();
        assert!(matches!(w, Work::Prefill { chunk: 256 }));
        let (_, w, ids) = parse_job("JOB s gen 50 temperature=0.7 seed=3 5,6").ok().unwrap();
        match w {
            Work::Gen { q, .. } => assert!(q.max_new == 50 && (q.temperature - 0.7).abs() < 1e-6 && q.seed == 3),
            _ => panic!(),
        }
        assert_eq!(ids, [5, 6]);
        assert!(parse_job("JOB x prefill 1").is_err());
        assert!(parse_job("JOB x gen 5 logprobs=2 1,2").is_err());
        assert!(parse_job("JOB x what 1,2").is_err());
        assert!(is_job_line("JOB a prefill 1,2") && is_job_line("JSTAT") && is_job_line("JSTOP a") && is_job_line("JSHARE 0.5") && !is_job_line("GEN 5 1,2"));
    }
}

/// `WM_BG_TRACE=1`: one line per background slice (where it started, how long it took), a state line every 32
/// slices, and one line per finished foreground request.
pub(super) fn trace_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("WM_BG_TRACE").is_some())
}
