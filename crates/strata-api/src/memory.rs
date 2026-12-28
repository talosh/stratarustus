//! UR5K-8: what a compaction asks for and what it does with the answer, as plain functions (the job around them is `jobs.rs`; `strata-api --memory-step` runs
//! them for `bench/serve/memory_chain.py`). Everything here is off unless its setting is given, and the prompts and memories are then today's:
//! `STRATA_SEAMLESS_MASK` (characters) leaves long old tool results out of the summary prompt, `STRATA_SEAMLESS_PIN=1` puts standing instructions a memory
//! lost or reworded back, `STRATA_SEAMLESS_CURATE_EVERY=N` tidies the memory by itself every Nth compaction, and when it is over its budget.
use crate::jobs::{env_flag, env_usize, role, text_of, trim_memory, trim_oldest, trim_sections};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};

pub const STANDING: [&str; 2] = ["## Standing instructions", "## Instructions"];
pub const IDENTIFIERS: [&str; 1] = ["## Identifiers"];
pub const HEADINGS: [&str; 5] = ["## Objectives", "## Facts", "## Identifiers", "## Decisions", "## Pending"];

#[derive(Clone, Default)]
pub struct Opts {
    /// tool results over this many characters are left out, but for those of the newest `mask_keep` rounds of tool calls (0: none are)
    pub mask: usize,
    pub mask_keep: usize,
    pub pin: bool,
    pub curate_every: usize,
    pub curate_prompt: String,
    /// UR5K-15, `STRATA_SEAMLESS_EDIT=1`: the prompt that asks for changes to a memory instead of all of it again
    pub edit: Option<String>,
    /// UR5K-21, `STRATA_SEAMLESS_LEAVE_OUT=memory`: blocks between these tags in the user's messages are not summarised. chatus puts notes of its own store into
    /// `<memory>`; the model took them for new standing instructions (16 of 22 in one update), which nothing can drop again.
    pub leave_out: Vec<String>,
    /// UR5K-33, `STRATA_SEAMLESS_NOTICES=[Event,[Scheduled message`: how messages begin that the client sends in the user's role by itself, behind a time stamp and the
    /// blocks of `leave_out`. chatus has events, scheduled messages and the prompt of each cycle: 16 versions of that prompt became standing instructions in one update.
    pub notices: Vec<String>,
    /// UR5K-26, `STRATA_SEAMLESS_LIVE=1` (with `STRATA_SEAMLESS_EDIT=1`): the prompt that asks for the changes in the conversation itself, behind its newest message.
    /// The engine holds all that comes before it, so only the question is read, not 37K-57K tokens of records.
    pub live: Option<String>,
    /// UR5K-42, `STRATA_SEAMLESS_LESSONS=80`: up to this per cent of the memory's room, decisions and hypotheses stay that the model drops again after `keep` brought them back. 0: they go
    pub lessons: usize,
}

impl Opts {
    pub fn from_env() -> Opts {
        let prompt = std::env::var_os("STRATA_SEAMLESS_CURATE_PROMPT_FILE").and_then(|f| std::fs::read_to_string(f).ok());
        let list = |k: &str| std::env::var(k).unwrap_or_default().split(',').map(str::trim).filter(|t| !t.is_empty()).map(String::from).collect();
        Opts {
            mask: env_usize("STRATA_SEAMLESS_MASK", 0),
            mask_keep: env_usize("STRATA_SEAMLESS_MASK_KEEP", 3),
            pin: env_flag("STRATA_SEAMLESS_PIN"),
            curate_every: env_usize("STRATA_SEAMLESS_CURATE_EVERY", 0),
            curate_prompt: prompt.unwrap_or_else(|| include_str!("../../../tools/seamless/server/seamless_curate.md").to_string()),
            edit: env_flag("STRATA_SEAMLESS_EDIT").then(|| include_str!("../../../tools/seamless/server/seamless_memory_edit.md").to_string()),
            leave_out: list("STRATA_SEAMLESS_LEAVE_OUT"),
            notices: list("STRATA_SEAMLESS_NOTICES"),
            live: env_flag("STRATA_SEAMLESS_LIVE").then(|| {
                let own = std::env::var_os("STRATA_SEAMLESS_LIVE_FILE").and_then(|f| std::fs::read_to_string(f).ok());
                own.unwrap_or_else(|| include_str!("../../../tools/seamless/server/seamless_memory_live.md").to_string())
            }),
            lessons: env_usize("STRATA_SEAMLESS_LESSONS", 0).min(90),
        }
    }

    pub fn on(&self) -> bool {
        self.pin || self.curate_every > 0
    }
}

/// The words a memory may have. A text full of ids and numbers takes 3 tokens a word, not the 1.7 of plain text: production's memories, held to 2,457 words,
/// met the limit of 10,240 tokens instead, lost their last sections and then failed one after another (UR5K-9). So the words are those of 1.5 x `mem_tokens`
/// (what one pass writes before it has to be continued) at the density of the memory there is.
pub fn budget(o: &Opts, mem_tokens: usize, words: usize, tokens: usize) -> usize {
    let plain = (mem_tokens as f64 * 0.6) as usize;
    if o.on() && words >= 100 && tokens > 0 { plain.min(mem_tokens * 3 / 2 * words / tokens) } else { plain }
}

/// The other sections, for `fit`. Not the standing instructions: they are never shortened.
const REST: [&str; 4] = ["## Objectives", "## Tool calls", "## Pending", "## Identifiers"];

/// The previous memory as it goes into the prompt. With a tidying pass, trimming is the last resort, a quarter over the budget; it then takes from
/// the background sections first and, where that is not enough, from all but the standing instructions, so that the next memory can always be written whole.
/// `tight`: to nine tenths of the budget, for an update that went wrong. Told that the memory is too long, the model dropped all of it and wrote the old entries again
/// until it was cut off, twice in a row (UR5K-33); it is not told so again.
pub fn fit(o: &Opts, memory: &str, budget: usize, tight: bool) -> (String, usize) {
    if !o.on() {
        return trim_memory(memory, budget);
    }
    let at = if tight { budget * 9 / 10 } else { budget * 5 / 4 };
    let (m, c) = trim_sections(memory, at, &[LEFT_OVER], 8);
    if o.edit.is_some() {
        // what `keep` brought back goes when there is no room any more
        let (m, k) = without_older(&m, at.min(budget));
        let c = c + k;
        // the log of finished calls goes first, oldest first: taken last, it had grown to a quarter of the memory while facts and decisions went (2026-12-26)
        let (m, t) = trim_oldest(&m, at, &["## Tool calls"], 12);
        let (m, a) = trim_sections(&m, at, &["## Identifiers", "## Facts", "## Decisions", "## Hypotheses", "## Preferences", "## Uncertainty"], 8);
        let (m, b) = trim_sections(&m, at, &REST, 6);
        return (m, c + t + a + b);
    }
    let (m, a) = trim_memory(&m, at);
    let (m, b) = trim_sections(&m, at, &REST, 8);
    (m, a + b + c)
}

/// `memory` with at most `budget` words, if leaving out entries marked `OLDER` is enough for that, the first ones first; and how many went.
fn without_older(memory: &str, budget: usize) -> (String, usize) {
    let (mut over, mut gone) = (words(memory).saturating_sub(budget), 0);
    let left = entries(memory, &[]).into_iter().filter(|(_, is_entry, t)| {
        let go = over > 0 && *is_entry && t.trim_start_matches("- ").starts_with(OLDER);
        if go {
            (over, gone) = (over.saturating_sub(words(t)), gone + 1);
        }
        !go
    });
    let left = left.map(|e| e.2).collect::<Vec<_>>().join("\n");
    (left, gone)
}

/// The section of an `emergency` memory that holds shortened records. The next compaction folds it into the others: `complete` does not carry it on.
const LEFT_OVER: &str = "## Not summarised";

/// The memory of last resort, made without the model when a compaction failed and the conversation is out of room: the previous memory, and the newest of the
/// records that leave the view, shortened, with what the user said first. Much is lost, but the conversation goes on.
pub fn emergency(o: &Opts, previous: &str, recs: &[String], budget: usize) -> String {
    let short = |r: &String| {
        let user = r.split_once("] ").is_some_and(|(_, t)| t.starts_with("user:"));
        let limit = if user { 120 } else { 45 };
        let w: Vec<&str> = r.split_whitespace().collect();
        let mut t = w[..w.len().min(limit)].join(" ");
        if t.chars().count() > limit * 12 {
            t = t.chars().take(limit * 12).collect();
        }
        (user, if w.len() > limit { t + " ..." } else { t })
    };
    let (mut left, mut take) = (budget / 2, vec![None; recs.len()]);
    for (only_user, floor) in [(true, budget / 3), (false, 0)] {
        for i in (0..recs.len()).rev() {
            if left <= floor {
                break;
            }
            let (user, text) = short(&recs[i]);
            if take[i].is_none() && (user || !only_user) {
                left = left.saturating_sub(words(&text));
                take[i] = Some(text);
            }
        }
    }
    let kept: Vec<String> = take.into_iter().flatten().map(|t| format!("- {t}")).collect();
    let mut out = fit(o, previous, budget, false).0;
    if !kept.is_empty() {
        out = format!("{}\n{LEFT_OVER} (no summary could be written here: {} of the {} records that left the view, shortened)\n{}", out.trim_end(), kept.len(), recs.len(), kept.join("\n"));
    }
    out.trim_start().to_string()
}

/// The first word of a "## " line: what a section is called in every version of the prompt.
fn section(line: &str) -> Option<&str> {
    line.strip_prefix("## ").and_then(|l| l.split_whitespace().next())
}

/// A memory that met the length limit (`was_cut`) without its last, broken entry; and, from the one before, the sections it lacks and what the cut section
/// had not reached. Returns how many entries were kept that way. The standing instructions are `pin`'s.
pub fn complete(memory: &str, previous: &str, was_cut: bool) -> (String, usize) {
    let mut now = entries(memory, &STANDING);
    if was_cut {
        now.pop();
    }
    let last = now.iter().rev().find_map(|e| section(&e.2).map(String::from));
    let have: HashSet<String> = now.iter().filter_map(|e| section(&e.2).map(String::from)).collect();
    let texts: HashSet<String> = now.iter().filter(|e| e.1).map(|e| bare(&e.2).0).collect();
    let ids: HashSet<String> = now.iter().filter(|e| e.1).flat_map(|e| named(&e.2)).collect();
    let mut at = String::new();
    let mut have_not: Vec<String> = vec![];
    let (mut kept, mut end, mut tail) = (0, vec![], vec![]);
    for (standing, is_entry, text) in entries(previous, &STANDING) {
        if let Some(s) = section(&text) {
            at = if text.starts_with(LEFT_OVER) { last.clone().unwrap_or_default() + "-" } else { s.to_string() };
            if text.starts_with(LEFT_OVER) {
                have_not.push(at.clone());
            } else if !standing && !have.contains(&at) {
                tail.push(text);
            }
        } else if have_not.contains(&at) {
            continue;
        } else if is_entry && !standing && !have.contains(&at) {
            kept += 1;
            tail.push(text);
        } else if is_entry && !standing && was_cut && last.as_deref() == Some(at.as_str()) {
            // the cut section: not what it already says again, in the same words or about the same named things
            let n = named(&text);
            if !texts.contains(&bare(&text).0) && (n.is_empty() || !n.iter().all(|x| ids.contains(x))) {
                kept += 1;
                end.push(text);
            }
        }
    }
    let mut out: Vec<String> = now.into_iter().map(|e| e.2).collect();
    while out.last().is_some_and(|l| l.trim().is_empty()) {
        out.pop();
    }
    out.extend(end);
    out.extend(tail);
    (out.join("\n"), kept)
}

/// The words of an entry that name something: with a digit and at least four characters, citations aside.
fn named(entry: &str) -> HashSet<String> {
    bare(entry).0.split(|c: char| c.is_whitespace() || "(),;`*\"".contains(c)).map(|w| w.trim_matches(|c: char| !c.is_alphanumeric())).filter(|w| w.len() >= 4 && w.chars().any(|c| c.is_ascii_digit())).map(String::from).collect()
}

pub fn words(t: &str) -> usize {
    t.split_whitespace().count()
}

fn cut(t: &str, chars: usize) -> String {
    let flat = t.split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.chars().count() <= chars { flat } else { flat.chars().take(chars).collect::<String>() + "..." }
}

/// Whether a tool result reports a failure near its start or end. `"error": null` and the like are no failure.
fn failed(t: &str) -> bool {
    let n = t.chars().count();
    let ends: String = t.chars().take(400).chain(" ".chars()).chain(t.chars().skip(n.saturating_sub(400))).collect::<String>().to_lowercase();
    ["error", "failed", "failure", "exception", "traceback", "denied", "refused", "fatal", "timed out"].iter().any(|w| {
        ends.match_indices(w).any(|(i, _)| {
            let after = ends[i + w.len()..].trim_start_matches(['s', '"', '\'', ':', '=', ' ']);
            !["null", "none", "false", "0", "[]", "{}", ","].iter().any(|v| after.starts_with(v)) && !ends[..i].ends_with("no ") && !ends[..i].ends_with("0 ")
        })
    })
}

/// The records of a summary prompt, `[m<first + i>] role: text`, and how many tool results were left out of them.
pub fn records(messages: &[Value], first: usize, o: &Opts) -> (Vec<String>, usize) {
    let mut calls: HashMap<String, (String, String)> = HashMap::new();
    let mut last = (String::from("a tool"), String::new());
    let rounds: Vec<usize> = (0..messages.len()).filter(|&i| messages[i].get("tool_calls").and_then(Value::as_array).is_some_and(|c| !c.is_empty())).collect();
    let recent = if o.mask_keep == 0 { messages.len() } else { rounds.len().checked_sub(o.mask_keep).map_or(0, |i| rounds[i]) };
    let mut gone = 0;
    let out = messages
        .iter()
        .enumerate()
        .map(|(i, m)| {
            for c in m.get("tool_calls").and_then(Value::as_array).into_iter().flatten() {
                let f = c.get("function").unwrap_or(c);
                let text = |k: &str| f.get(k).map(|v| v.as_str().map_or_else(|| v.to_string(), String::from)).unwrap_or_default();
                last = (text("name"), text("arguments"));
                if let Some(id) = c.get("id").and_then(Value::as_str) {
                    calls.insert(id.to_string(), last.clone());
                }
            }
            let mut text = text_of(m);
            if role(m) == "user" {
                for tag in &o.leave_out {
                    text = without_blocks(&text, tag);
                }
            }
            let n = text.chars().count();
            if o.mask > 0 && role(m) == "tool" && i < recent && n > o.mask && !failed(&text) {
                let (name, args) = m.get("tool_call_id").and_then(Value::as_str).and_then(|id| calls.get(id)).unwrap_or(&last);
                text = format!("(result of {name} {}: {n} characters, left out here; it starts: {})", cut(args, 200), cut(&text, 240));
                gone += 1;
            }
            let who = if role(m) == "user" && notice(&text, o) { "notice" } else { role(m) };
            format!("[m{}] {who}: {text}", first + i)
        })
        .collect();
    (out, gone)
}

const NOTES: &str = "(notes the client added from its own store: left out here)";
/// Whether the client wrote this message of the user's role by itself (`Opts::notices`): how it begins behind a time stamp and what stands for a block left out.
fn notice(text: &str, o: &Opts) -> bool {
    let mut t = text.trim_start();
    while !o.notices.iter().any(|n| t.starts_with(n.as_str())) {
        let stamp = t.strip_prefix('[').and_then(|r| r.split_once(']')).filter(|(s, _)| s.len() < 40 && s.contains(':') && s.contains(|c: char| c.is_ascii_digit()));
        match stamp.map(|s| s.1).or_else(|| t.strip_prefix(NOTES)) {
            Some(rest) => t = rest.trim_start(),
            None => return false,
        }
    }
    true
}

/// `text` without the blocks from a line `<tag>` to a line `</tag>`; a short remark stands where one was.
fn without_blocks(text: &str, tag: &str) -> String {
    let (open, close) = (format!("<{tag}>"), format!("</{tag}>"));
    let (mut out, mut skipped) = (vec![], None::<Vec<&str>>);
    for line in text.split('\n') {
        match skipped.as_mut() {
            None if line.trim() == open => skipped = Some(vec![line]),
            None => out.push(line),
            Some(_) if line.trim() == close => {
                out.push(NOTES);
                skipped = None;
            }
            Some(s) => s.push(line),
        }
    }
    // never closed: no block
    out.extend(skipped.into_iter().flatten());
    out.join("\n")
}

pub fn merge_body(prompt: &str, previous: &str, budget: usize, o: &Opts, recs: &[String]) -> String {
    let prev = if previous.is_empty() {
        String::new()
    } else {
        format!("\nThe previous working memory (update it; keep what still holds):\n<previous>\n{}\n</previous>\n", fit(o, previous, budget, false).0)
    };
    prompt.replace("{previous}", &prev).replace("{budget}", &budget.to_string()).replace("{history}", &recs.join("\n\n"))
}

pub fn curate_body(prompt: &str, memory: &str, budget: usize) -> String {
    prompt.replace("{budget}", &budget.to_string()).replace("{memory}", memory)
}

/// Why this memory gets a tidying pass now, if it does. `since`: compactions of this conversation after the last one that had it. Over the budget it is
/// tidied at once, but not two compactions in a row: a memory that stays over it would cost a second pass every time.
pub fn curate_due(o: &Opts, memory: &str, budget: usize, since: usize) -> Option<&'static str> {
    if o.curate_every == 0 {
        None
    } else if since + 1 >= o.curate_every {
        Some("every")
    } else if since > 0 && words(memory) > budget {
        Some("over budget")
    } else {
        None
    }
}

/// Lines of a memory with what they are: (in a section named by `heads`, entry number or None for other lines). An entry is a "-" line and the lines under it.
fn entries(memory: &str, heads: &[&str]) -> Vec<(bool, bool, String)> {
    let mut out: Vec<(bool, bool, String)> = vec![];
    let mut inside = false;
    for line in memory.split('\n') {
        if line.starts_with('#') {
            inside = heads.iter().any(|h| line.starts_with(h));
            out.push((inside, false, line.into()));
        } else if line.starts_with("- ") {
            out.push((inside, true, line.into()));
        } else if let Some(e) = out.last_mut().filter(|e| e.1 && !line.trim().is_empty()) {
            e.2.push('\n');
            e.2.push_str(line);
        } else {
            out.push((inside, false, line.into()));
        }
    }
    out
}

/// An entry without its dash, its [m..] citations, bold marks and extra spaces; and the citations.
fn bare(entry: &str) -> (String, HashSet<String>) {
    let (mut text, mut ids) = (String::new(), HashSet::new());
    let mut rest = entry.trim_start_matches("- ");
    while let Some(i) = rest.find("[m") {
        let Some(k) = rest[i..].find(']') else { break };
        let tag = &rest[i + 1..i + k];
        if tag.chars().all(|c| c.is_ascii_digit() || "m,;- \u{2013}".contains(c)) {
            ids.extend(tag.split(|c: char| !c.is_ascii_digit()).filter(|x| !x.is_empty()).map(String::from));
            text.push_str(&rest[..i]);
        } else {
            text.push_str(&rest[..i + k + 1]);
        }
        rest = &rest[i + k + 1..];
    }
    text.push_str(rest);
    let flat = text.replace("**", "").split_whitespace().collect::<Vec<_>>().join(" ");
    (flat.trim_end_matches(['.', ' ']).to_string(), ids)
}

fn withdrawn(entry: &str) -> bool {
    entry.trim_start_matches(['-', ' ', '*']).starts_with("WITHDRAWN")
}

/// Entries of `previous`'s sections `heads` that `memory` lost come back at the section's end, those it reworded get their old words again. An entry stands as
/// changed when the new one cites a record the old one did not, and as gone when it is marked `- WITHDRAWN`; such a line is dropped by the next pass.
pub fn pin(memory: &str, previous: &str, heads: &[&str]) -> (String, Vec<String>) {
    pin_by(memory, previous, heads, &|e, old| bare(e).0.contains(&bare(old).0), &|new, old| bare(new).1.difference(&bare(old).1).next().is_some())
}

/// `pin` for a memory that is kept by its changes (UR5K-26, 33, 36): a standing instruction changes, and a new one stands, only when the user said it: in the words of a
/// message of theirs (`said`: those since the memory before), or with the number of a record of theirs or of the system's (`recs`; none when asked for in the
/// conversation) that the old one does not cite, as records are counted anew each time. What says again what an old one says goes; the rest become decisions, which can be
/// dropped again, of several versions of one text the last. Returns the old ones put back, and how many new ones became decisions and how many went.
pub fn pin_said(memory: &str, previous: &str, said: &[HashSet<String>], recs: &[String]) -> (String, Vec<String>, [usize; 2]) {
    let ids: HashSet<&str> = recs.iter().filter_map(|r| r.strip_prefix("[m")?.split_once("] ")).filter(|(_, t)| t.starts_with("user:") || t.starts_with("system:")).map(|r| r.0).collect();
    let memory = &without_notes(memory, previous, said);
    let told = |new: &str, old: &str| by_user(new, old, said) || bare(new).1.difference(&bare(old).1).any(|id| ids.contains(id.as_str()));
    // one that goes on from an old one holds it only if the user said the rest, else an instruction could be drawn out by anything
    let there = |e: &str, old: &str| bare(e).0 == bare(old).0 || bare(e).0.contains(&bare(old).0) && told(e, old);
    let (memory, back) = pin_by(memory, previous, &STANDING, &there, &told);
    let old: Vec<String> = entries(previous, &STANDING).into_iter().filter(|e| e.0 && e.1).map(|e| e.2).collect();
    let (mut lines, mut moved, mut stand, mut copies) = (vec![], vec![], HashSet::new(), 0);
    for (inside, is_entry, t) in entries(&memory, &STANDING) {
        if !inside || !is_entry || says_none(&t) || withdrawn(&t) {
            lines.push(t);
            continue;
        }
        let near: Vec<(f64, &String)> = old.iter().map(|o| (alike(&t, o), o)).filter(|n| n.0 >= 0.5).collect();
        // an old one, or the user's; so does every one that `pin_by` took for an old one or gave one up for
        let stays = old.iter().any(|o| there(&t, o)) || near.iter().any(|n| told(&t, n.1)) || near.is_empty() && told(&t, "");
        if !stand.insert(bare(&t).0) || !stays && near.iter().any(|n| n.0 >= 0.75) {
            copies += 1;
        } else if stays {
            lines.push(t);
        } else {
            moved.push(t);
        }
    }
    let n = moved.len();
    for i in (0..n).rev() {
        if moved[i + 1..].iter().any(|m| alike(m, &moved[i]) >= 0.55) {
            moved.remove(i);
        }
    }
    if n > 0 {
        let head = |l: &String| l.starts_with("## ") && kind(l) == Some(DECISIONS);
        let at = lines.iter().position(head).unwrap_or_else(|| {
            lines.push(SECTIONS[DECISIONS].1.to_string());
            lines.len() - 1
        });
        if lines.get(at + 1).is_some_and(|l| l.starts_with("- ") && says_none(l)) {
            lines.remove(at + 1);
        }
        lines.splice(at + 1..at + 1, moved);
    }
    (if n + copies > 0 { lines.join("\n") } else { memory }, back, [n, copies])
}

/// NM156: a standing instruction the user gave, with a note of the model's own behind it ("[user, replaces the 180 EUR rule]"), without the note: its words are not the user's,
/// so the new instruction was taken for the model's and the old one put back. Asked in the conversation, where no record has a number, one update in three writes such notes.
fn without_notes(memory: &str, previous: &str, said: &[HashSet<String>]) -> String {
    let old: Vec<String> = entries(previous, &STANDING).into_iter().filter(|e| e.0 && e.1).map(|e| e.2).collect();
    let line = |(inside, is_entry, t): (bool, bool, String)| {
        let short = t.trim_end_matches(['.', ' ']).strip_suffix(']').and_then(|x| x.rsplit_once('[')).map(|x| x.0.trim_end()).filter(|x| x.len() > 2);
        let Some(short) = short.filter(|_| inside && is_entry && !old.contains(&t)) else { return t };
        let near = old.iter().map(|o| (alike(short, o), o.as_str())).filter(|n| n.0 >= 0.5).max_by(|a, b| a.0.total_cmp(&b.0)).map_or("", |n| n.1);
        if by_user(short, near, said) && !by_user(&t, near, said) { short.to_string() } else { t }
    };
    entries(memory, &STANDING).into_iter().map(line).collect::<Vec<_>>().join("\n")
}

fn word_set(t: &str) -> HashSet<String> {
    t.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(String::from).collect()
}
/// How much of their words two entries share, 0 to 1; citations aside.
fn alike(a: &str, b: &str) -> f64 {
    let (a, b) = (word_set(&bare(a).0), word_set(&bare(b).0));
    a.intersection(&b).count() as f64 / a.union(&b).count().max(1) as f64
}
/// Three quarters of the words `new` has and `old` has not stand in one message of the user's.
fn by_user(new: &str, old: &str, said: &[HashSet<String>]) -> bool {
    let added = &word_set(&bare(new).0) - &word_set(&bare(old).0);
    !added.is_empty() && said.iter().any(|m| added.intersection(m).count() * 4 >= added.len() * 3)
}
/// The words of each message the user wrote in `messages`, without the client's own notes (`leave_out`, `notices`).
pub fn said(messages: &[Value], o: &Opts) -> Vec<HashSet<String>> {
    let texts = messages.iter().filter(|m| role(m) == "user").map(|m| o.leave_out.iter().fold(text_of(m), |t, tag| without_blocks(&t, tag)));
    texts.filter(|t| !notice(t, o)).map(|t| word_set(&t)).collect()
}
/// The question asked in the conversation: where the older part ends, and (NM156) how many messages it holds and how many changes so many usually give: the updates
/// of UR5K-31 wrote 11 to 65 entries for 79 to 168 messages. Without that it was sometimes answered with a handful for all of them.
pub fn live_question(question: &str, kept: &Value, messages: usize) -> String {
    let n = |x: usize| x.max(1).to_string();
    question.replace("{messages}", &n(messages)).replace("{least}", &n(messages / 6)).replace("{many}", &n(messages / 3)).replace("{cut}", &cut_label(kept))
}
/// How the question names the first message that stays in view.
pub fn cut_label(m: &Value) -> String {
    let short = |t: &str| cut(t, 90);
    let text = m.get("content").and_then(Value::as_str).unwrap_or("").trim();
    let call = m["tool_calls"].get(0).map(|c| c.get("function").unwrap_or(c));
    match (role(m), call) {
        ("user", _) => format!("the user's message that begins \"{}\"", short(text)),
        (_, _) if !text.is_empty() => format!("your message that begins \"{}\"", short(text)),
        (_, Some(f)) => {
            let args = f.get("arguments").map(|v| v.as_str().map_or_else(|| v.to_string(), String::from)).unwrap_or_default();
            format!("your call of {} with {}", f["name"].as_str().unwrap_or("a tool"), short(&args))
        }
        _ => "your newest messages".into(),
    }
}

/// `there(entry, old)`: the entry holds the old one; `stands(new, old)`: the new one may take the old one's place.
fn pin_by(memory: &str, previous: &str, heads: &[&str], there: &dyn Fn(&str, &str) -> bool, stands: &dyn Fn(&str, &str) -> bool) -> (String, Vec<String>) {
    let mut now = entries(memory, heads);
    let mut back = vec![];
    // an entry that is an old one itself is no other one's new version (UR5K-38)
    let olds: HashSet<String> = entries(previous, heads).iter().filter(|e| e.0 && e.1).map(|e| bare(&e.2).0).collect();
    for (inside, is_entry, old) in entries(previous, heads) {
        let (text, _) = bare(&old);
        if !inside || !is_entry || text.is_empty() || matches!(text.to_lowercase().as_str(), "none" | "(none)") {
            continue;
        }
        if withdrawn(&old) {
            now.retain(|e| !(e.0 && e.1 && bare(&e.2).0 == text));
            continue;
        }
        if now.iter().any(|e| e.0 && e.1 && there(&e.2, &old)) {
            continue;
        }
        let near = (0..now.len()).filter(|&i| now[i].0 && now[i].1 && !olds.contains(&bare(&now[i].2).0)).map(|i| (alike(&old, &now[i].2), i)).max_by(|x, y| x.0.total_cmp(&y.0)).filter(|n| n.0 >= 0.5);
        match near {
            Some((_, i)) if withdrawn(&now[i].2) || stands(&now[i].2, &old) => continue,
            Some((_, i)) => now[i].2 = old.clone(),
            None => {
                now.retain(|e| !(e.0 && e.1 && matches!(bare(&e.2).0.to_lowercase().as_str(), "none" | "(none)")));
                match now.iter().rposition(|e| e.0 && (e.1 || e.2.starts_with('#'))) {
                    Some(i) => now.insert(i + 1, (true, true, old.clone())),
                    None => now.extend([(true, false, format!("\n{}", heads[0])), (true, true, old.clone())]),
                }
            }
        }
        back.push(old);
    }
    (now.into_iter().map(|e| e.2).collect::<Vec<_>>().join("\n"), back)
}

/// A tidied memory in place of `memory`, or why it is not taken. Standing instructions and identifiers are held to the memory it was made from.
pub fn curated(memory: &str, tidy: &str) -> Result<(String, Vec<String>), String> {
    let heads = HEADINGS.iter().filter(|h| tidy.contains(**h)).count();
    if heads < HEADINGS.len() {
        return Err(format!("it lacks sections ({heads} of 5)"));
    }
    if words(tidy) * 3 < words(memory) {
        return Err(format!("it kept {} of {} words", words(tidy), words(memory)));
    }
    let (out, mut back) = pin(tidy, memory, &STANDING);
    let (out, more) = pin(&out, memory, &IDENTIFIERS);
    back.extend(more);
    Ok((out, back))
}

/// The sections of a memory: what the first word of a heading starts with (the names the edit prompt uses do too), and the heading of a new one.
const SECTIONS: [(&str, &str); 8] = [
    ("objective", "## Objectives"),
    ("standing", "## Standing instructions"),
    ("pending", "## Pending actions and open questions"),
    ("tool", "## Tool calls"),
    ("fact", "## Facts and numbers"),
    ("identifier", "## Identifiers"),
    ("decision", "## Decisions and lessons"),
    ("hypothes", "## Hypotheses (active) and rejected ideas"),
];
const FACTS: usize = 4;
const DECISIONS: usize = 6;
fn kind(name: &str) -> Option<usize> {
    let name = name.trim_start_matches(['#', ' ', '*', '<', '[']).to_lowercase();
    SECTIONS.iter().position(|s| name.starts_with(s.0))
}
fn says_none(entry: &str) -> bool {
    matches!(bare(entry).0.to_lowercase().as_str(), "" | "none" | "(none)")
}

/// How many entries a memory has.
pub fn count(memory: &str) -> usize {
    entries(memory, &[]).iter().filter(|e| e.1 && !says_none(&e.2)).count()
}

/// UR5K-15: asks for the changes to `shown` (a memory as `fit` left it), whose entries get numbers. Written whole, a memory is mostly a copy of the one before:
/// 10,240 tokens at 17-24 a second beside a reply (2026-12-26).
pub fn edit_body(prompt: &str, shown: &str, budget: usize, recs: &[String]) -> String {
    let mut n = 0;
    let numbered: Vec<String> = entries(shown, &[])
        .into_iter()
        .map(|(_, is_entry, t)| {
            if is_entry && !says_none(&t) {
                n += 1;
                format!("[{n}] {}", t.trim_start_matches("- "))
            } else {
                t
            }
        })
        .collect();
    let have = words(shown);
    let size = if have > budget {
        format!("That is too long: DROP entries of at least {} words together, first Tools and Identifiers entries about finished work, then facts that are out of date.", have - budget)
    } else if have * 10 <= budget * 9 {
        // without this the first live update dropped 56 of 91 entries with 700 words to spare, and 16 % of the identifiers
        format!("There is room for {} more. DROP only what is certainly finished or replaced by a newer entry; when in doubt, leave the entry as it is.", budget - have)
    } else {
        "Stay within that: DROP what is finished when you add.".to_string()
    };
    // the records come last: they may hold any text, the names of these places too
    let fill = [
        ("{memory}", numbered.join("\n")),
        ("{words}", have.to_string()),
        ("{budget}", budget.to_string()),
        ("{size}", size),
        // about the 4,096 tokens a compaction counts with; one wrote 8,192 for nine minutes, and a request waited (UR5K-21)
        ("{most}", (budget / 3).to_string()),
        ("{history}", recs.join("\n\n")),
    ];
    fill.iter().fold(prompt.to_string(), |p, (k, v)| p.replace(k, v))
}

#[derive(Debug, PartialEq)]
enum Change {
    Drop(Vec<usize>),
    Set(usize, String),
    Add(usize, String),
}

/// What an update did: entries before, taken out, given a new text, added; and lines that were none of the three forms.
#[derive(Debug, Default, Clone, Copy, PartialEq, serde::Serialize)]
pub struct Changes {
    pub before: usize,
    pub dropped: usize,
    pub set: usize,
    pub added: usize,
    pub odd: usize,
    /// dropped entries that came back, see `keep`
    pub kept: usize,
    /// entries that can be dropped and are not marked as older; how many of them were (`thin`)
    pub fresh: usize,
    pub lost: usize,
    /// texts that the memory did not have
    pub new: usize,
}

/// `4, 7, 12-15` at the start of a text; what follows (a reason) does not count.
fn numbers(t: &str) -> Vec<usize> {
    let t = t.replace(" and ", ", ");
    let list: String = t.chars().take_while(|c| c.is_ascii_digit() || " ,;&-\u{2013}[]#".contains(*c)).collect();
    let mut out = vec![];
    for part in list.split([',', ';', '&', ' ']).map(|p| p.trim_matches(['[', ']', '#'])).filter(|p| !p.is_empty()) {
        let ends: Vec<usize> = part.split(['-', '\u{2013}']).filter_map(|x| x.trim_matches(['[', ']', '#']).parse().ok()).collect();
        match ends[..] {
            [a] => out.push(a),
            [a, b] if a <= b && b - a < 60 => out.extend(a..=b),
            _ => {}
        }
    }
    out
}

/// What a line of an update is.
#[derive(Debug, PartialEq, Clone, Copy)]
enum Line {
    Empty,
    /// a section's name: what is listed under it is new there
    Place,
    Change,
    /// more of the change before it
    More,
    Odd,
}

/// Reads an update line by line.
#[derive(Default)]
struct Reader {
    list: Vec<Change>,
    odd: usize,
    open: bool,
    begun: bool,
    place: Option<usize>,
}

impl Reader {
    fn line(&mut self, line: &str) -> Line {
        let l = line.trim_start_matches(['-', '*', '`', '>', ' ']);
        // "3. DROP 7": the number of a list
        let l = l.split_once(['.', ')']).filter(|(n, t)| !n.is_empty() && n.bytes().all(|c| c.is_ascii_digit()) && names_change(t.trim_start())).map_or(l, |(_, t)| t.trim_start());
        let (word, rest) = l.split_once([' ', '\t']).unwrap_or((l, ""));
        let rest = rest.trim();
        let word = word.trim_end_matches([':', '*']);
        self.begun |= names_change(l);
        let made = match word {
            "DROP" => {
                self.place = None;
                // NM156: "DROP 5, SET 5: text" on one line: it was read as a drop, and the new text was lost
                let more = rest.trim_start_matches(|c: char| c.is_ascii_digit() || " ,;&-\u{2013}[]#".contains(c));
                if more.len() < rest.len() && names_change(more) && !more.starts_with("DROP") {
                    self.list.push(Change::Drop(numbers(rest)));
                    return self.line(more);
                }
                Some(numbers(rest)).filter(|n| !n.is_empty()).map(Change::Drop)
            }
            "SET" => {
                self.place = None;
                let t = rest.trim_start_matches(['[', '#', '<']);
                let digits = t.bytes().take_while(u8::is_ascii_digit).count();
                let new = t[digits..].trim_start_matches([']', '>', ':', '.', ')', ' ']).trim_start_matches("- ");
                t[..digits].parse().ok().filter(|_| !new.is_empty()).map(|n| Change::Set(n, new.to_string()))
            }
            "ADD" => {
                let (name, new) = rest.split_once(':').unwrap_or(("", rest));
                let new = new.trim_start_matches(['*', ' ']).trim_start_matches("- ");
                let k = kind(name).or_else(|| kind(rest));
                // a section nobody knows: better among the facts than lost
                self.place = Some(k.unwrap_or(4));
                if new.is_empty() && k.is_some() {
                    self.open = false;
                    return Line::Place;
                }
                (!new.is_empty()).then(|| k.map_or_else(|| Change::Add(4, rest.to_string()), |k| Change::Add(k, new.to_string())))
            }
            _ => return self.other(line, l),
        };
        self.open = !matches!(made, None | Some(Change::Drop(_)));
        self.odd += made.is_none() as usize;
        let what = if made.is_some() { Line::Change } else { Line::Odd };
        self.list.extend(made);
        what
    }

    fn other(&mut self, line: &str, l: &str) -> Line {
        let item = line.strip_prefix("- ").or_else(|| line.strip_prefix("* ")).map(str::trim).filter(|t| !t.is_empty());
        // a heading: "## Facts and numbers", "**Facts**", "Facts:". A text that starts with one is a whole memory, not changes to one
        if let Some(k) = kind(line).filter(|_| self.begun && item.is_none() && line.len() < 60 && (line.starts_with(['#', '*']) || line.ends_with(':'))) {
            (self.place, self.open) = (Some(k), false);
            return Line::Place;
        }
        match (self.place, item, self.list.last_mut()) {
            (Some(k), Some(t), _) => {
                self.list.push(Change::Add(k, t.to_string()));
                self.open = true;
                Line::Change
            }
            // the text of a change that goes on
            (_, _, Some(Change::Set(_, t) | Change::Add(_, t))) if self.open && !line.is_empty() => {
                t.push_str("\n  ");
                t.push_str(line);
                Line::More
            }
            _ => {
                self.open = false;
                let empty = line.is_empty() || l.is_empty();
                self.odd += !empty as usize;
                if empty { Line::Empty } else { Line::Odd }
            }
        }
    }
}

/// Does a line begin with one of the three words?
fn names_change(l: &str) -> bool {
    matches!(l.split([' ', '\t']).next().unwrap_or("").trim_end_matches([':', '*']), "DROP" | "SET" | "ADD")
}

/// The changes a model wrote, and how many lines are none. A list under an ADD, or under a section's name, is more entries for that section: an update that wrote
/// everything new that way was taken for one change, a cut-off one, and 100 messages were lost (2026-12-26 06:40).
fn changes(text: &str) -> (Vec<Change>, usize) {
    let mut r = Reader::default();
    for line in text.lines().map(str::trim) {
        r.line(line);
    }
    (r.list, r.odd)
}

/// How an update by changes stopped being one.
#[derive(Debug, PartialEq, Clone, Copy)]
pub enum Stray {
    /// it thinks aloud: `ALOUD` words that are no change
    Aloud,
    /// it writes entries back as they are: `SAME` in a row
    Same,
    /// it counts on past the last entry: `SAME` numbers that name none
    Past,
    /// it drops (nearly) all there is, one number after the other, or adds `SAME` entries in a row that are there: it writes the memory again
    Copy,
    /// it does not get out of an entry: more than `LONG` words, or the same few over and over
    Stuck,
}
const ALOUD: usize = 60;
const SAME: usize = 3;
const LONG: usize = 400;

/// Whether the last 48 whole words of `text` repeat with a period of at most 12.
fn loops(text: &str) -> bool {
    let end: Vec<&str> = text.split_whitespace().rev().skip(1).take(48).collect();
    end.len() == 48 && (1..=12).any(|p| (p..48).all(|i| end[i] == end[i - p]))
}

/// UR5K-28: an update looked at while it is being written: has it gone astray, and the length of the part before that. Seen on 2026-12-26: 3,073 words of thinking
/// in place of a list (212 s, refused); DROP 39, DROP 40 and so on to DROP 1459 for 75 entries (237 s, refused); 22 of 31 new texts that were the old ones (half of
/// its 6,144 tokens). `all`: look for the last kind as well. And UR5K-33: DROP 1 to DROP 99 of 99 entries, then the old ones again until it was cut off; no update that
/// was one dropped more than 64 % of the entries in one run. And UR5K-37: one entry of 1,617 words, one piece 1,514 times over; no good one had more than 291.
pub fn astray(shown: &str, text: &str, all: bool) -> Option<(Stray, usize)> {
    let old: Vec<String> = entries(shown, &[]).into_iter().filter(|e| e.1 && !says_none(&e.2)).map(|e| bare(&e.2).0).collect();
    let mut r = Reader::default();
    // `solid`: the end of the last new text; `copies`: entries added since then that are there; `drops`: entries the run of DROPs has named
    let (mut solid, mut copies, mut drops) = (0, 0, 0);
    // `good`: the end of the last line that did something; `half`: a DROP that may belong to a SET of the same entry, and its end
    let (mut at, mut good, mut words, mut same) = (0, 0, 0, 0);
    let mut half: Option<(usize, usize)> = None;
    // `run`: where the DROPs at the end began, with their last number
    let (mut run, mut past): (Option<(usize, usize)>, usize) = (None, 0);
    // the words of the newest entry with the lines under it, and `good` before it
    let (mut long, mut before) = (0, 0);
    for line in text.split_inclusive('\n') {
        let from = at;
        at += line.len();
        let t = line.trim();
        if !t.is_empty() {
            let more = r.open && !t.starts_with(['-', '*']) && !names_change(t.trim_start_matches(['`', '>', ' ']));
            if !more {
                // a DROP right before it stands, unless it belongs to a SET of the same entry
                let set = t.trim_start_matches(['-', '*', '`', '>', ' ']).strip_prefix("SET ").map(numbers).unwrap_or_default();
                (long, before) = (0, half.filter(|h| !set.contains(&h.0)).map_or(good, |h| h.1));
            }
            // NM156: "[m104][m105]" and so on to [m1845] is one word
            long += t.split_whitespace().count().max(t.len() / 10);
            if long > LONG {
                return Some((Stray::Stuck, before));
            }
        }
        if let Some(rest) = t.trim_start_matches(['-', '*', '`', ' ']).strip_prefix("DROP ") {
            let named = numbers(rest);
            past += named.iter().filter(|&&n| n > old.len()).count();
            // one after the other they are one run: what it dropped on its way to the end was not chosen either
            let follows = run.is_some_and(|(_, last)| named.first() == Some(&(last + 1)));
            run = named.last().map(|&n| (if follows { run.unwrap().0 } else { from }, n));
            if past >= SAME {
                return Some((Stray::Past, run.map_or(from, |r| r.0)));
            }
            drops = if follows { drops } else { 0 } + named.iter().filter(|&&n| n > 0 && n <= old.len()).count();
            if old.len() >= 20 && drops * 10 >= old.len() * 9 {
                return Some((Stray::Copy, solid));
            }
        } else if !t.is_empty() {
            (run, past) = (None, 0);
        }
        if !line.ends_with('\n') {
            // being written: it counts when it is no change so far
            let n = t.split_whitespace().count();
            if n > 1 && !t.starts_with(['-', '*']) && !names_change(t.trim_start_matches(['`', '>', ' '])) {
                words += if r.open { n / 2 } else { n };
            }
        } else {
            let what = r.line(t);
            let set = match r.list.last() {
                Some(Change::Set(n, new)) if what == Line::Change => Some((*n, old.get(n.wrapping_sub(1)).is_some_and(|o| *o == bare(new).0))),
                _ => None,
            };
            let copy = what == Line::Change && matches!(r.list.last(), Some(Change::Add(_, new)) if old.contains(&bare(new).0));
            if copy {
                copies += 1;
                if copies >= SAME {
                    return Some((Stray::Copy, solid));
                }
            } else if what == Line::Change && !matches!((set, r.list.last()), (Some((_, true)), _) | (_, Some(Change::Drop(_)))) {
                (solid, copies) = (at, 0);
            }
            if what != Line::Empty {
                if let Some((_, end)) = half.take().filter(|h| set.is_none_or(|s| s.0 != h.0)) {
                    (good, words, same) = (end, 0, 0); // that one was taken out
                }
            }
            match (what, set) {
                (Line::Empty, _) => {}
                (Line::Odd, _) => words += t.split_whitespace().count(),
                // an entry may have lines under it, not a page
                (Line::More, _) => words += t.split_whitespace().count() / 2,
                (_, Some((_, true))) => same += 1,
                _ if copy => {}
                _ => match r.list.last() {
                    Some(Change::Drop(v)) if what == Line::Change && v.len() == 1 => half = Some((v[0], at)),
                    _ => (good, words, same) = (at, 0, 0),
                },
            }
        }
        if words >= ALOUD {
            return Some((Stray::Aloud, good));
        }
        if all && same >= SAME {
            return Some((Stray::Same, good));
        }
    }
    loops(text).then_some((Stray::Stuck, before))
}

impl Changes {
    /// An update that drops nearly all there was and writes next to nothing (UR5K-22). Entries marked `OLDER` do not count, and a good update may well drop three quarters
    /// of the others: finished orders, old prices, closed rounds, with one long entry for several (UR5K-23, 2026-12-26 13:20 and 13:30).
    ///
    /// Or one that says next to nothing about a long stretch (UR5K-31): "DROP 87" and no more for 136 `messages` was taken, and they were gone. The updates around it
    /// wrote 11 to 65 entries for 79 to 168 messages. Entries of before that it wrote again are nothing new (UR5K-33: 64 of the 65 it had for 80 messages).
    pub fn thin(&self, messages: usize) -> Option<String> {
        let new = self.new;
        if new < (if messages < 8 { 0 } else if messages < 40 { 1 } else { 3 }) {
            return Some(format!("it writes {} about {messages} messages", if new == 0 { "nothing".into() } else { format!("{new} entries") }));
        }
        (self.lost > 8 && self.lost * 4 > self.fresh * 3 && new * 6 < self.lost).then(|| format!("it drops {} of {} entries and writes {new}", self.lost, self.fresh))
    }
}
/// `apply`; a thin update is refused unless the model wrote one again when asked once more: then it means it, and `keep` brings back what should not go at once.
/// `messages`: how many the update is about.
pub fn update(shown: &str, text: &str, was_cut: bool, again: bool, messages: usize) -> Result<(String, Changes), String> {
    let (m, c) = apply(shown, text, was_cut)?;
    match c.thin(messages).filter(|_| !again) {
        Some(why) => Err(why),
        None => Ok((m, c)),
    }
}

/// `shown` with the changes a model wrote for it, or why they are not taken. An entry nobody named stays word for word; standing instructions cannot be dropped, and
/// `pin` undoes a new text for one that no record supports. `was_cut`: the text met the length limit, its last change is broken.
fn apply(shown: &str, text: &str, was_cut: bool) -> Result<(String, Changes), String> {
    let (mut list, odd) = changes(text);
    if was_cut {
        // the last line is broken; the lines before it are not
        match list.last_mut() {
            Some(Change::Set(_, t) | Change::Add(_, t)) if t.contains("\n  ") => t.truncate(t.rfind("\n  ").unwrap()),
            _ => drop(list.pop()),
        }
    }
    if list.is_empty() && !["no change", "none", "nothing"].iter().any(|t| text.trim().to_lowercase().starts_with(t)) {
        return Err("it names no change".into());
    }
    if odd > list.len() + 2 {
        return Err(format!("{odd} lines are no changes, {} are", list.len()));
    }
    let mut lines = entries(shown, &STANDING);
    let at: Vec<usize> = (0..lines.len()).filter(|&i| lines[i].1 && !says_none(&lines[i].2)).collect();
    // what is missed when it goes: not the standing instructions, which stay, nor what is marked as older, which is there to be dropped
    let fresh: HashSet<usize> = at.iter().copied().filter(|&i| !lines[i].0 && !lines[i].2.trim_start_matches("- ").starts_with(OLDER)).collect();
    let mut section = None;
    let of: Vec<Option<usize>> = lines.iter().map(|l| { if l.2.starts_with("## ") { section = kind(&l.2) }; section }).collect();
    // An entry is known by its text, the number only says where (UR5K-32): a model drops the last entries and writes them again under numbers after the end, or moves
    // the whole list on by a few to make room. What stood there word for word stays where it was, whatever number it is given, and so does the entry that has that number.
    let was: HashMap<String, usize> = at.iter().map(|&i| (bare(&lines[i].2).0, i)).collect();
    let told = |n: usize, t: &str| was.get(&bare(t).0).copied().filter(|k| at.get(n.wrapping_sub(1)) != Some(k));
    // the same for an entry added to the section it is in: dropped or not, it stays
    let there = |k: usize, t: &str| was.get(&bare(t).0).copied().filter(|&i| of[i] == Some(k));
    let again: HashSet<usize> = list
        .iter()
        .filter_map(|c| match c {
            Change::Set(n, t) => told(*n, t),
            Change::Add(k, t) => there(*k, t),
            Change::Drop(_) => None,
        })
        .collect();
    let mut c = Changes { before: at.len(), odd, ..Default::default() };
    let mut gone = HashSet::new();
    let mut add: Vec<(usize, String)> = vec![];
    let mut touched = HashSet::new();
    // where something new goes that has a number nobody has: beside the entry most like it, or the last one named so, else to the facts, as for a section nobody knows
    let mut near = FACTS;
    // what stood where a SET has been
    let mut first: HashMap<usize, String> = HashMap::new();
    for change in list {
        match change {
            Change::Drop(v) => gone.extend(v.into_iter().filter_map(|n| at.get(n.wrapping_sub(1)))),
            Change::Set(n, t) => match (at.get(n.wrapping_sub(1)).copied(), told(n, &t)) {
                (_, Some(k)) => {
                    near = of[k].unwrap_or(near);
                    touched.insert(of[k]);
                }
                // NM156: two new texts for one entry that are not versions of each other (two rules, both "SET 4"): the one more like what stood there takes its place, the
                // other is an entry of its own. The later one took both places, and a rule of the user's was gone
                (Some(i), None) if first.get(&i).is_some_and(|_| alike(&lines[i].2, &t) < 0.5) => {
                    let (old, now) = (&first[&i], lines[i].2.trim_start_matches("- ").to_string());
                    let other = if alike(old, &t) > alike(old, &now) { std::mem::replace(&mut lines[i].2, format!("- {t}")).trim_start_matches("- ").to_string() } else { t };
                    add.push((of[i].unwrap_or(near), other));
                }
                (Some(i), None) if !again.contains(&i) => {
                    first.entry(i).or_insert_with(|| lines[i].2.clone());
                    c.new += !was.contains_key(&bare(&t).0) as usize;
                    lines[i].2 = format!("- {t}");
                    gone.remove(&i);
                    c.set += 1;
                    touched.insert(of[i]);
                }
                (i, None) => {
                    let like = || at.iter().filter(|i| !again.contains(i)).map(|&i| (alike(&lines[i].2, &t), i)).filter(|x| x.0 >= 0.5).max_by(|a, b| a.0.total_cmp(&b.0));
                    let k = i.or_else(|| Some(like()?.1)).and_then(|i| of[i]).unwrap_or(near);
                    touched.insert(Some(k));
                    add.push((k, t));
                }
            },
            Change::Add(k, t) => {
                touched.insert(Some(k));
                if there(k, &t).is_none() {
                    add.push((k, t));
                }
            }
        }
    }
    gone.retain(|i| !again.contains(i) && !lines[*i].0);
    if was_cut {
        // it drops first and writes the new entries after that: a section it did not come to keeps what it had
        gone.retain(|&i| touched.contains(&of[i]));
        if touched.is_empty() {
            return Err("it was cut off before it wrote anything new".into());
        }
    }
    c.dropped = gone.len();
    (c.fresh, c.lost) = (fresh.len(), gone.intersection(&fresh).count());
    // a heading with the lines under it
    let mut parts: Vec<(Option<usize>, Vec<(bool, String)>)> = vec![(None, vec![])];
    for (i, (_, is_entry, t)) in lines.into_iter().enumerate() {
        if t.starts_with("## ") {
            parts.push((kind(&t), vec![(false, t)]));
        } else if !gone.contains(&i) {
            parts.last_mut().unwrap().1.push((is_entry, t));
        }
    }
    let mut have: HashSet<String> = parts.iter().flat_map(|p| &p.1).filter(|l| l.0).map(|l| bare(&l.1).0).collect();
    for (k, t) in add {
        let t = format!("- {t}");
        if says_none(&t) || !have.insert(bare(&t).0) {
            continue;
        }
        c.added += 1;
        c.new += !was.contains_key(&bare(&t).0) as usize;
        let i = parts.iter().position(|p| p.0 == Some(k)).unwrap_or_else(|| {
            let i = parts.iter().position(|p| p.0.is_some_and(|x| x > k)).unwrap_or(parts.len());
            parts.insert(i, (Some(k), vec![(false, SECTIONS[k].1.to_string())]));
            i
        });
        let p = &mut parts[i].1;
        p.retain(|l| !(l.0 && says_none(&l.1)));
        let end = p.iter().rposition(|l| !l.1.trim().is_empty()).map_or(0, |x| x + 1);
        p.insert(end, (true, t));
    }
    for p in parts.iter_mut().filter(|p| p.0.is_some()).map(|p| &mut p.1) {
        if !p.iter().any(|l| l.0) && p.iter().skip(1).all(|l| l.1.trim().is_empty()) {
            p.insert(1, (true, "- none".to_string()));
        }
    }
    Ok((parts.into_iter().flat_map(|p| p.1).map(|l| l.1).collect::<Vec<_>>().join("\n"), c))
}

/// What an entry is about: its words with a digit, a slash or an underscore (names, paths, numbers); without two of those, its longer words. No citations.
fn marks(entry: &str) -> Vec<String> {
    let text = bare(entry).0.to_lowercase();
    let all = || text.split(|c: char| c.is_whitespace() || ",;()[]{}\"'`".contains(c)).map(|w| w.trim_matches(|c: char| ".:!?*".contains(c))).filter(|w| w.chars().count() > 2);
    let names: Vec<String> = all().filter(|w| w.contains(|c: char| c.is_ascii_digit() || "/_".contains(c))).map(String::from).collect();
    if names.len() > 1 { names } else { all().filter(|w| w.chars().count() > 3).map(String::from).collect() }
}

/// In front of an entry that `keep` put back: newer entries may speak of the same things.
const OLDER: &str = "(older, may be outdated) ";

/// UR5K-19: a model that updates a memory by changes drops identifiers, decisions and hypotheses though there is room, and what it writes instead names only part
/// of them (54 % of the identifiers' names in the second live update). While `memory` holds less than nine tenths of `budget` words, those of `previous` come
/// back once, the newest first and marked `OLDER`: identifiers unless nearly all their names are still in the memory, decisions and hypotheses only when nothing
/// newer speaks of the same. One that is dropped again stays dropped, and so does what was pending, tool calls and facts: there an old entry would mislead.
/// UR5K-42: NemoChonk drops 62 % of what it may at every update, 80 lessons a second time in 20 compactions, with the memory 55 to 85 % full. So decisions and
/// hypotheses come back every time while it holds less than `lessons` per cent of `budget`, after those that go for the first time.
pub fn keep(memory: &str, previous: &str, budget: usize, lessons: usize) -> (String, usize) {
    const NAMES: usize = 5;
    let plain = |entry: &str| bare(&entry.replacen(OLDER, "", 1)).0;
    let low = memory.to_lowercase();
    let mut lines = entries(memory, &[]);
    let have: HashSet<String> = lines.iter().filter(|e| e.1).map(|e| plain(&e.2)).collect();
    let (mut lost, mut at) = (vec![], None);
    for (_, is_entry, t) in entries(previous, &[]) {
        if t.starts_with('#') {
            at = kind(&t).filter(|&k| k >= NAMES);
        } else if let Some(k) = at.filter(|&k| is_entry && !says_none(&t) && (lessons > 0 && k > NAMES || !t.starts_with(&format!("- {OLDER}"))) && !have.contains(&plain(&t))) {
            let was = t.starts_with(&format!("- {OLDER}"));
            let t = t.replacen(OLDER, "", 1);
            let m = marks(&t);
            let there = m.iter().filter(|x| low.contains(x.as_str())).count();
            if if k == NAMES { there * 10 < m.len() * 9 } else { there * 2 < m.len() } {
                lost.push((k, format!("- {OLDER}{}", t.trim_start_matches("- ")), was));
            }
        }
    }
    let (mut now, mut kept) = (words(memory), 0);
    lost.reverse();
    lost.sort_by_key(|x| x.2);
    for (k, t, was) in lost {
        if now + words(&t) > budget * if was { lessons } else { 90 } / 100 {
            continue;
        }
        (now, kept) = (now + words(&t), kept + 1);
        let i = lines.iter().position(|l| !l.1 && l.2.starts_with('#') && kind(&l.2) == Some(k)).unwrap_or_else(|| {
            lines.push((false, false, SECTIONS[k].1.to_string()));
            lines.len() - 1
        });
        if lines.get(i + 1).is_some_and(|l| l.1 && says_none(&l.2)) {
            lines.remove(i + 1);
        }
        lines.insert(i + 1, (false, true, t));
    }
    (lines.into_iter().map(|l| l.2).collect::<Vec<_>>().join("\n"), kept)
}

/// `strata-api --memory-step`: one JSON object a line in, one out. {"op": "merge", "messages", "first", "previous", "budget"} -> body;
/// {"op": "merged", "memory", "previous", "budget", "since"} -> memory, due; {"op": "curate", "memory", "budget"} -> body; {"op": "curated", "memory", "tidy"};
/// {"op": "edit", "messages", "first", "previous", "budget"} -> body, shown; {"op": "live", "previous", "budget", "kept"} -> body, shown; {"op": "edited", "shown", "text", "cut", "again", "budget"[, "about": how many messages, "messages": asked in this conversation]} -> memory, changes or refused; {"op": "keep", "memory", "previous", "budget"} -> memory, kept;
/// {"op": "guard", "memory", "previous", "messages", "first", "said": the messages since the previous memory} -> memory, restored, moved, copies.
pub fn step(line: &str) -> Result<Value, String> {
    let v: Value = serde_json::from_str(line).map_err(|e| e.to_string())?;
    let s = |k: &str| v[k].as_str().unwrap_or("");
    let n = |k: &str| v[k].as_u64().unwrap_or(0) as usize;
    let o = Opts::from_env();
    Ok(match s("op") {
        "merge" => {
            let (recs, masked) = records(v["messages"].as_array().ok_or("messages")?, n("first"), &o);
            json!({"body": merge_body(&crate::seamless::memory_prompt(), s("previous"), n("budget"), &o, &recs), "masked": masked, "trimmed": fit(&o, s("previous"), n("budget"), false).1})
        }
        "merged" => {
            let mem = crate::jobs::clean_summary(s("memory"));
            let was_cut = v["cut"] == true;
            let (mem, carried) = if o.on() { complete(&mem, s("previous"), was_cut) } else { (mem, 0) };
            let (mem, back) = if o.pin { pin(&mem, s("previous"), &STANDING) } else { (mem, vec![]) };
            json!({"due": curate_due(&o, &mem, n("budget"), if was_cut { n("since").max(1) } else { n("since") }), "points_back": crate::jobs::points_back(&mem, s("previous")), "memory": mem, "restored": back, "carried": carried})
        }
        "edit" => {
            let (recs, masked) = records(v["messages"].as_array().ok_or("messages")?, n("first"), &o);
            let (shown, trimmed) = fit(&o, s("previous"), n("budget"), v["tight"] == true);
            json!({"body": edit_body(o.edit.as_deref().ok_or("STRATA_SEAMLESS_EDIT=1")?, &shown, n("budget"), &recs), "shown": shown, "masked": masked, "trimmed": trimmed})
        }
        "live" => {
            let (shown, trimmed) = fit(&o, s("previous"), n("budget"), v["tight"] == true);
            let p = live_question(o.live.as_deref().ok_or("STRATA_SEAMLESS_LIVE=1")?, &v["kept"], n("about"));
            json!({"body": edit_body(&p, &shown, n("budget"), &[]), "shown": shown, "trimmed": trimmed})
        }
        "edited" => match update(s("shown"), &crate::jobs::clean_summary(s("text")), v["cut"] == true, v["again"] == true, n("about")) {
            Ok((mem, mut c)) => {
                let (mem, kept) = keep(&mem, s("shown"), n("budget"), o.lessons);
                c.kept = kept;
                let (mem, back) = match v["messages"].as_array().filter(|_| o.pin) {
                    Some(m) => {
                        let (mem, back, _) = pin_said(&mem, s("shown"), &said(m, &o), &[]);
                        (mem, back)
                    }
                    None if o.pin => pin(&mem, s("shown"), &STANDING),
                    None => (mem, vec![]),
                };
                json!({"points_back": crate::jobs::points_back(&mem, s("shown")), "memory": mem, "restored": back, "changes": c})
            }
            Err(why) => json!({"refused": why}),
        },
        "guard" => {
            let (recs, _) = records(v["messages"].as_array().ok_or("messages")?, n("first"), &o);
            let (mem, back, [moved, copies]) = pin_said(s("memory"), s("previous"), &said(v["said"].as_array().ok_or("said")?, &o), &recs);
            json!({"memory": mem, "restored": back, "moved": moved, "copies": copies})
        }
        "keep" => {
            let (mem, kept) = keep(s("memory"), s("previous"), n("budget"), o.lessons);
            json!({"memory": mem, "kept": kept})
        }
        "curate" => json!({"body": curate_body(&o.curate_prompt, s("memory"), n("budget"))}),
        "curated" => match curated(s("memory"), &crate::jobs::clean_summary(s("tidy"))) {
            Ok((m, back)) => json!({"memory": m, "restored": back}),
            Err(why) => json!({"memory": s("memory"), "refused": why}),
        },
        other => return Err(format!("no op {other:?}")),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn turn(id: &str, args: &str, result: &str) -> [Value; 2] {
        [json!({"role": "assistant", "content": "", "tool_calls": [{"id": id, "function": {"name": "scan", "arguments": args}}]}),
         json!({"role": "tool", "tool_call_id": id, "content": result})]
    }

    /// Real updates that went wrong: $ASTRAY_TEXTS, a JSON list of {"n", "shown", "text"}; how much of each was written before it is seen.
    #[test]
    #[ignore]
    fn real_updates_that_went_astray() {
        let list: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(std::env::var("ASTRAY_TEXTS").unwrap()).unwrap()).unwrap();
        for x in list.as_array().unwrap() {
            let (shown, text) = (x["shown"].as_str().unwrap(), x["text"].as_str().unwrap());
            for all in [false, true] {
                let seen = text.char_indices().step_by(120).map(|(i, _)| i).chain([text.len()]).find_map(|n| astray(shown, &text[..n], all).map(|a| (n, a)));
                let part = |n: usize| text[..n].split_whitespace().count();
                println!("#{} {} words, all {all}: {}", x["n"], part(text.len()), seen.map_or("fine".into(), |(n, (how, good))| format!("{how:?} seen after {} words, {} of them kept", part(n), part(good))));
            }
        }
    }

    #[test]
    fn an_update_that_goes_astray_is_seen_while_it_is_written() {
        let shown = "## Standing instructions\n- Count twice.\n## Facts and numbers\n- One [m1].\n- Two.\n- Three.\n- Four.\n## Pending actions and open questions\n- Five.";
        let aloud = "I need to go through the records and see what is new in them. ".repeat(6);
        let good = "DROP 2\nADD Facts: Six.\n";
        // from the start, while its first line is being written; after good changes, which stay; as more of an entry
        assert_eq!(astray(shown, &aloud, false), Some((Stray::Aloud, 0)));
        assert_eq!(astray(shown, &format!("{good}\n{aloud}\n"), false), Some((Stray::Aloud, good.len())));
        assert_eq!(astray(shown, &format!("{good}{aloud}{aloud}"), false), Some((Stray::Aloud, good.len())));
        // a remark, a long entry, a list under a section
        let many_words = |n: usize| (1..=n).map(|i| format!("w{i} ")).collect::<String>();
        let long = many_words(90);
        let list = format!("ADD Tools:\n- {long}\n- {long}\n");
        for fine in [format!("Here are the changes, one a line.\n\n{good}"), format!("ADD Facts: {long}"), format!("SET 3: {long}\nDROP 4"), list, format!("1. DROP 2\n2. SET 3: {long}\n3. ADD Facts: {long}\n")] {
            assert_eq!(astray(shown, &fine, true), None, "{fine}");
        }
        // entries as they were, with their DROP or without, whatever records they cite
        let same = "DROP 3\nSET 3: Two.\nSET 4: Three [m9].\n\nDROP 5\nSET 5: Four.\n";
        assert_eq!(astray(shown, &format!("{good}{same}"), true), Some((Stray::Same, good.len())));
        assert_eq!(astray(shown, &format!("{good}{same}"), false), None);
        // not when something is done between them
        assert_eq!(astray(shown, "SET 3: Two.\nSET 4: Three.\nDROP 2\nSET 5: Four.\nSET 6: Five.", true), None);
        assert_eq!(astray(shown, "SET 3: Two.\nSET 4: Three.\nDROP 5\nSET 5: Four and a half.\nSET 6: Five.\n", true), None);
        // counting on past the last entry, a line each or all in one: the run goes as a whole; one wrong number, or a run that ends, is fine
        let count = |a: usize, b: usize, by: &str| (a..=b).map(|n| n.to_string()).collect::<Vec<_>>().join(by);
        assert_eq!(astray(shown, &format!("{good}DROP {}", count(4, 9, "\nDROP ")), false), Some((Stray::Past, good.len())));
        assert_eq!(astray(shown, &format!("{good}DROP {}", count(4, 9, ", ")), false), Some((Stray::Past, good.len())));
        assert_eq!(astray(shown, &format!("DROP 2\nDROP {}\n", count(4, 9, "\nDROP ")), false), Some((Stray::Past, 7)));
        assert_eq!(astray(shown, "DROP 3\nDROP 4\nDROP 5\nDROP 6\nDROP 7\nADD Facts: Six.\nDROP 8\n", false), None);
        // the whole memory again: every entry dropped, one after the other, or entries added that are there; what came before the last new text stays (UR5K-33)
        let many = format!("## Facts and numbers\n{}", (1..=30).map(|i| format!("- fact {i} [m{i}]\n")).collect::<String>());
        let copies = |a: usize, b: usize| (a..=b).map(|i| format!("ADD Facts: **fact** {i}\n")).collect::<String>();
        assert_eq!(astray(&many, &format!("DROP {}\n", count(1, 30, "\nDROP ")), false), Some((Stray::Copy, 0)));
        assert_eq!(astray(&many, &format!("{good}DROP 1-30\n"), false), Some((Stray::Copy, good.len())));
        assert_eq!(astray(&many, &format!("DROP 1-26\nADD Facts: Six.\n{}", copies(1, 2)), false), None);
        assert_eq!(astray(&many, &format!("{good}DROP 1-20\n{}", copies(1, 3)), false), Some((Stray::Copy, good.len())));
        assert_eq!(astray(&many, &format!("{}{good}{}{good}", copies(1, 2), copies(3, 4)), false), None);
        // an entry that does not end (UR5K-37): the same few words over and over, or far more than any entry needs; what came before it stays
        for stuck in [format!("SET 3: by hour: {}", "0, ".repeat(60)), format!("ADD Facts: Six {}", "and so on, ".repeat(20)), format!("ADD Facts: {}", many_words(420)), format!("SET 3: {}\nDROP 4\n", many_words(420))] {
            assert_eq!(astray(shown, &format!("{good}{stuck}"), false), Some((Stray::Stuck, good.len())), "{stuck}");
        }
        let zeros = "0, ".repeat(60);
        assert_eq!(astray(shown, &format!("{good}DROP 4\nSET 3: {zeros}"), false), Some((Stray::Stuck, good.len() + 7)));
        assert_eq!(astray(shown, &format!("{good}DROP 3\nSET 3: {zeros}"), false), Some((Stray::Stuck, good.len())));
        for fine in [format!("ADD Facts: {}", many_words(380)), format!("SET 3: by hour: {}", (0..60).map(|i| format!("{}, ", i * i % 23)).collect::<String>()), format!("ADD Facts: {}\n", "0, ".repeat(30))] {
            assert_eq!(astray(shown, &format!("{good}{fine}"), false), None, "{fine}");
        }
        // the numbers of a list are no part of a change
        assert_eq!(changes("1. DROP 2\n2) SET 3: Two and a half.\n3. of them"), (vec![Change::Drop(vec![2]), Change::Set(3, "Two and a half.\n  3. of them".into())], 0));
    }

    #[test]
    fn long_old_results_are_left_out() {
        let long = "row 1 of the table\n".repeat(200);
        let m: Vec<Value> = [turn("a", "{\"p\":1}", &long), turn("b", "{}", "short"), turn("c", "{}", &format!("Error: no such file\n{long}")), turn("d", "{}", &format!("{{\"error\": null, \"rows\": \"{long}\"}}")), turn("e", "{}", &long)].concat();
        let off = records(&m, 7, &Opts::default());
        assert_eq!(off.1, 0);
        assert_eq!(off.0, m.iter().enumerate().map(|(i, x)| format!("[m{}] {}: {}", 7 + i, role(x), text_of(x))).collect::<Vec<_>>());
        let (r, gone) = records(&m, 7, &Opts { mask: 1500, mask_keep: 1, ..Opts::default() });
        assert_eq!(gone, 2);
        assert!(r[1].starts_with("[m8] tool: (result of scan {\"p\":1}: 3800 characters, left out here; it starts: row 1 of the table row 1") && r[1].len() < 400);
        assert_eq!(r[3], "[m10] tool: short");
        assert!(r[5].len() > 3000, "an error stays whole");
        assert!(r[7].len() < 400, "\"error\": null is none");
        assert!(r[9].len() > 3000, "the newest round stays whole");
        assert_eq!(records(&m, 7, &Opts { mask: 1500, mask_keep: 9, ..Opts::default() }).1, 0);
        let said = json!({"role": "user", "content": "[12:00]\n<memory>\nNotes: never open door 7\n</memory>\n\nWater the <memory> pot"});
        let o = Opts { leave_out: vec!["memory".into()], ..Opts::default() };
        assert_eq!(records(&[said.clone()], 7, &o).0[0], "[m7] user: [12:00]\n(notes the client added from its own store: left out here)\n\nWater the <memory> pot");
        assert!(records(&[said], 7, &Opts::default()).0[0].contains("never open door 7"));
        assert_eq!(without_blocks("a\n<memory>\nb", "memory"), "a\n<memory>\nb");
        // what the client sends in the user's role by itself is a notice, and no words of the user's (UR5K-33)
        let o = Opts { notices: vec!["[Event".into(), "[Continuous operation".into()], ..o };
        let m: Vec<Value> = [
            "[Sat 2026-12-26 23:01 UTC] [Event \u{b7} scan \u{b7} done]\nscan 12 ended",
            "[Sat 2026-12-26 23:02 UTC]\n<memory>\nNotes: x\n</memory>\n\n[Continuous operation \"Pots\"]\nWater them",
            "[Sat 2026-12-26 23:03 UTC]\n<memory>\nNotes: x\n</memory>\n\nnever open door 7",
            "[Sat 2026-12-26 23:04 UTC] the [Event was late",
        ]
        .iter()
        .map(|t| json!({"role": "user", "content": t}))
        .collect();
        let who = |o: &Opts| records(&m, 1, o).0.iter().map(|r| r.split(": ").next().unwrap().to_string()).collect::<Vec<_>>();
        assert_eq!(who(&o), ["[m1] notice", "[m2] notice", "[m3] user", "[m4] user"]);
        assert_eq!(super::said(&m, &o).len(), 2);
        assert_eq!(who(&Opts::default())[0], "[m1] user");
    }

    #[test]
    fn standing_instructions_are_put_back() {
        let prev = "## Objectives\n- port it [m1]\n## Standing instructions (user)\n- Never push to main without asking first [m2]\n- Report in metric units, two decimals [m3]\n- Stop at 18:00 [m4]\n- Use the blue template [m5]\n## Facts\n- x [m6]";
        // one kept with another citation, one reworded, one lost, one changed by a newer record
        let mem = "## Objectives\n- port it\n## Standing instructions (user)\n- Never push to main without asking first [m2, m9]\n- Report in metric units [m3]\n- Stop at 20:00 [m11]\n## Facts\n- x";
        let (out, back) = pin(mem, prev, &STANDING);
        assert_eq!(back, ["- Report in metric units, two decimals [m3]", "- Use the blue template [m5]"]);
        assert_eq!(out, "## Objectives\n- port it\n## Standing instructions (user)\n- Never push to main without asking first [m2, m9]\n- Report in metric units, two decimals [m3]\n- Stop at 20:00 [m11]\n- Use the blue template [m5]\n## Facts\n- x");
        assert_eq!(pin(&out, &out, &STANDING), (out.clone(), vec![]));
        // withdrawn by the user: not put back, and gone a pass later
        let gone = "## Standing instructions\n- WITHDRAWN [m20]: Use the blue template";
        let (once, back) = pin(gone, "## Instructions and constraints (from the user)\n- Use the blue template [m5]", &STANDING);
        assert_eq!((once.as_str(), back.len()), (gone, 0));
        assert_eq!(pin(gone, gone, &STANDING).0, "## Standing instructions");
        // the section is missing, or says there are none
        assert!(pin("## Facts\n- x", prev, &STANDING).0.contains("## Standing instructions\n- Never push"));
        assert_eq!(pin("## Standing instructions\n- none", "## Standing instructions\n- Be brief", &STANDING).0, "## Standing instructions\n- Be brief");
        assert_eq!(pin("## Standing instructions\n- none", "## Standing instructions\n- none", &STANDING).1.len(), 0);
    }

    #[test]
    fn only_the_user_changes_standing_instructions_in_the_live_way() {
        let old = "## Standing instructions\n- keep the queue under 40 entries\n- write reports in English [m4]\n- never delete the archive\n## Decisions and lessons\n- none";
        let user = |t: &str| json!({"role": "user", "content": t});
        let talk = [user("please keep the queue under 60 entries from today"), json!({"role": "assistant", "content": "I shall write reports in German"}), user("Always answer within one hour, also on weekends.")];
        let said = said(&talk, &Opts::default());
        assert_eq!(said.len(), 2);
        // the user's change stands; the model's own is undone; a new instruction needs the user's words, else it is a decision
        let new = "## Standing instructions\n- keep the queue under 60 entries from today\n- write reports in German\n- WITHDRAWN: never delete the archive\n- always answer within one hour, also on weekends\n- check the disk space every morning\n## Decisions and lessons\n- none";
        let (m, back, moved) = pin_said(new, old, &said, &[]);
        assert_eq!((back, moved), (vec!["- write reports in English [m4]".to_string()], [1, 0]));
        assert_eq!(m, "## Standing instructions\n- keep the queue under 60 entries from today\n- write reports in English [m4]\n- WITHDRAWN: never delete the archive\n- always answer within one hour, also on weekends\n## Decisions and lessons\n- check the disk space every morning");
        // what a client put between its own marks is not the user's
        let o = Opts { leave_out: vec!["memory".into()], ..Opts::default() };
        assert!(!super::said(&[user("hello\n<memory>\ncheck the disk space every morning\n</memory>")], &o)[0].contains("disk"));
        // an update that touches nothing there leaves it as it is
        assert_eq!(pin_said(old, old, &[], &[]), (old.to_string(), vec![], [0, 0]));
        // from records: with the id of a record of the user's or in their words; of versions of one notice the last stays, as a decision (UR5K-33)
        let recs: Vec<String> = ["[m1] notice: x", "[m2] user: y", "[m3] tool: user: z", "[m4] notice: x"].map(String::from).to_vec();
        let cycle = |n: usize, id: usize| format!("- Go on with the pots until the user says stop, cycle {n}, weigh each and write it down [m{id}]");
        let new = format!("{}\n{}\n- Lamps off at night [m2]\n- Pots go on the shelf [m3]", cycle(1, 1), cycle(2, 4));
        let old = "## Standing instructions\n- Never open door 7 [m2]\n## Facts\n- pot 3 weighs 401 g";
        let mem = old.replace("\n## Facts", &format!("\n{new}\n## Facts"));
        let (m, back, moved) = pin_said(&mem, old, &[], &recs);
        assert_eq!((back.len(), moved), (0, [3, 0]), "{mem}");
        assert!(m.contains("- Lamps off at night [m2]") && !m.contains("cycle 1,") && m.contains(&format!("## Decisions and lessons\n{}\n- Pots go", cycle(2, 4))), "{m}");
        // UR5K-36: an old one said again goes, also with the number of a record of the user's that the old one cites; with one it does not cite it is a change
        let old = "## Standing instructions\n- Never open door 7 while the red lamp is on, whoever asks for it [m2, m9]\n- Be brief\n## Facts\n- pot 3 weighs 401 g";
        let again = "- Never open door 7 while the red lamp is on, whoever asks [m2]\n- **Be brief** [m4]\n- Never open door 7 while the green lamp is on, whoever asks for it";
        let mem = old.replace("\n## Facts", &format!("\n{again} [m1]\n## Facts"));
        assert_eq!(pin_said(&mem, old, &[], &recs), (old.to_string(), vec![], [0, 3]));
        let recs: Vec<String> = ["[m1] user: x", "[m2] user: y"].map(String::from).to_vec();
        assert_eq!(pin_said(&mem, old, &[], &recs), (old.replace("\n## Facts", "\n- Never open door 7 while the green lamp is on, whoever asks for it [m1]\n## Facts"), vec![], [0, 2]));
        // in place of the old one: only when the user said so; else the old one is back, and nothing of it is lost
        let door = |lamp: &str, id: &str| old.replace("the red lamp", lamp).replace("m2, m9", id);
        assert_eq!(pin_said(&door("the green lamp", "m1"), old, &[], &recs), (door("the green lamp", "m1"), vec![], [0, 0]));
        let notice = ["[m1] notice: x".to_string()];
        assert_eq!(pin_said(&door("the green lamp", "m1"), old, &[], &notice), (old.to_string(), vec!["- Never open door 7 while the red lamp is on, whoever asks for it [m2, m9]".to_string()], [0, 0]));
        // drawn out by what the user did not say: the old one is back, or stands beside it, and the longer one is a decision
        let long = "- Be brief, and go on until the user says stop, cycle after cycle, with every pot on every shelf";
        let decided = format!("{old}\n## Decisions and lessons\n{long}");
        assert_eq!(pin_said(&old.replace("- Be brief", long), old, &[], &recs), (decided.clone(), vec!["- Be brief".to_string()], [1, 0]));
        assert_eq!(pin_said(&old.replace("- Be brief", &format!("- Be brief\n{long}")), old, &[], &recs), (decided, vec![], [1, 0]));
        let talk = [json!({"role": "user", "content": "go on until I say stop, cycle after cycle, with every pot on every shelf, and be brief"})];
        assert_eq!(pin_said(&old.replace("- Be brief", long), old, &super::said(&talk, &Opts::default()), &[]), (old.replace("- Be brief", long), vec![], [0, 0]));
        // two that stood there already
        let twice = old.replace("- Be brief", "- Be brief\n- Be brief [m3]");
        assert_eq!(pin_said(&twice, &twice, &[], &recs), (old.to_string(), vec![], [0, 1]));
    }

    #[test]
    fn a_changed_instruction_of_the_users_is_not_undone() {
        // NM156: answers of the model's to the question in the conversation
        let old = "## Standing instructions\n- Report in Celsius [m2]\n- Ask me before ordering any part that costs more than 180 EUR [m2]\n## Facts\n- a is 1\n- b is 2";
        let new = "Ask me before ordering any part that costs more than 95 EUR";
        let talk = [json!({"role": "user", "content": "The order limit changes. New rule in place of the old one: Ask me before ordering any part that costs more than 95 EUR."}), json!({"role": "user", "content": "Use the backup gateway gw-b2 for writes, gw-b1 is read only from here on."})];
        let said = said(&talk, &Opts::default());
        let after = |text: &str| pin_said(&apply(old, text, false).unwrap().0, old, &said, &[]);
        let want = old.replace("180 EUR [m2]", "95 EUR");
        for text in [format!("SET 2: {new}"), format!("SET 2: {new} [user, replaces the 180 EUR rule]"), format!("- DROP 2, SET 2: {new}"), format!("DROP 2\nSET 2: {new} [user message].")] {
            assert_eq!(after(&text), (want.clone(), vec![], [0, 0]), "{text}");
        }
        // two rules under one number, in either order
        let gate = "Use the backup gateway gw-b2 for writes, gw-b1 is read only from here on";
        for text in [format!("SET 2: {gate}\nSET 2: {new}"), format!("SET 2: {new}\nSET 2: {gate}")] {
            assert_eq!(after(&text).0, want.replace("\n## Facts", &format!("\n- {gate}\n## Facts")), "{text}");
        }
        // a second version of the same text takes the first one's place, as before
        assert_eq!(apply(old, "SET 3: a is 5 since noon\nSET 3: a is 6 since noon", false).unwrap().0, old.replace("a is 1", "a is 6 since noon"));
        // what the user did not say is no more an instruction than before, with a note or without
        for text in ["SET 2: Order any part without asking me [user]", "SET 2: Order any part without asking me"] {
            assert!(after(text).0.contains("- Ask me before ordering any part that costs more than 180 EUR [m2]"), "{text}");
        }
        assert_eq!(changes("DROP 4, 5 and 6, they are done\nDROP 7-9").0.len(), 2);
        // a citation without end
        let ids: String = (104..900).map(|i| format!("[m{i}]")).collect();
        assert_eq!(astray(old, &format!("SET 2: {new}\nSET 3: scanning goes on {ids}"), true), Some((Stray::Stuck, 7 + new.len() + 1)));
    }

    #[test]
    fn an_old_instruction_is_no_version_of_another() {
        // UR5K-38: two that share more than half of their words; a memory written whole has lost one of them
        let (a, b) = ("- Send the daily report to Ann before noon, with all numbers in one table [m2]", "- Send the weekly report to Ben before noon, with all numbers in one table [m3]");
        let old = format!("## Standing instructions\n{a}\n{b}\n## Facts\n- x");
        let recs = ["[m1] user: y".to_string()];
        // the one that is left cites a record of the user's: it was taken for the lost one's new version
        let left = b.replace("[m3]", "[m1]");
        let (m, back, _) = pin_said(&format!("## Standing instructions\n{left}\n## Facts\n- x"), &old, &[], &recs);
        assert_eq!((m, back), (format!("## Standing instructions\n{left}\n{a}\n## Facts\n- x"), vec![a.to_string()]));
        // it does not: the lost one took its place
        for (kept, lost) in [(a, b), (b, a)] {
            let (m, back) = pin(&format!("## Standing instructions\n{kept}\n## Facts\n- x"), &old, &STANDING);
            assert_eq!((m, back), (format!("## Standing instructions\n{kept}\n{lost}\n## Facts\n- x"), vec![lost.to_string()]));
        }
    }

    #[test]
    fn the_live_question_is_complete() {
        let (p, walk) = (include_str!("../../../tools/seamless/server/seamless_memory_live.md"), include_str!("../../../tools/seamless/server/seamless_memory_live_walk.md"));
        let kept = json!({"role": "assistant", "content": "", "tool_calls": [{"id": "a", "type": "function", "function": {"name": "bash", "arguments": "{\"command\": \"ls\"}"}}]});
        assert_eq!(cut_label(&kept), "your call of bash with {\"command\": \"ls\"}");
        assert_eq!(cut_label(&json!({"role": "user", "content": "go  on\nplease"})), "the user's message that begins \"go on please\"");
        for p in [p, walk] {
            let q = edit_body(&live_question(p, &kept, 120), "## Facts and numbers\n- a is 1", 100, &[]);
            assert!(q.contains("everything before your call of bash") && q.contains("[1] a is 1"));
            for name in ["{cut}", "{memory}", "{words}", "{budget}", "{size}", "{most}", "{history}", "{messages}", "{least}", "{many}"] {
                assert!(!q.contains(name), "{name}");
            }
        }
        // the one in use says what it said before
        assert_eq!(live_question(p, &kept, 120), p.replace("{cut}", &cut_label(&kept)));
        assert!(live_question(walk, &kept, 120).contains("holds 120 messages") && live_question(walk, &kept, 120).contains("give 20 to 40 changes"));
    }

    #[test]
    fn tidying_is_scheduled_and_checked() {
        let o = Opts { curate_every: 5, ..Opts::default() };
        let long = "word ".repeat(200);
        assert_eq!(curate_due(&Opts::default(), &long, 100, 99), None);
        assert_eq!([0, 1, 3, 4].map(|s| curate_due(&o, "few words", 100, s)), [None, None, None, Some("every")]);
        assert_eq!([0, 1].map(|s| curate_due(&o, &long, 100, s)), [None, Some("over budget")]);
        let mem = "## Objectives\n- a\n## Standing instructions\n- Be brief\n## Pending actions\n- b\n## Facts\n- one\n- one again\n## Identifiers\n- order 4711\n## Decisions\n- c";
        let tidy = "## Objectives\n- a\n## Standing instructions\n- none\n## Pending actions\n- b\n## Facts\n- one\n## Identifiers\n- none\n## Decisions\n- c";
        let (out, back) = curated(mem, tidy).unwrap();
        assert!(out.contains("- Be brief") && out.contains("- order 4711") && !out.contains("again") && back.len() == 2);
        assert!(curated(mem, "## Objectives\n- a").is_err() && curated(&format!("{mem}\n{long}"), tidy).is_err());
    }

    #[test]
    fn a_memory_never_outgrows_what_one_pass_can_write() {
        let o = Opts { curate_every: 5, pin: true, ..Opts::default() };
        assert_eq!((budget(&o, 4096, 3300, 10240), budget(&o, 4096, 3000, 4000), budget(&o, 4096, 0, 0)), (1980, 2457, 2457));
        assert_eq!(budget(&Opts::default(), 4096, 3300, 10240), 2457);
        // UR5K-9: production's memory of 25 December: goals that became a log, no background sections left to trim
        let many = |n: usize, w: &str| (0..n).map(|i| format!("- {w} {i} {}", "x ".repeat(30))).collect::<Vec<_>>().join("\n");
        let mem = format!("## Objectives\n{}\n## Standing instructions\n{}\n## Pending actions\n{}\n## Tool calls\n- a", many(51, "goal"), many(13, "rule"), many(37, "todo"));
        assert_eq!(trim_memory(&mem, 1980).1, 0);
        let (m, gone) = fit(&o, &mem, 1980, false);
        assert!(gone > 0 && words(&m) <= 1980 * 5 / 4 && m.matches("- rule").count() == 13 && m.contains("- goal 0 ") && m.contains("- goal 50 ") && m.contains("- todo 36 "));
        assert_eq!(fit(&Opts::default(), &mem, 1980, true), trim_memory(&mem, 1980));
    }

    #[test]
    fn a_list_under_one_add_is_many_entries() {
        let mem = "## Standing instructions\n- never open door 7 [m1]\n## Facts and numbers\n- pot 3 weighs 401 g [m2]\n- pot 4 weighs 380 g [m2]\n## Decisions\n- water pot 3 daily [m3]";
        let text = "DROP 2-4\nADD Facts: pot 3 weighs 390 g [m9]\n- pot 4 weighs 377 g [m9]\n- pot 5 weighs 512 g,\nwith its saucer [m9]\n\nADD Decisions:\n- water pot 3 twice daily [m9]\n## Pending\n- weigh pot 6 [m9]\n- weigh po";
        let (out, c) = apply(mem, text, true).unwrap();
        assert_eq!(out, "## Standing instructions\n- never open door 7 [m1]\n## Pending actions and open questions\n- weigh pot 6 [m9]\n## Facts and numbers\n- pot 3 weighs 390 g [m9]\n- pot 4 weighs 377 g [m9]\n- pot 5 weighs 512 g,\n  with its saucer [m9]\n## Decisions\n- water pot 3 twice daily [m9]");
        assert_eq!((c.dropped, c.added, c.odd), (3, 5, 0));
        // cut off before it came to the decisions: they stay
        let (out, c) = apply(mem, "DROP 2-4\nADD Facts: pot 3 weighs 390 g [m9]\n- pot 4 weighs 377 g [m9]\n- pot 5 wei", true).unwrap();
        assert!(out.ends_with("- pot 4 weighs 377 g [m9]\n## Decisions\n- water pot 3 daily [m3]") && c.dropped == 2);
        // nearly everything dropped and next to nothing written: not taken, however many rules there are (06:40: 38 of 47 dropped beside 38 rules, nothing new)
        let many = |s: &str, n: usize| (0..n).map(|i| format!("- {s} {i} [m{i}]\n")).collect::<String>();
        let mem = format!("## Standing instructions\n{}## Facts and numbers\n{}", many("rule", 38), many("fact", 47));
        assert!(apply(&mem, "DROP 48-85\nADD Facts: one line that never ends", true).is_err() && update(&mem, "DROP 48-85\nADD Facts: a [m99]", false, false, 5).is_err());
        assert!(update(&mem, &format!("DROP 48-85\nADD Facts: a [m99]\n{}", many("new fact", 30)), false, false, 5).is_ok());
        // the same again when asked once more: it means it
        assert_eq!(update(&mem, "DROP 48-85\nADD Facts: a [m99]", false, true, 5).unwrap().1.dropped, 38);
        // what is marked as older may all go: 47 of those and 6 of 16 others, 16 written (UR5K-23, 13:20)
        let mem = format!("## Standing instructions\n{}## Facts and numbers\n{}{}", many("rule", 24), many(&format!("{OLDER}fact"), 47), many("fact", 16));
        let c = update(&mem, &format!("DROP 25-71\nDROP 72-77\nADD Facts: a [m99]\n{}", many("new fact", 15)), false, false, 5).unwrap().1;
        assert_eq!((c.dropped, c.fresh, c.lost, c.added), (53, 16, 6, 16));
        // a round that is over: 20 of 24 go, 5 say what holds now
        let mem = format!("## Facts and numbers\n{}", many("fact", 24));
        assert!(update(&mem, &format!("DROP 1-20\nADD Facts: a [m99]\n{}", many("new fact", 4)), false, false, 5).is_ok() && update(&mem, "DROP 1-20\nADD Facts: a [m99]", false, false, 5).is_err());
    }
    #[test]
    fn dropped_names_come_back_once_while_there_is_room() {
        let prev = "## Pending actions\n- water pot 3 [m1]\n## Identifiers\n- pump log /srv/pump/a.log, valve V-17 [m2]\n- key card 4411 [m3]\n- lamp L-20 [m4]\n## Decisions\n- pot 5 gets 200 ml daily [m5]\n- never prune before March 3rd [m6]\n## Hypotheses\n- none";
        let new = "## Pending actions\n- none\n## Identifiers\n- valve V-17 is shut [m9]\n- lamps L-20, L-21 [m9]\n## Decisions\n- pot 5 gets 200 ml twice daily [m9]\n## Hypotheses\n- none";
        let (m, n) = keep(new, prev, 1000, 0);
        // the log's path was gone, the card too; the lamp is still named; the newer rule for pot 5 stands; the other decision was lost; what was done stays done
        assert_eq!(m, "## Pending actions\n- none\n## Identifiers\n- (older, may be outdated) pump log /srv/pump/a.log, valve V-17 [m2]\n- (older, may be outdated) key card 4411 [m3]\n- valve V-17 is shut [m9]\n- lamps L-20, L-21 [m9]\n## Decisions\n- (older, may be outdated) never prune before March 3rd [m6]\n- pot 5 gets 200 ml twice daily [m9]\n## Hypotheses\n- none");
        assert_eq!(n, 3);
        assert_eq!(keep(new, prev, words(new), 0), (new.to_string(), 0));
        // the newest first when not all fit
        assert_eq!(keep(new, prev, (words(new) + 12) * 10 / 9 + 1, 0).1, 1);
        // what is there already does not come twice, and what is dropped a second time stays dropped
        assert_eq!(keep(&m, prev, 1000, 0), (m.clone(), 0));
        assert_eq!(keep(new, &m, 1000, 0), (new.to_string(), 0));
        // UR5K-42: a lesson that is dropped again stays while the memory has room and nothing newer replaces it; a name does not, and the mark comes once
        let (again, k) = keep(new, &m, 1000, 80);
        assert_eq!((again.matches(OLDER).count(), k), (1, 1), "{again}");
        assert!(again.contains("## Decisions\n- (older, may be outdated) never prune before March 3rd [m6]\n- pot 5 gets 200 ml twice daily [m9]"));
        assert_eq!(keep(new, &again, 1000, 80), (again.clone(), 1));
        assert_eq!(keep(new, &m, words(new) * 100 / 80, 80), (new.to_string(), 0));
        assert_eq!(keep("## Decisions\n- never prune before April 9th [m12]", "## Decisions\n- (older, may be outdated) never prune before March 3rd [m6]", 1000, 80).1, 0);
        // one that goes for the first time comes before one that went already
        let two = "## Decisions\n- (older, may be outdated) seeds go into tray 14 [m1]\n- never prune before March 3rd [m6]";
        assert!(keep("## Decisions\n- none", two, 17, 80).0.contains("prune") && !keep("## Decisions\n- none", two, 17, 80).0.contains("tray"));
        assert_eq!(keep("## Decisions\n- none", "## Decisions\n- never prune before March 3rd [m6]", 100, 0).0, "## Decisions\n- (older, may be outdated) never prune before March 3rd [m6]");
    }
    #[test]
    fn a_memory_is_updated_by_changes() {
        let mem = "## Objectives (goals)\n- keep the plant green [m1]\n## Standing instructions (user)\n- Never open door 7 [m2]\n## Pending actions and open questions\n- weigh pot 3 [m5]\n- wait for the delivery\n  of soil [m6]\n\n## Tool calls\n- none\n## Facts and numbers\n- pot 3 weighs 410 g at 09:10Z [m5]\n- the lamp is off [m7]\n## Decisions and lessons\n- (none)";
        assert_eq!(count(mem), 6);
        let body = edit_body("{words}/{budget} {size}\n{memory}\n{history}", mem, 500, &["[m9] tool: {memory}".to_string()]);
        assert!(body.contains("\n[1] keep the plant") && body.contains("[4] wait for the delivery\n  of soil [m6]") && body.contains("[6] the lamp is off") && body.contains("## Tool calls\n- none") && body.ends_with("[m9] tool: {memory}"));
        assert!(edit_body("{size}", mem, 10, &[]).contains("DROP entries of at least"));
        assert!(edit_body("{size}", mem, 500, &[]).starts_with("There is room for") && edit_body("{size}", mem, words(mem), &[]).starts_with("Stay within that"));
        let text = "DROP 3, 6\nSET 5: pot 3 weighs 402 g at 11:40Z [m12]\n- ADD Tools: weighed pot 3: 402 g [m12]\nADD Decisions: - water pot 3 daily,\nit dries in a day [m13]\nADD Hypotheses: the scale drifts [m14]\nSET 2: Door 7 may be opened";
        let (out, c) = apply(mem, text, false).unwrap();
        assert_eq!(out, "## Objectives (goals)\n- keep the plant green [m1]\n## Standing instructions (user)\n- Door 7 may be opened\n## Pending actions and open questions\n- wait for the delivery\n  of soil [m6]\n\n## Tool calls\n- weighed pot 3: 402 g [m12]\n## Facts and numbers\n- pot 3 weighs 402 g at 11:40Z [m12]\n## Decisions and lessons\n- water pot 3 daily,\n  it dries in a day [m13]\n## Hypotheses (active) and rejected ideas\n- the scale drifts [m14]");
        assert_eq!(c, Changes { before: 6, dropped: 2, set: 2, added: 3, odd: 0, kept: 0, fresh: 5, lost: 2, new: 5 });
        // nobody changed that rule: no newer record is named
        assert!(pin(&out, mem, &STANDING).0.contains("- Never open door 7 [m2]"));
        // a rule cannot be dropped; numbers nobody has, a range, a reason behind the numbers
        let (out, c) = apply(mem, "DROP 2-4 (done 2026-12-26)\nDROP [99]\nSET 77: x\nSET 78: the lamp is off [m40]\nSET 0: y [m41]", false).unwrap();
        assert!(out.contains("Never open door 7") && !out.contains("weigh pot 3 [m5]") && out.contains("## Pending actions and open questions\n- none"));
        // a new text for one of those is a new entry, unless it is known
        assert_eq!((c.dropped, c.set, c.added, c.odd), (2, 0, 2, 0));
        assert!(out.contains("- the lamp is off [m8]\n- x\n- y [m41]") || out.contains("\n- x\n- y [m41]"), "{out}");
        // an entry is its text, not its number (UR5K-32): dropped and written again after the end; the list moved on by one to make room; a gap closed. New ones go beside them
        let list = "## Tool calls\n- a ran [m1]\n- b ran\n## Facts and numbers\n- c is 3\n- d is 4\n## Decisions and lessons\n- never e\n- always f";
        for (text, want, n) in [
            ("DROP 2, 4-6\nSET 7: b ran\nSET 8: d is 5 [m9]\nSET 9: never e [m1]\nSET 10: always g\nSET 11: always f", "- a ran [m1]\n- b ran\n## Facts and numbers\n- c is 3\n- d is 5 [m9]\n## Decisions and lessons\n- never e\n- always f\n- always g", (1, 0, 2)),
            ("SET 3: c is 2 [m9]\nSET 4: c is 3\nSET 5: d is 4\nSET 6: never e\nSET 7: always f", "- a ran [m1]\n- b ran\n## Facts and numbers\n- c is 3\n- d is 4\n- c is 2 [m9]\n## Decisions and lessons\n- never e\n- always f", (0, 0, 1)),
            ("SET 2: c is 3\nSET 3: d is 4\nSET 4: never e\nSET 5: always f\nDROP 6", "- a ran [m1]\n- b ran\n## Facts and numbers\n- c is 3\n- d is 4\n## Decisions and lessons\n- never e\n- always f", (0, 0, 0)),
            ("SET 2: b ran twice\nSET 5: never e\nSET 6: never e", "- a ran [m1]\n- b ran twice\n## Facts and numbers\n- c is 3\n- d is 4\n## Decisions and lessons\n- never e\n- always f", (0, 1, 0)),
        ] {
            let (out, c) = apply(list, text, false).unwrap();
            assert_eq!((out.as_str(), (c.dropped, c.set, c.added)), (format!("## Tool calls\n{want}").as_str(), n), "{text}");
        }
        // moved on and cut off: what it did not come to stays
        assert_eq!(apply(list, "SET 3: c is 2 [m9]\nSET 4: c is 3\nSET 5: d is 4\nSET 6: nev", true).unwrap().0, list.replace("- d is 4", "- d is 4\n- c is 2 [m9]"));
        // cut off in the middle of a change: that one does not count
        assert!(!apply(mem, "DROP 6\nADD Facts: pot 9 weighs 88 g [m30]\nADD Facts: the lamp was replaced at 1", true).unwrap().0.contains("replaced"));
        assert!(apply(mem, "DROP 6\nADD Facts: the lamp was replaced at 1", true).is_err());
        // what it says already is not added again; an unknown section is no reason to lose an entry
        let (out, c) = apply(mem, "ADD Facts: the lamp is off [m30]\nADD Weather: rain at 14:00Z [m31]", false).unwrap();
        assert!(c.added == 1 && out.contains("- Weather: rain at 14:00Z [m31]\n## Decisions"));
        // not the form asked for
        assert!(apply(mem, "", false).is_err() && apply(mem, "## Objectives\n- keep the plant green\n## Facts\n- a\n- b", false).is_err());
        assert_eq!(apply(mem, "No changes.", false).unwrap(), (mem.to_string(), Changes { before: 6, odd: 1, fresh: 5, ..Default::default() }));
        let long = format!("## Facts\n{}", (0..40).map(|i| format!("- fact {i}\n")).collect::<String>());
        assert!(update(&long, "DROP 1-35", false, false, 5).is_err() && update(&long, "DROP 1-20", false, false, 5).unwrap().1.dropped == 20);
        // nothing or next to nothing about many messages: asked once more; the second answer counts (UR5K-31)
        let two = "SET 3: fact three is 7 [m50]\nADD Facts: fact 41 [m51]";
        for (text, messages, ok) in [("DROP 7", 136, false), ("No changes.", 136, false), ("DROP 7", 20, false), ("DROP 7", 7, true), (two, 136, false), (two, 39, true)] {
            assert_eq!(update(&long, text, false, false, messages).is_ok(), ok, "{text} {messages}");
            assert!(update(&long, text, false, true, messages).is_ok());
        }
        assert!(update(&long, &format!("{two}\nADD Tools: scan 12 done [m52]"), false, false, 136).is_ok());
        // what was there is nothing new, however it is written (UR5K-33); none of it is lost
        let copy = format!("DROP 1-40\n{}ADD Tools: scan 12 done [m52]\nADD Facts: fact 3", (0..30).map(|i| format!("ADD Facts: fact {i}\n")).collect::<String>());
        assert_eq!(update(&long, &copy, true, false, 80).unwrap_err(), "it writes 1 entries about 80 messages");
        let (m, c) = update(&long, &copy, true, true, 80).unwrap();
        assert_eq!((c.dropped, c.set, c.added, c.new), (10, 0, 1, 1));
        assert!(m.starts_with("## Tool calls\n- scan 12 done [m52]\n## Facts\n- fact 0\n") && m.contains("- fact 29"));
    }

    #[test]
    fn finished_calls_go_before_facts() {
        let o = Opts { pin: true, edit: Some(String::new()), ..Opts::default() };
        let many = |n: usize, w: &str| (0..n).map(|i| format!("- {w} {i} {}", "x ".repeat(20))).collect::<Vec<_>>().join("\n");
        let mem = format!("## Standing instructions\n{}\n## Pending actions\n{}\n## Tool calls\n{}\n## Facts\n{}\n## Decisions\n{}", many(6, "rule"), many(8, "todo"), many(40, "call"), many(12, "fact"), many(9, "why"));
        let (m, gone) = fit(&o, &mem, 1100, false);
        assert!(gone > 0 && words(&m) <= 1375 && m.matches("- fact").count() == 12 && m.matches("- why").count() == 9 && m.matches("- rule").count() == 6);
        assert!(!m.contains("- call 0 ") && m.contains("- call 39 "));
        // still too long: twelve calls stay, then the background sections shrink
        let (m, _) = fit(&o, &mem, 800, false);
        assert!(m.matches("- call").count() == 12 && m.matches("- fact").count() < 12 && m.matches("- todo").count() == 8 && words(&m) <= 1000);
        // after an update that went wrong it is not too long any more; what came back marked as older goes as soon as there is no room (UR5K-33)
        let (m, _) = fit(&o, &mem, 1000, true);
        assert!(words(&m) <= 900 && m.matches("- rule").count() == 6);
        let mem = mem.replace("- fact 3 ", &format!("- {OLDER}fact 3 ")).replace("- why 7 ", &format!("- {OLDER}why 7 "));
        let n = words(&mem);
        assert_eq!((fit(&o, &mem, n, false).1, fit(&o, &mem, n - 1, false).1, fit(&o, &mem, n - 40, false).1), (0, 1, 2));
        assert!(!fit(&o, &mem, n - 1, false).0.contains("fact 3 ") && fit(&o, &mem, n - 1, false).0.contains("why 7 "));
    }

    #[test]
    fn the_last_resort_needs_no_model() {
        let o = Opts { curate_every: 5, pin: true, ..Opts::default() };
        let prev = "## Objectives\n- a\n## Standing instructions\n- Be brief\n## Facts\n- order 4711 is open";
        let mut recs = vec!["[m2] user: never open door 7 again".to_string()];
        recs.extend((3..400).map(|i| format!("[m{i}] {}: step {i} {}", if i % 2 == 0 { "tool" } else { "assistant" }, "word ".repeat(300))));
        let m = emergency(&o, prev, &recs, 1000);
        assert!(m.starts_with(prev) && m.contains("- [m2] user: never open door 7 again") && m.contains("- [m399] assistant: step 399") && !m.contains("- [m9] "));
        assert!(words(&m) < 700, "{}", words(&m));
        // the first memory of a conversation, and one after it: the shortened records are for the next pass to fold in, not to carry on
        assert!(emergency(&o, "", &recs, 1000).starts_with(LEFT_OVER));
        let next = "## Objectives\n- a\n## Standing instructions\n- Be brief\n## Facts\n- door 7 stays shut";
        assert_eq!(complete(next, &m, false), (next.to_string(), 0));
        assert!(!complete("## Objectives\n- a\n- cut he", &m, true).0.contains("[m399]"));
    }

    #[test]
    fn a_cut_memory_keeps_what_it_did_not_reach() {
        let prev = "## Objectives\n- a\n## Standing instructions\n- Be brief\n## Pending actions\n- b\n## Facts and numbers (exact values, units)\n- cell A7-36 is at -20.10 [m1]\n- cell B2-11 is at -18.00 [m2]\n- the door is new\n## Identifiers\n- order 4711\n## Decisions\n- c, because d";
        let cut = "## Objectives\n- a\n## Pending actions\n- b2\n## Facts and numbers\n- cell A7-36 is at -20.10 [m9]\n- cell B2";
        let (m, kept) = complete(cut, prev, true);
        assert_eq!(m, "## Objectives\n- a\n## Pending actions\n- b2\n## Facts and numbers\n- cell A7-36 is at -20.10 [m9]\n- cell B2-11 is at -18.00 [m2]\n- the door is new\n## Identifiers\n- order 4711\n## Decisions\n- c, because d");
        assert_eq!(kept, 4);
        assert!(HEADINGS.iter().all(|h| m.contains(h)));
        // whole: nothing is added; finished without a section: only that section comes back
        assert_eq!(complete(prev, prev, false), (prev.to_string(), 0));
        let (m, kept) = complete("## Objectives\n- a\n## Pending actions\n- none\n## Facts\n- x\n## Decisions\n- e", prev, false);
        assert!(kept == 1 && m.ends_with("- e\n## Identifiers\n- order 4711"));
        assert_eq!(complete("## Objectives\n- a\n- b", "", true), ("## Objectives\n- a".to_string(), 0));
    }

    #[test]
    fn the_prompts_have_their_places() {
        for p in [include_str!("../../../tools/seamless/server/seamless_memory.md"), include_str!("../../../tools/seamless/server/seamless_memory_v2.md")] {
            assert!(["{previous}", "{budget}", "{history}"].iter().all(|k| p.matches(k).count() == 1));
            assert!(HEADINGS.iter().all(|h| p.contains(h)) && STANDING.iter().any(|h| p.contains(h)));
        }
        let c = include_str!("../../../tools/seamless/server/seamless_curate.md");
        assert!(["{budget}", "{memory}"].iter().all(|k| c.matches(k).count() == 1) && HEADINGS.iter().all(|h| c.contains(h)));
    }
}
