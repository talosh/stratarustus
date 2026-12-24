//! UR5K-8: what a compaction asks for and what it does with the answer, as plain functions (the job around them is `jobs.rs`; `strata-api --memory-step` runs
//! them for `bench/serve/memory_chain.py`). Everything here is off unless its setting is given, and the prompts and memories are then today's:
//! `STRATA_SEAMLESS_MASK` (characters) leaves long old tool results out of the summary prompt, `STRATA_SEAMLESS_PIN=1` puts standing instructions a memory
//! lost or reworded back, `STRATA_SEAMLESS_CURATE_EVERY=N` tidies the memory by itself every Nth compaction, and when it is over its budget.
use crate::jobs::{env_flag, env_usize, role, text_of, trim_memory};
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
}

impl Opts {
    pub fn from_env() -> Opts {
        let prompt = std::env::var_os("STRATA_SEAMLESS_CURATE_PROMPT_FILE").and_then(|f| std::fs::read_to_string(f).ok());
        Opts {
            mask: env_usize("STRATA_SEAMLESS_MASK", 0),
            mask_keep: env_usize("STRATA_SEAMLESS_MASK_KEEP", 3),
            pin: env_flag("STRATA_SEAMLESS_PIN"),
            curate_every: env_usize("STRATA_SEAMLESS_CURATE_EVERY", 0),
            curate_prompt: prompt.unwrap_or_else(|| include_str!("../../../tools/seamless/server/seamless_curate.md").to_string()),
        }
    }

    /// The length up to which the previous memory goes into the prompt whole: with a tidying pass of its own, `trim_memory` is only the last resort.
    pub fn trim_at(&self, budget: usize) -> usize {
        if self.curate_every > 0 { budget * 3 / 2 } else { budget }
    }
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
            let n = text.chars().count();
            if o.mask > 0 && role(m) == "tool" && i < recent && n > o.mask && !failed(&text) {
                let (name, args) = m.get("tool_call_id").and_then(Value::as_str).and_then(|id| calls.get(id)).unwrap_or(&last);
                text = format!("(result of {name} {}: {n} characters, left out here; it starts: {})", cut(args, 200), cut(&text, 240));
                gone += 1;
            }
            format!("[m{}] {}: {text}", first + i, role(m))
        })
        .collect();
    (out, gone)
}

pub fn merge_body(prompt: &str, previous: &str, budget: usize, trim_at: usize, recs: &[String]) -> String {
    let prev = if previous.is_empty() {
        String::new()
    } else {
        format!("\nThe previous working memory (update it; keep what still holds):\n<previous>\n{}\n</previous>\n", trim_memory(previous, trim_at).0)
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

/// An entry without its dash, its [m..] citations and extra spaces; and the citations.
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
    let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
    (flat.trim_end_matches(['.', ' ']).to_string(), ids)
}

fn withdrawn(entry: &str) -> bool {
    entry.trim_start_matches(['-', ' ', '*']).starts_with("WITHDRAWN")
}

/// Entries of `previous`'s sections `heads` that `memory` lost come back at the section's end, those it reworded get their old words again. An entry stands as
/// changed when the new one cites a record the old one did not, and as gone when it is marked `- WITHDRAWN`; such a line is dropped by the next pass.
pub fn pin(memory: &str, previous: &str, heads: &[&str]) -> (String, Vec<String>) {
    let mut now = entries(memory, heads);
    let mut back = vec![];
    for (inside, is_entry, old) in entries(previous, heads) {
        let (text, ids) = bare(&old);
        if !inside || !is_entry || text.is_empty() || matches!(text.to_lowercase().as_str(), "none" | "(none)") {
            continue;
        }
        if withdrawn(&old) {
            now.retain(|e| !(e.0 && e.1 && bare(&e.2).0 == text));
            continue;
        }
        if now.iter().any(|e| e.0 && e.1 && bare(&e.2).0.contains(&text)) {
            continue;
        }
        let set = |t: &str| t.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(String::from).collect::<HashSet<_>>();
        let a = set(&text);
        let near = (0..now.len())
            .filter(|&i| now[i].0 && now[i].1)
            .map(|i| {
                let b = set(&bare(&now[i].2).0);
                (a.intersection(&b).count() as f64 / a.union(&b).count().max(1) as f64, i)
            })
            .max_by(|x, y| x.0.total_cmp(&y.0))
            .filter(|n| n.0 >= 0.5);
        match near {
            Some((_, i)) if withdrawn(&now[i].2) || bare(&now[i].2).1.difference(&ids).next().is_some() => continue,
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

/// `strata-api --memory-step`: one JSON object a line in, one out. {"op": "merge", "messages", "first", "previous", "budget"} -> body;
/// {"op": "merged", "memory", "previous", "budget", "since"} -> memory, due; {"op": "curate", "memory", "budget"} -> body; {"op": "curated", "memory", "tidy"}.
pub fn step(line: &str) -> Result<Value, String> {
    let v: Value = serde_json::from_str(line).map_err(|e| e.to_string())?;
    let s = |k: &str| v[k].as_str().unwrap_or("");
    let n = |k: &str| v[k].as_u64().unwrap_or(0) as usize;
    let o = Opts::from_env();
    Ok(match s("op") {
        "merge" => {
            let (recs, masked) = records(v["messages"].as_array().ok_or("messages")?, n("first"), &o);
            let at = o.trim_at(n("budget"));
            json!({"body": merge_body(&crate::seamless::memory_prompt(), s("previous"), n("budget"), at, &recs), "masked": masked, "trimmed": trim_memory(s("previous"), at).1})
        }
        "merged" => {
            let mem = crate::jobs::clean_summary(s("memory"));
            let (mem, back) = if o.pin { pin(&mem, s("previous"), &STANDING) } else { (mem, vec![]) };
            json!({"due": curate_due(&o, &mem, n("budget"), n("since")), "points_back": crate::jobs::points_back(&mem, s("previous")), "memory": mem, "restored": back})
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
    fn tidying_is_scheduled_and_checked() {
        let o = Opts { curate_every: 5, ..Opts::default() };
        let long = "word ".repeat(200);
        assert_eq!(curate_due(&Opts::default(), &long, 100, 99), None);
        assert_eq!([0, 1, 3, 4].map(|s| curate_due(&o, "few words", 100, s)), [None, None, None, Some("every")]);
        assert_eq!([0, 1].map(|s| curate_due(&o, &long, 100, s)), [None, Some("over budget")]);
        assert_eq!((Opts::default().trim_at(100), o.trim_at(100)), (100, 150));
        let mem = "## Objectives\n- a\n## Standing instructions\n- Be brief\n## Pending actions\n- b\n## Facts\n- one\n- one again\n## Identifiers\n- order 4711\n## Decisions\n- c";
        let tidy = "## Objectives\n- a\n## Standing instructions\n- none\n## Pending actions\n- b\n## Facts\n- one\n## Identifiers\n- none\n## Decisions\n- c";
        let (out, back) = curated(mem, tidy).unwrap();
        assert!(out.contains("- Be brief") && out.contains("- order 4711") && !out.contains("again") && back.len() == 2);
        assert!(curated(mem, "## Objectives\n- a").is_err() && curated(&format!("{mem}\n{long}"), tidy).is_err());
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
