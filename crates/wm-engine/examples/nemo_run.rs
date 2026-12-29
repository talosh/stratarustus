//! NemoChonk on two cards: checks each block against the CPU reference (`--check N`: the first N tokens of the first prompt), then answers every prompt greedily,
//! once per card size (`--cards 24576,16384`, MiB; the model is loaded once), and prints speed, share of experts in VRAM and the reply's tokens.
//! nemo_run [--devs 0,1] [--check N] [--gen N] [--ctx N] [--cards MIB,..] [--rounds N] [--drafts N,..] [--uses FILE] --ids 1,2,3 [--ids ..] SHARD.gguf... [DRAFTER.gguf]
//! `--tier HL:GAIN:SPARE[:FIRST[:GATE]]` (repeatable): the same with each of these settings of the expert tier.
//! `--chunk N`: prompts are read N tokens at a time (all but the last token) when they have more than 256, not in windows; `--agree N`: the first N tokens of the first prompt read both ways, and what follows compared.
//! `--read N,..` (each time with the experts as after loading): only reads every prompt in chunks of each size, `--rounds` times, prompt after prompt, on cards of `--cards` (first value).
//! `--turn N,..`: with `--read`, prompts of these lengths from the first text, and the 128 tokens that follow there as the reply: milliseconds until each part is there.
//! `--steps ADD:REPLY,..`: a session behind the first text's first `--turn` tokens (16,384): each step takes the text's next REPLY tokens as a reply, in windows with drafts
//! and copies, and then reads the next ADD ones, as a tool's result.
//! `--sweep 'A=1 B=2,A=3'`: with `--read` or `--after`, every round once under each of these environments.
//! `--trace FILE`: the routing of every window of the replies, as lines "kept rows expert ..".
//! `--check` feeds windows with wrong tokens behind the right ones and drops those. `--drafts`: answers once with each number of drafted tokens a window.
//! `--uses`: expert use of earlier runs, read at the start (which experts go into VRAM) and written at the end.
use std::time::Instant;
use wm_core::{gguf::GgufFile, oracle::argmax};
use wm_engine::{copy::Copier, nemo::{Ask, Nemo, COPY_ROWS, COST, WIN}, sample};
use wm_ref::nemo as rf;

fn rel(a: &[f32], b: &[f32]) -> f64 {
    let (d, n) = a.iter().zip(b).fold((0f64, 0f64), |(d, n), (&x, &y)| (d + (x as f64 - y as f64).powi(2), n + (y as f64).powi(2)));
    (d / n).sqrt()
}
/// Row numbers for windows with copies: WM_COPY_ROWS=4,8,16
fn copy_sizes() -> Vec<usize> {
    std::env::var("WM_COPY_ROWS").map_or(COPY_ROWS.to_vec(), |v| v.split(',').map(|v| v.parse().unwrap()).collect())
}
/// The text so far, and where every run of `least` tokens last ended.
struct Seen {
    least: usize,
    text: Vec<u32>,
    ends: std::collections::HashMap<Vec<u32>, usize>,
}
impl Seen {
    fn new(least: usize, text: &[u32]) -> Seen {
        let mut s = Seen { least, text: vec![], ends: Default::default() };
        // the reply's first token comes separately
        text.iter().for_each(|&t| s.push(t));
        s
    }
    /// The run that ends here is entered only with the next token, so that `next` finds an earlier one.
    fn push(&mut self, t: u32) {
        let n = self.text.len();
        if self.least > 0 && n >= self.least {
            self.ends.insert(self.text[n - self.least..].to_vec(), n);
        }
        self.text.push(t);
    }
    fn next(&self, most: usize) -> Vec<u32> {
        let n = self.text.len();
        if self.least == 0 || n < self.least {
            return vec![];
        }
        self.ends.get(&self.text[n - self.least..]).map_or(vec![], |&e| self.text[e..n.min(e + most)].to_vec())
    }
}
fn main() -> Result<(), String> {
    let (mut prompts, mut devs, mut check, mut gen, mut ctx, mut files) = (vec![], [0, 1], 0usize, 32usize, 32768usize, vec![]);
    let (mut tiers, mut trace, mut traced): (Vec<Vec<f64>>, _, _) = (vec![], None, String::new());
    let (mut chunk, mut agree, mut read, mut same) = (0usize, 0usize, vec![], 0usize);
    let mut sweep = vec![String::new()];
    let mut copy = vec![(0usize, 0usize)];
    let (mut after, mut rows, mut turn) = (vec![], vec![0u32], vec![]);
    let mut steps: Vec<(usize, usize)> = vec![];
    let (mut cards, mut rounds, mut uses, mut drafts) = (vec![], 1, None, vec![0]);
    let mut a = std::env::args().skip(1);
    while let Some(x) = a.next() {
        let list = |v: Option<String>| -> Result<Vec<u32>, String> { v.ok_or(x.clone())?.split(',').map(|v| v.trim().parse::<u32>().map_err(|e| format!("{x}: {e}"))).collect() };
        match x.as_str() {
            "--check" | "--gen" | "--ctx" | "--rounds" | "--chunk" | "--agree" | "--same" => *(match x.as_str() { "--same" => &mut same, "--check" => &mut check, "--gen" => &mut gen, "--ctx" => &mut ctx, "--chunk" => &mut chunk, "--agree" => &mut agree, _ => &mut rounds }) = list(a.next())?[0] as usize,
            // the tokens, or @file: an argument holds 128 KB
            "--ids" => prompts.push(list(a.next().map(|v| v.strip_prefix('@').map_or(v.clone(), |f| std::fs::read_to_string(f).unwrap().trim().to_string())))?),
            "--devs" => { let v = list(a.next())?; devs = [v[0] as i32, v[1] as i32] }
            "--cards" => cards = list(a.next())?,
            "--drafts" => drafts = list(a.next())?,
            "--sweep" => sweep = a.next().ok_or("--sweep SETTINGS")?.split(',').map(String::from).collect(),
            "--read" => read = list(a.next())?,
            "--turn" => turn = list(a.next())?,
            "--steps" => steps = a.next().ok_or("--steps: 256:96,..")?.split(',').filter_map(|v| v.split_once(':')).filter_map(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?))).collect(),
            "--tier" => tiers.push(a.next().ok_or("--tier")?.split(':').map(|v| v.parse().map_err(|e| format!("--tier: {e}"))).collect::<Result<_, _>>()?),
            "--trace" => trace = a.next(),
            "--uses" => uses = a.next(),
            // N,..: prompt i is a text whose first N tokens are read; the rest goes through windows of each of `--rows`: r rows of the text; 0: one with `--drafts`; 1: that or the copier's
            "--after" => after = list(a.next())?,
            "--rows" => rows = list(a.next())?,
            // N:R,..: up to R - 1 tokens copied from what followed the last N tokens where they stood before; 0:0: none
            "--copy" => copy = a.next().ok_or("--copy N:R")?.split(',').filter_map(|v| v.split_once(':')).map(|(n, r)| (n.parse().unwrap(), r.parse().unwrap())).collect(),
            _ => files.push(GgufFile::open(&x).map_err(|e| e.to_string())?),
        }
    }
    let t = Instant::now();
    let known: Vec<f32> = uses.as_ref().and_then(|p| std::fs::read(p).ok()).map_or(vec![], |b| b.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect());
    let mut en = Nemo::load(&files, devs, ctx, &known)?;
    println!("{}; loaded in {:.1} s", en.describe(), t.elapsed().as_secs_f64());
    if check > 0 {
        let cpu = rf::Nemo::load(&files)?;
        let ids = &prompts[0][..check.min(prompts[0].len())];
        let mut cs = cpu.new_state();
        let want: Vec<_> = ids.iter().map(|&id| { let mut t = rf::Taps::default(); (cpu.forward(&mut cs, id, true, Some(&mut t)), t) }).collect();
        // WM_CHECK=WIN:FIRST,..: windows of up to WIN rows, of which 1 + FIRST, 2 + FIRST, .. are right (modulo WIN) and the rest wrong
        let ways = std::env::var("WM_CHECK").unwrap_or(format!("{WIN}:0"));
        for (win, first) in ways.split(',').map(|v| { let (a, b) = v.split_once(':').unwrap(); (a.parse::<usize>().unwrap(), b.parse::<usize>().unwrap()) }) {
            let mut st = en.new_state(ctx)?;
            let (mut worst, mut all, mut right, mut nll) = (vec![0f64; 40], vec![], 0, [0f64; 3]);
            // how unlikely the text's next token is
            let off = |x: &[f32], next: usize| { let m = x.iter().fold(f32::MIN, |m, &v| m.max(v)); x.iter().map(|&v| (v - m).exp() as f64).sum::<f64>().ln() - (x[next] - m) as f64 };
            st.taps = Some(vec![]);
            let (mut i, mut n) = (0, first);
            while i < ids.len() {
                n = (n % win + 1).min(ids.len() - i);
                let toks: Vec<u32> = ids[i..i + n].iter().copied().chain((n..win).map(|j| 1000 + j as u32)).collect();
                let w = en.window(&mut st, &toks, Ask { best: true, logits: true, top: 64, ..Ask::default() })?;
                for (r, (want, taps)) in want[i..i + n].iter().enumerate() {
                    let got = st.taps.as_ref().unwrap();
                    let part = |v: &[f32]| v[r * 3 * rf::DIM..(r + 1) * 3 * rf::DIM].to_vec();
                    let same = got.iter().all(|g| part(&g[0]) == part(&g[1]));
                    let e: Vec<f64> = got.iter().zip(&taps.streams).map(|(g, w)| rel(&part(&g[0]), w)).collect();
                    worst.iter_mut().zip(&e).for_each(|(w, r)| *w = w.max(*r));
                    let logits = &w.logits[r * rf::VOCAB..][..rf::VOCAB];
                    let mut order: Vec<usize> = (0..rf::VOCAB).collect();
                    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
                    if w.top[r].iter().zip(&order).any(|(t, &o)| t.1 as usize != o || t.0 != logits[o]) {
                        return Err(format!("token {}: the most likely tokens are not those of the logits", i + r));
                    }
                    all.push(rel(logits, want));
                    right += (argmax(logits) == argmax(want)) as usize;
                    if let Some(&next) = ids.get(i + r + 1) {
                        let v = [off(logits, next as usize), off(want, next as usize)];
                        (nll[0], nll[1], nll[2]) = (nll[0] + v[0], nll[1] + v[1], nll[2] + 1.0);
                        if std::env::var("WM_NLL").is_ok() { println!("nll {} {next} {:.3} {:.3}", i + r + 1, v[0], v[1]) }
                    }
                    println!("{win}:{first} token {:2} (row {r} of {n} kept): block 0 {:.1e}, 1 {:.1e}, 5 {:.1e}, 20 {:.1e}, 39 {:.1e}; logits {:.1e}, top {} = {} / {}; cards {}", i + r, e[0], e[1], e[5], e[20], e[39], rel(logits, want), argmax(logits), w.best[r], argmax(want), if same { "equal" } else { "DIFFER" });
                }
                st.keep(n);
                i += n;
            }
            println!("{win}:{first} worst per block: {}", worst.iter().map(|v| format!("{v:.1e}")).collect::<Vec<_>>().join(" "));
            let mean = (all.iter().map(|v: &f64| v.ln()).sum::<f64>() / all.len() as f64).exp();
            all.sort_by(f64::total_cmp);
            println!("{win}:{first} perplexity {:.3}, the reference's {:.3}", (nll[0] / nll[2]).exp(), (nll[1] / nll[2]).exp());
            println!("{win}:{first} {right} of {} tokens as the reference; logits off by {mean:.2e} (geometric mean), {:.2e} (median), {:.2e} (nine in ten)", all.len(), all[all.len() / 2], all[all.len() * 9 / 10]);
        }
    }
    // --same N: the first text's windows N times more. With the experts staying where they are (WM_NEMO_GAIN=1e9) and each thread at its own work (WM_NEMO_STEAL=0) every result must have the first round's bits, however the cards and the
    // CPU are timed: what does not has read something too early or too late. (A round before that lets the drafter learn the text's tokens.)
    // Without those settings only the distances say something: rounding keeps them small, a window that went wrong stands out.
    if same > 0 {
        let ids = &prompts[0];
        let mut st = en.new_state(ctx)?;
        let (mut first, mut bad, mut all) = (vec![], 0, 0);
        let (mut tops, mut far): (std::collections::HashMap<usize, std::collections::HashMap<u32, f32>>, Vec<(f32, usize, usize)>) = Default::default();
        for round in 0..=same + 1 {
            en.reset(&mut st)?;
            let (mut i, mut n, mut off) = (0, 0, None);
            while i + 1 < ids.len() {
                use std::hash::{Hash, Hasher};
                let given = if i < 64 { &ids[i..ids.len().min(i + WIN)] } else { &ids[i..i + 1] };
                let w = en.window(&mut st, given, Ask { drafts: if i < 64 { 0 } else { n % 7 }, best: true, top: 64, ..Ask::default() })?;
                let mut h = std::hash::DefaultHasher::new();
                (&w.tokens, &w.best).hash(&mut h);
                w.top.iter().flatten().for_each(|t| (t.0.to_bits(), t.1).hash(&mut h));
                if round == 1 {
                    first.push(h.finish());
                } else if round > 1 && first.get(n) != Some(&h.finish()) && off.is_none() {
                    off = Some((n, w.tokens.len(), i));
                }
                let right = given.len() + w.tokens[given.len()..].iter().zip(&ids[i + given.len()..]).take_while(|(a, b)| a == b).count();
                for (r, top) in w.top[..right].iter().enumerate() {
                    if round == 1 {
                        tops.insert(i + r, top.iter().map(|t| (t.1, t.0)).collect());
                    } else if round > 1 {
                        let t = &tops[&(i + r)];
                        let (mut d, mut q) = (0f32, 0f32);
                        top.iter().filter_map(|v| t.get(&v.1).map(|o| (v.0, o))).for_each(|(v, o)| (d, q) = (d + (v - o) * (v - o), q + o * o));
                        far.push(((d / q).sqrt(), round - 1, i + r));
                    }
                }
                st.keep(right);
                (i, n) = (i + right, n + 1);
            }
            all += n;
            if let Some((n, rows, i)) = off {
                bad += 1;
                println!("round {}: other bits from window {n} on ({rows} rows, position {i})", round - 1);
            }
        }
        println!("{bad} of {same} rounds of {} windows have other bits than the first ({all} windows)", first.len());
        far.sort_by(|a, b| a.0.total_cmp(&b.0));
        let at = |q: f64| far[((far.len() - 1) as f64 * q) as usize].0;
        println!("likely tokens' logits off by {:.1e} (median), {:.1e} (nine in ten), {:.1e} (99 in 100), {:.1e} (999 in 1000)", at(0.5), at(0.9), at(0.99), at(0.999));
        println!("the farthest: {}", far.iter().rev().take(12).map(|(d, r, i)| format!("{d:.1e} (round {r}, position {i})")).collect::<Vec<_>>().join(", "));
    }
    if agree > 0 {
        let ids = &prompts[0][..agree.min(prompts[0].len())];
        let (body, last) = ids.split_at(ids.len() - 1);
        let run = |how: usize, gen: usize| -> Result<(Vec<Vec<f32>>, Vec<u32>, Vec<u32>), String> {
            let mut st = en.new_state(ctx)?;
            let t = Instant::now();
            if how == 0 {
                for w in body.chunks(WIN) {
                    en.window(&mut st, w, Ask::default())?;
                    st.keep(w.len());
                }
            } else if how == 1 {
                // chunks that are given up half way: the first one, one behind a chunk, one behind a window
                let (a, b) = (body.len() / 3, body.len() / 3 + 5);
                let stop = |st: &mut _, part: &[u32]| -> Result<(), String> {
                    let mut heard = vec![];
                    let got = en.read_until(st, part, part.len(), Some(&mut |k| { heard.push(k); k < part.len() / 2 }))?.0;
                    println!("given up at {heard:?} of {}, {got} read", part.len());
                    if got == 0 { Ok(()) } else { Err("it was not given up".into()) }
                };
                stop(&mut st, body)?;
                en.read(&mut st, &body[..a], a)?;
                stop(&mut st, &body[a..])?;
                en.window(&mut st, &body[a..b], Ask::default())?;
                st.keep(b - a);
                stop(&mut st, &body[b..])?;
                en.read(&mut st, &body[b..], body.len())?;
            } else {
                en.read(&mut st, body, how)?;
            }
            println!("{} tokens {}: {:.2} s", body.len(), if how == 0 { "in windows".into() } else { format!("in chunks of {how}") }, t.elapsed().as_secs_f64());
            let (mut next, mut out, mut logits, mut drafts) = (last[0], vec![], vec![], vec![]);
            for _ in 0..gen {
                // the drafts show the state of the drafter's cache
                let w = en.window(&mut st, &[next], Ask { drafts: 1, best: true, logits: true, ..Ask::default() })?;
                logits.push(w.logits[..rf::VOCAB].to_vec());
                drafts.push(w.tokens.get(1).copied().unwrap_or(0));   // 0: none seemed likely enough
                next = w.best[0];
                out.push(next);
                st.keep(1);
            }
            Ok((logits, out, drafts))
        };
        let (a, a2) = (run(0, 12)?, run(0, 12)?);
        for how in [a2, run(chunk.max(256), 12)?, run(chunk.max(256) / 2 + 32, 12)?, run(1, 12)?] {
            let e: Vec<String> = a.0.iter().zip(&how.0).zip(a.1.iter().zip(&how.1)).take_while(|(_, _)| true).map(|((x, y), (p, q))| format!("{:.1e}{}", rel(y, x), if p == q { "" } else { "*" })).collect();
            println!("against the first windows: logits {} (*: another token); tokens {:?} / {:?}; drafts {:?} / {:?}", e.join(" "), a.1, how.1, a.2, how.2);
            // up to the first other token both have read the same text: how far apart are the two tokens there, against how far all logits moved?
            if let Some(i) = (0..a.1.len()).find(|&i| a.1[i] != how.1[i]) {
                let (x, y, p, q) = (&a.0[i], &how.0[i], a.1[i] as usize, how.1[i] as usize);
                let moved = (x.iter().zip(y).map(|(x, y)| ((x - y) as f64).powi(2)).sum::<f64>() / x.len() as f64).sqrt();
                println!("  first other token at {i}: {p} ahead of {q} by {:.3} there, by {:.3} here; logits moved by {moved:.3} (rms)", x[p] - x[q], y[p] - y[q]);
            }
        }
    }
    if !steps.is_empty() {
        for (r, set) in (0..rounds).flat_map(|r| sweep.iter().map(move |s| (r, s))) {
            set.split_whitespace().filter_map(|v| v.split_once('=')).for_each(|(k, v)| std::env::set_var(k, v));
            en.restart(&known)?;
            let (ids, mut st) = (&prompts[0], en.new_state(ctx)?);
            let mut at = turn.first().map_or(16384, |&n| n as usize);
            en.read(&mut st, &ids[..at], 32768)?;
            let mut copier = Copier::new(&ids[..=at], COST);
            let (mut all, mut line) = ([0.0; 2], vec![]);
            for (i, &(add, reply)) in steps.iter().enumerate() {
                if i == 1 && std::env::var("WM_PROFILE").is_ok() {
                    wm_cuda::profiler(true);
                }
                let (t, from, mut wins) = (Instant::now(), at, 0);
                st.time = [0.0; 6];
                // WM_ROWS=OWN:OTHERS: what more rows cost a window: so many of the text and behind them so many of the second one, which are dropped
                if let Some((own, others)) = std::env::var("WM_ROWS").ok().and_then(|v| v.split_once(':').and_then(|(a, b)| Some((a.parse::<usize>().ok()?, b.parse::<usize>().ok()?)))) {
                    let other = &prompts[prompts.len() - 1];
                    while at < from + reply {
                        let from = at % (other.len() - others);
                        en.window(&mut st, &[&ids[at..at + own], &other[from..from + others]].concat(), Ask { best: true, ..Ask::default() })?;
                        st.keep(own);
                        copier.push(&ids[at + 1..][..own]);
                        (at, wins) = (at + own, wins + 1);
                    }
                }
                while at < from + reply {
                    let copied = copier.next(&copy_sizes());
                    let w = en.window(&mut st, &[&ids[at..at + 1], &copied].concat(), Ask { drafts: if copied.is_empty() { drafts[0] as usize } else { 0 }, best: true, ..Ask::default() })?;
                    let keep = 1 + (1..w.rows).take_while(|&i| w.tokens[i] == ids[at + i]).count();
                    st.keep(keep);
                    copier.learn(keep - 1);
                    copier.push(&ids[at + 1..][..keep]);
                    (at, wins) = (at + keep, wins + 1);
                }
                let a = t.elapsed().as_secs_f64() * 1e3;
                let made = st.time[5] * 1e3;
                // as a server feeds it: in windows or in chunks (`WM_NEMO_SHORT`)
                en.feed(&mut st, &ids[at..at + add], &mut |_| true)?;
                copier.push(&ids[at + 1..][..add]);
                let b = t.elapsed().as_secs_f64() * 1e3 - a;
                line.push(format!("{add}:{b:.0}:{:.1}", a / wins as f64));
                println!("  step {i}: {} tokens in {wins} windows of {:.2} ms, {made:.0} ms of it capturing; {add} read in {b:.0} ms", at - from, a / wins as f64);
                (at, all) = (at + add, [all[0] + a, all[1] + b]);
            }
            if std::env::var("WM_PROFILE").is_ok() {
                wm_cuda::profiler(false);
            }
            println!("round {r} session [{set}] replies {:.0} ms, additions {:.0} ms: {}", all[0], all[1], line.join(" "));
        }
        return Ok(());
    }
    if !turn.is_empty() {
        const MARKS: [usize; 5] = [1, 8, 32, 64, 128];
        for (r, &n, &len) in (0..rounds).flat_map(|r| turn.iter().flat_map(|n| read.iter().map(move |l| (n, l))).map(move |(n, l)| (r, n, l))) {
            for set in &sweep {
                set.split_whitespace().filter_map(|v| v.split_once('=')).for_each(|(k, v)| std::env::set_var(k, v));
                en.restart(&known)?;
                let (ids, mut st) = (&prompts[0], en.new_state(ctx)?);
                let (t, mut at, mut told) = (Instant::now(), n as usize, vec![]);
                let ms = || t.elapsed().as_secs_f64() * 1e3;
                en.read(&mut st, &ids[..at], len as usize)?;
                let read = ms();
                while told.len() < MARKS.len() {
                    let w = en.window(&mut st, &ids[at..at + 1], Ask { drafts: drafts[0] as usize, best: true, ..Ask::default() })?;
                    let keep = 1 + (1..w.rows).take_while(|&i| w.tokens[i] == ids[at + i]).count();
                    st.keep(keep);
                    at += keep;
                    while told.len() < MARKS.len() && at - n as usize >= MARKS[told.len()] {
                        told.push(ms() - read);
                    }
                }
                println!("round {r} prompt of {n} in chunks of {len} [{set}]: read in {read:.0} ms, tokens {MARKS:?} of the reply after {:.0?} more, all in {:.0}", told, ms());
            }
        }
        return Ok(());
    }
    if !read.is_empty() {
        for (r, &n) in (0..rounds).flat_map(|r| read.iter().map(move |n| (r, n))) {
            for (p, ids) in prompts.iter().enumerate() {
                for set in &sweep {
                    set.split_whitespace().filter_map(|v| v.split_once('=')).for_each(|(k, v)| std::env::set_var(k, v));
                    en.restart(&known)?;
                    let mut st = en.new_state(ctx)?;
                    let t = Instant::now();
                    // WM_PARTS=N[,M..]: pieces of these many tokens, the last one's again to the end, each timed
                    if let Some(m) = std::env::var("WM_PARTS").ok().map(|v| v.split(',').filter_map(|x| x.parse::<usize>().ok()).collect::<Vec<_>>()).filter(|m| !m.is_empty()) {
                        let (mut at, mut i) = (0, 0);
                        while at < ids.len() - 1 {
                            let part = &ids[at..(at + m[i.min(m.len() - 1)]).min(ids.len() - 1)];
                            // WM_PROFILE=1: all but the first piece
                            if i == 1 && std::env::var("WM_PROFILE").is_ok() {
                                wm_cuda::profiler(true);
                            }
                            let t = Instant::now();
                            let s = en.read(&mut st, part, n as usize)?;
                            println!("  from {at}: {} tokens in {:.0} ms, {:.0} t/s; {s:.2?}", part.len(), t.elapsed().as_secs_f64() * 1e3, part.len() as f64 / t.elapsed().as_secs_f64());
                            (at, i) = (at + part.len(), i + 1);
                        }
                        if std::env::var("WM_PROFILE").is_ok() {
                            wm_cuda::profiler(false);
                        }
                        println!("round {r} prompt {p} [{set}]: {} tokens at {:.0} t/s", ids.len() - 1, (ids.len() - 1) as f64 / t.elapsed().as_secs_f64());
                        continue;
                    }
                    let s = en.read(&mut st, &ids[..ids.len() - 1], n as usize)?;
                    println!("round {r} chunks of {n} prompt {p} [{set}]: {} tokens at {:.0} t/s; {s:.2?}", ids.len() - 1, (ids.len() - 1) as f64 / t.elapsed().as_secs_f64());
                }
            }
        }
        return Ok(());
    }
    if !after.is_empty() {
        en.limit(en.slots_for(cards.first().map_or(1 << 20, |&m| m as usize))?)?;
        let runs: Vec<_> = (0..rounds).flat_map(|r| rows.iter().flat_map(|&n| sweep.iter().map(move |s| (r, n, s))).collect::<Vec<_>>()).collect();
        for (r, n, set) in runs {
            // every round's conversations are new and capture their windows anew
            set.split_whitespace().filter_map(|v| v.split_once('=')).for_each(|(k, v)| std::env::set_var(k, v));
            let mut each = vec![];
            let (mut sec, mut wins, mut toks, mut right, mut time, mut used) = (0.0, 0usize, 0usize, 0usize, [0.0f64; 6], [0usize; 3]);
            for (ids, &from) in prompts.iter().zip(&after) {
                let mut st = en.new_state(ctx)?;
                st.follow &= drafts[0] > 0;
                en.read(&mut st, &ids[..from as usize], 4096)?;
                if std::env::var("WM_YIELD").is_ok() {
                    println!("yield text");
                }
                let mut at = from as usize;
                let mut copier = (n == 1).then(|| Copier::new(&ids[..=at], COST));
                // the first windows also build their graphs and bring their experts in
                let (mut t, mut k, all) = (Instant::now(), 0, Instant::now());
                while at + WIN + 1 < ids.len() {
                    if k == 8 {
                        (t, st.time, st.used) = (Instant::now(), [0.0; 6], [0; 3]);
                    }
                    let copied = copier.as_mut().map_or(vec![], |c| c.next(&copy_sizes()));
                    let (given, d) = if !copied.is_empty() { (1, 0) } else if n < 2 { (1, drafts[0] as usize) } else { (n as usize, 0) };
                    // WM_PROFILE=1: only the windows from the 100th on, for nsys --capture-range=cudaProfilerApi
                    if k == 100 && std::env::var("WM_PROFILE").is_ok() {
                        wm_cuda::profiler(true);
                    }
                    let began = Instant::now();
                    let w = en.window(&mut st, &[&ids[at..at + given], &copied].concat(), Ask { drafts: d, best: true, ..Ask::default() })?;
                    let took = began.elapsed().as_secs_f64() * 1e3;
                    // WM_DRAFTS=1: one token at a time, with what the drafter would have said there
                    let single = std::env::var("WM_DRAFTS").is_ok();
                    let keep = if single { 1 } else { given + (given..w.rows).take_while(|&i| w.tokens[i] == ids[at + i]).count() };
                    if single {
                        println!("draft {at} {} {:?} {:?}", w.rows, &st.sure()[..w.rows - 1], &w.tokens[1..]);
                    }
                    st.keep(keep);
                    if let Some(c) = &mut copier {
                        c.learn(keep - 1);
                        c.push(&ids[at + 1..][..keep]);
                    }
                    if std::env::var("WM_YIELD").is_ok() {
                        println!("yield {at} {} {keep} {took:.2} {} {}", w.rows, w.passes, copied.len());
                    }
                    if k >= 8 {
                        (wins, toks) = (wins + 1, toks + keep);
                        right += (0..keep).filter(|&i| w.best[i] == ids[at + i + 1]).count();
                    }
                    (at, k) = (at + keep, k + 1);
                }
                if std::env::var("WM_PROFILE").is_ok() {
                    wm_cuda::profiler(false);
                }
                sec += t.elapsed().as_secs_f64();
                each.push(format!("{:.1}", (at - from as usize) as f64 / all.elapsed().as_secs_f64()));
                time.iter_mut().zip(st.time).for_each(|(a, b)| *a += b);
                used.iter_mut().zip(st.used).for_each(|(a, b)| *a += b);
            }
            let ms = time.map(|v| v * 1e3 / wins as f64);
            println!("  text by text, first windows included: {} t/s", each.join(" "));
            println!("round {r} rows {n:2} [{set}]: {:.2} ms a window, {wins} windows of {:.2} tokens, {:.1} t/s, {:.1} % as the text; {:.1} and {:.1} halves computed; launch {:.2}, routings {:.2}, experts {:.2}, end {:.2}, tier {:.2}, capture {:.2} ms",
                sec * 1e3 / wins as f64, toks as f64 / wins as f64, toks as f64 / sec, 100.0 * right as f64 / toks as f64, used[1] as f64 / wins as f64, used[2] as f64 / wins as f64, ms[0], ms[1], ms[2], ms[3], ms[4], ms[5]);
        }
        return Ok(());
    }
    // largest first: slots are only ever given up
    cards.sort_unstable_by(|a, b| b.cmp(a));
    for mib in if cards.is_empty() { vec![0] } else { cards } {
        if mib > 0 {
            let n = en.slots_for(mib as usize)?;
            en.limit(n)?;
            println!("=== cards of {mib} MiB: {n} experts in VRAM");
        }
        let sets = if tiers.is_empty() { vec![None] } else { tiers.iter().map(Some).collect() };
        for (r, &d, set, (least, most)) in (0..rounds).flat_map(|r| drafts.iter().map(move |d| (r, d))).flat_map(|(r, d)| sets.iter().map(move |s| (r, d, *s))).flat_map(|(r, d, s)| copy.iter().map(move |&n| (r, d, s, n))) {
            if let Some(v) = set { en.tune(v[0], v[1], v[2] as usize, v.get(3).copied().unwrap_or(4.0)) }
            let (mut tok, mut sec, mut wins) = (0, 0.0, 0usize);
            // WM_NEMO_SAMPLE=T:K:P:M: replies drawn at temperature T from the K most likely tokens, cut at P and at M times the most likely one; T:K:P:M:d: with drawn drafts; "-": greedy;
            // several with / between them: one a round, in turn
            let how = std::env::var("WM_NEMO_SAMPLE").unwrap_or("-".into());
            let how = how.split('/').nth(r as usize % how.split('/').count()).unwrap();
            let cut = (how != "-").then(|| {
                let v: Vec<f32> = how.split(':').take(4).map(|v| v.parse().expect("WM_NEMO_SAMPLE=T:K:P:M")).collect();
                sample::Cut { temperature: v[0], top_k: v[1] as usize, top_p: v[2], min_p: v.get(3).copied().unwrap_or(0.0) }
            });
            let draws = how.ends_with(":d");
            let mut rng = sample::Rng(1 + r as u64);
            for (p, ids) in prompts.iter().enumerate() {
                let mut st = en.new_state(ctx)?;
                st.follow &= d > 0;
                if let Some(g) = set.and_then(|v| v.get(4)) { st.cuts[0] = *g as f32 }
                let (mut next, t) = (0, Instant::now());
                let mut ids = &ids[..];
                // for a few tokens the slots lent and refilled cost the reply more than the chunk saves
                if chunk > 0 && ids.len() > 256 {
                    let r = en.read(&mut st, &ids[..ids.len() - 1], chunk)?;
                    println!("  {} tokens in chunks of {chunk}: {:.1} t/s; {r:.2?}", ids.len() - 1, (ids.len() - 1) as f64 / t.elapsed().as_secs_f64());
                    ids = &ids[ids.len() - 1..];
                }
                for w in ids.chunks(WIN) {
                    let got = en.window(&mut st, w, Ask { best: true, ..Ask::default() })?;
                    next = got.best[w.len() - 1];
                    st.keep(w.len());
                }
                let first = t.elapsed().as_secs_f64();
                (st.used, st.time) = ([0; 3], [0.0; 6]);
                st.trace = trace.is_some().then(Vec::new);
                let (copies, mut out, t) = (en.copies(), vec![next], Instant::now());
                let (mut windows, mut drafted) = (0, 0);
                // windows, tokens, seconds: with the drafter's drafts, with copied ones
                let mut kinds = [(0usize, 0usize, 0f64); 2];
                let mut seen = Seen::new(if least > 1 { least } else { 0 }, &prompts[p]);
                let mut copier = (least == 1).then(|| Copier::new(&prompts[p], COST));
                let sizes: Vec<usize> = copy_sizes().into_iter().filter(|&n| n <= most).collect();
                if let Some(c) = &mut copier { c.push(&[next]) }
                while out.len() < gen {
                    seen.push(next);
                    let copied = match &mut copier { Some(c) => c.next(&sizes), None => seen.next(most.clamp(1, WIN) - 1) };
                    let given: Vec<u32> = std::iter::once(next).chain(copied.iter().copied()).collect();
                    let t = Instant::now();
                    let mut drawing = sample::Drawing::default();
                    let mut choose = |top: &[(f32, u32)], best: f32| drawing.next(sample::dist(top, cut.as_ref().unwrap()), best, &mut rng);
                    let ask = Ask { drafts: if copied.is_empty() { d as usize } else { 0 }, best: cut.is_none(), logits: false, top: cut.map_or(0, |c| c.top_k), within: cut.map_or(0.0, |c| if c.min_p > 0.0 && c.top_p >= 1.0 && std::env::var("WM_NEAR").as_deref() != Ok("0") { -c.min_p.ln() * c.temperature + 1e-3 } else { 0.0 }) };
                    let w = en.window_by(&mut st, &given, ask, if draws { Some(&mut choose) } else { None })?;
                    let took = match &cut {
                        Some(c) => sample::accept(&w.tokens[1..w.rows], &drawing.from, |i| sample::dist(&w.top[i], c), &mut rng),
                        None => {
                            let a = w.accepted(1);
                            w.tokens[1..=a].iter().copied().chain([w.best[a]]).collect()
                        }
                    };
                    next = took[took.len() - 1];
                    st.keep(took.len());
                    if let Some(c) = &mut copier {
                        c.learn(took.len() - 1);
                        c.push(&took);
                    }
                    let k = &mut kinds[!copied.is_empty() as usize];
                    *k = (k.0 + 1, k.1 + took.len(), k.2 + t.elapsed().as_secs_f64());
                    took[..took.len() - 1].iter().for_each(|&t| seen.push(t));
                    out.extend(took);
                    windows += 1;
                    drafted += w.rows - 1;
                }
                let (s, n) = (t.elapsed().as_secs_f64(), out.len() - 1);
                (tok, sec, wins) = (tok + n, sec + s, wins + windows);
                let ms = st.time.map(|v| v * 1e3 / windows as f64);
                println!("round {r} drafts {d} prompt {p}: {} tokens read at {:.1} ms; reply {:.1} t/s, {windows} windows of {:.2} ms with {:.2} tokens, {:.0} % of drafts taken; {:.1} % of experts in VRAM, {:.1} and {:.1} halves computed and {:.1} halves copied a window; launch {:.2}, routings {:.2}, experts {:.2}, end {:.2}, tier {:.2}, capture {:.2} ms",
                    ids.len(), first * 1e3 / ids.len() as f64, n as f64 / s, s * 1e3 / windows as f64, n as f64 / windows as f64, 100.0 * (n - windows) as f64 / drafted.max(1) as f64,
                    100.0 * (1.0 - (st.used[1] + st.used[2]) as f64 / st.used[0].max(1) as f64), st.used[1] as f64 / windows as f64, st.used[2] as f64 / windows as f64, (en.copies() - copies) as f64 / windows as f64, ms[0], ms[1], ms[2], ms[3], ms[4], ms[5]);
                for w in st.trace.iter().flatten() {
                    traced += &w.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" ");
                    traced.push('\n');
                }
                if least > 0 {
                    let [a, b] = kinds.map(|k| format!("{} windows of {:.2} ms with {:.2} tokens", k.0, k.2 * 1e3 / k.0.max(1) as f64, k.1 as f64 / k.0.max(1) as f64));
                    println!("  copy {least}:{most} prompt {p}: drafted {a}; copied {b}; reply {:.1} t/s", n as f64 / s);
                }
                println!("ids {}", out.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","));
            }
            println!("round {r} drafts {d} tier {set:?} sample {how} copy {least}:{most}: replies {:.1} t/s, windows of {:.2} ms", tok as f64 / sec, sec * 1e3 / wins as f64);
        }
    }
    if let Some(p) = trace {
        std::fs::write(&p, traced).map_err(|e| format!("{p}: {e}"))?;
    }
    if let Some(p) = uses {
        std::fs::write(&p, en.uses().iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).map_err(|e| format!("{p}: {e}"))?;
    }
    Ok(())
}
