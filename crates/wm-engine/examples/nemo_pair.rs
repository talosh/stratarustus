//! Two conversations in one window (NM126) against each in windows of its own: the same tokens, and what it costs.
//! nemo_pair --ids FILE --at A,B --rounds N --drafts DA,DB model.gguf..; FILE: comma separated token ids; the conversations read A and B of them, the second from the middle on.
//! `--turns SWITCH`: only the shared windows, 50 with SWITCH=0 and 50 with SWITCH=1 in turn, what a window takes with each.
use std::time::Instant;
use wm_core::gguf::GgufFile;
use wm_engine::nemo::{Ask, Nemo, State, Turn, Window};
type R<T> = Result<T, String>;
fn main() -> R<()> {
    let (mut files, mut ids, mut at, mut rounds, mut drafts, mut uses) = (vec![], vec![], vec![3000, 3000], 200usize, vec![4usize, 2], vec![]);
    let mut turns = None;
    let mut a = std::env::args().skip(1);
    let list = |v: String| -> R<Vec<usize>> { v.split(',').map(|x| x.trim().parse().map_err(|_| format!("bad number {x}"))).collect() };
    while let Some(x) = a.next() {
        let mut v = || a.next().ok_or(format!("{x} needs a value"));
        match x.as_str() {
            "--ids" => ids = list(std::fs::read_to_string(v()?).map_err(|e| e.to_string())?.trim().replace(char::is_whitespace, ","))?.into_iter().map(|t| t as u32).collect::<Vec<_>>(),
            "--at" => at = list(v()?)?,
            "--rounds" => rounds = list(v()?)?[0],
            "--turns" => turns = Some(v()?),
            "--drafts" => drafts = list(v()?)?,
            "--uses" => uses = std::fs::read(v()?).map_err(|e| e.to_string())?.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect(),
            _ => files.push(GgufFile::open(&x).map_err(|e| e.to_string())?),
        }
    }
    let half = ids.len() / 2;
    let text = [&ids[..at[0]], &ids[half..half + at[1]]];
    let ctx = at[0].max(at[1]) + 8 * rounds + 64;
    let en = Nemo::load(&files, [0, 1], ctx, &uses)?;
    println!("{}", en.describe());
    let read = |t: &[u32]| -> R<State> {
        let mut st = en.new_state(ctx)?;
        en.feed(&mut st, &t[..t.len() - 1], &mut |_| true)?;
        Ok(st)
    };
    // greedy: what a window's rows say of its drafts
    fn take(st: &mut State, w: &Window, out: &mut Vec<u32>, last: &mut u32) {
        let keep = 1 + w.tokens[1..].iter().zip(&w.best).take_while(|(a, b)| a == b).count();
        out.extend(&w.best[..keep]);
        *last = w.best[keep - 1];
        st.keep(keep);
    }
    let ask = |d: usize| Ask { drafts: d, best: true, top: 64, ..Ask::default() };
    let mut alone: Vec<(Vec<u32>, Vec<Vec<(f32, u32)>>, f64)> = vec![];
    // the last two: a control, the same in windows cut otherwise
    for (i, t) in text.iter().chain(&text).enumerate().take(if turns.is_some() { 0 } else { 4 }) {
        let (i, d) = (i % 2, if i < 2 { drafts[i] } else { 1 });
        let (mut st, mut out, mut tops, mut last) = (read(t)?, vec![], vec![], t[t.len() - 1]);
        // the first windows capture graphs
        let (mut t0, mut n0) = (Instant::now(), 0);
        for r in 0..rounds {
            if r == rounds / 3 {
                (t0, n0) = (Instant::now(), out.len());
            }
            let w = en.window(&mut st, &[last], ask(d))?;
            let n = out.len();
            take(&mut st, &w, &mut out, &mut last);
            tops.extend(w.top[..out.len() - n].iter().cloned());
        }
        let (s, m) = (t0.elapsed().as_secs_f64(), rounds - rounds / 3);
        println!("{} alone, {d} drafts: {:.2} ms a window, {:.2} tokens each, {:.1} t/s", ["first", "second"][i], s * 1e3 / m as f64, (out.len() - n0) as f64 / m as f64, (out.len() - n0) as f64 / s);
        alone.push((out, tops, s / m as f64));
    }
    let mut st = [read(text[0])?, read(text[1])?];
    let mut out = [vec![], vec![]];
    let mut tops = [vec![], vec![]];
    let mut last = [text[0][at[0] - 1], text[1][at[1] - 1]];
    let (mut t0, mut n0) = (Instant::now(), [0, 0]);
    let (mut by, mut had) = ([vec![], vec![]], 0);
    for r in 0..rounds {
        if r == rounds / 3 {
            (t0, n0) = (Instant::now(), [out[0].len(), out[1].len()]);
        }
        if let (Some(s), 0) = (&turns, r % 50) {
            std::env::set_var(s, (r / 50 % 2).to_string());
        }
        let since = Instant::now();
        let [a, b] = &mut st;
        let (x, y) = en.windows(Turn { st: a, given: &[last[0]], ask: ask(drafts[0]), by: None }, Some(Turn { st: b, given: &[last[1]], ask: ask(drafts[1]), by: None }))?;
        for (i, w) in [x, y.unwrap()].iter().enumerate() {
            let n = out[i].len();
            take(&mut st[i], w, &mut out[i], &mut last[i]);
            tops[i].extend(w.top[..out[i].len() - n].iter().cloned());
        }
        // the first two turns capture graphs
        if r >= 100 {
            by[r / 50 % 2].push((since.elapsed().as_secs_f64() * 1e3, out[0].len() + out[1].len() - had));
        }
        had = out[0].len() + out[1].len();
    }
    if let Some(s) = turns {
        for (i, v) in by.iter().enumerate() {
            let turn: Vec<String> = v.chunks(50).map(|c| format!("{:.2}", c.iter().map(|x| x.0).sum::<f64>() / c.len() as f64)).collect();
            let (ms, n) = (v.iter().map(|x| x.0).sum::<f64>(), v.iter().map(|x| x.1).sum::<usize>() as f64);
            println!("{s}={i}: {:.2} ms a window, {:.2} tokens, {:.1} t/s; by turns {}", ms / v.len() as f64, n / v.len() as f64, n / ms * 1e3, turn.join(" "));
        }
        return Ok(());
    }
    let (s, m) = (t0.elapsed().as_secs_f64(), (rounds - rounds / 3) as f64);
    let n = [0, 1].map(|i| (out[i].len() - n0[i]) as f64);
    println!("together: {:.2} ms a window (one after the other {:.2}); {:.2} and {:.2} tokens each, {:.1} and {:.1} t/s", s * 1e3 / m, (alone[0].2 + alone[1].2) * 1e3, n[0] / m, n[1] / m, n[0] / s, n[1] / s);
    for i in 0..2 {
        apart(&format!("{}, together", ["first", "second"][i]), &out[i], &tops[i], &alone[i]);
        apart(&format!("{}, control", ["first", "second"][i]), &alone[i + 2].0, &alone[i + 2].1, &alone[i]);
    }
    Ok(())
}
/// How far one run's likely tokens' logits are from another's, over the places where both have read the same text.
fn apart(what: &str, out: &[u32], tops: &[Vec<(f32, u32)>], old: &(Vec<u32>, Vec<Vec<(f32, u32)>>, f64)) {
    let same = out.iter().zip(&old.0).take_while(|(a, b)| a == b).count();
    let mut d: Vec<f32> = vec![];
    for (a, b) in tops.iter().zip(&old.1).take(same + 1) {
        d.extend(a.iter().take(20).filter_map(|(l, t)| b.iter().find(|x| x.1 == *t).map(|x| (l - x.0).abs())));
    }
    d.sort_by(f32::total_cmp);
    let at = |q: f64| d.get(((d.len() as f64 * q) as usize).min(d.len().max(1) - 1)).copied().unwrap_or(0.0);
    let gap = tops.get(same).map_or(0.0, |t| t[0].0 - t[1].0);
    println!("{what}: {same} of {} tokens the same (best two {gap:.3} apart where they part); logits apart: median {:.4}, nine in ten {:.4}, 99 in 100 {:.4}, most {:.3}", out.len().min(old.0.len()), at(0.5), at(0.9), at(0.99), at(1.0));
}
