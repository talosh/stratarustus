//! NM127: a prompt read in pieces that wait between blocks while another conversation gets windows, against both alone.
//!   nemo_pause IDS_FILE LONG WINDOWS model files.. (as nemo_run; WM_NEMO_* as there)     LONG: tokens of the piece, WINDOWS: of the other conversation after each block
use std::time::Instant;
use wm_engine::nemo::{Ask, Nemo, State};
fn far(a: &[f32], b: &[f32]) -> (f64, bool) {
    let (mut d, mut n) = (0f64, 0f64);
    a.iter().zip(b).for_each(|(x, y)| (d, n) = (d + ((x - y) as f64).powi(2), n + (*y as f64).powi(2)));
    let top = |v: &[f32]| (0..v.len()).max_by(|&i, &j| v[i].total_cmp(&v[j]));
    ((d / n).sqrt(), top(a) == top(b))
}
fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let ids: Vec<u32> = std::fs::read_to_string(&a[0]).map_err(|e| e.to_string())?.split(|c: char| !c.is_ascii_digit()).filter_map(|v| v.parse().ok()).collect();
    let (long, wins) = (a[1].parse::<usize>().unwrap(), a[2].parse::<usize>().unwrap());
    let files = a[3..].iter().map(|f| wm_core::gguf::GgufFile::open(f).map_err(|e| e.to_string())).collect::<Result<Vec<_>, _>>()?;
    let uses: Vec<f32> = std::env::var("USES").ok().map_or(vec![], |f| std::fs::read(f).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect());
    let en = Nemo::load(&files, [0, 1], long + 8192, &uses)?;
    println!("{}", en.describe());
    let (head, own) = (3000, 40 * wins + 8);
    // the other conversation: its own text, behind the piece's
    let other = &ids[long + head..][..head + 3 * own];
    let start = |ids: &[u32]| -> Result<State, String> { let mut s = en.new_state(long + 8192)?; en.read(&mut s, ids, 4096)?; Ok(s) };
    let row = |s: &mut State, t: u32| -> Result<Vec<f32>, String> { let w = en.window(s, &[t], Ask { logits: true, ..Ask::default() })?; s.keep(1); Ok(w.logits[..262144].to_vec()) };
    // alone, twice: how far two runs of the same are apart
    let mut alone = vec![];
    for how in [long, long / 2] {
        let (mut p, mut q) = (start(&ids[..head])?, start(&other[..head])?);
        let t = Instant::now();
        en.read(&mut p, &ids[head..head + long], how)?;
        let read = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let mut lq = vec![];
        for i in 0..own { lq.push(row(&mut q, other[head + i])?); }
        println!("alone: of a window: launch, routings, experts, end, tier, capture {:.2?} ms", q.time.map(|v| 1e3 * v / own as f64));
        println!("alone: {long} tokens in {read:.2} s, {own} windows of one token in {:.2} s", t.elapsed().as_secs_f64());
        alone.push((row(&mut p, ids[head + long])?, lq));
    }
    let base = far(&alone[1].0, &alone[0].0);
    let two: Vec<(f64, bool)> = alone[1].1.iter().zip(&alone[0].1).map(|(a, b)| far(a, b)).collect();
    let mean = |v: &[f64]| (v.iter().map(|x| x.max(1e-9).ln()).sum::<f64>() / v.len() as f64).exp();
    println!("alone, cut otherwise: the piece {:.4} apart, same token {}; the other, twice: at most {:.4} apart, {:.4} on average, {} of {} tokens the same", base.0, base.1,
        two.iter().fold(0.0, |m, x| x.0.max(m)), mean(&two.iter().map(|x| x.0).collect::<Vec<_>>()), two.iter().filter(|x| x.1).count(), two.len());
    // round 0: as the server does it; 1: another prompt is read in between as well, which borrows slots and moves experts; 2: the piece is dropped half way and read afresh
    // SWEEP="A=1,B=2 C=3": only round 0, once by each setting, twice in turn
    let sweep: Vec<String> = std::env::var("SWEEP").map_or(vec![], |v| v.split(',').map(String::from).collect());
    let sets: Vec<Option<&String>> = if sweep.is_empty() { vec![None; 3] } else { sweep.iter().chain(sweep.iter().rev()).map(Some).collect() };
    for (n, set) in sets.into_iter().enumerate() {
        let round = if set.is_some() { 0 } else { n };
        if let Some(s) = set {
            println!("== {s}");
            s.split_whitespace().filter_map(|v| v.split_once('=')).for_each(|(k, v)| std::env::set_var(k, v));
        }
        let (mut p, mut q) = (start(&ids[..head])?, start(&other[..head])?);
        let (mut i, mut blocks, mut worst, mut same, mut longest, mut ds) = (0, 0, 0f64, 0, 0f64, vec![]);
        let (t, mut own_s, mut by) = (Instant::now(), 0.0, vec![0f64; wins]);
        q.time = [0.0; 6];
        let (mut slices, mut from) = (vec![], Instant::now());
        while en.read_part(&mut p, &ids[head..head + long], &mut || true)?.is_none() {
            slices.push(1e3 * from.elapsed().as_secs_f64());
            blocks += 1;
            let t = Instant::now();
            if round == 1 && blocks == 13 {
                let mut o = start(&ids[..head])?;
                en.read(&mut o, &ids[head..head + 700], 700)?;
            }
            if round == 2 && blocks == 20 {
                en.settle(&mut p)?;
                println!("dropped: {:?}", p.given_up.take());
            }
            for at in 0..wins.min(own - i) {
                let t = Instant::now();
                let l = row(&mut q, other[head + i])?;
                longest = longest.max(t.elapsed().as_secs_f64());
                by[at] += t.elapsed().as_secs_f64();
                let (d, s) = far(&l, &alone[0].1[i]);
                ds.push(d);
                (worst, same, i) = (worst.max(d), same + s as usize, i + 1);
            }
            own_s += t.elapsed().as_secs_f64();
            from = Instant::now();
        }
        println!("round {round}: steps: {}", slices.iter().map(|x| format!("{x:.0}")).collect::<Vec<_>>().join(" "));
        slices.sort_by(f64::total_cmp);
        println!("round {round}: the piece's steps: {:.0} ms in the middle, {:.0} nine in ten, {:.0} the longest", slices[slices.len() / 2], slices[slices.len() * 9 / 10], slices[slices.len() - 1]);
        let l = row(&mut p, ids[head + long])?;
        let (d, s) = far(&l, &alone[0].0);
        println!("round {round}: ms of the windows after a stop, the first first: {:.1?}; of one: launch, routings, experts, end, tier, capture {:.2?}", by.iter().map(|v| 1e3 * v / blocks.max(1) as f64).collect::<Vec<_>>(), q.time.map(|v| 1e3 * v / i.max(1) as f64));
        println!("round {round}: {blocks} stops, {:.2} s in all, {own_s:.2} of them the other's {i} windows (longest {:.0} ms); the piece {d:.4} apart, same token {s}; the other at most {worst:.4} apart, {:.4} on average, {same} of {i} tokens the same", t.elapsed().as_secs_f64(), 1e3 * longest, mean(&ds));
    }
    Ok(())
}
