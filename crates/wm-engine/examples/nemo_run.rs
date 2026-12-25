//! NemoChonk on two cards: checks each block against the CPU reference (`--check N`: the first N tokens of the first prompt), then answers every prompt greedily,
//! once per card size (`--cards 24576,16384`, MiB; the model is loaded once), and prints speed, share of experts in VRAM and the reply's tokens.
//! nemo_run [--devs 0,1] [--check N] [--gen N] [--ctx N] [--cards MIB,..] [--rounds N] [--uses FILE] --ids 1,2,3 [--ids ..] SHARD.gguf...
//! `--uses`: expert use of earlier runs, read at the start (which experts go into VRAM) and written at the end.
use std::time::Instant;
use wm_core::{gguf::GgufFile, oracle::argmax};
use wm_engine::nemo::Nemo;
use wm_ref::nemo as rf;

fn rel(a: &[f32], b: &[f32]) -> f64 {
    let (d, n) = a.iter().zip(b).fold((0f64, 0f64), |(d, n), (&x, &y)| (d + (x as f64 - y as f64).powi(2), n + (y as f64).powi(2)));
    (d / n).sqrt()
}
fn main() -> Result<(), String> {
    let (mut prompts, mut devs, mut check, mut gen, mut ctx, mut files) = (vec![], [0, 1], 0usize, 32usize, 4096usize, vec![]);
    let (mut cards, mut rounds, mut uses) = (vec![], 1, None);
    let mut a = std::env::args().skip(1);
    while let Some(x) = a.next() {
        let list = |v: Option<String>| -> Result<Vec<u32>, String> { v.ok_or(x.clone())?.split(',').map(|v| v.trim().parse::<u32>().map_err(|e| format!("{x}: {e}"))).collect() };
        match x.as_str() {
            "--check" | "--gen" | "--ctx" | "--rounds" => *(match x.as_str() { "--check" => &mut check, "--gen" => &mut gen, "--ctx" => &mut ctx, _ => &mut rounds }) = list(a.next())?[0] as usize,
            "--ids" => prompts.push(list(a.next())?),
            "--devs" => { let v = list(a.next())?; devs = [v[0] as i32, v[1] as i32] }
            "--cards" => cards = list(a.next())?,
            "--uses" => uses = a.next(),
            _ => files.push(GgufFile::open(&x).map_err(|e| e.to_string())?),
        }
    }
    let t = Instant::now();
    let known: Vec<f32> = uses.as_ref().and_then(|p| std::fs::read(p).ok()).map_or(vec![], |b| b.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect());
    let mut en = Nemo::load(&files, devs, &known)?;
    println!("{}; loaded in {:.1} s", en.describe(), t.elapsed().as_secs_f64());
    if check > 0 {
        let cpu = rf::Nemo::load(&files)?;
        let (mut cs, mut st) = (cpu.new_state(), en.new_state(ctx)?);
        let mut worst = vec![0f64; 40];
        st.taps = Some(vec![]);
        for (i, &id) in prompts[0].iter().take(check).enumerate() {
            let mut taps = rf::Taps::default();
            let want = cpu.forward(&mut cs, id, true, Some(&mut taps));
            let logits = en.forward(&mut st, id, true)?;
            let got = st.taps.as_ref().unwrap();
            let same = got.iter().all(|g| g[0] == g[1]);
            let r: Vec<f64> = got.iter().zip(&taps.streams).map(|(g, w)| rel(&g[0], w)).collect();
            worst.iter_mut().zip(&r).for_each(|(w, r)| *w = w.max(*r));
            println!("token {i:2}: block 0 {:.1e}, 1 {:.1e}, 5 {:.1e}, 20 {:.1e}, 39 {:.1e}; logits {:.1e}, top {} / {}; cards {}", r[0], r[1], r[5], r[20], r[39], rel(&logits, &want), argmax(&logits), argmax(&want), if same { "equal" } else { "DIFFER" });
        }
        println!("worst per block: {}", worst.iter().map(|v| format!("{v:.1e}")).collect::<Vec<_>>().join(" "));
    }
    // largest first: slots are only ever given up
    cards.sort_unstable_by(|a, b| b.cmp(a));
    for mib in if cards.is_empty() { vec![0] } else { cards } {
        if mib > 0 {
            let n = en.slots_for(mib as usize)?;
            en.limit(n)?;
            println!("=== cards of {mib} MiB: {n} experts in VRAM");
        }
        for r in 0..rounds {
            let (mut tok, mut sec) = (0, 0.0);
            for (p, ids) in prompts.iter().enumerate() {
                let mut st = en.new_state(ctx)?;
                let (mut logits, t) = (vec![], Instant::now());
                for (i, &id) in ids.iter().enumerate() {
                    logits = en.forward(&mut st, id, i + 1 == ids.len())?;
                }
                let first = t.elapsed().as_secs_f64();
                (st.used, st.time) = ([0; 2], [0.0; 5]);
                let (copies, mut out, t) = (en.copies(), vec![], Instant::now());
                for i in 0..gen {
                    let id = argmax(&logits) as u32;
                    out.push(id.to_string());
                    if i + 1 < gen {
                        logits = en.forward(&mut st, id, true)?;
                    }
                }
                let (s, n) = (t.elapsed().as_secs_f64(), (gen.max(2) - 1) as f64);
                (tok, sec) = (tok + gen - 1, sec + s);
                let ms = st.time.map(|v| v * 1e3 / n);
                println!("round {r} prompt {p}: {} tokens one by one at {:.1} ms; reply {:.2} ms a token = {:.1} t/s, {:.1} % of its experts in VRAM, {:.1} copied a token; launch {:.2}, routings {:.2}, experts {:.2}, end {:.2}, tier {:.2} ms",
                    ids.len(), first * 1e3 / ids.len() as f64, s * 1e3 / n, n / s, 100.0 * (1.0 - st.used[1] as f64 / st.used[0].max(1) as f64), (en.copies() - copies) as f64 / n, ms[0], ms[1], ms[2], ms[3], ms[4]);
                println!("ids {}", out.join(","));
            }
            println!("round {r}: replies {:.1} t/s", tok as f64 / sec);
        }
    }
    if let Some(p) = uses {
        std::fs::write(&p, en.uses().iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).map_err(|e| format!("{p}: {e}"))?;
    }
    Ok(())
}
