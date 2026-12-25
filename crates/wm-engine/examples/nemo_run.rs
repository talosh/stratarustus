//! NemoChonk on two cards: checks each block against the CPU reference (`--check N`: the first N prompt tokens), then generates greedily and times it.
//! nemo_run [--devs 0,1] [--check N] [--gen N] [--ctx N] --ids 1,2,3 SHARD.gguf...
use std::time::Instant;
use wm_core::{gguf::GgufFile, oracle::argmax};
use wm_engine::nemo::Nemo;
use wm_ref::nemo as rf;

fn rel(a: &[f32], b: &[f32]) -> f64 {
    let (d, n) = a.iter().zip(b).fold((0f64, 0f64), |(d, n), (&x, &y)| (d + (x as f64 - y as f64).powi(2), n + (y as f64).powi(2)));
    (d / n).sqrt()
}
fn main() -> Result<(), String> {
    let (mut ids, mut devs, mut check, mut gen, mut ctx, mut files) = (vec![], [0, 1], 0usize, 32usize, 4096usize, vec![]);
    let mut a = std::env::args().skip(1);
    while let Some(x) = a.next() {
        let mut num = || a.next().and_then(|v| v.parse::<usize>().ok()).ok_or(format!("{x} N"));
        match x.as_str() {
            "--check" => check = num()?,
            "--gen" => gen = num()?,
            "--ctx" => ctx = num()?,
            "--ids" | "--devs" => {
                let v = a.next().ok_or(x.clone())?.split(',').map(|v| v.parse::<u32>().map_err(|e| e.to_string())).collect::<Result<Vec<_>, _>>()?;
                if x == "--ids" { ids = v } else { devs = [v[0] as i32, v[1] as i32] }
            }
            _ => files.push(GgufFile::open(&x).map_err(|e| e.to_string())?),
        }
    }
    let t = Instant::now();
    let en = Nemo::load(&files, devs)?;
    println!("{}; loaded in {:.1} s", en.describe(), t.elapsed().as_secs_f64());
    let mut st = en.new_state(ctx)?;
    let mut logits = vec![];
    if check > 0 {
        let cpu = rf::Nemo::load(&files)?;
        let mut cs = cpu.new_state();
        let mut worst = vec![0f64; 40];
        st.taps = Some(vec![]);
        for (i, &id) in ids.iter().take(check).enumerate() {
            let mut taps = rf::Taps::default();
            let want = cpu.forward(&mut cs, id, true, Some(&mut taps));
            logits = en.forward(&mut st, id, true)?;
            let got = st.taps.as_ref().unwrap();
            let same = got.iter().all(|g| g[0] == g[1]);
            let r: Vec<f64> = got.iter().zip(&taps.streams).map(|(g, w)| rel(&g[0], w)).collect();
            worst.iter_mut().zip(&r).for_each(|(w, r)| *w = w.max(*r));
            println!("token {i:2}: block 0 {:.1e}, 1 {:.1e}, 5 {:.1e}, 20 {:.1e}, 39 {:.1e}; logits {:.1e}, top {} / {}; cards {}", r[0], r[1], r[5], r[20], r[39], rel(&logits, &want), argmax(&logits), argmax(&want), if same { "equal" } else { "DIFFER" });
        }
        println!("worst per block: {}", worst.iter().map(|v| format!("{v:.1e}")).collect::<Vec<_>>().join(" "));
        st.taps = None;
    }
    let n = st.pos;
    let t = Instant::now();
    for (i, &id) in ids.iter().enumerate().skip(n) {
        logits = en.forward(&mut st, id, i + 1 == ids.len())?;
    }
    println!("prompt: {} tokens one by one, {:.1} ms each", ids.len() - n, t.elapsed().as_secs_f64() * 1e3 / (ids.len() - n).max(1) as f64);
    (st.used, st.time) = ([0; 2], [0.0; 3]);
    let copies = en.copies();
    let (mut out, t) = (vec![], Instant::now());
    for i in 0..gen {
        let id = argmax(&logits) as u32;
        out.push(id.to_string());
        if i + 1 < gen {
            logits = en.forward(&mut st, id, true)?;
        }
    }
    let s = t.elapsed().as_secs_f64() / (gen.max(2) - 1) as f64;
    println!("reply: {:.2} ms a token, {:.1} t/s; {:.1} % of its experts in VRAM", s * 1e3, 1.0 / s, 100.0 * (1.0 - st.used[1] as f64 / st.used[0].max(1) as f64));
    let ms = |i: usize| st.time[i] * 1e3 / (gen.max(2) - 1) as f64;
    println!("a token: {:.2} ms waiting for routings, {:.2} ms computing experts, {:.2} ms at the end; {:.1} experts copied", ms(0), ms(1), ms(2), (en.copies() - copies) as f64 / (gen.max(2) - 1) as f64);
    println!("ids {}", out.join(","));
    Ok(())
}
