//! Greedy generation with the CPU reference, and the comparison of its layers with upstream's `--dump-taps DIR`.
//! nemo_ref [--taps DIR] [--gen N] --ids 1,2,3 SHARD.gguf...
use wm_core::gguf::GgufFile;
use wm_ref::nemo::{Nemo, Taps, DIM, STREAMS};

fn floats(p: &str) -> Option<Vec<f32>> {
    Some(std::fs::read(p).ok()?.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())
}
/// Relative L2 distance and cosine.
fn cmp(a: &[f32], b: &[f32]) -> (f64, f64) {
    let (mut d, mut n, mut m, mut p) = (0f64, 0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (x as f64, y as f64);
        (d, n, m, p) = (d + (x - y) * (x - y), n + y * y, m + x * x, p + x * y);
    }
    ((d / n).sqrt(), p / (n * m).sqrt())
}
fn main() -> Result<(), String> {
    let (mut ids, mut dir, mut gen, mut files) = (vec![], None, 16usize, vec![]);
    let mut a = std::env::args().skip(1);
    while let Some(x) = a.next() {
        match x.as_str() {
            "--ids" => ids = a.next().ok_or("--ids")?.split(',').map(|v| v.parse::<u32>().map_err(|e| e.to_string())).collect::<Result<_, _>>()?,
            "--taps" => dir = a.next(),
            "--gen" => gen = a.next().and_then(|v| v.parse().ok()).ok_or("--gen")?,
            _ => files.push(GgufFile::open(&x).map_err(|e| e.to_string())?),
        }
    }
    let m = Nemo::load(&files)?;
    println!("blocks: {}", m.layout());
    let mut st = m.new_state();
    let (mut logits, mut rows) = (vec![], vec![]);
    let t = std::time::Instant::now();
    for (i, &id) in ids.iter().enumerate() {
        let mut taps = Taps::default();
        logits = m.forward(&mut st, id, i + 1 == ids.len(), Some(&mut taps));
        rows.push(taps);
    }
    println!("{} prompt tokens, {:.2} s each", ids.len(), t.elapsed().as_secs_f64() / ids.len() as f64);
    if let Some(d) = dir {
        for b in (0..=5).chain([39]) {
            let Some(up) = floats(&format!("{d}/block_{b:02}_streams.bin")) else { continue };
            let ours: Vec<f32> = rows.iter().flat_map(|r| r.streams[b].iter().copied()).collect();
            let last = (ids.len() - 1) * DIM * STREAMS;
            if b <= 1 || b == 39 {
                // per row, for each stream: relative L2
                let e: Vec<String> = ours.chunks(DIM).zip(up.chunks(DIM)).map(|(a, b)| format!("{:.0e}", cmp(a, b).0)).collect();
                e.chunks(STREAMS).enumerate().for_each(|(i, e)| println!("  block {b} token {i:2}: {}", e.join(" ")));
            }
            println!("block {b:2}: relative L2 {:.2e} cosine {:.8}; last row {:.2e}", cmp(&ours, &up).0, cmp(&ours, &up).1, cmp(&ours[last..], &up[last..]).0);
        }
        if let Some(up) = floats(&format!("{d}/final_norm.bin")) {
            let ours: Vec<f32> = rows.iter().flat_map(|r| r.hidden.iter().copied()).collect();
            println!("final:    relative L2 {:.2e} cosine {:.8}", cmp(&ours, &up).0, cmp(&ours, &up).1);
        }
        if let Some(up) = floats(&format!("{d}/last_logits.bin")) {
            println!("logits:   relative L2 {:.2e} cosine {:.8}, top token {} / {}", cmp(&logits, &up).0, cmp(&logits, &up).1, wm_core::oracle::argmax(&logits), wm_core::oracle::argmax(&up));
        }
    }
    let mut out = vec![];
    for i in 0..gen {
        let id = wm_core::oracle::argmax(&logits) as u32;
        out.push(id.to_string());
        if i + 1 < gen {
            logits = m.forward(&mut st, id, true, None);
        }
    }
    println!("ids {}", out.join(","));
    Ok(())
}
