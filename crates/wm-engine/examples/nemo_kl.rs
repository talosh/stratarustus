//! What a lossy setting does to NemoChonk's answers: next-token distributions over some texts, under the default and under each setting.
//! nemo_kl --texts FILE [--sets 'A=1 B=2;C=3'] [--ctx 8192] [--chunk 4096] [--dump FILE] SHARDS.. DRAFTER.gguf
//!   FILE: a text a line, "name from id id ..": the tokens before `from` are read in chunks, every position after is scored. An empty setting is the default
//!   again: the noise of the engine itself (an expert rounds differently on the CPU and on the cards). `--dump`: KL and both log-likelihoods of every position (f32).
//!   Two settings of its own, which load nothing again: `TRIAL=1` writes the number into the file WM_TRIAL names (two ways within one load), `WINDOWS=1` reads the tokens before `from` in windows.
//! nemo_kl --make FILE --gen N [--temp T] [--seed N] --prompts FILE SHARDS.. DRAFTER.gguf
//!   writes replies of the default model to "name id id .." lines as such a file, sampled at temperature T.
//! The matrices are loaded again for every setting, so WM_NEMO_SLOTS must leave room for a second copy (~3.3 GB a card). VRAM settings do not matter here.
use std::time::Instant;
use wm_core::gguf::GgufFile;
use wm_engine::nemo::{Ask, Nemo, WIN};
const V: usize = 262144;

fn top5(x: &[f32]) -> [usize; 5] {
    let mut t = [usize::MAX; 5];
    for (i, &v) in x.iter().enumerate() {
        if t[4] == usize::MAX || v > x[t[4]] {
            let at = t.iter().position(|&j| j == usize::MAX || v > x[j]).unwrap();
            t[at..].rotate_right(1);
            t[at] = i;
        }
    }
    t
}
/// Logits to log-probabilities.
fn logp(x: &mut [f32]) {
    let m = x.iter().fold(f32::MIN, |m, &v| m.max(v));
    let s = x.iter().map(|&v| (v - m).exp() as f64).sum::<f64>().ln() as f32 + m;
    x.iter_mut().for_each(|v| *v -= s);
}
#[derive(Clone, Copy, Default)]
struct Pos { kl: f64, same: bool, five: usize, nll: f64, nll0: f64 }
fn compare(p: &[f32], q: &[f32], next: usize) -> Pos {
    let kl = p.iter().zip(q).map(|(&a, &b)| a.exp() as f64 * (a as f64 - b as f64)).sum::<f64>();
    let (a, b) = (top5(p), top5(q));
    Pos { kl, same: a[0] == b[0], five: a.iter().filter(|i| b.contains(i)).count(), nll: -q[next] as f64, nll0: -p[next] as f64 }
}
fn row(name: &str, v: &[Pos]) -> String {
    let n = v.len() as f64;
    let mut k: Vec<f64> = v.iter().map(|p| p.kl).collect();
    // blocks of 32 neighbouring positions drawn again and again
    let b: Vec<f64> = k.chunks(32).map(|c| c.iter().sum::<f64>()).collect();
    let mut x = 1u64;
    let mut m: Vec<f64> = (0..1000).map(|_| (0..b.len()).map(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; b[x as usize % b.len()] }).sum::<f64>() / n).collect();
    m.sort_by(f64::total_cmp);
    k.sort_by(f64::total_cmp);
    let q = |p: f64| k[((n - 1.0) * p) as usize];
    let s = |f: &dyn Fn(&Pos) -> f64| v.iter().map(f).sum::<f64>() / n;
    format!("{name:34} {:6}  KL mean {:.2e} [{:.2e}, {:.2e}] median {:.1e} p99 {:.1e} max {:.1e}; top-1 {:.2} %, top-5 {:.2} %; perplexity {:.4} / {:.4} = {:.4}", v.len(), k.iter().sum::<f64>() / n, m[25], m[975],
        q(0.5), q(0.99), q(1.0), 100.0 * s(&|p| p.same as u8 as f64), 20.0 * s(&|p| p.five as f64), s(&|p| p.nll).exp(), s(&|p| p.nll0).exp(), (s(&|p| p.nll) - s(&|p| p.nll0)).exp())
}
fn main() -> Result<(), String> {
    let (mut texts, mut sets, mut make, mut gen, mut temp, mut seed, mut prompts, mut dump, mut files) = (None, String::new(), None, 256usize, 1f32, 1u64, None, None, vec![]);
    let (mut ctx, mut chunk) = (8192usize, 4096usize);
    let mut a = std::env::args().skip(1);
    while let Some(x) = a.next() {
        let mut v = || a.next().ok_or(x.clone());
        match x.as_str() {
            "--texts" => texts = Some(v()?),
            "--sets" => sets = v()?,
            "--make" => make = Some(v()?),
            "--prompts" => prompts = Some(v()?),
            "--dump" => dump = Some(v()?),
            "--gen" => gen = v()?.parse().map_err(|e| format!("{e}"))?,
            "--temp" => temp = v()?.parse().map_err(|e| format!("{e}"))?,
            "--ctx" => ctx = v()?.parse().map_err(|e| format!("{e}"))?,
            "--chunk" => chunk = v()?.parse().map_err(|e| format!("{e}"))?,
            "--seed" => seed = v()?.parse().map_err(|e| format!("{e}"))?,
            _ => files.push(GgufFile::open(&x).map_err(|e| e.to_string())?),
        }
    }
    let lines = |p: &str| -> Result<Vec<(String, Vec<u32>)>, String> {
        let s = std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?;
        Ok(s.lines().filter_map(|l| l.split_once(' ')).map(|(n, v)| (n.to_string(), v.split_whitespace().filter_map(|v| v.parse().ok()).collect())).collect())
    };
    let mut en = Nemo::load(&files, [0, 1], ctx, &[])?;
    println!("{}", en.describe());
    if let Some(out) = make {
        let mut o = String::new();
        for (name, ids) in lines(&prompts.ok_or("--prompts")?)? {
            let (mut st, mut all, t) = (en.new_state(ctx)?, ids.clone(), Instant::now());
            let mut last = vec![];
            for w in ids.chunks(WIN) {
                let g = en.window(&mut st, w, Ask { best: true, logits: true, ..Ask::default() })?;
                last = g.logits[(w.len() - 1) * V..][..V].to_vec();
                st.keep(w.len());
            }
            while all.len() < ids.len() + gen {
                last.iter_mut().for_each(|v| *v /= temp);
                logp(&mut last);
                (seed ^= seed << 13, seed ^= seed >> 7, seed ^= seed << 17);
                let (mut u, mut at) = ((seed >> 11) as f64 / (1u64 << 53) as f64, V - 1);
                for (i, &v) in last.iter().enumerate() {
                    u -= v.exp() as f64;
                    if u < 0.0 { at = i; break }
                }
                all.push(at as u32);
                // </s>
                if at == 2 { break }
                last = en.window(&mut st, &[at as u32], Ask { best: true, logits: true, ..Ask::default() })?.logits;
                st.keep(1);
            }
            println!("{name}: {} tokens in {:.1} s", all.len() - ids.len(), t.elapsed().as_secs_f64());
            o += &format!("{name} {} {}\n", ids.len() - 1, all.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" "));
        }
        return std::fs::write(&out, o).map_err(|e| format!("{out}: {e}"));
    }
    let texts = lines(&texts.ok_or("--texts")?)?;
    let score = |en: &Nemo, windows: bool| -> Result<Vec<Vec<f32>>, String> {
        let mut all = vec![];
        for (_, t) in &texts {
            let (from, ids) = (t[0] as usize, &t[1..]);
            let mut st = en.new_state(ctx)?;
            if windows {
                for w in ids[..from].chunks(WIN) {
                    en.window(&mut st, w, Ask::default())?;
                    st.keep(w.len());
                }
            } else if from > 0 { en.read(&mut st, &ids[..from], chunk)?; }
            // the last token has no successor to score
            for w in ids[from..ids.len() - 1].chunks(WIN) {
                let g = en.window(&mut st, w, Ask { best: true, logits: true, ..Ask::default() })?;
                all.push(g.logits);
                st.keep(w.len());
            }
        }
        let n = all.len().div_ceil(20).max(1);
        std::thread::scope(|t| for c in all.chunks_mut(n) { t.spawn(|| c.iter_mut().for_each(|w| w.chunks_mut(V).for_each(logp))); });
        Ok(all)
    };
    let t = Instant::now();
    let trial = |n: &str| std::env::var("WM_TRIAL").map_or(Ok(()), |f| std::fs::write(&f, n).map_err(|e| format!("{f}: {e}")));
    trial("0")?;
    let base = score(&en, false)?;
    let next: Vec<Vec<usize>> = texts.iter().flat_map(|(_, t)| { let (from, ids) = (t[0] as usize, &t[1..]); (from..ids.len() - 1).collect::<Vec<_>>().chunks(WIN).map(|w| w.iter().map(|i| ids[i + 1] as usize).collect()).collect::<Vec<_>>() }).collect();
    println!("default: {} positions in {:.0} s", next.iter().map(|w| w.len()).sum::<usize>(), t.elapsed().as_secs_f64());
    let mut out: Vec<f32> = vec![];
    for set in sets.split(';') {
        let t = Instant::now();
        let (own, vars): (Vec<_>, Vec<_>) = set.split_whitespace().filter_map(|v| v.split_once('=')).partition(|v| v.0 == "TRIAL" || v.0 == "WINDOWS");
        let of = |k: &str| own.iter().find(|v| v.0 == k).map_or("0", |v| v.1);
        trial(of("TRIAL"))?;
        vars.iter().for_each(|(k, v)| std::env::set_var(k, v));
        if !vars.is_empty() { en.reload()? }
        let got = score(&en, of("WINDOWS") != "0")?;
        let mut pos: Vec<Vec<Pos>> = vec![vec![]; got.len()];
        let n = got.len().div_ceil(20).max(1);
        std::thread::scope(|t| for (((o, g), b), x) in pos.chunks_mut(n).zip(got.chunks(n)).zip(base.chunks(n)).zip(next.chunks(n)) {
            t.spawn(move || for (((o, g), b), x) in o.iter_mut().zip(g).zip(b).zip(x) {
                *o = x.iter().enumerate().map(|(r, &x)| compare(&b[r * V..][..V], &g[r * V..][..V], x)).collect();
            });
        });
        let pos: Vec<Pos> = pos.concat();
        println!("{}   ({:.0} s)", row(if set.trim().is_empty() { "the default again" } else { set.trim() }, &pos), t.elapsed().as_secs_f64());
        let (mut at, mut kinds): (usize, Vec<(String, Vec<Pos>)>) = (0, vec![]);
        for (name, t) in &texts {
            let n = t.len() - 2 - t[0] as usize;
            let kind = name.split('-').next().unwrap().to_string();
            match kinds.iter_mut().find(|k| k.0 == kind) { Some(k) => k.1.extend(&pos[at..at + n]), None => kinds.push((kind, pos[at..at + n].to_vec())) }
            at += n;
        }
        for (k, v) in &kinds { println!("    {}", row(k, v)) }
        out.extend(pos.iter().flat_map(|p| [p.kl as f32, p.nll as f32, p.nll0 as f32]));
        vars.iter().for_each(|(k, _)| std::env::remove_var(k));
        if !vars.is_empty() && sets.split(';').last() != Some(set) && sets.split(';').skip_while(|s| *s != set).nth(1).is_some_and(|s| s.trim().is_empty()) { en.reload()? }
    }
    if let Some(p) = dump { std::fs::write(&p, out.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).map_err(|e| format!("{p}: {e}"))? }
    Ok(())
}
