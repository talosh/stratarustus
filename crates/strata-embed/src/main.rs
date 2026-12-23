//! strata-embed: serve | check | bench | tokenize. See docs/EMBED.md.
mod config;
mod server;

use config::Config;
use std::sync::Arc;
use std::time::Instant;
use strata_embed::cpu::{cosine, Cpu};
use strata_embed::gpu::{Act, Gpu, Weights};
use strata_embed::model::Model;
use strata_embed::service::Service;

const USAGE: &str = "usage:
  strata-embed serve    [--config FILE] [--listen ADDR] [--model GGUF] [--gpu N] [--act x2|int8|f32] [--weights q8|q4]
                        [--backend cuda|cpu] [--residency on-demand|resident] [--idle-release SECS]
                        [--max-batch-tokens N] [--min-free-mib N] [--cpu-threads N] [--no-cpu-fallback]
  strata-embed check    [--config FILE] [--model GGUF] [--gpu N]      GPU modes vs the CPU reference
  strata-embed bench    [--config FILE] [--model GGUF] [--gpu N] [--reps N] [--out FILE.jsonl]
  strata-embed tokenize [--model GGUF] TEXT";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let code = match run(&args) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("strata-embed: {e}");
            1
        }
    };
    std::process::exit(code);
}

fn take_flag(rest: &mut Vec<String>, name: &str) -> Option<String> {
    let i = rest.iter().position(|a| a == name)?;
    if i + 1 >= rest.len() {
        return None;
    }
    let v = rest.remove(i + 1);
    rest.remove(i);
    Some(v)
}

fn run(args: &[String]) -> Result<(), String> {
    let Some(cmd) = args.first() else { return Err(USAGE.into()) };
    let mut rest: Vec<String> = args[1..].to_vec();
    let cfg_path = take_flag(&mut rest, "--config");
    let mut cfg = Config::load(cfg_path.as_deref())?;
    let mut rest = cfg.apply_args(&rest)?;
    if cmd == "serve" && !cfg.enabled {
        eprintln!("strata-embed: disabled in the configuration (enabled = false); exiting");
        return Ok(());
    }
    // Hide every other card from the CUDA runtime before it initialises, so the service never touches
    // them (cudart otherwise maps a little memory on each visible device). `device.gpu` is the physical card.
    // An explicit CUDA_VISIBLE_DEVICES (the unit's override) is respected: the card is looked up in its list, and a list of
    // one card is the card the operator pinned, whatever `gpu` says.
    if cfg.device.backend == "cuda" {
        match std::env::var("CUDA_VISIBLE_DEVICES") {
            Err(_) => {
                std::env::set_var("CUDA_VISIBLE_DEVICES", cfg.device.gpu.to_string());
                eprintln!("[embed] CUDA_VISIBLE_DEVICES={}", cfg.device.gpu);
                cfg.gpu_label = Some(cfg.device.gpu.to_string());
                cfg.device.gpu = 0;
            }
            Ok(list) => {
                let ids: Vec<&str> = list.split(',').map(str::trim).filter(|x| !x.is_empty()).collect();
                let wanted = cfg.device.gpu.to_string();
                let (index, label) = match ids.iter().position(|x| *x == wanted) {
                    Some(i) => (i as i32, wanted.clone()),
                    None if ids.len() == 1 => (0, ids[0].to_string()),
                    None if !ids.is_empty() && (cfg.device.gpu as usize) < ids.len() && ids.iter().any(|x| x.parse::<u32>().is_err()) => {
                        (cfg.device.gpu, ids[cfg.device.gpu as usize].to_string()) // UUID entries: `gpu` is an index into the list
                    }
                    None => {
                        return Err(format!(
                            "device.gpu = {} is not in CUDA_VISIBLE_DEVICES={list:?}: name a card from that list, or unset the variable",
                            cfg.device.gpu
                        )
                        .into())
                    }
                };
                eprintln!("[embed] CUDA_VISIBLE_DEVICES={list}: using visible device {index} (card {label})");
                cfg.gpu_label = Some(label);
                cfg.device.gpu = index;
            }
        }
    }
    let t0 = Instant::now();
    let model = Model::load(std::path::Path::new(&cfg.model.path), cfg.pooling()?)?;
    eprintln!(
        "[embed] {}: {} layers, hidden {}, {} heads, ctx {}, pooling {:?}; loaded in {:.0} ms",
        model.name,
        model.hp.n_layer,
        model.hp.hidden,
        model.hp.heads,
        model.hp.ctx,
        model.hp.pooling,
        t0.elapsed().as_secs_f64() * 1e3
    );
    let model = Arc::new(model);
    match cmd.as_str() {
        "serve" => {
            if !rest.is_empty() {
                return Err(format!("unknown arguments {rest:?}\n{USAGE}"));
            }
            let opt = cfg.options(model.hp.ctx)?;
            eprintln!("[embed] {opt:?}");
            let svc = Service::start(model, opt);
            server::run(cfg, svc)
        }
        "tokenize" => {
            let text = rest.join(" ");
            let (ids, cut) = model.tok.encode(&text, model.hp.ctx);
            println!("{ids:?}{}", if cut { " (truncated)" } else { "" });
            Ok(())
        }
        "check" => check(&model, &cfg),
        "bench" => {
            let reps = take_flag(&mut rest, "--reps").map(|v| v.parse().unwrap_or(5)).unwrap_or(5);
            let out = take_flag(&mut rest, "--out");
            bench(&model, &cfg, reps, out)
        }
        _ => Err(USAGE.into()),
    }
}

/// Fixed corpus: short queries, prose, code, Unicode, and ~500-token chunks.
fn corpus() -> Vec<String> {
    let mut v: Vec<String> = [
        "hello",
        "What is the capital of France?",
        "Paris is the capital and largest city of France.",
        "The strata engine streams experts from pinned host memory while two Quadro cards hold the KV cache.",
        "fn main() { let x: Vec<u32> = (0..10).collect(); println!(\"{:?}\", x); }",
        "Café naïve résumé — Ünïcödé façade, 東京は日本の首都です。 Привет, мир! 🙂",
        "def train(model, loader):\n    for x, y in loader:\n        loss = model(x).sub(y).pow(2).mean()\n        loss.backward()",
        "Remember: the owner prefers interleaved A/B runs with raw data under bench/runs.",
        "I like my coffee black, no sugar.",
        "SELECT id, content FROM memories WHERE kind = 'feedback' ORDER BY updated_at DESC LIMIT 8;",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    let para = "The embedding service runs beside the language model and turns each conversation chunk into a vector. \
                Retrieval later compares a query vector against the stored ones by cosine similarity, then mixes the \
                result with full-text search. Chunks are about five hundred tokens with a fifty token overlap. ";
    for k in 1..=3 {
        v.push(para.repeat(4 * k));
    }
    v
}

fn check(m: &Model, cfg: &Config) -> Result<(), String> {
    let texts = corpus();
    let seqs: Vec<Vec<u32>> = texts.iter().map(|t| m.tok.encode(t, m.hp.ctx).0).collect();
    let n_tok: usize = seqs.iter().map(Vec::len).sum();
    let t0 = Instant::now();
    let refv = Cpu { threads: cfg.device.cpu_threads.max(4) }.embed(m, &seqs, true);
    eprintln!("[check] CPU reference: {} inputs, {n_tok} tokens in {:.2} s", seqs.len(), t0.elapsed().as_secs_f64());
    // semantic sanity on the reference: related pairs must outrank unrelated ones
    let s_rel = cosine(&refv[1], &refv[2]);
    let s_unrel = cosine(&refv[1], &refv[8]);
    println!("reference: cos(capital question, Paris answer) = {s_rel:.4}, cos(capital question, coffee) = {s_unrel:.4}");
    if s_rel <= s_unrel {
        return Err("reference failed the sanity ranking".into());
    }
    let mut worst_all = 1.0f64;
    for (act, wf) in [(Act::F32, Weights::Q8), (Act::X2, Weights::Q8), (Act::Int8, Weights::Q8), (Act::X2, Weights::Q4), (Act::Int8, Weights::Q4)] {
        let mut g = Gpu::new(m, cfg.device.gpu, act, wf, 2048.max(m.hp.ctx), 64, 0)?;
        let mut cos = Vec::new();
        let mut vs = Vec::new();
        // one pass per input and one packed pass, to cover both layouts
        for (i, s) in seqs.iter().enumerate() {
            let v = g.embed(m, std::slice::from_ref(s), true)?;
            cos.push(cosine(&v[0], &refv[i]));
            vs.push(v[0].clone());
        }
        let short: Vec<Vec<u32>> = seqs[..10].to_vec();
        let packed = g.embed(m, &short, true)?;
        let mut packed_max = 0f64;
        for (i, v) in packed.iter().enumerate() {
            let single = g.embed(m, std::slice::from_ref(&seqs[i]), true)?;
            packed_max = packed_max.max(v.iter().zip(&single[0]).map(|(a, b)| (a - b).abs() as f64).fold(0.0, f64::max));
        }
        drop(g);
        let worst = cos.iter().cloned().fold(1.0, f64::min);
        let mean = cos.iter().sum::<f64>() / cos.len() as f64;
        if wf == Weights::Q8 && act != Act::Int8 {
            worst_all = worst_all.min(worst);
        }
        // ranking sanity in every mode
        let (rel, unrel) = (cosine(&vs[1], &vs[2]), cosine(&vs[1], &vs[8]));
        if rel <= unrel {
            return Err(format!("{} / {}: failed the sanity ranking", act.name(), wf.name()));
        }
        println!(
            "{:5} {:2}: cos vs reference min {:.7} mean {:.7} (1-cos max {:.2e}); packed vs single max |diff| {:.1e}",
            act.name(),
            wf.name(),
            worst,
            mean,
            1.0 - worst,
            packed_max
        );
    }
    // thresholds (CORRECTNESS.md): f32 and x2 must match the reference to 1 - cos <= 1e-4
    if worst_all < 1.0 - 1e-4 {
        return Err(format!("accuracy check failed: min cos {worst_all:.7}"));
    }
    Ok(())
}

fn process_vram_mib() -> Option<u64> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    let me = std::process::id().to_string();
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| l.split_once(','))
        .find(|(p, _)| p.trim() == me)
        .and_then(|(_, v)| v.trim().parse().ok())
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// Interleaved rounds over the activation modes: load (cold context), process VRAM, query latency
/// (one ~20-token input, what llama-chat embeds per turn) and chunk throughput (8 x ~500 tokens).
fn bench(m: &Model, cfg: &Config, reps: usize, out: Option<String>) -> Result<(), String> {
    let words = "the strata engine loads experts into page locked memory and streams the rest from the ssd \
                 while two quadro cards hold the hot experts and the kv cache for a long context window \
                 train jobs evict the model when they need vram and the guard revives it later on"
        .split(' ')
        .collect::<Vec<_>>();
    let mut rng = 1u64;
    let mut text = |n: usize| {
        (0..n)
            .map(|_| {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                words[(rng >> 33) as usize % words.len()]
            })
            .collect::<Vec<_>>()
            .join(" ")
    };
    let query = m.tok.encode(&text(15), 512).0;
    let chunks: Vec<Vec<u32>> = (0..8).map(|_| m.tok.encode(&text(380), 512).0).collect();
    let chunk_tok: usize = chunks.iter().map(Vec::len).sum();
    let mut lines = Vec::new();
    let max_t = cfg.device.max_batch_tokens.max(m.hp.ctx);
    for rep in 0..reps {
        for (act, wf) in [(Act::X2, Weights::Q8), (Act::Int8, Weights::Q8), (Act::F32, Weights::Q8), (Act::X2, Weights::Q4), (Act::Int8, Weights::Q4)] {
            let t0 = Instant::now();
            let mut g = Gpu::new(m, cfg.device.gpu, act, wf, max_t, 64, 0)?;
            g.embed(m, std::slice::from_ref(&query), true)?; // first launch
            let load_ms = t0.elapsed().as_secs_f64() * 1e3;
            let vram = process_vram_mib();
            let mut q = Vec::new();
            for _ in 0..30 {
                let t = Instant::now();
                g.embed(m, std::slice::from_ref(&query), true)?;
                q.push(t.elapsed().as_secs_f64() * 1e3);
            }
            let mut b = Vec::new();
            for _ in 0..5 {
                let t = Instant::now();
                // passes of at most max_t rows, as the service splits them
                let mut i = 0;
                while i < chunks.len() {
                    let mut j = i;
                    let mut n = 0;
                    while j < chunks.len() && n + chunks[j].len() <= max_t {
                        n += chunks[j].len();
                        j += 1;
                    }
                    g.embed(m, &chunks[i..j], true)?;
                    i = j;
                }
                b.push(t.elapsed().as_secs_f64() * 1e3);
            }
            let (arena, weights) = (g.arena_bytes, g.weight_bytes);
            drop(g);
            let line = format!(
                "{{\"rep\":{rep},\"act\":\"{}\",\"weights\":\"{}\",\"gpu\":{},\"max_batch_tokens\":{max_t},\"load_ms\":{load_ms:.1},\"vram_process_mib\":{},\"arena_mib\":{:.2},\"weights_mib\":{:.2},\"query_tokens\":{},\"query_ms_median\":{:.3},\"query_ms_min\":{:.3},\"batch_tokens\":{chunk_tok},\"batch_ms_median\":{:.2},\"batch_tok_per_s\":{:.0}}}",
                act.name(),
                wf.name(),
                {
                    // the physical card (numeric as before; quoted when it is a UUID)
                    let label = cfg.gpu_label.clone().unwrap_or_else(|| cfg.device.gpu.to_string());
                    if label.parse::<u32>().is_ok() { label } else { format!("\"{label}\"") }
                },
                vram.map(|v| v.to_string()).unwrap_or("null".into()),
                arena as f64 / 1048576.0,
                weights as f64 / 1048576.0,
                query.len(),
                median(q.clone()),
                q.iter().cloned().fold(f64::MAX, f64::min),
                median(b.clone()),
                chunk_tok as f64 / (median(b) / 1e3)
            );
            println!("{line}");
            lines.push(line);
        }
    }
    if let Some(p) = out {
        std::fs::write(&p, lines.join("\n") + "\n").map_err(|e| format!("{p}: {e}"))?;
    }
    Ok(())
}
