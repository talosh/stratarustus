//! strata-wm: the stratarustus CLI (M2). Subcommands: inspect-model, doctor.
use std::process::ExitCode;
use wm_core::gguf::GgufFile;
use wm_core::model::{Census, Qwen4Params};

const USAGE: &str = "usage:
  strata-wm inspect-model [--json] [--tensors] <file.gguf> [more shards...]
  strata-wm doctor";

fn gb(b: u64) -> String {
    format!("{:.2} GB", b as f64 / 1e9)
}

fn inspect(args: &[String]) -> Result<(), String> {
    let json = args.iter().any(|a| a == "--json");
    let list = args.iter().any(|a| a == "--tensors");
    let files: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
    if files.is_empty() {
        return Err(USAGE.into());
    }
    let mut census = Census::default();
    let mut params = None;
    let mut out_files = vec![];
    for p in files {
        let g = GgufFile::open(p).map_err(|e| format!("{p}: {e}"))?;
        if params.is_none()
            && g.meta_u64(&format!(
                "{}.block_count",
                g.meta_str("general.architecture").unwrap_or("")
            ))
            .is_some()
        {
            params = Some(Qwen4Params::from_gguf(&g)?);
        }
        let unsized_ = g.tensors.iter().filter(|t| !t.size_from_table).count();
        for t in &g.tensors {
            census.add(t);
        }
        if !json {
            println!(
                "{p}\n  GGUF v{}, {} tensors, {} metadata keys, data at {}, file {}{}",
                g.version,
                g.tensors.len(),
                g.metadata.len(),
                g.data_offset,
                gb(g.file_size),
                if unsized_ > 0 {
                    format!(", {unsized_} tensors sized by offset gap")
                } else {
                    String::new()
                }
            );
            if list {
                for t in &g.tensors {
                    println!(
                        "    {:48} {:>8} {:?} {}",
                        t.name,
                        t.type_name(),
                        t.dims,
                        t.size
                    );
                }
            }
        }
        out_files.push(serde_json::json!({
            "path": p, "version": g.version, "tensors": g.tensors.len(), "file_size": g.file_size,
            "data_offset": g.data_offset, "arch": g.meta_str("general.architecture"),
            "tensor_list": if list { serde_json::to_value(&g.tensors).unwrap() } else { serde_json::Value::Null },
        }));
    }
    if json {
        let v = serde_json::json!({ "files": out_files, "params": params, "census": census });
        println!("{}", serde_json::to_string_pretty(&v).unwrap());
        return Ok(());
    }
    if let Some(p) = &params {
        let n_full = p.recurrent.iter().filter(|r| !**r).count();
        println!(
            "\nqwen4 params: {} layers ({} recurrent GDN, {} full attention), hidden {}, hc x{} (rank {}), \
             heads {}/{} kv, head dim {}, experts {} top-{} ff {} + shared ff {}, ssm inner {} state {} groups {}, ple dim {}",
            p.n_layer, p.n_layer as usize - n_full, n_full, p.n_embd, p.hc_count, p.hc_low_rank, p.n_head, p.n_head_kv,
            p.head_dim_k, p.n_expert, p.n_expert_used, p.expert_ff, p.shared_ff, p.ssm_inner, p.ssm_state, p.ssm_groups, p.ple_dim
        );
    }
    println!(
        "\nbytes by component (all files): total {} in {} tensors",
        gb(census.total_bytes),
        census.total_tensors
    );
    for (c, types) in &census.by_component {
        let tot: u64 = types.values().map(|v| v.1).sum();
        let ts: Vec<String> = types
            .iter()
            .map(|(t, (n, b))| format!("{t} x{n} {}", gb(*b)))
            .collect();
        println!("  {:18} {:>10}   {}", c, gb(tot), ts.join(", "));
    }
    Ok(())
}

fn doctor() -> Result<(), String> {
    let cpu = std::fs::read_to_string("/proc/cpuinfo").map_err(|e| e.to_string())?;
    let flags = cpu.lines().find(|l| l.starts_with("flags")).unwrap_or("");
    let has = |f: &str| flags.split_whitespace().any(|x| x == f);
    let model = cpu
        .lines()
        .find(|l| l.starts_with("model name"))
        .unwrap_or("?");
    let n = cpu.lines().filter(|l| l.starts_with("processor")).count();
    println!(
        "cpu: {} x {}",
        n,
        model.split(':').nth(1).unwrap_or("?").trim()
    );
    for f in ["sse4_2", "ssse3", "popcnt", "avx", "avx2", "fma", "f16c"] {
        println!("  {f:7} {}", if has(f) { "yes" } else { "no" });
    }
    println!("  built for: target-cpu=westmere (.cargo/config.toml)");
    if !has("sse4_2") {
        return Err("this binary needs SSE4.2".into());
    }
    match std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,name,pci.bus_id,memory.total,memory.used,clocks.max.sm",
            "--format=csv,noheader",
        ])
        .output()
    {
        Ok(o) if o.status.success() => {
            println!("gpus:");
            for l in String::from_utf8_lossy(&o.stdout).lines() {
                println!("  {l}");
            }
        }
        _ => println!("gpus: nvidia-smi not available"),
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let r = match args.first().map(String::as_str) {
        Some("inspect-model") => inspect(&args[1..]),
        Some("doctor") => doctor(),
        _ => Err(USAGE.into()),
    };
    match r {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
