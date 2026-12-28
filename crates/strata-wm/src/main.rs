//! strata-wm: the stratarustus CLI (M2). Subcommands: inspect-model, tensor-stats, doctor, oracle-compare.
mod serve;
mod vision;
use std::process::ExitCode;
use wm_core::gguf::GgufFile;
use wm_core::model::{Census, Qwen4Params};

const USAGE: &str = "usage:
  strata-wm inspect-model [--json] [--tensors] [--meta] <file.gguf> [more shards...]
  strata-wm tensor-stats <file.gguf> <tensor-name>...   (F32 / F16 / BF16 tensors)
  strata-wm ref-forward <out-dir> (--tokens 1,2,3 | --tokens-file f) [--gpu <dev> | --gpus 0,1 [--split 21 | --tp]] [--no-taps] [--logits-from <pos>] <trunk.gguf> <ple-shard.gguf>
      forward token by token: the CPU reference (wm-ref), or the engine (wm-engine): --gpu = one card, experts
      streamed from the host (v0); --gpus = experts resident, layers split at --split over two cards;
      writes taps.bin + logits.bin (oracle formats) and routing.txt
      --prefill-prefixes 256,257,... with --gpus 0,1 --tp runs each prefix from fresh state and writes its final logits
      --score-tail K (with --gpus 0,1 --tp): chunked prefill of all but the last K+1 tokens, then K teacher-forced decode rows
  strata-wm generate (--tokens 1,2,3 | --tokens-file f) [--max-new 64] [--gpus 0,1 [--split 21 | --tp]] <trunk.gguf> <ple-shard.gguf>
      greedy decode on the engine (prompt fed token by token for now); prints the ids and ms per token
  strata-wm --serve [--gpus 0,1] [--max-context N] [--model-name S] <trunk.gguf> <ple-shard.gguf>
      Strata engine line protocol on stdin/stdout (upstream terminal/serve/server.py drives it)
  strata-wm doctor
  strata-wm oracle-compare <dumpA> <dumpB> [--json]";

fn gb(b: u64) -> String {
    format!("{:.2} GB", b as f64 / 1e9)
}

fn inspect(args: &[String]) -> Result<(), String> {
    let json = args.iter().any(|a| a == "--json");
    let list = args.iter().any(|a| a == "--tensors");
    let meta = args.iter().any(|a| a == "--meta");
    let files: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
    if files.is_empty() {
        return Err(USAGE.into());
    }
    let mut census = Census::default();
    let mut params = None;
    let mut out_files = vec![];
    for p in files {
        let g = GgufFile::open(p).map_err(|e| format!("{p}: {e}"))?;
        if meta {
            for (k, v) in &g.metadata {
                if k.starts_with("tokenizer.ggml.") && matches!(v, wm_core::gguf::Value::Array(a) if a.len() > 16) {
                    continue;
                }
                let s = serde_json::to_string(v).unwrap_or_default();
                let s = if s.len() > 200 { format!("{}... ({} chars)", &s[..200], s.len()) } else { s };
                println!("{k} = {s}");
            }
            continue;
        }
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

/// Compare two oracle dump directories (bench/oracle/dump.sh): per-layer tap drift and logits agreement,
/// over the positions both runs verified (last record per position).
fn oracle_compare(args: &[String]) -> Result<(), String> {
    use std::path::Path;
    use wm_core::oracle::{argmax, diff, Diff, Logits, Taps};
    let pos: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
    if pos.len() != 2 {
        return Err(USAGE.into());
    }
    let (a, b) = (Path::new(pos[0]), Path::new(pos[1]));
    let json = args.iter().any(|a| a == "--json");
    let ta = Taps::read(&a.join("taps.bin"))?;
    let tb = Taps::read(&b.join("taps.bin"))?;
    if ta.layers != tb.layers || ta.n_embd != tb.n_embd {
        return Err("the two dumps tapped different layers".into());
    }
    let common: Vec<i64> = ta
        .rows
        .keys()
        .filter(|p| tb.rows.contains_key(p))
        .copied()
        .collect();
    let mut tok_mismatch = 0;
    let mut per_layer = vec![
        Diff {
            cosine: 1.0,
            bit_identical: true,
            ..Default::default()
        };
        ta.layers.len()
    ];
    for p in &common {
        let (ka, ra) = &ta.rows[p];
        let (kb, rb) = &tb.rows[p];
        tok_mismatch += (ka != kb) as usize;
        for (i, w) in per_layer.iter_mut().enumerate() {
            let d = diff(ta.layer(ra, i), tb.layer(rb, i));
            w.max_abs = w.max_abs.max(d.max_abs);
            w.rel_l2 = w.rel_l2.max(d.rel_l2);
            w.cosine = w.cosine.min(d.cosine);
            w.bit_identical &= d.bit_identical;
            w.non_finite += d.non_finite;
        }
    }
    let la = Logits::read(&a.join("logits.bin"))?;
    let lb = Logits::read(&b.join("logits.bin"))?;
    let lpos: Vec<i64> = la
        .rows
        .keys()
        .filter(|p| lb.rows.contains_key(p))
        .copied()
        .collect();
    let rows: Vec<(i64, usize, usize, Diff)> = lpos
        .iter()
        .map(|p| {
            (
                *p,
                argmax(&la.rows[p]),
                argmax(&lb.rows[p]),
                diff(&la.rows[p], &lb.rows[p]),
            )
        })
        .collect();
    let agree = rows.iter().filter(|x| x.1 == x.2).count();
    let all_bits =
        per_layer.iter().all(|d| d.bit_identical) && rows.iter().all(|r| r.3.bit_identical);
    if json {
        let v = serde_json::json!({
            "tap_positions": common.len(), "tap_records": [ta.records, tb.records], "input_token_mismatch": tok_mismatch,
            "tap_layers": ta.layers, "layers": per_layer, "logit_positions": lpos.len(),
            "logit_windows": [la.windows, lb.windows], "argmax_agree": agree, "bit_identical": all_bits,
            "rows": rows.iter().map(|(p, x, y, d)| serde_json::json!({"pos": p, "argmax_a": x, "argmax_b": y, "diff": d})).collect::<Vec<_>>(),
        });
        println!("{}", serde_json::to_string_pretty(&v).unwrap());
        return Ok(());
    }
    println!(
        "taps: {} common positions ({} / {} records), input tokens differ at {tok_mismatch}; worst over positions:",
        common.len(), ta.records, tb.records
    );
    println!("  layer   bit-identical   max |a-b|      rel L2      cosine");
    for (l, d) in ta.layers.iter().zip(&per_layer) {
        println!(
            "  {:>5}   {:>13}   {:>10.3e}   {:>9.3e}   {:.9}",
            l, d.bit_identical, d.max_abs, d.rel_l2, d.cosine
        );
    }
    println!(
        "logits: {} common positions ({} / {} windows), argmax agrees on {agree}/{}",
        lpos.len(),
        la.windows,
        lb.windows,
        lpos.len()
    );
    for (p, x, y, d) in &rows {
        println!(
            "  pos {p:>5}: argmax {x} / {y}  max |a-b| {:.3e}  rel L2 {:.3e}  bit-identical {}",
            d.max_abs, d.rel_l2, d.bit_identical
        );
    }
    println!(
        "verdict: {}",
        if all_bits {
            "BIT-IDENTICAL"
        } else if agree == rows.len() {
            "argmax-equal, not bit-identical"
        } else {
            "DIVERGED"
        }
    );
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

/// Mean / min / max / first values of small float tensors, e.g. to see whether a converter folded `+1` into a norm gamma.
fn tensor_stats(args: &[String]) -> Result<(), String> {
    let (file, names) = args.split_first().ok_or(USAGE)?;
    let g = GgufFile::open(file).map_err(|e| e.to_string())?;
    for name in names {
        let t = g.tensor(name).ok_or(format!("{name}: no such tensor"))?;
        let b = g.tensor_data(t);
        let v: Vec<f32> = match t.type_id {
            0 => b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            1 => b.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
            30 => b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
            _ => return Err(format!("{name}: type {} not supported (F32/F16/BF16 only)", t.type_name())),
        };
        let n = v.len().max(1) as f64;
        let mean = v.iter().map(|&x| x as f64).sum::<f64>() / n;
        let (mn, mx) = v.iter().fold((f32::MAX, f32::MIN), |(a, b), &x| (a.min(x), b.max(x)));
        let head: Vec<String> = v.iter().take(4).map(|x| format!("{x:.4}")).collect();
        println!("{name:40} {:5} {:?} mean {mean:.4} min {mn:.4} max {mx:.4} first [{}]", t.type_name(), t.dims, head.join(", "));
    }
    Ok(())
}

/// PP-14 (weight mixture ranking): `expert-delta <base.gguf> <donor.gguf> <out.bin> [layers]`: for each layer's routed
/// expert down projection (`blk.L.ffn_down_exps.weight`, [n_exp][dim][ff]), the per-(expert, input channel) squared
/// column norm of (donor - base) and of base, dequantised in f64 accumulation. out.bin: u32 L, n_exp, ff, then for each
/// layer f64 delta[n_exp][ff] and f64 base[n_exp][ff]. With a calibration second moment E[w^2 a_i^2] per channel,
/// sum_i delta[e][i] E[...] estimates E||(donor - base) a||^2 per expert under a diagonal activation model.
fn expert_delta(args: &[String]) -> Result<(), String> {
    use std::io::Write;
    if args.len() < 3 {
        return Err("expert-delta <base.gguf> <donor.gguf> <out.bin> [n_layers]".into());
    }
    let (ga, gb) = (GgufFile::open(&args[0]).map_err(|e| e.to_string())?, GgufFile::open(&args[1]).map_err(|e| e.to_string())?);
    let nl: usize = args.get(3).map_or(40, |v| v.parse().unwrap_or(40));
    let mut out = std::io::BufWriter::new(std::fs::File::create(&args[2]).map_err(|e| e.to_string())?);
    let mut hdr = false;
    for l in 0..nl {
        let name = format!("blk.{l}.ffn_down_exps.weight");
        let (ta, tb) = (ga.tensor(&name).ok_or(format!("base: no {name}"))?, gb.tensor(&name).ok_or(format!("donor: no {name}"))?);
        if ta.dims != tb.dims || ta.dims.len() != 3 {
            return Err(format!("{name}: dims {:?} vs {:?}", ta.dims, tb.dims));
        }
        let (ff, dim, ne) = (ta.dims[0] as usize, ta.dims[1] as usize, ta.dims[2] as usize);
        if !hdr {
            for v in [nl as u32, ne as u32, ff as u32] {
                out.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
            }
            hdr = true;
        }
        let (ba, bb) = (ga.tensor_data(ta), gb.tensor_data(tb));
        let (ra, rb) = (wm_cpu::dequant::row_bytes(ta.type_id, ff), wm_cpu::dequant::row_bytes(tb.type_id, ff));
        let nth = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8);
        let mut delta = vec![0f64; ne * ff];
        let mut base = vec![0f64; ne * ff];
        std::thread::scope(|s| {
            for (ci, (dch, bch)) in delta.chunks_mut(ff * ne.div_ceil(nth)).zip(base.chunks_mut(ff * ne.div_ceil(nth))).enumerate() {
                s.spawn(move || {
                    let e0 = ci * ne.div_ceil(nth);
                    let (mut xa, mut xb) = (vec![0f32; ff], vec![0f32; ff]);
                    for (k, (de, be)) in dch.chunks_mut(ff).zip(bch.chunks_mut(ff)).enumerate() {
                        let e = e0 + k;
                        for r in 0..dim {
                            let row = e * dim + r;
                            wm_cpu::dequant::dequant_row(ta.type_id, &ba[row * ra..(row + 1) * ra], &mut xa);
                            wm_cpu::dequant::dequant_row(tb.type_id, &bb[row * rb..(row + 1) * rb], &mut xb);
                            for i in 0..ff {
                                let d = (xb[i] - xa[i]) as f64;
                                de[i] += d * d;
                                be[i] += (xa[i] as f64) * (xa[i] as f64);
                            }
                        }
                    }
                });
            }
        });
        for v in delta.iter().chain(&base) {
            out.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        let (sd, sb): (f64, f64) = (delta.iter().sum(), base.iter().sum());
        eprintln!("layer {l:2}: {} -> {}: ||delta||^2 / ||base||^2 = {:.3e}", ta.type_name(), tb.type_name(), sd / sb);
    }
    out.flush().map_err(|e| e.to_string())
}

/// PP-16 (zero-byte Q6_K refit): `q6-refit <q6.gguf> <target.gguf> <out.patch> <layer> <expert> <calib files...>`.
/// For every row of that expert's routed down projection, every Q6_K sub-block (16 weights, one int8 scale under the
/// block's fixed f16 d) is re-chosen to minimise the calibration-weighted error against the target (BF16) values:
/// sum_i M_i (x_i - d s q_i)^2 with M_i = E[w^2 a_i^2] (WM_CALIB_MOE sums, plus 1e-3 of the row's mean so no weight
/// is free), searching all 255 non-zero scales with round-to-nearest levels and keeping the original encoding when it
/// is better. Same bytes per block. out.patch: "Q6PATCH1", then records u32 layer, u32 kind (0 = ffn_down_exps),
/// u64 block byte offset in the tensor, 210 bytes.
fn q6_refit(args: &[String]) -> Result<(), String> {
    use std::io::Write;
    if args.len() < 6 {
        return Err("q6-refit <q6.gguf> <target.gguf> <out.patch> <layer> <expert> <calib files...>".into());
    }
    let (ga, gt) = (GgufFile::open(&args[0]).map_err(|e| e.to_string())?, GgufFile::open(&args[1]).map_err(|e| e.to_string())?);
    let (l, ex): (usize, usize) = (args[3].parse().map_err(|_| "layer")?, args[4].parse().map_err(|_| "expert")?);
    let name = format!("blk.{l}.ffn_down_exps.weight");
    let (ta, tt) = (ga.tensor(&name).ok_or("q6: no tensor")?, gt.tensor(&name).ok_or("target: no tensor")?);
    if ta.type_id != wm_cpu::dequant::Q6_K || ta.dims != tt.dims {
        return Err(format!("{name}: types {} / {}, dims {:?} / {:?}", ta.type_name(), tt.type_name(), ta.dims, tt.dims));
    }
    let (ff, dim) = (ta.dims[0] as usize, ta.dims[1] as usize);
    // calibration moments of this (layer, expert)
    let mut m = vec![0f64; ff];
    for f in &args[5..] {
        let b = std::fs::read(f).map_err(|e| format!("{f}: {e}"))?;
        let u = |i: usize| u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap()) as usize;
        let (cl, cne, cff) = (u(0), u(1), u(2));
        if cff != ff || l >= cl || ex >= cne {
            return Err(format!("{f}: calibration shape {cl} x {cne} x {cff}"));
        }
        let o = 12 + 8 * ((l * cne + ex) * cff);
        for i in 0..ff {
            m[i] += f64::from_le_bytes(b[o + 8 * i..o + 8 * i + 8].try_into().unwrap());
        }
    }
    let mean = m.iter().sum::<f64>() / ff as f64;
    let lam: Vec<f64> = m.iter().map(|&v| v + 1e-3 * mean).collect();
    let (ba, bt) = (ga.tensor_data(ta), gt.tensor_data(tt));
    let (ra, rt) = (wm_cpu::dequant::row_bytes(ta.type_id, ff), wm_cpu::dequant::row_bytes(tt.type_id, ff));
    let mut out = std::io::BufWriter::new(std::fs::File::create(&args[2]).map_err(|e| e.to_string())?);
    out.write_all(b"Q6PATCH1").map_err(|e| e.to_string())?;
    let (mut e0, mut e1, mut u0, mut u1, mut changed) = (0f64, 0f64, 0f64, 0f64, 0usize);
    let hot = (0..ff).max_by(|&a, &b| m[a].partial_cmp(&m[b]).unwrap()).unwrap();
    let (mut h0, mut h1) = (0f64, 0f64);
    let hot_only = std::env::var("Q6_REFIT_SCOPE").as_deref() == Ok("hot");
    let neigh_max: Option<f64> = std::env::var("Q6_REFIT_NEIGH_MAX").ok().and_then(|v| v.parse().ok());
    let mut x = vec![0f32; ff];
    for r in 0..dim {
        let row = ex * dim + r;
        wm_cpu::dequant::dequant_row(tt.type_id, &bt[row * rt..(row + 1) * rt], &mut x);
        for blk in 0..ff / 256 {
            let off = row * ra + blk * 210;
            let mut b: [u8; 210] = ba[off..off + 210].try_into().unwrap();
            let d = wm_cpu::q8_0::f16_to_f32(u16::from_le_bytes([b[208], b[209]]));
            let getq = |b: &[u8; 210], n: usize| -> i32 {
                let (h, j, li) = (n / 128, (n % 128) / 32, n % 32);
                let lo = (b[64 * h + 32 * (j & 1) + li] >> (4 * (j >> 1))) & 15;
                let hi = (b[128 + 32 * h + li] >> (2 * j)) & 3;
                (lo | (hi << 4)) as i32 - 32
            };
            let setq = |b: &mut [u8; 210], n: usize, q: i32| {
                let v = (q + 32) as u8;
                let (h, j, li) = (n / 128, (n % 128) / 32, n % 32);
                let i = 64 * h + 32 * (j & 1) + li;
                let sh = 4 * (j >> 1);
                b[i] = (b[i] & !(15 << sh)) | ((v & 15) << sh);
                let k = 128 + 32 * h + li;
                b[k] = (b[k] & !(3 << (2 * j))) | (((v >> 4) & 3) << (2 * j));
            };
            let mut any = false;
            for sb in 0..16 {
                let n0 = 256 * blk + 16 * sb;
                // `Q6_REFIT_SCOPE=hot` (surgical): only the sub-block holding the hottest channel
                if hot_only && !(n0 <= hot && hot < n0 + 16) {
                    continue;
                }
                let err = |s: i32, qs: &[i32]| -> (f64, f64) {
                    let mut w = 0f64;
                    let mut u = 0f64;
                    for i in 0..16 {
                        let dv = x[n0 + i] as f64 - d as f64 * s as f64 * qs[i] as f64;
                        w += lam[n0 + i] * dv * dv;
                        u += dv * dv;
                    }
                    (w, u)
                };
                let s0 = b[192 + sb] as i8 as i32;
                let q0: Vec<i32> = (0..16).map(|i| getq(&b, 16 * sb + i)).collect();
                let (w0, uu0) = err(s0, &q0);
                // `Q6_REFIT_NEIGH_MAX=<f>`: candidates may not raise the unweighted error of the sub-block's other
                // weights (all but the hottest channel) above f times the original's
                let neigh = |s: i32, qs: &[i32]| -> f64 {
                    (0..16).filter(|&i| n0 + i != hot).map(|i| (x[n0 + i] as f64 - d as f64 * s as f64 * qs[i] as f64).powi(2)).sum()
                };
                let cap = neigh_max.map(|f| f * neigh(s0, &q0));
                let mut best = (w0, s0, q0.clone());
                for s in -128..=127i32 {
                    if s == 0 || d == 0.0 {
                        continue;
                    }
                    let st = d as f64 * s as f64;
                    let qs: Vec<i32> = (0..16).map(|i| ((x[n0 + i] as f64 / st).round() as i32).clamp(-32, 31)).collect();
                    let (w, _) = err(s, &qs);
                    if cap.is_some_and(|c| neigh(s, &qs) > c) {
                        continue;
                    }
                    if w < best.0 {
                        best = (w, s, qs);
                    }
                }
                let (_, uu1) = err(best.1, &best.2);
                e0 += w0;
                e1 += best.0;
                u0 += uu0;
                u1 += uu1;
                if n0 <= hot && hot < n0 + 16 {
                    let i = hot - n0;
                    h0 += (x[hot] as f64 - d as f64 * s0 as f64 * q0[i] as f64).powi(2);
                    h1 += (x[hot] as f64 - d as f64 * best.1 as f64 * best.2[i] as f64).powi(2);
                }
                if best.1 != s0 || best.2 != q0 {
                    any = true;
                    b[192 + sb] = best.1 as i8 as u8;
                    for i in 0..16 {
                        setq(&mut b, 16 * sb + i, best.2[i]);
                    }
                }
            }
            if any {
                changed += 1;
                out.write_all(&(l as u32).to_le_bytes()).map_err(|e| e.to_string())?;
                out.write_all(&0u32.to_le_bytes()).map_err(|e| e.to_string())?;
                out.write_all(&(off as u64).to_le_bytes()).map_err(|e| e.to_string())?;
                out.write_all(&b).map_err(|e| e.to_string())?;
            }
        }
    }
    out.flush().map_err(|e| e.to_string())?;
    let scope = format!("{}{}", if hot_only { "hot" } else { "all" }, neigh_max.map_or(String::new(), |f| format!(", neighbours <= {f}x")));
    eprintln!("[scope {scope}] layer {l} expert {ex}: {changed} of {} blocks re-encoded; calibration-weighted error vs target (refit sub-blocks) {e0:.4e} -> {e1:.4e} ({:+.1}%); unweighted {u0:.4e} -> {u1:.4e} ({:+.1}%); hottest channel {hot} (M share {:.4}): column error {h0:.4e} -> {h1:.4e}",
        dim * ff / 256, 100.0 * (e1 / e0 - 1.0), 100.0 * (u1 / u0 - 1.0), m[hot] / m.iter().sum::<f64>());
    Ok(())
}

fn f16_to_f32(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 0x1f) as i32, (h & 0x3ff) as f32);
    let v = match e {
        0 => m * 2f32.powi(-24),
        31 => if m == 0.0 { f32::INFINITY } else { f32::NAN },
        _ => (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    };
    if s == 1 { -v } else { v }
}

fn write_logit_row(mut out: impl std::io::Write, position: usize, logits: &[f32]) -> std::io::Result<()> {
    for v in [0x53474F4C, 1, logits.len() as i32, position as i32] {
        out.write_all(&v.to_le_bytes())?;
    }
    out.write_all(&(position as i64).to_le_bytes())?;
    for logit in logits {
        out.write_all(&logit.to_le_bytes())?;
    }
    Ok(())
}

fn ref_forward(args: &[String]) -> Result<(), String> {
    use std::io::Write;
    let mut toks: Option<String> = None;
    let mut gpu: Option<i32> = None;
    let mut gpus: Option<Vec<i32>> = None;
    let mut split = 21usize;
    let mut no_taps = false;
    let mut tp = false;
    let mut prefill_prefixes: Option<Vec<usize>> = None;
    let mut score_tail: Option<usize> = None;
    let mut logits_from = 0usize;
    let mut pos = vec![];
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--tokens" => {
                toks = args.get(i + 1).cloned();
                i += 1;
            }
            "--gpu" => {
                gpu = Some(args.get(i + 1).ok_or(USAGE)?.parse().map_err(|_| "--gpu <device>")?);
                i += 1;
            }
            "--gpus" => {
                gpus = Some(
                    args.get(i + 1).ok_or(USAGE)?.split(',').map(|d| d.parse().map_err(|_| "--gpus 0,1")).collect::<Result<_, _>>()?,
                );
                i += 1;
            }
            "--split" => {
                split = args.get(i + 1).ok_or(USAGE)?.parse().map_err(|_| "--split <first layer of card 2>")?;
                i += 1;
            }
            "--no-taps" => no_taps = true,
            "--tp" => tp = true,
            "--prefill-prefixes" => {
                let lengths = args.get(i + 1).ok_or("--prefill-prefixes needs comma-separated lengths")?;
                prefill_prefixes = Some(
                    lengths.split(',').map(|n| n.parse().map_err(|_| format!("invalid prefix length {n:?}"))).collect::<Result<_, _>>()?,
                );
                i += 1;
            }
            "--score-tail" => {
                score_tail = Some(args.get(i + 1).ok_or(USAGE)?.parse().map_err(|_| "--score-tail <positions>")?);
                i += 1;
            }
            "--logits-from" => {
                logits_from = args.get(i + 1).ok_or(USAGE)?.parse().map_err(|_| "--logits-from <position>")?;
                i += 1;
            }
            "--tokens-file" => {
                let f = args.get(i + 1).ok_or(USAGE)?;
                toks = Some(std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?);
                i += 1;
            }
            a => pos.push(a.to_string()),
        }
        i += 1;
    }
    let tokens: Vec<u32> = toks
        .ok_or(USAGE)?
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().map_err(|e| format!("token {s}: {e}")))
        .collect::<Result<_, _>>()?;
    if score_tail.is_some() && (!tp || !matches!(gpus.as_deref(), Some([_, _]))) {
        return Err("--score-tail needs --gpus a,b --tp".into());
    }
    if let Some(prefixes) = &mut prefill_prefixes {
        if !tp || !matches!(gpus.as_deref(), Some([_, _])) {
            return Err("--prefill-prefixes needs --gpus a,b --tp".into());
        }
        let max_prefix = tokens.len().min(std::env::var("WM_MAX_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(wm_cuda::ATTN_MAX_CTX));
        if prefixes.iter().any(|&n| n == 0 || n > max_prefix) {
            return Err(format!("prefix lengths must be between 1 and {max_prefix}"));
        }
        prefixes.sort_unstable();
        prefixes.dedup();
    }
    let (out, files) = pos.split_first().ok_or(USAGE)?;
    let ggufs: Vec<GgufFile> = files.iter().map(|p| GgufFile::open(p).map_err(|e| format!("{p}: {e}"))).collect::<Result<_, _>>()?;
    let m = wm_ref::Model::load(&ggufs)?;
    let placement = match (&gpus, gpu) {
        (Some(g), _) if g.len() == 2 => Some(wm_engine::Placement { split: vec![(g[0], 0), (g[1], split)], resident_experts: true }),
        (Some(g), _) if g.len() == 1 => Some(wm_engine::Placement { split: vec![(g[0], 0)], resident_experts: true }),
        (Some(_), _) => return Err("--gpus takes one or two devices".into()),
        (None, Some(d)) => Some(wm_engine::Placement::one_card_host_experts(d)),
        (None, None) => None,
    };
    let engine = match placement {
        Some(pl) => {
            let t0 = std::time::Instant::now();
            let tp_devs = if tp {
                match &gpus {
                    Some(g) if g.len() == 2 => Some([g[0], g[1]]),
                    _ => return Err("--tp needs --gpus a,b".into()),
                }
            } else {
                None
            };
            let mut en = wm_engine::AnyEngine::load(&ggufs, pl, tp_devs)?;
            en.set_taps(!no_taps && prefill_prefixes.is_none() && score_tail.is_none());
            eprintln!("engine: {}; loaded in {:.1} s", en.describe(), t0.elapsed().as_secs_f64());
            Some(en)
        }
        None => None,
    };
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let dir = std::path::Path::new(out);
    let mut logits = std::io::BufWriter::new(std::fs::File::create(dir.join("logits.bin")).map_err(|e| e.to_string())?);
    if let Some(k) = score_tail {
        // Q6F-N: chunked prefill of tokens[..n-k-1], then teacher-force tokens[n-k-1..n-1] through the decode path:
        // k LOGS rows, at positions n-k-1 .. n-2 (each row predicts the next prompt token)
        let en = engine.as_ref().ok_or("--score-tail needs a GPU engine")?;
        let n = tokens.len();
        if k == 0 || k + 2 > n {
            return Err(format!("--score-tail {k}: the prompt has {n} tokens"));
        }
        // AQ2: `WM_SCORE_DOCS=n`: the tokens are n texts of equal length, each scored from a fresh state (one load, many independent prompts)
        let docs: usize = std::env::var("WM_SCORE_DOCS").ok().and_then(|v| v.parse().ok()).unwrap_or(1).max(1);
        let n = n / docs;
        if k + 2 > n {
            return Err(format!("--score-tail {k}: {n} tokens a text"));
        }
        let t0 = std::time::Instant::now();
        for (d, tokens) in tokens.chunks_exact(n).enumerate() {
            let mut state = en.new_state()?;
            en.prefill(&mut state, &tokens[..n - k - 1], tokens[n - k - 1])?;
            eprintln!("score-tail: text {d}: prefilled {} at {:.1} s", n - k - 1, t0.elapsed().as_secs_f64());
            for p in n - k - 1..n - 1 {
                let row = en.forward(&mut state, tokens[p])?.logits;
                write_logit_row(&mut logits, d * n + p, &row).map_err(|e| e.to_string())?;
            }
        }
        eprintln!("score-tail: {k} positions in {:.1} s", t0.elapsed().as_secs_f64());
        return logits.flush().map_err(|e| e.to_string());
    }
    if let Ok(v) = std::env::var("WM_FEED_STEP") {
        // T028: the prompt in short turns: `S[:window]` = S tokens through the prompt pass (or decode's windows), then one
        // decoded row, scored; and so on over one state
        let en = engine.as_ref().ok_or("WM_FEED_STEP needs a GPU engine")?;
        let (s, win) = v.split_once(':').map_or((v.as_str(), false), |(s, m)| (s, m == "window"));
        let s: usize = s.parse().map_err(|_| "WM_FEED_STEP=<tokens>[:window]")?;
        let (mut state, mut p) = (en.new_state()?, 0);
        while p + s < tokens.len() {
            if win {
                en.feed(&mut state, &tokens[p..p + s], tokens[p + s])?;
            } else {
                en.prefill(&mut state, &tokens[p..p + s], tokens[p + s])?;
            }
            let row = en.forward(&mut state, tokens[p + s])?.logits;
            write_logit_row(&mut logits, p + s, &row).map_err(|e| e.to_string())?;
            p += s + 1;
        }
        return logits.flush().map_err(|e| e.to_string());
    }
    if let Some(prefixes) = prefill_prefixes {
        let en = engine.as_ref().ok_or("prefill probe needs a GPU engine")?;
        for n in prefixes {
            let mut state = en.new_state()?;
            let last = tokens[n - 1];
            en.prefill(&mut state, &tokens[..n - 1], last)?;
            let row = en.forward(&mut state, last)?.logits;
            write_logit_row(&mut logits, n - 1, &row).map_err(|e| e.to_string())?;
            eprintln!("prefix {n:4} -> argmax {:7}", wm_core::oracle::argmax(&row));
        }
        return logits.flush().map_err(|e| e.to_string());
    }
    let mut st = wm_ref::State::new(&m);
    let mut est = match &engine {
        Some(en) => Some(en.new_state()?),
        None => None,
    };
    let n_taps = m.n_layers() - 1; // as the oracle: layers 0..n-2 (the last layer's output is the logits)
    let mut taps = std::io::BufWriter::new(std::fs::File::create(dir.join("taps.bin")).map_err(|e| e.to_string())?);
    let mut routing = std::io::BufWriter::new(std::fs::File::create(dir.join("routing.txt")).map_err(|e| e.to_string())?);
    // PP-12: versioned header (fixture identity and promised coverage) for WM_ROUTE_REPLAY's validation
    let fx_hash = wm_engine::token_hash(&tokens);
    writeln!(routing, "# routing v2 hash {fx_hash:016x} positions {} layers {} k {}", tokens.len(), m.n_layers(), m.n_used()).map_err(|e| e.to_string())?;
    if let Some((h, np, nl)) = wm_engine::replay_header() {
        if h != fx_hash || np != tokens.len() || nl != m.n_layers() {
            return Err(format!("WM_ROUTE_REPLAY is for fixture {h:016x} ({np} positions, {nl} layers), this run is {fx_hash:016x} ({} positions, {} layers)", tokens.len(), m.n_layers()));
        }
    }
    // QSA indexer selections past the dense limit: "<pos> <layer> <first token of each selected group>..."
    let mut selw = std::io::BufWriter::new(std::fs::File::create(dir.join("selections.txt")).map_err(|e| e.to_string())?);
    let w32 = |w: &mut dyn Write, v: i32| w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string());
    w32(&mut taps, 0x50415453)?;
    w32(&mut taps, 1)?;
    w32(&mut taps, wm_ref::D as i32)?;
    w32(&mut taps, n_taps as i32)?;
    for l in 0..n_taps {
        w32(&mut taps, l as i32)?;
    }
    for (p, &t) in tokens.iter().enumerate() {
        let t0 = std::time::Instant::now();
        let s = match (&engine, &mut est) {
            (Some(en), Some(es)) => {
                let r = en.forward(es, t)?;
                wm_ref::Step { taps: r.taps, logits: r.logits, routing: r.routing, selections: vec![] }
            }
            _ => wm_ref::forward(&m, &mut st, t),
        };
        if no_taps && s.taps.is_empty() {
            // engine-only teacher-forced logits: no zero tap rows
        } else {
        w32(&mut taps, p as i32)?;
        w32(&mut taps, t as i32)?;
        for l in 0..n_taps {
            if s.taps.is_empty() {
                taps.write_all(&vec![0u8; wm_ref::D * 4]).map_err(|e| e.to_string())?;
                continue;
            }
            for v in &s.taps[l] {
                taps.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
            }
        }
        }
        if p >= logits_from {
            write_logit_row(&mut logits, p, &s.logits).map_err(|e| e.to_string())?;
        }
        for (l, sel) in &s.selections {
            let g: Vec<String> = sel.iter().filter(|&&t| t % wm_ref::QSA_GROUP == 0 && t + wm_ref::QSA_GROUP <= p + 1).map(|t| t.to_string()).collect();
            writeln!(selw, "{p} {l} {}", g.join(" ")).map_err(|e| e.to_string())?;
        }
        for (l, r) in s.routing.iter().enumerate() {
            let e: Vec<String> = r.iter().map(|(e, w)| format!("{e}:{w}")).collect(); // shortest exact f32 text
            writeln!(routing, "{p} {l} {}", e.join(" ")).map_err(|e| e.to_string())?;
        }
        let am = wm_core::oracle::argmax(&s.logits);
        eprintln!("pos {p:4} token {t:7} -> argmax {am:7}  {:.2} s", t0.elapsed().as_secs_f64());
    }
    wm_engine::calib_flush()?;
    if let Some((_, np, nl)) = wm_engine::replay_header() {
        let s = wm_engine::replay_stats().lock().unwrap().clone();
        eprintln!(
            "route replay: {} logical decisions (cards agreed on every native choice), coverage {}/{}: identical {}, order-only {}, set changed {} ({} experts replaced, native weight dropped {:.4})",
            s.decisions, s.covered(), np * nl, s.identical, s.order_only, s.set_changed, s.replacements, s.mass_dropped
        );
        if s.covered() != np * nl {
            return Err(format!("route replay: {} of {} entries consumed", s.covered(), np * nl));
        }
    }
    Ok(())
}

fn generate(args: &[String]) -> Result<(), String> {
    let mut toks: Option<String> = None;
    let mut gpus = vec![0i32, 1];
    let (mut split, mut max_new) = (21usize, 64usize);
    let mut tp = false;
    let mut timings_out: Option<String> = None;
    let mut logits_out: Option<String> = None;
    let mut pos = vec![];
    let mut i = 0;
    while i < args.len() {
        let v = args.get(i + 1).cloned().unwrap_or_default();
        match args[i].as_str() {
            "--tokens" => toks = Some(v),
            "--tokens-file" => toks = Some(std::fs::read_to_string(&v).map_err(|e| format!("{v}: {e}"))?),
            "--gpus" => gpus = v.split(',').map(|d| d.parse().map_err(|_| "--gpus 0,1")).collect::<Result<_, _>>()?,
            "--split" => split = v.parse().map_err(|_| "--split")?,
            "--max-new" => max_new = v.parse().map_err(|_| "--max-new")?,
            "--timings-out" => timings_out = Some(v),
            "--logits-out" => logits_out = Some(v),
            "--tp" => {
                tp = true;
                i += 1;
                continue;
            }
            a => {
                pos.push(a.to_string());
                i += 1;
                continue;
            }
        }
        i += 2;
    }
    let prompt: Vec<u32> = toks
        .ok_or(USAGE)?
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().map_err(|e| format!("token {s}: {e}")))
        .collect::<Result<_, _>>()?;
    if prompt.is_empty() {
        return Err("generate needs at least one prompt token".into());
    }
    // A3: WM_MAX_CTX raises the capacity (H2; QSA indexer past ATTN_MAX_CTX)
    let capacity = std::env::var("WM_MAX_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(wm_cuda::ATTN_MAX_CTX);
    if prompt.len() > capacity || max_new > capacity.saturating_sub(prompt.len()) {
        return Err(format!(
            "context limit {capacity}: {} prompt tokens and {max_new} requested output tokens",
            prompt.len(),
        ));
    }
    let ggufs: Vec<GgufFile> = pos.iter().map(|p| GgufFile::open(p).map_err(|e| format!("{p}: {e}"))).collect::<Result<_, _>>()?;
    let pl = if gpus.len() == 2 {
        wm_engine::Placement { split: vec![(gpus[0], 0), (gpus[1], split)], resident_experts: true }
    } else {
        wm_engine::Placement { split: vec![(gpus[0], 0)], resident_experts: true }
    };
    let t0 = std::time::Instant::now();
    let tp_devs = if tp {
        if gpus.len() != 2 {
            return Err("--tp needs --gpus a,b".into());
        }
        Some([gpus[0], gpus[1]])
    } else {
        None
    };
    // E083: MTP speculation is the default (L5 suite passed, E082) when <model dir>/mtp-rt exists, with --tp, window
    // prefill and no logits dump. Any explicit WM_SPEC / WM_MTP wins; WM_SPEC=off gives plain greedy decoding.
    let envs = |k: &str| std::env::var(k).unwrap_or_default();
    if tp && logits_out.is_none() && std::env::var_os("WM_SPEC").is_none() && std::env::var_os("WM_MTP").is_none() && envs("WM_PROMPT_SKIP_HEAD") != "0" && envs("WM_WIN_PREFILL") != "0" {
        let dir = pos.first().and_then(|p| std::path::Path::new(p).parent()).map(|d| d.join("mtp-rt"));
        if let Some(dir) = dir.filter(|d| d.join("dense.txt").exists() && d.join("experts.bin").exists()) {
            std::env::set_var("WM_MTP", &dir);
            std::env::set_var("WM_SPEC", "mtp");
            eprintln!("mtp: speculative decoding on by default ({}); WM_SPEC=off disables", dir.display());
        }
    }
    let mut en = wm_engine::AnyEngine::load(&ggufs, pl, tp_devs)?;
    en.set_taps(false);
    eprintln!("engine: {}; loaded in {:.1} s", en.describe(), t0.elapsed().as_secs_f64());
    let mdevs: Vec<i32> = gpus.iter().map(|&g| g as i32).collect();
    wm_cuda::mem_log("after model load", &mdevs);
    let mut st = en.new_state()?;
    wm_cuda::mem_log("after session creation", &mdevs);
    let t1 = std::time::Instant::now();
    let mut last = vec![];
    let mut prompt_ms = vec![];
    // E047: only the last prompt position needs logits (default; WM_PROMPT_SKIP_HEAD=0 reverts)
    let skip_head = std::env::var("WM_PROMPT_SKIP_HEAD").as_deref() != Ok("0");
    // E050: greedy choice on the device (WM_GPU_ARGMAX=1): no logits download, no host scan
    let dev_greedy = std::env::var("WM_GPU_ARGMAX").as_deref() != Ok("0") && logits_out.is_none();
    let mut dev_next: u32 = 0;
    // E066 (default; WM_WIN_PREFILL=0 reverts): all prompt tokens but the last as verify-style windows (H2), bitwise
    let win_prefill = skip_head && std::env::var("WM_WIN_PREFILL").as_deref() != Ok("0") && prompt.len() > 1;
    if win_prefill {
        let tt = std::time::Instant::now();
        en.prefill(&mut st, &prompt[..prompt.len() - 1], prompt[prompt.len() - 1])?;
        let per = tt.elapsed().as_secs_f64() * 1e3 / (prompt.len() - 1) as f64;
        prompt_ms.extend(std::iter::repeat_n(per, prompt.len() - 1));
    }
    for (i, &t) in prompt.iter().enumerate() {
        if win_prefill && i + 1 < prompt.len() {
            continue;
        }
        let tt = std::time::Instant::now();
        if skip_head && i + 1 < prompt.len() {
            en.advance(&mut st, t)?;
        } else if dev_greedy && i + 1 == prompt.len() {
            dev_next = en.forward_greedy(&mut st, t)?;
        } else {
            last = en.forward(&mut st, t)?.logits;
        }
        prompt_ms.push(tt.elapsed().as_secs_f64() * 1e3);
    }
    let prompt_logits = last.clone();
    let pf = t1.elapsed().as_secs_f64();
    wm_cuda::mem_log("after prefill", &mdevs);
    let mut out = vec![];
    let mut ms = vec![];
    let mut argmax_ms = vec![];
    let mut enq: Vec<f64> = vec![];
    let mut ttft_ms = if max_new == 0 {
        let _ = if dev_greedy { dev_next as usize } else { wm_core::oracle::argmax(&last) };
        t1.elapsed().as_secs_f64() * 1e3
    } else {
        0.0
    };
    // `WM_PROFILE_DECODE=1`: cudaProfilerStart / Stop around the decode (nsys --capture-range=cudaProfilerApi)
    let prof = std::env::var("WM_PROFILE_DECODE").as_deref() == Ok("1");
    if prof {
        wm_cuda::profiler(true);
    }
    let decode_start = std::time::Instant::now();
    // E058: speculative greedy decoding with verify windows and a prompt-lookup drafter (WM_SPEC=lookup, --tp).
    // Exact: a draft is kept only if it equals the window's own greedy choice at that row.
    let spec_mode = std::env::var("WM_SPEC").unwrap_or_default();
    let spec = spec_mode == "lookup" || spec_mode == "mtp";
    if spec_mode == "mtp" && !en.has_mtp() {
        return Err("WM_SPEC=mtp needs WM_MTP=<mtp-rt dir> and --tp".into());
    }
    if en.has_mtp() && prompt.len() > 1 && !win_prefill {
        return Err("the MTP drafter needs window prefill (WM_WIN_PREFILL=1, WM_PROMPT_SKIP_HEAD=1)".into());
    }
    let mtp_depth: usize = std::env::var("WM_MTP_DEPTH").ok().and_then(|v| v.parse().ok()).unwrap_or_else(wm_engine::mtp_depth_default).clamp(1, 7);
    // E080: confidence gates (drafter top probability): first draft below WM_MTP_MIN1 -> plain single-token step;
    // the chain ends once the product of draft probabilities falls below WM_MTP_MIN. WM_MTP_LOG=<file>: per draft "j prob accepted reached".
    let envf = |k: &str, d: f32| std::env::var(k).ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(d);
    // E080 sweep on the L4 prompts: depth 3 with the chain cut at 0.5 was best; first-draft gating did not pay.
    // Q6F-D2 (8 chat workloads, 4 reps, the current drafter): cut 0.8 at depth 3, +4.3% geomean over 0.5, ids unchanged
    let (mtp_min1, mtp_min) = (envf("WM_MTP_MIN1", 0.0), envf("WM_MTP_MIN", 0.8));
    // G0: `WM_SPEC_TRACE=<file>`: per window "rows accepted window_ms draft_ms draft_rows chain_ms chains" (the
    // drafts for the next window; draft fields 0 when none were made)
    let mut spec_trace = std::env::var("WM_SPEC_TRACE").ok().map(|f| std::fs::File::create(f).map(std::io::BufWriter::new)).transpose().map_err(|e| e.to_string())?;
    let mut mtp_log = std::env::var("WM_MTP_LOG").ok().map(|f| std::fs::File::create(f).map(std::io::BufWriter::new)).transpose().map_err(|e| e.to_string())?;
    let mut singles = 0usize;
    let mut draft_s = 0f64; // E083: wall time spent in the drafter
    let mut spec_stats = (0usize, 0usize, 0usize); // windows, rows, accepted drafts
    if spec && max_new > 0 {
        let nmin: usize = std::env::var("WM_SPEC_NGRAM").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
        let mut cur = if dev_greedy { dev_next } else { wm_core::oracle::argmax(&last) as u32 };
        ttft_ms = t1.elapsed().as_secs_f64() * 1e3;
        let mut hist: Vec<u32> = prompt.clone();
        hist.push(cur);
        out.push(cur);
        let mtp = spec_mode == "mtp";
        // E078: the first drafts come from the last prompt position (single-token forward)
        let mut next_drafts = if mtp { en.mtp_drafts(&mut st, &[], 0, cur, mtp_depth, mtp_min)? } else { vec![] };
        while out.len() < max_new {
            let room = (max_new - out.len()).min(if mtp { mtp_depth } else { 3 });
            let mut probs = vec![];
            let drafts = if mtp {
                let mut d = std::mem::take(&mut next_drafts);
                d.truncate(room);
                let mut cum = 1f32;
                let keep = d
                    .iter()
                    .enumerate()
                    .take_while(|(j, x)| {
                        cum *= x.1;
                        cum >= if *j == 0 { mtp_min1 } else { mtp_min }
                    })
                    .count();
                d.truncate(keep);
                probs = d.iter().map(|x| x.1).collect();
                d.into_iter().map(|x| x.0).collect()
            } else {
                lookup_drafts(&hist, nmin, room)
            };
            if mtp && drafts.is_empty() {
                // E080: unsure drafter: plain single-token step (graph), then draft from it
                let t = std::time::Instant::now();
                let nx = en.forward_greedy(&mut st, cur)?;
                ms.push(t.elapsed().as_secs_f64() * 1e3);
                singles += 1;
                out.push(nx);
                hist.push(nx);
                cur = nx;
                if out.len() < max_new {
                    next_drafts = en.mtp_drafts(&mut st, &[], 0, cur, mtp_depth, mtp_min)?;
                }
                continue;
            }
            let mut win = vec![cur];
            win.extend_from_slice(&drafts);
            let t = std::time::Instant::now();
            let p = en.forward_window_greedy(&mut st, &win)?;
            let mut a = 0;
            while a < drafts.len() && drafts[a] == p[a] {
                a += 1;
            }
            en.window_accept(&mut st, a + 1)?;
            ms.push(t.elapsed().as_secs_f64() * 1e3);
            spec_stats.0 += 1;
            spec_stats.1 += win.len();
            spec_stats.2 += a;
            if let Some(f) = mtp_log.as_mut() {
                use std::io::Write;
                for (j, pr) in probs.iter().enumerate() {
                    writeln!(f, "{j} {pr} {} {}", (j < a) as u8, (j <= a) as u8).map_err(|e| e.to_string())?;
                }
            }
            for &x in &p[..=a] {
                out.push(x);
                hist.push(x);
            }
            cur = p[a];
            let mut dt = [0f64; 4];
            if mtp && out.len() < max_new {
                let td = std::time::Instant::now();
                next_drafts = en.mtp_drafts(&mut st, &win, a + 1, cur, mtp_depth, mtp_min)?;
                draft_s += td.elapsed().as_secs_f64();
                dt = en.mtp_last_times();
            }
            if let Some(f) = spec_trace.as_mut() {
                use std::io::Write;
                writeln!(f, "{} {a} {:.4} {:.4} {} {:.4} {}", win.len(), ms.last().unwrap(), dt[0], dt[1], dt[2], dt[3]).map_err(|e| e.to_string())?;
            }
        }
        out.truncate(max_new);
        // the loop's last emitted token is never fed (as in the plain loop, which feeds max_new tokens); keep the
        // timing comparable: emitted tokens / wall
    }
    for _ in 0..(if spec { 0 } else { max_new }) {
        let ta = std::time::Instant::now();
        let next = if dev_greedy { dev_next } else { wm_core::oracle::argmax(&last) as u32 };
        argmax_ms.push(ta.elapsed().as_secs_f64() * 1e3);
        if out.is_empty() {
            ttft_ms = t1.elapsed().as_secs_f64() * 1e3; // prompt fed + first token chosen
        }
        out.push(next);
        let t = std::time::Instant::now();
        if dev_greedy {
            dev_next = en.forward_greedy(&mut st, next)?;
        } else {
            last = en.forward(&mut st, next)?.logits;
        }
        ms.push(t.elapsed().as_secs_f64() * 1e3);
        if let Some(us) = wm_engine::AnyEngine::enqueue_us(&st) {
            enq.push(us / 1e3);
        }
    }
    let decode_seconds = decode_start.elapsed().as_secs_f64();
    if prof {
        wm_cuda::profiler(false);
    }
    wm_cuda::mem_log("after generation", &mdevs);
    drop(st);
    wm_cuda::mem_log("after session destruction", &mdevs);
    if spec {
        let (w, r, a) = spec_stats;
        eprintln!(
            "speculative ({spec_mode}): drafter {:.3} s; {singles} single steps, {w} windows, {r} rows, {a} drafts accepted of {}; {:.2} tokens per window",
            draft_s,
            r - w,
            (w + a) as f64 / w.max(1) as f64
        );
    }
    if let Some(p) = &logits_out {
        // f32 LE: the last prompt position's logits, then the logits after the last decode forward (if any)
        let mut b: Vec<u8> = prompt_logits.iter().flat_map(|v| v.to_le_bytes()).collect();
        if max_new > 0 {
            b.extend(last.iter().flat_map(|v| v.to_le_bytes()));
        }
        std::fs::write(p, b).map_err(|e| format!("{p}: {e}"))?;
    }
    if let Some(p) = &timings_out {
        let j = serde_json::json!({
            "engine": en.describe(), "prompt_tokens": prompt.len(), "max_new": max_new,
            "speculation": if spec { spec_mode.as_str() } else { "off" },
            "prompt_forward_ms": prompt_ms, "ttft_ms": ttft_ms, "prompt_skip_head": skip_head, "win_prefill": win_prefill,
            "decode_forward_ms": ms, "argmax_ms": argmax_ms, "enqueue_ms": enq,
            "decode_wall_s": decode_seconds, "ids": out,
        });
        std::fs::write(p, serde_json::to_string(&j).unwrap()).map_err(|e| format!("{p}: {e}"))?;
    }
    println!("{}", out.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","));
    if !enq.is_empty() {
        enq.sort_by(|a, b| a.partial_cmp(b).unwrap());
        eprintln!("host enqueue per token: median {:.2} ms (of the forward time below)", enq[enq.len() / 2]);
    }
    let mut sorted = ms.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if sorted.is_empty() {
        sorted.push(f64::NAN);
    }
    let med = sorted[sorted.len() / 2];
    eprintln!("greedy decode wall: {decode_seconds:.6} s for {max_new} tokens (includes argmax)");
    eprintln!(
        "prompt {} tokens in {:.2} s ({:.1} t/s, token by token); decode {} tokens: median {:.2} ms/token ({:.1} t/s), p90 {:.2} ms",
        prompt.len(),
        pf,
        prompt.len() as f64 / pf,
        max_new,
        med,
        1e3 / med,
        sorted[sorted.len() * 9 / 10]
    );
    Ok(())
}

/// E056: verify windows vs serial decoding. Two states on one engine: A runs `forward` token by token, B runs the
/// same tokens in windows of 1..4; every row's logits must be bitwise equal, and the greedy window ids must equal
/// the CPU argmax. Then times windows of T against T serial forwards.
/// E077: offline MTP draft acceptance. `mtp-accept --mtp <mtp-rt dir> --h <dump> --ids <prompt+generated ids>
/// [--from N] [--plus1] [--rope-shift 1] [--depth 2] <trunk.gguf> <ple.gguf>`: h dump = the trunk's final residual
/// streams per position (WM_DUMP_H, f32 [n][8192]); for p >= from, draft x_{p+2} from (h_p, x_{p+1}) and count
/// matches (full vocabulary and draft subset); depth 2 chains one more step from the first draft.
fn mtp_accept(args: &[String]) -> Result<(), String> {
    let (mut mtp, mut hf, mut idsf, mut from, mut plus1, mut shift, mut depth) = (String::new(), String::new(), String::new(), 0usize, false, 0usize, 1usize);
    let mut files = vec![];
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        let mut val = || {
            i += 1;
            args.get(i).cloned().ok_or(format!("{a} needs a value"))
        };
        match a.as_str() {
            "--mtp" => mtp = val()?,
            "--h" => hf = val()?,
            "--ids" => idsf = val()?,
            "--from" => from = val()?.parse().map_err(|e| format!("--from: {e}"))?,
            "--rope-shift" => shift = val()?.parse().map_err(|e| format!("--rope-shift: {e}"))?,
            "--depth" => depth = val()?.parse().map_err(|e| format!("--depth: {e}"))?,
            "--plus1" => plus1 = true,
            _ => files.push(a.clone()),
        }
        i += 1;
    }
    let ggufs: Vec<GgufFile> = files.iter().map(|p| GgufFile::open(p).map_err(|e| format!("{p}: {e}"))).collect::<Result<_, _>>()?;
    let m = wm_ref::Model::load(&ggufs)?;
    let mut w = wm_ref::mtp::MtpWeights::load(&mtp)?;
    w.norm_plus1 = plus1;
    w.rope_shift = shift;
    let ids: Vec<u32> = std::fs::read_to_string(&idsf)
        .map_err(|e| format!("{idsf}: {e}"))?
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().map_err(|e| format!("{s}: {e}")))
        .collect::<Result<_, String>>()?;
    let hb = std::fs::read(&hf).map_err(|e| format!("{hf}: {e}"))?;
    let hs: Vec<f32> = hb.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let n_h = hs.len() / wm_ref::H;
    eprintln!("mtp-accept: {} ids, {n_h} h rows, dvocab {}, plus1 {plus1}, rope_shift {shift}, depth {depth}", ids.len(), w.dvocab.len());
    let inv: std::collections::HashSet<u32> = w.dvocab.iter().copied().collect();
    let sub_argmax = |l: &[f32]| -> u32 {
        let mut best = (f32::MIN, 0u32);
        for &t in &w.dvocab {
            if l[t as usize] > best.0 {
                best = (l[t as usize], t);
            }
        }
        best.1
    };
    let mut kv = wm_ref::KvCache::default();
    let (mut n, mut ok_full, mut ok_sub, mut in_sub, mut n2, mut ok2) = (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    let t0 = std::time::Instant::now();
    for p in 0..n_h.min(ids.len() - 2) {
        let h = &hs[p * wm_ref::H..(p + 1) * wm_ref::H];
        let (r, lg) = wm_ref::mtp::mtp_step(&m, &w, &mut kv, h, ids[p + 1], p);
        if p < from {
            continue;
        }
        let want = ids[p + 2];
        let full = wm_core::oracle::argmax(&lg) as u32;
        let sub = sub_argmax(&lg);
        n += 1;
        ok_full += (full == want) as usize;
        ok_sub += (sub == want) as usize;
        in_sub += inv.contains(&want) as usize;
        if depth >= 2 && sub == want && p + 3 < ids.len() {
            // chained step on a scratch copy of the cache
            let mut kv2 = kv.clone();
            let (_, lg2) = wm_ref::mtp::mtp_step(&m, &w, &mut kv2, &r, sub, p + 1);
            n2 += 1;
            ok2 += (sub_argmax(&lg2) == ids[p + 3]) as usize;
        }
        if n % 50 == 0 {
            eprintln!("  {n}: full {:.3} sub {:.3} ({:.1} s)", ok_full as f64 / n as f64, ok_sub as f64 / n as f64, t0.elapsed().as_secs_f64());
        }
    }
    println!(
        "mtp-accept: {n} positions: acceptance full-vocab {:.3}, draft-subset {:.3} (target in subset {:.3}); depth-2 given depth-1 ok: {:.3} ({ok2}/{n2})",
        ok_full as f64 / n.max(1) as f64,
        ok_sub as f64 / n.max(1) as f64,
        in_sub as f64 / n.max(1) as f64,
        ok2 as f64 / n2.max(1) as f64
    );
    Ok(())
}

/// AQ8: `part-test --tokens-file F --at N,M [--most R] TRUNK PLE`: a prompt of N tokens is read in pieces of R that stop after every layer, while another conversation of
/// M tokens writes, reads a prompt of its own, and once a piece is dropped half way; both must give the bits of undisturbed runs. Then times.
fn part_test(args: &[String]) -> Result<(), String> {
    let (mut files, mut toks, mut at, mut most, mut i) = (vec![], vec![], (6000usize, 3000usize), 2048usize, 0);
    while i < args.len() {
        match args[i].as_str() {
            "--tokens-file" => {
                i += 1;
                let s = std::fs::read_to_string(&args[i]).map_err(|e| e.to_string())?;
                toks = s.split(|c: char| !c.is_ascii_digit()).filter(|x| !x.is_empty()).map(|x| x.parse::<u32>().unwrap()).collect::<Vec<_>>();
            }
            "--at" => {
                i += 1;
                let v: Vec<usize> = args[i].split(',').filter_map(|x| x.parse().ok()).collect();
                at = (v[0], v[1]);
            }
            "--most" => {
                i += 1;
                most = args[i].parse().map_err(|_| "--most")?;
            }
            f => files.push(f.to_string()),
        }
        i += 1;
    }
    let ggufs: Vec<GgufFile> = files.iter().map(|p| GgufFile::open(p).map_err(|e| format!("{p}: {e}"))).collect::<Result<_, _>>()?;
    let mut en = wm_engine::AnyEngine::load(&ggufs, wm_engine::Placement { split: vec![(0, 0), (1, 21)], resident_experts: true }, Some([0, 1]))?;
    en.set_taps(false);
    const GO: usize = 24;
    const SIDE: usize = 700; // what the other conversation reads in between
    if toks.len() < at.0 + at.1 + 2 * SIDE + 1200 {
        return Err("too few tokens".into());
    }
    if !en.reads_parts() {
        return Err("this engine reads no pieces".into());
    }
    std::env::set_var("WM_PREFILL_CHUNK", most.to_string());
    let (ta, tb) = toks.split_at(at.0 + GO + 1);
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    // undisturbed
    let mut a = en.new_state()?;
    let t0 = std::time::Instant::now();
    en.prefill(&mut a, &ta[..at.0 - 1], ta[at.0 - 1])?;
    en.sync()?;
    println!("{} tokens in chunks of {most}: {:.0} ms", at.0 - 1, t0.elapsed().as_secs_f64() * 1e3);
    let want: Vec<Vec<u32>> = (0..GO).map(|i| en.forward(&mut a, ta[at.0 - 1 + i]).map(|r| bits(&r.logits))).collect::<Result<_, _>>()?;
    drop(a);
    // the other conversation's bits: tokens one by one, with two prompts in between
    let other = |en: &wm_engine::AnyEngine, s: &mut wm_engine::AnyState, step: usize, off: &mut usize| -> Result<Vec<u32>, String> {
        if step % 53 == 52 {
            en.prefill(s, &tb[*off..*off + SIDE / 2], tb[*off + SIDE / 2])?;
            *off += SIDE / 2;
        }
        *off += 1;
        en.forward(s, tb[*off - 1]).map(|r| bits(&r.logits))
    };
    let start = |en: &wm_engine::AnyEngine| -> Result<wm_engine::AnyState, String> {
        let mut s = en.new_state()?;
        en.prefill(&mut s, &tb[..at.1], tb[at.1])?;
        Ok(s)
    };
    let steps = 200;
    let (mut b, mut off) = (start(&en)?, at.1);
    let side: Vec<Vec<u32>> = (0..steps).map(|k| other(&en, &mut b, k, &mut off)).collect::<Result<_, _>>()?;
    drop(b);
    // in pieces
    // `bg`: a state as jobs have it, its KV in RAM
    for (how, bg) in [("alone", false), ("disturbed", false), ("disturbed", true), ("dropped once", true)] {
        let mut a = if bg { en.new_state_opts(std::env::var("WM_MAX_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(2048), wm_engine::StateOpts::background())? } else { en.new_state()? };
        let (mut b, mut off, mut k, mut bad) = (start(&en)?, at.1, 0usize, 0usize);
        en.sync()?;
        let (mut fed, mut calls, mut own, mut longest, mut dropped) = (0usize, 0usize, 0.0f64, 0.0f64, how != "dropped once");
        while fed < at.0 - 1 {
            let t0 = std::time::Instant::now();
            let got = en.prefill_part(&mut a, &ta[fed..at.0 - 1], ta[at.0 - 1], most, &mut || how != "alone")?.unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            (fed, calls, own, longest) = (fed + got, calls + 1, own + ms, longest.max(ms));
            if how != "alone" && k < steps {
                bad += (other(&en, &mut b, k, &mut off)? != side[k]) as usize;
                k += 1;
            }
            if !dropped && got == 0 && en.reading(&a).is_some_and(|r| r.1 * 2 > r.0) {
                en.settle(&mut a)?;
                dropped = true;
            }
        }
        let ok = (0..GO).map(|i| en.forward(&mut a, ta[at.0 - 1 + i]).map(|r| bits(&r.logits) == want[i])).collect::<Result<Vec<_>, _>>()?.into_iter().filter(|x| *x).count();
        println!("{how}{}: {ok} of {GO} rows behind the prompt with the same bits, the other conversation {} of {k}; {own:.0} ms in {calls} calls, the longest {longest:.1}", if bg { ", as a job" } else { "" }, k - bad);
    }
    Ok(())
}

/// AQ4: `joint-test --tokens-file F --at N,M TRUNK PLE`: conversations of N and M tokens go on through shared windows, partly with wrong drafts; every kept
/// row's logits must be those of single tokens in a state of its own. Then times: shared windows against two separate ones.
fn joint_test(args: &[String]) -> Result<(), String> {
    let (mut files, mut toks, mut at, mut i) = (vec![], vec![], (40usize, 60usize), 0);
    while i < args.len() {
        match args[i].as_str() {
            "--tokens-file" => {
                i += 1;
                let s = std::fs::read_to_string(&args[i]).map_err(|e| e.to_string())?;
                toks = s.split(|c: char| !c.is_ascii_digit()).filter(|x| !x.is_empty()).map(|x| x.parse::<u32>().unwrap()).collect::<Vec<_>>();
            }
            "--at" => {
                i += 1;
                let v: Vec<usize> = args[i].split(',').filter_map(|x| x.parse().ok()).collect();
                at = (v[0], v[1]);
            }
            f => files.push(f.to_string()),
        }
        i += 1;
    }
    let ggufs: Vec<GgufFile> = files.iter().map(|p| GgufFile::open(p).map_err(|e| format!("{p}: {e}"))).collect::<Result<_, _>>()?;
    let mut en = wm_engine::AnyEngine::load(&ggufs, wm_engine::Placement { split: vec![(0, 0), (1, 21)], resident_experts: true }, Some([0, 1]))?;
    en.set_taps(false);
    const GO: usize = 48;
    if toks.len() < at.0 + at.1 + 2 * GO + 16 {
        return Err("too few tokens".into());
    }
    let (ta, tb) = toks.split_at(at.0 + GO + 8);
    let ready = |t: &[u32], n: usize| -> Result<wm_engine::AnyState, String> {
        let mut s = en.new_state()?;
        en.prefill(&mut s, &t[..n - 1], t[n - 1])?;
        en.forward(&mut s, t[n - 1])?;
        Ok(s)
    };
    let mut serial = vec![];
    for (t, n) in [(ta, at.0), (tb, at.1)] {
        let mut s = ready(t, n)?;
        serial.push((0..GO).map(|i| en.forward(&mut s, t[n + i]).map(|r| r.logits)).collect::<Result<Vec<_>, _>>()?);
    }
    let (mut a, mut b) = (ready(ta, at.0)?, ready(tb, at.1)?);
    println!("may share windows: {}", en.can_join(&a, &b));
    let (mut p, mut step, mut rows, mut bad, mut shared) = ([0usize; 2], 0usize, 0usize, 0usize, 0usize);
    while p[0] < GO || p[1] < GO {
        step += 1;
        // rows of each, how many of them are right
        let n = [1 + step * 3 % 4, 1 + step * 5 % 4];
        let keep = [1 + step * 7 % n[0], 1 + step / 2 % n[1]];
        let mut win = [vec![], vec![]];
        for (x, (t, m)) in [(ta, at.0), (tb, at.1)].into_iter().enumerate() {
            win[x] = (0..n[x]).map(|j| if j < keep[x] { t[m + p[x] + j] } else { (t[m + p[x] + j] + 977 + j as u32) % 248_000 }).collect::<Vec<u32>>();
        }
        let alone = step % 5 == 0; // now and then windows of their own in between
        let greedy = step % 3 == 0;
        let mut best = [vec![], vec![]];
        if alone {
            en.forward_window_pending(&mut a, &win[0])?;
            en.forward_window_pending(&mut b, &win[1])?;
        } else {
            let k = if greedy { 0 } else { 8 };
            let [x, y] = en.window_two(&mut a, &win[0], k, &mut b, &win[1], k)?;
            best = [x.0, y.0];
            shared += 1;
        }
        for (x, s) in [&mut a, &mut b].into_iter().enumerate() {
            for j in 0..keep[x].min(GO - p[x].min(GO)) {
                rows += 1;
                let want = &serial[x][p[x] + j];
                let ok = if best[x].is_empty() {
                    let got = en.logits_row(s, true, j)?;
                    got.iter().zip(want).all(|(x, y)| x.to_bits() == y.to_bits())
                } else {
                    best[x][j] as usize == wm_core::oracle::argmax(want)
                };
                if !ok {
                    bad += 1;
                    eprintln!("step {step} ({n:?} rows, alone {alone}, greedy {greedy}): conversation {x} row {j} at {} differs", p[x]);
                }
            }
            en.window_accept(s, keep[x])?;
            p[x] += keep[x];
        }
        if p.iter().any(|&x| x + 4 > GO + 8) {
            break;
        }
    }
    println!("{} of {rows} kept rows as single tokens give them (bits, or the best token), {shared} shared windows of {step}", rows - bad);
    for n in [[1usize, 1], [2, 2], [3, 3], [4, 4], [3, 1], [5, 3]] {
        let (wa, wb) = (&ta[..n[0]], &tb[..n[1]]);
        let mut ms = [vec![], vec![]];
        for r in 0..24 {
            for how in [r % 2, 1 - r % 2] {
                let t0 = std::time::Instant::now();
                if how == 0 {
                    en.window_two(&mut a, wa, 20, &mut b, wb, 20)?;
                    en.window_accept(&mut a, 1)?;
                    en.window_accept(&mut b, 1)?;
                } else {
                    en.forward_window_topk(&mut a, wa, 20, 0.0)?;
                    en.window_accept(&mut a, 1)?;
                    en.forward_window_topk(&mut b, wb, 20, 0.0)?;
                    en.window_accept(&mut b, 1)?;
                }
                if r > 3 {
                    ms[how].push(t0.elapsed().as_secs_f64() * 1e3);
                }
            }
        }
        ms.iter_mut().for_each(|v| v.sort_by(f64::total_cmp));
        println!("{} + {} rows: shared {:.2} ms, two windows {:.2} ms", n[0], n[1], ms[0][ms[0].len() / 2], ms[1][ms[1].len() / 2]);
    }
    if bad > 0 { Err("shared windows changed something".into()) } else { Ok(()) }
}

fn window_test(args: &[String]) -> Result<(), String> {
    let files: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
    let ggufs: Vec<GgufFile> = files.iter().map(|p| GgufFile::open(p).map_err(|e| format!("{p}: {e}"))).collect::<Result<_, _>>()?;
    let pl = wm_engine::Placement { split: vec![(0, 0), (1, 21)], resident_experts: true };
    let mut en = wm_engine::AnyEngine::load(&ggufs, pl, Some([0, 1]))?;
    en.set_taps(false);
    eprintln!("engine: {}", en.describe());
    let prompt: Vec<u32> = vec![760, 6511, 314, 9338, 369, 11751, 13, 561, 6511, 314, 9564, 369];
    let (mut a, mut b) = (en.new_state()?, en.new_state()?);
    let mut seq: Vec<u32> = vec![];
    let mut last = vec![];
    for &t in &prompt {
        last = en.forward(&mut a, t)?.logits;
        en.forward(&mut b, t)?;
    }
    // the continuation: A's own greedy tokens (so the windows see realistic text)
    for _ in 0..60 {
        let t = wm_core::oracle::argmax(&last) as u32;
        seq.push(t);
        last = en.forward(&mut a, t)?.logits;
    }
    // replay A's logits for seq rows by re-running serially on a fresh state C (A has already consumed them)
    let mut c = en.new_state()?;
    for &t in &prompt {
        en.forward(&mut c, t)?;
    }
    let mut serial = vec![];
    for &t in &seq {
        serial.push(en.forward(&mut c, t)?.logits);
    }
    let sizes = [1usize, 2, 3, 4, 8, 5, 7, 6, 4, 3, 2, 1]; // E067: up to 8 rows (prefill windows)
    let (mut i, mut si, mut rows, mut equal, mut greedy_ok) = (0usize, 0usize, 0usize, 0usize, 0usize);
    while i < seq.len() {
        let t = sizes[si % sizes.len()].min(seq.len() - i);
        si += 1;
        let chunk = &seq[i..i + t];
        let lw = if si % 2 == 0 {
            en.forward_window(&mut b, chunk)?
        } else {
            // greedy variant: compare ids against the serial logits' argmax
            let ids = en.forward_window_greedy(&mut b, chunk)?;
            en.window_accept(&mut b, t)?;
            for (j, &id) in ids.iter().enumerate() {
                if id as usize == wm_core::oracle::argmax(&serial[i + j]) {
                    greedy_ok += 1;
                } else {
                    eprintln!("row {}: window greedy {id} vs serial argmax {}", i + j, wm_core::oracle::argmax(&serial[i + j]));
                }
            }
            rows += t;
            equal += t; // logits not downloaded on the greedy path; ids checked above
            i += t;
            continue;
        };
        for (j, r) in lw.iter().enumerate() {
            rows += 1;
            let same = r.len() == serial[i + j].len() && r.iter().zip(&serial[i + j]).all(|(x, y)| x.to_bits() == y.to_bits());
            if same {
                equal += 1;
            } else {
                let d = r.iter().zip(&serial[i + j]).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
                eprintln!("row {} (window of {t}, row {j}): NOT bit-identical, max |diff| {d:e}", i + j);
            }
        }
        i += t;
    }
    let greedy_rows = rows - lw_rows(&sizes, seq.len());
    eprintln!("window vs serial: {equal}/{rows} rows equal (logits bitwise on full-logit windows; greedy ids {greedy_ok}/{greedy_rows})");
    // E057 rollback: a fresh state D replays seq in windows [seq[i], drafts...] whose drafts go wrong from a forced
    // row on; only the rows with correct inputs are kept. Kept rows must stay bitwise equal to serial.
    let mut d = en.new_state()?;
    for &t in &prompt {
        en.forward(&mut d, t)?;
    }
    let (mut i, mut case, mut kept_rows, mut kept_ok, mut windows) = (0usize, 0usize, 0usize, 0usize, 0usize);
    let mut keeps = [0usize; 5];
    while i < seq.len() {
        // cycle through every (window rows 2..4, first wrong draft row 1..=rows) pair; rows = first_bad: all correct
        const CASES: [(usize, usize); 9] = [(2, 1), (4, 4), (3, 2), (4, 1), (2, 2), (4, 3), (3, 1), (4, 2), (3, 3)];
        let (t, first_bad) = CASES[case % CASES.len()];
        case += 1;
        let mut win: Vec<u32> = vec![];
        for j in 0..t {
            let correct = seq.get(i + j).copied().unwrap_or(0);
            win.push(if j < first_bad { correct } else { (correct + 1000 + j as u32) % 248_000 });
        }
        let keep = first_bad.min(seq.len() - i);
        let lw = en.forward_window_pending(&mut d, &win)?;
        en.window_accept(&mut d, keep)?;
        windows += 1;
        keeps[keep] += 1;
        for j in 0..keep {
            kept_rows += 1;
            if lw[j].iter().zip(&serial[i + j]).all(|(x, y)| x.to_bits() == y.to_bits()) {
                kept_ok += 1;
            } else {
                eprintln!("rollback: row {} (window {windows}, keep {keep}) differs from serial", i + j);
            }
        }
        i += keep;
    }
    eprintln!("rollback: {kept_ok}/{kept_rows} kept rows bitwise equal over {windows} windows (keep 1/2/3/4: {}/{}/{}/{})", keeps[1], keeps[2], keeps[3], keeps[4]);
    if kept_ok != kept_rows {
        return Err("rollback changed the state".into());
    }
    // T112: windows of up to 8 rows mixed with what else reads or replaces the recurrent state: single tokens, checkpoints, restores
    let mut f = en.new_state()?;
    for &t in &prompt {
        en.forward(&mut f, t)?;
    }
    let same = |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
    let (mut i, mut step, mut n, mut ok, mut restores) = (0usize, 0usize, 0usize, 0usize, 0usize);
    while i < seq.len() {
        step += 1;
        let wrong = |j: usize| (seq[i.min(seq.len() - 1)] + 77 + j as u32) % 248_000;
        match step % 5 {
            0 => {
                n += 1;
                ok += same(&en.forward(&mut f, seq[i])?.logits, &serial[i]) as usize;
                i += 1;
            }
            3 => {
                // a detour the state must forget: a partly kept window of wrong tokens
                let ck = en.checkpoint(&mut f)?.ok_or("no checkpoint")?;
                en.forward_window_pending(&mut f, &(0..5).map(wrong).collect::<Vec<_>>())?;
                en.window_accept(&mut f, 1 + step % 4)?;
                en.restore(&mut f, &ck)?;
                restores += 1;
            }
            _ => {
                let t = 1 + (step * 5) % 8;
                let keep = (1 + (step * 3) % t).min(seq.len() - i);
                let win: Vec<u32> = (0..t).map(|j| if j < keep { seq[i + j] } else { wrong(j) }).collect();
                let lw = en.forward_window_pending(&mut f, &win)?;
                en.window_accept(&mut f, keep)?;
                n += keep;
                ok += (0..keep).filter(|&j| same(&lw[j], &serial[i + j])).count();
                i += keep;
            }
        }
    }
    eprintln!("mixed with single tokens and {restores} restores: {ok}/{n} kept rows bitwise equal over {step} steps");
    if ok != n {
        return Err("a window mixed with other steps changed the state".into());
    }
    // timing: windows of T vs T serial forwards, continuing from the current state
    for t in 1..=8usize {
        let toks: Vec<u32> = seq[..t].to_vec();
        let mut ws = vec![];
        let mut ss = vec![];
        for _ in 0..20 {
            let t0 = std::time::Instant::now();
            en.forward_window_greedy(&mut b, &toks)?;
            en.window_accept(&mut b, t)?;
            ws.push(t0.elapsed().as_secs_f64() * 1e3);
            let t0 = std::time::Instant::now();
            for &x in &toks {
                en.forward_greedy(&mut c, x)?;
            }
            ss.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        ws.sort_by(|x, y| x.partial_cmp(y).unwrap());
        ss.sort_by(|x, y| x.partial_cmp(y).unwrap());
        eprintln!("T={t}: window {:.2} ms vs {t} serial {:.2} ms ({:.2} ms/row)", ws[10], ss[10], ws[10] / t as f64);
    }
    if equal != rows || greedy_ok != greedy_rows {
        return Err("window results differ from serial".into());
    }
    Ok(())
}

/// Prompt-lookup drafts (E058): the tokens that followed the most recent earlier occurrence of the longest suffix of
/// `hist` (length 4 down to `nmin`), at most `max` of them.
fn lookup_drafts(hist: &[u32], nmin: usize, max: usize) -> Vec<u32> {
    let len = hist.len();
    for n in (nmin.max(1)..=4).rev() {
        if len <= n {
            continue;
        }
        let suf = &hist[len - n..];
        for i in (0..len - n).rev() {
            if &hist[i..i + n] == suf {
                let end = (i + n + max).min(len);
                if end > i + n {
                    return hist[i + n..end].to_vec();
                }
            }
        }
    }
    vec![]
}

/// Rows of `n` handled by full-logit windows in `window_test`'s alternating schedule.
fn lw_rows(sizes: &[usize], n: usize) -> usize {
    let (mut i, mut si, mut r) = (0usize, 0usize, 0usize);
    while i < n {
        let t = sizes[si % sizes.len()].min(n - i);
        si += 1;
        if si % 2 == 0 {
            r += t;
        }
        i += t;
    }
    r
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let r = match args.first().map(String::as_str) {
        Some("inspect-model") => inspect(&args[1..]),
        Some("tensor-stats") => tensor_stats(&args[1..]),
        Some("expert-delta") => expert_delta(&args[1..]),
        Some("q6-refit") => q6_refit(&args[1..]),
        Some("ref-forward") => ref_forward(&args[1..]),
        Some("window-test") => window_test(&args[1..]),
        Some("joint-test") => joint_test(&args[1..]),
        Some("part-test") => part_test(&args[1..]),
        Some("mtp-accept") => mtp_accept(&args[1..]),
        Some("generate") => generate(&args[1..]),
        Some("--serve") | Some("serve") => serve::serve(&args[1..]),
        Some("doctor") => doctor(),
        Some("oracle-compare") => oracle_compare(&args[1..]),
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
