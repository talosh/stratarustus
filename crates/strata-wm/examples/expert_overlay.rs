//! Test models for the Q4 / Q5 expert path without the Q4 / Q5 files (branch p40): a GGUF holding only the routed experts of
//! some layers, requantised. Given before the trunk on the command line it wins over the trunk's tensors:
//!   expert_overlay <source trunk.gguf> <out.gguf> 0=q4/q4/q5 16=q4/q4/q6 24=q5/q5/q6     (types of gate / up / down)
//!   strata-wm ref-forward out --gpu 0 --expert-vram 1 ... <out.gguf> <trunk.gguf> <ple-shard.gguf>
//! The quantisers are wm-cpu's plain ones: for checking the engine, not for judging Q4 or Q5 quality.
use std::io::Write;
use wm_core::gguf::GgufFile;
use wm_cpu::dequant::{dequant_row, row_bytes, Q4_K, Q5_K, Q6_K};

fn quantise(src: &[u8], sty: u32, k: usize, rows: usize, ty: u32) -> Vec<u8> {
    let (srb, rb) = (row_bytes(sty, k), row_bytes(ty, k));
    let mut out = vec![0u8; rows * rb];
    let per = rows.div_ceil(8);
    std::thread::scope(|s| {
        for (o, i) in out.chunks_mut(per * rb).zip(src.chunks(per * srb)) {
            s.spawn(move || {
                let (mut x, mut b) = (vec![0f32; k], vec![]);
                for (o, i) in o.chunks_exact_mut(rb).zip(i.chunks_exact(srb)) {
                    dequant_row(sty, i, &mut x);
                    b.clear();
                    match ty {
                        Q6_K => wm_cpu::q6_k::quantize_row(&x, &mut b),
                        _ => wm_cpu::q45_k::quantize_row(&x, ty == Q5_K, &mut b),
                    }
                    o.copy_from_slice(&b);
                }
            });
        }
    });
    out
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let [src, out, specs @ ..] = a.as_slice() else { return Err("expert_overlay <source.gguf> <out.gguf> <layer>=<q4|q5|q6>/<..>/<..> ...".into()) };
    let g = GgufFile::open(src)?;
    let mut want = vec![];
    for s in specs {
        let (l, t) = s.split_once('=').ok_or("layer=types")?;
        let ty = t.split('/').map(|t| match t { "q4" => Ok(Q4_K), "q5" => Ok(Q5_K), "q6" => Ok(Q6_K), _ => Err(format!("type {t}")) }).collect::<Result<Vec<_>, _>>()?;
        if ty.len() != 3 {
            return Err(format!("{s}: three types").into());
        }
        for (n, ty) in ["gate", "up", "down"].iter().zip(ty) {
            let name = format!("blk.{l}.ffn_{n}_exps.weight");
            want.push((g.tensor(&name).ok_or(format!("{name}: not in {src}"))?, ty));
        }
    }
    // GGUF v3: magic, version, tensor count, no metadata, the directory, then the data at 32-byte alignment
    let mut h = b"GGUF".to_vec();
    h.extend(3u32.to_le_bytes());
    h.extend((want.len() as u64).to_le_bytes());
    h.extend(0u64.to_le_bytes());
    let mut off = 0u64;
    for (t, ty) in &want {
        h.extend((t.name.len() as u64).to_le_bytes());
        h.extend(t.name.as_bytes());
        h.extend((t.dims.len() as u32).to_le_bytes());
        t.dims.iter().for_each(|d| h.extend(d.to_le_bytes()));
        h.extend(ty.to_le_bytes());
        h.extend(off.to_le_bytes());
        let n: u64 = t.dims.iter().product();
        off += (n / 256 * row_bytes(*ty, 256) as u64).next_multiple_of(32);
    }
    h.resize(h.len().next_multiple_of(32), 0);
    let mut f = std::io::BufWriter::new(std::fs::File::create(out)?);
    f.write_all(&h)?;
    for (t, ty) in want {
        let (k, rows) = (t.dims[0] as usize, t.dims[1..].iter().product::<u64>() as usize);
        let mut b = quantise(g.tensor_data(t), t.type_id, k, rows, ty);
        b.resize(b.len().next_multiple_of(32), 0);
        f.write_all(&b)?;
        println!("{} -> type {ty}, {} MiB", t.name, b.len() >> 20);
    }
    f.flush()?;
    Ok(())
}
