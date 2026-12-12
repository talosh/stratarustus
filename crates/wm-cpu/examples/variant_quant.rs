//! Expert requantisation for model variants (tools/variant_trunk.py): raw GGUF tensor bytes in, raw bytes out.
//!   variant_quant q8-to-q6 <in.q8_0> <out.q6_k>          Q8_0 -> Q6_K, row-major blocks (row length a multiple of 256)
//!   variant_quant compare <bf16> <q6_k> [<n_blocks>]     relative rms error against the BF16 weights: the given Q6_K
//!                                                        file, ours from BF16, ours from Q8_0(BF16)
use std::io::{Read, Seek, SeekFrom, Write};
use wm_cpu::{dequant, q6_k, q8_0};

const THREADS: usize = 16;
const CHUNK: usize = 1 << 14; // 256-weight blocks per thread and pass

fn rel(x: &[f32], y: &[f32]) -> (f64, f64) {
    x.iter().zip(y).fold((0.0, 0.0), |(e, s), (&a, &b)| (e + ((a - b) as f64).powi(2), s + (a as f64).powi(2)))
}

fn q8_to_q6(inp: &str, out: &str) -> std::io::Result<()> {
    let mut f = std::fs::File::open(inp)?;
    let len = f.metadata()?.len() as usize;
    let q8b = 8 * q8_0::BLOCK_BYTES; // 8 Q8_0 blocks = one Q6_K block
    assert_eq!(len % q8b, 0, "not whole 256-weight blocks");
    let mut o = std::io::BufWriter::new(std::fs::File::create(out)?);
    let (mut e2, mut s2) = (0f64, 0f64);
    let mut left = len;
    while left > 0 {
        let n = left.min(THREADS * CHUNK * q8b);
        let mut b = vec![0u8; n];
        f.read_exact(&mut b)?;
        let parts: Vec<(Vec<u8>, f64, f64)> = std::thread::scope(|s| {
            let hs: Vec<_> = b
                .chunks(CHUNK * q8b)
                .map(|c| {
                    s.spawn(move || {
                        let n = c.len() / q8b * 256;
                        let x = q8_0::dequantize_row(c, n);
                        let mut v = Vec::with_capacity(n / 256 * q6_k::BLOCK_BYTES);
                        q6_k::quantize_row_lsq(&x, &mut v);
                        let mut y = vec![0f32; n];
                        dequant::dequant_row(dequant::Q6_K, &v, &mut y);
                        let (e, s) = rel(&x, &y);
                        (v, e, s)
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (v, e, s) in parts {
            o.write_all(&v)?;
            e2 += e;
            s2 += s;
        }
        left -= n;
    }
    o.flush()?;
    println!("{:.6}", (e2 / s2).sqrt());
    Ok(())
}

fn compare(bf16: &str, q6: &str, n_blocks: usize) -> std::io::Result<()> {
    let rd = |p: &str, n: usize| -> std::io::Result<Vec<u8>> {
        let mut f = std::fs::File::open(p)?;
        f.seek(SeekFrom::Start(0))?;
        let mut b = vec![0u8; n];
        f.read_exact(&mut b)?;
        Ok(b)
    };
    let n = n_blocks * 256;
    let x: Vec<f32> = rd(bf16, 2 * n)?.chunks_exact(2).map(|c| dequant::bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
    let theirs = rd(q6, n_blocks * q6_k::BLOCK_BYTES)?;
    let show = |what: &str, b: &[u8]| {
        let mut y = vec![0f32; n];
        dequant::dequant_row(dequant::Q6_K, b, &mut y);
        let (e, s) = rel(&x, &y);
        println!("{what:28} rel rms {:.6}", (e / s).sqrt());
    };
    show("given Q6_K", &theirs);
    let (mut a, mut b, mut q8, mut c) = (vec![], vec![], vec![], vec![]);
    q6_k::quantize_row(&x, &mut a);
    show("quantize_row(BF16)", &a);
    q6_k::quantize_row_lsq(&x, &mut b);
    show("quantize_row_lsq(BF16)", &b);
    q8_0::quantize_row(&x, &mut q8);
    let x8 = q8_0::dequantize_row(&q8, n);
    let (e, s) = rel(&x, &x8);
    println!("{:28} rel rms {:.6}", "Q8_0(BF16)", (e / s).sqrt());
    q6_k::quantize_row_lsq(&x8, &mut c);
    show("quantize_row_lsq(Q8_0(BF16))", &c);
    Ok(())
}

fn main() -> std::io::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    match a.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["q8-to-q6", i, o] => q8_to_q6(i, o),
        ["compare", x, q] => compare(x, q, 1 << 16),
        ["compare", x, q, n] => compare(x, q, n.parse().expect("n_blocks")),
        _ => {
            eprintln!("usage: variant_quant q8-to-q6 <in> <out> | compare <bf16> <q6_k> [<n_blocks>]");
            std::process::exit(2)
        }
    }
}
