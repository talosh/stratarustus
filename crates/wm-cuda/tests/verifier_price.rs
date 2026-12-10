//! Verifier pricing (OPTIMIZATION_TRIALS, large experiment step 1): one weight read for T = 2..4 rows vs T serial
//! T = 1 reads, on the per-card H2 shard shapes, cold (copies rotated, > L2). Also asserts that every row of the
//! width-T kernel is bit-identical to the T = 1 kernel. Needs WM_GPU_TESTS=1 and WM_GGUF=<Q6 trunk>; WM_PRICE_TMAX=8 prices T up to 8.
use wm_cuda::*;

#[test]
fn verifier_width_pricing() {
    let Some(dev) = gpu_tests_enabled() else {
        return;
    };
    let Ok(p) = std::env::var("WM_GGUF") else {
        return;
    };
    set_device(dev).unwrap();
    let g = wm_core::gguf::GgufFile::open(&p).unwrap();
    // a pool of real Q8_0 blocks: every layer's attn_qkv / ssm_out / attn_q (the values only matter for bit checks)
    let mut pool: Vec<u8> = vec![];
    for l in 0..40 {
        for n in ["attn_qkv.weight", "attn_gate.weight", "ssm_out.weight", "attn_q.weight", "attn_output.weight"] {
            if let Some(t) = g.tensor(&format!("blk.{l}.{n}")) {
                pool.extend_from_slice(g.tensor_data(t));
            }
        }
    }
    let nblk = pool.len() / 34;
    // (name, rows, k, matrices per token per card)
    let shapes = [
        ("gdn in (packed)", 6176usize, 2048usize, 30usize),
        ("attn in (packed)", 4608, 2048, 10),
        ("mixer out", 2048, 2048, 40),
        ("shared gate/up", 256, 2048, 80),
        ("shared down", 2048, 256, 40),
        ("head half", 124160, 2048, 1),
    ];
    let mut seed = 11u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    let tmax: usize = std::env::var("WM_PRICE_TMAX").ok().and_then(|v| v.parse().ok()).unwrap_or(4).clamp(1, 8);
    let mut total = [0f64; 9];
    for (name, rows, k, per_tok) in shapes {
        let bytes = rows * k / 32 * 34;
        let copies = (96usize << 20).div_ceil(bytes).clamp(1, 24);
        let mats: Vec<Q8Planes> = (0..copies)
            .map(|_| {
                let start = (rnd() as usize % (nblk - rows * k / 32)) * 34;
                Q8Planes::from_gguf(&pool[start..start + bytes]).unwrap()
            })
            .collect();
        let xq: Vec<i8> = (0..8 * k).map(|_| (rnd() % 255) as i32 as i8).map(|v| v.wrapping_sub(127)).collect();
        let xd: Vec<f32> = (0..8 * k / 32).map(|_| (rnd() % 1000) as f32 * 1e-4 + 1e-3).collect();
        let (dq, dd) = (DeviceBuffer::from_slice(&xq).unwrap(), DeviceBuffer::from_slice(&xd).unwrap());
        let mut y = DeviceBuffer::<f32>::new(8 * rows).unwrap();
        let mut y1 = DeviceBuffer::<f32>::new(rows).unwrap();
        // bit-identity: every row j of width t equals the width-1 kernel on input row j
        for t in 1..=tmax {
            mats[0].matvec_t(&dq, &dd, &mut y, rows, k, t).unwrap();
            let yt = y.to_vec().unwrap();
            for j in 0..t {
                let (qj, dj) = (DeviceBuffer::from_slice(&xq[j * k..(j + 1) * k]).unwrap(), DeviceBuffer::from_slice(&xd[j * k / 32..(j + 1) * k / 32]).unwrap());
                mats[0].matvec(&qj, &dj, &mut y1, rows, k).unwrap();
                let a: Vec<u32> = y1.to_vec().unwrap().iter().map(|v| v.to_bits()).collect();
                let b: Vec<u32> = yt[j * rows..(j + 1) * rows].iter().map(|v| v.to_bits()).collect();
                assert_eq!(a, b, "{name}: width {t} row {j}");
            }
        }
        let mut line = format!("{name:18} {rows:6}x{k:4} ({:5.2} MB, {copies:2} copies):", bytes as f64 / 1e6);
        let mut t1 = 0f64;
        for t in 1..=tmax {
            let mut i = 0usize;
            let us = 1e3 * time_ms(4 * copies.max(25), || {
                i += 1;
                mats[i % copies].matvec_t(&dq, &dd, &mut y, rows, k, t)
            })
            .unwrap() as f64;
            if t == 1 {
                t1 = us;
            }
            total[t] += us * per_tok as f64;
            line += &format!("  T{t} {us:7.1} us ({:4.2}x T1, {:3.0} GB/s)", us / t1, bytes as f64 / us / 1e3);
        }
        eprintln!("{line}");
    }
    eprintln!(
        "per card per token (these projections only): T1 {:.2} ms; one T-row window vs T serial tokens: T2 {:.2} vs {:.2}, T3 {:.2} vs {:.2}, T4 {:.2} vs {:.2} ms",
        total[1] / 1e3,
        total[2] / 1e3,
        2.0 * total[1] / 1e3,
        total[3] / 1e3,
        3.0 * total[1] / 1e3,
        total[4] / 1e3,
        4.0 * total[1] / 1e3
    );
}
