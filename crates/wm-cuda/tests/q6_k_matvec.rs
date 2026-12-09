//! L0: Q6_K matvec vs wm-cpu's scalar dequant (on random blocks, then on a real expert if WM_GGUF is set).
use wm_cpu::dequant::{dequant_row, Q6K_BLOCK, Q6_K};
use wm_cuda::*;

fn check(w: &[u8], rows: usize, k: usize, label: &str) {
    let mut seed = 1u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    let dw = DeviceBuffer::from_slice(w).unwrap();
    for t in 1..=4 {
        let x: Vec<f32> = (0..t * k).map(|_| rnd()).collect();
        let rb = k / 256 * Q6K_BLOCK;
        let mut want = vec![0f32; t * rows];
        let mut buf = vec![0f32; k];
        for r in 0..rows {
            dequant_row(Q6_K, &w[r * rb..(r + 1) * rb], &mut buf);
            for tt in 0..t {
                want[tt * rows + r] = buf.iter().zip(&x[tt * k..(tt + 1) * k]).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() as f32;
            }
        }
        let dx = DeviceBuffer::from_slice(&x).unwrap();
        let mut dy = DeviceBuffer::<f32>::new(t * rows).unwrap();
        q6_k_matvec_f32(&dw, 0, &dx, &mut dy, rows, k, t).unwrap();
        let got = dy.to_vec().unwrap();
        let (mut e2, mut n2) = (0f64, 0f64);
        for (a, b) in got.iter().zip(&want) {
            e2 += ((a - b) as f64).powi(2);
            n2 += (*b as f64).powi(2);
        }
        let rel = (e2 / n2).sqrt();
        eprintln!("{label} {rows}x{k} T={t}: rel L2 {rel:.2e}");
        assert!(rel < 1e-5, "{label}: rel L2 {rel}");
    }
}

#[test]
fn q6_k_matches_reference() {
    let Some(dev) = gpu_tests_enabled() else {
        return;
    };
    set_device(dev).unwrap();
    let (rows, k) = (512, 2048);
    let mut seed = 7u64;
    let mut w = vec![0u8; rows * k / 256 * Q6K_BLOCK];
    for (i, b) in w.iter_mut().enumerate() {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *b = (seed >> 33) as u8;
        // keep the f16 scale d small and finite: the last two bytes of each block
        let o = i % Q6K_BLOCK;
        if o == 208 {
            *b = 0x00;
        } else if o == 209 {
            *b = 0x20; // d = 2^-7
        }
    }
    check(&w, rows, k, "random");
    if let Ok(p) = std::env::var("WM_GGUF") {
        let g = wm_core::gguf::GgufFile::open(&p).unwrap();
        for (name, rows, k) in [("blk.0.ffn_gate_exps.weight", 512, 2048), ("blk.0.ffn_down_exps.weight", 2048, 512)] {
            let t = g.tensor(name).unwrap();
            let e = 17; // one expert
            let per = rows * k / 256 * Q6K_BLOCK;
            check(&g.tensor_data(t)[e * per..(e + 1) * per], rows, k, name);
        }
    }
}
