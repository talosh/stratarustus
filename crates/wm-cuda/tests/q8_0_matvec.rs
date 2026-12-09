//! L0: the Q8_0 matvec kernel against wm-cpu's scalar reference, on Qwen4 shapes. Needs WM_GPU_TESTS=1.
use wm_cpu::q8_0;
use wm_cuda::*;

fn lcg(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}

#[test]
fn q8_0_matvec_matches_reference() {
    let Some(dev) = gpu_tests_enabled() else {
        eprintln!("skipped: set WM_GPU_TESTS=1");
        return;
    };
    set_device(dev).unwrap();
    let mut seed = 42u64;
    // (rows, k): attn_k/v 2048->512, shexp down 512->2048, hc_down 8192->256, ssm_out 4096->2048, plus a ragged count
    for &(rows, k) in &[
        (512usize, 2048usize),
        (2048, 512),
        (256, 8192),
        (2048, 4096),
        (37, 96),
    ] {
        let wf: Vec<f32> = (0..rows * k).map(|_| lcg(&mut seed)).collect();
        let mut w = vec![];
        for r in wf.chunks_exact(k) {
            q8_0::quantize_row(r, &mut w);
        }
        for t in 1..=4 {
            let x: Vec<f32> = (0..t * k).map(|_| lcg(&mut seed)).collect();
            let want = q8_0::matvec_ref(&w, rows, k, &x, t);
            let (dw, dx) = (
                DeviceBuffer::from_slice(&w).unwrap(),
                DeviceBuffer::from_slice(&x).unwrap(),
            );
            let mut dy = DeviceBuffer::<f32>::new(t * rows).unwrap();
            q8_0_matvec_f32(&dw, &dx, &mut dy, rows, k, t).unwrap();
            let got = dy.to_vec().unwrap();
            let mut worst = 0f64;
            for (g, r) in got.iter().zip(&want) {
                let e = (*g as f64 - *r as f64).abs() / (1.0 + r.abs() as f64);
                worst = worst.max(e);
            }
            // f32 accumulation over k terms vs f64 reference: relative error ~ sqrt(k) * 2^-24 * |terms|
            assert!(
                worst < 1e-4,
                "rows {rows} k {k} t {t}: worst rel err {worst:e}"
            );
        }
    }
}

#[test]
fn q8_0_matvec_bandwidth() {
    let Some(dev) = gpu_tests_enabled() else {
        return;
    };
    set_device(dev).unwrap();
    // attn_qkv-like 2048 -> 8192 (17.8 MB of Q8_0)
    let (rows, k) = (8192usize, 2048usize);
    let w = vec![1u8; rows * k / 32 * 34];
    let dw = DeviceBuffer::from_slice(&w).unwrap();
    for t in 1..=4 {
        let dx = DeviceBuffer::from_slice(&vec![0.5f32; t * k]).unwrap();
        let mut dy = DeviceBuffer::<f32>::new(t * rows).unwrap();
        let ms = time_ms(20, || q8_0_matvec_f32(&dw, &dx, &mut dy, rows, k, t)).unwrap();
        eprintln!(
            "q8_0 matvec f32 {rows}x{k} T={t}: {:.1} us, {:.0} GB/s of weights",
            ms * 1e3,
            w.len() as f64 / ms as f64 / 1e6
        );
    }
}
