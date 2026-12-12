//! L0: attention decode on the GPU vs wm-ref::attn_core over 40 successive positions (the KV cache carries).
use wm_cuda::*;

fn rnd(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}

#[test]
fn attn_decode_matches_reference() {
    let Some(dev) = gpu_tests_enabled() else {
        return;
    };
    set_device(dev).unwrap();
    let mut seed = 5u64;
    let qn: Vec<f32> = (0..256).map(|_| 1.0 + 0.3 * rnd(&mut seed)).collect();
    let kn: Vec<f32> = (0..256).map(|_| 1.0 + 0.3 * rnd(&mut seed)).collect();
    let (dqn, dkn) = (DeviceBuffer::from_slice(&qn).unwrap(), DeviceBuffer::from_slice(&kn).unwrap());
    let mut st = AttnDevState::new().unwrap();
    let mut kv = wm_ref::KvCache::default();
    let mut o = DeviceBuffer::<f32>::new(4096).unwrap();
    let mut worst = 0f64;
    for pos in 0..40 {
        let qg: Vec<f32> = (0..8192).map(|_| rnd(&mut seed) * 3.0).collect();
        let k: Vec<f32> = (0..512).map(|_| rnd(&mut seed) * 3.0).collect();
        let v: Vec<f32> = (0..512).map(|_| rnd(&mut seed)).collect();
        let want = wm_ref::attn_core(&qn, &kn, &qg, &k, &v, pos, 64, 1e7, &mut kv);
        let (dq, dk, dv) = (DeviceBuffer::from_slice(&qg).unwrap(), DeviceBuffer::from_slice(&k).unwrap(), DeviceBuffer::from_slice(&v).unwrap());
        attn_decode(&dq, &dk, &dv, &dqn, &dkn, &mut st, &mut o, pos, 64, 1e7, 1e-6).unwrap();
        let got = o.to_vec().unwrap();
        let (mut e2, mut n2) = (0f64, 0f64);
        for (x, y) in got.iter().zip(&want) {
            e2 += ((x - y) as f64).powi(2);
            n2 += (*y as f64).powi(2);
        }
        let rel = (e2 / n2).sqrt();
        worst = worst.max(rel);
        // C3: f16 KV storage is the default (relative rounding 2^-11 per stored value); WM_KV=f32 is exact to 1e-4
        let tol = if kv16() != 0 { 1e-3 } else { 1e-4 };
        assert!(rel < tol, "pos {pos}: rel L2 {rel}");
    }
    eprintln!("attention decode, 40 positions: worst rel L2 {worst:.2e}");
}
