//! L0: GDN decode step on the GPU vs wm-ref::gdn_core, over several steps (the state carries), on real layer-0
//! weights when WM_GGUF is set (else random weights in realistic ranges).
use wm_cuda::*;

fn rnd(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}

#[test]
fn gdn_step_matches_reference() {
    let Some(dev) = gpu_tests_enabled() else {
        return;
    };
    set_device(dev).unwrap();
    let mut seed = 3u64;
    let (conv, a, dt, norm) = match std::env::var("WM_GGUF") {
        Ok(p) => {
            let g = wm_core::gguf::GgufFile::open(&p).unwrap();
            let f = |n: &str| -> Vec<f32> {
                g.tensor_data(g.tensor(n).unwrap()).chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
            };
            (f("blk.0.ssm_conv1d.weight"), f("blk.0.ssm_a"), f("blk.0.ssm_dt.bias"), f("blk.0.ssm_norm.weight"))
        }
        Err(_) => (
            (0..8192 * 4).map(|_| rnd(&mut seed) * 0.5).collect(),
            (0..32).map(|_| -(rnd(&mut seed).abs() * 4.0 + 0.1)).collect(),
            (0..32).map(|_| rnd(&mut seed)).collect(),
            (0..128).map(|_| 1.0 + 0.1 * rnd(&mut seed)).collect(),
        ),
    };
    let w = GdnWeights {
        conv_w: DeviceBuffer::from_slice(&conv).unwrap(),
        a: DeviceBuffer::from_slice(&a).unwrap(),
        dt_bias: DeviceBuffer::from_slice(&dt).unwrap(),
        norm: DeviceBuffer::from_slice(&norm).unwrap(),
    };
    let mut dst = GdnDevState::new().unwrap();
    let mut rst = wm_ref::GdnState::new();
    let mut o = DeviceBuffer::<f32>::new(4096).unwrap();
    for step in 0..6 {
        let raw: Vec<f32> = (0..8192).map(|_| rnd(&mut seed) * 2.0).collect();
        let z: Vec<f32> = (0..4096).map(|_| rnd(&mut seed) * 2.0).collect();
        let b: Vec<f32> = (0..32).map(|_| rnd(&mut seed) * 2.0).collect();
        let av: Vec<f32> = (0..32).map(|_| rnd(&mut seed) * 2.0).collect();
        let want = wm_ref::gdn_core(&conv, &a, &dt, &norm, &raw, &z, &b, &av, &mut rst);
        let (dr, dz, db, da) = (
            DeviceBuffer::from_slice(&raw).unwrap(),
            DeviceBuffer::from_slice(&z).unwrap(),
            DeviceBuffer::from_slice(&b).unwrap(),
            DeviceBuffer::from_slice(&av).unwrap(),
        );
        gdn_step(&w, &mut dst, &dr, &dz, &db, &da, &mut o, 1e-6).unwrap();
        let got = o.to_vec().unwrap();
        let (mut e2, mut n2) = (0f64, 0f64);
        for (x, y) in got.iter().zip(&want) {
            e2 += ((x - y) as f64).powi(2);
            n2 += (*y as f64).powi(2);
        }
        let s_got = dst.s.to_vec().unwrap();
        let (mut se2, mut sn2) = (0f64, 0f64);
        for (x, y) in s_got.iter().zip(&rst.s) {
            se2 += ((x - y) as f64).powi(2);
            sn2 += (*y as f64).powi(2);
        }
        let (rel, srel) = ((e2 / n2).sqrt(), (se2 / sn2).sqrt());
        eprintln!("step {step}: o rel L2 {rel:.2e}, state rel L2 {srel:.2e}");
        assert!(rel < 1e-4 && srel < 1e-4, "step {step}: o {rel}, state {srel}");
    }
}
