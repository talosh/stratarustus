//! L0: device MoE (route + gate/up + down) vs wm-ref (route, scalar Q6_K dequant) on real layer weights (WM_GGUF).
use wm_cpu::dequant::{dequant_row, row_bytes, Q6_K};
use wm_cuda::*;

#[test]
fn moe_matches_reference() {
    let Some(dev) = gpu_tests_enabled() else {
        return;
    };
    let Ok(p) = std::env::var("WM_GGUF") else {
        eprintln!("skipped: set WM_GGUF");
        return;
    };
    set_device(dev).unwrap();
    let g = wm_core::gguf::GgufFile::open(&p).unwrap();
    let get = |n: &str| g.tensor_data(g.tensor(n).unwrap());
    let (dim, ff, ne, k) = (2048usize, 512usize, 256usize, 8usize);
    let (gb, ub, db) = (get("blk.7.ffn_gate_exps.weight"), get("blk.7.ffn_up_exps.weight"), get("blk.7.ffn_down_exps.weight"));
    let (dg, du, dd) = (DeviceBuffer::from_slice(gb).unwrap(), DeviceBuffer::from_slice(ub).unwrap(), DeviceBuffer::from_slice(db).unwrap());
    let mut seed = 9u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    for trial in 0..4 {
        let x: Vec<f32> = (0..dim).map(|_| rnd()).collect();
        let logits: Vec<f32> = (0..ne).map(|_| rnd() * 4.0).collect();
        let chosen = wm_ref::route(&logits, k);
        // reference
        let row = |b: &[u8], r: usize, kk: usize| {
            let rb = row_bytes(Q6_K, kk);
            let mut v = vec![0f32; kk];
            dequant_row(Q6_K, &b[r * rb..(r + 1) * rb], &mut v);
            v
        };
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(&p, &q)| p as f64 * q as f64).sum::<f64>();
        let mut want = vec![0f64; dim];
        for &(e, w) in &chosen {
            let a: Vec<f32> = (0..ff)
                .map(|r| {
                    let gv = dot(&row(gb, e * ff + r, dim), &x) as f32;
                    let uv = dot(&row(ub, e * ff + r, dim), &x) as f32;
                    gv / (1.0 + (-gv).exp()) * uv
                })
                .collect();
            for d in 0..dim {
                want[d] += w as f64 * dot(&row(db, e * dim + d, ff), &a);
            }
        }
        // device
        let dl = DeviceBuffer::from_slice(&logits).unwrap();
        let mut ids = DeviceBuffer::<i32>::new(k).unwrap();
        let mut wts = DeviceBuffer::<f32>::new(k).unwrap();
        moe_route(&dl, ne, k, &mut ids, &mut wts).unwrap();
        let gi = ids.to_vec().unwrap();
        let gw = wts.to_vec().unwrap();
        for (j, &(e, w)) in chosen.iter().enumerate() {
            assert_eq!(gi[j] as usize, e, "trial {trial}: route slot {j}");
            assert!((gw[j] - w).abs() < 1e-5, "trial {trial}: weight slot {j}: {} vs {w}", gw[j]);
        }
        let dx = DeviceBuffer::from_slice(&x).unwrap();
        let mut a = DeviceBuffer::<f32>::new(k * ff).unwrap();
        let mut y = DeviceBuffer::<f32>::new(dim).unwrap();
        moe_gate_up_q6k(&dg, &du, &ids, &dx, &mut a, ff, dim, k).unwrap();
        moe_down_q6k(&dd, &ids, &wts, &a, &mut y, ff, dim, k).unwrap();
        let got = y.to_vec().unwrap();
        let (mut e2, mut n2) = (0f64, 0f64);
        for (p, q) in got.iter().zip(&want) {
            e2 += (*p as f64 - q).powi(2);
            n2 += q * q;
        }
        let rel = (e2 / n2).sqrt();
        eprintln!("trial {trial}: experts {:?}, y rel L2 {rel:.2e}", gi);
        assert!(rel < 1e-5, "trial {trial}: rel L2 {rel}");
    }
    let x = DeviceBuffer::from_slice(&vec![0.1f32; dim]).unwrap();
    let mut ids = DeviceBuffer::from_slice(&[3i32, 40, 77, 100, 150, 180, 200, 250]).unwrap();
    let wts = DeviceBuffer::from_slice(&[0.125f32; 8]).unwrap();
    let mut a = DeviceBuffer::<f32>::new(k * ff).unwrap();
    let mut y = DeviceBuffer::<f32>::new(dim).unwrap();
    let ms_gu = time_ms(50, || moe_gate_up_q6k(&dg, &du, &ids, &x, &mut a, ff, dim, k)).unwrap();
    let ms_d = time_ms(50, || moe_down_q6k(&dd, &ids, &wts, &a, &mut y, ff, dim, k)).unwrap();
    let per = (ff * dim / 256 * 210) as f64;
    eprintln!(
        "gate+up 8 experts: {:.1} us ({:.0} GB/s); down: {:.1} us ({:.0} GB/s)",
        ms_gu * 1e3,
        16.0 * per / ms_gu as f64 / 1e6,
        ms_d * 1e3,
        8.0 * per / ms_d as f64 / 1e6
    );
    ids.copy_from(&[0i32; 8]).unwrap();
}
