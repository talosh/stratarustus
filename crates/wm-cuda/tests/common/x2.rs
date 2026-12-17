//! Shared body of the two-plane L0 tests (x2f.rs, x2a.rs).
use wm_cpu::{hc, q8_0};
use wm_cuda::*;

fn rng(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}
fn deq(blocks: &[u8], rows: usize, k: usize) -> Vec<f64> {
    let mut w = vec![0f64; rows * k];
    for (i, b) in blocks.chunks_exact(34).enumerate() {
        let d = f16(u16::from_le_bytes([b[0], b[1]]));
        for j in 0..32 {
            w[i * 32 + j] = d * (b[2 + j] as i8) as f64;
        }
    }
    w
}
fn f16(h: u16) -> f64 {
    let (s, e, m) = ((h >> 15) as i32, ((h >> 10) & 31) as i32, (h & 1023) as f64);
    let v = if e == 0 { m * 2f64.powi(-24) } else { (1.0 + m / 1024.0) * 2f64.powi(e - 15) };
    if s == 1 { -v } else { v }
}
fn rel_l2(a: &[f32], r: &[f64]) -> f64 {
    let (mut e, mut n) = (0f64, 0f64);
    for (&x, &y) in a.iter().zip(r) {
        e += (x as f64 - y) * (x as f64 - y);
        n += y * y;
    }
    (e / n.max(1e-300)).sqrt()
}
/// int8 (pass 1 only) result on the CPU, to show the gain
fn int8_ref(w: &[f64], x: &[f32], rows: usize, k: usize, t: usize) -> Vec<f64> {
    let mut xq = vec![0f64; t * k];
    for (b, blk) in x.chunks_exact(32).enumerate() {
        let a = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = a / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        for j in 0..32 {
            xq[b * 32 + j] = (blk[j] * id).round_ties_even() as f64 * d as f64;
        }
    }
    matmul(w, &xq, rows, k, t)
}
fn matmul(w: &[f64], x: &[f64], rows: usize, k: usize, t: usize) -> Vec<f64> {
    let mut y = vec![0f64; t * rows];
    for tt in 0..t {
        for r in 0..rows {
            y[tt * rows + r] = (0..k).map(|i| w[r * k + i] * x[tt * k + i]).sum();
        }
    }
    y
}
/// activations with realistic heavy tails plus adversarial blocks
fn acts(t: usize, k: usize, seed: &mut u64) -> Vec<f32> {
    let mut x: Vec<f32> = (0..t * k)
        .map(|i| {
            let v = rng(seed);
            if i % 997 == 5 { v * 40.0 } else { v }
        })
        .collect();
    let nb = t * k / 32;
    for (n, b) in [3usize, 7, 11, 13, 17, 19].iter().enumerate() {
        let b = (b * 31 + n) % nb;
        let blk = &mut x[b * 32..b * 32 + 32];
        match n {
            0 => blk.fill(0.0),                                                                    // zero block
            1 => { blk.fill(1e-3); blk[5] = 3e4; }                                                 // lone outlier
            2 => blk.fill(-2.5),                                                                   // constant
            3 => { for (j, v) in blk.iter_mut().enumerate() { *v = (j as f32 - 15.5) * 0.5 + 0.25; } blk[0] = 63.5; } // half steps
            4 => { for (j, v) in blk.iter_mut().enumerate() { *v = if j % 2 == 0 { 1e15 } else { -7e14 }; } } // extreme
            _ => { for v in blk.iter_mut() { *v *= 1e-30; } }                                      // tiny
        }
    }
    x
}

/// The L0 checks under `WM_ACT=<mode>` (x2f: fixed plane-2 scale; x2: adaptive, PP-7 fused chunk kernels).
pub fn run(mode: &str) {
    std::env::set_var("WM_ACT", mode);
    let Some(dev) = gpu_tests_enabled() else {
        eprintln!("skipped: set WM_GPU_TESTS=1");
        return;
    };
    set_device(dev).unwrap();
    assert!(act_passes() == 2 && act_fixed() == (mode == "x2f"), "WM_ACT={mode} not seen by the kernels");
    let mut seed = 5u64;
    for &(rows, k) in &[(512usize, 2048usize), (256, 8192), (2048, 256), (192, 1024)] {
        let wf: Vec<f32> = (0..rows * k).map(|_| rng(&mut seed)).collect();
        let mut blocks = vec![];
        for r in wf.chunks_exact(k) {
            q8_0::quantize_row(r, &mut blocks);
        }
        // one row of extreme weights (all +-127 levels) for the accumulator bound
        for b in blocks[..k / 32 * 34].chunks_mut(34) {
            for j in 0..32 {
                b[2 + j] = if j % 3 == 0 { (-127i8) as u8 } else { 127u8 };
            }
        }
        let w = deq(&blocks, rows, k);
        let mut ublocks = blocks.clone();
        for b in ublocks.chunks_mut(34) {
            b[2..].reverse();
        }
        let wu = deq(&ublocks, rows, k);
        let p = Q8Planes::from_gguf(&blocks).unwrap();
        let pu = Q8Planes::from_gguf(&ublocks).unwrap();
        for &t in &[1usize, 2, 3, 4, 8, 37, 256] {
            let x = acts(t, k, &mut seed);
            let xr: Vec<f64> = x.iter().map(|&v| v as f64).collect();
            let yr = matmul(&w, &xr, rows, k, t);
            let y8 = int8_ref(&w, &x, rows, k, t);
            let e8 = rel_l2(&y8.iter().map(|&v| v as f32).collect::<Vec<_>>(), &yr);
            let dx = DeviceBuffer::from_slice(&x).unwrap();
            let mut xq = DeviceBuffer::<i8>::new(t * k).unwrap();
            let _reg = qx_register(&xq).unwrap();
            assert!(_reg.is_some());
            let mut xd = DeviceBuffer::<f32>::new(t * k / 32).unwrap();
            quantize_x_q8(&dx, &mut xq, &mut xd, t * k).unwrap();
            // plane 1 == the int8 quantiser
            let q1 = xq.to_vec().unwrap();
            for (b, blk) in x.chunks_exact(32).enumerate() {
                let a = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
                let d = a / 127.0;
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                for j in 0..32 {
                    assert_eq!(q1[b * 32 + j], (blk[j] * id).round_ties_even() as i8, "plane 1 differs from int8 at block {b}");
                }
            }
            let mut y = DeviceBuffer::<f32>::new(t * rows).unwrap();
            let check = |name: &str, got: Vec<f32>, r: &[f64], e8: f64| {
                assert!(got.iter().all(|v| v.is_finite()), "{name} {rows}x{k} t={t}: non-finite");
                let e = rel_l2(&got, r);
                eprintln!("{name:12} {rows:5}x{k:<5} t={t:3}: rel L2 {e:.2e} (int8 {e8:.2e})");
                assert!(e < 3e-4 && e * 30.0 < e8, "{name} {rows}x{k} t={t}: {mode} {e:e} vs int8 {e8:e}");
            };
            if t <= 8 {
                if t == 1 {
                    p.matvec(&xq, &xd, &mut y, rows, k).unwrap();
                    check("matvec", y.to_vec().unwrap(), &yr, e8);
                }
                p.matvec_t(&xq, &xd, &mut y, rows, k, t).unwrap();
                check("matvec_t", y.to_vec().unwrap()[..t * rows].to_vec(), &yr, e8);
            }
            if k % 64 == 0 {
                p.gemm(&xq, &xd, &mut y, rows, k, t).unwrap();
                check("gemm", y.to_vec().unwrap()[..t * rows].to_vec(), &yr, e8);
            }
            // SwiGLU: silu(gate . x) * (up . x) with the f64 products
            let yu = matmul(&wu, &xr, rows, k, t);
            let sw: Vec<f64> = yr.iter().zip(&yu).map(|(&g, &u)| g / (1.0 + (-g).exp()) * u).collect();
            let yu8 = int8_ref(&wu, &x, rows, k, t);
            let sw8: Vec<f32> = y8.iter().zip(&yu8).map(|(&g, &u)| (g / (1.0 + (-g).exp()) * u) as f32).collect();
            let es8 = rel_l2(&sw8, &sw);
            if t <= 8 {
                p.swiglu_t(&pu, &xq, &xd, &mut y, rows, k, t).unwrap();
                check("swiglu_t", y.to_vec().unwrap()[..t * rows].to_vec(), &sw, es8);
            }
            if k % 64 == 0 {
                p.gemm_swiglu(&pu, &xq, &xd, &mut y, rows, k, t).unwrap();
                check("gemm_swiglu", y.to_vec().unwrap()[..t * rows].to_vec(), &sw, es8);
            }
        }
    }
    // GatedResidual: the chunk kernels and the window kernels in this mode against the f64 HF-formula reference
    let mut seed = 11u64;
    let q = |rows: usize, k: usize, scale: f32, seed: &mut u64| {
        let mut out = vec![];
        for _ in 0..rows {
            let r: Vec<f32> = (0..k).map(|_| rng(seed) * scale).collect();
            q8_0::quantize_row(&r, &mut out);
        }
        out
    };
    let norm: Vec<f32> = (0..hc::H).map(|_| 1.0 + rng(&mut seed) * 0.2).collect();
    let down = q(hc::R, hc::H, 2.0 / (hc::H as f32).sqrt(), &mut seed);
    let up = q(hc::H, hc::R, 4.0 / (hc::R as f32).sqrt(), &mut seed);
    let inj = q(hc::HC, hc::H, 2.0 / (hc::H as f32).sqrt(), &mut seed);
    let gw = hc::GrWeights { norm: &norm, down: &down, up: &up, inject: Some(&inj), eps: 1e-6 };
    let dn = DeviceBuffer::from_slice(&norm).unwrap();
    let (dd, du) = (DeviceBuffer::from_slice(&q8_planes_pack(&down)).unwrap(), DeviceBuffer::from_slice(&q8_planes_pack(&up)).unwrap());
    let di = DeviceBuffer::from_slice(&inj).unwrap();
    let mut hs = HcScratch::new().unwrap();
    for &t in &[1usize, 3, 8, 64, 300] {
        let h: Vec<f32> = (0..t * hc::H).map(|i| rng(&mut seed) * (1.0 + ((i / hc::D) % 4) as f32)).collect();
        let (xr, ir) = hc::gated_residual_ref(&gw, &h, t);
        let xr64: Vec<f64> = xr.iter().map(|&v| v as f64).collect();
        let ir64: Vec<f64> = ir.iter().map(|&v| v as f64).collect();
        let dh = DeviceBuffer::from_slice(&h).unwrap();
        let mut gs = GrChunk::new(t).unwrap();
        let mut dx = DeviceBuffer::<f32>::new(t * hc::D).unwrap();
        let mut dinj = DeviceBuffer::<f32>::new(t * 4).unwrap();
        gr_chunk(&dh, &dn, &dd, &du, Some(&di), &mut gs, &mut dx, &mut dinj, t, 1e-6).unwrap();
        let (ex, ei) = (rel_l2(&dx.to_vec().unwrap(), &xr64), rel_l2(&dinj.to_vec().unwrap(), &ir64));
        eprintln!("gr chunk t={t:3}: x rel L2 {ex:.2e}, inj {ei:.2e}");
        assert!(ex < 2e-4 && ei < 2e-4, "gr chunk t={t}: {ex:e} {ei:e}");
        if t <= 8 {
            hc_gated_residual_p(&dh, &dn, &dd, &du, Some(&di), &mut hs, &mut dx, t, 1e-6, true).unwrap();
            let (ex, ei) = (rel_l2(&dx.to_vec().unwrap(), &xr64), rel_l2(&hs.inj.to_vec().unwrap()[..t * 4], &ir64));
            eprintln!("gr window t={t:3}: x rel L2 {ex:.2e}, inj {ei:.2e}");
            assert!(ex < 2e-4 && ei < 2e-4, "gr window t={t}: {ex:e} {ei:e}");
        }
    }
}
