//! L0 (T1): UD-Q8_K_XL kernels at file precision with f32 activations. Needs WM_GPU_TESTS=1.
//! - bf16_matvec_t vs an f64 reference (fp32 round-off bound), and every T-row result bit-identical to T = 1;
//! - Q8_0 expert gate/up and down vs an f64 reference, T rows bit-identical to T = 1;
//! - GatedResidual with BF16 W_up: with W_up values that are exact in both formats (Q8_0 blocks with d = 1), the BF16
//!   kernel must equal the Q8_0 f32-activation path (WM_ACT=f32) bit for bit.
//! Each test sets WM_ACT=f32 before the first kernel call (the kernels read it once per process); none needs int8 mode.
use wm_cpu::q8_0;
use wm_cuda::*;

fn rng(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}
fn bf16_of(v: f32) -> u16 {
    // round to nearest even (finite inputs)
    let b = v.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}
fn f_of(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}
fn q8_dequant(blocks: &[u8], n: usize) -> Vec<f32> {
    let mut out = vec![0f32; n];
    for (bi, blk) in blocks.chunks_exact(34).enumerate().take(n / 32) {
        let d = half_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for i in 0..32 {
            out[bi * 32 + i] = d * blk[2 + i] as i8 as f32;
        }
    }
    out
}
fn half_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 0x1f) as i32;
    let m = (h & 0x3ff) as u32;
    if e == 0 {
        let v = m as f32 / 1024.0 * 2f32.powi(-14);
        return if s != 0 { -v } else { v };
    }
    f32::from_bits(s | (((e - 15 + 127) as u32) << 23) | (m << 13))
}
fn rel_l2(a: &[f32], b: &[f64]) -> f64 {
    let (mut d2, mut b2) = (0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        d2 += (x as f64 - y) * (x as f64 - y);
        b2 += y * y;
    }
    (d2 / b2).sqrt()
}
fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}
fn setup() -> Option<i32> {
    let dev = gpu_tests_enabled()?;
    std::env::set_var("WM_ACT", "f32");
    set_device(dev).unwrap();
    Some(dev)
}

#[test]
fn bf16_matvec_matches_reference_and_rows() {
    let Some(_) = setup() else {
        eprintln!("skipped: set WM_GPU_TESTS=1");
        return;
    };
    let mut seed = 7u64;
    for &(rows, k) in &[(6144usize, 2048usize), (2048, 2048), (2048, 4096), (256, 2048), (2048, 256), (13, 2048)] {
        let w: Vec<u16> = (0..rows * k).map(|_| bf16_of(rng(&mut seed) * 0.05)).collect();
        let x: Vec<f32> = (0..8 * k).map(|_| rng(&mut seed)).collect();
        let (dw, dx) = (DeviceBuffer::from_slice(&w).unwrap(), DeviceBuffer::from_slice(&x).unwrap());
        let mut y8 = DeviceBuffer::<f32>::new(8 * rows).unwrap();
        bf16_matvec_t(&dw, &dx, &mut y8, rows, k, 8).unwrap();
        let y8 = y8.to_vec().unwrap();
        // f64 reference
        let mut worst = 0f64;
        for t in 0..8 {
            let r: Vec<f64> = (0..rows).map(|r| (0..k).map(|i| f_of(w[r * k + i]) as f64 * x[t * k + i] as f64).sum()).collect();
            worst = worst.max(rel_l2(&y8[t * rows..(t + 1) * rows], &r));
        }
        assert!(worst < 1e-6, "rows {rows} k {k}: rel L2 {worst:e}");
        // every t: row j of a T-row call equals the T = 1 call on row j
        for t in 1..=8 {
            let mut yt = DeviceBuffer::<f32>::new(t * rows).unwrap();
            bf16_matvec_t(&dw, &dx, &mut yt, rows, k, t).unwrap();
            let yt = yt.to_vec().unwrap();
            for j in 0..t {
                let x1 = DeviceBuffer::from_slice(&x[j * k..(j + 1) * k]).unwrap();
                let mut y1 = DeviceBuffer::<f32>::new(rows).unwrap();
                bf16_matvec_t(&dw, &x1, &mut y1, rows, k, 1).unwrap();
                assert!(same_bits(&yt[j * rows..(j + 1) * rows], &y1.to_vec().unwrap()), "rows {rows} k {k}: t {t} row {j} differs from t = 1");
            }
        }
        eprintln!("bf16 [{rows} x {k}]: rel L2 vs f64 {worst:.2e}, T rows bitwise");
    }
}

#[test]
fn q8_experts_match_reference_and_rows() {
    let Some(_) = setup() else {
        eprintln!("skipped: set WM_GPU_TESTS=1");
        return;
    };
    let (n_exp, dim, kk) = (16usize, 2048usize, 8usize);
    let mut seed = 3u64;
    for &ff in &[256usize, 512] {
        let mk = |rows: usize, k: usize, sc: f32, seed: &mut u64| {
            let mut out = vec![];
            for _ in 0..rows {
                let r: Vec<f32> = (0..k).map(|_| rng(seed) * sc).collect();
                q8_0::quantize_row(&r, &mut out);
            }
            out
        };
        let gate = mk(n_exp * ff, dim, 0.05, &mut seed);
        let up = mk(n_exp * ff, dim, 0.05, &mut seed);
        let down = mk(n_exp * dim, ff, 0.05, &mut seed);
        let (gf, uf, df) = (q8_dequant(&gate, n_exp * ff * dim), q8_dequant(&up, n_exp * ff * dim), q8_dequant(&down, n_exp * dim * ff));
        let t = 8;
        let x: Vec<f32> = (0..t * dim).map(|_| rng(&mut seed)).collect();
        // distinct experts per row, a repeated expert across rows
        let ids: Vec<i32> = (0..t * kk).map(|i| ((i * 5 + i / kk) % n_exp) as i32).collect();
        let wts: Vec<f32> = (0..t * kk).map(|_| 0.1 + 0.1 * rng(&mut seed).abs()).collect();
        let (dg, du, dd) = (DeviceBuffer::from_slice(&gate).unwrap(), DeviceBuffer::from_slice(&up).unwrap(), DeviceBuffer::from_slice(&down).unwrap());
        let (dx, di, dwt) = (DeviceBuffer::from_slice(&x).unwrap(), DeviceBuffer::from_slice(&ids).unwrap(), DeviceBuffer::from_slice(&wts).unwrap());
        let mut a = DeviceBuffer::<f32>::new(t * kk * ff).unwrap();
        let mut y = DeviceBuffer::<f32>::new(t * dim).unwrap();
        moe_gate_up_q8(&dg, &du, &di, &dx, &mut a, ff, dim, kk, t).unwrap();
        moe_down_q8(&dd, &di, &dwt, &a, &mut y, ff, dim, kk, t).unwrap();
        let (av, yv) = (a.to_vec().unwrap(), y.to_vec().unwrap());
        // f64 reference: gate/up from x, down from the kernel's own a (isolates each kernel)
        let mut ra = vec![0f64; t * kk * ff];
        let mut ry = vec![0f64; t * dim];
        for r in 0..t {
            for j in 0..kk {
                let e = ids[r * kk + j] as usize;
                for f in 0..ff {
                    let (mut g, mut u) = (0f64, 0f64);
                    for i in 0..dim {
                        g += gf[(e * ff + f) * dim + i] as f64 * x[r * dim + i] as f64;
                        u += uf[(e * ff + f) * dim + i] as f64 * x[r * dim + i] as f64;
                    }
                    ra[(r * kk + j) * ff + f] = g / (1.0 + (-g).exp()) * u;
                }
            }
            for d in 0..dim {
                let mut s = 0f64;
                for j in 0..kk {
                    let e = ids[r * kk + j] as usize;
                    let mut p = 0f64;
                    for f in 0..ff {
                        p += df[(e * dim + d) * ff + f] as f64 * av[(r * kk + j) * ff + f] as f64;
                    }
                    s += wts[r * kk + j] as f64 * p;
                }
                ry[r * dim + d] = s;
            }
        }
        let (ea, ey) = (rel_l2(&av, &ra), rel_l2(&yv, &ry));
        assert!(ea < 1e-5 && ey < 1e-5, "ff {ff}: gate/up rel L2 {ea:e}, down {ey:e}");
        // T = 1 per row equals the T-row call
        for r in 0..t {
            let x1 = DeviceBuffer::from_slice(&x[r * dim..(r + 1) * dim]).unwrap();
            let i1 = DeviceBuffer::from_slice(&ids[r * kk..(r + 1) * kk]).unwrap();
            let w1 = DeviceBuffer::from_slice(&wts[r * kk..(r + 1) * kk]).unwrap();
            let mut a1 = DeviceBuffer::<f32>::new(kk * ff).unwrap();
            let mut y1 = DeviceBuffer::<f32>::new(dim).unwrap();
            moe_gate_up_q8(&dg, &du, &i1, &x1, &mut a1, ff, dim, kk, 1).unwrap();
            moe_down_q8(&dd, &i1, &w1, &a1, &mut y1, ff, dim, kk, 1).unwrap();
            assert!(same_bits(&a1.to_vec().unwrap(), &av[r * kk * ff..(r + 1) * kk * ff]), "ff {ff}: row {r} gate/up differs from t = 1");
            assert!(same_bits(&y1.to_vec().unwrap(), &yv[r * dim..(r + 1) * dim]), "ff {ff}: row {r} down differs from t = 1");
        }
        eprintln!("q8 experts ff {ff}: gate/up rel L2 {ea:.2e}, down {ey:.2e}; T rows bitwise");
    }
}

#[test]
fn gated_residual_bf16_up_equals_q8_f32_path() {
    let Some(_) = setup() else {
        eprintln!("skipped: set WM_GPU_TESTS=1");
        return;
    };
    const H: usize = 8192;
    const R: usize = 256;
    let mut seed = 19u64;
    let norm: Vec<f32> = (0..H).map(|_| 1.0 + rng(&mut seed) * 0.2).collect();
    let quant = |rows: usize, k: usize, sc: f32, seed: &mut u64| {
        let mut out = vec![];
        for _ in 0..rows {
            let r: Vec<f32> = (0..k).map(|_| rng(seed) * sc).collect();
            q8_0::quantize_row(&r, &mut out);
        }
        out
    };
    let down = quant(R, H, 2.0 / (H as f32).sqrt(), &mut seed);
    let inj = quant(4, H, 2.0 / (H as f32).sqrt(), &mut seed);
    // W_up: Q8_0 blocks with d = 1.0 (fp16 0x3c00) and small int8 codes: the values are integers, exact in BF16
    let mut up_q8 = vec![];
    let mut up_bf = vec![];
    for _ in 0..H * R / 32 {
        up_q8.extend_from_slice(&0x3c00u16.to_le_bytes());
        for _ in 0..32 {
            let q = (rng(&mut seed) * 3.0).round() as i8;
            up_q8.push(q as u8);
            up_bf.push(bf16_of(q as f32));
        }
    }
    let dn = DeviceBuffer::from_slice(&norm).unwrap();
    let dd = DeviceBuffer::from_slice(&down).unwrap();
    let di = DeviceBuffer::from_slice(&inj).unwrap();
    let du8 = DeviceBuffer::from_slice(&up_q8).unwrap();
    let du16 = DeviceBuffer::from_slice(&up_bf).unwrap();
    gr_scratch_init().unwrap();
    for t in 1..=8usize {
        let h: Vec<f32> = (0..t * H).map(|_| rng(&mut seed)).collect();
        let dh = DeviceBuffer::from_slice(&h).unwrap();
        let mut sa = HcScratch::new().unwrap();
        let mut sb = HcScratch::new().unwrap();
        let mut xa = DeviceBuffer::<f32>::new(t * 2048).unwrap();
        let mut xb = DeviceBuffer::<f32>::new(t * 2048).unwrap();
        hc_gated_residual_p(&dh, &dn, &dd, &du8, Some(&di), &mut sa, &mut xa, t, 1e-6, false).unwrap();
        hc_gated_residual_bf16up(&dh, &dn, &dd, &du16, Some(&di), &mut sb, &mut xb, t, 1e-6, false).unwrap();
        assert!(same_bits(&xa.to_vec().unwrap(), &xb.to_vec().unwrap()), "t {t}: x differs");
        assert!(same_bits(&sa.inj.to_vec().unwrap()[..4 * t], &sb.inj.to_vec().unwrap()[..4 * t]), "t {t}: inj differs");
    }
    eprintln!("GR bf16 up == Q8_0 f32 path, t = 1..8, bitwise");
}
