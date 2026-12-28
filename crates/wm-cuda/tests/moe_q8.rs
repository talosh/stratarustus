//! L0 (AQ1): Q8_0 routed experts with f32 activations against an f64 reference, T rows bit-identical to T = 1; and the
//! prompt's grouped kernels on the same blocks. Needs WM_GPU_TESTS=1.
use wm_cpu::q8_0;
use wm_cuda::*;

fn rng(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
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
        let (gb, db) = (ff * dim / 32 * 34, dim * ff / 32 * 34);
        let _ = (gb, db);
        let (ex, blob) = q8_experts([&gate, &up, &down], n_exp, dim, ff);
        let dx8 = DeviceBuffer::from_slice(&ex).unwrap();
        let (dx, di, dwt) = (DeviceBuffer::from_slice(&x).unwrap(), DeviceBuffer::from_slice(&ids).unwrap(), DeviceBuffer::from_slice(&wts).unwrap());
        let mut a = DeviceBuffer::<f32>::new(t * kk * ff).unwrap();
        let mut y = DeviceBuffer::<f32>::new(t * dim).unwrap();
        moe_gate_up_q8(&dx8, blob, &di, &dx, &mut a, ff, dim, kk, t).unwrap();
        moe_down_q8(&dx8, blob, &di, &dwt, &a, &mut y, ff, dim, kk, t).unwrap();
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
            moe_gate_up_q8(&dx8, blob, &i1, &x1, &mut a1, ff, dim, kk, 1).unwrap();
            moe_down_q8(&dx8, blob, &i1, &w1, &a1, &mut y1, ff, dim, kk, 1).unwrap();
            assert!(same_bits(&a1.to_vec().unwrap(), &av[r * kk * ff..(r + 1) * kk * ff]), "ff {ff}: row {r} gate/up differs from t = 1");
            assert!(same_bits(&y1.to_vec().unwrap(), &yv[r * dim..(r + 1) * dim]), "ff {ff}: row {r} down differs from t = 1");
        }
        eprintln!("q8 experts ff {ff}: gate/up rel L2 {ea:.2e}, down {ey:.2e}; T rows bitwise");
    }
}

#[test]
fn q8_grouped_matches_f32_kernels() {
    let Some(_) = setup() else {
        eprintln!("skipped: set WM_GPU_TESTS=1");
        return;
    };
    let (ne, dim, ff, kk) = (256usize, 2048usize, 256usize, 8usize);
    let blob = 3 * ff * dim / 32 * 34;
    let mut seed = 11u64;
    let mut ex = vec![0u8; ne * blob];
    for b in ex.chunks_exact_mut(34) {
        // a scale of about 2^-11 with random low bits, 32 codes
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        b[..2].copy_from_slice(&(0x1000u16 | (seed >> 48) as u16 & 0x3ff).to_le_bytes());
        for c in b[2..].chunks_exact_mut(4) {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            for (i, v) in c.iter_mut().enumerate() {
                *v = (((seed >> (32 + 8 * i)) & 0xff) as i32 - 128).max(-127) as i8 as u8;
            }
        }
    }
    // the same bytes as gate, up and down stacks
    let part = |i: usize| ex.chunks_exact(blob).flat_map(|e| e[i * blob / 3..(i + 1) * blob / 3].to_vec()).collect::<Vec<u8>>();
    let old = DeviceBuffer::from_slice(&ex).unwrap();
    let (ex, _) = q8_experts([&part(0), &part(1), &part(2)], ne, dim, ff);
    let dex = DeviceBuffer::from_slice(&ex).unwrap();
    for t in [8usize, 72, 520, 2048] {
        let x: Vec<f32> = (0..t * dim).map(|_| rng(&mut seed)).collect();
        // uneven: a third of the pairs on few experts; 8 different ones per row
        let ids: Vec<i32> = (0..t * kk).map(|i| if i % kk < 3 { (i % kk + 3 * (i / kk % 2)) as i32 } else { (8 + (i / kk * 7 + i % kk * 31) % 248) as i32 }).collect();
        let wts: Vec<f32> = (0..t * kk).map(|_| 0.1 + 0.1 * rng(&mut seed).abs()).collect();
        let (dx, di, dw) = (DeviceBuffer::from_slice(&x).unwrap(), DeviceBuffer::from_slice(&ids).unwrap(), DeviceBuffer::from_slice(&wts).unwrap());
        let mut offs = DeviceBuffer::<i32>::new(257).unwrap();
        let mut perm = DeviceBuffer::<i32>::new(if moe_sort3_on() { moe_perm_len(t) } else { t * 8 }).unwrap();
        moe_sort(&di, t, &mut offs, &mut perm).unwrap();
        let (mut a, mut yp, mut y) = (DeviceBuffer::<f32>::new(t * 8 * ff).unwrap(), DeviceBuffer::<f32>::new(t * 8 * dim).unwrap(), DeviceBuffer::<f32>::new(t * dim).unwrap());
        moe_q8_grouped(&dex, true, blob, &offs, &perm, &dx, &dw, &mut a, &mut yp, &mut y, ff, dim, t).unwrap();
        synchronize().unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..10 {
            moe_q8_grouped(&dex, true, blob, &offs, &perm, &dx, &dw, &mut a, &mut yp, &mut y, ff, dim, t).unwrap();
        }
        synchronize().unwrap();
        let ms = t0.elapsed().as_secs_f64() * 100.0;
        let (ga, gy) = (a.to_vec().unwrap(), y.to_vec().unwrap());
        // the file's own blocks (the drafter's experts) through the DP4A kernels
        moe_q8_grouped(&old, false, blob, &offs, &perm, &dx, &dw, &mut a, &mut yp, &mut y, ff, dim, t).unwrap();
        let (oa, oy) = (rel_l2(&a.to_vec().unwrap(), &ga.iter().map(|&v| v as f64).collect::<Vec<_>>()), rel_l2(&y.to_vec().unwrap(), &gy.iter().map(|&v| v as f64).collect::<Vec<_>>()));
        assert!(oa < 1e-4 && oy < 2e-4, "t {t}: file's blocks {oa:e} {oy:e}");
        let (mut ea, mut ey, mut n) = (0f64, 0f64, 0);
        for r0 in (0..t).step_by((t / 64).max(1) * 8) {
            let x1 = DeviceBuffer::from_slice(&x[r0 * dim..(r0 + 8) * dim]).unwrap();
            let i1 = DeviceBuffer::from_slice(&ids[r0 * kk..(r0 + 8) * kk]).unwrap();
            let w1 = DeviceBuffer::from_slice(&wts[r0 * kk..(r0 + 8) * kk]).unwrap();
            let (mut a1, mut y1) = (DeviceBuffer::<f32>::new(8 * kk * ff).unwrap(), DeviceBuffer::<f32>::new(8 * dim).unwrap());
            moe_gate_up_q8(&dex, blob, &i1, &x1, &mut a1, ff, dim, kk, 8).unwrap();
            moe_down_q8(&dex, blob, &i1, &w1, &a1, &mut y1, ff, dim, kk, 8).unwrap();
            let f = |v: Vec<f32>| v.into_iter().map(|x| x as f64).collect::<Vec<_>>();
            ea = ea.max(rel_l2(&ga[r0 * kk * ff..(r0 + 8) * kk * ff], &f(a1.to_vec().unwrap())));
            ey = ey.max(rel_l2(&gy[r0 * dim..(r0 + 8) * dim], &f(y1.to_vec().unwrap())));
            n += 8;
        }
        eprintln!("grouped q8, t {t}: {ms:.3} ms; rel L2 to the f32 kernels over {n} rows: gate/up {ea:.2e}, down {ey:.2e}");
        assert!(ea < 1e-4 && ey < 2e-4, "t {t}: gate/up {ea:e}, down {ey:e}");
    }
}
