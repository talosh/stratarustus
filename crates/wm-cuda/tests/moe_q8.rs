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
        let blob = 2 * gb + db;
        let ex: Vec<u8> = (0..n_exp).flat_map(|e| [&gate[e * gb..(e + 1) * gb], &up[e * gb..(e + 1) * gb], &down[e * db..(e + 1) * db]].concat()).collect();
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
