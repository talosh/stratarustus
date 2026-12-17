//! PP-14 L0: the mixed-bank routed down (`moe_down_mix_p`) equals, by linearity, the Q6_K kernel over the unmapped
//! slots plus an f64 CPU dot over the donor rows of the mapped ones (Q8_0 and BF16 donors; rel L2 < 1e-5). Expert
//! ids include unmapped, mapped, slot 0 and the last slot. Needs WM_GPU_TESTS=1.
use wm_cuda::*;

fn rng(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *s >> 33
}
fn f16(v: f32) -> u16 {
    // normal range only (test scales)
    let b = v.to_bits();
    let e = ((b >> 23) & 0xff) as i32 - 112;
    (((b >> 16) & 0x8000) as i32 | (e << 10) | ((b >> 13) & 0x3ff) as i32) as u16
}
fn h2f(h: u16) -> f32 {
    let e = ((h >> 10) & 0x1f) as i32;
    let m = (h & 0x3ff) as f32;
    let v = (1.0 + m / 1024.0) * 2f32.powi(e - 15);
    if h & 0x8000 != 0 { -v } else { v }
}

#[test]
fn moe_down_mix_matches_linear_split() {
    let Some(_) = gpu_tests_enabled() else {
        eprintln!("skipped: set WM_GPU_TESTS=1");
        return;
    };
    let (dim, ff, k, ne) = (2048usize, 256usize, 8usize, 256usize);
    let mut s = 5u64;
    // Q6_K experts: random blocks with sane d (210 bytes: ql 128, qh 64, scales 16, d f16)
    let mut q6 = vec![0u8; ne * dim * 210];
    for (i, b) in q6.iter_mut().enumerate() {
        *b = if i % 210 >= 192 && i % 210 < 208 { (rng(&mut s) % 32) as u8 } else { rng(&mut s) as u8 };
    }
    for blk in q6.chunks_mut(210) {
        let d = f16(1e-3 * (1 + rng(&mut s) % 100) as f32);
        blk[208..210].copy_from_slice(&d.to_le_bytes());
    }
    let down = DeviceBuffer::from_slice(&q6k_split8(&q6)).unwrap();
    let mapped = [0usize, 17, 200, 255];
    let ids: Vec<i32> = vec![17, 3, 255, 99, 0, 128, 200, 5];
    let w: Vec<f32> = (0..k).map(|j| 0.05 + 0.1 * j as f32).collect();
    let a: Vec<f32> = (0..k * ff).map(|_| (rng(&mut s) % 2001) as f32 / 1000.0 - 1.0).collect();
    let mut map = vec![-1i32; 256];
    for (sl, &e) in mapped.iter().enumerate() {
        map[e] = sl as i32;
    }
    let (did, dw, da, dmap) = (DeviceBuffer::from_slice(&ids).unwrap(), DeviceBuffer::from_slice(&w).unwrap(), DeviceBuffer::from_slice(&a).unwrap(), DeviceBuffer::from_slice(&map).unwrap());
    // Q6 part: unmapped slots only (mapped slots' weights zeroed)
    let w0: Vec<f32> = ids.iter().zip(&w).map(|(&e, &v)| if map[e as usize] >= 0 { 0.0 } else { v }).collect();
    let mut y6 = DeviceBuffer::<f32>::new(dim).unwrap();
    moe_down_q6k_p(&down, &did, &DeviceBuffer::from_slice(&w0).unwrap(), &da, &mut y6, ff, dim, k).unwrap();
    let y6 = y6.to_vec().unwrap();
    for dt in [8u32, 30] {
        let rb = if dt == 8 { ff / 32 * 34 } else { ff * 2 };
        let mut bank = vec![0u8; mapped.len() * dim * rb];
        let mut deq = vec![0f32; mapped.len() * dim * ff];
        for row in 0..mapped.len() * dim {
            let (bb, dq) = (&mut bank[row * rb..(row + 1) * rb], &mut deq[row * ff..(row + 1) * ff]);
            if dt == 8 {
                for b in 0..ff / 32 {
                    let d = f16(2e-3 * (1 + rng(&mut s) % 50) as f32);
                    bb[b * 34..b * 34 + 2].copy_from_slice(&d.to_le_bytes());
                    for i in 0..32 {
                        let q = rng(&mut s) as u8;
                        bb[b * 34 + 2 + i] = q;
                        dq[b * 32 + i] = h2f(d) * (q as i8) as f32;
                    }
                }
            } else {
                for i in 0..ff {
                    let v = ((rng(&mut s) % 20001) as f32 / 1e4 - 1.0) * 0.05;
                    let hb = (v.to_bits() >> 16) as u16;
                    bb[2 * i..2 * i + 2].copy_from_slice(&hb.to_le_bytes());
                    dq[i] = f32::from_bits((hb as u32) << 16);
                }
            }
        }
        let dbank = DeviceBuffer::from_slice(&bank).unwrap();
        let mut y = DeviceBuffer::<f32>::new(dim).unwrap();
        moe_down_mix_p(&down, &dbank, &dmap, dt, &did, &dw, &da, &mut y, ff, dim, k).unwrap();
        let y = y.to_vec().unwrap();
        let (mut num, mut den) = (0f64, 0f64);
        for d in 0..dim {
            let mut r = y6[d] as f64;
            for j in 0..k {
                let sl = map[ids[j] as usize];
                if sl >= 0 {
                    let row = &deq[(sl as usize * dim + d) * ff..(sl as usize * dim + d + 1) * ff];
                    r += w[j] as f64 * row.iter().zip(&a[j * ff..(j + 1) * ff]).map(|(&x, &y)| x as f64 * y as f64).sum::<f64>();
                }
            }
            num += (y[d] as f64 - r).powi(2);
            den += r * r;
        }
        let rel = (num / den).sqrt();
        eprintln!("donor type {dt}: rel L2 vs linear split {rel:.2e}");
        assert!(rel < 1e-5, "donor type {dt}: rel L2 {rel:.2e}");
    }
}
