//! PP-11 L0: the DP2A prompt GEMM (mmq_x2f_k MODE 3: q16 = 256 q1 + q2 packed into int16 pairs at staging) is
//! bit-identical to the one-chain DP4A GEMM (MODE 0) and, for SwiGLU, to the two-chain one (MODE 1).
//! Needs WM_GPU_TESTS=1; runs on every visible GPU (two on the P5000 machine).
//! Coverage: every legal byte pair (q1 in [-127, 127], q2 in [-128, 127]: 65,280 pairs) laid across K and tokens;
//! every weight byte (-128..127); zero, tiny and large activation scales; t = 1, 31, 32, 33, 511, 512, 1024, 2048
//! (partial token tiles); row counts that are and are not multiples of the 128-row tile; K = 1024 / 2048 / 8192; and
//! real two-plane activations from the x2f quantiser on heavy-tailed inputs. Comparison: f32 bit patterns (signed
//! zeros included), not tolerances.
use wm_cuda::*;

fn rng(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *seed >> 33
}

/// f32 -> f16 bits for normal values in the f16 range (round to nearest even on the dropped mantissa bits)
fn f16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    let s = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    assert!((1..31).contains(&e), "test scale out of f16 normal range");
    let m = b & 0x7f_ffff;
    let mut h = ((e as u32) << 10) | (m >> 13);
    let rem = m & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
        h += 1;
    }
    s | h as u16
}

/// planes-layout weights: rows x k int8 quants (every byte value), then rows x k/32 f16 scales
fn weights(rows: usize, k: usize, seed: &mut u64) -> Vec<u8> {
    let mut w: Vec<u8> = (0..rows * k).map(|i| if i % 7 == 3 { (i % 256) as u8 } else { rng(seed) as u8 }).collect();
    for _ in 0..rows * k / 32 {
        let mag = 1e-3 * (1.0 + (rng(seed) % 1000) as f32 / 20.0);
        let v = if rng(seed) % 5 == 0 { -mag } else { mag };
        w.extend_from_slice(&f16_bits(v).to_le_bytes());
    }
    w
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn dp2a_gemm_bitwise_mode0() {
    std::env::set_var("WM_ACT", "x2f");
    let Some(_) = gpu_tests_enabled() else {
        eprintln!("skipped: set WM_GPU_TESTS=1");
        return;
    };
    let ndev = device_count().unwrap();
    let mut checked = 0usize;
    for dev in 0..ndev {
        set_device(dev).unwrap();
        let mut seed = 77 + dev as u64;
        for &(rows, k) in &[(256usize, 2048usize), (300, 1024), (2048, 1024), (256, 8192)] {
            let w = DeviceBuffer::from_slice(&weights(rows, k, &mut seed)).unwrap();
            let u = DeviceBuffer::from_slice(&weights(rows, k, &mut seed)).unwrap();
            for &t in &[1usize, 31, 32, 33, 511, 512, 1024, 2048] {
                if rows * t > 2048 * 1024 && k == 8192 && t > 1024 {
                    continue;
                }
                // all 65,280 legal pairs in order, then a pseudo-random pair per element
                let n = t * k;
                let (mut q1, mut q2) = (vec![0i8; n], vec![0i8; n]);
                for i in 0..n {
                    let p = if i < 65280 { i } else { (rng(&mut seed) % 65280) as usize };
                    q1[i] = ((p / 256) as i32 - 127) as i8;
                    q2[i] = ((p % 256) as i32 - 128) as i8;
                }
                let xd: Vec<f32> = (0..n / 32)
                    .map(|b| match b % 11 {
                        0 => 0.0,
                        1 => 1e-30,
                        2 => 3e4,
                        _ => 1e-3 * (1 + rng(&mut seed) % 4000) as f32,
                    })
                    .collect();
                let (dq1, dq2, dxd) = (DeviceBuffer::from_slice(&q1).unwrap(), DeviceBuffer::from_slice(&q2).unwrap(), DeviceBuffer::from_slice(&xd).unwrap());
                let mut y = DeviceBuffer::<f32>::new(t * rows).unwrap();
                let run = |mode: i32, sw: bool, y: &mut DeviceBuffer<f32>| {
                    test_mmq_x2f(mode, &w, if sw { Some(&u) } else { None }, &dq1, &dq2, &dxd, y, rows, k, t).unwrap();
                    synchronize().unwrap();
                    bits(&y.to_vec().unwrap()[..t * rows])
                };
                let (a0, a3) = (run(0, false, &mut y), run(3, false, &mut y));
                let diff = a0.iter().zip(&a3).filter(|(a, b)| a != b).count();
                assert_eq!(diff, 0, "gpu {dev} {rows}x{k} t={t}: mode 3 differs from mode 0 in {diff} of {} outputs", a0.len());
                if k <= 2048 {
                    let (s1, s3, s0) = (run(1, true, &mut y), run(3, true, &mut y), run(0, true, &mut y));
                    assert_eq!(s1, s3, "gpu {dev} {rows}x{k} t={t}: SwiGLU mode 3 != mode 1");
                    assert_eq!(s0, s3, "gpu {dev} {rows}x{k} t={t}: SwiGLU mode 3 != mode 0");
                }
                checked += a0.len();
                eprintln!("gpu {dev} {rows:5}x{k:<5} t={t:4}: mode 3 == mode 0 bitwise ({} outputs)", a0.len());
            }
        }
        // real planes from the x2f quantiser (heavy-tailed activations, plane 2 clamped to [-128, 127])
        let (rows, k, t) = (2048usize, 2048usize, 513usize);
        let w = DeviceBuffer::from_slice(&weights(rows, k, &mut seed)).unwrap();
        let x: Vec<f32> = (0..t * k)
            .map(|i| {
                let v = (rng(&mut seed) % 2_000_001) as f32 / 1e6 - 1.0;
                if i % 613 == 7 { v * 80.0 } else { v }
            })
            .collect();
        let dx = DeviceBuffer::from_slice(&x).unwrap();
        let mut xq = DeviceBuffer::<i8>::new(t * k).unwrap();
        let reg = qx_register(&xq).unwrap().expect("x2f planes");
        let mut xd = DeviceBuffer::<f32>::new(t * k / 32).unwrap();
        quantize_x_q8(&dx, &mut xq, &mut xd, t * k).unwrap();
        let q2 = reg.plane2().unwrap();
        let mut y = DeviceBuffer::<f32>::new(t * rows).unwrap();
        test_mmq_x2f(0, &w, None, &xq, q2, &xd, &mut y, rows, k, t).unwrap();
        let a0 = bits(&y.to_vec().unwrap());
        test_mmq_x2f(3, &w, None, &xq, q2, &xd, &mut y, rows, k, t).unwrap();
        let a3 = bits(&y.to_vec().unwrap());
        assert_eq!(a0, a3, "gpu {dev}: real x2f planes, mode 3 != mode 0");
        eprintln!("gpu {dev} real x2f planes {rows}x{k} t={t}: mode 3 == mode 0 bitwise");
        checked += a0.len();
    }
    eprintln!("{checked} outputs compared on {ndev} GPU(s)");
}
