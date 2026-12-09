//! L0: DP4A Q8_0 matvec vs a scalar reference that quantizes the activations the same way. Needs WM_GPU_TESTS=1.
use wm_cpu::q8_0;
use wm_cuda::*;

fn lcg(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}

/// Same quantization as kernels/q8_0_matvec_dp4a.cu: d = amax/127 (f32), q = round-half-even(x / d).
fn quant_x(x: &[f32]) -> (Vec<i8>, Vec<f32>) {
    let mut q = vec![];
    let mut d = vec![];
    for b in x.chunks_exact(32) {
        let a = b.iter().fold(0f32, |m, v| m.max(v.abs()));
        let dd = a / 127.0;
        let id = if dd != 0.0 { 1.0 / dd } else { 0.0 };
        q.extend(b.iter().map(|v| (v * id).round_ties_even() as i8));
        d.push(dd);
    }
    (q, d)
}

#[test]
fn dp4a_matches_reference() {
    let Some(dev) = gpu_tests_enabled() else {
        eprintln!("skipped: set WM_GPU_TESTS=1");
        return;
    };
    set_device(dev).unwrap();
    let mut seed = 7u64;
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
        let rb = k / 32 * 34;
        for t in 1..=4 {
            let x: Vec<f32> = (0..t * k).map(|_| lcg(&mut seed)).collect();
            let (xq, xd) = quant_x(&x);
            let dx = DeviceBuffer::from_slice(&x).unwrap();
            let mut gq = DeviceBuffer::<i8>::new(t * k).unwrap();
            let mut gd = DeviceBuffer::<f32>::new(t * k / 32).unwrap();
            quantize_x_q8(&dx, &mut gq, &mut gd, t * k).unwrap();
            assert_eq!(gq.to_vec().unwrap(), xq, "activation quantization differs");
            let dw = DeviceBuffer::from_slice(&w).unwrap();
            let mut dy = DeviceBuffer::<f32>::new(t * rows).unwrap();
            q8_0_matvec_dp4a(&dw, &gq, &gd, &mut dy, rows, k, t).unwrap();
            let got = dy.to_vec().unwrap();
            if t == 1 {
                let packed = Q8Planes::from_gguf(&w).unwrap();
                packed.matvec(&gq, &gd, &mut dy, rows, k).unwrap();
                for (a, b) in got.iter().zip(dy.to_vec().unwrap()) {
                    assert_eq!(a.to_bits(), b.to_bits(), "Q8 planes differ at {rows}x{k}");
                }
            }
            let mut worst = 0f64;
            for tt in 0..t {
                for r in 0..rows {
                    let wr = &w[r * rb..(r + 1) * rb];
                    let mut s = 0f64;
                    for b in 0..k / 32 {
                        let blk = &wr[b * 34..(b + 1) * 34];
                        let dw = q8_0::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
                        let isum: i32 = (0..32)
                            .map(|i| (blk[2 + i] as i8) as i32 * xq[tt * k + b * 32 + i] as i32)
                            .sum();
                        s += dw * xd[tt * k / 32 + b] as f64 * isum as f64;
                    }
                    let g = got[tt * rows + r] as f64;
                    worst = worst.max((g - s).abs() / (1.0 + s.abs()));
                }
            }
            assert!(
                worst < 1e-5,
                "rows {rows} k {k} t {t}: worst rel err {worst:e}"
            );
        }
    }
}

#[test]
fn dp4a_bandwidth() {
    let Some(dev) = gpu_tests_enabled() else {
        return;
    };
    set_device(dev).unwrap();
    for &(rows, k) in &[
        (8192usize, 2048usize),
        (2048, 4096),
        (512, 2048),
        (256, 8192),
    ] {
        let w = vec![1u8; rows * k / 32 * 34];
        let dw = DeviceBuffer::from_slice(&w).unwrap();
        for t in 1..=4 {
            let gq = DeviceBuffer::from_slice(&vec![1i8; t * k]).unwrap();
            let gd = DeviceBuffer::from_slice(&vec![0.01f32; t * k / 32]).unwrap();
            let mut dy = DeviceBuffer::<f32>::new(t * rows).unwrap();
            let ms = time_ms(50, || q8_0_matvec_dp4a(&dw, &gq, &gd, &mut dy, rows, k, t)).unwrap();
            eprintln!(
                "q8_0 dp4a {rows:>5}x{k:<5} T={t}: {:7.1} us, {:4.0} GB/s of weights",
                ms * 1e3,
                w.len() as f64 / ms as f64 / 1e6
            );
        }
    }
}

#[test]
#[ignore = "interleaved timing on an idle GPU"]
fn q8_planes_bandwidth() {
    let dev = gpu_tests_enabled().expect("set WM_GPU_TESTS=1");
    set_device(dev).unwrap();
    for (rows, k) in [(8192, 2048), (2048, 4096), (512, 2048), (248320, 2048)] {
        let w = vec![1u8; rows * (k / 32) * 34];
        let native = DeviceBuffer::from_slice(&w).unwrap();
        let packed = Q8Planes::from_gguf(&w).unwrap();
        let xq = DeviceBuffer::from_slice(&vec![1i8; k]).unwrap();
        let xd = DeviceBuffer::from_slice(&vec![0.01f32; k / 32]).unwrap();
        let mut y = DeviceBuffer::new(rows).unwrap();
        for pair in 0..4 {
            for planes in [pair % 2 == 1, pair % 2 == 0] {
                let ms = time_ms(50, || {
                    if planes {
                        packed.matvec(&xq, &xd, &mut y, rows, k)
                    } else {
                        q8_0_matvec_dp4a(&native, &xq, &xd, &mut y, rows, k, 1)
                    }
                }).unwrap();
                eprintln!("rows={rows} k={k} pair={pair} planes={planes} us={:.3}", ms * 1e3);
            }
        }
    }
}

#[test]
fn planar_shared_expert_matches_separate() {
    let Some(dev) = gpu_tests_enabled() else { return };
    let Ok(model) = std::env::var("WM_GGUF") else { return };
    set_device(dev).unwrap();
    let model = wm_core::gguf::GgufFile::open(model).unwrap();
    let rows = 512;
    let k = 2048;
    let weights = |name| {
        let t = model.tensor(name).unwrap();
        assert_eq!(t.dims, [k as u64, rows as u64]);
        assert_eq!(t.type_id, wm_cpu::dequant::Q8_0);
        Q8Planes::from_gguf(model.tensor_data(t)).unwrap()
    };
    let gate = weights("blk.0.ffn_gate_shexp.weight");
    let up = weights("blk.0.ffn_up_shexp.weight");
    let mut g = DeviceBuffer::new(rows).unwrap();
    let mut u = DeviceBuffer::new(rows).unwrap();
    let mut a = DeviceBuffer::new(rows).unwrap();
    let mut seed = 13;
    for amplitude in [0., 0.25, 1., 100.] {
        let x: Vec<_> = (0..k).map(|_| amplitude * lcg(&mut seed)).collect();
        let (q, d) = quant_x(&x);
        let q = DeviceBuffer::from_slice(&q).unwrap();
        let d = DeviceBuffer::from_slice(&d).unwrap();
        gate.matvec(&q, &d, &mut g, rows, k).unwrap();
        up.matvec(&q, &d, &mut u, rows, k).unwrap();
        swiglu(&g, &u, &mut a, rows).unwrap();
        let expected = a.to_vec().unwrap();
        gate.swiglu(&up, &q, &d, &mut a, rows, k).unwrap();
        for (r, (v, w)) in a.to_vec().unwrap().iter().zip(expected).enumerate() {
            assert_eq!(v.to_bits(), w.to_bits(), "amplitude {amplitude}, row {r}");
        }
        if amplitude == 1. {
            for pair in 0..4 {
                for fused in [pair % 2 == 1, pair % 2 == 0] {
                    let ms = time_ms(50, || {
                        if fused {
                            gate.swiglu(&up, &q, &d, &mut a, rows, k)
                        } else {
                            gate.matvec(&q, &d, &mut g, rows, k)?;
                            up.matvec(&q, &d, &mut u, rows, k)?;
                            swiglu(&g, &u, &mut a, rows)
                        }
                    }).unwrap();
                    eprintln!("pair={pair} fused={fused} us={:.3}", ms * 1000.);
                }
            }
        }
    }
}
