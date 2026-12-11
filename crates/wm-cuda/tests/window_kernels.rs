//! E059 L0: verify-window kernels. T-row f32 matvec (router shape) and grouped routed experts (real layer weights,
//! real routing ids from a trace) vs T serial single-row calls: bitwise per row, then cold timings.
//! Needs WM_GPU_TESTS=1, WM_GGUF=<Q6 trunk>, WM_ROUTES=<routing.txt from ref-forward> (optional).
use wm_cuda::*;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}

#[test]
fn window_kernels_match_and_time() {
    let Some(dev) = gpu_tests_enabled() else {
        return;
    };
    let Ok(p) = std::env::var("WM_GGUF") else {
        return;
    };
    set_device(dev).unwrap();
    let g = wm_core::gguf::GgufFile::open(&p).unwrap();
    let mut seed = 5u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    // ---- router: 257 x 2048 f32, 40 copies
    let (rows, k) = (257usize, 2048usize);
    let ws: Vec<DeviceBuffer<f32>> = (0..40).map(|_| DeviceBuffer::from_slice(&(0..rows * k).map(|_| rnd() * 0.05).collect::<Vec<_>>()).unwrap()).collect();
    let x: Vec<f32> = (0..4 * k).map(|_| rnd()).collect();
    let dx = DeviceBuffer::from_slice(&x).unwrap();
    let mut y = DeviceBuffer::<f32>::new(4 * rows).unwrap();
    let mut y1 = DeviceBuffer::<f32>::new(rows).unwrap();
    for t in 1..=4 {
        f32_matvec_t(&ws[0], &dx, &mut y, rows, k, t).unwrap();
        let yt = y.to_vec().unwrap();
        for j in 0..t {
            f32_matvec(&ws[0], &dx.slice(j * k, k), &mut y1, rows, k).unwrap();
            assert_eq!(bits(&y1.to_vec().unwrap()), bits(&yt[j * rows..(j + 1) * rows]), "f32 t={t} row {j}");
        }
    }
    // E062: register-batched T = 1 variants, bitwise vs the original, then cold timing
    for v in 1..=2 {
        f32_matvec_v(&ws[1], &dx, &mut y1, rows, k, 0).unwrap();
        let a = bits(&y1.to_vec().unwrap());
        f32_matvec_v(&ws[1], &dx, &mut y1, rows, k, v).unwrap();
        assert_eq!(a, bits(&y1.to_vec().unwrap()), "f32 variant {v}");
    }
    let mut line = String::from("router T1 variants (cold):");
    for round in 0..2 {
        for v in [0, 1, 2, 0] {
            let mut i = 0;
            let us = 1e3 * time_ms(400, || {
                i += 1;
                f32_matvec_v(&ws[i % 40], &dx, &mut y1, rows, k, v)
            })
            .unwrap();
            line += &format!(" r{round}v{v} {us:.1}");
        }
    }
    eprintln!("{line} us");
    let mut line = String::from("router 257x2048 f32 (cold):");
    for t in 1..=4 {
        let mut i = 0;
        let wide = 1e3 * time_ms(200, || {
            i += 1;
            f32_matvec_t(&ws[i % 40], &dx, &mut y, rows, k, t)
        })
        .unwrap();
        let mut i = 0;
        let serial = 1e3 * time_ms(200, || {
            i += 1;
            for j in 0..t {
                f32_matvec(&ws[(i + j) % 40], &dx.slice(j * k, k), &mut y1, rows, k)?;
            }
            Ok(())
        })
        .unwrap();
        line += &format!("  T{t} wide {wide:.1} us vs {t} serial {serial:.1} us");
    }
    eprintln!("{line}");
    // ---- grouped experts on layer 0..3 weights (H2 shard shape: ff 256 = first half of each expert's rows)
    let (ff_all, ff, dim, kk) = (512usize, 256usize, 2048usize, 8usize);
    let half = |name: &str| -> Vec<u8> {
        let b = g.tensor_data(g.tensor(name).unwrap());
        let per_row = b.len() / (256 * ff_all); // gate/up: rows of 2048 inputs
        let mut out = vec![];
        for e in 0..256 {
            out.extend_from_slice(&b[(e * ff_all) * per_row..(e * ff_all + ff) * per_row]);
        }
        q6k_split8(&out)
    };
    let gate = DeviceBuffer::from_slice(&half("blk.0.ffn_gate_exps.weight")).unwrap();
    let up = DeviceBuffer::from_slice(&half("blk.0.ffn_up_exps.weight")).unwrap();
    // down [256][2048][512] -> columns 0..256 of every row (block aligned: Q6_K blocks of 256)
    let down = {
        let b = g.tensor_data(g.tensor("blk.0.ffn_down_exps.weight").unwrap());
        let per_row = b.len() / (256 * dim);
        let blk = per_row / 2;
        let mut out = vec![];
        for r in 0..256 * dim {
            out.extend_from_slice(&b[r * per_row..r * per_row + blk]);
        }
        DeviceBuffer::from_slice(&q6k_split8(&out)).unwrap()
    };
    // routing ids: consecutive generated positions of a trace (layer 0), or synthetic with reuse
    let routes: Vec<Vec<i32>> = match std::env::var("WM_ROUTES") {
        Ok(f) => std::fs::read_to_string(f)
            .unwrap()
            .lines()
            .filter(|l| l.split_whitespace().nth(1) == Some("0"))
            .map(|l| l.split_whitespace().skip(2).map(|s| s.split(':').next().unwrap().parse().unwrap()).collect())
            .collect(),
        Err(_) => (0..64).map(|p| (0..8).map(|j| ((p / 2 * 8 + j * 31) % 256) as i32).collect()).collect(),
    };
    let xs: Vec<f32> = (0..4 * dim).map(|_| rnd()).collect();
    let dxs = DeviceBuffer::from_slice(&xs).unwrap();
    let (mut a, mut a1) = (DeviceBuffer::<f32>::new(4 * kk * ff).unwrap(), DeviceBuffer::<f32>::new(kk * ff).unwrap());
    let (mut yy, mut y1) = (DeviceBuffer::<f32>::new(4 * dim).unwrap(), DeviceBuffer::<f32>::new(dim).unwrap());
    let wv: Vec<f32> = (0..32).map(|i| 0.05 + (i % 8) as f32 * 0.02).collect();
    let dw = DeviceBuffer::from_slice(&wv).unwrap();
    let mut checked = 0;
    for start in (0..routes.len().saturating_sub(4)).step_by(7).take(12) {
        for t in 1..=4 {
            let ids: Vec<i32> = (0..t).flat_map(|j| routes[start + j].clone()).collect();
            let di = DeviceBuffer::from_slice(&ids).unwrap();
            moe_gate_up_q6k_pt(&gate, &up, &di, &dxs, &mut a, ff, dim, kk, t).unwrap();
            moe_down_q6k_pt(&down, &di, &dw, &a, &mut yy, ff, dim, kk, t).unwrap();
            let (at, yt) = (a.to_vec().unwrap(), yy.to_vec().unwrap());
            for j in 0..t {
                moe_gate_up_q6k_p(&gate, &up, &di.slice(j * 8, 8), &dxs.slice(j * dim, dim), &mut a1, ff, dim, kk).unwrap();
                moe_down_q6k_p(&down, &di.slice(j * 8, 8), &dw.slice(j * 8, 8), &a1, &mut y1, ff, dim, kk).unwrap();
                assert_eq!(bits(&a1.to_vec().unwrap()), bits(&at[j * kk * ff..(j + 1) * kk * ff]), "gate/up t={t} row {j}");
                assert_eq!(bits(&y1.to_vec().unwrap()), bits(&yt[j * dim..(j + 1) * dim]), "down t={t} row {j}");
                checked += 1;
            }
        }
    }
    eprintln!("grouped experts: {checked} (window, row) pairs bitwise equal");
    // timing on trace windows (weights of one layer: 2 x 33 MB gate/up + 33 MB down, larger than L2)
    let mut line = String::from("experts (layer 0, trace windows):");
    for t in 1..=4 {
        let wins: Vec<DeviceBuffer<i32>> = (0..routes.len().saturating_sub(4)).step_by(3).map(|s| DeviceBuffer::from_slice(&(0..t).flat_map(|j| routes[s + j].clone()).collect::<Vec<_>>()).unwrap()).collect();
        let n = wins.len();
        let mut i = 0;
        let grouped = 1e3 * time_ms(n.min(100), || {
            i += 1;
            let di = &wins[i % n];
            moe_gate_up_q6k_pt(&gate, &up, di, &dxs, &mut a, ff, dim, kk, t)?;
            moe_down_q6k_pt(&down, di, &dw, &a, &mut yy, ff, dim, kk, t)
        })
        .unwrap();
        let mut i = 0;
        let serial = 1e3 * time_ms(n.min(100), || {
            i += 1;
            let di = &wins[i % n];
            for j in 0..t {
                moe_gate_up_q6k_p(&gate, &up, &di.slice(j * 8, 8), &dxs.slice(j * dim, dim), &mut a1, ff, dim, kk)?;
                moe_down_q6k_p(&down, &di.slice(j * 8, 8), &dw.slice(j * 8, 8), &a1, &mut y1, ff, dim, kk)?;
            }
            Ok(())
        })
        .unwrap();
        line += &format!("  T{t} grouped {grouped:.1} us vs serial {serial:.1} us");
    }
    eprintln!("{line}");
}
