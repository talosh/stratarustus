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

/// E041: padded (212-byte block) MoE kernels vs the scalar reference (full experts) and vs the unpadded kernels on
/// the H2 card-0 shard (ff 256: gate/up rows 0..256 of every expert, down column block 0); interleaved timing.
#[test]
fn padded_moe_matches_and_times() {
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
    let (dim, ne, k) = (2048usize, 256usize, 8usize);
    let (gb, ub, db) = (get("blk.7.ffn_gate_exps.weight"), get("blk.7.ffn_up_exps.weight"), get("blk.7.ffn_down_exps.weight"));
    // H2 card-0 shard
    let rb_d = row_bytes(Q6_K, dim);
    let mut gs = vec![];
    let mut us = vec![];
    for e in 0..ne {
        gs.extend_from_slice(&gb[(e * 512) * rb_d..(e * 512 + 256) * rb_d]);
        us.extend_from_slice(&ub[(e * 512) * rb_d..(e * 512 + 256) * rb_d]);
    }
    let rb_f = row_bytes(Q6_K, 512);
    let mut ds = vec![];
    for r in 0..ne * dim {
        ds.extend_from_slice(&db[r * rb_f..r * rb_f + 210]);
    }
    let mut seed = 21u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    let x: Vec<f32> = (0..dim).map(|_| rnd()).collect();
    let dx = DeviceBuffer::from_slice(&x).unwrap();
    let ids = DeviceBuffer::from_slice(&[3i32, 40, 77, 100, 150, 180, 200, 250]).unwrap();
    let wts = DeviceBuffer::from_slice(&[0.3f32, 0.2, 0.1, 0.1, 0.1, 0.08, 0.07, 0.05]).unwrap();
    for (name, ff, gsrc, usrc, dsrc) in [("full ff512", 512usize, gb, ub, db), ("H2 shard ff256", 256, &gs[..], &us[..], &ds[..])] {
        let (g0, u0, d0) = (DeviceBuffer::from_slice(gsrc).unwrap(), DeviceBuffer::from_slice(usrc).unwrap(), DeviceBuffer::from_slice(dsrc).unwrap());
        let (g1, u1, d1) = (
            DeviceBuffer::from_slice(&q6k_split8(gsrc)).unwrap(),
            DeviceBuffer::from_slice(&q6k_split8(usrc)).unwrap(),
            DeviceBuffer::from_slice(&q6k_split8(dsrc)).unwrap(),
        );
        let mut a0 = DeviceBuffer::<f32>::new(k * ff).unwrap();
        let mut a1 = DeviceBuffer::<f32>::new(k * ff).unwrap();
        let mut y0 = DeviceBuffer::<f32>::new(dim).unwrap();
        let mut y1 = DeviceBuffer::<f32>::new(dim).unwrap();
        moe_gate_up_q6k(&g0, &u0, &ids, &dx, &mut a0, ff, dim, k).unwrap();
        moe_down_q6k(&d0, &ids, &wts, &a0, &mut y0, ff, dim, k).unwrap();
        moe_gate_up_q6k_p(&g1, &u1, &ids, &dx, &mut a1, ff, dim, k).unwrap();
        moe_down_q6k_p(&d1, &ids, &wts, &a1, &mut y1, ff, dim, k).unwrap();
        let rel = |p: &[f32], q: &[f32]| {
            let (mut e2, mut n2) = (0f64, 0f64);
            for (a, b) in p.iter().zip(q) {
                e2 += (*a as f64 - *b as f64).powi(2);
                n2 += (*b as f64).powi(2);
            }
            (e2 / n2).sqrt()
        };
        let (va0, va1, vy0, vy1) = (a0.to_vec().unwrap(), a1.to_vec().unwrap(), y0.to_vec().unwrap(), y1.to_vec().unwrap());
        let (ra, ry) = (rel(&va1, &va0), rel(&vy1, &vy0));
        // scalar reference for the padded result (exact f64 over dequantised rows)
        let row = |b: &[u8], r: usize, kk: usize| {
            let rb = row_bytes(Q6_K, kk);
            let mut v = vec![0f32; kk];
            dequant_row(Q6_K, &b[r * rb..(r + 1) * rb], &mut v);
            v
        };
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(&p, &q)| p as f64 * q as f64).sum::<f64>();
        let idv = ids.to_vec().unwrap();
        let wv = wts.to_vec().unwrap();
        let mut want = vec![0f64; dim];
        for (j, &e) in idv.iter().enumerate() {
            let e = e as usize;
            let a: Vec<f32> = (0..ff)
                .map(|r| {
                    let gv = dot(&row(gsrc, e * ff + r, dim), &x) as f32;
                    let uv = dot(&row(usrc, e * ff + r, dim), &x) as f32;
                    gv / (1.0 + (-gv).exp()) * uv
                })
                .collect();
            for d in 0..dim {
                want[d] += wv[j] as f64 * dot(&row(dsrc, e * dim + d, ff), &a);
            }
        }
        let wf: Vec<f32> = want.iter().map(|&v| v as f32).collect();
        let (r_ref0, r_ref1) = (rel(&vy0, &wf), rel(&vy1, &wf));
        eprintln!("{name}: padded vs unpadded a {ra:.2e} y {ry:.2e}; vs scalar reference: unpadded {r_ref0:.2e}, padded {r_ref1:.2e}");
        assert!(r_ref1 < 1e-5, "{name}: padded rel {r_ref1}");
        for pair in 0..4 {
            for padded in [pair % 2 == 1, pair % 2 == 0] {
                let gu = time_ms(50, || {
                    if padded {
                        moe_gate_up_q6k_p(&g1, &u1, &ids, &dx, &mut a1, ff, dim, k)
                    } else {
                        moe_gate_up_q6k(&g0, &u0, &ids, &dx, &mut a0, ff, dim, k)
                    }
                })
                .unwrap();
                let dn = time_ms(50, || {
                    if padded {
                        moe_down_q6k_p(&d1, &ids, &wts, &a1, &mut y1, ff, dim, k)
                    } else {
                        moe_down_q6k(&d0, &ids, &wts, &a0, &mut y0, ff, dim, k)
                    }
                })
                .unwrap();
                eprintln!("  {name} pair={pair} padded={padded} gate_up {:.1} us down {:.1} us", gu * 1e3, dn * 1e3);
            }
        }
    }
}

/// E044: routing fused into the padded gate/up kernel is bit-identical to moe_route + moe_gate_up_q6k_p (random
/// logits, including exact ties), and its time vs the two launches.
#[test]
fn fused_route_gate_up_bit_identical() {
    let Some(dev) = gpu_tests_enabled() else {
        return;
    };
    let Ok(p) = std::env::var("WM_GGUF") else {
        return;
    };
    set_device(dev).unwrap();
    let g = wm_core::gguf::GgufFile::open(&p).unwrap();
    let get = |n: &str| g.tensor_data(g.tensor(n).unwrap());
    let (dim, ne, k, ff) = (2048usize, 256usize, 8usize, 512usize);
    let gp = DeviceBuffer::from_slice(&q6k_split8(get("blk.7.ffn_gate_exps.weight"))).unwrap();
    let up = DeviceBuffer::from_slice(&q6k_split8(get("blk.7.ffn_up_exps.weight"))).unwrap();
    let mut seed = 77u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    let x: Vec<f32> = (0..dim).map(|_| rnd()).collect();
    let dx = DeviceBuffer::from_slice(&x).unwrap();
    for trial in 0..20 {
        let mut logits: Vec<f32> = (0..ne).map(|_| rnd() * 4.0).collect();
        if trial % 4 == 1 {
            // exact ties among the top values
            let top = logits.iter().cloned().fold(f32::MIN, f32::max);
            for i in [3usize, 100, 200, 255] {
                logits[i] = top;
            }
        }
        let dl = DeviceBuffer::from_slice(&logits).unwrap();
        let (mut i0, mut w0) = (DeviceBuffer::<i32>::new(k).unwrap(), DeviceBuffer::<f32>::new(k).unwrap());
        let (mut i1, mut w1) = (DeviceBuffer::<i32>::new(k).unwrap(), DeviceBuffer::<f32>::new(k).unwrap());
        let mut a0 = DeviceBuffer::<f32>::new(k * ff).unwrap();
        let mut a1 = DeviceBuffer::<f32>::new(k * ff).unwrap();
        moe_route(&dl, ne, k, &mut i0, &mut w0).unwrap();
        moe_gate_up_q6k_p(&gp, &up, &i0, &dx, &mut a0, ff, dim, k).unwrap();
        moe_gate_up_route_q6k_p(&gp, &up, &dl, ne, k, &mut i1, &mut w1, &dx, &mut a1, ff, dim).unwrap();
        assert_eq!(i0.to_vec().unwrap(), i1.to_vec().unwrap(), "trial {trial}: ids");
        let bits = |v: Vec<f32>| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(w0.to_vec().unwrap()), bits(w1.to_vec().unwrap()), "trial {trial}: weights");
        assert_eq!(bits(a0.to_vec().unwrap()), bits(a1.to_vec().unwrap()), "trial {trial}: activations");
    }
    let dl = DeviceBuffer::from_slice(&(0..ne).map(|i| (i as f32 * 0.37).sin()).collect::<Vec<_>>()).unwrap();
    let (mut i0, mut w0) = (DeviceBuffer::<i32>::new(k).unwrap(), DeviceBuffer::<f32>::new(k).unwrap());
    let mut a0 = DeviceBuffer::<f32>::new(k * ff).unwrap();
    let ru = 1e3 * time_ms(50, || moe_route(&dl, ne, k, &mut i0, &mut w0)).unwrap();
    eprintln!("moe_route alone: {ru:.1} us");
    for pair in 0..3 {
        for fused in [pair % 2 == 1, pair % 2 == 0] {
            let us = 1e3
                * time_ms(50, || {
                    if fused {
                        moe_gate_up_route_q6k_p(&gp, &up, &dl, ne, k, &mut i0, &mut w0, &dx, &mut a0, ff, dim)
                    } else {
                        moe_route(&dl, ne, k, &mut i0, &mut w0)?;
                        moe_gate_up_q6k_p(&gp, &up, &i0, &dx, &mut a0, ff, dim, k)
                    }
                })
                .unwrap();
            eprintln!("pair={pair} fused={fused} {us:.1} us");
        }
    }
}

/// T046: the fused window expert block (route + gate/up + down in one persistent launch) is bit-identical to the three
/// launches for t = 1..8 rows, ff 256 (H2 card shard) and 512, with the full grid and with small grids (more items per
/// CTA, counters reused across launches); then the time of each inside a CUDA graph, as decode runs them.
#[test]
fn fused_window_expert_block_bit_identical() {
    let Some(dev) = gpu_tests_enabled() else {
        return;
    };
    let Ok(p) = std::env::var("WM_GGUF") else {
        eprintln!("skipped: set WM_GGUF");
        return;
    };
    set_device(dev).unwrap();
    moe_fused_init().unwrap();
    let g = wm_core::gguf::GgufFile::open(&p).unwrap();
    let get = |n: &str| g.tensor_data(g.tensor(n).unwrap());
    let (dim, ne, k, rr) = (2048usize, 256usize, 8usize, 257usize);
    let (gb, ub, db) = (get("blk.7.ffn_gate_exps.weight"), get("blk.7.ffn_up_exps.weight"), get("blk.7.ffn_down_exps.weight"));
    let rb_d = row_bytes(Q6_K, dim);
    let rb_f = row_bytes(Q6_K, 512);
    let mut seed = 46u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    let bits = |v: Vec<f32>| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
    for ff in [256usize, 512] {
        let (gs, us, ds) = if ff == 256 {
            let (mut gs, mut us, mut ds) = (vec![], vec![], vec![]);
            for e in 0..ne {
                gs.extend_from_slice(&gb[(e * 512) * rb_d..(e * 512 + 256) * rb_d]);
                us.extend_from_slice(&ub[(e * 512) * rb_d..(e * 512 + 256) * rb_d]);
            }
            for r in 0..ne * dim {
                ds.extend_from_slice(&db[r * rb_f..r * rb_f + 210]);
            }
            (gs, us, ds)
        } else {
            (gb.to_vec(), ub.to_vec(), db.to_vec())
        };
        let gp = DeviceBuffer::from_slice(&q6k_split8(&gs)).unwrap();
        let up = DeviceBuffer::from_slice(&q6k_split8(&us)).unwrap();
        let dp = DeviceBuffer::from_slice(&q6k_split8(&ds)).unwrap();
        for t in 1..=8usize {
            let x: Vec<f32> = (0..t * dim).map(|_| rnd()).collect();
            let mut lg: Vec<f32> = (0..t * rr).map(|_| rnd() * 4.0).collect();
            if t == 3 {
                let top = lg[rr..2 * rr - 1].iter().cloned().fold(f32::MIN, f32::max);
                for i in [5usize, 99, 201] {
                    lg[rr + i] = top; // exact ties in row 1
                }
            }
            let (dx, dl) = (DeviceBuffer::from_slice(&x).unwrap(), DeviceBuffer::from_slice(&lg).unwrap());
            let (mut i0, mut w0) = (DeviceBuffer::<i32>::new(t * 8).unwrap(), DeviceBuffer::<f32>::new(t * 8).unwrap());
            let (mut a0, mut y0) = (DeviceBuffer::<f32>::new(t * k * ff).unwrap(), DeviceBuffer::<f32>::new(t * dim).unwrap());
            moe_route_rows(&dl, rr, ne, k, &mut i0, &mut w0, t).unwrap();
            moe_gate_up_q6k_pt(&gp, &up, &i0, &dx, &mut a0, ff, dim, k, t).unwrap();
            moe_down_q6k_pt(&dp, &i0, &w0, &a0, &mut y0, ff, dim, k, t).unwrap();
            let (r_i, r_w, r_a, r_y) = (i0.to_vec().unwrap(), bits(w0.to_vec().unwrap()), bits(a0.to_vec().unwrap()), bits(y0.to_vec().unwrap()));
            for cap in [0usize, 1, 7, 40] {
                for _rep in 0..2 {
                    let (mut i1, mut w1) = (DeviceBuffer::<i32>::new(t * 8).unwrap(), DeviceBuffer::<f32>::new(t * 8).unwrap());
                    let (mut a1, mut y1) = (DeviceBuffer::<f32>::new(t * k * ff).unwrap(), DeviceBuffer::<f32>::new(t * dim).unwrap());
                    moe_fused_q6k_pt(&gp, &up, &dp, &dl, rr, ne, k, &mut i1, &mut w1, &dx, &mut a1, &mut y1, ff, dim, t, cap).unwrap();
                    synchronize().unwrap();
                    assert_eq!(r_i, i1.to_vec().unwrap(), "ff {ff} t {t} cap {cap}: ids");
                    assert_eq!(r_w, bits(w1.to_vec().unwrap()), "ff {ff} t {t} cap {cap}: weights");
                    assert_eq!(r_a, bits(a1.to_vec().unwrap()), "ff {ff} t {t} cap {cap}: gate/up");
                    assert_eq!(r_y, bits(y1.to_vec().unwrap()), "ff {ff} t {t} cap {cap}: down");
                }
            }
            if ff == 256 && [1usize, 2, 4, 6].contains(&t) {
              // decode-like routing: the rows' logits differ by small noise, so they share most experts
              let base: Vec<f32> = (0..rr).map(|_| rnd() * 4.0).collect();
              let lc: Vec<f32> = (0..t * rr).map(|i| base[i % rr] + 0.15 * rnd()).collect();
              let dl = DeviceBuffer::from_slice(&lc).unwrap();
              for cap_t in [0usize, 288] {
                const N: usize = 20;
                let mut times = [0f32; 2];
                for (v, slot) in [(0usize, 0usize), (1, 1), (1, 1), (0, 0)] {
                    capture_begin().unwrap();
                    for _ in 0..N {
                        if v == 0 {
                            moe_route_rows(&dl, rr, ne, k, &mut i0, &mut w0, t).unwrap();
                            moe_gate_up_q6k_pt(&gp, &up, &i0, &dx, &mut a0, ff, dim, k, t).unwrap();
                            moe_down_q6k_pt(&dp, &i0, &w0, &a0, &mut y0, ff, dim, k, t).unwrap();
                        } else {
                            moe_fused_q6k_pt(&gp, &up, &dp, &dl, rr, ne, k, &mut i0, &mut w0, &dx, &mut a0, &mut y0, ff, dim, t, cap_t).unwrap();
                        }
                    }
                    let gr = capture_end().unwrap();
                    times[slot] += 1e3 * time_ms(30, || gr.launch()).unwrap() / N as f32 / 2.0;
                }
                eprintln!("ff {ff} t {t} grid {cap_t}: three launches {:.1} us, fused {:.1} us ({:+.1}%)", times[0], times[1], 100.0 * (times[1] / times[0] - 1.0));
              }
            }
        }
    }
}
