//! A4 L0: chunked-prefill kernels vs the decode / window kernels on the same operands.
//! GEMMs: equal up to f32 summation order (relative error per output vs the row's scale);
//! rows helpers: bitwise. Then cold timings of a 256-row chunk vs 8-row windows.
//! Needs WM_GPU_TESTS=1 and WM_GGUF=<Q6 trunk> (real expert weights).
use wm_cuda::*;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}
/// max |a - b| / (max |b| over the row block + tiny)
fn rel(a: &[f32], b: &[f32], n: usize) -> f32 {
    let mut worst = 0f32;
    for (ra, rb) in a.chunks(n).zip(b.chunks(n)) {
        let s = rb.iter().fold(0f32, |m, v| m.max(v.abs())) + 1e-30;
        for (x, y) in ra.iter().zip(rb) {
            worst = worst.max((x - y).abs() / s);
        }
    }
    worst
}

#[test]
fn prefill_kernels_match_and_time() {
    let Some(dev) = gpu_tests_enabled() else {
        return;
    };
    set_device(dev).unwrap();
    let mut seed = 11u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    // ---- Q8 planes GEMM vs matvec_t (8-row windows)
    for &(rows, k, t) in &[(1000usize, 2048usize, 100usize), (6176, 2048, 256), (2048, 4096, 37), (2048, 256, 256), (6176, 2048, 1024)] {
        let mut blocks = vec![];
        for _ in 0..rows * k / 32 {
            // fp16 scale bits: exponent 6..9 (2^-9 .. 2^-6), random mantissa
            let d: u16 = ((6 + (rnd().abs() * 3.99) as u16) << 10) | ((rnd().abs() * 1023.0) as u16);
            blocks.extend_from_slice(&d.to_le_bytes());
            for _ in 0..32 {
                blocks.push(((rnd() * 127.0) as i8) as u8);
            }
        }
        let w = Q8Planes::from_gguf(&blocks).unwrap();
        let mut ublocks = blocks.clone();
        for b in ublocks.chunks_mut(34) {
            b[2..].reverse();
        }
        let u = Q8Planes::from_gguf(&ublocks).unwrap();
        let x: Vec<f32> = (0..t * k).map(|_| rnd()).collect();
        let dx = DeviceBuffer::from_slice(&x).unwrap();
        let mut xq = DeviceBuffer::<i8>::new(t * k).unwrap();
        let mut xd = DeviceBuffer::<f32>::new(t * k / 32).unwrap();
        quantize_x_q8(&dx, &mut xq, &mut xd, t * k).unwrap();
        let mut y = DeviceBuffer::<f32>::new(t * rows).unwrap();
        let mut y8 = DeviceBuffer::<f32>::new(8 * rows).unwrap();
        w.gemm(&xq, &xd, &mut y, rows, k, t).unwrap();
        let yg = y.to_vec().unwrap();
        let mut yr = vec![];
        for c in (0..t).step_by(8) {
            let n = (t - c).min(8);
            w.matvec_t(&xq.slice(c * k, n * k), &xd.slice(c * k / 32, n * k / 32), &mut y8, rows, k, n).unwrap();
            yr.extend_from_slice(&y8.to_vec().unwrap()[..n * rows]);
        }
        let e = rel(&yg, &yr, rows);
        eprintln!("mmq {rows}x{k} t={t}: max rel err {e:.2e}");
        assert!(e < 2e-6, "mmq {rows}x{k} t={t}: {e}");
        // swiglu vs the planes swiglu per row
        w.gemm_swiglu(&u, &xq, &xd, &mut y, rows, k, t).unwrap();
        let ys = y.to_vec().unwrap();
        let mut y1 = DeviceBuffer::<f32>::new(rows).unwrap();
        let mut ws = vec![];
        for j in 0..t {
            w.swiglu(&u, &xq.slice(j * k, k), &xd.slice(j * k / 32, k / 32), &mut y1, rows, k).unwrap();
            ws.extend_from_slice(&y1.to_vec().unwrap());
        }
        let e = rel(&ys, &ws, rows);
        eprintln!("mmq swiglu {rows}x{k} t={t}: max rel err {e:.2e}");
        assert!(e < 1e-5, "swiglu {e}");
        if t == 1024 {
            let wide = time_ms(20, || w.gemm(&xq, &xd, &mut y, rows, k, t)).unwrap();
            let sw = time_ms(20, || w.gemm_swiglu(&u, &xq, &xd, &mut y, rows, k, t)).unwrap();
            let tm = |ms: f32, n: f64| n * (rows * k * t) as f64 / ms as f64 / 1e9;
            eprintln!("  {rows}x{k} T=1024: gemm {wide:.3} ms ({:.2} TMAC/s), swiglu {sw:.3} ms ({:.2} TMAC/s)", tm(wide, 1.0), tm(sw, 2.0));
        }
        if t == 256 {
            let wide = time_ms(20, || w.gemm(&xq, &xd, &mut y, rows, k, t)).unwrap();
            let win = time_ms(20, || {
                for c in (0..t).step_by(8) {
                    w.matvec_t(&xq.slice(c * k, 8 * k), &xd.slice(c * k / 32, 8 * k / 32), &mut y8, rows, k, 8)?;
                }
                Ok(())
            })
            .unwrap();
            eprintln!("  {rows}x{k} T=256: gemm {wide:.3} ms vs 32 windows of 8 {win:.3} ms");
        }
    }
    // ---- rows helpers: bitwise
    let t = 64;
    let lg: Vec<f32> = (0..t * 257).map(|_| rnd() * 4.0).collect();
    let dlg = DeviceBuffer::from_slice(&lg).unwrap();
    let (mut ids, mut wts) = (DeviceBuffer::<i32>::new(t * 8).unwrap(), DeviceBuffer::<f32>::new(t * 8).unwrap());
    let (mut i1, mut w1) = (DeviceBuffer::<i32>::new(8).unwrap(), DeviceBuffer::<f32>::new(8).unwrap());
    moe_route_rows(&dlg, 257, 256, 8, &mut ids, &mut wts, t).unwrap();
    let (iv, wv) = (ids.to_vec().unwrap(), wts.to_vec().unwrap());
    for j in 0..t {
        moe_route(&dlg.slice(j * 257, 257), 256, 8, &mut i1, &mut w1).unwrap();
        assert_eq!(i1.to_vec().unwrap(), iv[j * 8..j * 8 + 8]);
        assert_eq!(bits(&w1.to_vec().unwrap()), bits(&wv[j * 8..j * 8 + 8]));
    }
    let h0: Vec<f32> = (0..t * 8192).map(|_| rnd()).collect();
    let o: Vec<f32> = (0..t * 2048).map(|_| rnd()).collect();
    let inj: Vec<f32> = (0..t * 4).map(|_| rnd()).collect();
    let (mut h, do_, dinj) = (DeviceBuffer::from_slice(&h0).unwrap(), DeviceBuffer::from_slice(&o).unwrap(), DeviceBuffer::from_slice(&inj).unwrap());
    let mut h1 = DeviceBuffer::from_slice(&h0).unwrap();
    hc_inject_rows(&mut h, &do_, &dinj, t).unwrap();
    for j in 0..t {
        hc_inject(&mut h1.slice_mut(j * 8192, 8192), &do_.slice(j * 2048, 2048), &dinj.slice(j * 4, 4)).unwrap();
    }
    assert_eq!(bits(&h.to_vec().unwrap()), bits(&h1.to_vec().unwrap()), "hc_inject_rows");
    let (mut ya, mut yb) = (DeviceBuffer::from_slice(&o).unwrap(), DeviceBuffer::from_slice(&o).unwrap());
    let xv = DeviceBuffer::from_slice(&h0[..t * 2048]).unwrap();
    gated_add_rows(&mut ya, &xv, &dlg, 257, 256, t).unwrap();
    for j in 0..t {
        gated_add_at(&mut yb.slice_mut(j * 2048, 2048), &xv.slice(j * 2048, 2048), &dlg.slice(j * 257, 257), 256, 2048).unwrap();
    }
    assert_eq!(bits(&ya.to_vec().unwrap()), bits(&yb.to_vec().unwrap()), "gated_add_rows");
    eprintln!("rows helpers: bitwise");
    // ---- f32 GEMM vs f32_matvec_t
    let (rows, k, t) = (1024usize, 2048usize, 100usize);
    let w: Vec<f32> = (0..rows * k).map(|_| rnd() * 0.05).collect();
    let x: Vec<f32> = (0..t * k).map(|_| rnd()).collect();
    let (dw, dx) = (DeviceBuffer::from_slice(&w).unwrap(), DeviceBuffer::from_slice(&x).unwrap());
    let mut y = DeviceBuffer::<f32>::new(t * rows).unwrap();
    let mut y1 = DeviceBuffer::<f32>::new(rows).unwrap();
    sgemm_f32(&dw, &dx, &mut y, rows, k, t).unwrap();
    let yg = y.to_vec().unwrap();
    let mut yr = vec![];
    for j in 0..t {
        f32_matvec(&dw, &dx.slice(j * k, k), &mut y1, rows, k).unwrap();
        yr.extend_from_slice(&y1.to_vec().unwrap());
    }
    let e = rel(&yg, &yr, rows);
    eprintln!("sgemm {rows}x{k} t={t}: max rel err {e:.2e}");
    assert!(e < 2e-6);
    // router shape (merged router 257 x 2048), chunk half of 1024 rows: timing
    {
        let (rows, k, t) = (257usize, 2048usize, 1024usize);
        let w: Vec<f32> = (0..rows * k).map(|_| rnd() * 0.05).collect();
        let x: Vec<f32> = (0..t * k).map(|_| rnd()).collect();
        let (dw, dx) = (DeviceBuffer::from_slice(&w).unwrap(), DeviceBuffer::from_slice(&x).unwrap());
        let mut y = DeviceBuffer::<f32>::new(t * rows).unwrap();
        let ms = time_ms(20, || sgemm_f32(&dw, &dx, &mut y, rows, k, t)).unwrap();
        let yv = y.to_vec().unwrap();
        let sum: f64 = yv.iter().map(|v| *v as f64).sum();
        eprintln!("  sgemm {rows}x{k} T={t}: {ms:.3} ms ({:.2} TFMA/s), checksum bits {:016x}", (rows * k * t) as f64 / ms as f64 / 1e9, sum.to_bits());
    }
    // ---- grouped experts on real layer-0 weights (H2 shard: ff 256)
    let Ok(p) = std::env::var("WM_GGUF") else {
        return;
    };
    let g = wm_core::gguf::GgufFile::open(&p).unwrap();
    let (ff_all, ff, dim, kk) = (512usize, 256usize, 2048usize, 8usize);
    let half = |name: &str| -> Vec<u8> {
        let b = g.tensor_data(g.tensor(name).unwrap());
        let per_row = b.len() / (256 * ff_all);
        let mut out = vec![];
        for e in 0..256 {
            out.extend_from_slice(&b[(e * ff_all) * per_row..(e * ff_all + ff) * per_row]);
        }
        q6k_split8(&out)
    };
    let gate = DeviceBuffer::from_slice(&half("blk.0.ffn_gate_exps.weight")).unwrap();
    let up = DeviceBuffer::from_slice(&half("blk.0.ffn_up_exps.weight")).unwrap();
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
    for &t in &[37usize, 256, 512, 1024] {
        // routing: 8 distinct experts per row, skewed towards low ids (real routing is uneven)
        let mut ids = vec![];
        for _ in 0..t {
            let mut row: Vec<i32> = vec![];
            while row.len() < 8 {
                let e = ((rnd().abs() * rnd().abs()) * 256.0) as i32 % 256;
                if !row.contains(&e) {
                    row.push(e);
                }
            }
            ids.extend(row);
        }
        let wv: Vec<f32> = (0..t * 8).map(|i| 0.05 + (i % 8) as f32 * 0.02).collect();
        let x: Vec<f32> = (0..t * dim).map(|_| rnd()).collect();
        let (di, dw, dx) = (DeviceBuffer::from_slice(&ids).unwrap(), DeviceBuffer::from_slice(&wv).unwrap(), DeviceBuffer::from_slice(&x).unwrap());
        let (mut offs, mut perm) = (DeviceBuffer::<i32>::new(257).unwrap(), DeviceBuffer::<i32>::new(t * 8).unwrap());
        let mut a = DeviceBuffer::<f32>::new(t * kk * ff).unwrap();
        let mut yp = DeviceBuffer::<f32>::new(t * kk * dim).unwrap();
        let mut y = DeviceBuffer::<f32>::new(t * dim).unwrap();
        moe_sort(&di, t, &mut offs, &mut perm).unwrap();
        moe_gate_up_g(&gate, &up, &offs, &perm, &dx, &mut a, ff, dim, t).unwrap();
        moe_down_g(&down, &offs, &perm, &dw, &a, &mut yp, &mut y, ff, dim, kk, t).unwrap();
        let (ag, yg) = (a.to_vec().unwrap(), y.to_vec().unwrap());
        let (mut a1, mut y1) = (DeviceBuffer::<f32>::new(kk * ff).unwrap(), DeviceBuffer::<f32>::new(dim).unwrap());
        let (mut ar, mut yr) = (vec![], vec![]);
        for j in 0..t {
            moe_gate_up_q6k_p(&gate, &up, &di.slice(j * 8, 8), &dx.slice(j * dim, dim), &mut a1, ff, dim, kk).unwrap();
            moe_down_q6k_p(&down, &di.slice(j * 8, 8), &dw.slice(j * 8, 8), &a1, &mut y1, ff, dim, kk).unwrap();
            ar.extend(a1.to_vec().unwrap());
            yr.extend(y1.to_vec().unwrap());
        }
        let (ea, ey) = (rel(&ag, &ar, ff), rel(&yg, &yr, dim));
        eprintln!("grouped experts t={t}: gate/up max rel err {ea:.2e}, down+combine {ey:.2e}");
        // E092 DP4A experts: two int8 activation planes, relative error ~1/127^2 per block (WM_MOE_DP4A=0: f32, 1e-5)
        let tol = if std::env::var("WM_MOE_DP4A").as_deref() == Ok("0") { 1e-5 } else { 3e-4 };
        assert!(ea < tol && ey < tol, "experts {ea} {ey}");
        if t >= 256 {
            let gr = time_ms(10, || {
                moe_sort(&di, t, &mut offs, &mut perm)?;
                moe_gate_up_g(&gate, &up, &offs, &perm, &dx, &mut a, ff, dim, t)?;
                moe_down_g(&down, &offs, &perm, &dw, &a, &mut yp, &mut y, ff, dim, kk, t)
            })
            .unwrap();
            let win = time_ms(10, || {
                for c in (0..t).step_by(8) {
                    moe_gate_up_q6k_pt(&gate, &up, &di.slice(c * 8, 64), &dx.slice(c * dim, 8 * dim), &mut a, ff, dim, kk, 8)?;
                    moe_down_q6k_pt(&down, &di.slice(c * 8, 64), &dw.slice(c * 8, 64), &a, &mut y, ff, dim, kk, 8)?;
                }
                Ok(())
            })
            .unwrap();
            eprintln!("  experts T={t} (one layer shard): grouped {gr:.3} ms vs {} windows of 8 {win:.3} ms; {:.0} rows/ms grouped", t / 8, t as f32 / gr);
        }
    }
}

/// T016: the whole-card grouping sort gives the stable sort by expert, as the one-CTA kernel does.
#[test]
fn moe_sort_is_stable_by_expert() {
    let Some(dev) = gpu_tests_enabled() else {
        return;
    };
    set_device(dev).unwrap();
    // the Pascal kernel (RC2's) takes up to 1024 rows, the largest half chunk there
    let max = if compute_capability() >= 70 { 2048 } else { 1024 };
    for (n, t) in [1usize, 7, 127, 128, 129, 200, 1000, 1024, 2048].into_iter().filter(|&t| t <= max).enumerate() {
        let mut s = 0x9e37_79b9u32.wrapping_add(n as u32);
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        // skewed routing: half of the pairs go to 16 experts; the extremes 0 and 255 occur
        let ids: Vec<i32> = (0..t * 8).map(|_| if rnd() & 1 == 0 { (rnd() % 16 * 17) as i32 } else { (rnd() % 256) as i32 }).collect();
        let di = DeviceBuffer::from_slice(&ids).unwrap();
        let (mut offs, mut perm) = (DeviceBuffer::<i32>::new(257).unwrap(), DeviceBuffer::<i32>::new(moe_perm_len(t)).unwrap());
        moe_sort(&di, t, &mut offs, &mut perm).unwrap();
        let mut want: Vec<i32> = (0..(t * 8) as i32).collect();
        want.sort_by_key(|&p| ids[p as usize]);
        assert_eq!(&perm.to_vec().unwrap()[..t * 8], &want[..], "t {t}");
        let o: Vec<i32> = (0..=256).map(|e| ids.iter().filter(|&&i| i < e).count() as i32).collect();
        assert_eq!(offs.to_vec().unwrap(), o, "t {t}");
    }
}

/// T018: `ple_rows` = one `ple_at` per row, bitwise, over chunks of every alignment to the ring (state carried).
#[test]
fn ple_rows_bitwise() {
    let Some(dev) = gpu_tests_enabled() else {
        return;
    };
    set_device(dev).unwrap();
    let mut seed = 5u64;
    let mut vec = |n: usize, s: f32| -> Vec<f32> {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * s
            })
            .collect()
    };
    let up = |v: &[f32]| DeviceBuffer::from_slice(v).unwrap();
    let w = PleWeights { norm_key: up(&vec(8192, 1.5)), norm_query: up(&vec(8192, 1.5)), norm_conv: up(&vec(8192, 1.5)), conv: up(&vec(8192 * 4, 0.7)) };
    let (mut sa, mut sb) = (PleDevState::new().unwrap(), PleDevState::new().unwrap());
    let mut p0 = 0usize;
    for t in [1usize, 2, 5, 9, 17, 100, 3, 16, 64] {
        let (key, value, h) = (up(&vec(t * 8192, 1.0)), up(&vec(t * 2048, 1.0)), vec(t * 8192, 2.0));
        let pos = DeviceBuffer::from_slice(&(p0 as i32..(p0 + t) as i32).collect::<Vec<_>>()).unwrap();
        let (mut ha, mut hb) = (up(&h), up(&h));
        for j in 0..t {
            ple_at(&w, &mut sa, &key.slice(j * 8192, 8192), &value.slice(j * 2048, 2048), &mut ha.slice_mut(j * 8192, 8192), &pos.slice(j, 1), 1e-6).unwrap();
        }
        ple_rows(&w, &mut sb, &key, &value, &mut hb, &pos, t, 1e-6).unwrap();
        assert!(bits(&ha.to_vec().unwrap()) == bits(&hb.to_vec().unwrap()), "h at t {t}");
        assert!(bits(&sa.ring.to_vec().unwrap()) == bits(&sb.ring.to_vec().unwrap()), "ring at t {t}");
        p0 += t;
    }
}

/// T022: the grouped experts on a card's main and side streams at the same time (the trunk's next chunk and the drafter's
/// split experts on card 1) give what each gives alone: their scratch must not be shared.
#[test]
fn grouped_experts_on_two_streams() {
    let Some(dev) = gpu_tests_enabled() else {
        return;
    };
    set_device(dev).unwrap();
    let mut s = 11u64;
    let mut rnd = move || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 33) as u32
    };
    let (ff, dim, k, ne) = (256usize, 2048usize, 8usize, 256usize);
    // random Q6_K blocks (128 low, 64 high, 16 scales, f16 d)
    let mut q6 = |blocks: usize| -> DeviceBuffer<u8> {
        let mut b: Vec<u8> = (0..blocks * 210).map(|_| rnd() as u8).collect();
        for x in b.chunks_exact_mut(210) {
            let d = 0x1000u16 + x[208] as u16;
            x[208..].copy_from_slice(&d.to_le_bytes());
        }
        DeviceBuffer::from_slice(&q6k_split8(&b)).unwrap()
    };
    let (gate, up, down) = (q6(ne * ff * dim / 256), q6(ne * ff * dim / 256), q6(ne * dim * ff / 256));
    struct Job {
        t: usize,
        x: DeviceBuffer<f32>,
        w: DeviceBuffer<f32>,
        offs: DeviceBuffer<i32>,
        perm: DeviceBuffer<i32>,
        a: DeviceBuffer<f32>,
        yp: DeviceBuffer<f32>,
        y: DeviceBuffer<f32>,
    }
    let mut r = 77u64;
    let mut job = |t: usize| {
        let mut n = || {
            r = r.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (r >> 33) as u32
        };
        let ids: Vec<i32> = (0..t).flat_map(|_| { let b = n(); (0..8).map(move |i| ((b as usize + i * 37) % 256) as i32) }).collect();
        let x: Vec<f32> = (0..t * dim).map(|_| n() as f32 / (1u32 << 30) as f32 - 1.0).collect();
        let (mut offs, mut perm) = (DeviceBuffer::new(257).unwrap(), DeviceBuffer::new(moe_perm_len(t)).unwrap());
        moe_sort(&DeviceBuffer::from_slice(&ids).unwrap(), t, &mut offs, &mut perm).unwrap();
        synchronize().unwrap();
        Job { t, x: DeviceBuffer::from_slice(&x).unwrap(), w: DeviceBuffer::from_slice(&vec![0.125f32; t * 8]).unwrap(), offs, perm, a: DeviceBuffer::new(t * 8 * ff).unwrap(), yp: DeviceBuffer::new(t * 8 * dim).unwrap(), y: DeviceBuffer::new(t * dim).unwrap() }
    };
    let run = |j: &mut Job| {
        moe_gate_up_g(&gate, &up, &j.offs, &j.perm, &j.x, &mut j.a, ff, dim, j.t).unwrap();
        moe_down_g(&down, &j.offs, &j.perm, &j.w, &j.a, &mut j.yp, &mut j.y, ff, dim, k, j.t).unwrap();
    };
    let (mut main, mut side) = (job(1024), job(512));
    run(&mut main);
    let want_m = bits(&main.y.to_vec().unwrap());
    set_side(true);
    run(&mut side);
    let want_s = bits(&side.y.to_vec().unwrap());
    set_side(false);
    let mut bad = (0, 0);
    for _ in 0..20 {
        for _ in 0..4 {
            run(&mut main);
            set_side(true);
            run(&mut side);
            set_side(false);
        }
        set_side(true);
        synchronize().unwrap();
        let s = bits(&side.y.to_vec().unwrap());
        set_side(false);
        synchronize().unwrap();
        let m = bits(&main.y.to_vec().unwrap());
        bad.0 += (m != want_m) as usize;
        bad.1 += (s != want_s) as usize;
    }
    assert_eq!(bad, (0, 0), "rounds of 20 with a wrong (main, side) result");
}
