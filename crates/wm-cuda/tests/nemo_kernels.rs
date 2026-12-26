//! L0: every NemoChonk kernel against `wm_ref::nemo`, on random data in the model's ranges. `WM_GPU_TESTS=1 WM_GPU=n`.
use std::ptr::null;
use wm_cuda::{gpu_tests_enabled, nemo as k, set_device, synchronize, DeviceBuffer};
use wm_ref::nemo as r;

struct Rng(u64);
impl Rng {
    fn u(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    /// uniform in -a .. a
    fn f(&mut self, a: f32) -> f32 {
        (self.u() as f32 / (1u32 << 30) as f32 - 1.0) * a
    }
    fn v(&mut self, n: usize, a: f32) -> Vec<f32> {
        (0..n).map(|_| self.f(a)).collect()
    }
    /// values the model holds as BF16
    fn b(&mut self, n: usize, a: f32) -> Vec<f32> {
        (0..n).map(|_| r::bf(self.f(a))).collect()
    }
}
fn dev<T: Copy>(v: &[T]) -> DeviceBuffer<T> {
    DeviceBuffer::from_slice(v).unwrap()
}
fn zeros(n: usize) -> DeviceBuffer<f32> {
    dev(&vec![0f32; n])
}
fn u16s(v: &[f32]) -> Vec<u16> {
    v.iter().map(|x| (x.to_bits() >> 16) as u16).collect()
}
fn near(what: &str, got: &[f32], want: &[f32], tol: f64) {
    assert_eq!(got.len(), want.len(), "{what}");
    let (d, n) = got.iter().zip(want).fold((0f64, 0f64), |(d, n), (&a, &b)| (d + (a as f64 - b as f64).powi(2), n + (b as f64).powi(2)));
    let e = (d / n).sqrt();
    println!("{what}: relative L2 {e:.2e}");
    assert!(e < tol, "{what}: {e:.2e} (limit {tol:.0e})");
}
fn start(seed: u64) -> Option<Rng> {
    set_device(gpu_tests_enabled()?).unwrap();
    Some(Rng(seed))
}
/// Results rounded to BF16 may differ by one step where the exact value sits at a tie: 2^-8 of a few values.
const ROUNDED: f64 = 3e-4;

#[test]
fn streams_and_norms() {
    let Some(mut g) = start(1) else { return };
    const D: usize = r::DIM;
    let t = 3;
    let (h, w, norm) = (g.v(t * 3 * D, 2.0), g.v(3, 1.0), g.b(D, 1.5));
    let (dh, dw, dn, mut y) = (dev(&h), dev(&w), dev(&norm), zeros(t * D));
    unsafe { k::read(dh.as_ptr(), dw.as_ptr(), dn.as_ptr(), y.as_mut_ptr(), t as i32, 1e-5).unwrap() };
    let want: Vec<f32> = h.chunks(3 * D).flat_map(|h| r::read(h, &w, &norm)).collect();
    near("read", &y.to_vec().unwrap(), &want, ROUNDED);

    let (u, v, keep, wr) = (g.b(t * D, 1.0), g.b(t * D, 1.0), g.v(3, 1.0), g.v(3, 1.0));
    let mut dh = dev(&h);
    unsafe { k::write(dh.as_mut_ptr(), dev(&u).as_ptr(), dev(&v).as_ptr(), dev(&keep).as_ptr(), dev(&wr).as_ptr(), t as i32).unwrap() };
    synchronize().unwrap();
    let want: Vec<f32> = (0..t * 3 * D).map(|i| { let (row, s, c) = (i / (3 * D), i / D % 3, i % D); h[i].mul_add(keep[s], wr[s] * (u[row * D + c] + v[row * D + c])) }).collect();
    assert_eq!(dh.to_vec().unwrap(), want, "write is exact");

    let (x, b) = (g.b(t * 768, 3.0), g.b(768, 0.5));
    let (dx, dw, db, mut y) = (dev(&x), dev(&norm[..768]), dev(&b), zeros(t * 768));
    unsafe { k::rms(dx.as_ptr(), dw.as_ptr(), y.as_mut_ptr(), 768, t as i32, 1e-5).unwrap() };
    near("rms", &y.to_vec().unwrap(), &x.chunks(768).flat_map(|x| r::rms_norm(x, &norm[..768], 1e-5)).collect::<Vec<_>>(), ROUNDED);
    unsafe { k::layer_norm(dx.as_ptr(), 768, dw.as_ptr(), db.as_ptr(), y.as_mut_ptr(), 768, t as i32, 1e-6).unwrap() };
    near("layer norm", &y.to_vec().unwrap(), &x.chunks(768).flat_map(|x| r::layer_norm(x, &norm[..768], &b)).collect::<Vec<_>>(), ROUNDED);
    let x = g.b(5000, 40.0);
    let mut dx = dev(&x);
    unsafe { k::relu2(dx.as_mut_ptr(), 5000).unwrap() };
    near("relu2", &dx.to_vec().unwrap(), &x.iter().map(|&v| r::relu2(v, false)).collect::<Vec<_>>(), ROUNDED);
}

#[test]
fn matvec() {
    let Some(mut g) = start(2) else { return };
    for (rows, kk, t) in [(24, 3072, 1), (1536, 3072, 3), (3072, 1536, 4), (3000, 768, 7), (4, 3072, 1), (1000, 4096, 5), (500, 6144, 3), (500, 6144, 4)] {
        let (w, x) = (g.b(rows * kk, 0.1), g.b(t * kk, 2.0));
        let bytes: Vec<u8> = u16s(&w).iter().flat_map(|v| v.to_le_bytes()).collect();
        let (dw, dx, mut y) = (k::Mat::new(&u16s(&w), kk).unwrap(), dev(&x), zeros(rows * t));
        unsafe { k::matvec(&dw, dx.as_ptr(), y.as_mut_ptr(), rows, t as i32, false).unwrap() };
        let want: Vec<f32> = x.chunks(kk).flat_map(|x| r::matvec_bf16(&bytes, x, rows)).collect();
        near(&format!("matvec {rows} x {kk}, {t} rows"), &y.to_vec().unwrap(), &want, 5e-6);
    }
}

#[test]
fn recurrence_split_over_two_cards() {
    let Some(mut g) = start(3) else { return };
    const NH: usize = r::HEADS;
    let ch = NH * (128 + 3 * 128 + 3 * 64);
    let conv = g.b(4 * ch, 0.6);
    let a: Vec<f32> = (0..NH).map(|_| -(g.f(1.0).abs() * 2.0 + 0.05)).collect();
    let (dt, norm) = (g.v(NH, 2.0), g.b(NH * 64, 1.2));
    let c = r::GdpConst { conv: &conv, a: &a, dt: &dt, norm: &norm };
    let t = 4;
    let (mut rc, mut rs) = (vec![0f32; 3 * ch], vec![0f32; NH * 64 * 128]);
    // a card's heads h0 .. h0 + 12 out of [parts][24][n]
    let cut = |v: &[f32], h0: usize, parts: usize, n: usize| -> Vec<f32> { (0..parts).flat_map(|p| v[(p * NH + h0) * n..(p * NH + h0 + 12) * n].to_vec()).collect() };
    let cut_u = |v: &[f32], h0: usize, e: usize| -> Vec<f32> {
        let (q, kv) = v.split_at(NH * 128 * e);
        let (kk, vv) = kv.split_at(NH * 384 * e);
        [cut(q, h0, 1, 128 * e), cut(kk, h0, 3, 128 * e), cut(vv, h0, 3, 64 * e)].concat()
    };
    let half: Vec<_> = [0, 12].iter().map(|&h| (dev(&cut_u(&conv, h, 4)), dev(&a[h..h + 12]), dev(&dt[h..h + 12]), dev(&norm[h * 64..(h + 12) * 64]))).collect();
    let (cs, ss) = (3 * ch / 2, 12 * 64 * 128);
    let mut st: Vec<_> = (0..2).map(|_| (zeros(t * cs), zeros(t * ss))).collect();
    // windows of 4 rows of which `keep` count: the next one starts from the bank of the last row kept
    let mut from = 0;
    for keep in [4usize, 2, 1, 3] {
        let rows: Vec<_> = (0..t).map(|_| (g.b(ch, 1.5), g.b(NH * 64, 2.0), g.b(NH, 2.0), g.b(NH * 3, 2.0))).collect();
        let want: Vec<Vec<f32>> = rows[..keep].iter().map(|(u, z, al, be)| r::gdp_core(&c, u.clone(), z, al, be, &mut rc, &mut rs)).collect();
        for (i, h) in [0usize, 12].into_iter().enumerate() {
            let ld = ch / 2 + 12 * (64 + 1 + 3);
            let mut u = dev(&rows.iter().flat_map(|x| [cut_u(&x.0, h, 1), cut(&x.1, h, 1, 64), x.2[h..h + 12].to_vec(), cut(&x.3, h, 3, 1)].concat()).collect::<Vec<f32>>());
            let (w, s, mut o, step) = (&half[i], &mut st[i], zeros(t * 12 * 64), dev(&[0i32, 0, from]));
            unsafe {
                let p = u.as_mut_ptr();
                let (z, al) = (p.add(ch / 2), p.add(ch / 2 + 12 * 64));
                k::gdp(p, ld as i32, w.0.as_ptr(), s.0.as_mut_ptr(), al, al.add(12), w.1.as_ptr(), w.2.as_ptr(), s.1.as_mut_ptr(), step.as_ptr(), z, w.3.as_ptr(), o.as_mut_ptr(), 12, t as i32, 1e-5).unwrap();
            }
            synchronize().unwrap();
            near(&format!("gdp keep {keep} heads {h}.."), &o.to_vec().unwrap()[..keep * 12 * 64], &want.iter().flat_map(|o| o[h * 64..(h + 12) * 64].to_vec()).collect::<Vec<_>>(), 1e-3);
            near("  state", &s.1.to_vec().unwrap()[(keep - 1) * ss..keep * ss], &rs[h * 64 * 128..(h + 12) * 64 * 128], 1e-5);
        }
        from = keep as i32 - 1;
    }
    // the same recurrence over a chunk, from where the windows left it
    let n = 256usize;
    let rows: Vec<_> = (0..n).map(|_| (g.b(ch, 1.5), g.b(NH * 64, 2.0), g.b(NH, 2.0), g.b(NH * 3, 2.0))).collect();
    let want: Vec<Vec<f32>> = rows.iter().map(|(u, z, al, be)| r::gdp_core(&c, u.clone(), z, al, be, &mut rc, &mut rs)).collect();
    for (i, h) in [0usize, 12].into_iter().enumerate() {
        let ld = ch / 2 + 12 * (64 + 1 + 3);
        let mut u = dev(&rows.iter().flat_map(|x| [cut_u(&x.0, h, 1), cut(&x.1, h, 1, 64), x.2[h..h + 12].to_vec(), cut(&x.3, h, 3, 1)].concat()).collect::<Vec<f32>>());
        let (w, s, mut o, mut aux, step) = (&half[i], &mut st[i], zeros(n * 12 * 64), zeros(n * 12 * 12), dev(&[0i32, 0, from]));
        synchronize().unwrap();
        let q = std::time::Instant::now();
        unsafe {
            let p = u.as_mut_ptr();
            let (z, al) = (p.add(ch / 2), p.add(ch / 2 + 12 * 64));
            k::gdp_chunk(p, ld as i32, w.0.as_ptr(), s.0.as_mut_ptr(), al, al.add(12), w.1.as_ptr(), w.2.as_ptr(), s.1.as_mut_ptr(), step.as_ptr(), z, w.3.as_ptr(), aux.as_mut_ptr(), o.as_mut_ptr(), 12, n as i32, 1e-5).unwrap();
        }
        synchronize().unwrap();
        println!("chunk of {n}: {:.2} us a row", q.elapsed().as_secs_f64() * 1e6 / n as f64);
        near(&format!("gdp chunk heads {h}.."), &o.to_vec().unwrap(), &want.iter().flat_map(|o| o[h * 64..(h + 12) * 64].to_vec()).collect::<Vec<_>>(), 1e-3);
        near("  state", &s.1.to_vec().unwrap()[..ss], &rs[h * 64 * 128..(h + 12) * 64 * 128], 1e-5);
    }
}

#[test]
fn sparse_attention() {
    let Some(mut g) = start(4) else { return };
    for (n, t) in [(5usize, 1usize), (300, 2), (2100, 3), (9000, 4), (40000, 1), (6003, 13), (20001, 32)] {
        let (keys, vals, ik) = (g.b(n * 256, 1.0), g.b(n * 256, 1.0), g.b(n * 128, 1.0));
        let (q, iq, iw) = (g.b(t * 4096, 1.0), g.b(t * 512, 1.0), g.b(t * 4, 1.0));
        let (pos, stride) = (n - t, n.max(2048));
        let dp = dev(&[pos as i32]);
        let (dk, dv, di) = (dev(&u16s(&keys)), dev(&u16s(&vals)), dev(&u16s(&ik)));
        let (mut score, mut sel) = (zeros(t * stride), dev(&vec![-1i32; t * 2048]));
        let sparse = n > 2048;
        if sparse {
            unsafe { k::select(dev(&iq).as_ptr(), dev(&iw).as_ptr(), di.as_ptr(), score.as_mut_ptr(), stride as i32, sel.as_mut_ptr(), dp.as_ptr(), n as i32, t as i32, 2048).unwrap() };
            synchronize().unwrap();
        }
        let got = sel.to_vec().unwrap();
        if sparse && k::has_tc() {
            let (mut score, mut sel, mut tmp) = (zeros(t * (stride + 3)), dev(&vec![-1i32; t * 2048]), dev(&vec![0u32; k::select_words(t)]));
            unsafe { k::select_tc(dev(&iq).as_ptr(), dev(&iw).as_ptr(), di.as_ptr(), score.as_mut_ptr(), sel.as_mut_ptr(), dp.as_ptr(), n as i32, t as i32, 2048, tmp.as_mut_ptr()).unwrap() };
            synchronize().unwrap();
            for (r, (a, b)) in got.chunks(2048).zip(sel.to_vec().unwrap().chunks(2048)).enumerate() {
                assert!(b.windows(2).all(|w| w[0] < w[1]) && b[0] >= 0 && b[2047] <= (pos + r) as i32, "row {r}: positions ascend, none after its own");
                let b: std::collections::BTreeSet<_> = b.iter().collect();
                let missing = a.iter().filter(|p| !b.contains(p)).count();
                println!("tensor cores, select {n} row {r}: {missing} of 2048 differ");
                assert!(missing <= 1);
            }
        }
        let (dq, mut a, mut part, mut o) = (dev(&q), zeros(t * 16 * stride), zeros(t * 16 * 8 * 258), zeros(t * 4096));
        unsafe {
            k::attn(dq.as_ptr(), dk.as_ptr(), dv.as_ptr(), if sparse { sel.as_ptr() } else { null() }, a.as_mut_ptr(), stride as i32, part.as_mut_ptr(), 8, o.as_mut_ptr(), 16, dp.as_ptr(), n as i32, t as i32, 2048).unwrap()
        };
        let mut want = vec![];
        for i in 0..t {
            let m = pos + i + 1;
            let seen = if sparse { r::select(&iq[i * 512..][..512], &iw[i * 4..][..4], &ik[..m * 128]) } else { (0..m).collect() };
            if sparse {
                let ours: std::collections::BTreeSet<usize> = got[i * 2048..][..2048].iter().map(|&v| v as usize).collect();
                assert!(got[i * 2048..][..2048].windows(2).all(|w| w[0] < w[1]), "positions ascend");
                let missing = seen.iter().filter(|p| !ours.contains(p)).count();
                println!("select {n} row {i}: {missing} of 2048 differ");
                assert!(missing <= 1, "a different choice only where two scores round differently");
            }
            want.extend(r::attend(&q[i * 4096..][..4096], &keys[..m * 256], &vals[..m * 256], &seen));
        }
        near(&format!("attention over {n}, {t} rows"), &o.to_vec().unwrap(), &want, 2e-3);
    }
}

#[test]
fn experts_split_over_two_cards() {
    let Some(mut g) = start(5) else { return };
    experts(&mut g, 2);
    // every expert has five or six jobs, more than the kernel reads at once
    experts(&mut g, 12);
}
fn experts(g: &mut Rng, t: usize) {
    let (logits, bias) = (g.v(t * 512, 4.0), g.v(512, 0.1));
    let (mut ids, mut w) = (dev(&vec![0i32; t * 10]), zeros(t * 10));
    unsafe { k::route(dev(&logits).as_ptr(), dev(&bias).as_ptr(), ids.as_mut_ptr(), w.as_mut_ptr(), t as i32).unwrap() };
    synchronize().unwrap();
    let want: Vec<(usize, f32)> = logits.chunks(512).flat_map(|l| r::route(l, &bias)).collect();
    assert_eq!(ids.to_vec().unwrap(), want.iter().map(|p| p.0 as i32).collect::<Vec<_>>());
    near("router weights", &w.to_vec().unwrap(), &want.iter().map(|p| p.1).collect::<Vec<_>>(), 1e-6);

    let n = 10 * t;
    let own = if t == 2 { n } else { 23 };
    let mut mx = || -> Vec<u8> { (0..4096 * 768 / 32).flat_map(|_| { let mut b = [0u8; 17]; b.iter_mut().for_each(|b| *b = g.u() as u8); b[0] = 120 + b[0] % 5; b }).collect() };
    let ex: Vec<(Vec<u8>, Vec<u8>)> = (0..own).map(|_| (mx(), mx())).collect();
    let x = g.b(t * 768, 1.0);
    let sb = k::slot_bytes(2048);
    let slot: Vec<i32> = (0..n).map(|j| if j % own == 13 { -1 } else { (j % own * 7 % own) as i32 }).collect(); // expert 13: not on the card
    // experts 5 and 16: only W1
    let first = |j: usize| j % own == 5 || j % own == 16;
    let both: Vec<i32> = slot.iter().enumerate().map(|(j, &s)| if s < 0 { -1 } else { k::both(2 * s, if first(j) { -1 } else { 2 * s + 1 }) }).collect();
    let mut inner = wm_cuda::PinnedHost::<u32>::new(n * k::RECORDS * k::RECORD).unwrap();
    inner.as_mut_slice().fill(u32::MAX);
    let mut sum = vec![0f32; t * 768];
    for half in 0..2 {
        let mut pool = vec![0u8; own * sb];
        (0..own).filter(|&j| slot[j] >= 0).for_each(|j| k::pack_expert(&ex[j].0, &ex[j].1, half * 2048, 2048, &mut pool[slot[j] as usize * sb..][..sb]));
        let (mut a, mut part, mut y) = (zeros(n * 2048), zeros(n * 8 * 768), zeros(t * 768));
        let (pool, both, x, step) = (dev(&pool), dev(&[&both[..], &k::groups(&both)].concat()), dev(&x), dev(&[0i32, 41 + half as i32]));
        let host = inner.as_mut_slice().as_mut_ptr();
        unsafe { k::experts(pool.as_ptr(), both.as_ptr(), w.as_ptr(), x.as_ptr(), a.as_mut_ptr(), part.as_mut_ptr(), y.as_mut_ptr(), 2048, t as i32, step.as_ptr(), host, half as i32, 7).unwrap() };
        synchronize().unwrap();
        let a = a.to_vec().unwrap();
        for j in 0..n {
            let at = (j * 2 + half) * 64;
            if first(j) {
                let mut got = vec![0f32; 2048];
                (0..64).for_each(|b| unsafe { k::inner(host.add((at + b) * k::RECORD), k::tag(41 + half as i32, 7), &mut got[b * 32..]).unwrap() });
                assert_eq!(&got, &a[j * 2048..][..2048], "inner values of job {j}");
            } else {
                assert!(inner.as_slice()[at * k::RECORD..][..64 * k::RECORD].iter().all(|&v| v == u32::MAX), "job {j}");
            }
        }
        sum.iter_mut().zip(y.to_vec().unwrap()).for_each(|(s, y)| *s += y);
    }
    let mut want_y = vec![0f32; t * 768];
    for j in (0..n).filter(|&j| both[j] >= 0) {
        let row = j / 10;
        let e = r::expert(&ex[j % own].0, &ex[j % own].1, &x[row * 768..][..768]);
        want_y[row * 768..][..768].iter_mut().zip(e).for_each(|(y, e)| *y += e * want[j].1);
    }
    near("experts, both halves", &sum, &want_y, 1e-3);
}

/// 8 bits a weight: the packing loses what int8 must lose, and window kernel and unpacked matrix both compute with exactly the weights it kept.
#[test]
fn output_layer_in_two_passes() {
    let Some(mut g) = start(17) else { return };
    if !k::has_tc() {
        return;
    }
    const K: usize = 3072;
    for (rows, some, t) in [(8192usize, 8192usize, 3usize), (4000, 4000, 4), (4096, 1000, 1), (2048, 2048, 9), (3000, 3000, 6)] {
        let w: Vec<f32> = (0..rows).flat_map(|_| { let a = 0.02 * g.f(2.0).exp2(); g.b(K, a) }).collect();
        // row 0 points at one row of the matrix, the others at nothing: many come near the largest
        let mut x: Vec<f32> = (0..t).flat_map(|_| (0..K / 32).flat_map(|_| { let b = g.f(3.0).exp2(); g.b(32, b) }).collect::<Vec<_>>()).collect();
        x[..K].iter_mut().zip(&w[77 * K..]).for_each(|(x, w)| *x = r::bf(*x + 20.0 * w));
        x[32..64].fill(0.0);
        let (a, sc, base) = k::pack8(&u16s(&w), K);
        let kept = k::unpack8(&a, &sc, base, rows, K);
        let h = k::Head::planes(&u16s(&w)).unwrap();
        let (dx, mut most, mut tmp) = (dev(&x), dev(&vec![0i32; k::MOST]), dev(&vec![0u32; k::wide_words(t)]));
        for top_k in [1usize, 0, 20, 128] {
            let all = top_k == 0;
            let (mut y, mut wide) = (zeros(t * some), zeros(t * some));
            unsafe { h.run(dx.as_ptr(), y.as_mut_ptr(), wide.as_mut_ptr(), most.as_mut_ptr(), some, t as i32, top_k, tmp.as_mut_ptr()).unwrap() };
            let kk = top_k.max(1);
            let mut n = wm_cuda::PinnedHost::<f32>::new(t * kk).unwrap();
            let mut at = wm_cuda::PinnedHost::<i32>::new(t * kk).unwrap();
            let (mut flag, mut ws) = (dev(&vec![0i32; t]), dev(&vec![0i32; wm_cuda::topk_ws_len(t)]));
            unsafe { k::topk(y.as_ptr(), some, kk, t, n.as_mut_slice().as_mut_ptr(), at.as_mut_slice().as_mut_ptr(), flag.as_mut_ptr(), ws.as_mut_ptr()).unwrap() };
            wm_cuda::stream_synchronize().unwrap();
            let (y, wide) = (y.to_vec().unwrap(), wide.to_vec().unwrap());
            for i in 0..t {
                let want: Vec<f32> = kept.chunks_exact(K).take(some).map(|w| w.iter().zip(&x[i * K..]).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() as f32).collect();
                let (y, wide) = (&y[i * some..][..some], &wide[i * some..][..some]);
                let top = |v: &[f32]| (0..some).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap();
                let (size, best) = (want.iter().fold(0f32, |m, v| m.max(v.abs())), top(&want));
                assert_eq!(top(y), best, "{rows} rows, row {i}: the largest");
                assert!((y[best] - want[best]).abs() < 3e-5 * size, "row {i}: {} for {}", y[best], want[best]);
                let far = (0..some).filter(|&r| (y[r] - want[r]).abs() > 3e-5 * size).count();
                println!("{rows} rows, top {top_k}, row {i}: {far} of {some} not exact");
                // the list against the exact sums: each place as large as it should be, each token's logit its own
                let mut order: Vec<usize> = (0..some).collect();
                order.sort_by(|&a, &b| want[b].total_cmp(&want[a]));
                for j in 0..kk {
                    let (v, a) = (n.as_slice()[i * kk + j], at.as_slice()[i * kk + j] as usize);
                    assert!((v - want[a]).abs() < 3e-5 * size && (v - want[order[j]]).abs() < 6e-5 * size, "row {i}, place {j}: token {a} with {v}, exact {}, wanted {}", want[a], want[order[j]]);
                }
                assert!(if all { far == 0 } else { i > 0 || top_k > 1 || far > some / 2 });
                assert!((0..some).all(|r| (y[r] - want[r]).abs() <= wide[r]), "outside the bound");
            }
        }
    }
}
#[test]
fn eight_bits() {
    let Some(mut g) = start(16) else { return };
    if !k::has_tc() {
        return;
    }
    for (rows, kk, t) in [(24usize, 3072usize, 1usize), (9264, 3072, 3), (3072, 768, 13), (3072, 2048, 2), (3000, 6144, 4), (512, 3072, 7)] {
        let w: Vec<f32> = (0..rows).flat_map(|_| { let a = 0.02 * g.f(6.0).exp2(); g.b(kk, a) }).collect();
        // rows of very different size, and every other one with groups of very different size and a zero one
        let mut x: Vec<f32> = (0..t).flat_map(|i| { let a = g.f(9.0).exp2(); (0..kk / 32).flat_map(|_| { let b = if i % 2 == 0 { g.f(5.0).exp2() } else { 1.0 }; g.b(32, a * b) }).collect::<Vec<_>>() }).collect();
        x[..32].fill(0.0);
        let (a, sc, base) = k::pack8(&u16s(&w), kk);
        let kept = k::unpack8(&a, &sc, base, rows, kk);
        near(&format!("{rows} x {kk}: weights kept in 8 bits"), &kept, &w, 5e-3);
        let m = k::Mat::new8(&u16s(&w), kk).unwrap();
        let (dx, mut y, mut dn, mut xh, mut ex, mut z) = (dev(&x), zeros(t * rows), dev(&vec![0u32; m.dense_words()]), dev(&vec![0u32; t.next_multiple_of(8) * kk / 2]), dev(&vec![0i32; t.next_multiple_of(8)]), zeros(t * rows));
        unsafe {
            k::matvec(&m, dx.as_ptr(), y.as_mut_ptr(), rows, t as i32, false).unwrap();
            // the kernel for many rows: the same bits
            let (mut v, mut tmp) = (zeros(t * rows), dev(&vec![0u32; k::wide_words(t)]));
            k::matvec_wide(&m, dx.as_ptr(), v.as_mut_ptr(), rows, t as i32, false, tmp.as_mut_ptr()).unwrap();
            assert!(v.to_vec().unwrap() == y.to_vec().unwrap(), "{rows} x {kk}, {t} rows at once");
            let d = m.unpack(dn.as_mut_ptr()).unwrap();
            k::mm(d, dx.as_ptr(), kk, xh.as_mut_ptr(), ex.as_mut_ptr(), z.as_mut_ptr(), rows, t, false).unwrap();
        }
        let (y, z) = (y.to_vec().unwrap(), z.to_vec().unwrap());
        for i in 0..t {
            let want: Vec<f32> = kept.chunks_exact(kk).map(|w| w.iter().zip(&x[i * kk..]).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() as f32).collect();
            near(&format!("  window, row {i}"), &y[i * rows..][..rows], &want, 2e-5);
            near(&format!("  chunk, row {i}"), &z[i * rows..][..rows], &want, 1e-5);
        }
        // the first rows only, as the drafter reads the head
        if rows > 100 {
            let mut p = zeros(70);
            unsafe { k::matvec(&m, dx.as_ptr(), p.as_mut_ptr(), 70, 1, false).unwrap() };
            assert_eq!(p.to_vec().unwrap(), y[..70], "part of the rows");
        }
    }
}

#[test]
fn chunk_products() {
    let Some(mut g) = start(6) else { return };
    if !k::has_tc() {
        return;
    }
    for (rows, kk, t) in [(24usize, 3072usize, 1usize), (9264, 3072, 256), (3072, 768, 130), (3072, 6144, 77), (512, 3072, 1024)] {
        // rows of weights and of activations of very different size
        let w: Vec<f32> = (0..rows).flat_map(|_| { let a = 0.02 * g.f(6.0).exp2(); g.b(kk, a) }).collect();
        let x: Vec<f32> = (0..t).flat_map(|_| { let a = g.f(9.0).exp2(); g.b(kk, a) }).collect();
        let m = k::Mat::new(&u16s(&w), kk).unwrap();
        let (dx, mut y, mut dn, mut xh, mut ex) = (dev(&x), zeros(t * rows), dev(&vec![0u32; m.dense_words()]), dev(&vec![0u32; t.next_multiple_of(8) * kk / 2]), dev(&vec![0i32; t.next_multiple_of(8)]));
        unsafe {
            let d = m.unpack(dn.as_mut_ptr()).unwrap();
            for _ in 0..3 { k::mm(d, dx.as_ptr(), kk, xh.as_mut_ptr(), ex.as_mut_ptr(), y.as_mut_ptr(), rows, t, false).unwrap() }
            synchronize().unwrap();
            let q = std::time::Instant::now();
            for _ in 0..10 { k::mm(d, dx.as_ptr(), kk, xh.as_mut_ptr(), ex.as_mut_ptr(), y.as_mut_ptr(), rows, t, false).unwrap() }
            synchronize().unwrap();
            let s = q.elapsed().as_secs_f64() / 10.0;
            println!("{rows} x {kk}, {t} rows: {:.0} us, {:.1} T products/s", s * 1e6, (rows * kk * t) as f64 / s / 1e12);
        }
        let got = y.to_vec().unwrap();
        // some of the rows against the plain sum
        for i in [0, t / 2, t - 1] {
            let want: Vec<f32> = w.chunks_exact(kk).map(|w| w.iter().zip(&x[i * kk..]).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() as f32).collect();
            // the tensor cores keep fewer bits of a sum than f32 does; a systematic error would show in the mean
            let (part, v) = (&got[i * rows..][..rows], &mut zeros(rows));
            unsafe { k::matvec(&m, dev(&x[i * kk..][..kk]).as_ptr(), v.as_mut_ptr(), rows, 1, false).unwrap() };
            let v = v.to_vec().unwrap();
            let bias = |y: &[f32]| y.iter().zip(&want).map(|(y, w)| ((y - w) * w.signum()) as f64).sum::<f64>() / want.iter().map(|w| w.abs() as f64).sum::<f64>();
            println!("  towards zero by {:.1e}, the f32 kernel by {:.1e}", -bias(part), -bias(&v));
            near(&format!("f32 kernel, row {i}"), &v, &want, 1e-6);
            near(&format!("mm row {i}"), part, &want, 1e-5);
        }
    }
}

#[test]
fn chunk_experts() {
    let Some(mut g) = start(7) else { return };
    if !k::has_tc() {
        return;
    }
    let (n, t, ff) = (24usize, 40usize, 2048usize);
    let mut mx = || -> Vec<u8> { (0..4096 * 768 / 32).flat_map(|_| { let mut b = [0u8; 17]; b.iter_mut().for_each(|b| *b = g.u() as u8); b[0] = 118 + b[0] % 7; b }).collect() };
    let ex: Vec<(Vec<u8>, Vec<u8>)> = (0..n).map(|_| (mx(), mx())).collect();
    let x: Vec<f32> = (0..t).flat_map(|_| { let a = g.f(3.0).exp2(); g.b(768, a) }).collect();
    let w = g.v(t * 10, 0.5);
    // row t takes experts t .. t + 9; expert 0 is everybody's first
    let ids: Vec<usize> = (0..t * 10).map(|u| if u % 10 == 0 { 0 } else { 1 + (u / 10 + u % 10) % (n - 1) }).collect();
    let (mut uses, mut items) = (vec![], vec![]);
    for e in 0..n {
        let u: Vec<i32> = (0..t * 10).filter(|&u| ids[u] == e).map(|u| u as i32).collect();
        for u in u.chunks(32) {
            items.push(k::Item { up: 2 * e as i32, down: 2 * e as i32 + 1, first: uses.len() as i32, n: u.len() as i32 });
            uses.extend(u);
        }
    }
    let mut sum = vec![0f32; t * 768];
    for half in 0..2 {
        let mut pool = vec![0u8; n * k::slot_bytes(ff)];
        pool.chunks_exact_mut(k::slot_bytes(ff)).zip(&ex).for_each(|(p, e)| k::pack_expert(&e.0, &e.1, half * ff, ff, p));
        let (dp, dx, du, di, dw) = (dev(&pool), dev(&x), dev(&uses), dev(&items), dev(&w));
        let (mut lh, mut e, mut a, mut out, mut y) = (dev(&vec![0u32; t * 384]), dev(&vec![0i32; t]), dev(&vec![0u32; t * 10 * ff / 2]), zeros(t * 10 * 768), zeros(t * 768));
        let ni = items.len() as i32;
        unsafe {
            k::lat(dx.as_ptr(), lh.as_mut_ptr(), e.as_mut_ptr(), t as i32).unwrap();
            for _ in 0..2 { k::chunk_experts(dp.as_ptr(), di.as_ptr(), du.as_ptr(), 0, lh.as_ptr(), e.as_ptr(), a.as_mut_ptr(), out.as_mut_ptr(), ff as i32, ni).unwrap() }
            synchronize().unwrap();
            let q = std::time::Instant::now();
            for _ in 0..10 { k::chunk_experts(dp.as_ptr(), di.as_ptr(), du.as_ptr(), 0, lh.as_ptr(), e.as_ptr(), a.as_mut_ptr(), out.as_mut_ptr(), ff as i32, ni).unwrap() }
            synchronize().unwrap();
            println!("{} uses in {ni} items: {:.1} us an item", uses.len(), q.elapsed().as_secs_f64() * 1e5 / ni as f64);
            k::mix(out.as_ptr(), dw.as_ptr(), y.as_mut_ptr(), t as i32).unwrap();
            synchronize().unwrap();
        }
        sum.iter_mut().zip(y.to_vec().unwrap()).for_each(|(s, y)| *s += y);
    }
    let mut want = vec![0f32; t * 768];
    for (u, &e) in ids.iter().enumerate() {
        let row = u / 10;
        let v = r::expert(&ex[e].0, &ex[e].1, &x[row * 768..][..768]);
        want[row * 768..][..768].iter_mut().zip(v).for_each(|(y, v)| *y += v * w[u]);
    }
    near("experts of a chunk, both halves", &sum, &want, 1e-3);
}
