//! L0: every NemoChonk kernel against `wm_ref::nemo`, on random data in the model's ranges. `WM_GPU_TESTS=1 WM_GPU=n`.
use std::ptr::{null, null_mut};
use wm_cuda::{copy_h2d_on, gpu_tests_enabled, nemo as k, set_device, set_front, set_side, stream_new, stream_synchronize, synchronize, DeviceBuffer, Event, PinnedHost};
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
/// The inputs of 8-bit products a kernel packed itself (`got`) against its plain rows `x`, packed afterwards.
fn packed(what: &str, got: &DeviceBuffer<u32>, x: &[f32], kk: usize) {
    if !k::chunks() {
        return;
    }
    let t = x.len() / kk;
    let mut p = dev(&vec![0u32; k::wide_words(t)]);
    unsafe { k::inputs(dev(x).as_ptr(), p.as_mut_ptr(), kk, t as i32).unwrap() };
    synchronize().unwrap();
    let (got, want, sums) = (got.to_vec().unwrap(), p.to_vec().unwrap(), t.next_multiple_of(8) * kk / 2);
    for r in 0..t {
        for g in 0..kk / 32 {
            let at = r / 8 * (kk / 32) + g;
            let words = (at * 8 + r % 8) * 16;
            assert_eq!(got[words..words + 16], want[words..words + 16], "{what}: packed row {r}, group {g}");
            let f = sums + (at * 4 + r % 8 / 2) * 4 + r % 2;
            let [a, b] = [&got, &want].map(|v| (f32::from_bits(v[f]), f32::from_bits(v[f + 2])));
            // the sum of 32 values below 2^15 in another order
            assert!(a.0 == b.0 && (a.1 - b.1).abs() <= 1152.0 * 32768.0 * 2e-6, "{what}: row {r}, group {g}: {a:?}, not {b:?}");
        }
    }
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
    let mut p = dev(&vec![0u32; k::wide_words(9)]);
    unsafe { k::read(dh.as_ptr(), dw.as_ptr(), dn.as_ptr(), y.as_mut_ptr(), p.as_mut_ptr(), t as i32, 1e-5).unwrap() };
    packed("read", &p, &y.to_vec().unwrap(), D);
    let want: Vec<f32> = h.chunks(3 * D).flat_map(|h| r::read(h, &w, &norm)).collect();
    near("read", &y.to_vec().unwrap(), &want, ROUNDED);

    let (u, v, keep, wr) = (g.b(t * D, 1.0), g.b(t * D, 1.0), g.v(3, 1.0), g.v(3, 1.0));
    let mut dh = dev(&h);
    unsafe { k::write(dh.as_mut_ptr(), dev(&u).as_ptr(), dev(&v).as_ptr(), dev(&keep).as_ptr(), dev(&wr).as_ptr(), t as i32, 0).unwrap() };
    synchronize().unwrap();
    let want: Vec<f32> = (0..t * 3 * D).map(|i| { let (row, s, c) = (i / (3 * D), i / D % 3, i % D); h[i].mul_add(keep[s], wr[s] * (u[row * D + c] + v[row * D + c])) }).collect();
    assert_eq!(dh.to_vec().unwrap(), want, "write is exact");

    let (x, b) = (g.b(t * 768, 3.0), g.b(768, 0.5));
    let (dx, dw, db, mut y) = (dev(&x), dev(&norm[..768]), dev(&b), zeros(t * 768));
    unsafe { k::rms(dx.as_ptr(), dw.as_ptr(), y.as_mut_ptr(), p.as_mut_ptr(), 768, t as i32, 1e-5).unwrap() };
    packed("rms", &p, &y.to_vec().unwrap(), 768);
    near("rms", &y.to_vec().unwrap(), &x.chunks(768).flat_map(|x| r::rms_norm(x, &norm[..768], 1e-5)).collect::<Vec<_>>(), ROUNDED);
    unsafe { k::layer_norm(dx.as_ptr(), 768, dw.as_ptr(), db.as_ptr(), y.as_mut_ptr(), p.as_mut_ptr(), 768, t as i32, 1e-6).unwrap() };
    packed("layer norm", &p, &y.to_vec().unwrap(), 768);
    near("layer norm", &y.to_vec().unwrap(), &x.chunks(768).flat_map(|x| r::layer_norm(x, &norm[..768], &b)).collect::<Vec<_>>(), ROUNDED);
    let x = g.b(5000, 40.0);
    let mut dx = dev(&x);
    unsafe { k::relu2(dx.as_mut_ptr(), null_mut(), 5000, 1).unwrap() };
    near("relu2", &dx.to_vec().unwrap(), &x.iter().map(|&v| r::relu2(v, false)).collect::<Vec<_>>(), ROUNDED);
    let x = g.b(9 * 512, 40.0);
    let (mut a, mut b) = (dev(&x), dev(&x));
    unsafe { k::relu2(a.as_mut_ptr(), null_mut(), 512, 9).unwrap() };
    unsafe { k::relu2(b.as_mut_ptr(), p.as_mut_ptr(), 512, 9).unwrap() };
    packed("relu2", &p, &a.to_vec().unwrap(), 512);
}

#[test]
fn matvec() {
    let Some(mut g) = start(2) else { return };
    for (rows, kk, t) in [(24, 3072, 1), (1536, 3072, 3), (3072, 1536, 4), (3000, 768, 7), (4, 3072, 1), (1000, 4096, 5), (500, 6144, 3), (500, 6144, 4)] {
        let (w, x) = (g.b(rows * kk, 0.1), g.b(t * kk, 2.0));
        let bytes: Vec<u8> = u16s(&w).iter().flat_map(|v| v.to_le_bytes()).collect();
        let (dw, dx, mut y) = (k::Mat::new(&u16s(&w), kk).unwrap(), dev(&x), zeros(rows * t));
        unsafe { k::matvec(&dw, dx.as_ptr(), y.as_mut_ptr(), rows, t as i32, false, null_mut()).unwrap() };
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
    let mut st: Vec<_> = (0..2).map(|_| (zeros(16 * cs), zeros(16 * ss))).collect();
    // windows of `t` rows of which `keep` count: the next one starts from the bank of the last row kept
    let mut from = 0;
    for (t, keep) in [(4usize, 4usize), (4, 2), (1, 1), (3, 3), (16, 11), (6, 5), (9, 9), (4, 3)] {
        let rows: Vec<_> = (0..t).map(|_| (g.b(ch, 1.5), g.b(NH * 64, 2.0), g.b(NH, 2.0), g.b(NH * 3, 2.0))).collect();
        let want: Vec<Vec<f32>> = rows[..keep].iter().map(|(u, z, al, be)| r::gdp_core(&c, u.clone(), z, al, be, &mut rc, &mut rs)).collect();
        for (i, h) in [0usize, 12].into_iter().enumerate() {
            let ld = ch / 2 + 12 * (64 + 1 + 3);
            let mut u = dev(&rows.iter().flat_map(|x| [cut_u(&x.0, h, 1), cut(&x.1, h, 1, 64), x.2[h..h + 12].to_vec(), cut(&x.3, h, 3, 1)].concat()).collect::<Vec<f32>>());
            let (w, s, mut o, step) = (&half[i], &mut st[i], zeros(t * 12 * 64), dev(&[0i32, 0, from]));
            let (mut u2, mut s2, mut pk) = (dev(&u.to_vec().unwrap()), (dev(&s.0.to_vec().unwrap()), dev(&s.1.to_vec().unwrap())), dev(&vec![0u32; k::wide_words(t)]));
            unsafe {
                let p = u.as_mut_ptr();
                let (z, al) = (p.add(ch / 2), p.add(ch / 2 + 12 * 64));
                k::gdp(p, ld as i32, w.0.as_ptr(), s.0.as_mut_ptr(), al, al.add(12), w.1.as_ptr(), w.2.as_ptr(), s.1.as_mut_ptr(), step.as_ptr(), z, w.3.as_ptr(), o.as_mut_ptr(), null_mut(), 12, 0, t as i32, 1e-5).unwrap();
                let p = u2.as_mut_ptr();
                let (z, al) = (p.add(ch / 2), p.add(ch / 2 + 12 * 64));
                k::gdp(p, ld as i32, w.0.as_ptr(), s2.0.as_mut_ptr(), al, al.add(12), w.1.as_ptr(), w.2.as_ptr(), s2.1.as_mut_ptr(), step.as_ptr(), z, w.3.as_ptr(), zeros(t * 12 * 64).as_mut_ptr(), pk.as_mut_ptr(), 12, 0, t as i32, 1e-5).unwrap();
            }
            synchronize().unwrap();
            packed("recurrence", &pk, &o.to_vec().unwrap(), 12 * 64);
            near(&format!("gdp {t} rows, keep {keep}, heads {h}.."), &o.to_vec().unwrap()[..keep * 12 * 64], &want.iter().flat_map(|o| o[h * 64..(h + 12) * 64].to_vec()).collect::<Vec<_>>(), 1e-3);
            near("  state", &s.1.to_vec().unwrap()[(keep - 1) * ss..keep * ss], &rs[h * 64 * 128..(h + 12) * 64 * 128], 1e-5);
        }
        from = keep as i32 - 1;
    }
    // the same recurrence over chunks, from where the windows left it: token by token, and on the tensor cores
    let mut from = from;
    for n in [256usize, 77, 5, 200] {
        let rows: Vec<_> = (0..n).map(|_| (g.b(ch, 1.5), g.b(NH * 64, 2.0), g.b(NH, 2.0), g.b(NH * 3, 2.0))).collect();
        let want: Vec<Vec<f32>> = rows.iter().map(|(u, z, al, be)| r::gdp_core(&c, u.clone(), z, al, be, &mut rc, &mut rs)).collect();
        for (i, h) in [0usize, 12].into_iter().enumerate() {
            let ld = ch / 2 + 12 * (64 + 1 + 3);
            let mut flat = rows.iter().flat_map(|x| [cut_u(&x.0, h, 1), cut(&x.1, h, 1, 64), x.2[h..h + 12].to_vec(), cut(&x.3, h, 3, 1)].concat()).collect::<Vec<f32>>();
            // rows after the last must not matter
            flat.resize(n.next_multiple_of(8) * ld, f32::NAN);
            let (w, step) = (&half[i], dev(&[0i32, 0, from]));
            let before = (st[i].0.to_vec().unwrap(), st[i].1.to_vec().unwrap());
            for tc in [false, true].into_iter().filter(|&tc| !tc || k::has_tc()) {
                let (mut u, mut s) = (dev(&flat), (dev(&before.0), dev(&before.1)));
                let (mut o, mut aux, mut tmp) = (zeros(n * 12 * 64), zeros(n * 12 * 12), zeros(k::gdp_tmp(n, 12)));
                synchronize().unwrap();
                let q = std::time::Instant::now();
                unsafe {
                    let p = u.as_mut_ptr();
                    let (z, al) = (p.add(ch / 2), p.add(ch / 2 + 12 * 64));
                    if tc {
                        k::gdp_tc(p, ld as i32, w.0.as_ptr(), s.0.as_mut_ptr(), al, al.add(12), w.1.as_ptr(), w.2.as_ptr(), s.1.as_mut_ptr(), step.as_ptr(), z, w.3.as_ptr(), tmp.as_mut_ptr(), o.as_mut_ptr(), 12, n as i32, 1e-5).unwrap();
                    } else {
                        k::gdp_chunk(p, ld as i32, w.0.as_ptr(), s.0.as_mut_ptr(), al, al.add(12), w.1.as_ptr(), w.2.as_ptr(), s.1.as_mut_ptr(), step.as_ptr(), z, w.3.as_ptr(), aux.as_mut_ptr(), o.as_mut_ptr(), 12, n as i32, 1e-5).unwrap();
                    }
                }
                synchronize().unwrap();
                println!("chunk of {n}, tensor cores {tc}: {:.2} us a row", q.elapsed().as_secs_f64() * 1e6 / n as f64);
                near(&format!("gdp chunk of {n}, tensor cores {tc}, heads {h}.."), &o.to_vec().unwrap(), &want.iter().flat_map(|o| o[h * 64..(h + 12) * 64].to_vec()).collect::<Vec<_>>(), 1e-3);
                near("  state", &s.1.to_vec().unwrap()[..ss], &rs[h * 64 * 128..(h + 12) * 64 * 128], 1e-5);
                near("  inputs", &s.0.to_vec().unwrap()[..cs], &(0..3).flat_map(|j| cut_u(&(0..ch).map(|i| rc[3 * i + j]).collect::<Vec<_>>(), h, 1)).collect::<Vec<_>>(), 1e-6);
                st[i] = s;
            }
        }
        from = 0;
    }
}

#[test]
fn sparse_attention() {
    let Some(mut g) = start(4) else { return };
    for (n, t) in [(5usize, 1usize), (300, 2), (2100, 3), (9000, 4), (40000, 1), (6003, 13), (20000, 15), (20001, 32), (118000, 3)] {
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
            unsafe { k::select_tc(dev(&iq).as_ptr(), dev(&iw).as_ptr(), di.as_ptr(), score.as_mut_ptr(), sel.as_mut_ptr(), dp.as_ptr(), n as i32, t as i32, 2048, tmp.as_mut_ptr(), null_mut()).unwrap() };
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
            k::attn(dq.as_ptr(), dk.as_ptr(), dv.as_ptr(), if sparse { sel.as_ptr() } else { null() }, a.as_mut_ptr(), stride as i32, part.as_mut_ptr(), 8, o.as_mut_ptr(), null_mut(), 16, dp.as_ptr(), n as i32, 0, t as i32, 2048).unwrap()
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
        // UR5K-59: 16 runs of positions, as the engine has them
        let (mut part, mut o3) = (zeros(t * 16 * 16 * 258), zeros(t * 4096));
        unsafe {
            k::attn(dq.as_ptr(), dk.as_ptr(), dv.as_ptr(), if sparse { sel.as_ptr() } else { null() }, a.as_mut_ptr(), stride as i32, part.as_mut_ptr(), 16, o3.as_mut_ptr(), null_mut(), 16, dp.as_ptr(), n as i32, 0, t as i32, 2048).unwrap()
        };
        synchronize().unwrap();
        near(&format!("attention over {n}, {t} rows, 16 runs"), &o3.to_vec().unwrap(), &want, 2e-3);
        if k::has_tc() {
            // the same on the tensor cores, 16, 12 and 8 heads
            let fit = |v: &[f32]| (65504.0 / v.iter().fold(0f32, |m, x| m.max(x.abs()))).log2().floor() as i32;
            for nh in [16usize, 12, 8] {
                let q12: Vec<f32> = q.chunks(4096).flat_map(|r| r[..nh * 256].to_vec()).collect();
                let (mut o2, mut part) = (zeros(t * nh * 256), zeros(t * nh * 16 * 258));
                unsafe {
                    k::attn_tc(dev(&q12).as_ptr(), dk.as_ptr(), dv.as_ptr(), if sparse { sel.as_ptr() } else { null() }, part.as_mut_ptr(), 16, o2.as_mut_ptr(), null_mut(), nh as i32, dp.as_ptr(), n as i32, 0, t as i32, 2048, fit(&keys), fit(&vals)).unwrap()
                };
                let old: Vec<f32> = o.to_vec().unwrap().chunks(4096).flat_map(|r| r[..nh * 256].to_vec()).collect();
                let new = o2.to_vec().unwrap();
                let other = old.iter().zip(&new).filter(|(a, b)| a != b).count();
                println!("tensor cores, attention over {n}, {t} rows, {nh} heads: {other} of {} BF16 results differ", new.len());
                near(&format!("tensor cores, attention over {n}, {t} rows, {nh} heads"), &new, &old, 2e-3);
                assert!(other * 200 < new.len().max(400), "only roundings on the edge");
            }
        }
        if t <= 16 {
            let mut p = dev(&vec![0u32; k::wide_words(t)]);
            unsafe {
                k::attn(dq.as_ptr(), dk.as_ptr(), dv.as_ptr(), if sparse { sel.as_ptr() } else { null() }, a.as_mut_ptr(), stride as i32, part.as_mut_ptr(), 8, null_mut(), p.as_mut_ptr(), 16, dp.as_ptr(), n as i32, 0, t as i32, 2048).unwrap()
            };
            packed("attention", &p, &o.to_vec().unwrap(), 4096);
        }
    }
}

// rows of two conversations in one window (NM126): the second part's results land behind the first's. As the second part goes on where the first ends, both have to give the bits of one run
#[test]
fn parts_of_a_window() {
    let Some(mut g) = start(31) else { return };
    const NH: usize = 12;
    let ch = NH * (4 * 128 + 3 * 64);
    let ld = ch + NH * (64 + 1 + 3);
    let (taps, aw, dt, gn) = (dev(&g.b(ch * 4, 0.7)), dev(&g.b(NH, -0.05).iter().map(|x| -x.abs()).collect::<Vec<_>>()), dev(&g.b(NH, 0.5)), dev(&g.b(NH * 64, 1.0)));
    let (q, keys, vals) = (dev(&g.b(8 * 4096, 0.3)), g.b(3000 * 256, 1.0), g.b(3000 * 256, 1.0));
    let (dk, dv) = (dev(&u16s(&keys)), dev(&u16s(&vals)));
    let u = g.b(8 * ld, 1.5);
    let (cb, sb) = (g.b(3 * ch, 1.0), g.b(NH * 64 * 128, 0.1));
    const N: usize = 3072;
    let (iu, x) = (dev(&g.b(8 * 640, 1.0)), dev(&g.b(8 * N, 1.0)));
    let [kw, kb] = [g.b(128, 1.0), g.b(128, 0.2)].map(|v| dev(&v));
    let [qw, qb] = [g.b(N, 1.0), g.b(N, 0.2)].map(|v| dev(&v));
    let iw = dev(&u16s(&g.b(4 * N, 0.1)));
    let fit = |v: &[f32]| (65504.0 / v.iter().fold(0f32, |m, x| m.max(x.abs()))).log2().floor() as i32;
    for t in [2usize, 5, 8] {
        let run = |cut: usize, packed: bool| {
            let parts: Vec<(usize, usize)> = [(0, cut), (cut, t - cut)].into_iter().filter(|p| p.1 > 0).collect();
            let mut out: Vec<Vec<u32>> = vec![];
            let words = || dev(&vec![0u32; k::wide_words(8)]);
            // the recurrence: banks after every row, the first at row 0
            let (mut du, mut bank, mut state) = (dev(&u), zeros(9 * 3 * ch), zeros(9 * NH * 64 * 128));
            bank.copy_from(&[&cb[..], &vec![0.0; 8 * 3 * ch]].concat()).unwrap();
            state.copy_from(&[&sb[..], &vec![0.0; 8 * NH * 64 * 128]].concat()).unwrap();
            let (mut o, mut p) = (zeros(8 * NH * 64), words());
            let mut part = zeros(8 * 16 * 24 * 258);
            let (mut o2, mut p2) = (zeros(8 * 4096), words());
            let (mut ck, mut cv, mut ci) = (dev(&vec![0u16; 200 * 256]), dev(&vec![0u16; 200 * 256]), dev(&vec![0u16; 200 * 128]));
            let (mut y, mut p3, mut hw) = (zeros(8 * N), words(), zeros(8 * 4));
            for &(first, n) in &parts {
                // the second part starts from the bank behind the first's last row
                let step = dev(&[0i32, 0, first.max(1) as i32 - 1]);
                let (at, near) = (dev(&[2500 + first as i32]), dev(&[100 + first as i32]));
                let none = |b: bool| b == packed;
                unsafe {
                    let v = du.as_mut_ptr().add(first * ld);
                    let (z, al) = (v.add(ch), v.add(ch + NH * 64));
                    k::gdp(v, ld as i32, taps.as_ptr(), bank.as_mut_ptr(), al, al.add(NH), aw.as_ptr(), dt.as_ptr(), state.as_mut_ptr(), step.as_ptr(), z, gn.as_ptr(), o.as_mut_ptr(), if none(true) { p.as_mut_ptr() } else { null_mut() }, NH as i32, first as i32, n as i32, 1e-5).unwrap();
                    let v = q.as_ptr().add(first * 4096);
                    let (o2, p2) = (if packed { null_mut() } else { o2.as_mut_ptr() }, if packed { p2.as_mut_ptr() } else { null_mut() });
                    if k::chunks() {
                        k::attn_tc(v, dk.as_ptr(), dv.as_ptr(), null(), part.as_mut_ptr(), 24, o2, p2, 16, at.as_ptr(), 2600, first as i32, n as i32, 2048, fit(&keys), fit(&vals)).unwrap();
                    } else {
                        let mut a = zeros(8 * 16 * 2624);
                        k::attn(v, dk.as_ptr(), dv.as_ptr(), null(), a.as_mut_ptr(), 2624, part.as_mut_ptr(), 8, o2, p2, 16, at.as_ptr(), 2600, first as i32, n as i32, 2048).unwrap();
                        synchronize().unwrap();
                    }
                    k::enter(iu.as_ptr().add(first * 640), 640, ck.as_mut_ptr(), cv.as_mut_ptr(), ci.as_mut_ptr(), kw.as_ptr(), kb.as_ptr(), x.as_ptr().add(first * N), qw.as_ptr(), qb.as_ptr(), iw.as_ptr(),
                             if packed { null_mut() } else { y.as_mut_ptr() }, if packed { p3.as_mut_ptr() } else { null_mut() }, hw.as_mut_ptr().add(4 * first), near.as_ptr(), first as i32, n as i32, 1, 1e-6).unwrap();
                }
                synchronize().unwrap();
            }
            let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
            if !packed {
                out.push(bits(o.to_vec().unwrap()));
            }
            out.extend([p.to_vec().unwrap(), bits(o2.to_vec().unwrap()), p2.to_vec().unwrap(), bits(y.to_vec().unwrap()), p3.to_vec().unwrap(), bits(hw.to_vec().unwrap())]);
            out.push([ck.to_vec().unwrap(), cv.to_vec().unwrap(), ci.to_vec().unwrap()].concat().into_iter().map(u32::from).collect());
            // the state after the last row, wherever the part's banks put it
            let last = parts.last().unwrap().1 - 1;
            out.push(bits(state.to_vec().unwrap()[last * NH * 64 * 128..][..NH * 64 * 128].to_vec()));
            out.push(bits(bank.to_vec().unwrap()[last * 3 * ch..][..3 * ch].to_vec()));
            out
        };
        for packed in [false, true] {
            let whole = run(t, packed);
            assert!(whole.iter().map(|v| v.iter().filter(|x| **x != 0).count()).sum::<usize>() > 100_000, "something was computed");
            for cut in 1..t {
                for (i, (a, b)) in whole.iter().zip(&run(cut, packed)).enumerate() {
                    assert!(a == b, "{t} rows cut at {cut}, packed {packed}: result {i} has other bits");
                }
            }
        }
        println!("{t} rows in two parts: the bits of one run");
    }
}

// what a window's attention needs between its products and the choice of its keys: in one launch the same as from the six kernels it stands for
#[test]
fn rows_enter_the_caches() {
    let Some(mut g) = start(21) else { return };
    const N: usize = 3072;
    for (t, pos, ld) in [(1usize, 0usize, 640usize), (3, 100, 640), (8, 7, 704), (16, 5000, 640)] {
        let (u, x) = (dev(&g.b(t * ld, 1.0)), dev(&g.b(t * N, 1.0)));
        let [kw, kb] = [g.b(128, 1.0), g.b(128, 0.2)].map(|v| dev(&v));
        let [qw, qb] = [g.b(N, 1.0), g.b(N, 0.2)].map(|v| dev(&v));
        let iw = g.b(4 * N, 0.1);
        let iwx = dev(&u16s(&(0..4 * N).map(|i| iw[i % 4 * N + i / 4]).collect::<Vec<_>>()));
        let m = k::Mat::new(&u16s(&iw), N).unwrap();
        let at = dev(&[pos as i32]);
        let room = pos + t + 1;
        let run = |new: bool, choose: bool| {
            let (mut keys, mut vals, mut ik) = (dev(&vec![0u16; room * 256]), dev(&vec![0u16; room * 256]), dev(&vec![0u16; room * 128]));
            let (mut y, mut p, mut hw, mut o) = (zeros(t * N), dev(&vec![0u32; k::wide_words(t)]), zeros(t * 4), zeros(t * N));
            unsafe {
                let (pu, tt, l) = (u.as_ptr(), t as i32, ld as i32);
                if new {
                    k::enter(pu, l, keys.as_mut_ptr(), vals.as_mut_ptr(), ik.as_mut_ptr(), kw.as_ptr(), kb.as_ptr(), x.as_ptr(), qw.as_ptr(), qb.as_ptr(), iwx.as_ptr(), y.as_mut_ptr(), p.as_mut_ptr(), hw.as_mut_ptr(), at.as_ptr(), 0, tt,
                             choose as i32, 1e-6).unwrap();
                } else {
                    k::put(pu, l, keys.as_mut_ptr(), at.as_ptr(), 256, tt).unwrap();
                    k::put(pu.add(256), l, vals.as_mut_ptr(), at.as_ptr(), 256, tt).unwrap();
                    k::layer_norm(pu.add(512), l, kw.as_ptr(), kb.as_ptr(), o.as_mut_ptr(), null_mut(), 128, tt, 1e-6).unwrap();
                    k::put(o.as_ptr(), 128, ik.as_mut_ptr(), at.as_ptr(), 128, tt).unwrap();
                    if choose {
                        k::layer_norm(x.as_ptr(), N as i32, qw.as_ptr(), qb.as_ptr(), y.as_mut_ptr(), p.as_mut_ptr(), N as i32, tt, 1e-6).unwrap();
                        k::matvec(&m, x.as_ptr(), hw.as_mut_ptr(), 4, tt, true, null_mut()).unwrap();
                    }
                }
            }
            synchronize().unwrap();
            ((keys.to_vec().unwrap(), vals.to_vec().unwrap(), ik.to_vec().unwrap()), (y.to_vec().unwrap(), p.to_vec().unwrap()), hw.to_vec().unwrap())
        };
        for choose in [false, true] {
            let (a, b) = (run(false, choose), run(true, choose));
            assert!(a.0 == b.0, "caches, {t} rows at {pos}");
            assert!(a.0.0[pos * 256..][..t * 256].iter().filter(|v| **v != 0).count() > t * 200, "keys were written");
            assert!(a.1 == b.1, "the indexer's inputs, {t} rows at {pos}");
            // sums in another order: the same but for roundings on the edge
            let other = a.2.iter().zip(&b.2).filter(|(a, b)| a != b).count();
            println!("{t} rows at {pos}, choice {choose}: {other} of {} head weights rounded otherwise", t * 4);
            if choose {
                near("head weights", &b.2, &a.2, 4e-3);
            } else {
                assert!(b.2.iter().all(|v| *v == 0.0), "nothing but the caches is written");
            }
        }
    }
}

// a run of a prompt chunk over the union of neighbouring rows' choices; the first rows of a conversation see everything
#[test]
fn attention_of_a_run() {
    let Some(mut g) = start(12) else { return };
    if !k::chunks() {
        return;
    }
    const K: usize = 2048;
    for (pos, t, size) in [(0usize, 21usize, 1.0f32), (2039, 42, 4.0), (9000, 37, 1.0), (33000, 64, 4.0), (100_000, 9, 2.0)] {
        let n = pos + t;
        let (keys, vals, q) = (g.b(n * 256, 1.0), g.b(n * 256, 1.0), g.b(t * 4096, size));
        // what neighbours may choose from; a row always takes itself. Choices that must not be read are nonsense.
        let pool: Vec<usize> = (0..pos).filter(|_| pos <= 3000 || (g.f(1.0).abs() as f64) * (pos as f64) < 3000.0).collect();
        let seen: Vec<Vec<usize>> = (0..t).map(|r| {
            let m = pos + r + 1;
            if m <= K {
                return (0..m).collect();
            }
            let mut s: std::collections::BTreeSet<usize> = [m - 1].into();
            let all: Vec<usize> = pool.iter().copied().chain(pos..m).collect();
            while s.len() < K {
                s.insert(all[(g.f(1.0).abs() * all.len() as f32) as usize % all.len()]);
            }
            s.into_iter().collect()
        }).collect();
        let sel: Vec<i32> = seen.iter().flat_map(|s| if s.len() < K || s[K - 1] == K - 1 { vec![-7; K] } else { s.iter().map(|&p| p as i32).collect() }).collect();
        let want: Vec<f32> = (0..t).flat_map(|r| r::attend(&q[r * 4096..][..4096], &keys[..(pos + r + 1) * 256], &vals[..(pos + r + 1) * 256], &seen[r])[..K].to_vec()).collect();
        let fit = |v: &[f32]| (65504.0 / v.iter().fold(0f32, |m, x| m.max(x.abs()))).log2().floor() as i32;
        let q8: Vec<f32> = q.chunks(4096).flat_map(|r| r[..K].to_vec()).collect();
        let up = t.next_multiple_of(8);
        let (mut list, mut nu, mut o, mut ex) = (dev(&vec![0u32; up * K]), dev(&vec![0i32; up / 4]), dev(&vec![0x7fc0_7fc0u32; up * K / 2]), dev(&vec![99i32; up]));
        let (dq, dk, dv, ds) = (dev(&q8), dev(&u16s(&keys)), dev(&u16s(&vals)), dev(&sel));
        let mut first: Option<(Vec<u32>, Vec<i32>)> = None;
        for _ in 0..4 {
            unsafe { k::attn_run(dq.as_ptr(), dk.as_ptr(), dv.as_ptr(), ds.as_ptr(), list.as_mut_ptr(), nu.as_mut_ptr(), o.as_mut_ptr(), ex.as_mut_ptr(), pos as i32, t as i32, K as i32, fit(&keys), fit(&vals)).unwrap() };
            synchronize().unwrap();
            let r = (o.to_vec().unwrap(), ex.to_vec().unwrap());
            assert!(first.as_ref().is_none_or(|f| *f == r), "the same bits every time: no warp reads what another one is writing");
            first = Some(r);
        }
        let (o, ex) = first.unwrap();
        // the lists: every choice once, with its rows
        let (list, nu) = (list.to_vec().unwrap(), nu.to_vec().unwrap());
        for (b, &c) in nu.iter().enumerate() {
            let mut m = std::collections::BTreeMap::new();
            (0..4).filter(|i| b * 4 + i < t).for_each(|i| seen[b * 4 + i].iter().for_each(|&p| *m.entry(p as u32).or_insert(0u32) |= 1 << i));
            assert_eq!(list[b * 4 * K..][..c as usize], m.into_iter().map(|(p, r)| p | r << 24).collect::<Vec<_>>()[..], "block {b}");
        }
        near(&format!("attention of rows {pos}.. {n}, queries times {size}"), &plain(&o, As::Rows(&ex), K, t), &want, 2e-3);
        assert!(ex[t..].iter().all(|&e| e == 0) && plain(&o, As::Bf, K, up)[t * K..].iter().all(|v| *v == 0.0), "rows behind the last");
        if k::soft() {
            // all heads of a row at once
            let want: Vec<Vec<f32>> = (0..t).map(|r| r::attend(&q[r * 4096..][..4096], &keys[..(pos + r + 1) * 256], &vals[..(pos + r + 1) * 256], &seen[r])).collect();
            let (all, mut o, mut ex) = (dev(&q), dev(&vec![0x7fc0_7fc0u32; up * 2 * K / 2]), dev(&vec![99i32; 2 * up]));
            unsafe { k::attn_rows(all.as_ptr(), dk.as_ptr(), dv.as_ptr(), ds.as_ptr(), o.as_mut_ptr(), ex.as_mut_ptr(), pos as i32, t as i32).unwrap() };
            synchronize().unwrap();
            let (o, ex) = (o.to_vec().unwrap(), ex.to_vec().unwrap());
            for h in 0..2 {
                let (o, ex) = (&o[h * up * K / 2..][..up * K / 2], &ex[h * up..][..up]);
                let want: Vec<f32> = want.iter().flat_map(|w| w[h * K..][..K].to_vec()).collect();
                near(&format!("half {h} of all heads"), &plain(o, As::Rows(ex), K, t), &want, 2e-3);
                assert!(ex[t..].iter().all(|&e| e == 0) && plain(o, As::Bf, K, up)[t * K..].iter().all(|v| *v == 0.0), "rows behind the last");
            }
        }
    }
}

// the choice of the keys from lists: the same as from all scores, also where a bound does not do
#[test]
fn keys_from_lists() {
    let Some(mut g) = start(11) else { return };
    if !k::has_tc() {
        return;
    }
    // and with room for more keys than there are (NM103)
    for (n, t, kind) in [(2049usize, 1usize, 0), (2050, 5, 0), (3000, 2, 0), (4099, 6, 2), (9001, 4, 0), (12288, 3, 0), (20001, 32, 0), (100000, 3, 0), (100000, 3, 1), (100000, 16, 2), (130000, 2, 3), (200000, 1, 0), (199999, 2, 0), (262144, 2, 0), (270000, 2, 0)] {
        // keys that go up and down along the text, as in one; kind 1: scores below zero, 2: many equal ones, 3: all the same
        let room = (n + 4096).next_multiple_of(16384);
        let mut ik = g.b(n * 128, 1.0);
        for (p, r) in ik.chunks_mut(128).enumerate() {
            let f = 1.0 + ((p / 700) % 7) as f32 * 0.25;
            r.iter_mut().for_each(|x| *x = if kind == 3 { 1.0 } else if kind == 2 { (*x > 0.0) as i32 as f32 * f } else { f32::from_bits((*x * f).to_bits() & 0xffff_0000) });
        }
        ik.resize((n + 15) * 128, f32::MAX);
        let iq = if kind >= 2 { (0..t * 512).map(|i| (i % 128 < 5) as i32 as f32).collect() } else { g.b(t * 512, 1.0) };
        let iw: Vec<f32> = g.b(t * 4, 1.0).iter().map(|x| if kind == 1 { -x.abs() } else { x.abs() }).collect();
        let (dq, dw, di, dp) = (dev(&iq), dev(&iw), dev(&u16s(&ik)), dev(&[(n - t) as i32]));
        let mut got = vec![];
        for (listed, bound) in [(false, n), (true, n), (true, room), (false, room)] {
            let (mut score, mut sel) = (zeros(t * (bound + 3)), dev(&vec![-1i32; t * 2048]));
            let (mut tmp, mut more) = (dev(&vec![0u32; k::select_words(t)]), dev(&vec![0u32; k::list_words(t)]));
            unsafe { k::select_tc(dq.as_ptr(), dw.as_ptr(), di.as_ptr(), score.as_mut_ptr(), sel.as_mut_ptr(), dp.as_ptr(), bound as i32, t as i32, 2048, tmp.as_mut_ptr(), if listed { more.as_mut_ptr() } else { null_mut() }).unwrap() };
            synchronize().unwrap();
            if listed {
                let m = more.to_vec().unwrap();
                println!("lists of {n} keys, room for {bound}, {t} rows, kind {kind}: {:?}", &m[t * (2 * 6144 + 2)..][..t.min(8)]);
            }
            got.push(sel.to_vec().unwrap());
        }
        assert!(got.iter().all(|g| *g == got[0]), "{n} keys, {t} rows, kind {kind}");
        // without scores; `most` 1: nearly every row takes the slow way
        for most in [0, 1] {
            if n <= k::PICK_BOUND {
                assert!(picks(&dq, &dw, &di, &dp, n, t, most) == got[0], "pick, {n} keys, {t} rows, kind {kind}, lists of at most {most}");
            }
        }
    }
}
fn picks(q: &DeviceBuffer<f32>, w: &DeviceBuffer<f32>, keys: &DeviceBuffer<u16>, pos: &DeviceBuffer<i32>, n: usize, t: usize, most: i32) -> Vec<i32> {
    let got = [true, false].map(|quick| {
        let words = k::pick_words(n, t, quick);
        // what lies in the working memory before must not matter
        (words < usize::MAX).then(|| {
            let (mut sel, mut tmp) = (dev(&vec![-1i32; t * 2048]), dev(&vec![0x7fc1_2345u32; words]));
            unsafe { k::pick(q.as_ptr(), w.as_ptr(), keys.as_ptr(), sel.as_mut_ptr(), pos.as_ptr(), n as i32, t as i32, most, tmp.as_mut_ptr(), words).unwrap() };
            synchronize().unwrap();
            sel.to_vec().unwrap()
        })
    });
    let [quick, plain] = got;
    let plain = plain.unwrap();
    if let Some(quick) = &quick {
        let other = quick.chunks(2048).zip(plain.chunks(2048)).filter(|(a, b)| a != b).count();
        assert!(other <= t / 100, "{other} of {t} rows choose otherwise in little memory");
    }
    quick.unwrap_or(plain)
}
// the choice for many rows at once: what 32 at a time choose, also where the first ones see no more than 2,048 positions
#[test]
fn keys_of_many_rows() {
    let Some(mut g) = start(12) else { return };
    if !k::chunks() {
        return;
    }
    const DEEP: usize = 150000;
    let ik = g.b((DEEP + 1024) * 128, 1.0);
    let di = dev(&u16s(&ik));
    let mut score = zeros(32 * (DEEP + 1024 + 3));
    for (first, t) in [(0usize, 1024usize), (1500, 1024), (2030, 40), (2047, 1), (2048, 9), (4000, 17), (6100, 256), (12200, 255), (20001, 1000), (65500, 100), (70000, 33), (131000, 100), (DEEP, 70)] {
        let (iq, iw): (Vec<f32>, Vec<f32>) = (g.b(t * 512, 1.0), g.b(t * 4, 1.0).iter().map(|x| x.abs()).collect());
        let (dq, dw, n) = (dev(&iq), dev(&iw), first + t);
        if n <= 2048 {
            continue;
        }
        let got = picks(&dq, &dw, &di, &dev(&[first as i32]), n, t, 0);
        let mut other = 0;
        for a in (0..t).step_by(32) {
            let r = 32.min(t - a);
            let bound = first + a + r;
            if bound > 2048 {
                let (mut sel, mut tmp, mut more) = (dev(&vec![-1i32; r * 2048]), dev(&vec![0u32; k::select_words(r)]), dev(&vec![0u32; k::list_words(r)]));
                let at = dev(&[(first + a) as i32]);
                if k::has_tc() {
                    unsafe { k::select_tc(dq.as_ptr().add(a * 512), dw.as_ptr().add(a * 4), di.as_ptr(), score.as_mut_ptr(), sel.as_mut_ptr(), at.as_ptr(), bound as i32, r as i32, 2048, tmp.as_mut_ptr(), more.as_mut_ptr()).unwrap() };
                } else {
                    unsafe { k::select(dq.as_ptr().add(a * 512), dw.as_ptr().add(a * 4), di.as_ptr(), score.as_mut_ptr(), bound as i32, sel.as_mut_ptr(), at.as_ptr(), bound as i32, r as i32, 2048).unwrap() };
                }
                synchronize().unwrap();
                let want = sel.to_vec().unwrap();
                other += (0..r).filter(|i| first + a + i + 1 > 2048 && want[i * 2048..][..2048] != got[(a + i) * 2048..][..2048]).count();
            }
        }
        let ms = |f: &dyn Fn()| { f(); let q = std::time::Instant::now(); f(); q.elapsed().as_secs_f64() * 1e3 };
        println!("{t} rows from {first} on: {other} choose otherwise; {:.1} ms with the copies", ms(&|| { picks(&dq, &dw, &di, &dev(&[first as i32]), n, t, 0); }));
        // f32 sums in another order: a tie in the last bits may fall the other way
        assert!(other <= if k::soft() { t / 100 } else { 0 });
        let few = picks(&dq, &dw, &di, &dev(&[first as i32]), n, t, 256);
        let twice = (0..t).filter(|i| first + i + 1 > 2048 && few[i * 2048..][..2048] != got[i * 2048..][..2048]).count();
        assert!(twice <= if k::soft() { t / 100 } else { 0 }, "{twice} rows differ when their lists are too short");
    }
}

#[test]
fn experts_split_over_two_cards() {
    let Some(mut g) = start(5) else { return };
    experts(&mut g, 2);
    // every expert has five or six jobs, more than the kernel reads at once
    experts(&mut g, 12);
}
/// An expert in ggml's rows with random codes: the blocks of a row lie within a factor of 8, but for a few of W2's.
fn expert(g: &mut Rng) -> (Vec<u8>, Vec<u8>) {
    let mut m = |blocks: usize, far: u32| -> Vec<u8> {
        (0..4096 * 768 / 32 / blocks).flat_map(|_| {
            let top = 121 + (g.u() % 4) as u8;
            (0..blocks).flat_map(|_| {
                let mut b = [0u8; 17];
                b.iter_mut().for_each(|b| *b = g.u() as u8);
                b[0] = top - if g.u() % 1000 < far { 4 + b[0] % 6 } else { b[0] % 4 };
                b
            }).collect::<Vec<u8>>()
        }).collect()
    };
    (m(768 / 32, 0), m(4096 / 32, 3))
}
fn experts(g: &mut Rng, t: usize) {
    let (logits, bias) = (g.v(t * 512, 4.0), g.v(512, 0.1));
    let (mut ids, mut w) = (dev(&vec![0i32; t * 10]), zeros(t * 10));
    unsafe { k::route(dev(&logits).as_ptr(), dev(&bias).as_ptr(), ids.as_mut_ptr(), w.as_mut_ptr(), t as i32).unwrap() };
    synchronize().unwrap();
    let want: Vec<(usize, f32)> = logits.chunks(512).flat_map(|l| r::route(l, &bias)).collect();
    assert_eq!(ids.to_vec().unwrap(), want.iter().map(|p| p.0 as i32).collect::<Vec<_>>());
    near("router weights", &w.to_vec().unwrap(), &want.iter().map(|p| p.1).collect::<Vec<_>>(), 1e-6);
    // many equal keys, few different ones, and all but a few far below
    let hard: Vec<f32> = [vec![0.25; 512], (0..512).map(|i| (i % 7) as f32 * 0.5).collect(), (0..512).map(|i| if i % 60 == 3 { 2.0 } else { -30.0 }).collect(), (0..512).map(|i| i as f32 / 512.0).collect(), (0..512).map(|i| -(i as f32) / 99.0).collect()].concat();
    let (none, mut ih, mut wh) = (vec![0f32; 512], dev(&[0i32; 50]), zeros(50));
    unsafe { k::route(dev(&hard).as_ptr(), dev(&none).as_ptr(), ih.as_mut_ptr(), wh.as_mut_ptr(), 5).unwrap() };
    let want_h: Vec<(usize, f32)> = hard.chunks(512).flat_map(|l| r::route(l, &none)).collect();
    assert_eq!(ih.to_vec().unwrap(), want_h.iter().map(|p| p.0 as i32).collect::<Vec<_>>());
    near("router weights, hard cases", &wh.to_vec().unwrap(), &want_h.iter().map(|p| p.1).collect::<Vec<_>>(), 1e-6);

    // the same with all that a window goes on with
    let mut table: Vec<i32> = (0..512).map(|i| match g.u() % 24 { 0 => -1, 1..=4 => k::both(i, -1), _ => k::both(i, 600 + i) }).collect();
    let (lat, mut dt) = (g.v(t * 768, 1.0), dev(&vec![7i32; 512]));
    for turn in [5, 6] {
        table[turn as usize] = -1;
        let (mut w2, mut slot, step) = (zeros(t * 10), dev(&vec![0i32; 2 * t * 10]), dev(&[0i32, turn]));
        let mut told = wm_cuda::PinnedHost::<u64>::new(t * 10).unwrap();
        told.as_mut_slice().fill(4 << 41);
        let pin = |n: usize| { let mut p = wm_cuda::PinnedHost::<f32>::new(n).unwrap(); p.as_mut_slice().fill(-7.0); p };
        let (mut lh, mut flag) = (pin(t * 768), pin(1));
        unsafe {
            k::patch(dt.as_mut_ptr(), (0..512).collect::<Vec<_>>().as_ptr(), table.as_ptr(), 512).unwrap();
            k::routes(dev(&logits).as_ptr(), dev(&bias).as_ptr(), w2.as_mut_ptr(), t as i32, dev(&lat).as_ptr(), step.as_ptr(), dt.as_ptr(), slot.as_mut_ptr(), told.as_mut_slice().as_mut_ptr(),
                      lh.as_mut_slice().as_mut_ptr(), flag.as_mut_slice().as_mut_ptr().cast()).unwrap()
        };
        synchronize().unwrap();
        let (i, w1) = (ids.to_vec().unwrap(), w.to_vec().unwrap());
        assert!(w2.to_vec().unwrap() == w1, "routing of a window");
        assert!(told.as_slice().iter().zip(i.iter().zip(&w1)).all(|(v, (i, w))| k::told(*v, turn) == Some((*i as usize, *w)) && k::told(*v, turn + 1).is_none()), "routing for the host");
        let s = slot.to_vec().unwrap();
        assert_eq!(s[..t * 10], i.iter().map(|&i| table[i as usize]).collect::<Vec<_>>());
        assert_eq!(s[t * 10..], k::groups(&s[..t * 10]));
        let all = s[..t * 10].contains(&-1);
        assert_eq!(flag.as_slice()[0].to_bits() as i32, if all { turn } else { (-7f32).to_bits() as i32 });
        for (r, l) in lh.as_slice().chunks(768).enumerate() {
            let cold = s[r * 10..][..10].contains(&-1);
            assert!(if cold { l == &lat[r * 768..][..768] } else { l.iter().all(|&v| v == -7.0) }, "input of row {r} for the host");
        }
    }

    let n = 10 * t;
    let own = if t == 2 { n } else { 23 };
    let ex: Vec<(Vec<u8>, Vec<u8>)> = (0..own).map(|_| expert(g)).collect();
    let x = g.b(t * 768, 1.0);
    let sb = k::slot_bytes(2048);
    let slot: Vec<i32> = (0..n).map(|j| if j % own == 13 { -1 } else { (j % own * 7 % own) as i32 }).collect(); // expert 13: not on the card
    // experts 5 and 16: only W1
    let first = |j: usize| j % own == 5 || j % own == 16;
    let both: Vec<i32> = slot.iter().enumerate().map(|(j, &s)| if s < 0 { -1 } else { k::both(2 * s, if first(j) { -1 } else { 2 * s + 1 }) }).collect();
    let mut inner = wm_cuda::PinnedHost::<u32>::new(n * k::RECORDS * k::RECORD).unwrap();
    inner.as_mut_slice().fill(u32::MAX);
    let mut sum = vec![0f32; t * 768];
    let mut late = wm_cuda::PinnedHost::<i32>::new(1).unwrap();
    late.as_mut_slice()[0] = 0;
    for half in 0..2 {
        let mut pool = vec![0u8; own * sb];
        (0..own).filter(|&j| slot[j] >= 0).for_each(|j| k::pack_expert(&ex[j].0, &ex[j].1, half * 2048, 2048, &mut pool[slot[j] as usize * sb..][..sb]));
        let (mut a, mut part, mut y) = (zeros(n * 2048), zeros(n * 8 * 768), zeros(t * 768));
        let (pool, both, x, step) = (dev(&pool), dev(&[&both[..], &k::groups(&both)].concat()), dev(&x), dev(&[0i32, 41 + half as i32]));
        let host = inner.as_mut_slice().as_mut_ptr();
        unsafe { k::ahead(pool.as_ptr(), both.as_ptr(), x.as_ptr(), a.as_mut_ptr(), 2048, t as i32, step.as_ptr(), host, half as i32, 7).unwrap() };
        unsafe { k::experts(pool.as_ptr(), both.as_ptr(), x.as_ptr(), a.as_mut_ptr(), part.as_mut_ptr(), 2048, t as i32, step.as_ptr(), host, half as i32, 7, late.as_mut_slice().as_mut_ptr()).unwrap() };
        unsafe { k::weigh(part.as_ptr(), both.as_ptr(), w.as_ptr(), y.as_mut_ptr(), t as i32, null_mut(), 0, std::ptr::null()).unwrap() };
        synchronize().unwrap();
        let a = a.to_vec().unwrap();
        for j in 0..n {
            let at = (j * 2 + half) * 64;
            if first(j) {
                let mut got = vec![0f32; 2048];
                (0..64).for_each(|b| {
                    let m = unsafe { k::inner(host.add((at + b) * k::RECORD), k::tag(41 + half as i32, 7), &mut got[b * 32..]).unwrap() };
                    assert!((0..32).all(|i| (m >> i & 1 == 1) == (got[b * 32 + i] != 0.0)), "mask of record {b}");
                });
                assert_eq!(&got, &a[j * 2048..][..2048], "inner values of job {j}");
            } else {
                assert!(inner.as_slice()[at * k::RECORD..][..64 * k::RECORD].iter().all(|&v| v == u32::MAX), "job {j}");
            }
        }
        sum.iter_mut().zip(y.to_vec().unwrap()).for_each(|(s, y)| *s += y);
        assert_eq!(late.as_slice()[0], 0);
        // a slot without an expert is reported, not followed (UR5K-40)
        let mut wrong = pool.to_vec().unwrap();
        far_blocks(&mut wrong, slot[0] as usize, 0xdead_beef);
        let wrong = dev(&wrong);
        unsafe { k::experts(wrong.as_ptr(), both.as_ptr(), x.as_ptr(), dev(&vec![0f32; n * 2048]).as_mut_ptr(), part.as_mut_ptr(), 2048, t as i32, step.as_ptr(), null_mut(), half as i32, 7, late.as_mut_slice().as_mut_ptr()).unwrap() };
        synchronize().unwrap();
        assert_eq!(std::mem::take(&mut late.as_mut_slice()[0]), k::NO_EXPERT);
    }
    let mut want_y = vec![0f32; t * 768];
    for j in (0..n).filter(|&j| both[j] >= 0) {
        let row = j / 10;
        let e = r::expert(&ex[j % own].0, &ex[j % own].1, &x[row * 768..][..768]);
        want_y[row * 768..][..768].iter_mut().zip(e).for_each(|(y, e)| *y += e * want[j].1);
    }
    near("experts, both halves", &sum, &want_y, 1e-3);
}

/// NM62: two cards' addends through one place each, played on one card after the other. The first card's kernel finds what an earlier run of the second's left.
#[test]
fn exchange_between_two_cards() {
    let Some(mut g) = start(62) else { return };
    const D: usize = r::DIM;
    const L: usize = r::LATENT;
    let place = || dev(&vec![-1i32; 16 * D / k::PACKED]);
    let (mut a, mut b, mut late) = (place(), place(), dev(&[0i32]));
    // what an addend loses: half a step of 2^-13 of the largest of its eight, one more where that rounds up to 1
    let sum = |p: &[f32], q: &[f32]| -> (Vec<f32>, Vec<f32>) {
        let step = |v: &[f32]| 2f32.powi(v.iter().fold(0f32, |m, x| m.max(x.abs())).max(1e-30).log2().floor() as i32 - 12);
        (p.iter().zip(q).map(|(x, y)| x + y).collect(), p.chunks(8).zip(q.chunks(8)).flat_map(|(x, y)| [1.01 * (step(x) + step(y)); 8]).collect())
    };
    for (turn, t) in [1usize, 3, 16, 2].into_iter().enumerate() {
        let mark = turn as i32 % 2;
        let mut parts = [g.v(t * D, 3.0), g.v(t * D, 0.1)];
        // zeros, tiny and huge values, one that rounds up to the next power of two, and a not-a-number, which counts as 0
        parts[0][..8].fill(0.0);
        parts[0][8..16].copy_from_slice(&[1e-38, 0.0, -1e-36, 0.0, 0.0, 0.0, 0.0, 0.0]);
        parts[0][16..24].copy_from_slice(&[3e20, 1.0, -2e20, 0.0, 1e19, 0.0, 0.0, -1e15]);
        parts[0][24..32].copy_from_slice(&[1.999999, -1.999999, 1.0, 0.5, 0.0, -0.25, 1e-4, 1e-5]);
        let (want, tol) = sum(&parts[0], &parts[1]);
        let (p, q) = (dev(&parts[0]), dev(&parts[1]));
        let (h, u, keep, wr) = (g.v(t * 3 * D, 2.0), g.b(t * D, 1.0), g.v(3, 1.0), g.v(3, 1.0));
        let (dk, dw, du) = (dev(&keep), dev(&wr), dev(&u));
        // what it makes for the next products: as `read` would, but for the order in which the squares are summed
        let next: Vec<(DeviceBuffer<f32>, DeviceBuffer<f32>)> = (0..2).map(|_| (dev(&g.v(3, 1.0)), dev(&g.b(D, 1.0)))).collect();
        let run = |part: &DeviceBuffer<f32>, to: *mut i32, from: *const i32, late: *mut i32| -> Vec<f32> {
            let bufs = || -> Vec<(DeviceBuffer<f32>, DeviceBuffer<u32>)> { (0..2).map(|_| (dev(&vec![0f32; t * D]), dev(&vec![0u32; k::wide_words(t)]))).collect() };
            let mut out = vec![];
            for n in 0..3 {
                let (mut dh, mut a, mut b) = (dev(&h), bufs(), bufs());
                let v: Vec<k::Next> = next.iter().zip(&mut a).map(|(w, o)| k::Next { w: w.0.as_ptr(), norm: w.1.as_ptr(), y: o.0.as_mut_ptr(), p: o.1.as_mut_ptr() }).collect();
                unsafe { k::xwrite(dh.as_mut_ptr(), part.as_ptr(), to.cast(), from.cast(), late, mark, du.as_ptr(), dk.as_ptr(), dw.as_ptr(), v.as_ptr(), n, t as i32, 1e-5, null(), null(), 0).unwrap() };
                for (w, o) in next.iter().zip(&mut b) {
                    unsafe { k::read(dh.as_ptr(), w.0.as_ptr(), w.1.as_ptr(), o.0.as_mut_ptr(), o.1.as_mut_ptr(), t as i32, 1e-5).unwrap() };
                }
                synchronize().unwrap();
                for (x, y) in a.iter().zip(&b).take(n as usize) {
                    let (p, q) = (x.0.to_vec().unwrap(), y.0.to_vec().unwrap());
                    let off = p.iter().zip(&q).filter(|(p, q)| p != q).count();
                    assert!(off * 100 < p.len() && p.iter().zip(&q).all(|(p, q)| (p - q).abs() <= q.abs() / 100.0), "{t} rows, {off} values off");
                    if off == 0 {
                        // the values, then scales and sums of 32 values each, which are added up in another order too
                        let (p, q, n) = (x.1.to_vec().unwrap(), y.1.to_vec().unwrap(), t.next_multiple_of(8) * D / 2);
                        let near = |(p, q): (&u32, &u32)| (f32::from_bits(*p) - f32::from_bits(*q)).abs() <= f32::from_bits(*q).abs() * 1e-4 + 1.0;
                        assert!(p[..n] == q[..n] && p[n..].iter().zip(&q[n..]).all(near), "packed inputs of {t} rows");
                    }
                }
                let now = dh.to_vec().unwrap();
                assert!(n == 0 || now == out, "the streams do not depend on who reads them");
                out = now;
            }
            out
        };
        // the second card's first run only sends: `a` already carries the mark, with zeros
        let mut fake = dev(&vec![mark; 16 * D / k::PACKED]);
        run(&q, a.as_mut_ptr(), fake.as_ptr(), late.as_mut_ptr());
        let one = run(&p, b.as_mut_ptr(), a.as_ptr(), late.as_mut_ptr());
        let two = run(&q, fake.as_mut_ptr(), b.as_ptr(), late.as_mut_ptr());
        assert!(one.iter().zip(&two).all(|(x, y)| x.to_bits() == y.to_bits()), "both cards have the same streams");
        let mut tipped = 0;
        for (i, x) in one.iter().enumerate() {
            let (row, s, c) = (i / (3 * D), i / D % 3, i % D);
            let j = row * D + c;
            let w = h[i] * keep[s] + wr[s] * (u[j] + r::bf(want[j]));
            // where the packing tips the rounding of the sum, that is one step of BF16
            let most = (tol[j] + want[j].abs() / 127.0) * wr[s].abs() + 1e-5;
            assert!((x - w).abs() <= most, "{t} rows, value {i}: {x} instead of {w} ({most})");
            tipped += ((x - w).abs() > want[j].abs() / 600.0 * wr[s].abs() + 1e-5) as usize;
        }
        println!("{t} rows: {:.1} % of the sums rounded the other way", 100.0 * tipped as f32 / one.len() as f32);
        assert!(tipped * 20 < one.len());
        // latents, with a mark of its own for each row, and the CPU's share for the second row
        let marks = g.u() as i32 & 0xffff;
        let (y0, y1, miss, norm) = (g.v(t * L, 2.0), g.v(t * L, 2.0), g.v(t * L, 1.0), g.b(L, 1.0));
        let slot: Vec<i32> = (0..t * r::TOP).map(|i| if i == r::TOP + 4 { -1 } else { i as i32 }).collect();
        let (ds, step, ready, dn, dm, bits) = (dev(&slot), dev(&[0i32, 7]), dev(&[7i32]), dev(&norm), dev(&miss), dev(&[marks]));
        let run = |part: &[f32], to: *mut i32, from: *const i32, late: *mut i32| -> Vec<f32> {
            let (mut y, mut pk) = (zeros(t * L), dev(&vec![0u32; k::wide_words(t)]));
            unsafe { k::gather(dev(part).as_ptr(), to.cast(), from.cast(), late, 0, bits.as_ptr(), ds.as_ptr(), step.as_ptr(), ready.as_ptr(), dm.as_ptr(), dn.as_ptr(), y.as_mut_ptr(), pk.as_mut_ptr(), t as i32, 1e-5).unwrap() };
            synchronize().unwrap();
            let y = y.to_vec().unwrap();
            packed("gather", &pk, &y, L);
            y
        };
        let of = |bit: bool| dev(&(0..16 * D / k::PACKED).map(|i| (marks >> (i / (L / k::PACKED)).min(15) & 1) ^ bit as i32).collect::<Vec<_>>());
        let (mut a, mut b, mut fake) = (of(true), of(true), of(false));
        run(&y1, a.as_mut_ptr(), fake.as_ptr(), late.as_mut_ptr());
        let one = run(&y0, b.as_mut_ptr(), a.as_ptr(), late.as_mut_ptr());
        assert_eq!(one, run(&y1, fake.as_mut_ptr(), b.as_ptr(), late.as_mut_ptr()));
        let want: Vec<f32> = (0..t).flat_map(|i| {
            let v: Vec<f32> = (0..L).map(|c| y0[i * L + c] + y1[i * L + c] + if i == 1 { miss[i * L + c] } else { 0.0 }).collect();
            let inv = 1.0 / (v.iter().map(|x| x * x).sum::<f32>() / L as f32 + 1e-5).sqrt();
            v.iter().zip(&norm).map(|(x, n)| x * inv * n).collect::<Vec<_>>()
        }).collect();
        // against the exact values the packing must add next to nothing to what rounding to BF16 costs by itself
        let off = |got: &mut dyn Iterator<Item = f32>| got.zip(&want).map(|(a, b)| (a as f64 - *b as f64).powi(2)).sum::<f64>().sqrt();
        let (packed, rounded) = (off(&mut one.iter().copied()), off(&mut want.iter().map(|&x| r::bf(x))));
        println!("latents of both cards: error {:.4} times that of rounding alone", packed / rounded);
        assert!(packed < 1.01 * rounded);
    }
    assert_eq!(late.to_vec().unwrap(), [0], "no wait ran out");
    let _ = (a.as_mut_ptr(), b.as_mut_ptr());
}

/// NM114: a kernel that waits for the experts' branch does not keep the branch's kernels from starting. Two SMs share the split of their memory into L1 and shared memory, and where a
/// block of a kernel with the small share waits, none of a kernel that needs the large one starts: without `beside` the branch is stuck once there is a waiting block for every pair. Only a card with
/// few pairs shows it (an RTX 4000 has 18); WM_BALLAST does not make one of a larger card, as the ballast itself asks for the large share.
#[test]
fn others_start_beside_what_waits() {
    experts_beside(false);
}
/// NM151: the same when a piece of a prompt has the other card's part fetched meanwhile, by a kernel that takes a whole SM: with a waiting block on each it never starts, and nor does what is
/// launched behind it. Shows on a card with no more SMs than blocks wait.
#[test]
fn others_start_beside_what_waits_and_a_fetch() {
    experts_beside(true);
}
fn experts_beside(fetch: bool) {
    let Some(mut g) = start(77) else { return };
    const D: usize = r::DIM;
    const T: usize = 16;
    const N: usize = r::TOP;
    const FF: usize = 2048;
    const CALL: i32 = 3;
    let turn = 9i32;
    // everything a layer's experts need on one card, all of them there; the other card's share has come and the CPU has nothing to do
    let mat = |rows: usize, cols: usize| k::Mat::new8(&vec![0u16; rows * cols], cols).unwrap();
    let (gate_m, down, up) = (mat(r::EXPERTS, D), mat(r::LATENT, D), mat(D, r::LATENT));
    let (xm, bias, norm) = (dev(&vec![0u32; k::wide_words(T)]), dev(&g.v(r::EXPERTS, 0.1)), dev(&vec![1f32; r::LATENT]));
    let (pool, table) = (dev(&vec![0u8; r::EXPERTS * k::slot_bytes(FF)]), dev(&(0..r::EXPERTS as i32).map(|i| k::both(2 * i, 2 * i + 1)).collect::<Vec<_>>()));
    let (mut logits, mut lat, mut w, mut slot) = (zeros(T * r::EXPERTS), zeros(T * r::LATENT), zeros(T * N), dev(&vec![0i32; 2 * T * N]));
    let (mut a, mut part, mut ye, mut yn, mut sum) = (zeros(T * N * FF), zeros(T * N * 8 * r::LATENT), zeros(T * r::LATENT), dev(&vec![0u32; k::wide_words(T)]), zeros(T * D));
    let (step, marks, ready) = (dev(&[0i32, turn]), dev(&[0i32]), dev(&[turn]));
    let (mut to, from) = (dev(&vec![1i32; T * r::LATENT / k::PACKED]), dev(&vec![0i32; T * r::LATENT / k::PACKED]));
    // launches it all; for each step an event behind it
    let mut behind = |t: usize, gate: *mut i32, late: *mut i32| -> wm_cuda::Result<Vec<(&'static str, Event)>> {
        let (t, step, y) = (t as i32, step.as_ptr(), k::In { x: null_mut(), p: yn.as_mut_ptr() });
        let mut v = vec![];
        let mut mark = |what| Event::new().and_then(|e| e.record().map(|_| v.push((what, e))));
        unsafe {
            set_front(true);
            k::products((&gate_m, logits.as_mut_ptr(), false), (&down, lat.as_mut_ptr(), true), k::In { x: null_mut(), p: xm.as_ptr() as *mut u32 }, t)?;
            mark("gate and down")?;
            k::routes(logits.as_ptr(), bias.as_ptr(), w.as_mut_ptr(), t, lat.as_ptr(), step, table.as_ptr(), slot.as_mut_ptr(), null_mut(), null_mut(), null_mut())?;
            mark("routing")?;
            let there = Event::new()?;
            there.record()?;
            k::ahead(pool.as_ptr(), slot.as_ptr(), lat.as_ptr(), a.as_mut_ptr(), FF as i32, t, step, null_mut(), 0, CALL)?;
            mark("the first W1")?;
            set_front(false);
            set_side(true);
            there.wait()?;
            k::experts(pool.as_ptr(), slot.as_ptr(), lat.as_ptr(), a.as_mut_ptr(), part.as_mut_ptr(), FF as i32, t, step, null_mut(), 0, CALL, null_mut())?;
            mark("W1 and W2")?;
            k::weigh(part.as_ptr(), slot.as_ptr(), w.as_ptr(), ye.as_mut_ptr(), t, to.as_mut_ptr().cast(), 0, marks.as_ptr())?;
            mark("the sum")?;
            k::gather(ye.as_ptr(), null_mut(), from.as_ptr().cast(), late, 0, marks.as_ptr(), slot.as_ptr(), step, ready.as_ptr(), null(), norm.as_ptr(), y.x, y.p, t, 1e-5)?;
            mark("gathering")?;
            k::product(&up, y, sum.as_mut_ptr(), D, t, true)?;
            mark("up")?;
            k::open(gate, step, CALL)?;
            mark("the gate")?;
            set_side(false);
        }
        Ok(v)
    };
    // the first launch of a kernel also loads it, which waits for those that run (in a window all are there since it was captured): all of them once with the gate open
    let (mut stuck, aside, mut key) = (false, stream_new().unwrap(), PinnedHost::<i32>::new(1).unwrap());
    key.as_mut_slice()[0] = turn * 64 + CALL;
    let rows = [2, 3, 4, 6, 7, 8, 9, 12, T];
    let (third, mut big, src) = (stream_new().unwrap(), zeros(1 << 16), PinnedHost::<f32>::new(1 << 16).unwrap());
    for (t, open) in rows.iter().map(|&t| (t, true)).chain(rows.iter().chain(&rows).map(|&t| (t, false))) {
        let (mut gate, mut late) = (dev(&[if open { turn * 64 + CALL } else { 0 }]), dev(&[0i32]));
        let (own, mut sums, mut out, theirs) = (dev(&g.v(t * D, 1.0)), zeros(t * D), dev(&vec![1i32; t * D / k::PACKED]), dev(&vec![0i32; t * D / k::PACKED]));
        // the experts must not follow anything on this stream, or they would wait for the kernel that waits for them
        synchronize().unwrap();
        // the drafter's catching up
        unsafe { k::xadd(sums.as_mut_ptr(), own.as_ptr(), out.as_mut_ptr().cast(), theirs.as_ptr().cast(), late.as_mut_ptr(), marks.as_ptr(), null(), 1, t as i32, gate.as_ptr(), step.as_ptr(), CALL).unwrap() };
        let end = Event::new().unwrap();
        end.record().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(5));
        assert!(open || !end.reached().unwrap(), "it does not wait");
        if fetch {
            unsafe { k::fetch(big.as_mut_ptr(), src.as_slice().as_ptr(), 1 << 16, third).unwrap() };
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let t0 = std::time::Instant::now();
        let steps = behind(t, gate.as_mut_ptr(), late.as_mut_ptr()).unwrap();
        while !steps.last().unwrap().1.reached().unwrap() && t0.elapsed().as_millis() < if open { 5000 } else { 50 } {}
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let not: Vec<&str> = steps.iter().filter(|s| !s.1.reached().unwrap()).map(|s| s.0).collect();
        // on a stream of its own, since a stuck one takes nothing more
        copy_h2d_on(aside, &mut gate, &key, 0, 1).unwrap();
        synchronize().unwrap();
        println!("the experts of {t} rows beside {} {} blocks: {ms:.2} ms, not done {not:?}", t, if open { "other" } else { "waiting" });
        stuck |= !not.is_empty();
        assert_eq!(late.to_vec().unwrap(), [0], "a wait ran out");
    }
    assert!(!stuck, "what waits keeps what it waits for from starting");
}

/// NM106: the last product of a mixer or feed-forward and its exchange in one launch leave the same bits as the two of their own, also where it writes the next product's inputs over its
/// own and adds what another stream has made.
#[test]
fn product_and_exchange_at_once() {
    let Some(mut g) = start(106) else { return };
    if !k::has_tc() {
        return;
    }
    const D: usize = r::DIM;
    let place = || dev(&vec![-1i32; 16 * D / k::PACKED]);
    for kk in [768usize, 2048] {
        let ms: Vec<k::Mat> = (0..2).map(|_| k::Mat::new8(&u16s(&(0..D).flat_map(|_| { let a = 0.02 * g.f(4.0).exp2(); g.b(kk, a) }).collect::<Vec<_>>()), kk).unwrap()).collect();
        // places of both ways, a buffer of each kind for both cards; `late` stays 0
        let (mut air, mut own, mut late) = ([[place(), place()], [place(), place()]], [place(), place()], dev(&[0i32]));
        // as in a window: a place is used an even number of times for the same rows, after which all of it has mark 1 as at the start
        for (turn, t) in [1usize, 1, 3, 3, 8, 8, 2, 2, 5, 5].into_iter().enumerate() {
            let mark = turn as i32 % 2;
            let xs: Vec<DeviceBuffer<f32>> = (0..2).map(|_| dev(&g.b(t * kk, 1.0))).collect();
            let (h, u) = (g.v(t * 3 * D, 2.0), dev(&g.b(t * D, 1.0)));
            let (keep, wr) = (dev(&g.v(3, 1.0)), dev(&g.v(3, 1.0)));
            let next: Vec<(DeviceBuffer<f32>, DeviceBuffer<f32>)> = (0..2).map(|_| (dev(&g.v(3, 1.0)), dev(&g.b(D, 1.0)))).collect();
            let (mut gate, step) = (dev(&[0i32]), dev(&[0i32, 9 + turn as i32]));
            unsafe { k::open(gate.as_mut_ptr(), step.as_ptr(), 3).unwrap() };
            // card c's step, alone or at once: streams, and what the next products read
            let mut run = |c: usize, fused: bool, to: *mut i32, from: *const i32| -> (Vec<f32>, Vec<Vec<f32>>, Vec<Vec<u32>>) {
                let n = turn % 3;
                let (mut dh, mut part) = (dev(&h), zeros(t * D));
                let mut pk: Vec<DeviceBuffer<u32>> = (0..2).map(|_| dev(&vec![0u32; k::wide_words(t)])).collect();
                let mut y: Vec<DeviceBuffer<f32>> = (0..2).map(|_| zeros(t * D)).collect();
                unsafe {
                    k::inputs(xs[c].as_ptr(), pk[0].as_mut_ptr(), kk, t as i32).unwrap();
                    let i = k::In { x: null_mut(), p: pk[0].as_mut_ptr() };
                    let v: Vec<k::Next> = (0..n).map(|j| k::Next { w: next[j].0.as_ptr(), norm: next[j].1.as_ptr(), y: y[j].as_mut_ptr(), p: pk[j].as_mut_ptr() }).collect();
                    let (add, at) = if turn % 4 < 2 { (u.as_ptr(), gate.as_ptr()) } else { (null(), null()) };
                    if fused {
                        k::product_xwrite(&ms[c], i, own[c].as_mut_ptr().cast(), dh.as_mut_ptr(), to.cast(), from.cast(), late.as_mut_ptr(), mark, add, keep.as_ptr(), wr.as_ptr(), &v, t as i32, 1e-5, at, step.as_ptr(), 3).unwrap();
                    } else {
                        k::product(&ms[c], i, part.as_mut_ptr(), D, t as i32, false).unwrap();
                        k::xwrite(dh.as_mut_ptr(), part.as_ptr(), to.cast(), from.cast(), late.as_mut_ptr(), mark, add, keep.as_ptr(), wr.as_ptr(), v.as_ptr(), n as i32, t as i32, 1e-5, at, step.as_ptr(), 3).unwrap();
                    }
                    synchronize().unwrap();
                }
                (dh.to_vec().unwrap(), y.iter().map(|y| y.to_vec().unwrap()).collect(), pk.iter().take(n).map(|p| p.to_vec().unwrap()).collect())
            };
            let mut outs = vec![];
            for (kind, fused) in [false, true].into_iter().enumerate() {
                let (a, b) = air[kind].split_at_mut(1);
                // the first run of the second card only sends: what it finds are zeros with the mark
                let mut fake = dev(&vec![mark; 16 * D / k::PACKED]);
                let mut spare = place();
                run(1, false, a[0].as_mut_ptr(), fake.as_ptr());
                let one = run(0, fused, b[0].as_mut_ptr(), a[0].as_ptr());
                // the second card's own turn: sends to a place nobody reads
                let two = run(1, fused, spare.as_mut_ptr(), b[0].as_ptr());
                let _ = fake.as_mut_ptr();
                assert!(one.0 == two.0, "{t} rows of {kk}: both cards have the same streams");
                outs.push((one, two, b[0].to_vec().unwrap()));
            }
            assert!(outs[0].0 .0.iter().zip(&h).any(|(a, b)| a != b));
            assert!(outs[0].2 == outs[1].2, "{t} rows of {kk}: what goes to the other card");
            assert!(outs[0].0 == outs[1].0 && outs[0].1 == outs[1].1, "{t} rows of {kk}: the results");
        }
        assert_eq!(late.to_vec().unwrap(), [0], "no wait ran out");
    }
}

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
        let h = k::Head::planes(&u16s(&w), 64).unwrap();
        let (dx, mut most, mut tmp) = (dev(&x), dev(&vec![0i32; k::MOST]), dev(&vec![0u32; k::wide_words(t)]));
        // rows copied to the front give what they give in their place: neighbours, two that share words, one twice, one over an earlier copy
        for pairs in [vec![(77usize, 3usize), (78, 11), (0, 0), (some - 1, 63), (77, 40), (13, 19)], vec![(500, 11)]] {
            let mut at = wm_cuda::PinnedHost::<i32>::new(3 * pairs.len()).unwrap();
            at.as_mut_slice().chunks_exact_mut(3).zip(&pairs).for_each(|(o, &(from, to))| o.copy_from_slice(&[64 + from as i32, to as i32, 1000 + from as i32]));
            let (mut y, mut wide) = (zeros(t * (64 + some)), zeros(t * (64 + some)));
            unsafe {
                h.copy(at.as_slice().as_ptr(), pairs.len()).unwrap();
                h.run(dx.as_ptr(), y.as_mut_ptr(), wide.as_mut_ptr(), most.as_mut_ptr(), 0, 64 + some, t as i32, 0, null(), tmp.as_mut_ptr()).unwrap();
            }
            wm_cuda::stream_synchronize().unwrap();
            let y = y.to_vec().unwrap();
            for y in y.chunks_exact(64 + some) {
                assert!(pairs.iter().all(|&(from, to)| y[to].to_bits() == y[64 + from].to_bits()), "a copied row's logit differs");
                assert!((0..64).filter(|to| ![0, 3, 11, 19, 40, 63].contains(to)).all(|to| y[to].abs() < 1e-4), "an empty row has a logit");
            }
        }
        // only what is near the largest has to be exact: that is there, in its order, and nothing else comes near
        for (top_k, near) in [(20usize, 0.5f32), (64, 2.0), (64, 1e-3), (64, 1e9)] {
            let (mut y, mut wide, d) = (zeros(t * some), zeros(t * some), dev(&[near]));
            unsafe { h.run(dx.as_ptr(), y.as_mut_ptr(), wide.as_mut_ptr(), most.as_mut_ptr(), h.extra(), some, t as i32, top_k, d.as_ptr(), tmp.as_mut_ptr()).unwrap() };
            wm_cuda::stream_synchronize().unwrap();
            let y = y.to_vec().unwrap();
            for i in 0..t {
                let want: Vec<f32> = kept.chunks_exact(K).take(some).map(|w| w.iter().zip(&x[i * K..]).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() as f32).collect();
                let y = &y[i * some..][..some];
                let eps = 3e-5 * want.iter().fold(0f32, |m, v| m.max(v.abs()));
                let order = |v: &[f32]| { let mut o: Vec<usize> = (0..some).collect(); o.sort_by(|&a, &b| v[b].total_cmp(&v[a])); o };
                let (o, got) = (order(&want), order(y));
                let bar = (want[o[0]] - near).max(want[o[top_k - 1]]);
                let n = o.iter().filter(|&&r| want[r] > bar + 2.0 * eps).count();
                assert!((0..n).all(|j| (y[got[j]] - want[o[j]]).abs() <= 2.0 * eps && (y[got[j]] - want[got[j]]).abs() <= eps), "row {i}, {top_k} within {near}: the first {n}");
                assert!(y.iter().zip(&want).all(|(y, w)| (y - w).abs() <= eps || *y < bar + eps), "row {i}, {top_k} within {near}: an inexact one near the largest");
                println!("{rows} rows, {top_k} within {near}, row {i}: {n} count, {} exact", y.iter().zip(&want).filter(|(y, w)| (*y - *w).abs() <= eps).count());
            }
        }
        for top_k in [1usize, 0, 20, 128] {
            let all = top_k == 0;
            let (mut y, mut wide) = (zeros(t * some), zeros(t * some));
            unsafe { h.run(dx.as_ptr(), y.as_mut_ptr(), wide.as_mut_ptr(), most.as_mut_ptr(), h.extra(), some, t as i32, top_k, null(), tmp.as_mut_ptr()).unwrap() };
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
/// What `best` tells the host for drafts it draws: of each run of the logits the best and the best of another thread; and that asking for them changes nothing else.
#[test]
fn likely_tokens_for_the_host() {
    let Some(mut g) = start(91) else { return };
    const N: usize = 40960;
    let run = N / k::RUNS;
    for round in 0..3 {
        let mut y = g.v(N, 12.0);
        // the best two of a run in one thread; the same value twice, in one thread and in two; all of a run the same
        (y[5 * run + 3], y[5 * run + 259], y[5 * run + 17]) = (30.0, 29.0, 28.0);
        (y[9 * run + 300], y[9 * run + 44], y[11 * run + 90], y[11 * run + 41]) = (27.0, 27.0, 26.0, 26.0);
        y[13 * run..14 * run].fill(-3.0);
        // the first 64 have names, the rest their row's token
        let (d, tag) = (dev(&y), dev(&[1000 + round]));
        let (names, tokens) = ((0..64).map(|i| 200_000 - i).collect::<Vec<i32>>(), (0..N as i32 - 64).map(|i| 3 * i + 7).collect::<Vec<i32>>());
        let (dn, dt) = (dev(&names), dev(&tokens));
        if round == 2 {
            y[11] = 40.0;
        }
        let d = if round == 2 { dev(&y) } else { d };
        let (mut part, mut x, mut late) = (zeros(4 * k::RUNS), zeros(4), dev(&[0i32]));
        let (mut out, mut prob, mut list) = (PinnedHost::<i32>::new(2).unwrap(), PinnedHost::<f32>::new(2).unwrap(), PinnedHost::<f32>::new(4 * k::RUNS).unwrap());
        for (i, list) in [null_mut(), list.as_mut_slice().as_mut_ptr()].into_iter().enumerate() {
            // the other card's best is this one's
            let x = x.as_mut_ptr();
            let (out, prob) = (out.as_mut_slice()[i..].as_mut_ptr(), prob.as_mut_slice()[i..].as_mut_ptr());
            unsafe { k::best(d.as_ptr(), N as i32, dt.as_ptr(), dn.as_ptr(), 64, part.as_mut_ptr(), x, x, late.as_mut_ptr(), null_mut(), out, prob, list, tag.as_ptr(), 1).unwrap() };
        }
        wm_cuda::stream_synchronize().unwrap();
        let first = |a: usize, b: usize| if y[b] > y[a] { b } else { a };
        let at = (0..N).reduce(first).unwrap();
        assert!(round < 2 || at == 11);
        assert_eq!(out.as_slice(), &[if at < 64 { names[at] } else { tokens[at - 64] }; 2]);
        assert_eq!(prob.as_slice()[0].to_bits(), prob.as_slice()[1].to_bits());
        for r in 0..k::RUNS {
            let a = (r * run..(r + 1) * run).reduce(first).unwrap();
            let b = (r * run..(r + 1) * run).filter(|i| (i - r * run) % 256 != (a - r * run) % 256).reduce(first).unwrap();
            let got: Vec<u32> = list.as_slice()[4 * r..][..4].iter().map(|v| v.to_bits()).collect();
            assert_eq!(got, [y[a].to_bits(), y[b].to_bits(), (a | b << 16) as u32, 1000 + round as u32], "run {r}: places {a} and {b}");
        }
    }
}
#[test]
fn eight_bits() {
    let Some(mut g) = start(16) else { return };
    if !k::chunks() {
        return;
    }
    for (rows, kk, t) in [(24usize, 3072usize, 1usize), (9264, 3072, 3), (3072, 768, 13), (3072, 2048, 2), (3000, 6144, 4), (512, 3072, 7), (1000, 4096, 16), (768, 3072, 8), (4000, 256, 9)] {
        let w: Vec<f32> = (0..rows).flat_map(|_| { let a = 0.02 * g.f(6.0).exp2(); g.b(kk, a) }).collect();
        // rows of very different size, and every other one with groups of very different size and a zero one
        let mut x: Vec<f32> = (0..t).flat_map(|i| { let a = g.f(9.0).exp2(); (0..kk / 32).flat_map(|_| { let b = if i % 2 == 0 { g.f(5.0).exp2() } else { 1.0 }; g.b(32, a * b) }).collect::<Vec<_>>() }).collect();
        x[..32].fill(0.0);
        let (a, sc, base) = k::pack8(&u16s(&w), kk);
        let kept = k::unpack8(&a, &sc, base, rows, kk);
        near(&format!("{rows} x {kk}: weights kept in 8 bits"), &kept, &w, 5e-3);
        let m = k::Mat::new8(&u16s(&w), kk).unwrap();
        let mut fix = dev(&vec![0u32; k::fixed_words(kk, t)]);
        let (dx, mut y, mut dn, mut xh, mut ex, mut z) = (dev(&x), zeros(t * rows), dev(&vec![0u32; m.dense_words().max(1)]), dev(&vec![0u32; t.next_multiple_of(8) * kk / 2]), dev(&vec![0i32; t.next_multiple_of(8)]), zeros(t * rows));
        unsafe {
            let mut tmp = dev(&vec![0u32; k::wide_words(t)]);
            k::matvec(&m, dx.as_ptr(), y.as_mut_ptr(), rows, t as i32, false, tmp.as_mut_ptr()).unwrap();
            // a row alone and two matrices in one launch: the same bits
            let (n, i) = (rows / 2 / 16 * 16 + 8, k::In { x: null_mut(), p: tmp.as_mut_ptr() });
            if t <= 8 {
                let (mut v, mut tmp) = (zeros(rows), dev(&vec![0u32; k::wide_words(1)]));
                k::matvec(&m, dx.as_ptr().add((t - 1) * kk), v.as_mut_ptr(), rows, 1, false, tmp.as_mut_ptr()).unwrap();
                assert!(v.to_vec().unwrap() == y.to_vec().unwrap()[(t - 1) * rows..], "{rows} x {kk}, one row of {t}");
            }
            let (m1, m2) = (k::Mat::new8(&u16s(&w[..n * kk]), kk).unwrap(), k::Mat::new8(&u16s(&w[n * kk..]), kk).unwrap());
            let (mut a, mut b) = (zeros(t * n), zeros(t * (rows - n)));
            k::products((&m1, a.as_mut_ptr(), false), (&m2, b.as_mut_ptr(), false), i, t as i32).unwrap();
            let (y, a, b) = (y.to_vec().unwrap(), a.to_vec().unwrap(), b.to_vec().unwrap());
            for r in 0..t {
                assert!(y[r * rows..][..n] == a[r * n..][..n], "{rows} x {kk}, row {r}: the first of two matrices");
                near(&format!("  second of two, row {r}"), &b[r * (rows - n)..][..rows - n], &y[r * rows + n..][..rows - n], 1e-5);
            }
            let d = m.unpack(dn.as_mut_ptr(), fix.as_mut_ptr()).unwrap();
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
            let (mut p, mut tmp) = (zeros(70), dev(&vec![0u32; k::wide_words(1)]));
            unsafe { k::matvec(&m, dx.as_ptr(), p.as_mut_ptr(), 70, 1, false, tmp.as_mut_ptr()).unwrap() };
            near("part of the rows", &p.to_vec().unwrap(), &y[..70], 1e-6);
        }
    }
}

#[test]
fn chunk_products() {
    let Some(mut g) = start(6) else { return };
    if !k::chunks() {
        return;
    }
    for (rows, kk, t) in [(24usize, 3072usize, 1usize), (9264, 3072, 256), (3072, 768, 130), (3072, 6144, 77), (512, 3072, 1024)] {
        // rows of weights and of activations of very different size
        let w: Vec<f32> = (0..rows).flat_map(|_| { let a = 0.02 * g.f(6.0).exp2(); g.b(kk, a) }).collect();
        let mut x: Vec<f32> = (0..t).flat_map(|_| { let a = g.f(9.0).exp2(); g.b(kk, a) }).collect();
        // 32 columns of nothing, and some that are next to nothing beside the others
        for (i, c) in x.chunks_mut(32).enumerate() {
            let by = [1.0, 0.0, 2e-5, 1e-7, 1e-9, 1e-12, 1e-30][if i % 3 == 0 { i / 3 % 7 } else { 0 }];
            c.iter_mut().for_each(|v| *v = r::bf(*v * by));
        }
        let m = k::Mat::new(&u16s(&w), kk).unwrap();
        let mut fix = dev(&vec![0u32; k::fixed_words(kk, t)]);
        let (dx, mut y, mut dn, mut xh, mut ex) = (dev(&x), zeros(t * rows), dev(&vec![0u32; m.dense_words()]), dev(&vec![0u32; t.next_multiple_of(8) * kk / 2]), dev(&vec![0i32; t.next_multiple_of(8)]));
        unsafe {
            let d = m.unpack(dn.as_mut_ptr(), fix.as_mut_ptr()).unwrap();
            for _ in 0..3 { k::mm(d, dx.as_ptr(), kk, xh.as_mut_ptr(), ex.as_mut_ptr(), y.as_mut_ptr(), rows, t, false).unwrap() }
            synchronize().unwrap();
            let q = std::time::Instant::now();
            for _ in 0..10 { k::mm(d, dx.as_ptr(), kk, xh.as_mut_ptr(), ex.as_mut_ptr(), y.as_mut_ptr(), rows, t, false).unwrap() }
            synchronize().unwrap();
            let s = q.elapsed().as_secs_f64() / 10.0;
            println!("{rows} x {kk}, {t} rows: {:.0} us, {:.1} T products/s", s * 1e6, (rows * kk * t) as f64 / s / 1e12);
        }
        if kk % 256 == 0 {
            let m8 = k::Mat::new8(&u16s(&w), kk).unwrap();
            let mut dn = dev(&vec![0u32; m8.dense_words().max(1)]);
            unsafe {
                let d = m8.unpack(dn.as_mut_ptr(), fix.as_mut_ptr()).unwrap();
                let mut z = zeros(t * rows);
                for _ in 0..3 { k::mul(d, xh.as_ptr(), ex.as_ptr(), z.as_mut_ptr(), rows, t, false).unwrap() }
                synchronize().unwrap();
                let q = std::time::Instant::now();
                for _ in 0..10 { k::mul(d, xh.as_ptr(), ex.as_ptr(), z.as_mut_ptr(), rows, t, false).unwrap() }
                synchronize().unwrap();
                let s = q.elapsed().as_secs_f64() / 10.0;
                println!("  8 bits: {:.0} us, {:.1} T products/s", s * 1e6, (rows * kk * t) as f64 / s / 1e12);
                for n in [1usize, 2, 4] {
                    let mut tmp = dev(&vec![0u32; k::wide_words(n)]);
                    k::inputs(dx.as_ptr(), tmp.as_mut_ptr(), kk, n.min(t) as i32).unwrap();
                    let time = |f: &dyn Fn()| { f(); synchronize().unwrap(); let q = std::time::Instant::now(); (0..20).for_each(|_| f()); synchronize().unwrap(); q.elapsed().as_secs_f64() / 20.0 * 1e6 };
                    let (y, p) = (z.as_mut_ptr(), tmp.as_mut_ptr());
                    let a = time(&|| k::product(&m, k::In { x: dx.as_ptr() as *mut f32, p: null_mut() }, y, rows, n.min(t) as i32, false).unwrap());
                    let b = time(&|| k::product(&m8, k::In { x: null_mut(), p }, y, rows, n.min(t) as i32, false).unwrap());
                    println!("  window of {n}: 12 bits {a:.0} us, 8 bits {b:.0} us");
                }
                // the same matrix in a chunk as in a window of its first rows; with inputs of 8 bits further off, by no more than those err (UR5K-64)
                let n = t.min(4);
                let (mut tmp, mut some) = (dev(&vec![0u32; k::wide_words(n)]), zeros(n * rows));
                k::inputs(dx.as_ptr(), tmp.as_mut_ptr(), kk, n as i32).unwrap();
                k::product(&m8, k::In { x: null_mut(), p: tmp.as_mut_ptr() }, some.as_mut_ptr(), rows, n as i32, false).unwrap();
                synchronize().unwrap();
                let some = some.to_vec().unwrap();
                for bytes in [0, 1] {
                    k::narrow(Some(bytes));
                    let q = std::time::Instant::now();
                    for _ in 0..10 { k::mul(d, xh.as_ptr(), ex.as_ptr(), z.as_mut_ptr(), rows, t, false).unwrap() }
                    synchronize().unwrap();
                    let s = q.elapsed().as_secs_f64() / 10.0;
                    k::narrow(Some(0));
                    println!("  inputs of {} bits: {:.0} us, {:.1} T products/s", 16 >> bytes, s * 1e6, (rows * kk * t) as f64 / s / 1e12);
                    near("8-bit matrix, chunk and window", &z.to_vec().unwrap()[..n * rows], &some, if bytes == 1 && k::soft() { 1.2e-2 } else { 1e-3 });
                }
            }
        }
        let got = y.to_vec().unwrap();
        // some of the rows against the plain sum
        for i in [0, t / 2, t - 1] {
            let want: Vec<f32> = w.chunks_exact(kk).map(|w| w.iter().zip(&x[i * kk..]).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() as f32).collect();
            // the tensor cores keep fewer bits of a sum than f32 does; a systematic error would show in the mean
            let (part, v) = (&got[i * rows..][..rows], &mut zeros(rows));
            unsafe { k::matvec(&m, dev(&x[i * kk..][..kk]).as_ptr(), v.as_mut_ptr(), rows, 1, false, dev(&vec![0u32; k::wide_words(1)]).as_mut_ptr()).unwrap() };
            let v = v.to_vec().unwrap();
            let bias = |y: &[f32]| y.iter().zip(&want).map(|(y, w)| ((y - w) * w.signum()) as f64).sum::<f64>() / want.iter().map(|w| w.abs() as f64).sum::<f64>();
            println!("  towards zero by {:.1e}, the f32 kernel by {:.1e}", -bias(part), -bias(&v));
            near(&format!("f32 kernel, row {i}"), &v, &want, 1e-6);
            near(&format!("mm row {i}"), part, &want, 1e-5);
        }
    }
}

/// Slot `s` of a pool says its W2 has `n` blocks with scales of their own; 1,020 fit (`exps::ROOM`).
fn far_blocks(pool: &mut [u8], s: usize, n: u32) {
    let half = k::slot_bytes(2048) / 2;
    pool[(2 * s + 1) * half + 2048 * 384 + 768 + 64 * 192 + 8..][..4].copy_from_slice(&n.to_le_bytes());
}

#[test]
fn chunk_experts() {
    let Some(mut g) = start(7) else { return };
    let mut late = wm_cuda::PinnedHost::<i32>::new(1).unwrap();
    late.as_mut_slice()[0] = 0;
    let word = late.as_mut_slice().as_mut_ptr();
    if !k::chunks() {
        return;
    }
    let (n, t, ff) = (24usize, 40usize, 2048usize);
    let ex: Vec<(Vec<u8>, Vec<u8>)> = (0..n).map(|_| expert(&mut g)).collect();
    let x: Vec<f32> = (0..t).flat_map(|_| { let a = g.f(3.0).exp2(); g.b(768, a) }).collect();
    let w = g.v(t * 10, 0.5);
    // row t takes experts t .. t + 9; expert 0 is everybody's first
    let ids: Vec<usize> = (0..t * 10).map(|u| if u % 10 == 0 { 0 } else { 1 + (u / 10 + u % 10) % (n - 1) }).collect();
    let (mut uses, mut items, mut big) = (vec![], vec![], vec![]);
    for e in 0..n {
        let u: Vec<i32> = (0..t * 10).filter(|&u| ids[u] == e).map(|u| u as i32).collect();
        for (by, items) in [(32, &mut items), (64, &mut big)] {
            for (i, u) in u.chunks(by).enumerate() {
                items.push(k::Item { up: 2 * e as i32, down: 2 * e as i32 + 1, first: (uses.len() + by * i) as i32, n: u.len() as i32 });
            }
        }
        uses.extend(u);
    }
    let (ni, n64) = (items.len() as i32, big.len() as i32);
    items.extend(big);
    let mut parts = vec![];
    for half in 0..2 {
        let mut pool = vec![0u8; n * k::slot_bytes(ff)];
        pool.chunks_exact_mut(k::slot_bytes(ff)).zip(&ex).for_each(|(p, e)| k::pack_expert(&e.0, &e.1, half * ff, ff, p));
        let (dp, dx, du, di, dw) = (dev(&pool), dev(&x), dev(&uses), dev(&items), dev(&w));
        let (mut lh, mut e, mut one, mut a, mut out, mut y, mut ye) = (dev(&vec![0u32; t * 384]), dev(&vec![0i32; t]), zeros(t), dev(&vec![0u32; t * 10 * k::inner_words()]), zeros(t * 10 * 768), dev(&vec![0u32; t * 384]), dev(&vec![0i32; t]));
        unsafe {
            k::lat(dx.as_ptr(), lh.as_mut_ptr(), e.as_mut_ptr(), one.as_mut_ptr(), t as i32).unwrap();
            for _ in 0..2 { k::chunk_experts(dp.as_ptr(), di.as_ptr(), du.as_ptr(), 0, lh.as_ptr(), e.as_ptr(), one.as_ptr(), a.as_mut_ptr(), out.as_mut_ptr(), ff as i32, ni, 0, word).unwrap() }
            synchronize().unwrap();
            let (by32, plain) = (out.to_vec().unwrap(), a.to_vec().unwrap());
            let q = std::time::Instant::now();
            for _ in 0..10 { k::chunk_experts(dp.as_ptr(), di.as_ptr(), du.as_ptr(), 0, lh.as_ptr(), e.as_ptr(), one.as_ptr(), a.as_mut_ptr(), out.as_mut_ptr(), ff as i32, ni, n64, word).unwrap() }
            synchronize().unwrap();
            if k::soft() {   // the second time by lists of the inner values that are not zero (UR5K-61)
                near("outputs by lists", &out.to_vec().unwrap(), &by32, 1e-4);
                let (l, mut forms) = (a.to_vec().unwrap(), [0, 0]);
                for u in 0..uses.len() {
                    let (l, v) = (&l[u * k::inner_words()..][..k::inner_words()], &plain[u * ff / 2..][..ff / 2]);
                    for t in 0..ff / 128 {
                        let v: Vec<u32> = v[64 * t..][..64].iter().flat_map(|w| [w & 0xffff, w >> 16]).collect();
                        let some: Vec<u32> = (0..128).filter(|&c| v[c as usize] != 0).map(|c| c << 24 | v[c as usize]).collect();
                        assert_eq!(l[ff / 2 + t], some.len() as u32 | v.iter().max().unwrap() << 16, "head of use {u}, tile {t}");
                        assert!(if some.len() > 64 { l[64 * t..][..64] == plain[u * ff / 2 + 64 * t..][..64] } else { l[64 * t..][..some.len()] == some[..] }, "list of use {u}, tile {t}");
                        forms[(some.len() > 64) as usize] += 1;
                    }
                }
                println!("{} lists, {} tiles as they were", forms[0], forms[1]);
                k::narrow(Some(2));   // inputs of 8 bits (UR5K-64)
                k::chunk_experts(dp.as_ptr(), di.as_ptr(), du.as_ptr(), 0, lh.as_ptr(), e.as_ptr(), one.as_ptr(), a.as_mut_ptr(), out.as_mut_ptr(), ff as i32, ni, n64, word).unwrap();
                synchronize().unwrap();
                near("outputs with inputs of 8 bits", &out.to_vec().unwrap(), &by32, 2.5e-2);
                k::narrow(Some(0));
                k::chunk_experts(dp.as_ptr(), di.as_ptr(), du.as_ptr(), 0, lh.as_ptr(), e.as_ptr(), one.as_ptr(), a.as_mut_ptr(), out.as_mut_ptr(), ff as i32, ni, n64, word).unwrap();
            } else {
                assert!(by32 == out.to_vec().unwrap(), "outputs by 32 and by 64 uses");
            }
            assert_eq!(late.as_slice()[0], 0);
            // a slot without an expert is reported, not followed (UR5K-40)
            for (big, room) in [(0, 1021), (n64, u32::MAX)] {
                let mut wrong = pool.clone();
                far_blocks(&mut wrong, 3, room);
                let (wrong, mut spoilt) = (dev(&wrong), zeros(t * 10 * 768));
                k::chunk_experts(wrong.as_ptr(), di.as_ptr(), du.as_ptr(), 0, lh.as_ptr(), e.as_ptr(), one.as_ptr(), a.as_mut_ptr(), spoilt.as_mut_ptr(), ff as i32, ni, big, word).unwrap();
                synchronize().unwrap();
                assert_eq!(std::mem::take(&mut late.as_mut_slice()[0]), k::NO_EXPERT);
            }
            // the inner values alone, for the CPU
            let mut alone = dev(&vec![7u32; t * 10 * ff / 2]);
            k::chunk_inner(dp.as_ptr(), di.as_ptr(), du.as_ptr(), 0, lh.as_ptr(), e.as_ptr(), alone.as_mut_ptr(), ni).unwrap();
            synchronize().unwrap();
            assert!(alone.to_vec().unwrap() == plain[..t * 10 * ff / 2], "inner values alone");
            println!("{} uses in {ni} items: {:.1} us an item", uses.len(), q.elapsed().as_secs_f64() * 1e5 / ni as f64);
            k::mix(out.as_ptr(), dw.as_ptr(), y.as_mut_ptr(), ye.as_mut_ptr(), t as i32).unwrap();
            synchronize().unwrap();
            // what the CPU's experts are given
            let (mut list, mut given) = (PinnedHost::<i32>::new(uses.len()).unwrap(), PinnedHost::<f32>::new(uses.len() * 768).unwrap());
            list.as_mut_slice().copy_from_slice(&uses);
            k::hand(lh.as_ptr(), e.as_ptr(), list.as_slice().as_ptr(), given.as_mut_slice().as_mut_ptr(), uses.len(), wm_cuda::aux_stream(2).unwrap()).unwrap();
            synchronize().unwrap();
            assert!(given.as_slice().chunks(768).zip(&uses).all(|(o, &u)| *o == x[u as usize / 10 * 768..][..768]), "inputs handed to the CPU");
        }
        parts.push((y, ye));
    }
    let values = |h: &[u32], e: &[i32]| -> Vec<f32> { h.chunks(384).zip(e).flat_map(|(h, &e)| h.iter().flat_map(move |&w| [half_value(w as u16), half_value((w >> 16) as u16)].map(|v| v * (e as f32).exp2()))).collect() };
    let own: Vec<Vec<f32>> = parts.iter().map(|(y, e)| values(&y.to_vec().unwrap(), &e.to_vec().unwrap())).collect();
    let sum: Vec<f32> = own[0].iter().zip(&own[1]).map(|(a, b)| a + b).collect();
    let mut want = vec![0f32; t * 768];
    for (u, &e) in ids.iter().enumerate() {
        let row = u / 10;
        let v = r::expert(&ex[e].0, &ex[e].1, &x[row * 768..][..768]);
        want[row * 768..][..768].iter_mut().zip(v).for_each(|(y, v)| *y += v * w[u]);
    }
    near("experts of a chunk, both halves", &sum, &want, 1e-3);
    // both cards add and normalise them, each its own first: the same bits
    let norm = g.b(768, 1.5);
    let dn = dev(&norm);
    let mut rows = vec![];
    for (a, b) in [(0, 1), (1, 0)] {
        let (mut xh, mut ex) = (dev(&vec![7u32; t * 384]), dev(&vec![7i32; t]));
        unsafe { k::sums(parts[a].0.as_ptr(), parts[a].1.as_ptr(), parts[b].0.as_ptr(), parts[b].1.as_ptr(), dn.as_ptr(), xh.as_mut_ptr(), ex.as_mut_ptr(), t as i32, 1e-5).unwrap() };
        synchronize().unwrap();
        rows.push((xh.to_vec().unwrap(), ex.to_vec().unwrap()));
    }
    assert!(rows[0] == rows[1], "sums differ between the cards");
    let at = |r: usize, c: usize| ((r / 8 * 24 + c / 32) * 32 + r % 8 * 4 + c % 8 / 2) * 4 + c % 32 / 8;
    let got: Vec<f32> = (0..t * 768).map(|i| { let (r, c) = (i / 768, i % 768); half_value((rows[0].0[at(r, c)] >> (16 * (c % 2))) as u16) * (rows[0].1[r] as f32).exp2() }).collect();
    near("their sum, normalised", &got, &sum.chunks(768).flat_map(|x| r::rms_norm(x, &norm, 1e-5)).collect::<Vec<_>>(), ROUNDED);
}
/// Half slots that change places inside the pool.
#[test]
fn halves_move() {
    let Some(mut g) = start(8) else { return };
    let (ff, n) = (2048usize, 40usize);
    let half = k::slot_bytes(ff) / 2;
    let mut want: Vec<u8> = (0..n * half).map(|_| g.u() as u8).collect();
    let mut pool = dev(&want);
    // the odd ones into the even ones
    let mut pairs = PinnedHost::<i32>::new(n).unwrap();
    for (i, p) in pairs.as_mut_slice().chunks_exact_mut(2).enumerate() {
        p.copy_from_slice(&[2 * i as i32 + 1, 2 * ((i * 7) % (n / 2)) as i32]);
        want.copy_within((2 * i + 1) * half..(2 * i + 2) * half, 2 * ((i * 7) % (n / 2)) * half);
    }
    unsafe { k::shift(pool.as_mut_ptr(), pairs.as_slice().as_ptr(), n as i32 / 2, ff as i32).unwrap() };
    synchronize().unwrap();
    assert!(pool.to_vec().unwrap() == want);
}
/// An f16's value.
fn half_value(h: u16) -> f32 {
    f32::from_bits((h as u32 & 0x7fff) << 13 | (h as u32 >> 15) << 31) * 112f32.exp2()
}

/// Rows of 16-bit values in the order products take them: BF16, f16 with an exponent a row, or f16 times 64.
enum As<'a> {
    Bf,
    Rows(&'a [i32]),
    Square,
}
fn plain(x: &[u32], how: As, k: usize, t: usize) -> Vec<f32> {
    let at = |r: usize, c: usize| ((r / 8 * (k / 32) + c / 32) * 32 + r % 8 * 4 + c % 8 / 2) * 4 + c % 32 / 8;
    let value = |r: usize, h: u16| match how {
        As::Bf => f32::from_bits((h as u32) << 16),
        As::Rows(ex) => half_value(h) * (ex[r] as f32).exp2(),
        As::Square => half_value(h) / 64.0,
    };
    (0..t * k).map(|i| value(i / k, (x[at(i / k, i % k)] >> (16 * (i % k % 2))) as u16)).collect()
}
/// What lies between two phases of a chunk (NM88): 16-bit products of one matrix or both cards' halves, the pass over the streams, and the norms that end in rows.
#[test]
fn between_two_phases() {
    let Some(mut g) = start(8) else { return };
    if !k::chunks() {
        return;
    }
    const D: usize = r::DIM;
    let words = |k: usize, t: usize| dev(&vec![0x7fc0_7fc0u32; t.next_multiple_of(8) * k / 2]);
    let exps = |t: usize| dev(&vec![99i32; t.next_multiple_of(8)]);
    for (rows, kk, t, square) in [(D, 768usize, 130usize, false), (D, 2048, 64, false), (2048, D, 77, true), (6144, D, 5, true)] {
        // the halves' rows differ in size, as the cards' inputs do
        let half = |g: &mut Rng| {
            let w: Vec<f32> = (0..rows).flat_map(|_| { let a = 0.02 * g.f(3.0).exp2(); g.b(kk, a) }).collect();
            let x: Vec<f32> = (0..t).flat_map(|_| { let a = g.f(4.0).exp2(); g.b(kk, a) }).collect();
            let m = k::Mat::new(&u16s(&w), kk).unwrap();
            let (mut dn, mut xh, mut ex) = (dev(&vec![0u32; m.dense_words()]), words(kk, t), exps(t));
            unsafe { k::rows(dev(&x).as_ptr(), kk, xh.as_mut_ptr(), ex.as_mut_ptr(), kk, t).unwrap() };
            let mut fix = dev(&vec![0u32; 1]);
            let d = unsafe { m.unpack(dn.as_mut_ptr(), fix.as_mut_ptr()).unwrap() };
            synchronize().unwrap();
            let y: Vec<f64> = x.chunks(kk).flat_map(|x| w.chunks(kk).map(|w| w.iter().zip(x).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>()).collect::<Vec<_>>()).collect();
            (d, xh, ex, y, dn)
        };
        // matrices of 8 bits: the same as `mul` of both halves, added and rounded; inputs of 8 bits err more
        if kk % 256 == 0 {
            let w: Vec<Vec<f32>> = (0..2).map(|_| (0..rows).flat_map(|_| { let a = 0.02 * g.f(3.0).exp2(); g.b(kk, a) }).collect()).collect();
            let m: Vec<_> = w.iter().map(|w| k::Mat::new8(&u16s(w), kk).unwrap()).collect();
            let x: Vec<f32> = (0..t).flat_map(|_| { let a = g.f(4.0).exp2(); g.b(kk, a) }).collect();
            let mut own: Vec<_> = m.iter().map(|m| (dev(&vec![0u32; m.dense_words().max(1)]), dev(&vec![0u32; k::fixed_words(kk, t)]), words(kk, t), exps(t), zeros(t * rows))).collect();
            let mut parts = vec![];
            for (m, o) in m.iter().zip(&mut own) {
                unsafe {
                    let d = m.unpack(o.0.as_mut_ptr(), o.1.as_mut_ptr()).unwrap();
                    k::rows(dev(&x).as_ptr(), kk, o.2.as_mut_ptr(), o.3.as_mut_ptr(), kk, t).unwrap();
                    synchronize().unwrap();
                    k::mul(d, o.2.as_ptr(), o.3.as_ptr(), o.4.as_mut_ptr(), rows, t, false).unwrap();
                    synchronize().unwrap();
                    parts.push((d, k::Rows { x: o.2.as_mut_ptr(), ex: o.3.as_mut_ptr() }));
                }
            }
            let sums: Vec<Vec<f32>> = own.iter().map(|o| o.4.to_vec().unwrap()).collect();
            for (n, bytes) in [(1, 0), (2, 0), (1, 1), (2, 1)] {
                if square && n == 2 { continue }
                let mut y = words(rows, t);
                k::narrow(Some(bytes));
                unsafe { k::mul16(&parts[..n], y.as_mut_ptr(), t, square).unwrap() };
                synchronize().unwrap();
                k::narrow(Some(0));
                let want: Vec<f32> = (0..t * rows).map(|i| { let s = sums[..n].iter().map(|v| v[i]).sum::<f32>(); if square { r::relu2(r::bf(s), false) } else { r::bf(s) } }).collect();
                near(&format!("8-bit {rows} x {kk}, {n} halves, inputs of {} bits", 16 >> bytes), &plain(&y.to_vec().unwrap(), if square { As::Square } else { As::Bf }, rows, t), &want, if bytes == 1 && k::soft() { 2.5e-2 } else { 5e-3 });
            }
        }
        let mut h = [half(&mut g), half(&mut g)];
        let parts: Vec<_> = h.iter_mut().map(|h| (h.0, k::Rows { x: h.1.as_mut_ptr(), ex: h.2.as_mut_ptr() })).collect();
        for n in 1..=2 - square as usize {
            let mut y = words(rows, t);
            unsafe { k::mul16(&parts[..n], y.as_mut_ptr(), t, square).unwrap() };
            synchronize().unwrap();
            let want: Vec<f32> = (0..t * rows).map(|i| { let s = h[..n].iter().map(|h| h.3[i]).sum::<f64>() as f32; if square { r::relu2(r::bf(s), false) } else { r::bf(s) } }).collect();
            let y = y.to_vec().unwrap();
            near(&format!("16 bits of {rows} x {kk}, {n} halves{}", if square { ", squared" } else { "" }), &plain(&y, if square { As::Square } else { As::Bf }, rows, t), &want, 1e-3);
            // rows up to a multiple of 8 are zero: the next product takes them
            let at = |r: usize, c: usize| ((r / 8 * (rows / 32) + c / 32) * 32 + r % 8 * 4 + c % 8 / 2) * 4 + c % 32 / 8;
            assert!((t..t.next_multiple_of(8)).all(|r| (0..rows).step_by(2).all(|c| y[at(r, c)] & 0x7fff_7fff == 0)), "rows behind the last");
        }
    }

    let t = 21;
    let (h, a, b) = (g.v(t * 3 * D, 2.0), g.b(t * D, 1.0), g.b(t * D, 3.0));
    let (keep, wr) = (g.v(3, 1.0), g.v(3, 1.0));
    let looks: Vec<(Vec<f32>, Vec<f32>)> = (0..2).map(|_| (g.v(3, 1.0), g.b(D, 1.5))).collect();
    let bf_rows = |x: &[f32]| {
        let mut o = vec![0u32; t.next_multiple_of(8) * D / 2];
        x.iter().enumerate().for_each(|(i, v)| { let (r, c) = (i / D, i % D); o[((r / 8 * (D / 32) + c / 32) * 32 + r % 8 * 4 + c % 8 / 2) * 4 + c % 32 / 8] |= v.to_bits() >> 16 << (16 * (c % 2)) });
        o
    };
    let (dk, dw) = (dev(&keep), dev(&wr));
    let dl: Vec<_> = looks.iter().map(|l| (dev(&l.0), dev(&l.1))).collect();
    for (n, m) in [(0usize, 1usize), (0, 2), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)] {
        // the first term lies where the first reader's rows go, as in the engine
        let (mut dh, mut one, two) = (dev(&h), dev(&bf_rows(&a)), dev(&bf_rows(&b)));
        let (mut other, mut ex) = (words(D, t), [exps(t), exps(t)]);
        let terms = [one.as_ptr(), two.as_ptr()];
        let to = [one.as_mut_ptr(), other.as_mut_ptr()];
        let l: Vec<_> = (0..m).map(|i| k::Look { read: dl[i].0.as_ptr(), norm: dl[i].1.as_ptr(), to: k::Rows { x: to[i], ex: ex[i].as_mut_ptr() } }).collect();
        unsafe { k::turn(dh.as_mut_ptr(), &terms[..n], dk.as_ptr(), dw.as_ptr(), &l, t, 1e-5).unwrap() };
        synchronize().unwrap();
        let want: Vec<f32> = (0..t * 3 * D).map(|i| {
            let (row, s, c) = (i / (3 * D), i / D % 3, i % D);
            let v = if n > 0 { h[i].mul_add(keep[s], wr[s] * a[row * D + c]) } else { h[i] };
            if n > 1 { v + wr[s] * b[row * D + c] } else { v }
        }).collect();
        assert_eq!(dh.to_vec().unwrap(), want, "{n} terms into the streams are exact");
        for (i, y) in [&one, &other].into_iter().enumerate().take(m) {
            let e = ex[i].to_vec().unwrap();
            let got = plain(&y.to_vec().unwrap(), As::Rows(&e), D, t);
            near(&format!("{n} terms, reader {i}"), &got, &want.chunks(3 * D).flat_map(|h| r::read(h, &looks[i].0, &looks[i].1)).collect::<Vec<_>>(), ROUNDED);
            assert!(e[t..].iter().all(|&e| e == 0) && plain(&y.to_vec().unwrap(), As::Bf, D, t.next_multiple_of(8))[t * D..].iter().all(|v| *v == 0.0), "rows behind the last");
        }
    }

    let (w, c) = (&looks[0].1, g.b(D, 0.5));
    let (dn, dc) = (&dl[0].1, dev(&c));
    let get = |x: &DeviceBuffer<u32>, e: &DeviceBuffer<i32>| plain(&x.to_vec().unwrap(), As::Rows(&e.to_vec().unwrap()), D, t);
    let want: Vec<f32> = a.chunks(D).flat_map(|x| r::rms_norm(x, w, 1e-5)).collect();
    let (df, dp) = (dev(&a), dev(&bf_rows(&a)));
    for (x, packed) in [(df.as_ptr(), false), (dp.as_ptr().cast(), true)] {
        let (mut o, mut e) = (words(D, t), exps(t));
        unsafe { k::rms16(x, packed, dn.as_ptr(), k::Rows { x: o.as_mut_ptr(), ex: e.as_mut_ptr() }, t, 1e-5).unwrap() };
        synchronize().unwrap();
        near(&format!("rms to rows, packed {packed}"), &get(&o, &e), &want, ROUNDED);
    }
    let (mut x, mut ex) = ([words(D, t), words(D, t), words(D, t)], [exps(t), exps(t), exps(t)]);
    let at = [0, 1, 2].map(|i| k::Rows { x: x[i].as_mut_ptr(), ex: ex[i].as_mut_ptr() });
    unsafe {
        k::rows(dev(&a).as_ptr(), D, at[0].x, at[0].ex, D, t).unwrap();
        k::rows(dev(&b).as_ptr(), D, at[1].x, at[1].ex, D, t).unwrap();
        k::ln_rows(at[0], dn.as_ptr(), dc.as_ptr(), at[2], t, 1e-6).unwrap();
    }
    synchronize().unwrap();
    near("layer norm to rows", &get(&x[2], &ex[2]), &a.chunks(D).flat_map(|x| r::layer_norm(x, w, &c)).collect::<Vec<_>>(), ROUNDED);
    let sums = [(0, 1), (1, 0)].map(|(i, j)| {
        let mut o = words(D, t);
        unsafe { k::add_rows(at[i], at[j], o.as_mut_ptr(), t).unwrap() };
        synchronize().unwrap();
        o.to_vec().unwrap()
    });
    assert!(sums[0] == sums[1], "sums differ between the cards");
    near("both cards' addends", &plain(&sums[0], As::Bf, D, t), &a.iter().zip(&b).map(|(a, b)| r::bf(a + b)).collect::<Vec<_>>(), 1e-3);
}
