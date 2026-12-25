//! Speed of one expert's W2 by rows and by columns, and of W1, cold from RAM on 12 threads.   cols_bench [density %, ...]
//! 3 GiB of random weights are walked, so no expert is in a cache; interleaved rounds, medians.
use chonk_cpu::cols;
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::time::Instant;
const T: usize = 12;
const M: usize = 1_671_168; // bytes of either matrix
struct Spin { go: AtomicUsize, done: AtomicUsize }
fn main() {
    let dens: Vec<u32> = std::env::args().skip(1).map(|a| a.parse().unwrap()).collect();
    let dens = if dens.is_empty() { vec![5, 10, 20, 30, 50, 100] } else { dens };
    let n = 1800;
    let mut buf = vec![0u8; n * M + 64];
    let off = buf.as_ptr().align_offset(64);
    let base = &mut buf[off..off + n * M];
    let mut s = 1u64;
    let mut block = vec![0u8; M];
    block.iter_mut().for_each(|b| { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); *b = (s >> 40) as u8 });
    block[cols::COLS * cols::COL..].iter_mut().for_each(|b| *b = 118 + *b % 6);
    base.chunks_mut(M).for_each(|c| c.copy_from_slice(&block));
    let p = base.as_ptr() as usize;
    let (x, a): (Vec<f32>, Vec<Vec<f32>>) = {
        let mut r = |m: u32| { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (s >> 33) as u32 % m };
        ((0..768).map(|_| r(2000) as f32 * 0.001 - 1.0).collect(), dens.iter().map(|&d| (0..4096).map(|_| if r(100) < d { r(1000) as f32 * 0.01 + 0.01 } else { 0.0 }).collect()).collect())
    };
    let jobs = 1 + 2 * dens.len(); // 0: W1; then per density by rows, by columns
    let (sp, at) = (Spin { go: AtomicUsize::new(0), done: AtomicUsize::new(0) }, AtomicUsize::new(0));
    let kind = AtomicUsize::new(0);
    let work = |t: usize, k: usize, e: usize| unsafe {
        let w = (p + e * M) as *const u8;
        if k == 0 {
            let (r0, n) = (4096 / T * t / 8 * 8, 4096 / T / 8 * 8 + 8);
            let mut o = [0f32; 512];
            let (xs, os) = (x.as_ptr(), o.as_mut_ptr());
            chonk_cpu::chonk_mx_rows(w.add(r0 * 384), w.add(4096 * 384 + r0 * 24), 768, n.min(4096 - r0) as i32, &xs, 1, &os);
            std::hint::black_box(&o);
        } else if k % 2 == 1 {
            let mut o = [0f32; 64];
            let (xs, os) = (a[k / 2].as_ptr(), o.as_mut_ptr());
            let r0 = 64 * t;
            chonk_cpu::chonk_mx_rows(w.add(r0 * 2048), w.add(768 * 2048 + r0 * 128), 4096, 64, &xs, 1, &os);
            std::hint::black_box(&o);
        } else {
            let mut y = [0f32; cols::ROWS];
            cols::add_groups(w, (&a[k / 2 - 1][..]).try_into().unwrap(), 128 * t / T, 128 * (t + 1) / T, &mut y);
            std::hint::black_box(&y);
        }
    };
    let mut us: Vec<Vec<f64>> = vec![vec![]; jobs];
    std::thread::scope(|sc| {
        for t in 1..T {
            let (sp, at, kind, work) = (&sp, &at, &kind, &work);
            sc.spawn(move || { let mut seen = 0; loop {
                while sp.go.load(Acquire) == seen { std::hint::spin_loop() }
                seen += 1;
                let k = kind.load(Relaxed);
                if k == usize::MAX { return }
                work(t, k, at.load(Relaxed));
                sp.done.fetch_add(1, AcqRel);
            } });
        }
        let mut e = 0;
        for round in 0..150 * jobs {
            let k = round % jobs;
            e = (e + 7) % n;
            kind.store(k, Relaxed); at.store(e, Relaxed); sp.done.store(0, Relaxed);
            let t0 = Instant::now();
            sp.go.fetch_add(1, AcqRel);
            work(0, k, e);
            while sp.done.load(Acquire) < T - 1 { std::hint::spin_loop() }
            us[k].push(t0.elapsed().as_secs_f64() * 1e6);
        }
        kind.store(usize::MAX, Relaxed); sp.go.fetch_add(1, AcqRel);
    });
    let med = |v: &mut Vec<f64>| { v.sort_by(f64::total_cmp); v[v.len() / 2] };
    println!("W1, all rows: {:.0} us", med(&mut us[0]));
    for (i, d) in dens.iter().enumerate() {
        println!("W2 at {d:3} % non-zero: by rows {:4.0} us, by columns {:4.0} us", med(&mut us[1 + 2 * i]), med(&mut us[2 + 2 * i]));
    }
}
