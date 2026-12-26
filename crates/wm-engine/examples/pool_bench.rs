//! Time of the CPU's expert calls by number of experts, on 2400 packed experts from `WM_NEMO_KEEP`'s file in small or huge pages: pool_bench FILE [threads,..]
//! WM_K=1,4: only these numbers of second halves, small pages; WM_DELAY=US: their inner values come so long after the call; WM_KNOWN=0..100: percentage of an expert's
//! active columns that were active at its last use; WM_ACTIVE=5: one in so many is active. Runs differ by up to 30 % with where in RAM the copy lands (HARDWARE.md).
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::time::Instant;
use wm_cuda::nemo::{RECORD, RECORDS};
use wm_engine::nemo::pool::{records, Pool, EXPERT};
use wm_ref::nemo::LATENT;

#[repr(C, align(64))]
struct Al([u32; RECORDS * RECORD]);

fn var(n: &str, d: f64) -> f64 {
    std::env::var(n).ok().map_or(d, |v| v.parse().unwrap())
}
fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}
fn pause(us: f64) {
    let t = Instant::now();
    while t.elapsed().as_secs_f64() * 1e6 < us {
        std::hint::spin_loop()
    }
}
fn main() {
    use std::os::fd::AsRawFd;
    let mut a = std::env::args().skip(1);
    let file = std::fs::File::open(a.next().expect("FILE")).unwrap();
    let threads: Vec<usize> = a.next().map_or(vec![12], |v| v.split(',').map(|v| v.parse().unwrap()).collect());
    extern "C" {
        fn mmap(p: *mut u8, n: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
        fn madvise(p: *mut u8, n: usize, advice: i32) -> i32;
    }
    let len = file.metadata().unwrap().len() as usize;
    let p = unsafe { mmap(std::ptr::null_mut(), len, 1, 1, file.as_raw_fd(), 0) };
    assert!(p as isize != -1);
    let n = 2400.min(len / EXPERT);
    // copies in small pages, then in huge ones (MADV_NOHUGEPAGE 15, MADV_HUGEPAGE 14)
    let copy = |advice: i32| unsafe {
        let size = (n * EXPERT).next_multiple_of(2 << 20) + (2 << 20);
        let q = mmap(std::ptr::null_mut(), size, 3, 0x22, -1, 0);
        let q = q.add(q.align_offset(2 << 20));
        madvise(q, size - (2 << 20), advice);
        let (from, to) = (p as usize, q as usize);
        std::thread::scope(|t| (0..12).for_each(|i| { t.spawn(move || (i..n).step_by(12).for_each(|x| std::ptr::copy_nonoverlapping((from + x * EXPERT) as *const u8, (to + x * EXPERT) as *mut u8, EXPERT))); }));
        q as *const u8
    };
    let mut s = 7u64;
    let mut r = || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (s >> 33) as usize };
    let x: Vec<f32> = (0..LATENT).map(|_| wm_ref::nemo::bf((r() % 2001) as f32 / 1000.0 - 1.0)).collect();
    let (delay, known, active) = (var("WM_DELAY", 0.0), var("WM_KNOWN", 0.0), var("WM_ACTIVE", 5.0));
    let only: Option<Vec<usize>> = std::env::var("WM_K").ok().map(|v| v.split(',').map(|v| v.parse().unwrap()).collect());
    let mut y = vec![0f32; LATENT];
    for (name, advice) in [("small pages", 15), ("huge pages", 14)].into_iter().take(if only.is_some() { 1 } else { 2 }) {
        let p = copy(advice);
        for &t in &threads {
            let mut pool = unsafe { Pool::over(t, p, n) };
            let mut line = format!("{name}, {t} threads, us a call: ");
            for k in [1usize, 2, 3, 4, 6, 8].into_iter().filter(|_| only.is_none()) {
                let v = (0..150).map(|_| {
                    let ex: Vec<_> = (0..k).map(|_| (unsafe { p.add(r() % n * EXPERT) }, 0.1f32, 0usize)).collect();
                    let t = Instant::now();
                    unsafe { pool.experts(&ex, &x, &mut y) };
                    let d = t.elapsed().as_secs_f64() * 1e6;
                    pause(200.0); // between two layers
                    d
                });
                line += &format!(" {k}: {:.0} ", median(v.collect()));
            }
            // second halves alone
            let new = || -> Vec<Box<Al>> { (0..16).map(|_| Box::new(Al([!0; RECORDS * RECORD]))).collect() };
            let (mut recs, mut src) = (new(), new());
            // the inner values an expert had last
            let mut last: Vec<Vec<f32>> = vec![vec![]; n];
            let to: Vec<usize> = recs.iter_mut().map(|r| r.0.as_mut_ptr() as usize).collect();
            let (to2, from): (_, Vec<usize>) = (to.clone(), src.iter_mut().map(|r| r.0.as_mut_ptr() as usize).collect());
            // the "card": writes the first `k` records past the caches once asked to; (asked, done)
            let ask = std::sync::Arc::new((AtomicUsize::new(0), AtomicUsize::new(0)));
            let tell = ask.clone();
            let card = std::thread::spawn(move || loop {
                use std::arch::x86_64::*;
                match tell.0.load(Acquire) {
                    0 => std::hint::spin_loop(),
                    k if k > 16 => return,
                    k => {
                        pause(delay);
                        for (to, from) in to2.iter().zip(&from).take(k) {
                            (0..RECORDS * RECORD / 4).for_each(|p| unsafe { _mm_stream_si128((*to as *mut __m128i).add(p), _mm_load_si128((*from as *const __m128i).add(p))) });
                        }
                        unsafe { _mm_sfence() };
                        tell.0.store(0, Release);
                        tell.1.fetch_add(1, Release);
                    }
                }
            });
            line += "  second halves only:";
            for k in only.clone().unwrap_or(vec![1, 2, 3, 4, 6, 8, 12]) {
                let v = (0..600).map(|_| {
                    // few different ones, so that most have been used before
                    let mut xs: Vec<usize> = vec![];
                    while xs.len() < k { let x = r() % 600; if !xs.contains(&x) { xs.push(x) } }
                    for (j, &x) in xs.iter().enumerate() {
                        let now: Vec<f32> = (0..4096).map(|c| {
                            let share = match last[x].get(c) { None => 1.0 / active, Some(v) if *v != 0.0 => known / 100.0, _ => (1.0 - known / 100.0) / (active - 1.0) };
                            if ((r() % 10000) as f64) < share * 10000.0 { wm_ref::nemo::bf((r() % 1000) as f32 / 1000.0 + 0.001) } else { 0.0 }
                        }).collect();
                        records(&now, 7, &mut src[j].0);
                        last[x] = now;
                    }
                    let ex: Vec<_> = xs.iter().enumerate().map(|(j, &x)| (unsafe { p.add(x * EXPERT) }, 0.1f32, 0usize, to[j] as *mut u32)).collect();
                    let c = ask.1.load(Acquire);
                    let t = Instant::now();
                    ask.0.store(k, Release);
                    assert!(unsafe { pool.mixed(&ex, 7, &x, &mut y) });
                    let d = t.elapsed().as_secs_f64() * 1e6;
                    while ask.1.load(Acquire) == c { std::hint::spin_loop() }
                    d
                });
                line += &format!("  {k}: {:.1}", median(v.skip(200).collect()));
            }
            ask.0.store(17, Release);
            card.join().unwrap();
            println!("{line}");
        }
    }
}
