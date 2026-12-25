//! Time of the CPU's expert calls by number of experts, on 2400 packed experts from `WM_NEMO_KEEP`'s file in small or huge pages: pool_bench FILE [threads,..]
use std::time::Instant;
use wm_engine::nemo::pool::{Pool, EXPERT};
use wm_ref::nemo::LATENT;

fn main() {
    let mut a = std::env::args().skip(1);
    let file = std::fs::File::open(a.next().expect("FILE")).unwrap();
    let threads: Vec<usize> = a.next().map_or(vec![12], |v| v.split(',').map(|v| v.parse().unwrap()).collect());
    use std::os::fd::AsRawFd;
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
        std::thread::scope(|t| (0..12).for_each(|i| { let (p, q) = (p as usize, q as usize); t.spawn(move || for x in (i..n).step_by(12) { std::ptr::copy_nonoverlapping((p + x * EXPERT) as *const u8, (q + x * EXPERT) as *mut u8, EXPERT) }); }));
        q as *const u8
    };
    let mut s = 7u64;
    let mut r = || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (s >> 33) as usize };
    let x: Vec<f32> = (0..LATENT).map(|_| wm_ref::nemo::bf((r() % 2001) as f32 / 1000.0 - 1.0)).collect();
    let mut y = vec![0f32; LATENT];
    for (name, p) in [("small pages", copy(15)), ("huge pages", copy(14))] { for &t in &threads {
        let mut pool = Pool::new(t);
        let mut line = format!("{name}, {t} threads, us a call:");
        for k in [1usize, 2, 3, 4, 6, 8] {
            let mut v: Vec<f64> = (0..150).map(|_| {
                let mut ex: Vec<_> = (0..k).map(|_| (unsafe { p.add(r() % n * EXPERT) }, 0.1f32, 0usize)).collect();
                let t = Instant::now();
                unsafe { pool.experts(&mut ex, &x, &mut y) };
                let d = t.elapsed().as_secs_f64() * 1e6;
                // the pause between two layers
                let q = Instant::now();
                while q.elapsed().as_micros() < 200 { std::hint::spin_loop() }
                d
            }).collect();
            v.sort_by(f64::total_cmp);
            line += &format!("  {k}: {:.0}", v[75]);
        }
        println!("{line}");
    } }
}
