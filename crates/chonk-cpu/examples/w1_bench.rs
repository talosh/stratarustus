//! Speed of an expert's first half on the CPU: cycles per 32 weights out of the caches, and GB/s of 12 threads out of RAM, by number of rows. w1_bench FILE (WM_NEMO_KEEP)
use chonk_cpu::{cols, exps, mx_rows_dealt};
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::time::Instant;
const W1: usize = cols::COLS * cols::COL + 2 * exps::INFO;
const EXPERT: usize = W1 + cols::BYTES;
fn main() {
    use std::os::fd::AsRawFd;
    let file = std::fs::File::open(std::env::args().nth(1).expect("FILE")).unwrap();
    extern "C" {
        fn mmap(p: *mut u8, n: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
        fn madvise(p: *mut u8, n: usize, advice: i32) -> i32;
    }
    let n = 3000;
    let p = unsafe { mmap(std::ptr::null_mut(), n * EXPERT, 1, 1, file.as_raw_fd(), 0) } as usize;
    let q = unsafe {
        let size = (n * EXPERT).next_multiple_of(2 << 20) + (2 << 20);
        let q = mmap(std::ptr::null_mut(), size, 3, 0x22, -1, 0);
        let q = q.add(q.align_offset(2 << 20));
        madvise(q, size - (2 << 20), 14);
        q as usize
    };
    std::thread::scope(|t| (0..12).for_each(|i| { t.spawn(move || (i..n).step_by(12).for_each(|x| unsafe { std::ptr::copy_nonoverlapping((p + x * EXPERT) as *const u8, (q + x * EXPERT) as *mut u8, EXPERT) })); }));
    let mut s = 7u64;
    let mut r = move || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (s >> 33) as usize };
    let x: Vec<f32> = (0..8 * 768).map(|_| (r() % 2001) as f32 / 1000.0 - 1.0).collect();
    let xs: Vec<*const f32> = (0..8).map(|i| x[i * 768..].as_ptr()).collect();
    let hz = 3.46e9;
    for m in [1usize, 2, 3, 4, 8] {
        let mut out = vec![vec![0f32; 4096]; m];
        let outs: Vec<*mut f32> = out.iter_mut().map(|o| o.as_mut_ptr()).collect();
        let mut line = format!("{m} rows:");
        for rows in [32usize, 384] {
            let reps = 200 * 384 / rows;
            let run = |k: usize| (0..k).for_each(|_| unsafe { mx_rows_dealt(q as *const u8, (0, rows, rows, rows), &xs[..m], &outs) });
            run(10);
            let t = Instant::now();
            run(reps);
            let d = t.elapsed().as_secs_f64();
            line += &format!("  {} K: {:.1} cycles per 32 weights and row", rows * 384 / 1024, d * hz / (reps * rows * 24 * m) as f64);
        }
        for threads in [1usize, 6, 12] {
            let (at, jobs) = (AtomicUsize::new(0), 100 * threads);
            let order: Vec<usize> = (0..jobs).map(|_| r() % n).collect();
            let t = Instant::now();
            std::thread::scope(|s| (0..threads).for_each(|_| {
                let (at, order, x) = (&at, &order, &x);
                s.spawn(move || {
                    let xs: Vec<*const f32> = (0..m).map(|i| x[i * 768..].as_ptr()).collect();
                    let mut out = vec![vec![0f32; 4096]; m];
                    let outs: Vec<*mut f32> = out.iter_mut().map(|o| o.as_mut_ptr()).collect();
                    while let Some(&e) = order.get(at.fetch_add(1, Relaxed)) { unsafe { mx_rows_dealt((q + e * EXPERT) as *const u8, (0, 4096, 4096, 4096), &xs, &outs) } }
                });
            }));
            let d = t.elapsed().as_secs_f64();
            line += &format!("; {threads} threads from RAM: {:.1} GB/s, {:.2} ms each", (jobs * W1) as f64 / d / 1e9, d * threads as f64 / jobs as f64 * 1e3);
        }
        println!("{line}");
    }
}
