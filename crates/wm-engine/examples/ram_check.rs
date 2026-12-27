//! How fast all threads together read the packed experts in WM_NEMO_KEEP's file (NM111), and how fast if all of it were as its fast units: ram_check FILE [THREADS]. Makes sense only
//! while nothing else works on the machine. An engine that starts moves slow units to faster places by itself.
use wm_engine::nemo::ram::{fast, mean, times, UNIT};
fn main() {
    use std::os::fd::AsRawFd;
    let a: Vec<String> = std::env::args().skip(1).collect();
    let file = std::fs::File::open(&a[0]).unwrap();
    let t = a.get(1).and_then(|v| v.parse().ok()).unwrap_or(std::thread::available_parallelism().map_or(12, |c| c.get() / 2));
    let len = file.metadata().unwrap().len() as usize;
    extern "C" {
        fn mmap(p: *mut u8, n: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    }
    let p = unsafe { mmap(std::ptr::null_mut(), len, 1, 1, file.as_raw_fd(), 0) };
    assert!(p as isize != -1);
    let at: Vec<usize> = (0..len / UNIT).map(|k| p as usize + k * UNIT).collect();
    let mut us = unsafe { times(&at, t, 2) };
    let (m, f) = (mean(&us), fast(&us));
    us.sort_by(f32::total_cmp);
    let q = |p: usize| us[(us.len() - 1) * p / 100];
    println!("{:.1} GB; us for 128 KB: mean {m:.2}, the fastest 1 / 10 / 50 / 70 / 80 / 90 / 99 %: {:.1} {:.1} {:.1} {:.1} {:.1} {:.1} {:.1}; if all were as the fast ones: {f:.2}", len as f64 / 1e9, q(1), q(10), q(50), q(70), q(80), q(90), q(99));
}
