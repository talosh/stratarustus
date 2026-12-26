//! The CPU's part of short additions (`nemo/bulk.rs`) without the cards: layers of jobs as a session has them, on experts copied into small and into huge pages.
//! bulk_bench FILE [LAYERS]   FILE: the packed experts (WM_NEMO_KEEP). WM_MIX=WHOLE:ROWS:PARTS:ROWS (26:1.5:46:2.5), WM_THREADS=12
use std::time::Instant;
use wm_engine::nemo::{bulk::{Bulk, Gate, Given, Job}, pool::EXPERT};
use wm_ref::nemo::{INTER, LATENT};
fn var(n: &str, d: &str) -> Vec<f64> {
    std::env::var(n).unwrap_or(d.into()).split(':').map(|v| v.parse().unwrap()).collect()
}
fn main() {
    use std::os::fd::AsRawFd;
    let mut a = std::env::args().skip(1);
    let file = std::fs::File::open(a.next().expect("FILE")).unwrap();
    let layers: usize = a.next().map_or(200, |v| v.parse().unwrap());
    extern "C" {
        fn mmap(p: *mut u8, n: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
        fn madvise(p: *mut u8, n: usize, advice: i32) -> i32;
    }
    let len = file.metadata().unwrap().len() as usize;
    let p = unsafe { mmap(std::ptr::null_mut(), len, 1, 1, file.as_raw_fd(), 0) };
    assert!(p as isize != -1);
    let n = 4000.min(len / EXPERT);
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
    let mut r = move || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (s >> 33) as usize };
    let mix = var("WM_MIX", "26:1.5:46:2.5");
    let x: Vec<f32> = (0..1024 * LATENT).map(|_| wm_ref::nemo::bf((r() % 2001) as f32 / 1000.0 - 1.0)).collect();
    // one inner value in seven is not zero: f16 bits of about 64
    let h: Vec<u16> = (0..1024 * INTER / 2).map(|_| if r() % 7 == 0 { 0x5400 + (r() % 1024) as u16 } else { 0 }).collect();
    let mut y = vec![0f32; 4096 * LATENT];
    let threads = var("WM_THREADS", "12")[0] as usize;
    for (name, advice) in [("small pages", 15), ("huge pages", 14)] {
        let q = copy(advice);
        let b = Bulk::new(threads);
        for (what, whole, parts) in [("both", mix[0], mix[2]), ("whole ones", mix[0], 0.0), ("W2 alone", 0.0, mix[2])] {
            let (mut ms, mut rows) = (vec![], 0);
            for _ in 0..layers {
                let (mut jobs, mut at) = (vec![], 0);
                let gate = Gate::open();
                for i in 0..(whole + parts) as usize {
                    let (inner, mean) = (i >= whole as usize, if i < whole as usize { mix[1] } else { mix[3] });
                    // the largest first
                    let frac = (i - if inner { whole as usize } else { 0 }) as f64 / if inner { parts } else { whole };
                    let k = ((2.0 * mean - 1.0) * (1.0 - frac) + 1.0 * frac + 0.5).max(1.0) as usize;
                    let w = unsafe { q.add(r() % n * EXPERT) };
                    let from = r() % 512;
                    let x = if inner { Given::Inner(k, [h[from * INTER / 2..].as_ptr(), h[(from + 64) * INTER / 2..].as_ptr()], gate.clone()) } else { Given::Latents((0..k).map(|u| x[(from + u) * LATENT..].as_ptr()).collect()) };
                    jobs.push(Job { w, x, y: unsafe { y.as_mut_ptr().add(at * LATENT) } });
                    at += k;
                }
                rows += at;
                let t = Instant::now();
                unsafe { b.start(jobs) };
                b.finish();
                ms.push(t.elapsed().as_secs_f64() * 1e3);
                std::thread::sleep(std::time::Duration::from_micros(1200));
            }
            ms.sort_by(f64::total_cmp);
            println!("{name}, {what}: {:.2} ms a layer (median), {:.2} mean, {:.0} rows", ms[layers / 2], ms.iter().sum::<f64>() / layers as f64, rows as f64 / layers as f64);
        }
    }
}
