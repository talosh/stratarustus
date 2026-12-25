//! The CPU's part of the expert tier: experts that are not in VRAM, computed from their copy in RAM by a fixed set of threads.
//!
//! Each expert's inner rows are cut into one range per thread, then its W2 columns into one range per thread; every thread sums into its own output and the caller
//! adds those in thread order, so the result does not depend on timing. Threads spin between calls (a token brings a call every few hundred microseconds) and
//! park after `IDLE` without one.
use chonk_cpu::{cols, mx_rows};
use std::arch::x86_64::{_mm_loadu_si128, _mm_prefetch, _mm_store_si128, _MM_HINT_T0};
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};
use std::sync::Arc;
use std::time::{Duration, Instant};
use wm_cuda::nemo::{inner, RECORD};
use wm_ref::nemo::{relu2, INTER, LATENT, TOP};

/// An expert in RAM: W1 codes [4096][384], exponents [4096][24], then W2 as `cols` has it.
pub const W1: usize = INTER * (LATENT / 2 + LATENT / 32);
pub const EXPERT: usize = W1 + cols::BYTES;
/// Rows of a window at most.
pub const ROWS: usize = super::WIN;
const JOBS: usize = TOP * ROWS;
const IDLE: Duration = Duration::from_millis(3);

#[derive(Clone, Copy)]
struct Job {
    n: usize,
    rows: usize,
    /// expert's bytes, weight, row; the rows that use one expert stand together
    ex: [(*const u8, f32, usize); JOBS],
    /// the records of `ex`'s inner values, which come from the cards under `tag`; null: from W1 and `x`
    inner: [*mut u32; JOBS],
    tag: u16,
    /// some have to go through W1
    whole: bool,
}
#[repr(C, align(64))]
struct Out([[f32; LATENT]; ROWS]);
#[repr(C, align(64))]
struct Inner([f32; INTER]);
struct Shared {
    t: usize,
    /// calls started; of all calls together: threads through with W1, threads through with W2
    go: AtomicUsize,
    mid: AtomicUsize,
    done: AtomicUsize,
    asleep: AtomicUsize,
    stop: AtomicBool,
    /// inner values did not come
    late: AtomicBool,
    job: UnsafeCell<Job>,
    x: UnsafeCell<[[f32; LATENT]; ROWS]>,
    a: Vec<UnsafeCell<Inner>>,
    y: Vec<UnsafeCell<Out>>,
}
// SAFETY: `job` and `x` are written only by the caller while no thread works (between `done` and `go`); of `a` every thread writes its own rows before the
// `mid` barrier and only reads after it; `y[t]` belongs to thread t until `done`.
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

/// expert, weight, row, records of its inner values or null
pub type Use = (*const u8, f32, usize, *mut u32);
pub struct Pool {
    sh: Arc<Shared>,
    threads: Vec<std::thread::JoinHandle<()>>,
}
impl Shared {
    /// Thread `t`'s share of call `call` (counted from 1).
    unsafe fn work(&self, t: usize, call: usize) {
        let (job, x) = (&*self.job.get(), &*self.x.get());
        let (r0, r1) = (INTER / 8 * t / self.t * 8, INTER / 8 * (t + 1) / self.t * 8);
        let jobs = &job.ex[..job.n];
        // an expert that several rows use is read from RAM once: its weights go by in pieces that stay in the cache
        let mut i = 0;
        for users in jobs.chunk_by(|a, b| a.0 == b.0) {
            let w = users[0].0;
            if !job.inner[i].is_null() {
                i += users.len();
                continue;
            }
            for p in (r0..r1).step_by(64) {
                let n = 64.min(r1 - p);
                for (j, u) in users.iter().enumerate() {
                    let a = std::slice::from_raw_parts_mut(self.a[i + j].get().cast::<f32>().add(p), n);
                    mx_rows(w.add(p * LATENT / 2), w.add(INTER * LATENT / 2 + p * LATENT / 32), &x[u.2], a);
                    a.iter_mut().for_each(|v| *v = relu2(*v, true));
                }
            }
            i += users.len();
        }
        self.mid.fetch_add(1, AcqRel);
        while job.whole && self.mid.load(Acquire) < call * self.t {
            std::hint::spin_loop();
        }
        let y = &mut (*self.y[t].get()).0;
        y[..job.rows].iter_mut().for_each(|y| y.fill(0.0));
        let (g0, g1) = (cols::GROUPS * t / self.t, cols::GROUPS * (t + 1) / self.t);
        let mut i = 0;
        for users in jobs.chunk_by(|a, b| a.0 == b.0) {
            for (j, &rec) in job.inner[i..][..users.len()].iter().enumerate().filter(|r| !r.1.is_null()) {
                let a = std::slice::from_raw_parts_mut(self.a[i + j].get().cast::<f32>().add(g0 * 32), (g1 - g0) * 32);
                (0..(g1 - g0) * RECORD / 16 + 1).for_each(|l| _mm_prefetch::<_MM_HINT_T0>(rec.add(g0 * RECORD + 16 * l).cast()));
                for (g, a) in (g0..g1).zip(a.chunks_exact_mut(32)) {
                    if self.late.load(Relaxed) || inner(rec.add(g * RECORD), job.tag, a).is_none() {
                        self.late.store(true, Relaxed);
                    }
                }
            }
            let mut one = [[0f32; LATENT]; ROWS];
            // one user: in one go, so that reading ahead does not start anew; several: in pieces that stay in the cache
            let step = if users.len() == 1 { (g1 - g0).max(1) } else { 2 };
            for g in (g0..g1).step_by(step) {
                for j in 0..users.len() {
                    cols::add_groups(users[0].0.add(W1), &*self.a[i + j].get().cast(), g, g1.min(g + step), &mut one[j]);
                }
            }
            for (u, one) in users.iter().zip(&one) {
                y[u.2].iter_mut().zip(one).for_each(|(y, v)| *y += v * u.1);
            }
            i += users.len();
        }
        self.done.fetch_add(1, AcqRel);
    }
    fn run(&self, t: usize) {
        let (mut call, mut since) = (0, Instant::now());
        loop {
            let mut spins = 0u32;
            while self.go.load(Acquire) == call {
                std::hint::spin_loop();
                spins += 1;
                if spins % 1024 == 0 && since.elapsed() > IDLE {
                    // announce, look again, sleep: `start` looks at `asleep` after raising `go`
                    self.asleep.fetch_add(1, SeqCst);
                    if self.go.load(SeqCst) == call {
                        std::thread::park();
                    }
                    self.asleep.fetch_sub(1, SeqCst);
                }
            }
            if self.stop.load(Acquire) {
                return;
            }
            call += 1;
            unsafe { self.work(t, call) };
            since = Instant::now();
        }
    }
}
impl Pool {
    pub fn new(t: usize) -> Pool {
        let sh = Arc::new(Shared {
            t,
            go: AtomicUsize::new(0),
            mid: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            asleep: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            late: AtomicBool::new(false),
            job: UnsafeCell::new(Job { n: 0, rows: 0, ex: [(std::ptr::null(), 0.0, 0); JOBS], inner: [std::ptr::null_mut(); JOBS], tag: 0, whole: false }),
            x: UnsafeCell::new([[0.0; LATENT]; ROWS]),
            a: (0..JOBS).map(|_| UnsafeCell::new(Inner([0.0; INTER]))).collect(),
            y: (0..t).map(|_| UnsafeCell::new(Out([[0.0; LATENT]; ROWS]))).collect(),
        });
        let threads = (1..t).map(|i| { let s = sh.clone(); std::thread::spawn(move || s.run(i)) }).collect();
        Pool { sh, threads }
    }
    /// Each row of `y` = the weighted sum of up to ten experts of that row of `x`; `ex`: expert, weight, row, sorted here. The caller is one of the threads.
    ///
    /// # Safety
    /// Every pointer holds an expert ([`EXPERT`] bytes, 16-byte aligned).
    pub unsafe fn experts(&mut self, ex: &mut [(*const u8, f32, usize)], x: &[f32], y: &mut [f32]) {
        let mut v: Vec<Use> = ex.iter().map(|e| (e.0, e.1, e.2, std::ptr::null_mut())).collect();
        self.mixed(&mut v, 0, x, y);
    }
    /// As `experts`; for those with a fourth part the cards do W1 and send the inner values there under `tag` (`wm_cuda::nemo::inner`), maybe later than this call starts.
    /// False: they did not come.
    ///
    /// # Safety
    /// As for `experts`; the fourth part is null or an expert's records.
    pub unsafe fn mixed(&mut self, ex: &mut [Use], tag: u16, x: &[f32], y: &mut [f32]) -> bool {
        let s = &*self.sh;
        ex.sort_unstable_by_key(|e| (e.0, e.2));
        let job = &mut *s.job.get();
        (job.n, job.rows, job.tag, job.whole) = (ex.len(), x.len() / LATENT, tag, ex.iter().any(|e| e.3.is_null()));
        for (i, e) in ex.iter().enumerate() {
            (job.ex[i], job.inner[i]) = ((e.0, e.1, e.2), e.3);
        }
        (*s.x.get()).iter_mut().zip(x.chunks_exact(LATENT)).for_each(|(o, x)| o.copy_from_slice(x));
        let call = s.go.load(Relaxed) + 1;
        self.wake(call);
        s.work(0, call);
        while s.done.load(Acquire) < call * s.t {
            std::hint::spin_loop();
        }
        y.fill(0.0);
        for t in 0..s.t {
            y.iter_mut().zip((*s.y[t].get()).0.as_flattened()).for_each(|(y, v)| *y += v);
        }
        !s.late.load(Relaxed)
    }
    fn wake(&self, call: usize) {
        self.sh.go.store(call, SeqCst);
        if self.sh.asleep.load(SeqCst) > 0 {
            self.threads.iter().for_each(|h| h.thread().unpark());
        }
    }
}
impl Drop for Pool {
    fn drop(&mut self) {
        self.sh.stop.store(true, Release);
        self.wake(self.sh.go.load(Relaxed) + 1);
        self.threads.drain(..).for_each(|h| drop(h.join()));
    }
}

/// Inner values as the cards write them (kernels/nemo.cu, w1_k), `o` 16-byte aligned; for tests and benches.
pub fn records(a: &[f32], tag: u16, o: &mut [u32]) -> *mut u32 {
    for (a, o) in a.chunks_exact(32).zip(o.chunks_exact_mut(RECORD)) {
        let mut v = [0u16; 40];
        let (mut mask, mut c) = (0u32, 0);
        for i in (0..32).filter(|&i| a[i] != 0.0) {
            mask |= 1 << i;
            v[if c < 5 { 3 + c } else { 9 + (c - 5) / 7 * 8 + (c - 5) % 7 }] = (a[i].to_bits() >> 16) as u16;
            c += 1;
        }
        (v[0], v[1], v[2]) = (mask as u16, (mask >> 16) as u16, tag);
        (1..5).for_each(|p| v[8 * p] = tag);
        // packet by packet, each at once
        for (o, v) in o.chunks_exact_mut(4).zip(v.chunks_exact(8)) {
            unsafe { _mm_store_si128(o.as_mut_ptr().cast(), _mm_loadu_si128(v.as_ptr().cast())) };
        }
    }
    o.as_mut_ptr()
}
/// One expert from ggml's MXFP4 rows (17-byte blocks) to the RAM layout.
pub fn pack(w1: &[u8], w2: &[u8], out: &mut [u8]) {
    assert!(w1.len() == INTER * LATENT / 32 * 17 && w2.len() == w1.len() && out.len() == EXPERT);
    let (o1, o2) = out.split_at_mut(W1);
    let (codes, exps) = o1.split_at_mut(INTER * LATENT / 2);
    for ((b, c), e) in w1.chunks_exact(17).zip(codes.chunks_exact_mut(16)).zip(exps) {
        *e = b[0];
        c.copy_from_slice(&b[1..]);
    }
    // 32 rows x 32 columns at a time: 32 blocks of 16 bytes in, 32 columns of 16 bytes out
    let (oc, oe) = o2.split_at_mut(cols::COLS * cols::COL);
    let row = INTER / 32 * 17;
    for tile in 0..LATENT / 32 {
        for g in 0..cols::GROUPS {
            let mut t = [[0u8; 16]; 32];
            for r in 0..32 {
                let b = &w2[(tile * 32 + r) * row + g * 17..][..17];
                oe[g * LATENT + tile * 32 + r] = b[0];
                for j in 0..16 {
                    let v = b[1 + j];
                    if r < 16 {
                        t[j][r] = v & 15;
                        t[16 + j][r] = v >> 4;
                    } else {
                        t[j][r - 16] |= v << 4;
                        t[16 + j][r - 16] |= v & 0xf0;
                    }
                }
            }
            for (c, t) in t.iter().enumerate() {
                oc[(g * 32 + c) * cols::COL + tile * 16..][..16].copy_from_slice(t);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn expert(s: &mut u64) -> (Vec<u8>, Vec<u8>) {
        let mut r = || { *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (*s >> 33) as u32 };
        let mut m = || -> Vec<u8> { (0..INTER * LATENT / 32).flat_map(|_| { let mut b = [0u8; 17]; b.iter_mut().for_each(|b| *b = r() as u8); b[0] = 119 + b[0] % 5; b }).collect() };
        (m(), m())
    }
    #[repr(C, align(64))]
    struct Al([u8; EXPERT]);
    /// Against the reference's expert, over several calls (with a pause long enough to park), and the same bits every time.
    #[test]
    fn pool_matches_the_reference() {
        let mut s = 3;
        let ex: Vec<_> = (0..3).map(|_| expert(&mut s)).collect();
        let ram: Vec<Box<Al>> = ex.iter().map(|(a, b)| { let mut o = Box::new(Al([0; EXPERT])); pack(a, b, &mut o.0); o }).collect();
        let x: Vec<f32> = (0..3 * LATENT).map(|i| wm_ref::nemo::bf(((i * 37 % 101) as f32 - 50.0) * 0.02)).collect();
        // expert, weight, row
        let use_ = [(0usize, 0.4f32, 0usize), (1, 0.3, 0), (2, 0.2, 0), (1, 0.7, 1), (2, 0.1, 2), (1, 0.5, 2)];
        let mut want = vec![0f32; 3 * LATENT];
        for (i, w, r) in use_ {
            want[r * LATENT..][..LATENT].iter_mut().zip(wm_ref::nemo::expert(&ex[i].0, &ex[i].1, &x[r * LATENT..][..LATENT])).for_each(|(y, v)| *y += v * w);
        }
        let mut p = Pool::new(6);
        let mut jobs: Vec<(*const u8, f32, usize)> = use_.iter().map(|&(i, w, r)| (ram[i].0.as_ptr(), w, r)).collect();
        let mut first = vec![];
        for i in 0..50 {
            let mut y = vec![0f32; 3 * LATENT];
            unsafe { p.experts(&mut jobs, &x, &mut y) };
            let (d, n) = y.iter().zip(&want).fold((0f64, 0f64), |(d, n), (a, b)| (d + (*a as f64 - *b as f64).powi(2), n + (*b as f64).powi(2)));
            assert!((d / n).sqrt() < 1e-3, "relative L2 {:.1e}", (d / n).sqrt());
            if i == 0 { println!("relative L2 {:.1e}", (d / n).sqrt()); first = y.clone() }
            assert_eq!(y, first);
            if i % 20 == 0 { std::thread::sleep(Duration::from_millis(8)) }
        }
    }
    /// Experts whose W1 the cards did, alone and beside whole ones, some of their values only on their way when the call starts: the same bits as from W1 on the CPU.
    #[test]
    fn halves_match_whole_experts() {
        #[repr(C, align(64))]
        struct Rec([u32; wm_cuda::nemo::RECORDS * RECORD]);
        let mut s = 5;
        let ex: Vec<_> = (0..3).map(|_| expert(&mut s)).collect();
        let ram: Vec<Box<Al>> = ex.iter().map(|(a, b)| { let mut o = Box::new(Al([0; EXPERT])); pack(a, b, &mut o.0); o }).collect();
        let x: Vec<f32> = (0..2 * LATENT).map(|i| wm_ref::nemo::bf(((i * 41 % 103) as f32 - 51.0) * 0.02)).collect();
        let use_ = [(0usize, 0.4f32, 0usize), (1, 0.3, 0), (1, 0.7, 1), (2, 0.1, 1)];
        let mut p = Pool::new(6);
        for half in [0b1111u32, 0b0110, 0b1000, 0b0001] {
            let mut want = vec![0f32; 2 * LATENT];
            let mut jobs: Vec<(*const u8, f32, usize)> = use_.iter().map(|&(i, w, r)| (ram[i].0.as_ptr(), w, r)).collect();
            unsafe { p.experts(&mut jobs, &x, &mut want) };
            let mut recs: Vec<Box<Rec>> = (0..4).map(|_| Box::new(Rec([!0; wm_cuda::nemo::RECORDS * RECORD]))).collect();
            let mut jobs: Vec<Use> = vec![];
            let mut late = vec![];
            for (j, &(i, w, r)) in use_.iter().enumerate() {
                let to = if half >> j & 1 == 1 {
                    let mut a = vec![0f32; INTER];
                    unsafe { mx_rows(ram[i].0.as_ptr(), ram[i].0.as_ptr().add(INTER * LATENT / 2), &x[r * LATENT..][..LATENT], &mut a) };
                    a.iter_mut().for_each(|v| *v = relu2(*v, true));
                    late.push((a, recs[j].0.as_mut_ptr() as usize));
                    recs[j].0.as_mut_ptr()
                } else { std::ptr::null_mut() };
                jobs.push((ram[i].0.as_ptr(), w, r, to));
            }
            let mut y = vec![0f32; 2 * LATENT];
            std::thread::scope(|t| {
                t.spawn(|| {
                    std::thread::sleep(Duration::from_millis(2));
                    // word by word, the tag's word first: a packet may come in pieces
                    for (a, to) in &late {
                        let mut r = Box::new(Rec([!0; wm_cuda::nemo::RECORDS * RECORD]));
                        records(a, 9, &mut r.0);
                        for w in [1, 0, 3, 2] {
                            for p in (w..r.0.len()).step_by(4) {
                                // the reader may have emptied nothing yet that is still to come
                                unsafe { (*to as *mut u32).add(p).write_volatile(r.0[p]) };
                            }
                            std::thread::sleep(Duration::from_micros(300));
                        }
                    }
                });
                assert!(unsafe { p.mixed(&mut jobs, 9, &x, &mut y) });
            });
            assert_eq!(y, want, "{half:b}");
        }
    }
    /// The fast transposition equals `chonk_cpu::cols::pack`.
    #[test]
    fn pack_matches_cols() {
        let (a, b) = expert(&mut 9);
        let mut o = vec![0u8; EXPERT];
        pack(&a, &b, &mut o);
        let codes: Vec<u8> = b.chunks_exact(17).flat_map(|b| b[1..].to_vec()).collect();
        let exps: Vec<u8> = b.chunks_exact(17).map(|b| b[0]).collect();
        let mut want = vec![0u8; cols::BYTES];
        cols::pack(&codes, &exps, &mut want);
        assert!(o[W1..] == want[..]);
    }
}
