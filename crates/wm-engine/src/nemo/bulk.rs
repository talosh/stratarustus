//! Experts of a prompt chunk that only a few rows chose, computed on the CPU: a copy over PCIe would cost more than the work. A thread takes a whole expert with all
//! its rows, so the weights are read from RAM once and no thread waits for another. Of experts whose W1 is in VRAM the cards compute the inner values, and only W2's active
//! columns are read (NM95).
use super::pool::W1;
use chonk_cpu::{cols, mx_rows_dealt};
use std::collections::VecDeque;
use std::sync::{atomic::{AtomicBool, AtomicUsize, Ordering::*}, Arc, Condvar, Mutex};
use wm_cuda::Event;
use wm_ref::nemo::{relu2, INTER, LATENT};

/// Rows one job can have.
pub const USERS: usize = 8;
/// An expert's bytes in RAM; what it is given; where the outputs go, a row each.
pub struct Job {
    pub w: *const u8,
    pub x: Given,
    pub y: *mut f32,
}
pub enum Given {
    /// its rows of the inputs
    Latents(Vec<*const f32>),
    /// Inner values of that many rows, one behind the other, from the cards, which have W1 (NM95): either card's half, f16 times 64, there once the gate opens.
    Inner(usize, [*const u16; 2], Arc<Gate>),
}
/// Opens when both cards have delivered. One thread at a time asks.
pub struct Gate {
    ev: [*const Event; 2],
    open: AtomicBool,
    asked: AtomicBool,
}
// SAFETY: events may be asked from any thread; who makes a gate keeps them until all jobs are done
unsafe impl Send for Gate {}
unsafe impl Sync for Gate {}
impl Gate {
    /// One that is open: for benchmarks and tests.
    pub fn open() -> Arc<Gate> {
        Arc::new(Gate { ev: [std::ptr::null(); 2], open: AtomicBool::new(true), asked: AtomicBool::new(false) })
    }
    pub fn new(ev: [&Event; 2]) -> Arc<Gate> {
        Arc::new(Gate { ev: ev.map(|e| e as *const Event), open: AtomicBool::new(false), asked: AtomicBool::new(false) })
    }
    fn pass(&self) {
        while !self.open.load(Acquire) {
            if !self.asked.swap(true, Acquire) {
                // an error: whoever launched the work hears of it too
                // SAFETY: see above
                if self.ev.iter().all(|&e| unsafe { &*e }.reached().unwrap_or(true)) {
                    self.open.store(true, Release);
                }
                self.asked.store(false, Release);
            }
            (0..100).for_each(|_| std::hint::spin_loop());
        }
    }
}
// SAFETY: see `Bulk::start`
unsafe impl Send for Job {}
struct Shared {
    jobs: Mutex<(VecDeque<Job>, bool)>,
    more: Condvar,
    left: AtomicUsize,
}
pub struct Bulk {
    sh: Arc<Shared>,
    threads: Vec<std::thread::JoinHandle<()>>,
}
#[repr(C, align(64))]
struct Inner([[f32; INTER]; USERS]);

unsafe fn work(j: &Job, a: &mut Inner, plans: &mut [cols::Plan]) {
    let n = match &j.x {
        Given::Latents(x) => {
            let n = x.len();
            let outs: Vec<*mut f32> = a.0[..n].iter_mut().map(|a| a.as_mut_ptr()).collect();
            mx_rows_dealt(j.w, (0, INTER, INTER, INTER), x, &outs);
            a.0[..n].iter_mut().flatten().for_each(|v| *v = relu2(*v, true));
            plans.iter_mut().zip(&a.0[..n]).for_each(|(p, a)| p.find(a, 0, cols::GROUPS));
            n
        }
        Given::Inner(n, h, gate) => {
            gate.pass();
            for (u, (a, p)) in a.0[..*n].iter_mut().zip(plans.iter_mut()).enumerate() {
                p.start(0);
                let (a0, a1) = a.split_at_mut(INTER / 2);
                p.spread(h[0].add(u * INTER / 2), a0);
                p.spread(h[1].add(u * INTER / 2), a1);
            }
            *n
        }
    };
    let mut y = [[0f32; LATENT]; USERS];
    for g in 0..cols::GROUPS {
        for ((a, y), p) in a.0[..n].iter().zip(&mut y).zip(plans.iter_mut()) {
            p.add(j.w.add(W1), a, g, 1.0, y);
        }
    }
    std::ptr::copy_nonoverlapping(y.as_ptr().cast(), j.y, n * LATENT);
}
impl Shared {
    fn run(&self, helper: bool) {
        // SAFETY: plain floats
        let mut a: Box<Inner> = unsafe { Box::new_zeroed().assume_init() };
        let mut plans: Vec<cols::Plan> = (0..USERS).map(|_| cols::Plan::new()).collect();
        loop {
            let j = {
                let mut q = self.jobs.lock().unwrap();
                loop {
                    match q.0.pop_front() {
                        Some(j) => break j,
                        None if helper || q.1 => return,
                        None => q = self.more.wait(q).unwrap(),
                    }
                }
            };
            unsafe { work(&j, &mut a, &mut plans) };
            self.left.fetch_sub(1, AcqRel);
        }
    }
}
impl Bulk {
    /// `t` threads, the one that calls `finish` included.
    pub fn new(t: usize) -> Bulk {
        let sh = Arc::new(Shared { jobs: Mutex::new((VecDeque::new(), false)), more: Condvar::new(), left: AtomicUsize::new(0) });
        let threads = (1..t).map(|_| { let s = sh.clone(); std::thread::spawn(move || s.run(false)) }).collect();
        Bulk { sh, threads }
    }
    /// # Safety
    /// Until `finish` returns, every job's pointers stay valid and nothing else touches its outputs.
    pub unsafe fn start(&self, jobs: Vec<Job>) {
        self.sh.left.fetch_add(jobs.len(), AcqRel);
        self.sh.jobs.lock().unwrap().0.extend(jobs);
        self.sh.more.notify_all();
    }
    /// Helps until every job is done.
    pub fn finish(&self) {
        if self.sh.left.load(Acquire) == 0 {
            return;
        }
        self.sh.run(true);
        while self.sh.left.load(Acquire) > 0 {
            std::hint::spin_loop();
        }
    }
}
impl Drop for Bulk {
    fn drop(&mut self) {
        self.sh.jobs.lock().unwrap().1 = true;
        self.sh.more.notify_all();
        self.threads.drain(..).for_each(|t| drop(t.join()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemo::pool::{pack, random, EXPERT};
    #[repr(C, align(64))]
    struct Al([u8; EXPERT]);
    /// Jobs of 1 to 8 rows against the reference's expert.
    #[test]
    fn bulk_matches_the_reference() {
        let mut s = 5u64;
        let ex: Vec<_> = (0..3).map(|_| random(&mut s)).collect();
        let ram: Vec<Box<Al>> = ex.iter().map(|(a, b)| { let mut o = Box::new(Al([0; EXPERT])); pack(a, b, &mut o.0).unwrap(); o }).collect();
        let x: Vec<f32> = (0..USERS * LATENT).map(|i| wm_ref::nemo::bf(((i * 37 % 101) as f32 - 50.0) * 0.02)).collect();
        let sizes = [1usize, 5, 8];
        let mut y = vec![0f32; 14 * LATENT];
        let at = [0usize, 1, 6];
        let p = Bulk::new(4);
        for _ in 0..3 {
            y.fill(0.0);
            let base = y.as_mut_ptr();
            unsafe { p.start((0..3).map(|i| Job { w: ram[i].0.as_ptr(), x: Given::Latents((0..sizes[i]).map(|u| x[u * LATENT..].as_ptr()).collect()), y: base.add(at[i] * LATENT) }).collect()) };
            p.finish();
            for i in 0..3 {
                for u in 0..sizes[i] {
                    let want = wm_ref::nemo::expert(&ex[i].0, &ex[i].1, &x[u * LATENT..][..LATENT]);
                    let (d, n) = y[(at[i] + u) * LATENT..][..LATENT].iter().zip(&want).fold((0f64, 0f64), |(d, n), (a, b)| (d + (*a as f64 - *b as f64).powi(2), n + (*b as f64).powi(2)));
                    assert!((d / n).sqrt() < 1e-3, "expert {i} row {u}: relative L2 {:.1e}", (d / n).sqrt());
                }
            }
        }
    }
    /// The same outputs from inner values that somebody else has computed.
    #[test]
    fn inner_values_from_the_cards() {
        let mut s = 9u64;
        let ex: Vec<_> = (0..2).map(|_| random(&mut s)).collect();
        let ram: Vec<Box<Al>> = ex.iter().map(|(a, b)| { let mut o = Box::new(Al([0; EXPERT])); pack(a, b, &mut o.0).unwrap(); o }).collect();
        let x: Vec<f32> = (0..USERS * LATENT).map(|i| wm_ref::nemo::bf(((i * 53 % 101) as f32 - 50.0) * 0.02)).collect();
        // use by use, either half's values one behind the other, as f16 times 64
        let sizes = [3usize, USERS];
        let mut h = [vec![], vec![]];
        for (i, &n) in sizes.iter().enumerate() {
            for u in 0..n {
                let mut a = vec![0f32; INTER];
                unsafe { chonk_cpu::mx_rows(ram[i].0.as_ptr(), &x[u * LATENT..][..LATENT], &mut a) };
                let to = |v: f32| { let v = relu2(v, true) * 64.0; if v < 6.2e-5 { 0 } else { ((v.to_bits() + 0x1000 >> 13) - (112 << 10)) as u16 } };
                a.chunks(INTER / 2).zip(&mut h).for_each(|(a, h)| h.extend(a.iter().map(|&v| to(v))));
            }
        }
        assert!(h[0].iter().chain(&h[1]).all(|&v| v < 0x7c00));
        let mut y = vec![0f32; (sizes[0] + sizes[1]) * LATENT];
        let base = y.as_mut_ptr();
        let (p, gate) = (Bulk::new(3), Gate::open());
        let from = [0, sizes[0]];
        unsafe { p.start((0..2).map(|i| Job { w: ram[i].0.as_ptr(), x: Given::Inner(sizes[i], [0, 1].map(|c| h[c][from[i] * INTER / 2..].as_ptr()), gate.clone()), y: base.add(from[i] * LATENT) }).collect()) };
        p.finish();
        for i in 0..2 {
            for u in 0..sizes[i] {
                let want = wm_ref::nemo::expert(&ex[i].0, &ex[i].1, &x[u * LATENT..][..LATENT]);
                let (d, n) = y[(from[i] + u) * LATENT..][..LATENT].iter().zip(&want).fold((0f64, 0f64), |(d, n), (a, b)| (d + (*a as f64 - *b as f64).powi(2), n + (*b as f64).powi(2)));
                assert!((d / n).sqrt() < 1e-3, "expert {i} row {u}: relative L2 {:.1e}", (d / n).sqrt());
            }
        }
    }
}
