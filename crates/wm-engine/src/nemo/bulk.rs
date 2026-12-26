//! Experts of a prompt chunk that only a few rows chose, computed on the CPU: a copy over PCIe would cost more than the work. A thread takes a whole expert with all
//! its rows, so the weights are read from RAM once and no thread waits for another.
use super::pool::W1;
use chonk_cpu::{cols, mx_rows_many};
use std::collections::VecDeque;
use std::sync::{atomic::{AtomicUsize, Ordering::*}, Arc, Condvar, Mutex};
use wm_ref::nemo::{relu2, INTER, LATENT};

/// Rows one job can have.
pub const USERS: usize = 8;
/// An expert's bytes in RAM; its rows of the inputs; where the outputs go, a row each.
pub struct Job {
    pub w: *const u8,
    pub x: Vec<*const f32>,
    pub y: *mut f32,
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
    let n = j.x.len();
    let outs: Vec<*mut f32> = a.0[..n].iter_mut().map(|a| a.as_mut_ptr()).collect();
    mx_rows_many(j.w, j.w.add(INTER * LATENT / 2), LATENT, INTER, &j.x, &outs);
    let mut y = [[0f32; LATENT]; USERS];
    a.0[..n].iter_mut().flatten().for_each(|v| *v = relu2(*v, true));
    plans.iter_mut().zip(&a.0[..n]).for_each(|(p, a)| p.find(a, 0, cols::GROUPS));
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
    use crate::nemo::pool::{pack, EXPERT};
    #[repr(C, align(64))]
    struct Al([u8; EXPERT]);
    /// Jobs of 1 to 8 rows against the reference's expert.
    #[test]
    fn bulk_matches_the_reference() {
        let mut s = 5u64;
        let mut r = || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (s >> 33) as u32 };
        let mut m = || -> Vec<u8> { (0..INTER * LATENT / 32).flat_map(|_| { let mut b = [0u8; 17]; b.iter_mut().for_each(|b| *b = r() as u8); b[0] = 119 + b[0] % 5; b }).collect() };
        let ex: Vec<_> = (0..3).map(|_| (m(), m())).collect();
        let ram: Vec<Box<Al>> = ex.iter().map(|(a, b)| { let mut o = Box::new(Al([0; EXPERT])); pack(a, b, &mut o.0); o }).collect();
        let x: Vec<f32> = (0..USERS * LATENT).map(|i| wm_ref::nemo::bf(((i * 37 % 101) as f32 - 50.0) * 0.02)).collect();
        let sizes = [1usize, 5, 8];
        let mut y = vec![0f32; 14 * LATENT];
        let at = [0usize, 1, 6];
        let p = Bulk::new(4);
        for _ in 0..3 {
            y.fill(0.0);
            let base = y.as_mut_ptr();
            unsafe { p.start((0..3).map(|i| Job { w: ram[i].0.as_ptr(), x: (0..sizes[i]).map(|u| x[u * LATENT..].as_ptr()).collect(), y: base.add(at[i] * LATENT) }).collect()) };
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
}
