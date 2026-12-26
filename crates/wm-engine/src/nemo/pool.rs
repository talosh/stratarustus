//! The CPU's part of the expert tier: experts that are not in VRAM, computed from their copy in RAM by a fixed set of threads.
//!
//! The threads take turns with an expert's inner rows, 32 each, then each has a range of its W2 columns. The RAM sets the pace, so
//! - while the cards still compute the inner values, every thread has its part of the exponents fetched, and of the columns that were active when the expert was last used;
//! - a thread that is through takes groups of columns from the one that has most left (threads reach the RAM at different speeds, and columns are not active evenly);
//! - every thread sums into its own output, and all of them add these up, a stretch each.
//! Which thread computes a group depends on timing, and with it the order of the sums: results differ in their last bits, as they do between an expert on a card and here.
//!
//! Threads spin between calls (a token brings a call every few hundred microseconds) and park after `IDLE` without one.
use chonk_cpu::{cols, exps, mx_rows_dealt};
use std::arch::x86_64::*;
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::Arc;
use std::time::{Duration, Instant};
use wm_cuda::nemo::{here, inner, RECORD};
use wm_ref::nemo::{relu2, INTER, LATENT, TOP};

/// An expert in RAM: W1 codes [4096][384], the exponents of either half of its rows (`exps`), then W2 as `cols` has it.
pub const W1: usize = INTER * LATENT / 2 + INTER / exps::FF * exps::INFO;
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
    /// the experts: first use and number of uses in `ex`; those that need W1 last
    part: [(usize, usize); JOBS],
    parts: usize,
    /// what `mid` reaches when all threads are through with W1; 0: nothing to wait for
    mid: usize,
    out: *mut f32,
}
#[repr(C, align(64))]
struct Out([[f32; LATENT]; ROWS]);
#[repr(C, align(64))]
struct Inner([f32; INTER]);
/// What is left of a thread's share of a call, in groups of 32 columns counted over the call's experts: first | end << 32. The owner takes from the front, others from the back.
#[repr(align(128))]
struct Span {
    left: AtomicU64,
    /// so many have their inner values
    ready: AtomicUsize,
}
/// `f` of the word, unless it says no; what stood there.
fn change(a: &AtomicU64, f: impl Fn(u64) -> Option<u64>) -> Option<u64> {
    let mut v = a.load(Acquire);
    loop {
        match a.compare_exchange_weak(v, f(v)?, AcqRel, Acquire) {
            Ok(_) => return Some(v),
            Err(n) => v = n,
        }
    }
}
impl Span {
    fn look(&self) -> (usize, usize) {
        let v = self.left.load(Acquire);
        (v as u32 as usize, (v >> 32) as usize)
    }
    /// The next group, if it is before `end`.
    fn front(&self, end: usize) -> Option<usize> {
        change(&self.left, |v| ((v as u32 as usize) < end.min((v >> 32) as usize)).then_some(v + 1)).map(|v| v as u32 as usize)
    }
    /// A few from the end, all of one expert; `w`: groups an expert.
    fn back(&self, w: usize) -> Option<(usize, usize)> {
        let cut = |v: u64| {
            let (a, b) = (v as u32 as usize, (v >> 32) as usize);
            (a < b).then(|| (a.max(b - (b - a).div_ceil(4)).max((b - 1) / w * w), b))
        };
        change(&self.left, |v| cut(v).map(|c| v & 0xffff_ffff | (c.0 as u64) << 32)).and_then(cut)
    }
}
struct Shared {
    t: usize,
    /// Threads take over what others still have, which makes the order of a sum a matter of timing. WM_NEMO_STEAL=0: never, so that calls can be repeated to the bit.
    steal: bool,
    /// calls started; of all calls together: threads through with W1, with their sums, with everything
    go: AtomicUsize,
    mid: AtomicUsize,
    summed: AtomicUsize,
    done: AtomicUsize,
    asleep: AtomicUsize,
    stop: AtomicBool,
    /// inner values did not come
    late: AtomicBool,
    job: UnsafeCell<Job>,
    x: UnsafeCell<[[f32; LATENT]; ROWS]>,
    a: Vec<UnsafeCell<Inner>>,
    y: Vec<UnsafeCell<Out>>,
    span: Vec<Span>,
    /// the experts in RAM from `base` on: columns that were active at the last use, a word for each group of 32
    base: usize,
    seen: Vec<AtomicU32>,
}
// SAFETY: `job` and `x` are written only by the caller while no thread works (between `done` and `go`); of `a` every thread writes its own rows before the
// `mid` barrier and its own groups before they count as `ready`, and others only read after that; `y[t]` belongs to thread t until `summed`, then all read it until `done`.
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

/// expert, weight, row, records of its inner values or null
pub type Use = (*const u8, f32, usize, *mut u32);
/// A thread's own notes.
struct Own(Vec<cols::Plan>);
impl Own {
    fn new() -> Self {
        Own((0..ROWS).map(|_| cols::Plan::new()).collect())
    }
}
pub struct Pool {
    sh: Arc<Shared>,
    own: Own,
    threads: Vec<std::thread::JoinHandle<()>>,
}
/// What a thread asks RAM for while it waits: the exponents of its groups for all experts from the one it is at, then their columns.
struct Ahead {
    part: usize,
    g: usize,
    columns: bool,
    bits: u32,
}
impl Ahead {
    /// A few lines more; false: nothing left.
    #[inline(always)]
    unsafe fn step(&mut self, s: &Shared, job: &Job, at: usize, (g0, g1): (usize, usize)) -> bool {
        loop {
            if self.part < at {
                (self.part, self.g, self.bits) = (at, g0, 0);
            }
            if self.part == job.parts {
                if self.columns || s.seen.is_empty() {
                    return false;
                }
                (self.columns, self.part, self.g, self.bits) = (true, at, g0, 0);
            }
            let e = job.ex[job.part[self.part].0].0;
            if self.bits != 0 {
                cols::fetch::<false>(e.add(W1), (self.g - 1) * 32 + self.bits.trailing_zeros() as usize);
                self.bits &= self.bits - 1;
                return true;
            }
            if self.g == g1 {
                (self.part, self.g) = (self.part + 1, g0);
                continue;
            }
            self.g += 1;
            if self.columns {
                self.bits = s.seen(e, self.g - 1).load(Relaxed);
            } else {
                if self.g - 1 == g0 || (self.g - 1) % (exps::FF / 32) == 0 {
                    cols::tops::<false>(e.add(W1), self.g - 1);
                }
                cols::scales::<false>(e.add(W1), self.g - 1);
                return true;
            }
        }
    }
}
impl Shared {
    fn seen(&self, e: *const u8, g: usize) -> &AtomicU32 {
        &self.seen[(e as usize - self.base) / EXPERT * cols::GROUPS + g]
    }
    fn share(&self, t: usize) -> (usize, usize) {
        (cols::GROUPS * t / self.t, cols::GROUPS * (t + 1) / self.t)
    }
    /// Inner values of use `i`.
    unsafe fn values(&self, i: usize) -> &[f32; cols::COLS] {
        &*self.a[i].get().cast()
    }
    /// Thread `t`'s share of call `call` (counted from 1).
    unsafe fn work(&self, t: usize, call: usize, own: &mut Own) {
        let (job, x) = (&*self.job.get(), &*self.x.get());
        let part = &job.part[..job.parts];
        if job.mid > 0 {
            for &(i, n) in part.iter().filter(|p| job.inner[p.0].is_null()) {
                // the threads take turns with 32 rows; what several rows of the window use is read from RAM once
                let w = job.ex[i].0;
                for j in (i..i + n).step_by(8) {
                    let users = j..(i + n).min(j + 8);
                    let mut xs = [std::ptr::null(); 8];
                    let mut outs = [std::ptr::null_mut(); 8];
                    for (k, j) in users.clone().enumerate() {
                        (xs[k], outs[k]) = (x[job.ex[j].2].as_ptr(), self.a[j].get().cast::<f32>());
                    }
                    mx_rows_dealt(w, (t * 32, 32, self.t * 32, INTER), &xs[..users.len()], &outs[..users.len()]);
                    for o in &outs[..users.len()] {
                        for r in (t * 32..INTER).step_by(self.t * 32) {
                            std::slice::from_raw_parts_mut(o.add(r), 32).iter_mut().for_each(|v| *v = relu2(*v, true));
                        }
                    }
                }
            }
            self.mid.fetch_add(1, AcqRel);
        }
        let y = &mut (*self.y[t].get()).0;
        y[..job.rows].iter_mut().for_each(|y| y.fill(0.0));
        let (g0, g1) = self.share(t);
        let (w, span) = (g1 - g0, &self.span[t]);
        span.ready.store(0, Relaxed);
        span.left.store(((w * job.parts) as u64) << 32, Release);
        let mut ahead = Ahead { part: 0, g: g0, columns: false, bits: 0 };
        for (c, &(i, n)) in part.iter().enumerate() {
            let e = job.ex[i].0;
            if job.inner[i].is_null() {
                while self.mid.load(Acquire) < job.mid {
                    std::hint::spin_loop();
                }
                (0..n).for_each(|j| own.0[j].find(self.values(i + j), g0, g1));
            } else {
                own.0[..n].iter_mut().for_each(|p| p.start(g0));
                for g in g0..g1 {
                    let mut any = 0;
                    for j in 0..n {
                        let rec = job.inner[i + j].add(g * RECORD);
                        while !here(rec, job.tag) && ahead.step(self, job, c, (g0, g1)) {}
                        let a = std::slice::from_raw_parts_mut(self.a[i + j].get().cast::<f32>().add(g * 32), 32);
                        let mask = if self.late.load(Relaxed) { None } else { inner(rec, job.tag, a) };
                        if mask.is_none() {
                            self.late.store(true, Relaxed);
                        }
                        own.0[j].push(mask.unwrap_or(0));
                        any |= mask.unwrap_or(0);
                    }
                    if !self.seen.is_empty() {
                        self.seen(e, g).store(any, Relaxed);
                    }
                }
            }
            span.ready.store((c + 1) * w, Release);
            while let Some(k) = span.front((c + 1) * w) {
                for j in 0..n {
                    let u = &job.ex[i + j];
                    own.0[j].add(e.add(W1), self.values(i + j), g0 + k - c * w, u.1, &mut y[u.2]);
                }
            }
        }
        // what the others still have
        loop {
            let (mut most, mut open) = ((0, t), false);
            for v in (0..self.t).filter(|&v| v != t) {
                let (a, b) = self.span[v].look();
                open |= a < b;
                if a < b && self.span[v].ready.load(Acquire) >= b {
                    most = most.max((b - a, v));
                }
            }
            if !open {
                break;
            }
            let (h0, h1) = self.share(most.1);
            let Some((k0, k1)) = (if most.0 > 0 && self.steal { self.span[most.1].back(h1 - h0) } else { None }) else {
                std::hint::spin_loop();
                continue;
            };
            let c = k0 / (h1 - h0);
            let ((i, n), g) = (part[c], h0 + k0 - c * (h1 - h0));
            (0..n).for_each(|j| own.0[j].find(self.values(i + j), g, g + k1 - k0));
            for g in g..g + k1 - k0 {
                for j in 0..n {
                    let u = &job.ex[i + j];
                    own.0[j].add(u.0.add(W1), self.values(i + j), g, u.1, &mut y[u.2]);
                }
            }
        }
        self.summed.fetch_add(1, AcqRel);
        while self.summed.load(Acquire) < call * self.t {
            std::hint::spin_loop();
        }
        // a stretch of the sums, in lines of 16
        let lines = job.rows * LATENT / 16;
        let mine = lines * t / self.t..lines * (t + 1) / self.t;
        let line = |s: usize, l: usize| self.y[s].get().cast::<f32>().add(16 * l);
        (0..self.t).for_each(|s| mine.clone().for_each(|l| _mm_prefetch::<_MM_HINT_T0>(line(s, l).cast())));
        for l in mine {
            for i in 0..4 {
                let v = (1..self.t).fold(_mm_load_ps(line(0, l).add(4 * i)), |v, s| _mm_add_ps(v, _mm_load_ps(line(s, l).add(4 * i))));
                _mm_storeu_ps(job.out.add(16 * l + 4 * i), v);
            }
        }
        self.done.fetch_add(1, AcqRel);
    }
    fn run(&self, t: usize) {
        let (mut call, mut since, mut own) = (0, Instant::now(), Own::new());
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
            unsafe { self.work(t, call, &mut own) };
            since = Instant::now();
        }
    }
}
impl Pool {
    pub fn new(t: usize) -> Pool {
        // SAFETY: no experts to remember
        unsafe { Self::over(t, std::ptr::null(), 0) }
    }
    /// For `n` experts that stand one behind the other from `base` on: remembers which columns each used last. All calls must be for those.
    ///
    /// # Safety
    /// They stay there as long as the pool.
    pub unsafe fn over(t: usize, base: *const u8, n: usize) -> Pool {
        let sh = Arc::new(Shared {
            t,
            steal: std::env::var("WM_NEMO_STEAL").map_or(true, |v| v != "0"),
            go: AtomicUsize::new(0),
            mid: AtomicUsize::new(0),
            summed: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            asleep: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            late: AtomicBool::new(false),
            job: UnsafeCell::new(Job {
                n: 0, rows: 0, ex: [(std::ptr::null(), 0.0, 0); JOBS], inner: [std::ptr::null_mut(); JOBS], tag: 0, part: [(0, 0); JOBS], parts: 0, mid: 0, out: std::ptr::null_mut(),
            }),
            x: UnsafeCell::new([[0.0; LATENT]; ROWS]),
            a: (0..JOBS).map(|_| UnsafeCell::new(Inner([0.0; INTER]))).collect(),
            y: (0..t).map(|_| UnsafeCell::new(Out([[0.0; LATENT]; ROWS]))).collect(),
            span: (0..t).map(|_| Span { left: AtomicU64::new(0), ready: AtomicUsize::new(0) }).collect(),
            base: base as usize,
            seen: (0..n * cols::GROUPS).map(|_| AtomicU32::new(0)).collect(),
        });
        let threads = (1..t).map(|i| { let s = sh.clone(); std::thread::spawn(move || s.run(i)) }).collect();
        Pool { sh, own: Own::new(), threads }
    }
    /// Each row of `y` = the weighted sum of up to ten experts of that row of `x`; `ex`: expert, weight, row. The caller is one of the threads.
    ///
    /// # Safety
    /// Every pointer holds an expert ([`EXPERT`] bytes, 16-byte aligned).
    pub unsafe fn experts(&mut self, ex: &[(*const u8, f32, usize)], x: &[f32], y: &mut [f32]) {
        let v: Vec<Use> = ex.iter().map(|e| (e.0, e.1, e.2, std::ptr::null_mut())).collect();
        self.mixed(&v, 0, x, y);
    }
    /// As `experts`; for those with a fourth part the cards do W1 and send the inner values there under `tag` (`wm_cuda::nemo::inner`), maybe later than this call starts,
    /// in about the order of `ex`. False: they did not come.
    ///
    /// # Safety
    /// As for `experts`; the fourth part is null or an expert's records, for all uses of an expert alike.
    pub unsafe fn mixed(&mut self, ex: &[Use], tag: u16, x: &[f32], y: &mut [f32]) -> bool {
        let s = &*self.sh;
        let job = &mut *s.job.get();
        assert!(y.len() == x.len());
        (job.n, job.rows, job.tag, job.parts, job.out) = (0, x.len() / LATENT, tag, 0, y.as_mut_ptr());
        // the uses of one expert together, in the order of the first ones; those that need W1 last
        for whole in [false, true] {
            for (i, e) in ex.iter().enumerate().filter(|(i, e)| e.3.is_null() == whole && !ex[..*i].iter().any(|f| f.0 == e.0)) {
                let first = job.n;
                for u in ex[i..].iter().filter(|u| u.0 == e.0) {
                    (job.ex[job.n], job.inner[job.n]) = ((u.0, u.1, u.2), u.3);
                    job.n += 1;
                }
                job.part[job.parts] = (first, job.n - first);
                job.parts += 1;
            }
        }
        job.mid = if ex.iter().any(|e| e.3.is_null()) { s.mid.load(Relaxed) + s.t } else { 0 };
        (*s.x.get()).iter_mut().zip(x.chunks_exact(LATENT)).for_each(|(o, x)| o.copy_from_slice(x));
        let call = s.go.load(Relaxed) + 1;
        self.wake(call);
        s.work(0, call, &mut self.own);
        while s.done.load(Acquire) < call * s.t {
            std::hint::spin_loop();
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
pub fn pack(w1: &[u8], w2: &[u8], out: &mut [u8]) -> Result<(), String> {
    assert!(w1.len() == INTER * LATENT / 32 * 17 && w2.len() == w1.len() && out.len() == EXPERT);
    let (o1, o2) = out.split_at_mut(W1);
    // a block of zeros (of either sign) fits any scale
    let exp = |b: &[u8]| (u128::from_le_bytes(b[1..17].try_into().unwrap()) & 0x7777_7777_7777_7777_7777_7777_7777_7777 != 0).then_some(b[0]);
    let (codes, ex) = o1.split_at_mut(INTER * LATENT / 2);
    w1.chunks_exact(17).zip(codes.chunks_exact_mut(16)).for_each(|(b, c)| c.copy_from_slice(&b[1..]));
    for (h, o) in ex.chunks_exact_mut(exps::INFO).enumerate() {
        exps::rows(|r, b| exp(&w1[((h * exps::FF + r) * LATENT / 32 + b) * 17..][..17]), o)?;
    }
    let (oc, ex) = o2.split_at_mut(cols::COLS * cols::COL);
    let row = INTER / 32 * 17;
    for (h, o) in ex.chunks_exact_mut(exps::INFO).enumerate() {
        exps::cols(|r, g| exp(&w2[r * row + (h * exps::FF / 32 + g) * 17..][..17]), o)?;
    }
    // 32 rows x 32 columns at a time: 32 blocks of 16 bytes in, 32 columns of 16 bytes out
    for tile in 0..LATENT / 32 {
        for g in 0..cols::GROUPS {
            let mut t = [[0u8; 16]; 32];
            for r in 0..32 {
                let b = &w2[(tile * 32 + r) * row + g * 17..][..17];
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
    Ok(())
}
/// An expert in ggml's rows with random codes, for tests: the blocks of a row lie within a factor of 8, but for a few of W2's.
#[cfg(test)]
pub fn random(s: &mut u64) -> (Vec<u8>, Vec<u8>) {
    let mut r = || { *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (*s >> 33) as u32 };
    let mut m = |blocks: usize, far: bool| -> Vec<u8> {
        (0..INTER * LATENT / 32 / blocks).flat_map(|_| {
            let top = 121 + (r() % 4) as u8;
            (0..blocks).flat_map(|_| {
                let mut b = [0u8; 17];
                b.iter_mut().for_each(|b| *b = r() as u8);
                b[0] = top - if far && r() % 500 == 0 { 4 + b[0] % 5 } else { b[0] % 4 };
                b
            }).collect::<Vec<u8>>()
        }).collect()
    };
    (m(LATENT / 32, false), m(INTER / 32, true))
}

#[cfg(test)]
mod tests {
    use super::*;
    use chonk_cpu::mx_rows;
    #[repr(C, align(64))]
    struct Al([u8; EXPERT]);
    fn off(a: &[f32], b: &[f32]) -> f64 {
        let (d, n) = a.iter().zip(b).fold((0f64, 0f64), |(d, n), (a, b)| (d + (*a as f64 - *b as f64).powi(2), n + (*b as f64).powi(2)));
        (d / n).sqrt()
    }
    /// Against the reference's expert, over several calls (with a pause long enough to park), and the same bits every time.
    #[test]
    fn pool_matches_the_reference() {
        let mut s = 3;
        let ex: Vec<_> = (0..3).map(|_| random(&mut s)).collect();
        let ram: Vec<Box<Al>> = ex.iter().map(|(a, b)| { let mut o = Box::new(Al([0; EXPERT])); pack(a, b, &mut o.0).unwrap(); o }).collect();
        let x: Vec<f32> = (0..3 * LATENT).map(|i| wm_ref::nemo::bf(((i * 37 % 101) as f32 - 50.0) * 0.02)).collect();
        // expert, weight, row
        let use_ = [(0usize, 0.4f32, 0usize), (1, 0.3, 0), (2, 0.2, 0), (1, 0.7, 1), (2, 0.1, 2), (1, 0.5, 2)];
        let mut want = vec![0f32; 3 * LATENT];
        for (i, w, r) in use_ {
            want[r * LATENT..][..LATENT].iter_mut().zip(wm_ref::nemo::expert(&ex[i].0, &ex[i].1, &x[r * LATENT..][..LATENT])).for_each(|(y, v)| *y += v * w);
        }
        let mut p = Pool::new(6);
        let jobs: Vec<(*const u8, f32, usize)> = use_.iter().map(|&(i, w, r)| (ram[i].0.as_ptr(), w, r)).collect();
        let mut first = vec![];
        for i in 0..300 {
            let mut y = vec![0f32; 3 * LATENT];
            unsafe { p.experts(&jobs, &x, &mut y) };
            let (d, n) = y.iter().zip(&want).fold((0f64, 0f64), |(d, n), (a, b)| (d + (*a as f64 - *b as f64).powi(2), n + (*b as f64).powi(2)));
            assert!((d / n).sqrt() < 1e-3, "relative L2 {:.1e}", (d / n).sqrt());
            if i == 0 { println!("relative L2 {:.1e}", (d / n).sqrt()); first = y.clone() }
            assert!(off(&y, &first) < 1e-6, "{:.1e}", off(&y, &first));
            if i % 20 == 0 { std::thread::sleep(Duration::from_millis(8)) }
        }
    }
    /// Experts whose W1 the cards did, alone and beside whole ones, some of their values only on their way when the call starts: the same bits as from W1 on the CPU.
    #[test]
    fn halves_match_whole_experts() {
        #[repr(C, align(64))]
        struct Rec([u32; wm_cuda::nemo::RECORDS * RECORD]);
        let mut s = 5;
        let ex: Vec<_> = (0..3).map(|_| random(&mut s)).collect();
        let ram: Vec<Box<Al>> = ex.iter().map(|(a, b)| { let mut o = Box::new(Al([0; EXPERT])); pack(a, b, &mut o.0).unwrap(); o }).collect();
        let x: Vec<f32> = (0..2 * LATENT).map(|i| wm_ref::nemo::bf(((i * 41 % 103) as f32 - 51.0) * 0.02)).collect();
        let use_ = [(0usize, 0.4f32, 0usize), (1, 0.3, 0), (1, 0.7, 1), (2, 0.1, 1)];
        let mut p = Pool::new(6);
        for half in [0b1111u32, 0b0110, 0b1000, 0b0001] {
            let mut want = vec![0f32; 2 * LATENT];
            let jobs: Vec<(*const u8, f32, usize)> = use_.iter().map(|&(i, w, r)| (ram[i].0.as_ptr(), w, r)).collect();
            unsafe { p.experts(&jobs, &x, &mut want) };
            let mut recs: Vec<Box<Rec>> = (0..4).map(|_| Box::new(Rec([!0; wm_cuda::nemo::RECORDS * RECORD]))).collect();
            let mut jobs: Vec<Use> = vec![];
            let mut late = vec![];
            for (j, &(i, w, r)) in use_.iter().enumerate() {
                let to = if half >> j & 1 == 1 {
                    let mut a = vec![0f32; INTER];
                    unsafe { mx_rows(ram[i].0.as_ptr(), &x[r * LATENT..][..LATENT], &mut a) };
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
                assert!(unsafe { p.mixed(&jobs, 9, &x, &mut y) });
            });
            assert!(off(&y, &want) < 1e-6, "{half:b}: {:.1e}", off(&y, &want));
        }
    }
    /// The fast transposition equals `chonk_cpu::cols::pack`.
    #[test]
    fn pack_matches_cols() {
        let (a, b) = random(&mut 9);
        let mut o = vec![0u8; EXPERT];
        pack(&a, &b, &mut o).unwrap();
        let codes: Vec<u8> = b.chunks_exact(17).flat_map(|b| b[1..].to_vec()).collect();
        let exps: Vec<u8> = b.chunks_exact(17).map(|b| b[0]).collect();
        let mut want = vec![0u8; cols::BYTES];
        cols::pack(&codes, &exps, &mut want).unwrap();
        assert!(o[W1..] == want[..]);
    }
}
