//! The CPU's part of the expert tier: experts that are not in VRAM, computed from their copy in RAM by a fixed set of threads.
//!
//! The threads take turns with an expert's inner rows, 32 each, then each has a range of its W2 columns. The RAM sets the pace, so
//! - while the cards still compute the inner values, every thread has its part of the exponents fetched, and of the columns that were active when the expert was last used;
//! - a thread that is through takes groups of columns from the one that has most left (threads reach the RAM at different speeds, and columns are not active evenly);
//! - every thread sums into its own output, and all of them add these up, a stretch each.
//! Which thread computes a group depends on timing, and with it the order of the sums: results differ in their last bits, as they do between an expert on a card and here.
//!
//! Other programs use the processors too, and a thread that has lost its core comes back after milliseconds, when a call takes a tenth of one. So no call waits for a thread (NM112):
//! - who is through takes over the shares nobody has begun;
//! - who stands still in the middle of a call ([`STILL`]) is struck off: its sums do not count, and the caller computes again what was in them;
//! - a call has a place of its own ([`Slot`]) that is used again only when no thread is in it. One that comes back late finds what it was at, and nobody reads what it writes.
//! Two things can not be done twice: reading a record of the cards, which empties it, and writing the result. Who does either claims it first and is waited for; both take a
//! fraction of a microsecond.
//!
//! Threads spin between calls (a token brings a call every few hundred microseconds) and park after `IDLE` without one.
use chonk_cpu::{cols, exps, mx_rows_told};
use std::arch::x86_64::*;
use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::atomic::{fence, AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::*};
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
/// So long without a sign of life: the thread has lost its core. Between two signs lie 32 rows or a group of columns, a few microseconds.
const STILL: Duration = Duration::from_micros(25);
/// Inner values that take longer than this do not come.
const LATE: Duration = Duration::from_secs(5);

struct Job {
    /// how often its slot has been used: marks what belongs to this call
    uses: u64,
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
    /// some need W1
    whole: bool,
    out: *mut f32,
}
#[repr(C, align(64))]
struct Out([[f32; LATENT]; ROWS]);
#[repr(C, align(64))]
struct Inner([f32; INTER]);
#[repr(align(128))]
struct Alone<T>(T);

/// What is left of a share of a call, in groups of 32 columns counted over the call's experts.
#[repr(align(128))]
struct Span {
    /// uses (24 bits) | who has the share (8) | end (16) | first (16). Its thread takes from the front, others from the back
    left: AtomicU64,
    /// uses << 32 | so many have their inner values
    ready: AtomicU64,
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
/// What a share's word says in a call.
enum Left {
    /// nobody has begun it
    All,
    /// first and end of what is left, and whose it is
    Some(usize, usize, usize),
}
impl Span {
    fn look(&self, uses: u64) -> Left {
        let v = self.left.load(Acquire);
        if v >> 40 != uses & 0xff_ffff { Left::All } else { Left::Some(v as u16 as usize, (v >> 16) as u16 as usize, (v >> 32) as u8 as usize) }
    }
    /// The share of `n` groups is thread `t`'s, if nobody has it.
    fn take(&self, uses: u64, t: usize, n: usize) -> bool {
        let mark = uses & 0xff_ffff;
        change(&self.left, |v| (v >> 40 != mark).then_some(mark << 40 | (t as u64) << 32 | (n as u64) << 16)).is_some()
    }
    /// The next group, if it is before `end`. Only for a share that has been taken in this call.
    fn front(&self, end: usize) -> Option<usize> {
        change(&self.left, |v| ((v as u16 as usize) < end.min((v >> 16) as u16 as usize)).then_some(v + 1)).map(|v| v as u16 as usize)
    }
    /// A few from the end, all of one expert; `w`: groups an expert.
    fn back(&self, w: usize) -> Option<(usize, usize)> {
        let cut = |v: u64| {
            let (a, b) = (v as u16 as usize, (v >> 16) as u16 as usize);
            (a < b).then(|| (a.max(b - (b - a).div_ceil(4)).max((b - 1) / w * w), b))
        };
        change(&self.left, |v| cut(v).map(|c| v & !0xffff_0000 | (c.0 as u64) << 16)).and_then(cut)
    }
    fn ready(&self, uses: u64) -> usize {
        let v = self.ready.load(Acquire);
        if v >> 32 == uses & 0xffff_ffff { v as u32 as usize } else { 0 }
    }
}
/// Claims of something that is done once in a call: uses << 2 | DOING or DONE; older: nobody has begun.
const DOING: u64 = 1;
const DONE: u64 = 2;
fn claim(a: &AtomicU64, uses: u64) -> bool {
    let v = a.load(Acquire);
    v >> 2 != uses && a.compare_exchange(v, uses << 2 | DOING, AcqRel, Acquire).is_ok()
}
/// A thread's part in a call: uses << 2 | one of these; older: it has not come.
const IN: u64 = 1;
const OUT: u64 = 2;
const STRUCK: u64 = 3;
#[repr(align(128))]
struct Seat {
    part: AtomicU64,
    /// groups in its sums, and which, for each of the call's experts; for the caller once the thread is `OUT`
    n: AtomicUsize,
    /// its stretch of the result (a claim)
    added: AtomicU64,
    took: UnsafeCell<[u128; JOBS]>,
}
/// Everything the threads read and write in a call.
struct Slot {
    job: UnsafeCell<Job>,
    x: UnsafeCell<[[f32; LATENT]; ROWS]>,
    /// inner values of every use
    a: Vec<UnsafeCell<MaybeUninit<Inner>>>,
    /// a thread's sums
    y: Vec<UnsafeCell<MaybeUninit<Out>>>,
    /// by share
    span: Vec<Span>,
    /// by share: W1's rows; uses << 8 | who is at it, or `THERE`
    rows: Vec<Alone<AtomicU64>>,
    /// so many shares of W1 are there
    first: Alone<AtomicUsize>,
    /// by share, expert and group (`Shared::flag`): the records of its inner values (a claim)
    read: Vec<AtomicU64>,
    seat: Vec<Seat>,
    /// uses << 32 | the threads whose sums count, once every group is in one
    sums: Alone<AtomicU64>,
    /// inner values did not come
    late: AtomicBool,
}
const THERE: u64 = 0xff;
struct Shared {
    t: usize,
    /// Threads take over what others still have, which makes the order of a sum a matter of timing. WM_NEMO_STEAL=0: never, so that calls can be repeated to the bit.
    steal: bool,
    /// calls so far << 8 | the running one's slot, or `NONE`, or `STOP`
    go: Alone<AtomicU64>,
    asleep: AtomicUsize,
    /// by thread: goes up as long as it runs
    beat: Vec<Alone<AtomicU64>>,
    /// by thread: the slot it is in + 1, or 0
    place: Vec<Alone<AtomicUsize>>,
    slots: Vec<Slot>,
    /// the experts in RAM from `base` on: columns that were active at the last use, a word for each group of 32
    base: usize,
    seen: Vec<AtomicU32>,
    /// one in so many `trip`s stops the thread for a while
    #[cfg(test)]
    trips: AtomicU32,
}
const NONE: u64 = 0xff;
const STOP: u64 = 0xfe;
// SAFETY: a slot's `job` and `x` are written only by the caller while no thread is in the slot (`place`) and none can come in (`go`). Of `a` who claimed a group's records writes it
// before the claim is `DONE`; W1's rows may be written twice, but with the same bits, and are read when all are there. `y[t]` and `took` belong to thread t until its seat is `OUT`, then
// others only read them, and not at all when it was struck off.
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

/// expert, weight, row, records of its inner values or null
pub type Use = (*const u8, f32, usize, *mut u32);
/// A thread's own notes: the columns of the rows it works on, W1's results before they are inner values, and when it last saw another thread's `beat` change.
struct Own {
    plan: Vec<cols::Plan>,
    rows: Box<[MaybeUninit<Inner>]>,
    watch: Vec<(u64, Instant)>,
}
impl Own {
    fn new(t: usize) -> Self {
        Own { plan: (0..ROWS).map(|_| cols::Plan::new()).collect(), rows: Box::new_uninit_slice(8), watch: vec![(0, Instant::now()); t] }
    }
}
pub struct Pool {
    sh: Arc<Shared>,
    own: Own,
    /// for the next call, if it is known already (`free`)
    slot: Option<usize>,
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
/// `n` of them, as the memory is found.
fn bare<T>(n: usize) -> Vec<UnsafeCell<MaybeUninit<T>>> {
    let mut v = Vec::with_capacity(n);
    // SAFETY: nothing to initialise
    unsafe { v.set_len(n) };
    v
}
impl Slot {
    fn new(t: usize) -> Slot {
        let words = |n: usize| (0..n).map(|_| AtomicU64::new(0)).collect::<Vec<_>>();
        Slot {
            job: UnsafeCell::new(Job {
                uses: 0, n: 0, rows: 0, ex: [(std::ptr::null(), 0.0, 0); JOBS], inner: [std::ptr::null_mut(); JOBS], tag: 0, part: [(0, 0); JOBS], parts: 0, whole: false, out: std::ptr::null_mut(),
            }),
            x: UnsafeCell::new([[0.0; LATENT]; ROWS]),
            a: bare(JOBS),
            y: bare(t),
            span: (0..t).map(|_| Span { left: AtomicU64::new(0), ready: AtomicU64::new(0) }).collect(),
            rows: (0..t).map(|_| Alone(AtomicU64::new(0))).collect(),
            first: Alone(AtomicUsize::new(0)),
            read: words(t * JOBS * cols::GROUPS.div_ceil(t)),
            seat: (0..t).map(|_| Seat { part: AtomicU64::new(0), n: AtomicUsize::new(0), added: AtomicU64::new(0), took: UnsafeCell::new([0; JOBS]) }).collect(),
            sums: Alone(AtomicU64::new(0)),
            late: AtomicBool::new(false),
        }
    }
    /// Inner values of use `i`.
    unsafe fn values(&self, i: usize) -> &[f32; cols::COLS] {
        &*self.a[i].get().cast()
    }
}
impl Shared {
    /// A place where tests have a thread stand still for up to 2 ms.
    #[cfg(not(test))]
    #[inline(always)]
    fn trip(&self, _: usize) {}
    #[cfg(test)]
    fn trip(&self, t: usize) {
        thread_local!(static R: std::cell::Cell<u64> = std::cell::Cell::new(0x9e37_79b9_7f4a_7c15 ^ &0u8 as *const u8 as u64));
        let one_in = self.trips.load(Relaxed);
        if one_in == 0 || t == 0 {
            return;
        }
        let r = R.with(|r| { let mut v = r.get() + t as u64; v ^= v << 13; v ^= v >> 7; v ^= v << 17; r.set(v); v });
        if (r >> 20) % one_in as u64 == 0 {
            std::thread::sleep(Duration::from_micros([20, 60, 200, 2000][(r >> 60) as usize & 3]));
        }
    }
    fn seen(&self, e: *const u8, g: usize) -> &AtomicU32 {
        &self.seen[(e as usize - self.base) / EXPERT * cols::GROUPS + g]
    }
    /// The groups of share `v`.
    fn share(&self, v: usize) -> (usize, usize) {
        (cols::GROUPS * v / self.t, cols::GROUPS * (v + 1) / self.t)
    }
    fn flag(&self, v: usize, c: usize, k: usize) -> usize {
        let w = cols::GROUPS.div_ceil(self.t);
        (v * JOBS + c) * w + k
    }
    fn run(&self, t: usize) {
        let (mut last, mut since, mut own) = (0, Instant::now(), Own::new(self.t));
        loop {
            let mut spins = 0u32;
            let go = loop {
                let go = self.go.0.load(Acquire);
                if go != last && go & 0xff != NONE {
                    break go;
                }
                std::hint::spin_loop();
                spins += 1;
                if spins % 1024 == 0 && since.elapsed() > IDLE {
                    // announce, look again, sleep: `wake` looks at `asleep` after raising `go`
                    self.asleep.fetch_add(1, SeqCst);
                    let go = self.go.0.load(SeqCst);
                    if go == last || go & 0xff == NONE {
                        std::thread::park();
                    }
                    self.asleep.fetch_sub(1, SeqCst);
                }
            };
            if go & 0xff == STOP {
                return;
            }
            last = go;
            // say where, look again, go in: the caller looks at `place` after it has taken the slot out of `go`
            self.place[t].0.store((go & 0xff) as usize + 1, SeqCst);
            self.trip(t);
            if self.go.0.load(SeqCst) == go {
                self.trip(t);
                // SAFETY: the call's slot, which stays as it is while this thread is in it
                unsafe { self.work(&self.slots[(go & 0xff) as usize], t, &mut own) };
            }
            self.place[t].0.store(0, Release);
            since = Instant::now();
        }
    }
    /// Thread `t`'s part in the call of slot `s`; thread 0 is the caller.
    unsafe fn work(&self, s: &Slot, t: usize, own: &mut Own) {
        let (job, seat) = (&*s.job.get(), &s.seat[t]);
        let old = seat.part.load(Acquire);
        // the caller may have given up on this thread before it came
        if old >> 2 == job.uses || seat.part.compare_exchange(old, job.uses << 2 | IN, AcqRel, Acquire).is_err() {
            return;
        }
        let y = &mut *s.y[t].get().cast::<[[f32; LATENT]; ROWS]>();
        y[..job.rows].iter_mut().for_each(|y| y.fill(0.0));
        let took = &mut *seat.took.get();
        took[..job.parts].fill(0);
        let mut me = Turn { sh: self, s, job, t, own, y, took, n: 0 };
        if !me.shares() {
            return;
        }
        if t == 0 {
            return me.finish();
        }
        self.trip(t);
        seat.n.store(me.n, Relaxed);
        if seat.part.compare_exchange(job.uses << 2 | IN, job.uses << 2 | OUT, AcqRel, Acquire).is_err() {
            return;
        }
        // the caller says whose sums count
        let sums = loop {
            let v = s.sums.0.load(Acquire);
            if v >> 32 == job.uses & 0xffff_ffff {
                break v as u32;
            }
            std::hint::spin_loop();
        };
        self.trip(t);
        if claim(&seat.added, job.uses) {
            self.trip(t);
            me.add_up(sums, t);
            seat.added.store(job.uses << 2 | DONE, Release);
        }
    }
}
/// A thread at work on a call.
struct Turn<'a> {
    sh: &'a Shared,
    s: &'a Slot,
    job: &'a Job,
    t: usize,
    own: &'a mut Own,
    y: &'a mut [[f32; LATENT]; ROWS],
    took: &'a mut [u128; JOBS],
    /// groups in `y`
    n: usize,
}
impl Turn<'_> {
    #[inline(always)]
    fn beat(&self) {
        let b = &self.sh.beat[self.t].0;
        b.store(b.load(Relaxed) + 1, Relaxed);
        self.sh.trip(self.t);
    }
    fn struck(&self) -> bool {
        self.s.seat[self.t].part.load(Relaxed) & 3 == STRUCK
    }
    /// Whether thread `v` has lost its core.
    fn still(&mut self, v: usize) -> bool {
        let b = self.sh.beat[v].0.load(Relaxed);
        let w = &mut self.own.watch[v];
        if b != w.0 {
            *w = (b, Instant::now());
        }
        self.sh.steal && w.1.elapsed() > STILL
    }
    /// The rows of W1 that fall to share `v`, for all experts that need them. Whoever computes them gets the same bits, so it does no harm when two do.
    unsafe fn rows(&mut self, v: usize) {
        let (sh, s, job) = (self.sh, self.s, self.job);
        let x = &*s.x.get();
        for &(i, n) in job.part[..job.parts].iter().filter(|p| job.inner[p.0].is_null()) {
            // the threads take turns with 32 rows; what several rows of the window use is read from RAM once
            for j in (i..i + n).step_by(8) {
                let users = j..(i + n).min(j + 8);
                let mut xs = [std::ptr::null(); 8];
                let mut outs = [std::ptr::null_mut(); 8];
                for (k, j) in users.clone().enumerate() {
                    (xs[k], outs[k]) = (x[job.ex[j].2].as_ptr(), self.own.rows[k].as_mut_ptr().cast::<f32>());
                }
                mx_rows_told(job.ex[i].0, (v * 32, 32, sh.t * 32, INTER), &xs[..users.len()], &outs[..users.len()], || self.beat());
                for (o, j) in outs.iter().zip(users) {
                    let a = s.a[j].get().cast::<f32>();
                    for r in (v * 32..INTER).step_by(sh.t * 32) {
                        let (o, a) = (std::slice::from_raw_parts(o.add(r), 32), std::slice::from_raw_parts_mut(a.add(r), 32));
                        a.iter_mut().zip(o).for_each(|(a, o)| *a = relu2(*o, true));
                    }
                }
            }
        }
        let there = job.uses << 8 | THERE;
        if s.rows[v].0.swap(there, AcqRel) != there {
            s.first.0.fetch_add(1, AcqRel);
        }
    }
    /// Share `v` of W1 for this thread, if nobody is at it, or (`from`) in place of one that stands still.
    fn take_rows(&self, v: usize, from: Option<u64>) -> bool {
        let (r, uses) = (&self.s.rows[v].0, self.job.uses);
        let old = from.unwrap_or_else(|| r.load(Acquire));
        (from.is_some() || old >> 8 != uses) && r.compare_exchange(old, uses << 8 | self.t as u64, AcqRel, Acquire).is_ok()
    }
    /// Until all of W1 is there.
    unsafe fn first(&mut self) {
        let (s, all, t) = (self.s, self.sh.t, self.t);
        let mut spins = 0u32;
        while s.first.0.load(Acquire) < all {
            self.beat();
            std::hint::spin_loop();
            spins += 1;
            if spins % 64 == 0 && self.sh.steal {
                for v in (0..all).map(|d| (t + d) % all) {
                    let r = s.rows[v].0.load(Acquire);
                    let who = (r & 0xff) as usize;
                    if self.take_rows(v, None) || r >> 8 == self.job.uses && r & 0xff != THERE && who != t && self.still(who) && self.take_rows(v, Some(r)) {
                        self.rows(v);
                        break;
                    }
                }
            }
        }
    }
    /// The records of group `g` of expert `c`, with flag `f`, once they are there: into the inner values and the plans. `idle`: what to do until then. False: somebody else has read them.
    #[inline(always)]
    unsafe fn read(&mut self, f: usize, c: usize, g: usize, mut idle: impl FnMut()) -> bool {
        let (s, job) = (self.s, self.job);
        let (i, n) = job.part[c];
        let f = &s.read[f];
        let (mut spins, mut since) = (0u32, None);
        while !(0..n).all(|j| here(job.inner[i + j].add(g * RECORD), job.tag)) && !s.late.load(Relaxed) {
            // others may have read them, if this thread was struck off
            if f.load(Relaxed) >> 2 == job.uses || self.struck() {
                return false;
            }
            self.beat();
            idle();
            spins += 1;
            if spins % 65536 == 0 && since.get_or_insert_with(Instant::now).elapsed() > LATE {
                s.late.store(true, Relaxed);
            }
        }
        if !claim(f, job.uses) {
            return false;
        }
        let mut any = 0;
        for j in 0..n {
            self.sh.trip(self.t);
            let a = std::slice::from_raw_parts_mut(s.a[i + j].get().cast::<f32>().add(g * 32), 32);
            let mask = if s.late.load(Relaxed) { None } else { inner(job.inner[i + j].add(g * RECORD), job.tag, a) };
            if mask.is_none() {
                s.late.store(true, Relaxed);
                a.fill(0.0);
            }
            self.own.plan[j].push(mask.unwrap_or(0));
            any |= mask.unwrap_or(0);
        }
        f.store(job.uses << 2 | DONE, Release);
        if !self.sh.seen.is_empty() {
            self.sh.seen(job.ex[i].0, g).store(any, Relaxed);
        }
        true
    }
    /// Group `g` of expert `c`, whose columns are in the plans, into this thread's sums.
    #[inline(always)]
    unsafe fn sum(&mut self, c: usize, g: usize) {
        let (i, n) = self.job.part[c];
        for j in 0..n {
            let u = &self.job.ex[i + j];
            self.own.plan[j].add(u.0.add(W1), self.s.values(i + j), g, u.1, &mut self.y[u.2]);
        }
        self.took[c] |= 1 << g;
        self.n += 1;
        self.beat();
    }
    /// Share `v`, which this thread has: the inner values, then the groups, but for those others take. False: struck off.
    unsafe fn share(&mut self, v: usize) -> bool {
        let (sh, s, job) = (self.sh, self.s, self.job);
        let (g0, g1) = sh.share(v);
        let (w, span) = (g1 - g0, &s.span[v]);
        let mut ahead = Ahead { part: 0, g: g0, columns: false, bits: 0 };
        for (c, &(i, n)) in job.part[..job.parts].iter().enumerate() {
            if job.inner[i].is_null() {
                self.first();
                (0..n).for_each(|j| self.own.plan[j].find(s.values(i + j), g0, g1));
            } else {
                self.own.plan[..n].iter_mut().for_each(|p| p.start(g0));
                for g in g0..g1 {
                    if !self.read(sh.flag(v, c, g - g0), c, g, || { ahead.step(sh, job, c, (g0, g1)); }) {
                        return false;
                    }
                }
            }
            span.ready.store(job.uses << 32 | ((c + 1) * w) as u64, Release);
            while let Some(k) = span.front((c + 1) * w) {
                self.sum(c, g0 + k - c * w);
                if self.struck() {
                    return false;
                }
            }
        }
        true
    }
    /// This thread's share, then what others have not begun, then what they still have. False: struck off.
    unsafe fn shares(&mut self) -> bool {
        let (sh, s, job, t) = (self.sh, self.s, self.job, self.t);
        let groups = |v: usize| { let (g0, g1) = sh.share(v); (g1 - g0) * job.parts };
        self.beat();
        if job.whole && self.take_rows(t, None) {
            self.rows(t);
        }
        if s.span[t].take(job.uses, t, groups(t)) && !self.share(t) {
            return false;
        }
        'again: loop {
            let (mut most, mut open, mut runs) = ((0, t), false, false);
            for v in (0..sh.t).filter(|&v| v != t) {
                match s.span[v].look(job.uses) {
                    Left::All if sh.steal && s.span[v].take(job.uses, t, groups(v)) => {
                        if !self.share(v) {
                            return false;
                        }
                        continue 'again;
                    }
                    Left::All => (open, runs) = (true, true),
                    Left::Some(a, b, who) if a < b => {
                        open = true;
                        if s.span[v].ready(job.uses) >= b {
                            most = most.max((b - a, v));
                        } else {
                            runs |= !self.still(who);
                        }
                    }
                    _ => (),
                }
            }
            // nothing left, or only what a thread has that stands still: the caller sees to that
            if !open || most.0 == 0 && !runs {
                return true;
            }
            self.beat();
            let (h0, h1) = sh.share(most.1);
            let Some((k0, k1)) = (if most.0 > 0 && sh.steal { s.span[most.1].back(h1 - h0) } else { None }) else {
                std::hint::spin_loop();
                continue;
            };
            let c = k0 / (h1 - h0);
            let ((i, n), g) = (job.part[c], h0 + k0 - c * (h1 - h0));
            (0..n).for_each(|j| self.own.plan[j].find(s.values(i + j), g, g + k1 - k0));
            (g..g + k1 - k0).for_each(|g| self.sum(c, g));
            if self.struck() {
                return false;
            }
        }
    }
    /// The caller's last part: whose sums count, what is missing in them, the result.
    unsafe fn finish(&mut self) {
        let (sh, s, job) = (self.sh, self.s, self.job);
        let (mut sums, mut n) = (1u32, self.n);
        for v in 1..sh.t {
            let seat = &s.seat[v];
            loop {
                let p = seat.part.load(Acquire);
                if p == job.uses << 2 | OUT {
                    sums |= 1 << v;
                    n += seat.n.load(Relaxed);
                    break;
                }
                // not here, or it stands still
                let gone = sh.steal && (p >> 2 != job.uses || self.still(v));
                if gone && seat.part.compare_exchange(p, job.uses << 2 | STRUCK, AcqRel, Acquire).is_ok() {
                    break;
                }
                std::hint::spin_loop();
            }
        }
        if n < job.parts * cols::GROUPS {
            self.missing(sums);
        }
        s.sums.0.store(job.uses << 32 | sums as u64, Release);
        for v in 0..sh.t {
            let added = &s.seat[v].added;
            // a thread that is there claims its own, sooner than this one gets to it
            if (v == 0 || sums >> v & 1 == 0) && claim(added, job.uses) {
                self.add_up(sums, v);
                added.store(job.uses << 2 | DONE, Release);
            }
        }
        for v in 1..sh.t {
            let added = &s.seat[v].added;
            while added.load(Acquire) != job.uses << 2 | DONE {
                if self.still(v) && claim(added, job.uses) {
                    self.add_up(sums, v);
                    added.store(job.uses << 2 | DONE, Release);
                }
                std::hint::spin_loop();
            }
        }
    }
    /// The groups that are in none of these threads' sums, into the caller's.
    unsafe fn missing(&mut self, sums: u32) {
        let (sh, s, job) = (self.sh, self.s, self.job);
        for (c, &(i, n)) in job.part[..job.parts].iter().enumerate() {
            if job.inner[i].is_null() {
                self.first();
            }
            let have = (1..sh.t).filter(|v| sums >> v & 1 == 1).fold(self.took[c], |h, v| h | (*s.seat[v].took.get())[c]);
            for g in (0..cols::GROUPS).filter(|g| have >> g & 1 == 0) {
                if !job.inner[i].is_null() {
                    let v = (0..sh.t).find(|&v| g < sh.share(v).1).unwrap();
                    let f = sh.flag(v, c, g - sh.share(v).0);
                    // read before, or being read, which does not take long
                    while s.read[f].load(Acquire) != job.uses << 2 | DONE {
                        self.own.plan[..n].iter_mut().for_each(|p| p.start(g));
                        self.read(f, c, g, || std::hint::spin_loop());
                    }
                }
                (0..n).for_each(|j| self.own.plan[j].find(s.values(i + j), g, g + 1));
                self.sum(c, g);
            }
        }
    }
    /// Stretch `v` of the result: the sum of these threads' sums, in lines of 16.
    unsafe fn add_up(&self, sums: u32, v: usize) {
        let (all, lines) = (self.sh.t, self.job.rows * LATENT / 16);
        let mine = lines * v / all..lines * (v + 1) / all;
        let line = |t: usize, l: usize| self.s.y[t].get().cast::<f32>().add(16 * l);
        let who = || (1..all).filter(|t| sums >> t & 1 == 1);
        (0..all).filter(|t| sums >> t & 1 == 1).for_each(|t| mine.clone().for_each(|l| _mm_prefetch::<_MM_HINT_T0>(line(t, l).cast())));
        for l in mine {
            for i in 0..4 {
                let v = who().fold(_mm_load_ps(line(0, l).add(4 * i)), |v, t| _mm_add_ps(v, _mm_load_ps(line(t, l).add(4 * i))));
                _mm_storeu_ps(self.job.out.add(16 * l + 4 * i), v);
            }
        }
    }
}
/// For whoever frees memory that calls have read, the cards' records: a thread that was struck off may still look at it.
#[derive(Clone)]
pub struct Quiet(Arc<Shared>);
impl Quiet {
    /// Until every thread has left the call it is in.
    pub fn wait(&self) {
        for p in &self.0.place {
            let was = p.0.load(SeqCst);
            while was != 0 && p.0.load(SeqCst) == was {
                std::thread::yield_now();
            }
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
        assert!((1..=32).contains(&t));
        let sh = Arc::new(Shared {
            t,
            steal: std::env::var("WM_NEMO_STEAL").map_or(true, |v| v != "0"),
            go: Alone(AtomicU64::new(NONE)),
            asleep: AtomicUsize::new(0),
            beat: (0..t).map(|_| Alone(AtomicU64::new(0))).collect(),
            place: (0..t).map(|_| Alone(AtomicUsize::new(0))).collect(),
            // one for each thread that can be late, and one for the call
            slots: (0..t).map(|_| Slot::new(t)).collect(),
            base: base as usize,
            seen: (0..n * cols::GROUPS).map(|_| AtomicU32::new(0)).collect(),
            #[cfg(test)]
            trips: AtomicU32::new(0),
        });
        let threads = (1..t).map(|i| { let s = sh.clone(); std::thread::spawn(move || s.run(i)) }).collect();
        Pool { sh, own: Own::new(t), slot: None, threads }
    }
    pub fn quiet(&self) -> Quiet {
        Quiet(self.sh.clone())
    }
    /// The slot of the next call. Asking for it before the call is due saves the call a look at every thread's place.
    pub fn free(&mut self) -> usize {
        // `go` has named no slot since the last call ended. After the fence a thread that came in before is seen here, or it sees that and leaves
        fence(SeqCst);
        let sh = &self.sh;
        *self.slot.get_or_insert_with(|| (0..sh.slots.len()).find(|&k| sh.place.iter().all(|p| p.0.load(Acquire) != k + 1)).expect("more threads than there are"))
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
    /// As for `experts`; the fourth part is null or an expert's records, for all uses of an expert alike. Records stay allocated until `quiet().wait()` has returned after the call.
    pub unsafe fn mixed(&mut self, ex: &[Use], tag: u16, x: &[f32], y: &mut [f32]) -> bool {
        assert!(y.len() == x.len());
        let k = self.free();
        self.slot = None;
        let sh = &*self.sh;
        let s = &sh.slots[k];
        let job = &mut *s.job.get();
        (job.uses, job.n, job.rows, job.tag, job.parts, job.out) = (job.uses + 1, 0, x.len() / LATENT, tag, 0, y.as_mut_ptr());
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
        job.whole = ex.iter().any(|e| e.3.is_null());
        (*s.x.get()).iter_mut().zip(x.chunks_exact(LATENT)).for_each(|(o, x)| o.copy_from_slice(x));
        s.first.0.store(0, Relaxed);
        s.late.store(false, Relaxed);
        let calls = (sh.go.0.load(Relaxed) >> 8) + 1;
        self.wake(calls << 8 | k as u64);
        sh.work(s, 0, &mut self.own);
        sh.go.0.store(calls << 8 | NONE, Release);
        !s.late.load(Relaxed)
    }
    fn wake(&self, go: u64) {
        self.sh.go.0.store(go, SeqCst);
        if self.sh.asleep.load(SeqCst) > 0 {
            self.threads.iter().for_each(|h| h.thread().unpark());
        }
    }
}
impl Drop for Pool {
    fn drop(&mut self) {
        self.wake(((self.sh.go.0.load(Relaxed) >> 8) + 1) << 8 | STOP);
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
    /// Threads that stop at any place for any time, as when other programs take their cores: every result is right, and the records, which all calls share, stay whole.
    #[test]
    fn calls_do_without_threads_that_stop() {
        #[repr(C, align(64))]
        struct Rec([u32; wm_cuda::nemo::RECORDS * RECORD]);
        const R: usize = 3;
        let mut s = 11;
        let ram: Vec<Box<Al>> = (0..5).map(|_| { let (a, b) = random(&mut s); let mut o = Box::new(Al([0; EXPERT])); pack(&a, &b, &mut o.0).unwrap(); o }).collect();
        let x: Vec<f32> = (0..R * LATENT).map(|i| wm_ref::nemo::bf(((i * 43 % 107) as f32 - 53.0) * 0.02)).collect();
        // each expert's output and inner values for each row
        let mut one = Pool::new(1);
        let alone: Vec<(Vec<f32>, Vec<f32>)> = (0..ram.len() * R).map(|k| {
            let (e, r) = (ram[k / R].0.as_ptr(), k % R);
            let (mut y, mut a) = (vec![0f32; R * LATENT], vec![0f32; INTER]);
            unsafe { one.experts(&[(e, 1.0, r)], &x, &mut y) };
            unsafe { mx_rows(e, &x[r * LATENT..][..LATENT], &mut a) };
            a.iter_mut().for_each(|v| *v = relu2(*v, true));
            (y[r * LATENT..][..LATENT].to_vec(), a)
        }).collect();
        for (threads, one_in, calls) in [(8, 0, 300), (8, 300, 1500), (12, 60, 700), (3, 100, 500)] {
            let mut p = Pool::new(threads);
            p.sh.trips.store(one_in, Relaxed);
            let mut recs: Vec<Box<Rec>> = (0..ram.len() * R).map(|_| Box::new(Rec([!0; wm_cuda::nemo::RECORDS * RECORD]))).collect();
            let (mut worst, mut slots) = (0f64, 0);
            let mut r = { let mut v = 77u64 + threads as u64; move |n: usize| { v ^= v << 13; v ^= v >> 7; v ^= v << 17; (v >> 20) as usize % n } };
            for call in 0..calls {
                let tag = call as u16;
                let (mut jobs, mut sent): (Vec<Use>, Vec<(usize, usize)>) = (vec![], vec![]);
                let mut want = vec![0f32; R * LATENT];
                for e in 0..ram.len() {
                    let half = r(4) > 0;
                    for row in (0..R).filter(|_| r(3) == 0).collect::<Vec<_>>() {
                        let w = 0.1 + r(8) as f32 * 0.1;
                        let to = if half { sent.push((e * R + row, jobs.len())); recs[jobs.len()].0.as_mut_ptr() } else { std::ptr::null_mut() };
                        want[row * LATENT..][..LATENT].iter_mut().zip(&alone[e * R + row].0).for_each(|(y, v)| *y += w * v);
                        jobs.push((ram[e].0.as_ptr(), w, row, to));
                    }
                }
                if jobs.is_empty() {
                    continue;
                }
                let to: Vec<(usize, usize)> = sent.iter().map(|&(k, j)| (k, recs[j].0.as_mut_ptr() as usize)).collect();
                let (alone, delay) = (&alone, r(3) as u64 * 40);
                let mut y = vec![0f32; R * LATENT];
                std::thread::scope(|t| {
                    t.spawn(move || {
                        std::thread::sleep(Duration::from_micros(delay));
                        for (k, to) in to {
                            let mut v = Box::new(Rec([!0; wm_cuda::nemo::RECORDS * RECORD]));
                            records(&alone[k].1, tag, &mut v.0);
                            // packet by packet, as the cards; the memory was emptied by whoever read it last
                            (0..v.0.len() / 4).for_each(|p| unsafe { _mm_store_si128((to as *mut __m128i).add(p), _mm_load_si128(v.0.as_ptr().cast::<__m128i>().add(p))) });
                        }
                    });
                    assert!(unsafe { p.mixed(&jobs, tag, &x, &mut y) }, "call {call}");
                });
                // what was not needed of a record stays: the engine empties those too
                recs.iter_mut().take(jobs.len()).for_each(|r| r.0.fill(!0));
                worst = worst.max(off(&y, &want));
                assert!(off(&y, &want) < 2e-6, "{threads} threads, call {call}: {:.1e}", off(&y, &want));
                slots = slots.max(p.sh.place.iter().map(|p| p.0.load(Relaxed)).max().unwrap());
            }
            println!("{threads} threads, one stop in {one_in}: relative L2 up to {worst:.1e}, up to {slots} places in use");
            p.quiet().wait();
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
