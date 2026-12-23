//! EM7: the serving CPU path (Westmere, SSE4.2; `cpu.rs` stays the f32 reference it is checked against).
//!
//! - Weights: the Q8_0 / F16 matrices expanded to f32 once at load (exactly the values the reference dequantises
//!   row by row on every call), packed in panels of 8 outputs, `[k][8]` within a panel.
//! - Linear layers: a blocked GEMM with a 4 x 8 SSE micro-kernel (8 accumulators), split over row blocks and panel
//!   groups on a persistent pool whose threads run at a lower priority (`nice`), so the engine's own threads keep
//!   their cores. Every input of a request goes through each linear together.
//! - Attention per (input, head, block of 64 queries): Q.K^T and P.V with the same micro-kernel (K and V packed per
//!   task), the softmax vectorised.
//! - exp: Cephes polynomial (~1 ulp); GELU through erfc (Numerical Recipes `erfcc`, fractional error < 1.2e-7).
//! - LayerNorm as the reference (f64 sums), in parallel over rows.
use crate::model::{Mat, Model, Pooling};
use std::arch::x86_64::*;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use std::sync::{Arc, Condvar, Mutex};

// ------------------------------------------------------------------------------------------------ thread pool

type TaskFn = dyn Fn(usize) + Sync;

#[derive(Clone, Copy)]
struct Job {
    /// a `&TaskFn` with its lifetime erased: the closure outlives the job (`Pool::run` waits for every worker)
    f: [usize; 2],
    n: usize,
}

struct St {
    epoch: u64,
    job: Option<Job>,
    quit: bool,
}

struct Inner {
    st: Mutex<St>,
    go: Condvar,
    done: Condvar,
    next: AtomicUsize,
    panicked: AtomicBool,
    /// `st.epoch`, readable without the lock (workers spin on it between rounds)
    epoch: AtomicU64,
    /// workers still in the current round
    active: AtomicUsize,
}

/// Between rounds the workers and the caller spin this long before sleeping: a request's rounds come back to back
/// (~90 per pass), and a condvar wake costs tens of microseconds each.
const SPIN: Duration = Duration::from_micros(100);

fn spin_until(cond: impl Fn() -> bool) -> bool {
    let t = Instant::now();
    loop {
        for _ in 0..64 {
            if cond() {
                return true;
            }
            std::hint::spin_loop();
        }
        if t.elapsed() >= SPIN {
            return cond();
        }
    }
}

/// Fork-join pool: `run(n, f)` calls `f(0..n)` on the workers and the caller, returning when all have run.
pub struct Pool {
    inner: Arc<Inner>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

impl Pool {
    pub fn new(threads: usize, nice: i32) -> Pool {
        let inner = Arc::new(Inner {
            st: Mutex::new(St { epoch: 0, job: None, quit: false }),
            go: Condvar::new(),
            done: Condvar::new(),
            next: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
            epoch: AtomicU64::new(0),
            active: AtomicUsize::new(0),
        });
        let workers = (1..threads.max(1))
            .map(|i| {
                let inner = inner.clone();
                std::thread::Builder::new()
                    .name(format!("embed-cpu-{i}"))
                    .spawn(move || {
                        set_nice(nice);
                        worker(&inner)
                    })
                    .expect("spawn an embedding thread")
            })
            .collect();
        Pool { inner, workers }
    }

    pub fn threads(&self) -> usize {
        self.workers.len() + 1
    }

    pub fn run(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        if n == 0 {
            return;
        }
        if self.workers.is_empty() || n == 1 {
            (0..n).for_each(f);
            return;
        }
        // SAFETY: the lifetime is erased for the workers, which call `f` only before `active` drops to 0; this
        // function does not return before that.
        let fp: [usize; 2] = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), [usize; 2]>(f) };
        {
            let mut st = self.inner.st.lock().unwrap();
            self.inner.next.store(0, Ordering::SeqCst);
            st.job = Some(Job { f: fp, n });
            st.epoch += 1;
            self.inner.active.store(self.workers.len(), Ordering::SeqCst);
            self.inner.epoch.store(st.epoch, Ordering::SeqCst);
            self.inner.go.notify_all();
        }
        let mine = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| claim(&self.inner, f, n)));
        let inner = &self.inner;
        if !spin_until(|| inner.active.load(Ordering::Acquire) == 0) {
            let mut st = inner.st.lock().unwrap();
            while inner.active.load(Ordering::Acquire) > 0 {
                st = inner.done.wait(st).unwrap();
            }
        }
        inner.st.lock().unwrap().job = None;
        if mine.is_err() || self.inner.panicked.swap(false, Ordering::SeqCst) {
            panic!("an embedding CPU task panicked");
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.inner.st.lock().unwrap().quit = true;
        self.inner.go.notify_all();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

fn claim(inner: &Inner, f: &(dyn Fn(usize) + Sync + '_), n: usize) {
    loop {
        let i = inner.next.fetch_add(1, Ordering::Relaxed);
        if i >= n {
            break;
        }
        f(i);
    }
}

fn worker(inner: &Inner) {
    let mut seen = 0u64;
    loop {
        spin_until(|| inner.epoch.load(Ordering::Acquire) != seen);
        let job = {
            let mut st = inner.st.lock().unwrap();
            while st.epoch == seen && !st.quit {
                st = inner.go.wait(st).unwrap();
            }
            if st.quit {
                return;
            }
            seen = st.epoch;
            st.job
        };
        if let Some(j) = job {
            // SAFETY: see `Job`
            let f = unsafe { std::mem::transmute::<[usize; 2], &TaskFn>(j.f) };
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| claim(inner, f, j.n))).is_err() {
                inner.panicked.store(true, Ordering::SeqCst);
            }
        }
        if inner.active.fetch_sub(1, Ordering::AcqRel) == 1 {
            // the caller checks `active` under the lock before it waits: taking it here cannot miss that wait
            let _g = inner.st.lock().unwrap();
            inner.done.notify_all();
        }
    }
}

/// The calling thread's nice value (Linux: per thread); 0 leaves it.
pub fn set_nice(n: i32) {
    if n != 0 {
        // SAFETY: plain syscalls on the calling thread
        unsafe {
            let tid = libc::syscall(libc::SYS_gettid) as libc::id_t;
            libc::setpriority(libc::PRIO_PROCESS, tid, n);
        }
    }
}

/// A pointer tasks write disjoint parts through.
#[derive(Clone, Copy)]
struct Out(*mut f32);
// SAFETY: every task writes its own rows / columns
unsafe impl Send for Out {}
unsafe impl Sync for Out {}

// ------------------------------------------------------------------------------------------------ packed weights

/// `n` outputs of length `k` in panels of 8 outputs: element (output o, input c) at `((o / 8) * k + c) * 8 + o % 8`;
/// outputs past `n` are 0.
pub struct Packed {
    pub n: usize,
    pub k: usize,
    np: usize,
    data: Vec<f32>,
}

impl Packed {
    fn from_fn(n: usize, k: usize, data: &mut Vec<f32>, get: impl Fn(usize, usize) -> f32) -> (usize, usize, usize) {
        let np = n.div_ceil(8);
        data.clear();
        data.resize(np * k * 8, 0.0);
        for o in 0..n {
            let (p, j) = (o / 8, o % 8);
            for c in 0..k {
                data[(p * k + c) * 8 + j] = get(o, c);
            }
        }
        (n, k, np)
    }

    pub fn from_mat(m: &Mat) -> Packed {
        let (n, k) = (m.rows, m.cols);
        let mut full = vec![0f32; n * k];
        for (r, row) in full.chunks_exact_mut(k).enumerate() {
            m.row_f32(r, row);
        }
        let mut data = Vec::new();
        let (n, k, np) = Self::from_fn(n, k, &mut data, |o, c| full[o * k + c]);
        Packed { n, k, np, data }
    }

    pub fn bytes(&self) -> usize {
        self.data.len() * 4
    }
}

/// Panels borrowed (packed weights, or K / V packed per attention head).
#[derive(Clone, Copy)]
struct PView<'a> {
    n: usize,
    k: usize,
    np: usize,
    data: &'a [f32],
}

impl Packed {
    fn view(&self) -> PView<'_> {
        PView { n: self.n, k: self.k, np: self.np, data: &self.data }
    }
}

/// A bias padded to the panels (8 per panel).
fn pad(b: &[f32], np: usize) -> Vec<f32> {
    let mut v = b.to_vec();
    v.resize(np * 8, 0.0);
    v
}

// ------------------------------------------------------------------------------------------------ SSE kernels

#[derive(Clone, Copy)]
enum Epi<'a> {
    /// y = acc * s
    Scale(f32),
    /// y = acc + b
    Bias(&'a [f32]),
    /// y = gelu(acc + b)
    BiasGelu(&'a [f32]),
}

/// x[r] . panel for 4 rows (row pointers may repeat), 8 outputs: [row0 lo, row0 hi, row1 lo, ...].
#[inline(always)]
unsafe fn kern4x8(x: [*const f32; 4], b: *const f32, k: usize) -> [__m128; 8] {
    let (mut c0, mut c1, mut c2, mut c3) = (_mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps());
    let (mut c4, mut c5, mut c6, mut c7) = (_mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps());
    for c in 0..k {
        let b0 = _mm_loadu_ps(b.add(c * 8));
        let b1 = _mm_loadu_ps(b.add(c * 8 + 4));
        let a = _mm_set1_ps(*x[0].add(c));
        c0 = _mm_add_ps(c0, _mm_mul_ps(a, b0));
        c1 = _mm_add_ps(c1, _mm_mul_ps(a, b1));
        let a = _mm_set1_ps(*x[1].add(c));
        c2 = _mm_add_ps(c2, _mm_mul_ps(a, b0));
        c3 = _mm_add_ps(c3, _mm_mul_ps(a, b1));
        let a = _mm_set1_ps(*x[2].add(c));
        c4 = _mm_add_ps(c4, _mm_mul_ps(a, b0));
        c5 = _mm_add_ps(c5, _mm_mul_ps(a, b1));
        let a = _mm_set1_ps(*x[3].add(c));
        c6 = _mm_add_ps(c6, _mm_mul_ps(a, b0));
        c7 = _mm_add_ps(c7, _mm_mul_ps(a, b1));
    }
    [c0, c1, c2, c3, c4, c5, c6, c7]
}

/// Rows r0..r1 of x (row r at x + r * ldx, length w.k) times panels p0..p1 of w, into y (row r at y + r * ldy).
///
/// # Safety
/// x, y must hold the rows addressed; y's columns p0 * 8 .. min(p1 * 8, w.n) of rows r0..r1 are written.
unsafe fn gemm_block(x: *const f32, ldx: usize, r0: usize, r1: usize, w: PView, p0: usize, p1: usize, epi: Epi, y: *mut f32, ldy: usize) {
    debug_assert!(w.data.len() >= w.np * w.k * 8);
    let k = w.k;
    for p in p0..p1 {
        let b = w.data.as_ptr().add(p * k * 8);
        let n0 = p * 8;
        let valid = (w.n - n0).min(8);
        let mut r = r0;
        while r < r1 {
            let rows = (r1 - r).min(4);
            let xr = |i: usize| x.add((r + i.min(rows - 1)) * ldx);
            let acc = kern4x8([xr(0), xr(1), xr(2), xr(3)], b, k);
            for i in 0..rows {
                let (mut lo, mut hi) = (acc[2 * i], acc[2 * i + 1]);
                match epi {
                    Epi::Scale(s) => {
                        let s = _mm_set1_ps(s);
                        lo = _mm_mul_ps(lo, s);
                        hi = _mm_mul_ps(hi, s);
                    }
                    Epi::Bias(bb) => {
                        lo = _mm_add_ps(lo, _mm_loadu_ps(bb.as_ptr().add(n0)));
                        hi = _mm_add_ps(hi, _mm_loadu_ps(bb.as_ptr().add(n0 + 4)));
                    }
                    Epi::BiasGelu(bb) => {
                        lo = gelu_ps(_mm_add_ps(lo, _mm_loadu_ps(bb.as_ptr().add(n0))));
                        hi = gelu_ps(_mm_add_ps(hi, _mm_loadu_ps(bb.as_ptr().add(n0 + 4))));
                    }
                }
                let dst = y.add((r + i) * ldy + n0);
                if valid == 8 {
                    _mm_storeu_ps(dst, lo);
                    _mm_storeu_ps(dst.add(4), hi);
                } else {
                    let mut t = [0f32; 8];
                    _mm_storeu_ps(t.as_mut_ptr(), lo);
                    _mm_storeu_ps(t.as_mut_ptr().add(4), hi);
                    std::ptr::copy_nonoverlapping(t.as_ptr(), dst, valid);
                }
            }
            r += 4;
        }
    }
}

/// e^x, 4 lanes (Cephes expf: ~1 ulp; arguments below -87.3 give ~1.2e-38).
#[inline(always)]
pub unsafe fn exp_ps(x: __m128) -> __m128 {
    let x = _mm_min_ps(_mm_max_ps(x, _mm_set1_ps(-87.336_54)), _mm_set1_ps(88.376_26));
    let fx = _mm_floor_ps(_mm_add_ps(_mm_mul_ps(x, _mm_set1_ps(std::f32::consts::LOG2_E)), _mm_set1_ps(0.5)));
    let r = _mm_sub_ps(x, _mm_mul_ps(fx, _mm_set1_ps(0.693_359_4)));
    let r = _mm_sub_ps(r, _mm_mul_ps(fx, _mm_set1_ps(-2.121_944_4e-4)));
    let z = _mm_mul_ps(r, r);
    let mut y = _mm_set1_ps(1.987_569_1e-4);
    for c in [1.398_199_9e-3f32, 8.333_452e-3, 4.166_579_6e-2, 1.666_666_5e-1, 5.000_000_1e-1] {
        y = _mm_add_ps(_mm_mul_ps(y, r), _mm_set1_ps(c));
    }
    let y = _mm_add_ps(_mm_add_ps(_mm_mul_ps(y, z), r), _mm_set1_ps(1.0));
    let e = _mm_slli_epi32::<23>(_mm_add_epi32(_mm_cvttps_epi32(fx), _mm_set1_epi32(127)));
    _mm_mul_ps(y, _mm_castsi128_ps(e))
}

/// GELU (erf form), 4 lanes: 0.5 x (1 + erf(x / sqrt 2)) with erfc from Numerical Recipes `erfcc`.
#[inline(always)]
pub unsafe fn gelu_ps(x: __m128) -> __m128 {
    let one = _mm_set1_ps(1.0);
    let ax = _mm_andnot_ps(_mm_set1_ps(-0.0), x);
    let z = _mm_mul_ps(ax, _mm_set1_ps(std::f32::consts::FRAC_1_SQRT_2));
    let t = _mm_div_ps(one, _mm_add_ps(one, _mm_mul_ps(_mm_set1_ps(0.5), z)));
    let mut p = _mm_set1_ps(0.170_872_77);
    for c in [-0.822_152_23f32, 1.488_515_87, -1.135_203_98, 0.278_868_07, -0.186_288_06, 0.096_784_18, 0.374_091_96, 1.000_023_68, -1.265_512_23] {
        p = _mm_add_ps(_mm_mul_ps(p, t), _mm_set1_ps(c));
    }
    let erfc = _mm_mul_ps(t, exp_ps(_mm_sub_ps(p, _mm_mul_ps(z, z))));
    // 1 + erf(x / sqrt 2): 2 - erfc(z) for x >= 0, erfc(z) below
    let s = _mm_blendv_ps(erfc, _mm_sub_ps(_mm_set1_ps(2.0), erfc), _mm_cmpge_ps(x, _mm_setzero_ps()));
    _mm_mul_ps(_mm_mul_ps(_mm_set1_ps(0.5), x), s)
}

/// In place: v[j] = exp(v[j] - max v); returns the sum.
fn softmax_unnorm(v: &mut [f32]) -> f32 {
    let mut mx = f32::NEG_INFINITY;
    // SAFETY: SSE on in-bounds chunks
    unsafe {
        let mut m = _mm_set1_ps(f32::NEG_INFINITY);
        let ch = v.chunks_exact(4);
        for c in ch.clone() {
            m = _mm_max_ps(m, _mm_loadu_ps(c.as_ptr()));
        }
        let mut t = [0f32; 4];
        _mm_storeu_ps(t.as_mut_ptr(), m);
        mx = t.iter().chain(ch.remainder()).cloned().fold(mx, f32::max);
    }
    let mut sum = 0f32;
    // SAFETY: SSE on in-bounds chunks
    unsafe {
        let m = _mm_set1_ps(mx);
        let mut acc = _mm_setzero_ps();
        let mut ch = v.chunks_exact_mut(4);
        for c in &mut ch {
            let e = exp_ps(_mm_sub_ps(_mm_loadu_ps(c.as_ptr()), m));
            _mm_storeu_ps(c.as_mut_ptr(), e);
            acc = _mm_add_ps(acc, e);
        }
        let mut t = [0f32; 4];
        _mm_storeu_ps(t.as_mut_ptr(), acc);
        sum += t.iter().sum::<f32>();
        let rem = ch.into_remainder();
        if !rem.is_empty() {
            let mut t = [f32::NEG_INFINITY; 4];
            t[..rem.len()].copy_from_slice(rem);
            let e = exp_ps(_mm_sub_ps(_mm_loadu_ps(t.as_ptr()), m));
            _mm_storeu_ps(t.as_mut_ptr(), e);
            rem.copy_from_slice(&t[..rem.len()]);
            sum += rem.iter().sum::<f32>();
        }
    }
    sum
}

/// The reference LayerNorm (f64 sums).
fn layer_norm(x: &mut [f32], g: &[f32], b: &[f32], eps: f32) {
    let n = x.len() as f64;
    let mean = x.iter().map(|&v| v as f64).sum::<f64>() / n;
    let var = x.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n;
    let rstd = 1.0 / (var + eps as f64).sqrt();
    for ((v, &gg), &bb) in x.iter_mut().zip(g).zip(b) {
        *v = ((*v as f64 - mean) * rstd) as f32 * gg + bb;
    }
}

// ------------------------------------------------------------------------------------------------ the model

struct PLayer {
    qkv: Packed,
    qkv_b: Vec<f32>,
    o: Packed,
    o_b: Vec<f32>,
    up: Packed,
    up_b: Vec<f32>,
    down: Packed,
    down_b: Vec<f32>,
}

/// Rows per pass: inputs are batched up to this many tokens (activation buffers ~10 KiB per row).
const PASS_ROWS: usize = 4096;
/// Row block of a GEMM task (64 rows: x block in L2, the panel reused 16 times).
const MB: usize = 64;
/// Queries per attention task.
const QB: usize = 64;

pub struct CpuSse {
    pool: Pool,
    layers: Vec<PLayer>,
    pub weight_bytes: usize,
}

impl CpuSse {
    /// Packs the model's weights (f32, ~4x the Q8_0 size) and starts `threads - 1` workers at `nice`.
    pub fn new(m: &Model, threads: usize, nice: i32) -> CpuSse {
        let pool = Pool::new(threads, nice);
        let slots: Vec<Mutex<Option<PLayer>>> = m.layers.iter().map(|_| Mutex::new(None)).collect();
        pool.run(m.layers.len(), &|i| {
            let l = &m.layers[i];
            let (qkv, o, up, down) = (Packed::from_mat(&l.qkv), Packed::from_mat(&l.o), Packed::from_mat(&l.up), Packed::from_mat(&l.down));
            let p = PLayer {
                qkv_b: pad(&l.qkv_b, qkv.np),
                o_b: pad(&l.o_b, o.np),
                up_b: pad(&l.up_b, up.np),
                down_b: pad(&l.down_b, down.np),
                qkv,
                o,
                up,
                down,
            };
            *slots[i].lock().unwrap() = Some(p);
        });
        let layers: Vec<PLayer> = slots.into_iter().map(|s| s.into_inner().unwrap().unwrap()).collect();
        let weight_bytes = layers.iter().map(|l| l.qkv.bytes() + l.o.bytes() + l.up.bytes() + l.down.bytes()).sum();
        CpuSse { pool, layers, weight_bytes }
    }

    pub fn threads(&self) -> usize {
        self.pool.threads()
    }

    /// Embeddings of each sequence (ids include [CLS]/[SEP]); `normalize` = L2. Inputs are batched in passes of up
    /// to `PASS_ROWS` tokens, in order.
    pub fn embed(&self, m: &Model, seqs: &[Vec<u32>], normalize: bool) -> Vec<Vec<f32>> {
        let mut out = Vec::with_capacity(seqs.len());
        let mut i = 0;
        while i < seqs.len() {
            let (mut j, mut t) = (i, 0);
            while j < seqs.len() && (j == i || t + seqs[j].len() <= PASS_ROWS) {
                t += seqs[j].len();
                j += 1;
            }
            out.extend(self.pass(m, &seqs[i..j], normalize));
            i = j;
        }
        out
    }

    /// y = x W^T with the epilogue, over the pool.
    fn gemm(&self, x: &[f32], t: usize, w: &Packed, epi: Epi, y: &mut [f32]) {
        let (ldx, ldy) = (w.k, w.n);
        assert!(x.len() >= t * ldx && y.len() >= t * ldy);
        let rb = t.div_ceil(MB);
        let want = self.pool.threads() * 4;
        let pg = (w.np * rb).div_ceil(want).clamp(1, w.np);
        let groups = w.np.div_ceil(pg);
        let (xp, yp) = (x.as_ptr() as usize, Out(y.as_mut_ptr()));
        self.pool.run(rb * groups, &|task| {
            let (b, g) = (task / groups, task % groups);
            let (r0, r1) = (b * MB, ((b + 1) * MB).min(t));
            let (p0, p1) = (g * pg, ((g + 1) * pg).min(w.np));
            let yp = yp;
            // SAFETY: rows r0..r1 and panels p0..p1 are this task's own; x and y hold t rows (asserted)
            unsafe { gemm_block(xp as *const f32, ldx, r0, r1, w.view(), p0, p1, epi, yp.0, ldy) };
        });
    }

    /// Rows in parallel: x[r] = LN(x[r] + add[r]) (`add` empty: LN only).
    fn add_norm(&self, x: &mut [f32], add: &[f32], h: usize, g: &[f32], b: &[f32], eps: f32) {
        let t = x.len() / h;
        let chunk = t.div_ceil(self.pool.threads() * 2).max(1);
        let xp = Out(x.as_mut_ptr());
        self.pool.run(t.div_ceil(chunk), &|c| {
            let xp = xp;
            for r in c * chunk..((c + 1) * chunk).min(t) {
                // SAFETY: each task its own rows
                let row = unsafe { std::slice::from_raw_parts_mut(xp.0.add(r * h), h) };
                if !add.is_empty() {
                    for (a, &v) in row.iter_mut().zip(&add[r * h..(r + 1) * h]) {
                        *a += v;
                    }
                }
                layer_norm(row, g, b, eps);
            }
        });
    }

    fn pass(&self, m: &Model, seqs: &[Vec<u32>], normalize: bool) -> Vec<Vec<f32>> {
        let hp = &m.hp;
        let (h, nh, d) = (hp.hidden, hp.heads, hp.head_dim());
        let starts: Vec<usize> = seqs.iter().scan(0, |a, s| {
            let r = *a;
            *a += s.len();
            Some(r)
        }).collect();
        let t: usize = seqs.iter().map(Vec::len).sum();
        let mut x = vec![0f32; t * h];
        {
            let xp = Out(x.as_mut_ptr());
            self.pool.run(seqs.len(), &|s| {
                let xp = xp;
                // SAFETY: each input its own rows
                let rows = unsafe { std::slice::from_raw_parts_mut(xp.0.add(starts[s] * h), seqs[s].len() * h) };
                m.embed_rows(&seqs[s], rows);
            });
        }
        self.add_norm(&mut x, &[], h, &m.emb_ln_g, &m.emb_ln_b, hp.eps);
        let ffn = hp.ffn;
        let (mut qkv, mut att, mut o, mut f) = (vec![0f32; t * 3 * h], vec![0f32; t * h], vec![0f32; t * h], vec![0f32; t * ffn]);
        let scale = 1.0 / (d as f32).sqrt();
        // attention tasks: (input, head, query block)
        let mut tasks = vec![];
        for (s, q) in seqs.iter().enumerate() {
            for hd in 0..nh {
                for qb in 0..q.len().div_ceil(QB) {
                    tasks.push((s, hd, qb));
                }
            }
        }
        // K and V of every (input, head) packed once per layer: K as panels of 8 keys over d, V as panels of 8
        // channels over the keys; offsets per (input, head)
        let mut kv_off = Vec::with_capacity(seqs.len() * nh);
        let mut kv_len = 0;
        for q in seqs {
            for _ in 0..nh {
                let kn = q.len().div_ceil(8) * 8 * d;
                kv_off.push((kv_len, kv_len + kn));
                kv_len += kn + q.len() * d;
            }
        }
        let mut kv = vec![0f32; kv_len];
        for (li, l) in self.layers.iter().enumerate() {
            let ml = &m.layers[li];
            self.gemm(&x, t, &l.qkv, Epi::Bias(&l.qkv_b), &mut qkv);
            {
                let kvp = Out(kv.as_mut_ptr());
                let qkv = &qkv;
                let kv_off = &kv_off;
                self.pool.run(seqs.len() * nh, &|i| {
                    let (s, hd) = (i / nh, i % nh);
                    let (r0, len) = (starts[s], seqs[s].len());
                    let (ko, vo) = kv_off[i];
                    let kvp = kvp;
                    // SAFETY: this (input, head)'s own region of kv
                    let kb = unsafe { std::slice::from_raw_parts_mut(kvp.0.add(ko), vo - ko) };
                    let vb = unsafe { std::slice::from_raw_parts_mut(kvp.0.add(vo), len * d) };
                    kb[(len / 8) * 8 * d..].fill(0.0); // the last panel's padding
                    for j in 0..len {
                        let base = (r0 + j) * 3 * h + hd * d;
                        let (kr, vr) = (&qkv[base + h..base + h + d], &qkv[base + 2 * h..base + 2 * h + d]);
                        let (p, jj) = (j / 8, j % 8);
                        for (c, &v) in kr.iter().enumerate() {
                            kb[(p * d + c) * 8 + jj] = v;
                        }
                        for cb in 0..d / 8 {
                            vb[(cb * len + j) * 8..][..8].copy_from_slice(&vr[cb * 8..cb * 8 + 8]);
                        }
                    }
                });
            }
            {
                let ap = Out(att.as_mut_ptr());
                let qkv = &qkv;
                self.pool.run(tasks.len(), &|i| {
                    let (s, hd, qb) = tasks[i];
                    let (r0, len) = (starts[s], seqs[s].len());
                    let (q0, q1) = (qb * QB, ((qb + 1) * QB).min(len));
                    let (ko, vo) = kv_off[s * nh + hd];
                    let kp = PView { n: len, k: d, np: len.div_ceil(8), data: &kv[ko..vo] };
                    let vp = PView { n: d, k: len, np: d / 8, data: &kv[vo..vo + len * d] };
                    let qn = q1 - q0;
                    let mut p = vec![0f32; qn * len];
                    let ap = ap;
                    // SAFETY: Q rows of this input and head (stride 3h); the output rows q0..q1, columns of this head
                    unsafe {
                        gemm_block(qkv.as_ptr().add((r0 + q0) * 3 * h + hd * d), 3 * h, 0, qn, kp, 0, kp.np, Epi::Scale(scale), p.as_mut_ptr(), len);
                    }
                    let mut inv = vec![0f32; qn];
                    for (i, pr) in p.chunks_exact_mut(len).enumerate() {
                        inv[i] = 1.0 / softmax_unnorm(pr);
                    }
                    let zero = [0f32; 64];
                    let dst = unsafe { ap.0.add((r0 + q0) * h + hd * d) };
                    unsafe { gemm_block(p.as_ptr(), len, 0, qn, vp, 0, vp.np, Epi::Bias(&zero[..vp.np * 8]), dst, h) };
                    for (i, &v) in inv.iter().enumerate() {
                        // SAFETY: this task's output row, this head's d columns
                        let o = unsafe { std::slice::from_raw_parts_mut(dst.add(i * h), d) };
                        o.iter_mut().for_each(|a| *a *= v);
                    }
                });
            }
            self.gemm(&att, t, &l.o, Epi::Bias(&l.o_b), &mut o);
            self.add_norm(&mut x, &o, h, &ml.ln1_g, &ml.ln1_b, hp.eps);
            self.gemm(&x, t, &l.up, Epi::BiasGelu(&l.up_b), &mut f);
            self.gemm(&f, t, &l.down, Epi::Bias(&l.down_b), &mut o);
            self.add_norm(&mut x, &o, h, &ml.ln2_g, &ml.ln2_b, hp.eps);
        }
        seqs.iter()
            .zip(&starts)
            .map(|(q, &r0)| {
                let rows = &x[r0 * h..(r0 + q.len()) * h];
                let mut v = match hp.pooling {
                    Pooling::Cls => rows[..h].to_vec(),
                    Pooling::Mean => {
                        let mut o = vec![0f32; h];
                        for r in rows.chunks_exact(h) {
                            o.iter_mut().zip(r).for_each(|(a, &b)| *a += b);
                        }
                        o.iter_mut().for_each(|v| *v /= q.len() as f32);
                        o
                    }
                };
                if normalize {
                    crate::cpu::l2(&mut v);
                }
                v
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn erf64(x: f64) -> f64 {
        crate::cpu::erf(x)
    }

    #[test]
    fn exp_accuracy() {
        let mut worst = 0f64;
        let mut x = -87.0f32;
        while x < 88.0 {
            let v = [x, x + 0.013, x + 0.029, x + 0.041];
            let mut o = [0f32; 4];
            unsafe { _mm_storeu_ps(o.as_mut_ptr(), exp_ps(_mm_loadu_ps(v.as_ptr()))) };
            for (a, b) in v.iter().zip(o) {
                let e = (*a as f64).exp();
                worst = worst.max(((b as f64) - e).abs() / e);
            }
            x += 0.0517;
        }
        assert!(worst < 4e-7, "exp relative error {worst:e}");
    }

    #[test]
    fn gelu_accuracy() {
        let mut worst = 0f64;
        let mut x = -12.0f32;
        while x < 12.0 {
            let v = [x, x + 0.0011, x + 0.0023, x + 0.0037];
            let mut o = [0f32; 4];
            unsafe { _mm_storeu_ps(o.as_mut_ptr(), gelu_ps(_mm_loadu_ps(v.as_ptr()))) };
            for (a, b) in v.iter().zip(o) {
                let a = *a as f64;
                let e = 0.5 * a * (1.0 + erf64(a * std::f64::consts::FRAC_1_SQRT_2));
                // absolute error against the f64 GELU, relative to max(1, |x|) (f32 rounding is ~6e-8 of that)
                worst = worst.max((b as f64 - e).abs() / a.abs().max(1.0));
            }
            x += 0.00731;
        }
        assert!(worst < 5e-7, "gelu error {worst:e}");
    }

    #[test]
    fn gemm_matches_naive() {
        let (t, n, k) = (37, 21, 45);
        let x: Vec<f32> = (0..t * k).map(|i| ((i * 7919 % 1000) as f32 / 500.0) - 1.0).collect();
        let w: Vec<f32> = (0..n * k).map(|i| ((i * 104729 % 1000) as f32 / 500.0) - 1.0).collect();
        let bias: Vec<f32> = (0..n).map(|i| i as f32 * 0.01).collect();
        let mut data = Vec::new();
        let (nn, kk, np) = Packed::from_fn(n, k, &mut data, |o, c| w[o * k + c]);
        let p = Packed { n: nn, k: kk, np, data };
        let b = pad(&bias, np);
        for threads in [1, 3] {
            let c = CpuSse { pool: Pool::new(threads, 0), layers: vec![], weight_bytes: 0 };
            let mut y = vec![0f32; t * n];
            c.gemm(&x, t, &p, Epi::Bias(&b), &mut y);
            for r in 0..t {
                for o in 0..n {
                    let e: f64 = (0..k).map(|i| x[r * k + i] as f64 * w[o * k + i] as f64).sum::<f64>() + bias[o] as f64;
                    assert!((y[r * n + o] as f64 - e).abs() < 1e-4, "y[{r},{o}] {} vs {e}", y[r * n + o]);
                }
            }
        }
    }

    #[test]
    fn softmax_matches() {
        let v: Vec<f32> = (0..37).map(|i| (i as f32 * 0.37).sin() * 5.0).collect();
        let mut a = v.clone();
        let s = softmax_unnorm(&mut a);
        let mx = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f64> = v.iter().map(|&x| ((x - mx) as f64).exp()).collect();
        let es: f64 = e.iter().sum();
        assert!((s as f64 - es).abs() / es < 1e-6);
        for (x, y) in a.iter().zip(&e) {
            assert!((*x as f64 - y).abs() < 1e-6 * y.max(1e-3));
        }
    }
}
