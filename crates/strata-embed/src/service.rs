//! The embedder as a service: one worker thread owns the device. The GPU state is created on the
//! first request (or at start with `Residency::Resident`) and dropped after `idle_release` without
//! requests, which destroys the CUDA context, so an idle service holds no VRAM. When the GPU cannot
//! be used (no device, too little free memory) requests run on the CPU if `cpu_fallback` is set.
use crate::cpu::Cpu;
use crate::cpu_sse::CpuSse;
use crate::gpu::{Act, Gpu, Weights};
use crate::model::Model;
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Cuda,
    Cpu,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Residency {
    /// load on the first request, release after `idle_release` (0 = never)
    OnDemand,
    /// load at start and keep
    Resident,
}

#[derive(Clone, Debug)]
pub struct Options {
    pub backend: Backend,
    /// CUDA device index as the process sees it
    pub gpu: i32,
    /// how to name the card in logs and /health (the physical index when CUDA_VISIBLE_DEVICES was set for it)
    pub gpu_label: String,
    pub act: Act,
    pub weights: Weights,
    pub residency: Residency,
    pub idle_release: Duration,
    /// rows per device pass (scratch is sized for this)
    pub max_batch_tokens: usize,
    pub max_batch_seqs: usize,
    /// do not load if less than this would stay free on the card
    pub min_free_bytes: usize,
    /// hosted in the engine process: share its CUDA context (see `Gpu::new`)
    pub shared_context: bool,
    pub cpu_fallback: bool,
    pub cpu_threads: usize,
    /// EM7: the SSE serving path (false: the f32 reference)
    pub cpu_sse: bool,
    /// EM7: nice value of the CPU threads
    pub cpu_nice: i32,
}

#[derive(Clone, Debug, Default)]
pub struct Status {
    pub loaded: bool,
    pub device: String,
    pub arena_bytes: usize,
    pub weight_bytes: usize,
    pub loads: u64,
    pub releases: u64,
    pub requests: u64,
    pub last_error: Option<String>,
}

pub struct Output {
    pub vectors: Vec<Vec<f32>>,
    pub backend: String,
}

enum Job {
    Embed(Vec<Vec<u32>>, bool, mpsc::Sender<Result<Output, String>>),
    /// drop the GPU state now; replies with the bytes returned to the device
    Release(mpsc::Sender<usize>),
}

pub struct Service {
    tx: Mutex<mpsc::Sender<Job>>,
    pub status: Arc<Mutex<Status>>,
    pub model: Arc<Model>,
}

impl Service {
    pub fn start(model: Arc<Model>, opt: Options) -> Service {
        let (tx, rx) = mpsc::channel::<Job>();
        let status = Arc::new(Mutex::new(Status { device: "none".into(), ..Default::default() }));
        let (m, st) = (model.clone(), status.clone());
        std::thread::Builder::new()
            .name("embed-worker".into())
            .spawn(move || worker(m, opt, rx, st))
            .expect("spawn worker");
        Service { tx: Mutex::new(tx), status, model }
    }

    /// Embed pre-tokenised sequences (blocking; call from a blocking context).
    pub fn embed(&self, seqs: Vec<Vec<u32>>, normalize: bool) -> Result<Output, String> {
        let (rtx, rrx) = mpsc::channel();
        self.tx.lock().unwrap().send(Job::Embed(seqs, normalize, rtx)).map_err(|_| "worker gone".to_string())?;
        rrx.recv().map_err(|_| "worker gone".to_string())?
    }

    /// Release the GPU state now (a host program that needs the memory); returns the bytes freed. Waits for a
    /// request in flight to finish. The next request loads again (or runs on the CPU if memory is still short).
    pub fn release(&self) -> usize {
        let (rtx, rrx) = mpsc::channel();
        if self.tx.lock().unwrap().send(Job::Release(rtx)).is_err() {
            return 0;
        }
        rrx.recv().unwrap_or(0)
    }

    /// A cheap handle for `release` from other threads.
    pub fn releaser(&self) -> impl Fn() -> usize + Send + Sync + 'static {
        let tx = self.tx.lock().unwrap().clone();
        let tx = Mutex::new(tx);
        move || {
            let (rtx, rrx) = mpsc::channel();
            if tx.lock().unwrap().send(Job::Release(rtx)).is_err() {
                return 0;
            }
            rrx.recv().unwrap_or(0)
        }
    }
}

fn worker(m: Arc<Model>, opt: Options, rx: mpsc::Receiver<Job>, st: Arc<Mutex<Status>>) {
    let cpu = Cpu { threads: opt.cpu_threads };
    // EM7: the serving CPU path: weights packed at start on the CPU backend, on the first fallback otherwise
    crate::cpu_sse::set_nice(opt.cpu_nice);
    let mut sse: Option<CpuSse> = None;
    let mk_sse = |sse: &mut Option<CpuSse>, st: &Arc<Mutex<Status>>| {
        if opt.cpu_sse && sse.is_none() {
            let t0 = Instant::now();
            let c = CpuSse::new(&m, opt.cpu_threads, opt.cpu_nice);
            eprintln!(
                "[embed] CPU (SSE) ready in {:.0} ms: {} threads at nice {}, weights {:.1} MiB f32",
                t0.elapsed().as_secs_f64() * 1e3,
                c.threads(),
                opt.cpu_nice,
                c.weight_bytes as f64 / 1048576.0
            );
            let mut s = st.lock().unwrap();
            s.device = format!("cpu ({} threads)", c.threads());
            s.weight_bytes = c.weight_bytes;
            *sse = Some(c);
        }
    };
    if opt.backend == Backend::Cpu {
        mk_sse(&mut sse, &st);
    }
    let mut gpu: Option<Gpu> = None;
    let mut last_use = Instant::now();
    // after a failed load, requests go to the CPU for RETRY without re-creating a context each time
    const RETRY: Duration = Duration::from_secs(30);
    let mut retry_at: Option<Instant> = None;
    let load = |gpu: &mut Option<Gpu>, st: &Arc<Mutex<Status>>, retry_at: &mut Option<Instant>| -> Result<(), String> {
        if gpu.is_some() || opt.backend != Backend::Cuda {
            return Ok(());
        }
        if let Some(t) = *retry_at {
            if Instant::now() < t {
                return Err("GPU load failed recently; retrying later".into());
            }
        }
        let t0 = Instant::now();
        let r = Gpu::new(&m, opt.gpu, opt.act, opt.weights, opt.max_batch_tokens, opt.max_batch_seqs, opt.min_free_bytes, opt.shared_context)
            .map_err(|e| e.replace(&format!("GPU {}", opt.gpu), &format!("GPU {}", opt.gpu_label)));
        *retry_at = if r.is_err() { Some(Instant::now() + RETRY) } else { None };
        let g = r?;
        let mut s = st.lock().unwrap();
        s.loaded = true;
        s.device = format!("cuda:{} (act {}, weights {})", opt.gpu_label, opt.act.name(), opt.weights.name());
        s.arena_bytes = g.arena_bytes;
        s.weight_bytes = g.weight_bytes;
        s.loads += 1;
        eprintln!(
            "[embed] loaded on cuda:{} in {:.0} ms: arena {:.1} MiB (weights {:.1} MiB), act {}",
            opt.gpu_label,
            t0.elapsed().as_secs_f64() * 1e3,
            g.arena_bytes as f64 / 1048576.0,
            g.weight_bytes as f64 / 1048576.0,
            opt.act.name()
        );
        *gpu = Some(g);
        Ok(())
    };
    if opt.residency == Residency::Resident {
        if let Err(e) = load(&mut gpu, &st, &mut retry_at) {
            eprintln!("[embed] initial load failed: {e}");
            st.lock().unwrap().last_error = Some(e);
        }
    }
    loop {
        let wait = if gpu.is_some() && opt.residency == Residency::OnDemand && !opt.idle_release.is_zero() {
            opt.idle_release.saturating_sub(last_use.elapsed())
        } else {
            Duration::from_secs(3600)
        };
        let job = match rx.recv_timeout(wait) {
            Ok(j) => j,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if gpu.is_some() && opt.residency == Residency::OnDemand && !opt.idle_release.is_zero() && last_use.elapsed() >= opt.idle_release {
                    gpu = None; // Drop resets the device: the process returns all VRAM
                    let mut s = st.lock().unwrap();
                    s.loaded = false;
                    s.releases += 1;
                    s.arena_bytes = 0;
                    eprintln!("[embed] idle {:?}: released cuda:{}", opt.idle_release, opt.gpu_label);
                }
                continue;
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => return,
        };
        let (seqs, normalize, reply) = match job {
            Job::Embed(a, b, c) => (a, b, c),
            Job::Release(r) => {
                let n = gpu.as_ref().map_or(0, |g| g.arena_bytes);
                if gpu.take().is_some() {
                    let mut s = st.lock().unwrap();
                    s.loaded = false;
                    s.releases += 1;
                    s.arena_bytes = 0;
                    eprintln!("[embed] released cuda:{} on request ({:.1} MiB)", opt.gpu_label, n as f64 / 1048576.0);
                    // the memory is short now: stay on the CPU for a while rather than reload at once
                    retry_at = Some(Instant::now() + RETRY);
                }
                let _ = r.send(n);
                continue;
            }
        };
        st.lock().unwrap().requests += 1;
        if let Err(e) = load(&mut gpu, &st, &mut retry_at) {
            if retry_at.is_none() || !e.starts_with("GPU load failed recently") {
                st.lock().unwrap().last_error = Some(e.clone());
            }
            if !opt.cpu_fallback {
                let _ = reply.send(Err(format!("GPU unavailable: {e}")));
                continue;
            }
            eprintln!("[embed] GPU unavailable, CPU fallback: {e}");
        }
        let res = match gpu.as_mut() {
            Some(g) => run_gpu(g, &m, &seqs, normalize, opt.max_batch_tokens, opt.max_batch_seqs).map(|v| Output {
                vectors: v,
                backend: format!("cuda:{}", opt.gpu_label),
            }),
            None => {
                mk_sse(&mut sse, &st);
                Ok(Output {
                    vectors: match sse.as_ref() {
                        Some(c) => c.embed(&m, &seqs, normalize),
                        None => cpu.embed(&m, &seqs, normalize),
                    },
                    backend: "cpu".into(),
                })
            }
        };
        if let Err(e) = &res {
            // a device fault leaves the context unusable: drop it, the next request reloads
            st.lock().unwrap().last_error = Some(e.clone());
            gpu = None;
            st.lock().unwrap().loaded = false;
        }
        last_use = Instant::now();
        let _ = reply.send(res);
    }
}

/// Split into device passes of at most `max_t` rows / `max_s` sequences, keeping input order.
/// Sequences are taken longest first so passes stay full.
fn run_gpu(g: &mut Gpu, m: &Model, seqs: &[Vec<u32>], normalize: bool, max_t: usize, max_s: usize) -> Result<Vec<Vec<f32>>, String> {
    let mut order: Vec<usize> = (0..seqs.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(seqs[i].len()));
    let mut out = vec![Vec::new(); seqs.len()];
    let mut i = 0;
    while i < order.len() {
        let mut j = i;
        let mut t = 0;
        while j < order.len() && j - i < max_s && t + seqs[order[j]].len() <= max_t {
            t += seqs[order[j]].len();
            j += 1;
        }
        if j == i {
            return Err(format!("sequence of {} tokens exceeds max_batch_tokens {max_t}", seqs[order[i]].len()));
        }
        let batch: Vec<Vec<u32>> = order[i..j].iter().map(|&k| seqs[k].clone()).collect();
        let v = g.embed(m, &batch, normalize)?;
        for (&k, e) in order[i..j].iter().zip(v) {
            out[k] = e;
        }
        i = j;
    }
    Ok(out)
}
