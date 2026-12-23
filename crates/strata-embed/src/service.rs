//! The embedder as a service: one worker thread owns the device. The GPU state is created on the
//! first request (or at start with `Residency::Resident`) and dropped after `idle_release` without
//! requests, which destroys the CUDA context, so an idle service holds no VRAM. When the GPU cannot
//! be used (no device, too little free memory) requests run on the CPU if `cpu_fallback` is set.
use crate::cpu::Cpu;
use crate::cpu_sse::CpuSse;
use crate::gpu::{Act, Gpu, Weights};
use crate::model::Model;
use std::io::Write;
use std::panic::AssertUnwindSafe;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, MutexGuard};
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

/// An embedding job: the sequences, whether to normalise, a flag the client's handler sets when it goes away, and where the answer goes.
type EmbedJob = (Vec<Vec<u32>>, bool, Arc<AtomicBool>, mpsc::Sender<Result<Output, String>>);

enum Job {
    Embed(EmbedJob),
    /// drop the GPU state now; replies with the bytes returned to the device
    Release(mpsc::Sender<usize>),
}

/// Jobs the queue may hold before a request is refused (STRATA_EMBED_MAX_QUEUE overrides it): a client that retries while the worker
/// is busy must not pile up work the worker computes in full.
const MAX_QUEUE: usize = 32;
/// The worker looks at a job's cancel flag between chunks of this many sequences.
const CHUNK_SEQS: usize = 32;

pub struct Service {
    tx: Mutex<mpsc::Sender<Job>>,
    pub status: Arc<Mutex<Status>>,
    pub model: Arc<Model>,
    queued: Arc<AtomicUsize>,
    alive: Arc<AtomicBool>,
    max_queue: usize,
}

/// A write to stderr that cannot panic: under a journald stream that fails, `eprintln!` panics, and a panic on the worker thread would
/// take the whole embedder down with every later request answered "worker gone".
fn log(msg: &str) {
    let _ = writeln!(std::io::stderr(), "{msg}");
}

/// The status lock survives a panic that held it (the data is plain counters and text).
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Service {
    pub fn start(model: Arc<Model>, opt: Options) -> Service {
        let max_queue = std::env::var("STRATA_EMBED_MAX_QUEUE").ok().and_then(|v| v.parse().ok()).unwrap_or(MAX_QUEUE);
        Service::start_with_queue(model, opt, max_queue)
    }

    pub fn start_with_queue(model: Arc<Model>, opt: Options, max_queue: usize) -> Service {
        let (tx, rx) = mpsc::channel::<Job>();
        let status = Arc::new(Mutex::new(Status { device: "none".into(), ..Default::default() }));
        let (m, st) = (model.clone(), status.clone());
        let queued = Arc::new(AtomicUsize::new(0));
        let alive = Arc::new(AtomicBool::new(true));
        let (q, al) = (queued.clone(), alive.clone());
        std::thread::Builder::new()
            .name("embed-worker".into())
            .spawn(move || {
                // a panic inside a job is caught there; one that gets out of the loop means the worker cannot be trusted: end the
                // process, so that /health does not say "ok" over a dead worker and the unit's Restart= brings the service back
                let r = std::panic::catch_unwind(AssertUnwindSafe(|| worker(m, opt, rx, st, q)));
                al.store(false, Ordering::Release);
                if r.is_err() {
                    log("[embed] the worker thread panicked; exiting so that the service is restarted");
                    std::process::exit(70);
                }
            })
            .expect("spawn worker");
        Service { tx: Mutex::new(tx), status, model, queued, alive, max_queue }
    }

    pub fn worker_alive(&self) -> bool {
        self.alive.load(Ordering::Acquire)
    }

    /// jobs waiting for the worker
    pub fn queued(&self) -> usize {
        self.queued.load(Ordering::Acquire)
    }

    /// Embed pre-tokenised sequences (blocking; call from a blocking context). `cancel` is set when the client is gone.
    pub fn embed(&self, seqs: Vec<Vec<u32>>, normalize: bool, cancel: Arc<AtomicBool>) -> Result<Output, String> {
        if !self.worker_alive() {
            return Err("worker gone".to_string());
        }
        if self.queued.fetch_add(1, Ordering::AcqRel) >= self.max_queue {
            self.queued.fetch_sub(1, Ordering::AcqRel);
            return Err(format!("the embedding queue is full ({} requests waiting); retry shortly", self.max_queue));
        }
        let (rtx, rrx) = mpsc::channel();
        if lock(&self.tx).send(Job::Embed((seqs, normalize, cancel, rtx))).is_err() {
            self.queued.fetch_sub(1, Ordering::AcqRel);
            return Err("worker gone".to_string());
        }
        rrx.recv().map_err(|_| "worker gone".to_string())?
    }

    /// Release the GPU state now (a host program that needs the memory); returns the bytes freed. Waits for a
    /// request in flight to finish. The next request loads again (or runs on the CPU if memory is still short).
    pub fn release(&self) -> usize {
        let (rtx, rrx) = mpsc::channel();
        if lock(&self.tx).send(Job::Release(rtx)).is_err() {
            return 0;
        }
        rrx.recv().unwrap_or(0)
    }

    /// A cheap handle for `release` from other threads.
    pub fn releaser(&self) -> impl Fn() -> usize + Send + Sync + 'static {
        let tx = lock(&self.tx).clone();
        let tx = Mutex::new(tx);
        move || {
            let (rtx, rrx) = mpsc::channel();
            if lock(&tx).send(Job::Release(rtx)).is_err() {
                return 0;
            }
            rrx.recv().unwrap_or(0)
        }
    }
}

/// What the status says when no GPU context exists.
fn gpu_dropped(s: &mut Status, device: &str) {
    s.loaded = false;
    s.arena_bytes = 0;
    s.weight_bytes = 0;
    s.device = device.into();
    s.releases += 1;
}

fn worker(m: Arc<Model>, opt: Options, rx: mpsc::Receiver<Job>, st: Arc<Mutex<Status>>, queued: Arc<AtomicUsize>) {
    let cpu = Cpu { threads: opt.cpu_threads };
    // EM7: the serving CPU path: weights packed at start on the CPU backend, on the first fallback otherwise
    crate::cpu_sse::set_nice(opt.cpu_nice);
    let mut sse: Option<CpuSse> = None;
    let mk_sse = |sse: &mut Option<CpuSse>, st: &Arc<Mutex<Status>>| {
        if opt.cpu_sse && sse.is_none() {
            let t0 = Instant::now();
            let c = CpuSse::new(&m, opt.cpu_threads, opt.cpu_nice);
            log(&format!(
                "[embed] CPU (SSE) ready in {:.0} ms: {} threads at nice {}, weights {:.1} MiB f32",
                t0.elapsed().as_secs_f64() * 1e3,
                c.threads(),
                opt.cpu_nice,
                c.weight_bytes as f64 / 1048576.0
            ));
            let mut s = lock(st);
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
        let mut s = lock(st);
        s.loaded = true;
        s.device = format!("cuda:{} (act {}, weights {})", opt.gpu_label, opt.act.name(), opt.weights.name());
        s.arena_bytes = g.arena_bytes;
        s.weight_bytes = g.weight_bytes;
        s.loads += 1;
        s.last_error = None; // an earlier failure is over once the card has loaded
        log(&format!(
            "[embed] loaded on cuda:{} in {:.0} ms: arena {:.1} MiB (weights {:.1} MiB), act {}",
            opt.gpu_label,
            t0.elapsed().as_secs_f64() * 1e3,
            g.arena_bytes as f64 / 1048576.0,
            g.weight_bytes as f64 / 1048576.0,
            opt.act.name()
        ));
        *gpu = Some(g);
        Ok(())
    };
    if opt.residency == Residency::Resident {
        if let Err(e) = load(&mut gpu, &st, &mut retry_at) {
            log(&format!("[embed] initial load failed: {e}"));
            lock(&st).last_error = Some(e);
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
                    gpu_dropped(&mut lock(&st), "none");
                    log(&format!("[embed] idle {:?}: released cuda:{}", opt.idle_release, opt.gpu_label));
                }
                continue;
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => return,
        };
        let (seqs, normalize, cancel, reply) = match job {
            Job::Embed((a, b, c, d)) => {
                queued.fetch_sub(1, Ordering::AcqRel);
                (a, b, c, d)
            }
            Job::Release(r) => {
                let n = gpu.as_ref().map_or(0, |g| g.arena_bytes);
                if gpu.take().is_some() {
                    gpu_dropped(&mut lock(&st), "none");
                    log(&format!("[embed] released cuda:{} on request ({:.1} MiB)", opt.gpu_label, n as f64 / 1048576.0));
                    // the memory is short now: stay on the CPU for a while rather than reload at once
                    retry_at = Some(Instant::now() + RETRY);
                }
                let _ = r.send(n);
                continue;
            }
        };
        if cancel.load(Ordering::Acquire) {
            continue; // the client is gone: nothing to compute
        }
        lock(&st).requests += 1;
        // a panic in one job answers that job with an error and drops the device context; the worker goes on
        let done = std::panic::catch_unwind(AssertUnwindSafe(|| {
            if let Err(e) = load(&mut gpu, &st, &mut retry_at) {
                if retry_at.is_none() || !e.starts_with("GPU load failed recently") {
                    lock(&st).last_error = Some(e.clone());
                }
                if !opt.cpu_fallback {
                    return Some(Err(format!("GPU unavailable: {e}")));
                }
                log(&format!("[embed] GPU unavailable, CPU fallback: {e}"));
            }
            // chunks of sequences, so that a job whose client has gone stops between them
            let mut vectors: Vec<Vec<f32>> = Vec::with_capacity(seqs.len());
            let mut on_cpu = false;
            let chunk = if gpu.is_some() { opt.max_batch_seqs.max(CHUNK_SEQS) } else { CHUNK_SEQS };
            for part in seqs.chunks(chunk) {
                if cancel.load(Ordering::Acquire) {
                    return None;
                }
                let on_gpu = match gpu.as_mut() {
                    Some(g) => match run_gpu(g, &m, part, normalize, opt.max_batch_tokens, opt.max_batch_seqs) {
                        Ok(v) => {
                            vectors.extend(v);
                            true
                        }
                        Err(e) => {
                            // a device fault leaves the context unusable: drop it, say so, and do not try the card again for RETRY
                            lock(&st).last_error = Some(e.clone());
                            gpu = None;
                            gpu_dropped(&mut lock(&st), "none");
                            retry_at = Some(Instant::now() + RETRY);
                            if !opt.cpu_fallback {
                                return Some(Err(e));
                            }
                            log(&format!("[embed] GPU error, CPU fallback for this and the next requests: {e}"));
                            false
                        }
                    },
                    None => false,
                };
                if !on_gpu {
                    on_cpu = true;
                    mk_sse(&mut sse, &st);
                    vectors.extend(match sse.as_ref() {
                        Some(c) => c.embed(&m, part, normalize),
                        None => {
                            lock(&st).device = "cpu".into();
                            cpu.embed(&m, part, normalize)
                        }
                    });
                }
            }
            let backend = if on_cpu { "cpu".to_string() } else { format!("cuda:{}", opt.gpu_label) };
            Some(Ok(Output { vectors, backend }))
        }));
        last_use = Instant::now();
        match done {
            Ok(Some(res)) => {
                let _ = reply.send(res);
            }
            Ok(None) => {} // cancelled between chunks
            Err(_) => {
                log("[embed] a job panicked; the device context is dropped and the worker goes on");
                gpu = None;
                gpu_dropped(&mut lock(&st), "none");
                lock(&st).last_error = Some("an embedding job panicked".into());
                let _ = reply.send(Err("the embedding worker hit an internal error; retry".into()));
            }
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Pooling;

    const MODEL: &str = "/home/agent/ext/embed-models/bge-small-en-v1.5-q8_0.gguf";

    fn service(max_queue: usize) -> Option<Service> {
        if !std::path::Path::new(MODEL).exists() {
            eprintln!("skipped: {MODEL} is not here");
            return None;
        }
        let model = Arc::new(Model::load(std::path::Path::new(MODEL), Some(Pooling::Cls)).ok()?);
        let opt = Options {
            backend: Backend::Cpu,
            gpu: 0,
            gpu_label: "0".into(),
            act: Act::X2,
            weights: Weights::Q8,
            residency: Residency::OnDemand,
            idle_release: Duration::from_secs(60),
            max_batch_tokens: 512,
            max_batch_seqs: 8,
            min_free_bytes: 0,
            shared_context: false,
            cpu_fallback: true,
            cpu_threads: 2,
            cpu_sse: true,
            cpu_nice: 0,
        };
        Some(Service::start_with_queue(model, opt, max_queue))
    }

    fn not_cancelled() -> Arc<AtomicBool> {
        Arc::new(AtomicBool::new(false))
    }

    /// a long job: many sequences, so the worker stays busy for a while on the CPU
    fn long_job(svc: &Service) -> Vec<Vec<u32>> {
        sized_job(svc, 16, 64)
    }

    fn sized_job(svc: &Service, seqs: usize, len: usize) -> Vec<Vec<u32>> {
        let (cls, sep) = (svc.model.tok.cls, svc.model.tok.sep);
        (0..seqs).map(|i| std::iter::once(cls).chain((0..len).map(|j| 1000 + ((i * 7 + j) % 500) as u32)).chain(std::iter::once(sep)).collect()).collect()
    }

    #[test]
    fn a_cancelled_job_is_not_computed() {
        let Some(svc) = service(8) else { return };
        let seqs = long_job(&svc);
        let t = Instant::now();
        let gone = Arc::new(AtomicBool::new(true));
        assert!(svc.embed(seqs, true, gone).is_err(), "no answer is made for a client that has gone");
        assert!(t.elapsed() < Duration::from_secs(2), "{:?}: the job was skipped, not computed", t.elapsed());
        // the worker is fine afterwards
        let one = vec![vec![svc.model.tok.cls, 2000, svc.model.tok.sep]];
        assert!(svc.embed(one, true, not_cancelled()).is_ok());
    }

    #[test]
    fn the_queue_is_bounded() {
        let Some(svc) = service(2) else { return };
        let svc = Arc::new(svc);
        let mut running = Vec::new();
        for _ in 0..3 {
            let (s, seqs) = (svc.clone(), long_job(&svc));
            running.push(std::thread::spawn(move || s.embed(seqs, true, not_cancelled())));
            std::thread::sleep(Duration::from_millis(100));
        }
        // one is being computed, two wait: the fourth is refused at once
        let one = vec![vec![svc.model.tok.cls, 2000, svc.model.tok.sep]];
        let refused = svc.embed(one, true, not_cancelled());
        assert!(refused.as_ref().err().is_some_and(|e| e.contains("queue is full")), "{:?}", refused.as_ref().err());
        for r in running {
            assert!(r.join().unwrap().is_ok());
        }
        assert_eq!(svc.queued(), 0);
    }

    #[test]
    fn a_job_that_stops_midway_leaves_the_worker_alive() {
        let Some(svc) = service(8) else { return };
        let svc = Arc::new(svc);
        let cancel = not_cancelled();
        let (s, seqs, c) = (svc.clone(), sized_job(&svc, 96, 120), cancel.clone());
        let h = std::thread::spawn(move || s.embed(seqs, true, c));
        std::thread::sleep(Duration::from_millis(200));
        cancel.store(true, Ordering::Release); // the client leaves while the worker is between chunks
        assert!(h.join().unwrap().is_err());
        assert!(svc.worker_alive());
        let one = vec![vec![svc.model.tok.cls, 2000, svc.model.tok.sep]];
        assert!(svc.embed(one, true, not_cancelled()).is_ok());
    }

    #[test]
    fn ids_with_and_without_specials_give_the_same_vector() {
        let Some(svc) = service(8) else { return };
        let (cls, sep) = (svc.model.tok.cls, svc.model.tok.sep);
        let (ids, _) = svc.model.tok.encode("the quick brown fox", 512);
        assert_eq!((ids.first(), ids.last()), (Some(&cls), Some(&sep)));
        let text = svc.embed(vec![ids.clone()], true, not_cancelled()).unwrap().vectors;
        let doubled: Vec<u32> = std::iter::once(cls).chain(ids.iter().copied()).chain(std::iter::once(sep)).collect();
        let wrong = svc.embed(vec![doubled], true, not_cancelled()).unwrap().vectors;
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        assert!(dot(&text[0], &text[0]) > 0.999);
        assert!(dot(&text[0], &wrong[0]) < 0.9999, "[CLS][CLS] .. [SEP][SEP] is a different input: the guard in server.rs matters");
    }
}
