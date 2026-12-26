use serde::Serialize;
use std::ffi::OsString;
use std::io;
use std::process::Stdio;

/// Where the engine's own log lines go: `STRATA_API_ENGINE_LOG` (appended, like the Python server's config "log": tools read `engine.log`),
/// else this process's stderr.
fn engine_stderr() -> Stdio {
    std::env::var_os("STRATA_API_ENGINE_LOG")
        .and_then(|path| std::fs::OpenOptions::new().create(true).append(true).open(path).ok())
        .map_or_else(Stdio::inherit, Stdio::from)
}
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::{mpsc, oneshot, watch, OwnedSemaphorePermit};
use tokio::time::timeout;

/// A limit of the run config in seconds (`engine_ready_s`, `engine_silence_s`; 0 waits for ever), else ours.
fn limit(name: &str, ours: u64) -> Duration {
    let given = std::env::var(name).ok().and_then(|s| s.parse::<f64>().ok()).filter(|s| *s >= 0.0 && *s < 1e9);
    given.map_or(Duration::from_secs(ours), |s| if s == 0.0 { Duration::from_secs(1 << 30) } else { Duration::from_secs_f64(s) })
}

fn startup_timeout() -> Duration {
    limit("STRATA_API_ENGINE_READY_S", 300)
}

fn progress_timeout() -> Duration {
    static LIMIT: std::sync::OnceLock<Duration> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| limit("STRATA_API_ENGINE_SILENCE_S", 120))
}

const STOP_TIMEOUT: Duration = Duration::from_secs(10);

/// The lines of the engine's background jobs (seamless compaction): they come at any time, also while a reply is written.
const JOB_PREFIXES: [&str; 6] = ["JACK ", "JP ", "JT ", "JDONE ", "JERR ", "JS "];

pub fn is_job_line(line: &str) -> bool {
    JOB_PREFIXES.iter().any(|p| line.starts_with(p))
}

/// The side channel to the engine: lines to write between and during replies (`JOB`, `JSTOP`, `JSTAT`, `JSHARE`), and the job lines read.
pub struct Side {
    pub commands: mpsc::UnboundedReceiver<String>,
    pub lines: mpsc::UnboundedSender<String>,
}

impl Job {
    fn told_abandoned(&self, done: &Event) {
        if let Some(hook) = &self.abandoned {
            hook(done);
        }
    }
}

pub struct Job {
    pub command: String,
    pub logprobs: bool,
    pub events: mpsc::Sender<Event>,
    /// send `Event::Progress` for the engine's PP lines
    pub progress: bool,
    /// shared: a reply of several passes (a wrap-up, a forced call) holds it from the first pass to the last, so no other request takes the turn between them
    pub slot: Arc<OwnedSemaphorePermit>,
    pub stop_request: oneshot::Receiver<()>,
    /// told the engine's DONE line of a job whose reader went away (the client left): the reply is stopped and the line is read here, nobody else sees it
    pub abandoned: Option<Arc<dyn Fn(&Event) + Send + Sync>>,
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Event {
    Token {
        id: u32,
        #[serde(skip_serializing_if = "Option::is_none")]
        probabilities: Option<Probabilities>,
    },
    Done {
        completion_tokens: usize,
        prompt_tokens: usize,
        finish_reason: String,
        reused_tokens: usize,
        /// the engine's own clock for this pass (not part of the internal route's output): llama.cpp's `timings` are made from them
        #[serde(skip)]
        prompt_ms: f64,
        #[serde(skip)]
        decode_ms: f64,
        #[serde(skip)]
        drafted: usize,
        #[serde(skip)]
        accepted: usize,
    },
    /// the prompt is being read (a PP line), only for a job that asked (`Job::progress`): llama.cpp's `prompt_progress`
    Progress {
        read: usize,
        total: usize,
        /// the reused prefix (the engine's RESUME line)
        cache: usize,
        ms: usize,
        /// the engine's mean speed over the tokens it read, tokens/s
        rate: Option<f64>,
    },
    Error {
        message: &'static str,
    },
    /// The engine's own `ERR <text>` for this request (a value it does not take, a prompt it refuses): the Python server answers it with a 400 that carries the text.
    Refused {
        message: String,
    },
}

#[derive(Serialize)]
pub struct Probabilities {
    pub logprob: f64,
    pub alternatives: Vec<(u32, f64)>,
}

/// Start or stop the engine between requests. The sender holds the engine's turn, so no reply is running.
pub enum Control {
    /// answered when the process has ended
    Unload(oneshot::Sender<()>),
    /// answered when the engine is ready, or with why it did not start
    Load(oneshot::Sender<Result<(), String>>),
}

pub struct Engine {
    child: Child,
    input: ChildStdin,
    output: Lines<BufReader<ChildStdout>>,
}

/// The `INFO key=value ...` lines the engine wrote at its last start (`/metrics` shows them under `engine`).
static INFO: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

pub fn info_lines() -> Vec<String> {
    INFO.lock().unwrap_or_else(|p| p.into_inner()).clone()
}

impl Engine {
    pub async fn start(program: &OsString, args: &[OsString]) -> io::Result<(Self, usize)> {
        let mut child = Command::new(program)
            .args(args)
            .env_remove("STRATA_API_KEY")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(engine_stderr())
            .kill_on_drop(true)
            .spawn()?;
        let mut engine = Self {
            input: child.stdin.take().unwrap(),
            output: BufReader::new(child.stdout.take().unwrap()).lines(),
            child,
        };
        let context = timeout(startup_timeout(), engine.read_ready()).await??;
        Ok((engine, context))
    }

    async fn read_ready(&mut self) -> io::Result<usize> {
        INFO.lock().unwrap_or_else(|p| p.into_inner()).clear();
        loop {
            let line = self.read_line().await?;
            if let Some(ready) = line.strip_prefix("READY ") {
                return match ready.split_whitespace().collect::<Vec<_>>().as_slice() {
                    [context, "stop"] => context
                        .parse::<usize>()
                        .ok()
                        .filter(|n| *n > 1)
                        .ok_or_else(|| io::Error::other("invalid engine context")),
                    _ => Err(io::Error::other("engine lacks STOP capability")),
                };
            }
            if !line.starts_with("INFO ") {
                return Err(io::Error::other("unexpected engine startup output"));
            }
            INFO.lock().unwrap_or_else(|p| p.into_inner()).push(line);
        }
    }

    async fn read_line(&mut self) -> io::Result<String> {
        self.output
            .next_line()
            .await?
            .ok_or_else(|| io::Error::other("engine output closed"))
    }

    pub async fn run(
        mut self,
        jobs: &mut mpsc::Receiver<Job>,
        side: &mut Side,
        control: &mut mpsc::Receiver<Control>,
        context: &AtomicUsize,
        shutdown: &mut watch::Receiver<bool>,
    ) -> Option<oneshot::Sender<()>> {
        let mut unload = None;
        loop {
            enum Next {
                Control(Option<Control>),
                Stop,
                Command(Option<String>),
                Line(Option<String>),
                Job(Option<Job>),
            }
            let next = tokio::select! {
                _ = async { let _ = shutdown.wait_for(|stop| *stop).await; } => Next::Stop,
                _ = self.child.wait() => Next::Stop,
                command = side.commands.recv() => Next::Command(command),
                line = self.output.next_line() => Next::Line(line.ok().flatten()),
                job = jobs.recv() => Next::Job(job),
                control = control.recv() => Next::Control(control),
            };
            let mut job = match next {
                Next::Control(Some(Control::Unload(reply))) => {
                    unload = Some(reply);
                    break;
                }
                Next::Control(Some(Control::Load(reply))) => {
                    let _ = reply.send(Ok(()));
                    continue;
                }
                Next::Control(None) => break,
                Next::Stop | Next::Job(None) => break,
                Next::Job(Some(job)) => job,
                Next::Command(None) | Next::Line(None) => break,
                Next::Command(Some(command)) => {
                    if self.write_command(&command).await.is_err() {
                        break;
                    }
                    continue;
                }
                Next::Line(Some(line)) => {
                    if is_job_line(&line) {
                        let _ = side.lines.send(line);
                    }
                    continue;
                }
            };
            if job.events.is_closed() {
                continue;
            }
            let result = tokio::select! {
                _ = shutdown.wait_for(|stop| *stop) => break,
                result = self.generate(&mut job, side) => result,
            };
            match result {
                Ok(Some(event)) => {
                    drop(job.slot);
                    let _ = timeout(progress_timeout(), job.events.send(event)).await;
                }
                Ok(None) => {}
                Err(error) => {
                    context.store(0, Ordering::Release);
                    eprintln!("engine unavailable: {error}");
                    let _ = job.events.try_send(Event::Error {
                        message: "engine unavailable",
                    });
                    break;
                }
            }
        }
        context.store(0, Ordering::Release);
        // NemoChonk writes down which experts it used when it is asked to end; killed, it started with the wrong ones in VRAM every time (UR5K-13)
        if crate::nemo::served() && timeout(STOP_TIMEOUT, self.input.write_all(b"STOP\nQUIT\n")).await.is_ok_and(|r| r.is_ok()) {
            let _ = timeout(STOP_TIMEOUT, self.child.wait()).await;
        }
        if let Err(error) = self.child.kill().await {
            eprintln!("could not terminate engine: {error}");
        }
        unload
    }

    async fn write_command(&mut self, command: &str) -> io::Result<()> {
        timeout(progress_timeout(), async {
            self.input.write_all(command.as_bytes()).await?;
            self.input.write_all(b"\n").await
        })
        .await?
    }

    /// The next line of the reply being read: job lines that arrive between its lines go to the side channel.
    async fn read_foreground(&mut self, side: &Side) -> io::Result<String> {
        loop {
            let line = self.read_line().await?;
            if is_job_line(&line) {
                let _ = side.lines.send(line);
                continue;
            }
            return Ok(line);
        }
    }

    async fn generate(&mut self, job: &mut Job, side: &mut Side) -> io::Result<Option<Event>> {
        timeout(
            progress_timeout(),
            self.input.write_all(job.command.as_bytes()),
        )
        .await??;
        let mut can_stop = true;
        // the reused prefix, from the RESUME line before the prompt is read
        let mut resumed = 0usize;
        loop {
            let line = tokio::select! {
                line = timeout(progress_timeout(), self.read_line()) => line??,
                command = side.commands.recv() => {
                    if let Some(command) = command {
                        self.write_command(&command).await?;
                    }
                    continue;
                }
                stop = &mut job.stop_request, if can_stop => {
                    if stop.is_ok() {
                        return timeout(STOP_TIMEOUT, self.stop(side)).await?.map(Some);
                    }
                    can_stop = false;
                    continue;
                }
                _ = job.events.closed() => {
                    let done = timeout(STOP_TIMEOUT, self.stop(side)).await??;
                    job.told_abandoned(&done);
                    return Ok(None);
                }
            };
            if is_job_line(&line) {
                let _ = side.lines.send(line);
                continue;
            }
            if let Some(rest) = line.strip_prefix("RESUME ") {
                resumed = rest.split_whitespace().next().and_then(|n| n.parse().ok()).unwrap_or(0);
                continue;
            }
            if job.progress && line.starts_with("PP ") {
                let f: Vec<&str> = line.split_whitespace().collect();
                if let (Some(read), Some(total)) = (f.get(1).and_then(|n| n.parse().ok()), f.get(2).and_then(|n| n.parse().ok())) {
                    let ms = f.get(3).and_then(|n| n.parse::<f64>().ok()).unwrap_or(0.0) as usize;
                    let rate = f.get(4).and_then(|n| n.parse().ok());
                    let event = Event::Progress { read, total, cache: resumed, ms, rate };
                    if timeout(progress_timeout(), job.events.send(event)).await?.is_err() {
                        let done = timeout(STOP_TIMEOUT, self.stop(side)).await??;
                        job.told_abandoned(&done);
                        return Ok(None);
                    }
                }
                continue;
            }
            let Some(mut event) = parse_event(&line)? else {
                continue;
            };
            if let Event::Token { probabilities, .. } = &mut event {
                if job.logprobs {
                    let line = timeout(progress_timeout(), self.read_foreground(side)).await??;
                    *probabilities = parse_probabilities(&line)?;
                }
            } else {
                return Ok(Some(event));
            }
            if timeout(progress_timeout(), job.events.send(event))
                .await?
                .is_err()
            {
                let done = timeout(STOP_TIMEOUT, self.stop(side)).await??;
                job.told_abandoned(&done);
                return Ok(None);
            }
        }
    }

    async fn stop(&mut self, side: &Side) -> io::Result<Event> {
        self.input.write_all(b"STOP\n").await?;
        loop {
            let line = self.read_foreground(side).await?;
            if line.starts_with("LP ") {
                continue;
            }
            if let Some(event @ (Event::Done { .. } | Event::Error { .. } | Event::Refused { .. })) = parse_event(&line)? {
                return Ok(event);
            }
        }
    }
}

/// Keeps the engine running: started again when it ends by itself (with `restart`, the longest delay 30 s), stopped and started on request (`Control`).
/// `engine`: `None` starts without one (lazy loading). `context` is 0 while there is none; `unloaded` says that this is on purpose.
#[allow(clippy::too_many_arguments)]
pub async fn supervise(
    mut engine: Option<Engine>,
    (program, args): (OsString, Vec<OsString>),
    mut jobs: mpsc::Receiver<Job>,
    mut side: Side,
    mut control: mpsc::Receiver<Control>,
    generation: Arc<std::sync::atomic::AtomicU64>,
    context: Arc<AtomicUsize>,
    unloaded: Arc<AtomicBool>,
    restart: Option<Duration>,
    mut shutdown: watch::Receiver<bool>,
) {
    let mut delay = restart.unwrap_or_default();
    loop {
        let mut asked: Option<oneshot::Sender<Result<(), String>>> = None;
        if let Some(running) = engine.take() {
            let started = tokio::time::Instant::now();
            let stopped = running.run(&mut jobs, &mut side, &mut control, &context, &mut shutdown).await;
            if let Some(first) = restart.filter(|_| started.elapsed() >= Duration::from_secs(300)) {
                delay = first;
            }
            if let Some(reply) = stopped {
                unloaded.store(true, Ordering::Release);
                generation.fetch_add(1, Ordering::AcqRel); // what was asked of that engine's background jobs is lost
                let _ = reply.send(());
            } else if restart.is_none() {
                return;
            }
        }
        // without an engine: a request that slipped in is told so, and a new one is started when its time comes or somebody asks
        let (running, capacity) = loop {
            if jobs.is_closed() {
                return;
            }
            let waits = unloaded.load(Ordering::Acquire);
            tokio::select! {
                biased;
                _ = async { let _ = shutdown.wait_for(|stop| *stop).await; } => return,
                next = control.recv() => match next {
                    Some(Control::Load(reply)) => asked = Some(reply),
                    Some(Control::Unload(reply)) => {
                        // it had ended by itself: from now on that is on purpose
                        unloaded.store(true, Ordering::Release);
                        let _ = reply.send(());
                        continue;
                    }
                    None => return,
                },
                _ = tokio::time::sleep(delay), if !waits => {}
                pending = jobs.recv() => {
                    let Some(pending) = pending else { return };
                    let _ = pending.events.try_send(Event::Error { message: "engine restarting" });
                    continue;
                }
            }
            if asked.is_none() {
                delay = (delay * 2).min(Duration::from_secs(30));
            }
            let started = tokio::select! {
                _ = async { let _ = shutdown.wait_for(|stop| *stop).await; } => return,
                result = Engine::start(&program, &args) => result,
            };
            match started {
                Ok(started) => break started,
                Err(error) => {
                    eprintln!("could not {} engine: {error}", if waits { "start" } else { "restart" });
                    if let Some(reply) = asked.take() {
                        let _ = reply.send(Err(error.to_string()));
                    }
                }
            }
        };
        // a job admitted against the previous engine must not run on the new one, and the commands for its background jobs mean nothing to it
        while let Ok(pending) = jobs.try_recv() {
            let _ = pending.events.try_send(Event::Error { message: "engine restarted" });
        }
        while side.commands.try_recv().is_ok() {}
        generation.fetch_add(1, Ordering::AcqRel);
        unloaded.store(false, Ordering::Release);
        context.store(capacity, Ordering::Release);
        if let Some(reply) = asked {
            let _ = reply.send(Ok(()));
        }
        engine = Some(running);
    }
}

fn parse_event(line: &str) -> io::Result<Option<Event>> {
    let invalid = || io::Error::other("invalid engine event");
    let fields: Vec<_> = line.split_whitespace().collect();
    match fields.as_slice() {
        ["T", id] => Ok(Some(Event::Token {
            id: id.parse().map_err(|_| invalid())?,
            probabilities: None,
        })),
        ["DONE", made, prompt, prompt_ms, decode_ms, finish @ ("stop" | "length" | "cancel"), accepted, drafted, reused, ..] => {
            Ok(Some(Event::Done {
                completion_tokens: made.parse().map_err(|_| invalid())?,
                prompt_tokens: prompt.parse().map_err(|_| invalid())?,
                finish_reason: (*finish).to_owned(),
                reused_tokens: reused.parse().map_err(|_| invalid())?,
                prompt_ms: prompt_ms.parse().unwrap_or(0.0),
                decode_ms: decode_ms.parse().unwrap_or(0.0),
                drafted: drafted.parse().unwrap_or(0),
                accepted: accepted.parse().unwrap_or(0),
            }))
        }
        ["ERR", ..] => {
            let text = line.trim_end().strip_prefix("ERR").unwrap_or("").trim();
            if text.starts_with("fatal GPU error") {
                // the engine is ending: a failure of the engine, not a bad request (Python: EngineDied)
                return Ok(Some(Event::Error { message: "the GPU reported a fatal error and the engine ended" }));
            }
            Ok(Some(Event::Refused { message: text.chars().take(300).collect() }))
        }
        ["INFO" | "PP" | "STAT" | "RESUME", ..] => Ok(None),
        _ => Err(invalid()),
    }
}

fn parse_probabilities(line: &str) -> io::Result<Option<Probabilities>> {
    let invalid = || io::Error::other("invalid engine log probabilities");
    let mut fields = line
        .strip_prefix("LP ")
        .ok_or_else(invalid)?
        .split_whitespace();
    let logprob: f64 = fields
        .next()
        .and_then(|value| value.parse().ok())
        .ok_or_else(invalid)?;
    let alternatives = fields
        .map(|entry| {
            let (id, value) = entry.split_once(':').ok_or_else(invalid)?;
            let id = id
                .parse()
                .ok()
                .filter(|id| *id < crate::vocab_size())
                .ok_or_else(invalid)?;
            let value = value.parse::<f64>().map_err(|_| invalid())?;
            Ok((id, value))
        })
        .collect::<io::Result<Vec<_>>>()?;
    if !logprob.is_finite() || alternatives.iter().any(|(_, value)| !value.is_finite()) {
        return Ok(None);
    }
    Ok(Some(Probabilities {
        logprob,
        alternatives,
    }))
}
