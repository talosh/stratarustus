use serde::Serialize;
use std::ffi::OsString;
use std::io;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::{mpsc, OwnedSemaphorePermit};
use tokio::time::timeout;

const STARTUP_TIMEOUT: Duration = Duration::from_secs(300);
const PROGRESS_TIMEOUT: Duration = Duration::from_secs(120);
const STOP_TIMEOUT: Duration = Duration::from_secs(10);

pub struct Job {
    pub command: String,
    pub events: mpsc::Sender<Event>,
    pub slot: OwnedSemaphorePermit,
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Event {
    Token {
        id: u32,
    },
    Done {
        completion_tokens: usize,
        prompt_tokens: usize,
        finish_reason: String,
        reused_tokens: usize,
    },
    Error {
        message: &'static str,
    },
}

pub struct Engine {
    child: Child,
    input: ChildStdin,
    output: Lines<BufReader<ChildStdout>>,
}

impl Engine {
    pub async fn start(program: &OsString, args: &[OsString]) -> io::Result<(Self, usize)> {
        let mut child = Command::new(program)
            .args(args)
            .env_remove("STRATA_API_KEY")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()?;
        let mut engine = Self {
            input: child.stdin.take().unwrap(),
            output: BufReader::new(child.stdout.take().unwrap()).lines(),
            child,
        };
        let context = timeout(STARTUP_TIMEOUT, engine.read_ready()).await??;
        Ok((engine, context))
    }

    async fn read_ready(&mut self) -> io::Result<usize> {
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
        }
    }

    async fn read_line(&mut self) -> io::Result<String> {
        self.output
            .next_line()
            .await?
            .ok_or_else(|| io::Error::other("engine output closed"))
    }

    pub async fn run(mut self, mut jobs: mpsc::Receiver<Job>, ready: Arc<AtomicBool>) {
        loop {
            let job = tokio::select! {
                _ = self.child.wait() => break,
                job = jobs.recv() => match job {
                    Some(job) => job,
                    None => break,
                },
            };
            if job.events.is_closed() {
                continue;
            }
            let result = self.generate(&job).await;
            match result {
                Ok(Some(event)) => {
                    drop(job.slot);
                    let _ = timeout(PROGRESS_TIMEOUT, job.events.send(event)).await;
                }
                Ok(None) => {}
                Err(error) => {
                    ready.store(false, Ordering::Release);
                    eprintln!("engine unavailable: {error}");
                    let _ = job.events.try_send(Event::Error {
                        message: "engine unavailable",
                    });
                    break;
                }
            }
        }
        ready.store(false, Ordering::Release);
        if let Err(error) = self.child.kill().await {
            eprintln!("could not terminate engine: {error}");
        }
    }

    async fn generate(&mut self, job: &Job) -> io::Result<Option<Event>> {
        timeout(
            PROGRESS_TIMEOUT,
            self.input.write_all(job.command.as_bytes()),
        )
        .await??;
        loop {
            let line = tokio::select! {
                line = timeout(PROGRESS_TIMEOUT, self.read_line()) => line??,
                _ = job.events.closed() => {
                    timeout(STOP_TIMEOUT, self.stop()).await??;
                    return Ok(None);
                }
            };
            let Some(event) = parse_event(&line)? else {
                continue;
            };
            if !matches!(event, Event::Token { .. }) {
                return Ok(Some(event));
            }
            if timeout(PROGRESS_TIMEOUT, job.events.send(event))
                .await?
                .is_err()
            {
                timeout(STOP_TIMEOUT, self.stop()).await??;
                return Ok(None);
            }
        }
    }

    async fn stop(&mut self) -> io::Result<()> {
        self.input.write_all(b"STOP\n").await?;
        loop {
            let line = self.read_line().await?;
            if matches!(
                parse_event(&line)?,
                Some(Event::Done { .. } | Event::Error { .. })
            ) {
                return Ok(());
            }
        }
    }
}

fn parse_event(line: &str) -> io::Result<Option<Event>> {
    let invalid = || io::Error::other("invalid engine event");
    let fields: Vec<_> = line.split_whitespace().collect();
    match fields.as_slice() {
        ["T", id] => Ok(Some(Event::Token {
            id: id.parse().map_err(|_| invalid())?,
        })),
        ["DONE", made, prompt, _, _, finish @ ("stop" | "length" | "cancel"), _, _, reused, ..] => {
            Ok(Some(Event::Done {
                completion_tokens: made.parse().map_err(|_| invalid())?,
                prompt_tokens: prompt.parse().map_err(|_| invalid())?,
                finish_reason: (*finish).to_owned(),
                reused_tokens: reused.parse().map_err(|_| invalid())?,
            }))
        }
        ["ERR", ..] => Ok(Some(Event::Error {
            message: "engine rejected generation",
        })),
        ["INFO" | "PP" | "STAT" | "RESUME", ..] => Ok(None),
        _ => Err(invalid()),
    }
}
