// Pictures, ported from the Python server's `class Vision` (terminal/serve/server.py in this project's production tree) and its
// `Vision.load` / `normalize` / `encode_prompt` picture steps. The reader is the same `strata-vision` program (`ENC <image> <out>` lines,
// SVE1 embeddings files), so the engine gets the very bytes the Python server gives it.
//
// What is the same: pictures are cached by the hash of their (normalised) bytes, 64 files at most, never evicting one the request in hand
// still needs; one combined embeddings file per request, in /dev/shm when it has room; a reader that says nothing for 300 s is killed and
// started again by the next picture; a GPU reader that does not start is replaced by the CPU reader (the same program without --gpu).
// What differs: Pillow is only needed for the rare formats (WebP, TIFF, AVIF, a turned JPEG) and is run as a helper process, so this crate
// has no image decoder (and no CPU instruction above SSE4.2 comes in with one).
use crate::normalize::{hex, Sha256};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::Mutex;

/// `IMAGE_URL_MAX`: an image URL is read up to this
const IMAGE_URL_MAX: usize = 32 << 20;
const CACHE_MAX: usize = 64;
const DEFAULT_TOKENS: (u64, u64) = (1024, 300); // (gpu, cpu): `Vision.DEFAULT_MAX_TOKENS`

pub struct VisionConfig {
    pub exe: String,
    pub mmproj: String,
    pub model: String,
    pub gpu: bool,
    pub cuda_device: Option<i64>,
    pub threads: Option<u64>,
    pub max_tokens: u64,
    pub min_tokens: Option<u64>,
    pub env: BTreeMap<String, String>,
}

impl VisionConfig {
    /// The `vision` section of a Strata run config (`{"vision": {...}}`), or that section itself.
    pub fn load(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let all: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        let v = all.get("vision").filter(|v| v.is_object()).unwrap_or(&all);
        let s = |k: &str| v.get(k).and_then(Value::as_str).map(str::to_string).ok_or(format!("the vision section has no \"{k}\""));
        let abs = |p: String| -> String {
            // the reader runs in its own directory: paths are made absolute (#480)
            if Path::new(&p).parent().is_some_and(|d| !d.as_os_str().is_empty()) {
                std::path::absolute(&p).map(|a| a.display().to_string()).unwrap_or(p)
            } else {
                p
            }
        };
        let gpu = v.get("gpu").is_some_and(|g| g.as_bool().unwrap_or(false) || g.as_i64().is_some_and(|n| n != 0));
        let number = |k: &str| v.get(k).and_then(|n| n.as_u64().or_else(|| n.as_str()?.parse().ok()));
        Ok(VisionConfig {
            exe: abs(s("exe")?),
            mmproj: abs(s("mmproj")?),
            model: abs(s("model")?),
            gpu,
            cuda_device: v.get("cuda_device").and_then(Value::as_i64),
            threads: number("threads").filter(|n| *n != 0),
            // `token_limit`: the configured number (0 = no limit), else the default of its kind
            max_tokens: number("max_tokens").unwrap_or(if gpu { DEFAULT_TOKENS.0 } else { DEFAULT_TOKENS.1 }),
            min_tokens: number("min_tokens").filter(|n| *n != 0),
            env: v
                .get("env")
                .and_then(Value::as_object)
                .map(|o| o.iter().map(|(k, x)| (k.clone(), x.as_str().map(str::to_string).unwrap_or_else(|| x.to_string()))).collect())
                .unwrap_or_default(),
        })
    }

    fn args(&self, gpu: bool) -> Vec<String> {
        let mut a = vec!["--mmproj".into(), self.mmproj.clone(), "--model".into(), self.model.clone()];
        if gpu {
            a.push("--gpu".into());
        }
        if let Some(t) = self.threads {
            a.extend(["--threads".into(), t.to_string()]);
        }
        if self.max_tokens != 0 {
            a.extend(["--max-tokens".into(), self.max_tokens.to_string()]);
        }
        if let Some(t) = self.min_tokens {
            a.extend(["--min-tokens".into(), t.to_string()]);
        }
        a
    }
}

struct Reader {
    child: Child,
    stdin: ChildStdin,
    out: BufReader<ChildStdout>,
}

struct Inner {
    reader: Option<Reader>,
    on_cpu: bool,
    /// oldest first: (key, embeddings file, image tokens)
    cache: Vec<(String, PathBuf, usize, usize)>,
}

pub struct Vision {
    cfg: VisionConfig,
    dir: PathBuf,
    python: String,
    ready_s: u64,
    encode_s: u64,
    inner: Mutex<Inner>,
}

/// One encoded picture.
#[derive(Clone)]
pub struct Encoded {
    pub key: String,
    pub path: PathBuf,
    pub tokens: usize,
    /// picture rows are a grid this wide
    pub nx: usize,
}

/// A request's combined embeddings file and the key of each picture in it (the engine's `GENI` line); the file goes with the last holder.
pub struct Embeddings {
    pub path: PathBuf,
    pub keys: Vec<String>,
}

impl Drop for Embeddings {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn env_seconds(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

impl Vision {
    pub fn new(cfg: VisionConfig) -> std::io::Result<Self> {
        // the reader's directory: no space in the path (the ENC and GENI lines are split at spaces, #480)
        let mut dir = None;
        for parent in [std::env::temp_dir(), std::env::current_dir()?] {
            let d = parent.join(format!("strata-vision-{}-{:x}", std::process::id(), nonce()));
            if !d.to_string_lossy().contains(' ') && std::fs::create_dir_all(&d).is_ok() {
                dir = Some(d);
                break;
            }
        }
        let dir = dir.ok_or_else(|| std::io::Error::other("no directory without a space in its path for the picture reader"))?;
        Ok(Vision {
            cfg,
            dir,
            python: std::env::var("STRATA_API_PYTHON").unwrap_or_else(|_| "python3".into()),
            ready_s: env_seconds("STRATA_VISION_READY_S", 300),
            encode_s: env_seconds("STRATA_VISION_ENCODE_S", 300),
            inner: Mutex::new(Inner { reader: None, on_cpu: false, cache: Vec::new() }),
        })
    }

    /// Start the reader now (the server's start-up), so the first picture does not pay for the load.
    pub async fn warm(&self) -> Result<(), String> {
        let mut g = self.inner.lock().await;
        self.ensure_started(&mut g).await
    }

    /// Stop the reader: the next picture (or `warm`) starts it again.
    pub async fn unload(&self) {
        let mut g = self.inner.lock().await;
        if let Some(mut r) = g.reader.take() {
            let _ = r.stdin.write_all(b"QUIT\n").await;
            let _ = tokio::time::timeout(Duration::from_secs(10), r.child.wait()).await;
            let _ = r.child.kill().await;
        }
    }

    pub async fn shutdown(&self) {
        self.unload().await;
        let _ = std::fs::remove_dir_all(&self.dir);
    }

    fn spawn(&self, gpu: bool) -> std::io::Result<Reader> {
        let mut command = Command::new(&self.cfg.exe);
        command.args(self.cfg.args(gpu)).current_dir(&self.dir).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::inherit()).kill_on_drop(true);
        if let Some(device) = self.cfg.cuda_device {
            // numbered like nvidia-smi: the reader runs on that card alone, so a spare GPU can hold it
            command.env("CUDA_DEVICE_ORDER", "PCI_BUS_ID").env("CUDA_VISIBLE_DEVICES", device.to_string());
        }
        command.envs(&self.cfg.env);
        let mut child = command.spawn()?;
        let stdin = child.stdin.take().ok_or_else(|| std::io::Error::other("no stdin"))?;
        let out = BufReader::new(child.stdout.take().ok_or_else(|| std::io::Error::other("no stdout"))?);
        Ok(Reader { child, stdin, out })
    }

    /// "READY ..." or "ERR ..." (what strata-vision prints on stdout); any other line is a stray and the wait goes on
    async fn await_ready(&self, r: &mut Reader) -> Result<String, String> {
        let wait = async {
            let mut strays = 0;
            loop {
                let mut line = String::new();
                match r.out.read_line(&mut line).await {
                    Ok(0) | Err(_) => return String::new(),
                    Ok(_) => {}
                }
                if line.starts_with("READY") || line.starts_with("ERR") {
                    return line;
                }
                if !line.trim().is_empty() {
                    strays += 1;
                    if strays <= 8 {
                        eprintln!("[strata] the image encoder printed on its output, not an answer: {}", line.trim().chars().take(200).collect::<String>());
                    }
                }
            }
        };
        match tokio::time::timeout(Duration::from_secs(self.ready_s), wait).await {
            Ok(line) => Ok(line),
            Err(_) => {
                let _ = r.child.start_kill();
                Err(format!("the vision encoder did not start: it said nothing for {} s", self.ready_s))
            }
        }
    }

    async fn start_reader(&self, gpu: bool) -> Result<Reader, String> {
        let mut r = self.spawn(gpu).map_err(|e| format!("the vision encoder could not start ({}: {e})", self.cfg.exe))?;
        let line = self.await_ready(&mut r).await?;
        if !line.starts_with("READY") {
            let _ = r.child.start_kill();
            let _ = r.child.wait().await;
            return Err(if line.trim().is_empty() {
                "the vision encoder stopped before it was ready (its own log has the reason)".to_string()
            } else {
                format!("the vision encoder did not start: {}", line.trim())
            });
        }
        Ok(r)
    }

    async fn ensure_started(&self, g: &mut Inner) -> Result<(), String> {
        if let Some(r) = g.reader.as_mut() {
            if r.child.try_wait().map(|s| s.is_none()).unwrap_or(false) {
                return Ok(());
            }
            g.reader = None; // it ended: started again
        }
        if !self.dir.is_dir() {
            std::fs::create_dir_all(&self.dir).map_err(|e| e.to_string())?; // #3370: a temp cleaner removed it
            g.cache.clear();
        }
        let gpu = self.cfg.gpu && !g.on_cpu;
        let started = match self.start_reader(gpu).await {
            Ok(r) => Ok(r),
            // the NVIDIA reader is the CPU reader too, without --gpu: a GPU reader that does not start is replaced by it, for good
            Err(why) if gpu && Path::new(&self.cfg.exe).file_name().is_some_and(|n| n.to_string_lossy().starts_with("strata-vision")) => {
                eprintln!("[strata] the GPU picture reader did not start ({}); pictures are read on the CPU", why.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(240).collect::<String>());
                g.on_cpu = true;
                self.start_reader(false).await
            }
            Err(why) => Err(why),
        };
        g.reader = Some(started?);
        Ok(())
    }

    /// A reader that said nothing for `encode_s` is killed, so the next picture starts a fresh one.
    async fn readline(&self, g: &mut Inner, what: &str) -> Result<String, String> {
        let r = g.reader.as_mut().ok_or("the picture reader is not running")?;
        let mut line = String::new();
        match tokio::time::timeout(Duration::from_secs(self.encode_s), r.out.read_line(&mut line)).await {
            Ok(Ok(_)) | Ok(Err(_)) => Ok(line),
            Err(_) => {
                let _ = r.child.start_kill();
                g.reader = None;
                Err(format!("{what}: it said nothing for {} s", self.encode_s))
            }
        }
    }

    /// Whether every picture was encoded already (a conversation sends its pictures with each turn): no reader has to run.
    pub async fn all_cached(&self, datas: &[Vec<u8>]) -> bool {
        let mut keys = Vec::new();
        for d in datas {
            match normalize(&self.python, d.clone(), false).await {
                Ok(n) => keys.push(key_of(&n)),
                Err(_) => return false,
            }
        }
        let g = self.inner.lock().await;
        keys.iter().all(|k| g.cache.iter().any(|c| &c.0 == k))
    }

    /// `encode_all`: every picture of one request, the files of its earlier pictures never evicted to make room for a later one (#1072).
    pub async fn encode_all(&self, datas: Vec<Vec<u8>>) -> Result<Vec<Encoded>, String> {
        let mut out: Vec<Encoded> = Vec::new();
        for data in datas {
            let keep: Vec<PathBuf> = out.iter().map(|e| e.path.clone()).collect();
            out.push(self.encode(data, &keep).await?);
        }
        Ok(out)
    }

    async fn encode(&self, data: Vec<u8>, keep: &[PathBuf]) -> Result<Encoded, String> {
        let data = normalize(&self.python, data, false).await?;
        let key = key_of(&data);
        let mut g = self.inner.lock().await;
        if !self.dir.is_dir() {
            std::fs::create_dir_all(&self.dir).map_err(|e| e.to_string())?;
            g.cache.clear();
            g.reader = None; // that reader's cwd is the removed folder (#5755)
        }
        if let Some(i) = g.cache.iter().position(|c| c.0 == key) {
            let hit = g.cache.remove(i); // most recently used last
            g.cache.push(hit.clone());
            return Ok(Encoded { key, path: hit.1, tokens: hit.2, nx: hit.3 });
        }
        self.ensure_started(&mut g).await?;
        let (img, out) = (self.dir.join(format!("{key}.img")), self.dir.join(format!("{key}.sve")));
        std::fs::write(&img, &data).map_err(|e| format!("the image could not be read ({e})"))?;
        let result = self.ask(&mut g, &key, data).await;
        let _ = std::fs::remove_file(&img); // #352: also when the encoder's pipe is gone
        let (tokens, nx) = result?;
        g.cache.push((key.clone(), out.clone(), tokens, nx));
        let limit = self.cfg.max_tokens as usize;
        if limit != 0 && tokens > 4 * limit {
            eprintln!(
                "[strata] images: one picture became {tokens} image tokens, more than 4 times the limit of {limit} (vision.max_tokens); the picture reader is not applying its limit. \
                 Update the engine, and send the line 'strata-vision: warmed up at N image tokens' from the reader's log with the report"
            );
        }
        let held: Vec<&PathBuf> = keep.iter().chain(std::iter::once(&out)).collect();
        while g.cache.len() > CACHE_MAX {
            match g.cache.iter().position(|c| !held.contains(&&c.1)) {
                Some(i) => {
                    let old = g.cache.remove(i);
                    let _ = std::fs::remove_file(old.1);
                }
                None => break,
            }
        }
        Ok(Encoded { key, path: out, tokens, nx })
    }

    /// `ENC <image> <out>`; the files are named relative to the reader's directory (#480). An image the reader cannot read is converted to PNG once.
    async fn ask(&self, g: &mut Inner, key: &str, data: Vec<u8>) -> Result<(usize, usize), String> {
        let what = "the image could not be read";
        let line_for = format!("ENC {key}.img {key}.sve\n");
        let mut line = self.exchange(g, &line_for, what).await?;
        if line.starts_with("ERR cannot read the image") {
            let converted = normalize(&self.python, data.clone(), true).await?;
            if converted != data {
                std::fs::write(self.dir.join(format!("{key}.img")), &converted).map_err(|e| format!("the image could not be read ({e})"))?;
                line = self.exchange(g, &line_for, what).await?;
            }
        }
        if !line.starts_with("OK") {
            return Err(format!(
                "the image could not be read: {}",
                if line.starts_with("ERR") { line[4.min(line.len())..].to_string() } else { "the vision encoder stopped".to_string() }
            ));
        }
        // "OK <rows> <nx> <ny> <ms>"
        let number = |i: usize| line.split_whitespace().nth(i).and_then(|n| n.parse::<usize>().ok());
        number(1).zip(number(2)).ok_or_else(|| "the image could not be read: the vision encoder stopped".to_string())
    }

    async fn exchange(&self, g: &mut Inner, line: &str, what: &str) -> Result<String, String> {
        {
            let r = g.reader.as_mut().ok_or("the picture reader is not running")?;
            if r.stdin.write_all(line.as_bytes()).await.is_err() || r.stdin.flush().await.is_err() {
                g.reader = None;
                return Ok(String::new()); // the pipe is gone: "the vision encoder stopped"
            }
        }
        match self.readline(g, what).await {
            Ok(l) => {
                let l = l.trim().to_string();
                if l.is_empty() {
                    g.reader = None; // closed its output
                }
                Ok(l)
            }
            Err(e) => Err(e),
        }
    }

    /// The pictures of a request in one file for `GENI` (~10 MB a picture): /dev/shm when it has room (the engine reads it back at once).
    pub fn combine(&self, parts: &[Encoded]) -> Result<Embeddings, String> {
        let nbytes: u64 = parts.iter().map(|p| std::fs::metadata(&p.path).map(|m| m.len()).unwrap_or(0)).sum();
        let name = format!("req-{:012x}.sve", nonce() & 0xffff_ffff_ffff);
        let shm = Path::new("/dev/shm");
        let path = if shm.is_dir() && free_bytes(shm).is_some_and(|f| f > 2 * nbytes + (16 << 20)) {
            shm.join(format!("strata-vision-{}-{name}", std::process::id()))
        } else {
            self.dir.join(name)
        };
        let mut file = std::fs::OpenOptions::new().write(true).create(true).truncate(true).mode_0600().open(&path).map_err(|e| format!("the pictures could not be prepared ({e})"))?;
        let guard = Embeddings { path: path.clone(), keys: parts.iter().map(|p| p.key[..16.min(p.key.len())].to_string()).collect() }; // a half-written file is removed too
        use std::io::Write;
        for p in parts {
            let bytes = std::fs::read(&p.path).map_err(|e| format!("the pictures could not be prepared ({e})"))?;
            file.write_all(&bytes).map_err(|e| format!("the pictures could not be prepared ({e})"))?;
        }
        Ok(guard)
    }
}

trait Mode0600 {
    fn mode_0600(&mut self) -> &mut Self;
}
impl Mode0600 for std::fs::OpenOptions {
    fn mode_0600(&mut self) -> &mut Self {
        use std::os::unix::fs::OpenOptionsExt;
        self.mode(0o600)
    }
}

fn free_bytes(path: &Path) -> Option<u64> {
    let out = std::process::Command::new("df").args(["-B1", "--output=avail"]).arg(path).output().ok()?;
    String::from_utf8_lossy(&out.stdout).lines().nth(1)?.trim().parse().ok()
}

fn nonce() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let t = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0);
    t ^ (N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) << 48) ^ ((std::process::id() as u64) << 20)
}

fn key_of(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    hex(&h.finish())[..32].to_string()
}

// ------------------------------------------------------------------------------------------------------------------------------ loading

/// `Vision.load`: the bytes a source names: a data: URL, an http(s) URL, or a file on this computer.
pub async fn load(source: &str) -> Result<Vec<u8>, String> {
    if source.starts_with("data:") {
        let payload = source.split_once(',').map(|x| x.1).ok_or_else(|| "the image's data: URL could not be read (list index out of range)".to_string())?;
        return b64decode(payload).map_err(|e| format!("the image's data: URL could not be read ({e})"));
    }
    if source.starts_with("http://") || source.starts_with("https://") {
        return download(source).await;
    }
    let path = source.strip_prefix("file://").unwrap_or(source);
    // refused before anything looks at the path: network paths and file://host/... are not read
    let host = if source.starts_with("file://") { path.split(['/', '\\']).next().unwrap_or("") } else { "" };
    let drive = host.len() == 2 && host.as_bytes()[0].is_ascii_alphabetic() && host.as_bytes()[1] == b':';
    if path.starts_with("\\\\") || path.starts_with("//") || (!host.is_empty() && !drive && !host.eq_ignore_ascii_case("localhost")) {
        return Err("an image file must be on this computer: network paths (\\\\host\\share, //host/share, file://host/...) are not read".into());
    }
    if !path.is_empty() && Path::new(path).is_file() {
        return std::fs::read(path).map_err(|e| format!("the image could not be read from {path} ({e})"));
    }
    Err("an image must be a data: URL, an http(s) URL or a local file path".into())
}

/// `Vision.download`: at most IMAGE_URL_MAX bytes, a failure is a message and not a dropped connection (through `curl`: this crate has no TLS)
async fn download(url: &str) -> Result<Vec<u8>, String> {
    let too_big = format!("the image URL's file is over {} MiB", IMAGE_URL_MAX >> 20);
    let mut child = Command::new("curl")
        .args(["-sS", "-L", "-m", "60", "-A", "strata", "--proto", "=http,https", "-H", "Accept: */*", "--"])
        .arg(url)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|e| format!("the image URL could not be read: {e}"))?;
    let mut out = child.stdout.take().unwrap();
    let mut err = child.stderr.take().unwrap();
    let mut data = Vec::new();
    let mut buf = vec![0u8; 1 << 16];
    loop {
        let n = out.read(&mut buf).await.map_err(|e| format!("the image URL could not be read: {e}"))?;
        if n == 0 {
            break;
        }
        data.extend_from_slice(&buf[..n]);
        if data.len() > IMAGE_URL_MAX {
            let _ = child.start_kill();
            return Err(too_big);
        }
    }
    let status = child.wait().await.map_err(|e| format!("the image URL could not be read: {e}"))?;
    if !status.success() {
        let mut why = String::new();
        let _ = err.read_to_string(&mut why).await;
        return Err(format!("the image URL could not be read: {}", why.trim()));
    }
    Ok(data)
}

/// Python's `base64.b64decode` (not strict): characters outside the alphabet are skipped, and the padding must be right.
pub(crate) fn b64decode(text: &str) -> Result<Vec<u8>, String> {
    let mut bits = 0u32;
    let mut n = 0;
    let mut out = Vec::with_capacity(text.len() / 4 * 3);
    let mut pad = 0;
    let mut chars = 0usize;
    for c in text.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => {
                pad += 1;
                continue;
            }
            _ => continue,
        };
        if pad > 0 {
            continue; // data after the padding is not read (binascii stops at it)
        }
        chars += 1;
        bits = (bits << 6) | v as u32;
        n += 6;
        if n >= 8 {
            n -= 8;
            out.push((bits >> n) as u8);
            bits &= (1 << n) - 1;
        }
    }
    let rest = chars % 4;
    if rest == 1 {
        return Err("Invalid base64-encoded string: number of data characters (".to_string() + &chars.to_string() + ") cannot be 1 more than a multiple of 4");
    }
    if rest != 0 && chars + pad.min(4) < (chars + 3) / 4 * 4 {
        return Err("Incorrect padding".into());
    }
    Ok(out)
}

// -------------------------------------------------------------------------------------------------------------------------- normalising

fn is_jpeg(d: &[u8]) -> bool {
    d.starts_with(&[0xff, 0xd8, 0xff])
}

/// The EXIF Orientation of a JPEG (APP1), 1 when there is none or it is unreadable (Pillow's `getexif().get(0x0112, 1)`).
fn exif_orientation(d: &[u8]) -> u16 {
    let mut i = 2;
    while i + 4 <= d.len() && d[i] == 0xff {
        let marker = d[i + 1];
        if marker == 0xda || marker == 0xd9 {
            break; // image data
        }
        let len = u16::from_be_bytes([d[i + 2], d[i + 3]]) as usize;
        if marker == 0xe1 && d.len() >= i + 4 + 14 && &d[i + 4..i + 10] == b"Exif\0\0" {
            let t = &d[i + 10..(i + 2 + len).min(d.len())];
            if t.len() < 8 {
                return 1;
            }
            let le = match &t[0..2] {
                b"II" => true,
                b"MM" => false,
                _ => return 1,
            };
            let u16at = |o: usize| t.get(o..o + 2).map(|b| if le { u16::from_le_bytes([b[0], b[1]]) } else { u16::from_be_bytes([b[0], b[1]]) });
            let u32at = |o: usize| t.get(o..o + 4).map(|b| if le { u32::from_le_bytes([b[0], b[1], b[2], b[3]]) } else { u32::from_be_bytes([b[0], b[1], b[2], b[3]]) });
            let Some(ifd) = u32at(4).map(|o| o as usize) else { return 1 };
            let Some(count) = u16at(ifd) else { return 1 };
            for e in 0..count as usize {
                let at = ifd + 2 + e * 12;
                if u16at(at) == Some(0x0112) {
                    return u16at(at + 8).unwrap_or(1);
                }
            }
            return 1;
        }
        i += 2 + len;
    }
    1
}

const CONVERT: &str = r#"
import io, sys
data = sys.stdin.buffer.read()
try:
    from PIL import Image, ImageOps
except ImportError:
    print("this image format needs Pillow (python -m pip install pillow); JPEG, PNG, BMP and GIF work without it", file=sys.stderr); sys.exit(3)
try:
    im = Image.open(io.BytesIO(data), formats=("JPEG", "PNG", "GIF", "BMP", "WEBP", "TIFF", "AVIF"))
    im.load()
    im = ImageOps.exif_transpose(im)
except Exception as e:
    print(f"the image could not be read ({e})", file=sys.stderr); sys.exit(4)
if im.mode in ("RGBA", "LA", "P") and "transparency" in im.info or im.mode in ("RGBA", "LA"):
    im = im.convert("RGBA")
    bg = Image.new("RGB", im.size, (255, 255, 255))
    bg.paste(im, mask=im.split()[-1])
    im = bg
elif im.mode != "RGB":
    im = im.convert("RGB")
out = io.BytesIO()
im.save(out, format="PNG")
sys.stdout.buffer.write(out.getvalue())
"#;

/// `Vision.normalize`: the formats the reader's decoder (stb_image) takes pass through; anything else becomes a PNG (Pillow, in a helper process).
pub async fn normalize(python: &str, data: Vec<u8>, force: bool) -> Result<Vec<u8>, String> {
    let rotated = is_jpeg(&data) && !matches!(exif_orientation(&data), 0 | 1);
    let plain = (is_jpeg(&data) && !rotated) || data.starts_with(b"\x89PNG\r\n\x1a\n") || data.starts_with(b"BM") || data.starts_with(b"GIF87a") || data.starts_with(b"GIF89a");
    if !force && plain {
        return Ok(data);
    }
    let mut child = Command::new(python)
        .args(["-I", "-c", CONVERT])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|_| "this image format needs Pillow (python -m pip install pillow); JPEG, PNG, BMP and GIF work without it".to_string())?;
    let mut stdin = child.stdin.take().unwrap();
    let feed = tokio::spawn(async move {
        let _ = stdin.write_all(&data).await;
    });
    let out = child.wait_with_output().await.map_err(|e| format!("the image could not be read ({e})"))?;
    let _ = feed.await;
    if out.status.success() {
        return Ok(out.stdout);
    }
    let why = String::from_utf8_lossy(&out.stderr).trim().to_string();
    Err(if why.is_empty() { "the image could not be read".to_string() } else { why })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_like_python() {
        assert_eq!(b64decode("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(b64decode("aGVs\nbG8=").unwrap(), b"hello"); // a newline is skipped
        assert_eq!(b64decode("aGVsbG8").unwrap_err(), "Incorrect padding");
        assert_eq!(b64decode("").unwrap(), b"");
        assert!(b64decode("a").is_err());
    }

    #[test]
    fn exif_orientation_of_a_jpeg() {
        // SOI, APP1 "Exif" big endian, one entry: Orientation = 6
        let mut d = vec![0xff, 0xd8, 0xff, 0xe1, 0, 0, b'E', b'x', b'i', b'f', 0, 0, b'M', b'M', 0, 42, 0, 0, 0, 8, 0, 1, 0x01, 0x12, 0, 3, 0, 0, 0, 1, 0, 6, 0, 0];
        let len = (d.len() - 2 - 2) as u16;
        d[4..6].copy_from_slice(&len.to_be_bytes());
        assert_eq!(exif_orientation(&d), 6);
        assert_eq!(exif_orientation(&[0xff, 0xd8, 0xff, 0xda, 0, 2]), 1);
    }
}
