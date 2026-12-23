//! Service configuration: TOML file (`--config`, or STRATA_EMBED_CONFIG), then command-line overrides.
use serde::Deserialize;
use std::time::Duration;
use crate::gpu::{Act, Weights};
use crate::model::Pooling;
use crate::service::{Backend, Options, Residency};

#[derive(Deserialize, Clone, Debug)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    /// false: `serve` exits at once (the unit can stay installed and enabled)
    pub enabled: bool,
    pub server: Server,
    pub model: ModelCfg,
    pub device: Device,
    /// set by main when it narrows CUDA_VISIBLE_DEVICES to the configured card
    #[serde(skip)]
    pub gpu_label: Option<String>,
}

#[derive(Deserialize, Clone, Debug)]
#[serde(default, deny_unknown_fields)]
pub struct Server {
    pub listen: String,
    /// model id reported and accepted by the API ("" = the GGUF's general.name)
    pub model_alias: String,
    /// name of an environment variable holding the API key; "" = no authentication (loopback use)
    pub api_key_env: String,
    pub max_inputs: usize,
    pub max_body_bytes: usize,
}

#[derive(Deserialize, Clone, Debug)]
#[serde(default, deny_unknown_fields)]
pub struct ModelCfg {
    pub path: String,
    /// auto (from the GGUF), cls, mean
    pub pooling: String,
    pub normalize: bool,
    /// cut inputs past `max_tokens` (true) or reject them with 400 (false)
    pub truncate: bool,
    /// per-input limit including [CLS] and [SEP]; 0 = the model's context
    pub max_tokens: usize,
}

#[derive(Deserialize, Clone, Debug)]
#[serde(default, deny_unknown_fields)]
pub struct Device {
    /// cuda or cpu
    pub backend: String,
    pub gpu: i32,
    /// x2 (two int8 planes), int8, f32
    pub act: String,
    /// q8 (as stored) or q4 (4-bit, requantised at load; x2 / int8 only)
    pub weights: String,
    /// on-demand or resident
    pub residency: String,
    pub idle_release_secs: u64,
    pub max_batch_tokens: usize,
    pub max_batch_seqs: usize,
    pub min_free_mib: usize,
    pub cpu_fallback: bool,
    pub cpu_threads: usize,
    /// EM7: sse (the serving path) or reference (the f32 reference, slow)
    pub cpu_kernel: String,
    /// EM7: nice value of the CPU threads (the engine's threads keep their cores)
    pub cpu_nice: i32,
}

impl Default for Config {
    fn default() -> Self {
        Config { enabled: true, server: Server::default(), model: ModelCfg::default(), device: Device::default(), gpu_label: None }
    }
}
impl Default for Server {
    fn default() -> Self {
        Server {
            listen: "127.0.0.1:8095".into(),
            model_alias: String::new(),
            api_key_env: String::new(),
            max_inputs: 512,
            max_body_bytes: 16 << 20,
        }
    }
}
impl Default for ModelCfg {
    fn default() -> Self {
        ModelCfg {
            path: "embed-models/bge-small-en-v1.5-q8_0.gguf".into(),
            pooling: "auto".into(),
            normalize: true,
            truncate: true,
            max_tokens: 0,
        }
    }
}
impl Default for Device {
    fn default() -> Self {
        Device {
            // EM7 (2026-12-21, owner): embeddings run on the CPU unless `backend = "cuda"`
            backend: "cpu".into(),
            gpu: 1,
            act: "x2".into(),
            weights: "q8".into(),
            residency: "on-demand".into(),
            idle_release_secs: 60,
            max_batch_tokens: 1024,
            max_batch_seqs: 64,
            min_free_mib: 384,
            cpu_fallback: true,
            cpu_threads: 6,
            cpu_kernel: "sse".into(),
            cpu_nice: 10,
        }
    }
}

impl Config {
    pub fn load(path: Option<&str>) -> Result<Config, String> {
        let path = path.map(str::to_string).or_else(|| std::env::var("STRATA_EMBED_CONFIG").ok());
        match path {
            None => Ok(Config::default()),
            Some(p) => {
                let s = std::fs::read_to_string(&p).map_err(|e| format!("{p}: {e}"))?;
                toml::from_str(&s).map_err(|e| format!("{p}: {e}"))
            }
        }
    }

    /// `--key value` overrides; returns the arguments it did not consume.
    pub fn apply_args(&mut self, args: &[String]) -> Result<Vec<String>, String> {
        let mut rest = Vec::new();
        let mut it = args.iter();
        while let Some(a) = it.next() {
            let mut val = || it.next().cloned().ok_or(format!("{a} needs a value"));
            let num = |v: String| v.parse::<usize>().map_err(|_| format!("{a}: not a number: {v}"));
            match a.as_str() {
                "--listen" => self.server.listen = val()?,
                "--model" => self.model.path = val()?,
                "--alias" => self.server.model_alias = val()?,
                "--pooling" => self.model.pooling = val()?,
                "--backend" => self.device.backend = val()?,
                "--gpu" => self.device.gpu = num(val()?)? as i32,
                "--act" => self.device.act = val()?,
                "--weights" => self.device.weights = val()?,
                "--residency" => self.device.residency = val()?,
                "--idle-release" => self.device.idle_release_secs = num(val()?)? as u64,
                "--max-batch-tokens" => self.device.max_batch_tokens = num(val()?)?,
                "--max-batch-seqs" => self.device.max_batch_seqs = num(val()?)?,
                "--min-free-mib" => self.device.min_free_mib = num(val()?)?,
                "--cpu-threads" => self.device.cpu_threads = num(val()?)?,
                "--cpu-kernel" => self.device.cpu_kernel = val()?,
                "--cpu-nice" => self.device.cpu_nice = val()?.parse().map_err(|_| format!("{a}: not a number"))?,
                "--no-cpu-fallback" => self.device.cpu_fallback = false,
                "--enabled" => self.enabled = val()? != "false",
                _ => rest.push(a.clone()),
            }
        }
        Ok(rest)
    }

    pub fn pooling(&self) -> Result<Option<Pooling>, String> {
        match self.model.pooling.as_str() {
            "auto" => Ok(None),
            "cls" => Ok(Some(Pooling::Cls)),
            "mean" => Ok(Some(Pooling::Mean)),
            p => Err(format!("model.pooling: '{p}' (auto, cls, mean)")),
        }
    }

    pub fn options(&self, ctx: usize) -> Result<Options, String> {
        let d = &self.device;
        let o = Options {
            backend: match d.backend.as_str() {
                "cuda" => Backend::Cuda,
                "cpu" => Backend::Cpu,
                b => return Err(format!("device.backend: '{b}' (cuda, cpu)")),
            },
            gpu: d.gpu,
            gpu_label: self.gpu_label.clone().unwrap_or_else(|| d.gpu.to_string()),
            act: Act::parse(&d.act).ok_or(format!("device.act: '{}' (x2, int8, f32)", d.act))?,
            weights: Weights::parse(&d.weights).ok_or(format!("device.weights: '{}' (q8, q4)", d.weights))?,
            residency: match d.residency.as_str() {
                "on-demand" => Residency::OnDemand,
                "resident" => Residency::Resident,
                r => return Err(format!("device.residency: '{r}' (on-demand, resident)")),
            },
            idle_release: Duration::from_secs(d.idle_release_secs),
            max_batch_tokens: d.max_batch_tokens.max(ctx),
            max_batch_seqs: d.max_batch_seqs.max(1),
            min_free_bytes: d.min_free_mib << 20,
            shared_context: false,
            cpu_fallback: d.cpu_fallback,
            cpu_threads: d.cpu_threads.max(1),
            cpu_sse: match d.cpu_kernel.as_str() {
                "sse" => true,
                "reference" => false,
                k => return Err(format!("device.cpu_kernel: '{k}' (sse, reference)")),
            },
            cpu_nice: d.cpu_nice,
        };
        // the combination the device rejects on every load: refuse it at start, not as a silent CPU fallback
        if o.backend == Backend::Cuda && o.weights == Weights::Q4 && o.act == Act::F32 {
            return Err("device: weights = \"q4\" needs act = \"x2\" or \"int8\" (4-bit weights are not available with f32 activations)".into());
        }
        Ok(o)
    }
}
