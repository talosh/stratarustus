// `strata-api --config FILE [--host H] [--port N]`: the run config that the Python `serve/server.py --engine strata` takes, so that a host's launcher
// changes one line to change servers and the P5000 and the RTX 6000 lines start the same way.
//
// The config becomes the plain start form (`strata-api <address> <model> -- <engine> args...` with the STRATA_API_* settings) and the process
// replaces itself with that. The rules are Python's for arch qwen4exp_q4_lite: `engine_args`, `child_env`, `sampling_defaults_from_config`.

use serde_json::{Map, Value};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Sampling fields a request may leave out (the config's `sampling` and `sampling_thinking` blocks).
#[derive(Default, Clone, Debug, PartialEq)]
pub struct Sampling {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub min_p: Option<f32>,
    pub seed: Option<u64>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub penalty_last_n: Option<i64>,
}

impl Sampling {
    /// `sampling_defaults_from_config`: a bad value refuses to start the server, an unknown key is named and ignored.
    pub fn parse(block: &Value) -> Result<Sampling, String> {
        let mut out = Sampling::default();
        let object = match block {
            Value::Null => return Ok(out),
            Value::Object(o) => o,
            _ => return Err("config sampling: expected an object".into()),
        };
        for (alias, name) in [("repeat_penalty", "repetition_penalty"), ("repeat_last_n", "penalty_last_n")] {
            let set = |k: &str| object.get(k).is_some_and(|v| !v.is_null());
            if set(alias) && set(name) {
                return Err(format!("config sampling: both '{alias}' and '{name}' are set; they are the same setting, keep one"));
            }
        }
        for (key, value) in object {
            if value.is_null() {
                continue;
            }
            let bad = |what: &str| format!("config sampling.{key}={value}: expected {what}");
            let number = value.as_f64();
            let real = |ok: fn(f64) -> bool, what: &str| number.filter(|n| ok(*n)).map(|n| Some(n as f32)).ok_or_else(|| bad(what));
            let whole = |ok: fn(f64) -> bool, what: &str| number.filter(|n| n.fract() == 0.0 && ok(*n)).ok_or_else(|| bad(what));
            match key.as_str() {
                "temperature" => out.temperature = real(|n| n >= 0.0, "a number >= 0 (0 = greedy)")?,
                "top_p" => out.top_p = real(|n| n > 0.0 && n <= 1.0, "0 < top_p <= 1")?,
                "min_p" => out.min_p = real(|n| (0.0..=1.0).contains(&n), "0 <= min_p <= 1")?,
                "top_k" => out.top_k = Some(whole(|n| (1.0..=64.0).contains(&n), "an integer 1..64")? as u32),
                "presence_penalty" => out.presence_penalty = real(|n| n >= 0.0, "a number >= 0")?,
                "frequency_penalty" => out.frequency_penalty = real(|n| n >= 0.0, "a number >= 0")?,
                "repetition_penalty" | "repeat_penalty" => out.repetition_penalty = real(|n| n > 0.0, "a number > 0 (1 = off)")?,
                "penalty_last_n" | "repeat_last_n" => out.penalty_last_n = Some(whole(|n| n >= 0.0, "a non-negative integer")? as i64),
                "seed" => out.seed = Some(whole(|n| n > 0.0, "a positive integer")? as u64),
                _ => eprintln!("[strata] config sampling.{key}={value}: unknown key, ignored"),
            }
        }
        Ok(out)
    }

    /// `self` where it is set, else `under`.
    fn over(&self, under: &Sampling) -> Sampling {
        Sampling {
            temperature: self.temperature.or(under.temperature),
            top_p: self.top_p.or(under.top_p),
            top_k: self.top_k.or(under.top_k),
            min_p: self.min_p.or(under.min_p),
            seed: self.seed.or(under.seed),
            presence_penalty: self.presence_penalty.or(under.presence_penalty),
            frequency_penalty: self.frequency_penalty.or(under.frequency_penalty),
            repetition_penalty: self.repetition_penalty.or(under.repetition_penalty),
            penalty_last_n: self.penalty_last_n.or(under.penalty_last_n),
        }
    }

    /// The defaults of a reply that leaves fields out: the model card's, under the config's `sampling`, under `sampling_thinking` for a thinking
    /// reply. `asked`: the request's own temperature. Greedy asked for (by the request, else by `sampling`) drops the card's penalty (`asks_greedy`).
    pub fn defaults(all: &Sampling, thinking: &Sampling, thinks: bool, asked: Option<f32>) -> Sampling {
        let greedy = asked.or(all.temperature).is_some_and(|t| t <= 0.0);
        let card = Sampling {
            temperature: Some(if thinks { 1.0 } else { 0.7 }),
            top_p: Some(if thinks { 0.95 } else { 0.8 }),
            top_k: Some(20),
            presence_penalty: Some(if thinks || greedy { 0.0 } else { 1.5 }),
            ..Sampling::default()
        };
        let config = if thinks { thinking.over(all) } else { all.clone() };
        config.over(&card)
    }
}

const ALL: &str = "STRATA_API_SAMPLING";
const THINKING: &str = "STRATA_API_SAMPLING_THINKING";

fn from_env() -> Result<(Sampling, Sampling), String> {
    let one = |name: &str| match std::env::var(name) {
        Ok(text) if !text.trim().is_empty() => Sampling::parse(&serde_json::from_str(&text).map_err(|e| format!("{name}: {e}"))?),
        _ => Ok(Sampling::default()),
    };
    Ok((one(ALL)?, one(THINKING)?))
}

/// The server's sampling defaults; checked at start-up, so a bad value never reaches a request.
pub fn sampling() -> Result<&'static (Sampling, Sampling), String> {
    static SET: OnceLock<Result<(Sampling, Sampling), String>> = OnceLock::new();
    SET.get_or_init(from_env).as_ref().map_err(Clone::clone)
}

/// What a run config turns into.
#[derive(Debug, PartialEq)]
pub struct Start {
    pub args: Vec<OsString>,
    pub env: Vec<(String, OsString)>,
    pub cwd: Option<PathBuf>,
}

/// Settings of the Python server that would change what this one does and that it does not have: refused, not ignored.
const REFUSED: [&str; 14] = ["codex_thread_titles", "codex_compaction_cache", "reasoning_close_retry", "reasoning_loop_recovery", "slot_save_path", "replicas", "split_serve", "user_args", "api_keys", "lazy_load", "idle_unload_s", "reasoning_budget_tokens", "max_tokens", "min_tokens"];

/// The thinking level of a request that names none (`qwen4_kind.effort_default`): `reasoning_effort`, else `effort`, else `thinking` (on = high). A `thinking`
/// that a person switched off wins over a left-over `effort`.
fn level(cfg: &Map<String, Value>) -> Option<String> {
    let word = |key: &str| match cfg.get(key) {
        Some(Value::String(s)) if !s.trim().is_empty() => Some(s.trim().to_lowercase()),
        Some(Value::Bool(b)) => Some(if *b { "on" } else { "off" }.into()),
        _ => None,
    };
    if let Some(own) = word("reasoning_effort") {
        return Some(own);
    }
    let off = |w: &Option<String>| w.as_deref().is_some_and(|w| matches!(w, "off" | "none" | "false"));
    let (effort, switch) = (word("effort"), word("thinking"));
    let written_on = cfg.get("ui_thinking_written").is_some_and(|w| w != "off" && *w != Value::Bool(false));
    let level = if off(&switch) && !off(&effort) && written_on { switch } else { effort.or(switch) };
    level.map(|l| match l.as_str() {
        "on" | "true" => "high".into(),
        "off" | "false" => "none".into(),
        _ => l,
    })
}

/// `text`: the config; `path`: its file (the picture reader's section is read from it again); `launch_dir`: where the launcher started us.
pub fn start(text: &str, path: &Path, launch_dir: &Path, host: Option<&str>, port: Option<&str>) -> Result<Start, String> {
    let cfg: Map<String, Value> = serde_json::from_str(text).map_err(|e| format!("{}: {e}", path.display()))?;
    let string = |key: &str| cfg.get(key).and_then(Value::as_str);
    let need = |key: &str| string(key).ok_or_else(|| format!("config: \"{key}\" is missing"));
    if string("arch") != Some("qwen4exp_q4_lite") {
        return Err("config \"arch\": this server runs qwen4exp_q4_lite only".into());
    }
    if let Some(key) = REFUSED.iter().find(|k| cfg.get(**k).is_some_and(|v| !v.is_null() && *v != Value::Bool(false))) {
        return Err(format!("config \"{key}\" is not supported by this server"));
    }
    let list = cfg.get("args").and_then(Value::as_array).ok_or("config: \"args\" is missing")?;
    let mut engine: Vec<String> = list.iter().map(|a| a.as_str().map(str::to_string).ok_or("config \"args\": expected strings")).collect::<Result<_, _>>()?;
    let vision = cfg.get("vision").filter(|v| v.is_object());
    // the engine's `--vision` is added when the reader has started (main), as in the plain form
    if vision.is_some_and(|v| v["gpu"] == true) && !engine.iter().any(|a| a == "--vram-reserve-mib") {
        engine.extend(["--vram-reserve-mib".into(), "700".into()]);
    }
    let gpus: Vec<String> = match cfg.get("gpu") {
        Some(Value::Array(a)) => a.iter().map(Value::to_string).collect(),
        Some(v @ Value::Number(_)) => vec![v.to_string()],
        _ => Vec::new(),
    };
    if gpus.len() > 1 && !engine.iter().any(|a| a == "--layer-split") {
        let split = match cfg.get("layer_split") {
            None | Some(Value::Null) => "auto".to_string(),
            Some(Value::String(s)) => s.clone(),
            Some(v) => v.to_string(),
        };
        engine.extend(["--layer-split".into(), split]);
    }
    let cwd = string("cwd").map(PathBuf::from);
    let exe = need("exe")?;
    let exe = if Path::new(exe).is_absolute() { PathBuf::from(exe) } else { cwd.clone().unwrap_or_else(|| launch_dir.into()).join(exe) };
    let port = match (port, cfg.get("port")) {
        (Some(p), _) => p.to_string(),
        (None, Some(p)) => p.to_string(),
        (None, None) => "8080".into(),
    };
    let mut args: Vec<OsString> = vec![format!("{}:{port}", host.unwrap_or("127.0.0.1")).into(), need("model_name")?.into(), "--".into(), exe.into()];
    args.extend(engine.into_iter().map(OsString::from));

    let mut env: Vec<(String, OsString)> = Vec::new();
    if !gpus.is_empty() {
        env.push(("CUDA_DEVICE_ORDER".into(), "PCI_BUS_ID".into()));
        env.push(("CUDA_VISIBLE_DEVICES".into(), gpus.join(",").into()));
    }
    for (key, value) in cfg.get("env").and_then(Value::as_object).into_iter().flatten() {
        env.push((key.clone(), value.as_str().map_or_else(|| value.to_string(), str::to_string).into()));
    }
    env.push(("STRATA_API_TOKENIZER".into(), need("tokenizer")?.into()));
    if let Some(log) = string("log") {
        env.push(("STRATA_API_ENGINE_LOG".into(), log.into()));
    }
    if vision.is_some() {
        env.push(("STRATA_API_VISION".into(), path.into()));
    }
    for (key, name) in [("sampling", ALL), ("sampling_thinking", THINKING)] {
        if let Some(block) = cfg.get(key).filter(|v| !v.is_null()) {
            Sampling::parse(block)?;
            env.push((name.into(), block.to_string().into()));
        }
    }
    let names: Vec<&str> = match cfg.get("aliases") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(s)) => s.split(',').collect(),
        Some(Value::Array(a)) if a.iter().all(Value::is_string) => a.iter().filter_map(Value::as_str).collect(),
        Some(_) => return Err("config \"aliases\": expected a list of model names".into()),
    };
    if !names.is_empty() {
        env.push(("STRATA_API_ALIASES".into(), names.join(",").into()));
    }
    if cfg.get("strict_model") == Some(&Value::Bool(true)) {
        env.push(("STRATA_STRICT_MODEL".into(), "1".into()));
    }
    if let Some(level) = level(&cfg) {
        env.push(("STRATA_API_EFFORT".into(), level.into()));
    }
    if cfg.get("answer_room") == Some(&Value::Bool(false)) {
        env.push(("STRATA_API_ANSWER_ROOM".into(), "0".into()));
    }
    if std::env::var_os("STRATA_SEAMLESS_DIR").is_none() {
        // where the Python module keeps its records: <install>/home/seamless for a launcher that starts in <install>/terminal
        if !launch_dir.join("serve/seamless.py").exists() {
            return Err("set STRATA_SEAMLESS_DIR, or start in the installation's terminal/ directory".into());
        }
        let install = launch_dir.parent().ok_or("no parent directory")?;
        env.push(("STRATA_SEAMLESS_DIR".into(), install.join("home/seamless").into()));
    }
    Ok(Start { args, env, cwd })
}

/// `--config` on the command line: start again in the plain form. Returns only on an error.
pub fn run(mut args: impl Iterator<Item = OsString>) -> std::io::Error {
    let prepared = (|| -> Result<Start, String> {
        let mut text = |name: &str| args.next().and_then(|v| v.into_string().ok()).ok_or(format!("{name} needs a value"));
        let path = PathBuf::from(text("--config")?);
        let (mut host, mut port) = (None, None);
        while let Ok(flag) = text("") {
            match flag.as_str() {
                "--host" => host = Some(text("--host")?),
                "--port" => port = Some(text("--port")?),
                other => return Err(format!("unknown option {other} (--config FILE [--host H] [--port N])")),
            }
        }
        let path = std::path::absolute(&path).map_err(|e| e.to_string())?;
        let body = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        start(&body, &path, &std::env::current_dir().map_err(|e| e.to_string())?, host.as_deref(), port.as_deref())
    })();
    let start = match prepared {
        Ok(start) => start,
        Err(why) => return std::io::Error::other(why),
    };
    let me = match std::env::current_exe() {
        Ok(me) => me,
        Err(e) => return e,
    };
    let mut command = std::process::Command::new(me);
    command.args(&start.args).envs(start.env);
    if let Some(cwd) = start.cwd {
        command.current_dir(cwd);
    }
    std::os::unix::process::CommandExt::exec(&mut command)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn config() -> Value {
        json!({"exe": "/p/bin/strata-wm", "args": ["--max-context", "147456", "a.gguf", "b.gguf"], "cwd": "/p", "tokenizer": "/p/tok",
               "model_name": "m", "arch": "qwen4exp_q4_lite", "log": "/p/engine.log", "port": 8097, "gpu": [0, 1], "drafting": "off",
               "env": {"WM_GRAPH": "1"}, "sampling_thinking": {"temperature": 0.98}})
    }

    fn started(c: &Value) -> Result<Start, String> {
        let dir = std::env::temp_dir().join(format!("strata-api-runconfig-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("terminal/serve")).unwrap();
        std::fs::write(dir.join("terminal/serve/seamless.py"), "").unwrap();
        start(&c.to_string(), Path::new("/p/c.json"), &dir.join("terminal"), None, Some("8080"))
    }

    fn words(s: &Start) -> Vec<&str> {
        s.args.iter().map(|a| a.to_str().unwrap()).collect()
    }

    /// The engine arguments the Python server makes of the same configs (checked with its own `engine_args`, 2026-12-23).
    #[test]
    fn the_engine_gets_the_arguments_python_gives_it() {
        let mut c = config();
        let s = started(&c).unwrap();
        assert_eq!(words(&s), ["127.0.0.1:8080", "m", "--", "/p/bin/strata-wm", "--max-context", "147456", "a.gguf", "b.gguf", "--layer-split", "auto"]);
        let env = |k: &str| s.env.iter().rev().find(|e| e.0 == k).map(|e| e.1.to_str().unwrap().to_string());
        assert_eq!(env("CUDA_VISIBLE_DEVICES").as_deref(), Some("0,1"));
        assert_eq!(env("WM_GRAPH").as_deref(), Some("1"));
        assert_eq!(env(THINKING).as_deref(), Some(r#"{"temperature":0.98}"#));
        assert_eq!(env("STRATA_API_VISION"), None);
        c["vision"] = json!({"exe": "x", "gpu": true});
        let s = started(&c).unwrap();
        assert_eq!(words(&s)[8..], ["--vram-reserve-mib", "700", "--layer-split", "auto"]);
        assert!(s.env.iter().any(|e| e.0 == "STRATA_API_VISION" && e.1 == "/p/c.json"));
    }

    #[test]
    fn what_this_server_cannot_do_is_refused() {
        for (key, value) in [("arch", json!("hy4")), ("replicas", json!(2)), ("sampling", json!({"top_p": 2})), ("sampling_thinking", json!({"temperature": -1}))] {
            let mut c = config();
            c[key] = value;
            assert!(started(&c).is_err(), "{key}");
        }
    }

    #[test]
    fn the_configs_sampling_is_between_the_card_and_the_request() {
        let none = Sampling::default();
        let t = |v: Value| Sampling::parse(&v).unwrap();
        let think = t(json!({"temperature": 0.98}));
        let d = Sampling::defaults(&none, &think, true, None);
        assert_eq!((d.temperature, d.top_p, d.top_k, d.presence_penalty), (Some(0.98), Some(0.95), Some(20), Some(0.0)));
        let d = Sampling::defaults(&none, &think, false, None);
        assert_eq!((d.temperature, d.top_p, d.presence_penalty), (Some(0.7), Some(0.8), Some(1.5)));
        assert_eq!(Sampling::defaults(&none, &think, false, Some(0.0)).presence_penalty, Some(0.0));
        let all = t(json!({"temperature": 0, "repeat_penalty": 1.1, "min_p": null}));
        let d = Sampling::defaults(&all, &think, false, None);
        assert_eq!((d.temperature, d.presence_penalty, d.repetition_penalty), (Some(0.0), Some(0.0), Some(1.1)));
        assert_eq!(Sampling::defaults(&all, &think, true, None).temperature, Some(0.98));
        assert!(Sampling::parse(&json!({"repeat_penalty": 1.1, "repetition_penalty": 1.2})).is_err());
    }
}
