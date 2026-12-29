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
        let card = if crate::nemo::served() {
            // the model card's, for every reply
            Sampling { temperature: Some(1.0), top_p: Some(1.0), min_p: Some(0.005), ..Sampling::default() }
        } else { Sampling {
            temperature: Some(if thinks { 1.0 } else { 0.7 }),
            top_p: Some(if thinks { 0.95 } else { 0.8 }),
            top_k: Some(20),
            presence_penalty: Some(if thinks || greedy { 0.0 } else { 1.5 }),
            ..Sampling::default()
        } };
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

/// The defaults of a reply with the Chat settings shared with other apps over the config's.
pub fn defaults(thinks: bool, asked: Option<f32>) -> Result<Sampling, String> {
    let (all, thinking) = sampling()?;
    let mut shared = crate::settings::shared();
    shared.retain(|k, _| ["temperature", "top_p", "top_k", "seed"].contains(&k.as_str()));
    let shared = Sampling::parse(&Value::Object(shared))?;
    Ok(shared.over(&Sampling::defaults(all, thinking, thinks, asked.or(shared.temperature))))
}

/// `/props`: the sampling a thinking request gets (the model card's, under the config's and the shared settings), in llama.cpp's names.
pub fn card_and_config() -> Map<String, Value> {
    let none = Sampling::default();
    let all = sampling().map_or(&none, |s| &s.0);
    let shared = Sampling::parse(&Value::Object(crate::settings::shared().into_iter().filter(|(k, _)| ["temperature", "top_p", "top_k", "seed"].contains(&k.as_str())).collect())).unwrap_or_default();
    let d = shared.over(&Sampling::defaults(all, &none, true, shared.temperature));
    let real = |v: Option<f32>| v.map(|v| v.to_string().parse::<f64>().unwrap_or(0.0).into());
    let rows: [(&str, Option<Value>); 9] = [
        ("temperature", real(d.temperature)), ("top_p", real(d.top_p)), ("top_k", d.top_k.map(Value::from)), ("min_p", real(d.min_p)), ("seed", d.seed.map(Value::from)),
        ("repeat_penalty", real(d.repetition_penalty)), ("presence_penalty", real(d.presence_penalty.filter(|p| *p != 0.0))),
        ("frequency_penalty", real(d.frequency_penalty)), ("repeat_last_n", d.penalty_last_n.map(Value::from)),
    ];
    rows.into_iter().filter_map(|(k, v)| Some((k.to_string(), v?))).collect()
}

/// What a run config turns into.
#[derive(Debug, PartialEq)]
pub struct Start {
    pub args: Vec<OsString>,
    pub env: Vec<(String, OsString)>,
    pub cwd: Option<PathBuf>,
}

/// Settings the Python server acts on for this model and this server does not have: refused at the start, never ignored.
const REFUSED: [&str; 22] = [
    "codex_thread_titles", "codex_compaction_cache", "reasoning_close_retry", "reasoning_loop_recovery", "slot_save_path", "replicas", "split_serve", "api_keys", "max_tokens", "min_tokens", "images", "mcp",
    "parallel", "vram_elastic", "elastic", "loop_direct_t1", "expert_profile_save", "pre", "qwen4_loop", "qwen4_mtp", "user_vision", "batch_telemetry",
];

/// Keys that are read here, that only setup and the app use, or that say nothing for this model.
const KNOWN: [&str; 80] = [
    "exe", "args", "cwd", "tokenizer", "model_name", "display_name", "arch", "log", "port", "host", "gpu", "gpu_order", "layer_split", "backend", "env", "vision", "drafting", "effort", "thinking",
    "ui_thinking_written", "ui_vision_enabled", "reasoning_effort", "sampling", "sampling_thinking", "aliases", "strict_model", "answer_room", "open_browser", "api_key", "allowed_hosts",
    "trusted_origins", "cors_origins", "user_args", "args_written", "reasoning_budget_tokens", "fit_max_tokens", "anthropic_thinking", "effort_position", "slot_cache_mib",
    "conversation_cache_gb", "idle_unload_s", "mtp", "lazy_load", "engine_silence_s", "engine_ready_s", "api_monitor", "before_load", "before_load_timeout_s", "before_load_strict",
    "before_load_ignore_failure", "min_free_vram_mib", "repeat_stop_tokens", "undeclared_tool_calls", "tool_call_recovery", "tool_markup_retry", "threads", "lib_dirs", "prevent_sleep",
    "split_fallback", "split_skip_if_fits", "split_engine_note", "special_ids", "draft_costs", "elastic_mib", "elastic_idle_s", "expert_profile_save_every", "hip_ordinal",
    "inkling_budget_cap", "inkling_thinking_budget", "loop_cd_thinking", "pool_cores", "replica_cpus", "replica_load_tokens", "vram_segment_mib", "model",
    "env_to_user", "max_queue", "queue_timeout", "telemetry_read_key", "normalizer",
];

fn empty(v: &Value) -> bool {
    match v {
        Value::Null | Value::Bool(false) => true,
        Value::Number(n) => n.as_f64() == Some(0.0),
        Value::String(s) => s.is_empty(),
        Value::Array(a) => a.is_empty(),
        Value::Object(o) => o.is_empty(),
        Value::Bool(true) => false,
    }
}

/// A list of words in the config: one word, or a list of them.
fn words_of(cfg: &Map<String, Value>, key: &str) -> Result<Vec<String>, String> {
    match cfg.get(key) {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(s)) if s.is_empty() => Ok(Vec::new()),
        Some(Value::String(s)) => Ok(vec![s.clone()]),
        Some(Value::Array(a)) if a.iter().all(Value::is_string) => Ok(a.iter().filter_map(Value::as_str).map(String::from).collect()),
        Some(_) => Err(format!("config \"{key}\": expected a name or a list of them")),
    }
}

/// The settings that only switch something or carry a number: each becomes one variable, checked here so that a wrong one stops the start.
fn switches(cfg: &Map<String, Value>) -> Result<Vec<(String, OsString)>, String> {
    let mut out: Vec<(String, OsString)> = Vec::new();
    let given = |key: &str| cfg.get(key).filter(|v| !v.is_null());
    for (key, name, on) in [
        ("fit_max_tokens", "STRATA_API_FIT", false),
        ("answer_room", "STRATA_API_ANSWER_ROOM", false),
        ("lazy_load", "STRATA_API_LAZY", true),
        ("api_monitor", "STRATA_API_MONITOR", true),
        ("strict_model", "STRATA_STRICT_MODEL", true),
        ("before_load_strict", "STRATA_API_BEFORE_LOAD_STRICT", true),
        ("env_to_user", "STRATA_API_ENV_TO_USER", true),
        ("before_load_ignore_failure", "STRATA_API_BEFORE_LOAD_IGNORE", true),
    ] {
        if cfg.get(key) == Some(&Value::Bool(on)) {
            out.push((name.into(), if on { "1" } else { "0" }.into()));
        }
    }
    for (key, name, whole) in [
        ("reasoning_budget_tokens", "STRATA_API_THINKING_BUDGET", true),
        ("repeat_stop_tokens", "STRATA_API_REPEAT_STOP", true),
        ("idle_unload_s", "STRATA_API_IDLE_UNLOAD_S", false),
        ("engine_silence_s", "STRATA_API_ENGINE_SILENCE_S", false),
        ("engine_ready_s", "STRATA_API_ENGINE_READY_S", false),
        ("before_load_timeout_s", "STRATA_API_BEFORE_LOAD_S", false),
        ("min_free_vram_mib", "STRATA_API_MIN_FREE_VRAM_MIB", false),
        ("max_queue", "STRATA_API_MAX_QUEUE", true),
        ("queue_timeout", "STRATA_API_QUEUE_S", false),
    ] {
        if let Some(v) = given(key) {
            let n = v.as_f64().filter(|n| *n >= 0.0 && (!whole || n.fract() == 0.0));
            let n = n.ok_or_else(|| format!("config \"{key}\": expected a {}number, 0 or more, not {v}", if whole { "whole " } else { "" }))?;
            out.push((name.into(), n.to_string().into()));
        }
    }
    if given("max_queue").and_then(Value::as_u64).is_some_and(|n| n > 4096) {
        return Err("config \"max_queue\" must be a whole number in 0..4096".into());
    }
    if given("queue_timeout").is_some_and(|t| t.as_f64().is_none_or(|t| !(0.1..=600.0).contains(&t)) || given("max_queue").is_none()) {
        return Err("config \"queue_timeout\" must be seconds in 0.1..600, and needs \"max_queue\"".into());
    }
    if let Some(mode) = given("anthropic_thinking") {
        match mode.as_str() {
            Some("model") => {}
            Some("on_request") => out.push(("STRATA_API_ANTHROPIC_THINKING".into(), "on_request".into())),
            _ => return Err(format!("config anthropic_thinking must be \"model\" or \"on_request\", not {mode}")),
        }
    }
    if let Some(command) = given("before_load") {
        if !(command.is_string() || command.as_array().is_some_and(|a| !a.is_empty() && a.iter().all(Value::is_string))) {
            return Err("config \"before_load\": expected a command line or a list of its words".into());
        }
        out.push(("STRATA_API_BEFORE_LOAD".into(), command.to_string().into()));
    }
    // these change what a reply looks like: only the ways this server has
    for (key, only) in [("undeclared_tool_calls", Value::from("text")), ("tool_call_recovery", Value::Bool(true)), ("tool_markup_retry", Value::Bool(true))] {
        if given(key).is_some_and(|v| *v != only) {
            return Err(format!("config \"{key}\": this server has only {only}"));
        }
    }
    let lists = [("allowed_hosts", "STRATA_ALLOWED_HOSTS"), ("trusted_origins", "STRATA_API_TRUSTED_ORIGINS"), ("cors_origins", "STRATA_API_CORS_ORIGINS")];
    let mut rules = Vec::new();
    for (key, name) in lists {
        let mut words = words_of(cfg, key)?;
        if key == "allowed_hosts" {
            words.extend(std::env::var(name).unwrap_or_default().split(',').filter(|w| !w.trim().is_empty()).map(String::from));
        }
        if !words.is_empty() {
            out.push((name.into(), words.join(",").into()));
        }
        rules.push(words);
    }
    crate::web::Rules::new("127.0.0.1", &rules[0], &rules[1], &rules[2])?;
    Ok(out)
}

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

/// The word after `name` in the engine's arguments.
fn s_after(args: &[OsString], name: &str) -> Option<OsString> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

/// `host:port` as a socket address: "localhost" is this computer, an IPv6 address gets its brackets.
fn address(host: &str, port: &str) -> String {
    match host {
        "localhost" => format!("127.0.0.1:{port}"),
        h if h.contains(':') && !h.starts_with('[') => format!("[{h}]:{port}"),
        h => format!("{h}:{port}"),
    }
}

/// `text`: the config; `path`: its file (the picture reader's section is read from it again); `launch_dir`: where the launcher started us.
pub fn start(text: &str, path: &Path, launch_dir: &Path, host: Option<&str>, port: Option<&str>) -> Result<Start, String> {
    let cfg: Map<String, Value> = serde_json::from_str(text).map_err(|e| format!("{}: {e}", path.display()))?;
    let string = |key: &str| cfg.get(key).and_then(Value::as_str);
    let need = |key: &str| string(key).ok_or_else(|| format!("config: \"{key}\" is missing"));
    let dialect = string("arch").and_then(crate::dialect::Dialect::of_arch).ok_or("config \"arch\": this server runs qwen4exp_q4_lite and nemochonk only")?;
    if let Some(key) = REFUSED.iter().find(|k| cfg.get(**k).is_some_and(|v| !empty(v))) {
        return Err(format!("config \"{key}\" is not supported by this server"));
    }
    for key in cfg.keys().filter(|k| !KNOWN.contains(&k.as_str()) && !REFUSED.contains(&k.as_str())) {
        eprintln!("[strata] config \"{key}\": this server does not know it; ignored");
    }
    let list = cfg.get("args").and_then(Value::as_array).ok_or("config: \"args\" is missing")?;
    if !list.iter().all(Value::is_string) {
        return Err("config \"args\": expected strings".into());
    }
    // the person's own options over setup's; the draft layer off takes its options out
    let mut engine = crate::settings::merge_args(list, cfg.get("user_args").and_then(Value::as_array).map_or(&[], Vec::as_slice));
    if cfg.get("mtp") == Some(&Value::Bool(false)) && engine.iter().any(|a| ["--mtp", "--spec-min-p", "--batch-mtp"].contains(&a.as_str())) {
        return Err("config \"mtp\": false is not supported by this server for an engine started with a draft layer".into());
    }
    let vision = cfg.get("vision").filter(|v| v.is_object());
    // the engine's `--vision` is added when the reader has started (main), as in the plain form
    // (a reader on a card of its own takes nothing from the engine's)
    let apart = vision.and_then(|v| v["cuda_device"].as_i64()).is_some_and(|d| match cfg.get("gpu") {
        Some(Value::Array(a)) => !a.is_empty() && a.iter().all(|g| g.as_i64().is_some_and(|g| g != d)),
        Some(g) => g.as_i64().is_some_and(|g| g != d),
        None => false,
    });
    if vision.is_some_and(|v| v["gpu"] == true) && !apart && !engine.iter().any(|a| a == "--vram-reserve-mib") {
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
    let mut args: Vec<OsString> = vec![address(host.or(string("host")).unwrap_or("127.0.0.1"), &port).into(), need("model_name")?.into(), "--".into(), exe.into(), "--serve".into()];
    args.extend(engine.into_iter().map(OsString::from));

    let mut env: Vec<(String, OsString)> = Vec::new();
    if !gpus.is_empty() {
        env.push(("CUDA_DEVICE_ORDER".into(), "PCI_BUS_ID".into()));
        env.push(("CUDA_VISIBLE_DEVICES".into(), gpus.join(",").into()));
        env.push(("STRATA_API_GPUS".into(), gpus.join(",").into()));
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
    if let Some(level) = level(&cfg) {
        env.push(("STRATA_API_EFFORT".into(), level.into()));
    }
    env.extend(switches(&cfg)?);
    env.push(("STRATA_API_CONFIG".into(), path.into()));
    env.push(("STRATA_API_DIALECT".into(), dialect.name.into()));
    if let Some(name) = string("display_name") {
        env.push(("STRATA_API_DISPLAY_NAME".into(), name.into()));
    }
    // the environment's keys win; "none" is the owner's word for no key
    for (key, name) in [("api_key", "STRATA_API_KEY"), ("telemetry_read_key", "STRATA_TELEMETRY_KEY")] {
        let given = words_of(&cfg, key)?;
        if std::env::var_os(name).is_some() || given.is_empty() || given.len() == 1 && given[0].trim().eq_ignore_ascii_case("none") {
            continue;
        }
        if given.iter().any(|k| k.trim().is_empty()) {
            return Err(format!("config \"{key}\": a key was given but it is empty"));
        }
        env.push((name.into(), given.join(",").into()));
    }
    // `/props` names the weights as the Python server does for this engine: by its option, not by the files at the end of the line
    let option = |name: &str| s_after(&args, name);
    env.push(("STRATA_API_MODEL_PATH".into(), option("--native").or_else(|| option("--pack")).unwrap_or_else(|| "pack/full".into())));
    if std::env::var_os("STRATA_API_WEB").is_none() && launch_dir.join("serve/web").is_dir() {
        env.push(("STRATA_API_WEB".into(), launch_dir.join("serve/web").into()));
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

/// `--check-config FILE`: whether `--config FILE` would start, without starting anything (run in the installation's terminal/ directory).
/// -> the engine's command line
pub fn check(file: &Path) -> Result<String, String> {
    let path = std::path::absolute(file).map_err(|e| e.to_string())?;
    let body = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let got = start(&body, &path, &std::env::current_dir().map_err(|e| e.to_string())?, None, None)?;
    let words: Vec<_> = got.args.iter().skip_while(|a| *a != "--").skip(1).map(|a| a.to_string_lossy()).collect();
    if !Path::new(&*words[0]).is_file() {
        return Err(format!("no engine at {}", words[0]));
    }
    Ok(words.join(" "))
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
        assert_eq!(words(&s), ["127.0.0.1:8080", "m", "--", "/p/bin/strata-wm", "--serve", "--max-context", "147456", "a.gguf", "b.gguf", "--layer-split", "auto"]);
        let env = |k: &str| s.env.iter().rev().find(|e| e.0 == k).map(|e| e.1.to_str().unwrap().to_string());
        assert_eq!(env("CUDA_VISIBLE_DEVICES").as_deref(), Some("0,1"));
        assert_eq!(env("WM_GRAPH").as_deref(), Some("1"));
        assert_eq!(env(THINKING).as_deref(), Some(r#"{"temperature":0.98}"#));
        assert_eq!(env("STRATA_API_VISION"), None);
        assert_eq!(env("STRATA_API_DIALECT").as_deref(), Some("qwen4"));
        assert_eq!(env("STRATA_API_DISPLAY_NAME"), None);
        c["vision"] = json!({"exe": "x", "gpu": true});
        c["display_name"] = json!("Mistral Nemo");
        let s = started(&c).unwrap();
        assert!(s.env.iter().any(|e| e.0 == "STRATA_API_DISPLAY_NAME" && e.1 == "Mistral Nemo"));
        assert_eq!(words(&s)[9..], ["--vram-reserve-mib", "700", "--layer-split", "auto"]);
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
