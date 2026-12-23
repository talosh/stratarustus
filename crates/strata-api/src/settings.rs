// What the web page changes: the Chat settings every client gets for what it leaves out (`/settings`, kept beside the config as
// <config>.shared-settings.json) and a short list of the run config's keys (`/config`, used from the next start). The Python server's
// `clean_shared_defaults`, `load_shared_settings` (serve/server_parts/http_api.py) and serve/runconfig.py: the same keys, checks, texts and files.
use crate::chat::py_repr;
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex, OnceLock, RwLock};

/// The run config this server was started with (STRATA_API_CONFIG, set by `--config`).
pub fn config_path() -> Option<&'static Path> {
    static PATH: OnceLock<Option<PathBuf>> = OnceLock::new();
    PATH.get_or_init(|| std::env::var_os("STRATA_API_CONFIG").map(PathBuf::from)).as_deref()
}

// ---------------------------------------------------------------------------------------------------- the shared Chat settings

static SHARED: LazyLock<RwLock<Map<String, Value>>> = LazyLock::new(Default::default);

pub fn shared() -> Map<String, Value> {
    SHARED.read().unwrap_or_else(|p| p.into_inner()).clone()
}

pub fn shared_get(key: &str) -> Option<Value> {
    SHARED.read().unwrap_or_else(|p| p.into_inner()).get(key).cloned()
}

fn shared_file() -> Option<PathBuf> {
    config_path().map(|p| {
        let mut name = p.with_extension("").into_os_string();
        name.push(".shared-settings.json");
        name.into()
    })
}

/// A JSON number that is whole (Python: `value == int(value)`), as an integer.
fn whole(v: &Value) -> Option<i64> {
    v.as_i64().or_else(|| v.as_f64().filter(|f| f.fract() == 0.0 && f.abs() < 9e18).map(|f| f as i64))
}

/// One shared setting, checked: `None` for an empty one (not set).
fn clean_one(key: &str, value: &Value) -> Result<Option<Value>, String> {
    if value.is_null() || *value == "" {
        return Ok(None);
    }
    let number = value.as_f64();
    let real = |ok: fn(f64) -> bool, text: &str| number.filter(|n| ok(*n)).map(|n| json!(n)).ok_or_else(|| text.to_string());
    let int = |ok: fn(i64) -> bool, text: String| whole(value).filter(|n| ok(*n)).map(|n| json!(n)).ok_or(text);
    Ok(Some(match key {
        "reasoning_effort" => {
            let off = *value == Value::Bool(false) || value.as_str().is_some_and(|s| matches!(s.trim().to_lowercase().as_str(), "off" | "false" | "disabled"));
            match if off { Some("none") } else { value.as_str() } {
                Some(level @ ("none" | "low" | "medium" | "high")) => json!(level),
                _ => return Err("reasoning_effort: none, off, low, medium or high".into()),
            }
        }
        "temperature" => real(|n| (0.0..=2.0).contains(&n), "temperature: 0..2")?,
        "top_p" => real(|n| n > 0.0 && n <= 1.0, "top_p: 0 < top_p <= 1")?,
        "top_k" => int(|n| (1..=64).contains(&n), "top_k: an integer 1..64".into())?,
        "seed" | "max_tokens" => int(|n| n > 0, format!("{key}: a positive integer"))?,
        "reasoning_budget_tokens" => int(|n| n >= 0, "reasoning_budget_tokens: a whole number of tokens (0: no budget)".into())?,
        "experimental_speed_projection" => match value {
            Value::Bool(_) => value.clone(),
            _ => return Err("experimental_speed_projection: true or false".into()),
        },
        _ => return Err(format!("unknown setting {}", py_repr(&key.into()))),
    }))
}

fn clean(defaults: &Value) -> Result<Map<String, Value>, String> {
    let mut out = Map::new();
    match defaults {
        Value::Null => {}
        Value::Object(d) => {
            for (key, value) in d {
                if let Some(v) = clean_one(key, value)? {
                    out.insert(key.clone(), v);
                }
            }
        }
        _ => return Err("defaults must be an object".into()),
    }
    Ok(out)
}

/// The settings kept from the last run: one bad key does not take the others with it.
pub fn load_shared() {
    let Some(path) = shared_file() else { return };
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return,
        Err(e) => return eprintln!("[strata] the Chat settings in {} are ignored ({e}); other apps use their own settings", path.display()),
    };
    let doc = match serde_json::from_str::<Value>(&text) {
        Ok(Value::Object(doc)) => doc,
        _ => return eprintln!("[strata] the Chat settings in {} are ignored (a JSON object was expected); other apps use their own settings", path.display()),
    };
    let mut out = Map::new();
    for (key, value) in &doc {
        match clean_one(key, value) {
            Ok(Some(v)) => drop(out.insert(key.clone(), v)),
            Ok(None) => {}
            Err(why) => eprintln!("[strata] the Chat setting {key} in {} is ignored: {why}", path.display()),
        }
    }
    if !out.is_empty() {
        eprintln!("[strata] Chat settings shared with other apps: {}", said(&out));
    }
    *SHARED.write().unwrap_or_else(|p| p.into_inner()) = out;
}

fn said(d: &Map<String, Value>) -> String {
    d.iter().map(|(k, v)| format!("{k}={}", v.as_str().map_or_else(|| v.to_string(), str::to_string))).collect::<Vec<_>>().join(", ")
}

/// `POST /settings`: the settings as they are now.
pub fn set_shared(body: &Value) -> Result<Value, String> {
    let defaults = body.get("defaults").ok_or("the body must be {\"defaults\": {...}} to set them, or {\"defaults\": null} to clear them")?;
    let new = clean(defaults)?;
    if let Some(path) = shared_file() {
        let done = if new.is_empty() {
            std::fs::remove_file(&path).or_else(|e| if e.kind() == std::io::ErrorKind::NotFound { Ok(()) } else { Err(e) })
        } else {
            std::fs::write(&path, pretty(&Value::Object(new.clone())))
        };
        if let Err(e) = done {
            eprintln!("[strata] could not save the shared settings: {e}");
        }
    }
    if new.is_empty() {
        eprintln!("[strata] other apps use their own settings again");
    } else {
        eprintln!("[strata] other apps now use the Chat settings: {}", said(&new));
    }
    *SHARED.write().unwrap_or_else(|p| p.into_inner()) = new;
    Ok(shared_view())
}

pub fn shared_view() -> Value {
    let s = shared();
    json!({"shared": !s.is_empty(), "defaults": s})
}

// ---------------------------------------------------------------------------------------------------- the run config's editable keys

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Bool,
    Int,
    Number,
    Names,
    Enum(&'static [&'static str]),
    /// a key of the "sampling" block: more than `lo` (or at least it), at most `hi`
    Sampling { open: bool, hi: Option<f64>, top_k: bool },
    /// an engine option kept in "args"
    Arg(&'static str),
}

const EDITABLE: [(&str, Kind, &str); 18] = [
    ("sampling.temperature", Kind::Sampling { open: false, hi: None, top_k: false }, "Default temperature for requests that send none (0 = greedy; without it the model card's: 1.0 thinking, 0.7 not)"),
    ("sampling.top_p", Kind::Sampling { open: true, hi: Some(1.0), top_k: false }, "Default top_p for requests that send none"),
    ("sampling.top_k", Kind::Sampling { open: false, hi: Some(64.0), top_k: true }, "Default top_k for requests that send none (1-64)"),
    ("sampling.min_p", Kind::Sampling { open: false, hi: Some(1.0), top_k: false }, "Default min_p for requests that send none"),
    ("reasoning_budget_tokens", Kind::Int, "Cap the thinking of every request at this many tokens (0 or empty: no cap)"),
    ("fit_max_tokens", Kind::Bool, "Shorten a max_tokens that does not fit the context (on by default); off: answer 400 like llama.cpp"),
    ("anthropic_thinking", Kind::Enum(&["model", "on_request"]), "Anthropic requests that do not ask for thinking: think as the model does (model) or not (on_request)"),
    ("effort_position", Kind::Enum(&["start", "end"]), "Where a non-default reasoning effort goes: start (the default) or end (keeps the cache when it changes)"),
    ("slot_cache_mib", Kind::Int, "Inkling-2-Mini: MiB of RAM that keep a conversation the engine would overwrite (a title, a summary) and put it back; 0 or empty: off"),
    ("conversation_cache_gb", Kind::Number, "Inkling-2-Mini (CUDA): GB of disk that keep conversations across a slot overwrite or an engine restart (default 8; 0: off)"),
    ("aliases", Kind::Names, "Other model names the server lists and answers to (comma-separated)"),
    ("idle_unload_s", Kind::Number, "Unload the model after this many seconds without requests (0 or empty: never)"),
    ("mtp", Kind::Bool, "Draft layer (MTP): off starts the engine without it (about 1 GB less graphics memory, slower words per second); empty or on: as installed"),
    ("lazy_load", Kind::Bool, "Start without loading the model; the first request loads it (text only)"),
    ("engine_silence_s", Kind::Number, "End a request when the engine says nothing for this long (default 300 s, 0 = wait)"),
    ("api_monitor", Kind::Bool, "Keep the last 100 requests' prompts and answers in memory for /api-monitor"),
    ("open_browser", Kind::Bool, "Open the chat page in the browser when the model is ready"),
    ("vram_reserve_mib", Kind::Arg("--vram-reserve-mib"), "VRAM in MiB the engine leaves free for other programs (engine default 700)"),
];

fn kind_of(key: &str) -> Option<Kind> {
    EDITABLE.iter().find(|e| e.0 == key).map(|e| e.1)
}

/// The place of a flag that has something after it in "args".
fn flag_at(args: &[Value], flag: &str) -> Option<usize> {
    args.iter().take(args.len().saturating_sub(1)).position(|a| a == flag)
}

fn value_of(cfg: &Map<String, Value>, key: &str, kind: Kind) -> Value {
    match kind {
        Kind::Sampling { .. } => cfg.get("sampling").and_then(|s| s.get(&key["sampling.".len()..])).cloned().unwrap_or(Value::Null),
        Kind::Arg(flag) => {
            let args = cfg.get("args").and_then(Value::as_array).map_or(&[][..], Vec::as_slice);
            let Some(at) = flag_at(args, flag) else { return Value::Null };
            let text = args[at + 1].as_str().map_or_else(|| args[at + 1].to_string(), str::to_string);
            text.parse::<u64>().map_or_else(|_| text.into(), Value::from)
        }
        _ => cfg.get(key).cloned().unwrap_or(Value::Null),
    }
}

fn load(path: &Path) -> Result<Map<String, Value>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    match serde_json::from_str(text.trim_start_matches('\u{feff}')).map_err(|e| e.to_string())? {
        Value::Object(cfg) => Ok(cfg),
        _ => Err(format!("{} is not a JSON object", path.file_name().unwrap_or_default().to_string_lossy())),
    }
}

/// The run config as it is on disk now (`/api/expert-heat` and the like ask it for one key).
pub fn view(path: &Path) -> Result<Value, String> {
    let cfg = load(path).map_err(|e| format!("the run config cannot be read: {e}"))?;
    let keys: Vec<Value> = EDITABLE
        .iter()
        .map(|(key, kind, help)| {
            let (name, choices) = match kind {
                Kind::Bool => ("bool", None),
                Kind::Names => ("names", None),
                Kind::Enum(c) => ("enum", Some(c)),
                _ => ("number", None),
            };
            let mut row = json!({"key": key, "value": value_of(&cfg, key, *kind), "help": help, "kind": name});
            if let Some(c) = choices {
                row["choices"] = json!(c);
            }
            row
        })
        .collect();
    Ok(json!({"file": path.file_name().unwrap_or_default().to_string_lossy(), "keys": keys, "note": "Saved to the run config; used from the next start of the model."}))
}

fn number(key: &str, v: &Value, is_whole: bool, lo: f64, hi: Option<f64>, open: bool) -> Result<Value, String> {
    let fits = v.as_f64().is_some_and(|n| (!is_whole || n.fract() == 0.0) && if open { n > lo } else { n >= lo } && hi.is_none_or(|h| n <= h));
    if !fits {
        let most = hi.map_or(String::new(), |h| format!(" and at most {h}"));
        return Err(format!("{key}: expected a {}number, {} {lo}{most}, not {}", if is_whole { "whole " } else { "" }, if open { "more than" } else { "at least" }, py_repr(v)));
    }
    Ok(if is_whole { json!(whole(v).ok_or("number too large")?) } else { v.clone() })
}

/// The value to store, or what was expected. `null` removes the key (its default applies again).
fn check(key: &str, v: &Value, cfg: &Map<String, Value>) -> Result<(Kind, Value), String> {
    let kind = kind_of(key).ok_or_else(|| format!("{} cannot be changed here (only the keys the Settings view lists)", py_repr(&key.into())))?;
    if v.is_null() {
        return Ok((kind, Value::Null));
    }
    let value = match kind {
        Kind::Bool => {
            let Value::Bool(on) = v else { return Err(format!("{key}: expected true or false, not {}", py_repr(v))) };
            let pictures = cfg.get("vision").is_some_and(|x| !matches!(x, Value::Null | Value::Bool(false)) && x.as_object().is_none_or(|o| !o.is_empty()));
            if key == "lazy_load" && *on && pictures {
                return Err("lazy_load: lazy loading is text-only, and this model reads images (\"vision\")".into());
            }
            v.clone()
        }
        Kind::Enum(choices) => match v.as_str().filter(|s| choices.contains(s)) {
            Some(_) => v.clone(),
            None => return Err(format!("{key}: expected one of {}, not {}", choices.join(", "), py_repr(v))),
        },
        Kind::Names => {
            let names: Value = match v {
                Value::String(s) => s.split(',').map(str::trim).filter(|x| !x.is_empty()).collect(),
                other => other.clone(),
            };
            let good = names.as_array().is_some_and(|a| a.iter().all(|x| x.as_str().is_some_and(|s| !s.trim().is_empty() && s.chars().count() <= 128)));
            if !good {
                return Err(format!("{key}: expected a list of model names, not {}", py_repr(&names)));
            }
            if names.as_array().is_some_and(Vec::is_empty) { Value::Null } else { names }
        }
        Kind::Int | Kind::Arg(_) => number(key, v, true, 0.0, None, false)?,
        Kind::Number => number(key, v, false, 0.0, None, false)?,
        Kind::Sampling { top_k: true, hi, .. } => number(key, v, true, 1.0, hi, false)?,
        Kind::Sampling { open, hi, .. } => json!(number(key, v, false, 0.0, hi, open)?.as_f64()),
    };
    Ok((kind, value))
}

fn same(a: &Value, b: &Value) -> bool {
    a == b || a.as_f64().zip(b.as_f64()).is_some_and(|(x, y)| x == y)
}

/// The options of an argument list with their values: `--flag value...` groups.
pub fn groups(args: &[Value]) -> Vec<Vec<String>> {
    let mut out: Vec<Vec<String>> = Vec::new();
    for a in args {
        let a = a.as_str().map_or_else(|| a.to_string(), str::to_string);
        match out.last_mut() {
            Some(last) if !a.starts_with("--") => last.push(a),
            _ => out.push(vec![a]),
        }
    }
    out
}

fn flag_of(group: &[String]) -> &str {
    group.first().filter(|f| f.starts_with("--")).map_or("", String::as_str)
}

/// `user_args.merge`: the arguments with the person's own options on top.
pub fn merge_args(args: &[Value], user: &[Value]) -> Vec<String> {
    let mine = groups(user);
    let kept = groups(args).into_iter().filter(|g| flag_of(g).is_empty() || !mine.iter().any(|m| flag_of(m) == flag_of(g)));
    kept.chain(mine.iter().cloned()).flatten().collect()
}

/// `user_args.capture`: the person's options: "user_args", with what they changed by hand in "args" since it was last written on top.
fn captured(cfg: &Map<String, Value>) -> Vec<(String, Vec<Vec<String>>)> {
    let list = |key: &str| cfg.get(key).and_then(Value::as_array);
    let by_flag = |args: &[Value]| {
        let mut out: Vec<(String, Vec<Vec<String>>)> = Vec::new();
        for g in groups(args) {
            let flag = flag_of(&g).to_string();
            match out.iter_mut().find(|e| e.0 == flag) {
                Some(e) => e.1.push(g),
                None => out.push((flag, vec![g])),
            }
        }
        out
    };
    let mut mine = by_flag(list("user_args").map_or(&[], Vec::as_slice));
    if let (Some(written), Some(args)) = (list("args_written"), list("args")) {
        let (now, was) = (by_flag(args), by_flag(written));
        let find = |all: &[(String, Vec<Vec<String>>)], flag: &str| all.iter().find(|e| e.0 == flag).map(|e| e.1.clone());
        for (flag, gs) in &now {
            if !flag.is_empty() && find(&was, flag).as_ref() != Some(gs) {
                match mine.iter_mut().find(|e| e.0 == *flag) {
                    Some(e) => e.1 = gs.clone(),
                    None => mine.push((flag.clone(), gs.clone())),
                }
            }
        }
        mine.retain(|(flag, _)| find(&was, flag).is_none() || find(&now, flag).is_some());
    }
    mine
}

/// The config with the changes made, and the keys that changed. Every value is checked first: one bad value changes nothing.
fn apply(cfg: &Map<String, Value>, changes: Option<&Value>) -> Result<(Map<String, Value>, Vec<String>), String> {
    let changes = changes.and_then(Value::as_object).filter(|c| !c.is_empty()).ok_or("send {\"set\": {\"<key>\": <value or null>, ...}}")?;
    let checked = changes.iter().map(|(k, v)| check(k, v, cfg).map(|c| (k, c))).collect::<Result<Vec<_>, _>>()?;
    let mut new = cfg.clone();
    let mut changed = Vec::new();
    for (key, (kind, v)) in checked {
        if same(&value_of(&new, key, kind), &v) {
            continue;
        }
        match kind {
            Kind::Sampling { .. } => {
                let mut block = new.get("sampling").and_then(Value::as_object).cloned().unwrap_or_default();
                let sub = &key["sampling.".len()..];
                if v.is_null() { block.shift_remove(sub) } else { block.insert(sub.into(), v) };
                if block.is_empty() { new.shift_remove("sampling") } else { new.insert("sampling".into(), block.into()) };
            }
            Kind::Arg(flag) => {
                let mut args = new.get("args").and_then(Value::as_array).cloned().unwrap_or_default();
                let text = v.to_string();
                match flag_at(&args, flag) {
                    Some(at) if v.is_null() => drop(args.drain(at..at + 2)),
                    Some(at) => args[at + 1] = json!(text),
                    None if !v.is_null() => args.extend([json!(flag), json!(text)]),
                    None => {}
                }
                new.insert("args".into(), args.clone().into());
                // a value set here is the person's: it survives setup and the app
                let mut mine: Vec<String> = captured(&new).into_iter().filter(|e| e.0 != flag).flat_map(|e| e.1).flatten().collect();
                if !v.is_null() {
                    mine.extend([flag.to_string(), text]);
                }
                if mine.is_empty() { new.shift_remove("user_args") } else { new.insert("user_args".into(), json!(mine)) };
                if new.contains_key("args_written") {
                    new.insert("args_written".into(), args.into());
                }
            }
            _ if v.is_null() => drop(new.shift_remove(key)),
            _ => drop(new.insert(key.clone(), v)),
        }
        changed.push(key.clone());
    }
    Ok((new, changed))
}

/// `POST /config` `{"set": {key: value or null}}`: the keys that changed. `Err((written, why))`: a bad request, or (`true`) a file that cannot be written.
pub fn edit(path: &Path, body: &Value) -> Result<Vec<String>, (bool, String)> {
    static LOCK: Mutex<()> = Mutex::new(());
    let _one = LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let bad = |why: String| (false, why);
    let (new, changed) = apply(&load(path).map_err(bad)?, body.get("set")).map_err(bad)?;
    if !changed.is_empty() {
        save(path, &new).map_err(|e| (true, format!("the run config cannot be written: {e}")))?;
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        eprintln!("[strata] the Settings view changed {} in {name} (the earlier file: {name}.bak); used from the next start", changed.join(", "));
    }
    Ok(changed)
}

/// Written whole beside the file and moved over it; the earlier one is kept as <name>.bak.
fn save(path: &Path, cfg: &Map<String, Value>) -> std::io::Result<()> {
    let beside = |end: &str| {
        let mut name = path.as_os_str().to_owned();
        name.push(end);
        PathBuf::from(name)
    };
    std::fs::copy(path, beside(".bak"))?;
    let tmp = beside(".tmp");
    std::fs::write(&tmp, pretty(&Value::Object(cfg.clone())))?;
    std::fs::set_permissions(&tmp, std::fs::metadata(path)?.permissions())?; // a config can hold a key: no wider than it was
    std::fs::rename(tmp, path)
}

/// `json.dumps(value, indent=1)`
pub fn pretty(v: &Value) -> String {
    fn text(s: &str) -> String {
        let plain = serde_json::to_string(s).unwrap();
        let mut out = String::with_capacity(plain.len());
        for c in plain.chars() {
            if c.is_ascii() && c != '\u{7f}' {
                out.push(c);
            } else if c == '\u{7f}' {
                out.push(c);
            } else {
                let mut units = [0u16; 2];
                c.encode_utf16(&mut units).iter().for_each(|u| out.push_str(&format!("\\u{u:04x}")));
            }
        }
        out
    }
    fn write(v: &Value, depth: usize, out: &mut String) {
        let line = |out: &mut String, depth: usize| {
            out.push('\n');
            out.extend(std::iter::repeat_n(' ', depth));
        };
        match v {
            Value::Array(a) if !a.is_empty() => {
                out.push('[');
                for (i, x) in a.iter().enumerate() {
                    out.push_str(if i > 0 { "," } else { "" });
                    line(out, depth + 1);
                    write(x, depth + 1, out);
                }
                line(out, depth);
                out.push(']');
            }
            Value::Object(m) if !m.is_empty() => {
                out.push('{');
                for (i, (k, x)) in m.iter().enumerate() {
                    out.push_str(if i > 0 { "," } else { "" });
                    line(out, depth + 1);
                    out.push_str(&text(k));
                    out.push_str(": ");
                    write(x, depth + 1, out);
                }
                line(out, depth);
                out.push('}');
            }
            Value::String(s) => out.push_str(&text(s)),
            other => out.push_str(&other.to_string()),
        }
    }
    let mut out = String::new();
    write(v, 0, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_change_touches_only_the_keys_it_names() {
        let cfg = json!({"exe": "é", "args": ["--ctx", "8", "--vram-reserve-mib", "700"], "args_written": ["--ctx", "8"], "sampling": {"top_p": 0.9}, "api_key": "k"});
        let cfg = cfg.as_object().unwrap();
        let set = |c: Value| apply(cfg, Some(&c));
        let (new, changed) = set(json!({"sampling.temperature": 1, "vram_reserve_mib": 900, "aliases": "a, b", "sampling.top_p": null})).unwrap();
        assert_eq!(changed, ["sampling.temperature", "vram_reserve_mib", "aliases", "sampling.top_p"]);
        assert_eq!(new["sampling"], json!({"temperature": 1.0}));
        assert_eq!(new["args"], json!(["--ctx", "8", "--vram-reserve-mib", "900"]));
        assert_eq!(new["user_args"], json!(["--vram-reserve-mib", "900"]));
        assert_eq!(new["args_written"], new["args"]);
        assert_eq!((&new["api_key"], &new["aliases"]), (&json!("k"), &json!(["a", "b"])));
        assert!(set(json!({"api_key": "x"})).is_err() && set(json!({"top": 1})).is_err() && set(json!({})).is_err());
        assert_eq!(set(json!({"sampling.top_k": 65})).unwrap_err(), "sampling.top_k: expected a whole number, at least 1 and at most 64, not 65");
        assert_eq!(set(json!({"mtp": 1})).unwrap_err(), "mtp: expected true or false, not 1");
        assert_eq!(set(json!({"sampling.top_p": 0.9})).unwrap().1, Vec::<String>::new());
    }

    #[test]
    fn the_file_is_written_as_python_writes_it() {
        assert_eq!(pretty(&json!({"a": [1, {"b": "é\n"}], "c": {}, "d": [], "e": 1.0})), "{\n \"a\": [\n  1,\n  {\n   \"b\": \"\\u00e9\\n\"\n  }\n ],\n \"c\": {},\n \"d\": [],\n \"e\": 1.0\n}");
    }

    #[test]
    fn shared_settings_are_checked_one_by_one() {
        assert_eq!(clean(&json!({"reasoning_effort": "off", "temperature": 1, "top_k": 5.0, "seed": null})).unwrap(), *json!({"reasoning_effort": "none", "temperature": 1.0, "top_k": 5}).as_object().unwrap());
        for bad in [json!({"top_p": 0}), json!({"top_k": 65}), json!({"max_tokens": true}), json!({"reasoning_effort": "xhigh"}), json!({"x": 1}), json!([])] {
            assert!(clean(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_persons_options_replace_the_written_ones() {
        let v = |x: Value| x.as_array().unwrap().clone();
        assert_eq!(merge_args(&v(json!(["a.gguf", "--x", "1", "--y"])), &v(json!(["--x", "2", "--z"]))), ["a.gguf", "--y", "--x", "2", "--z"]);
    }
}
