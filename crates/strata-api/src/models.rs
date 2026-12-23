// The names a request may ask for: the port of `model_names`, `model_for` and `check_model` (serve/server.py).
use crate::mini_re::Re;
use std::sync::OnceLock;

const PREFIXES: [&str; 7] = ["inkling-2-mini", "hy4-flash", "ling-3.2-air", "qwen3.8-flash-next", "qwen3.6-", "qwen3.5-", "ornith-1.5-"];

/// The run config's `aliases` (STRATA_API_ALIASES, a comma between two).
pub fn aliases() -> &'static [String] {
    static SET: OnceLock<Vec<String>> = OnceLock::new();
    SET.get_or_init(|| std::env::var("STRATA_API_ALIASES").unwrap_or_default().split(',').map(|a| a.trim().to_string()).filter(|a| !a.is_empty()).collect())
}

pub fn known(served: &str, name: &str) -> bool {
    name == served || aliases().iter().any(|a| a == name)
}

/// The name to answer with: the request's own when it is an alias, else the model's.
pub fn answer_name(served: &str, asked: Option<&str>) -> String {
    asked.filter(|a| aliases().iter().any(|x| x == a)).unwrap_or(served).to_string()
}

/// The message of the 404 for a request that names another Strata model than the one loaded. Other names ("gpt-4", "x") are served, unless `strict_model`
/// is on (STRATA_STRICT_MODEL=1).
pub fn mismatch(served: &str, asked: Option<&str>) -> Option<String> {
    static SIZE: OnceLock<Re> = OnceLock::new();
    static FAMILY: OnceLock<Re> = OnceLock::new();
    static STRICT: OnceLock<bool> = OnceLock::new();
    let asked = asked?.trim();
    let low = asked.to_lowercase();
    if asked.is_empty() || known(served, asked) {
        return None;
    }
    let family = FAMILY.get_or_init(|| Re::new(r"^(?:qwen3\.8-flash-next|qwen3\.6-35b-a3b|ornith-1\.5-35b-a3b|hy4-flash|inkling-2-mini|ling-3\.2-air)-", ""));
    let bare = |s: &str| s[family.search(s, 0).and_then(|m| m[0]).map_or(0, |(_, end)| end)..].to_string();
    let served_as: Vec<String> = std::iter::once(served).chain(aliases().iter().map(String::as_str)).map(str::to_lowercase).collect();
    if served_as.iter().any(|n| *n == low || bare(n) == bare(&low)) {
        return None;
    }
    if !*STRICT.get_or_init(|| std::env::var("STRATA_STRICT_MODEL").is_ok_and(|v| v == "1")) {
        let size = SIZE.get_or_init(|| Re::new(r"^(?:(?:ud-)?i?q\d_[0-9a-z_]+(?:-v\d+)?|sq-\d+|gyro-[a-z])$", ""));
        let other_strata = PREFIXES.iter().any(|p| low.starts_with(p)) || size.search(&low, 0).is_some();
        if !other_strata || served_as.iter().any(|n| n.starts_with(&format!("{low}-"))) {
            return None;
        }
    }
    let also = if aliases().is_empty() { String::new() } else { format!(" (aliases: {})", aliases().join(", ")) };
    Some(format!("The model '{asked}' is not loaded; currently serving '{served}'{also}"))
}
