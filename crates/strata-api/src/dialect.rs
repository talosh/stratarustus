// What differs between the model families this server knows: here, the thinking levels. One entry a family; `/v1/models` reports it, and every effort word a
// client may send is mapped to one of its levels.
use serde_json::{json, Value};
use std::sync::OnceLock;

/// The effort words, lowest first. A level is one of these.
const ORDER: [&str; 5] = ["off", "low", "medium", "high", "xhigh"];

#[derive(Debug, PartialEq)]
pub struct Dialect {
    pub name: &'static str,
    /// the levels the model has, lowest first; "off" where it can answer without thinking
    pub levels: &'static [&'static str],
    /// the level of a request that names none
    pub default: &'static str,
    /// the run config's `arch` values of this family
    archs: &'static [&'static str],
    /// this server has the family's prompt template and reads its replies. Without it the server does not start.
    ready: bool,
}

const ALL: [Dialect; 2] = [
    Dialect { name: "qwen4", levels: &["off", "low", "high", "xhigh"], default: "high", archs: &["qwen4exp_q4_lite"], ready: true },
    // The levels are the owner's (2026-12-25). `default` is a guess until the model's card is here; `archs` and `ready` wait for its engine and template.
    Dialect { name: "mistral", levels: &["low", "medium", "high"], default: "high", archs: &[], ready: false },
];

impl Dialect {
    pub fn named(name: &str) -> Option<&'static Dialect> {
        const { &ALL }.iter().find(|d| d.name == name)
    }

    /// The family that runs an `arch` of the run config, where this server can serve it.
    pub fn of_arch(arch: &str) -> Option<&'static Dialect> {
        const { &ALL }.iter().find(|d| d.ready && d.archs.contains(&arch))
    }

    /// The model's level for one of `ORDER`: the level itself, else the next one up, else the next one down.
    pub fn nearest(&self, word: &str) -> &'static str {
        let rank = |w: &str| ORDER.iter().position(|o| *o == w).expect("a word of ORDER");
        self.levels.iter().find(|l| rank(l) >= rank(word)).or(self.levels.last()).expect("a model has levels")
    }

    /// The least thinking the model can do: none, where it has that.
    pub fn lowest(&self) -> &'static str {
        self.levels[0]
    }

    /// The fields of the model's entry in `/v1/models` and of `/props`.
    pub fn describe(&self, entry: &mut Value) {
        entry["reasoning_efforts"] = json!(self.levels);
        entry["thinking_off"] = json!(self.lowest() == "off");
    }
}

/// The served model's family: STRATA_API_DIALECT, which `--config` sets from the config's `arch`; Qwen4 without it.
fn served() -> &'static Result<&'static Dialect, String> {
    static SERVED: OnceLock<Result<&'static Dialect, String>> = OnceLock::new();
    SERVED.get_or_init(|| choose(std::env::var("STRATA_API_DIALECT").ok().as_deref()))
}

fn choose(name: Option<&str>) -> Result<&'static Dialect, String> {
    let name = name.map(str::trim).filter(|n| !n.is_empty()).unwrap_or("qwen4");
    match Dialect::named(name) {
        None => Err(format!("STRATA_API_DIALECT={name}: this server knows {}", ALL.map(|d| d.name).join(" and "))),
        Some(d) if !d.ready => Err(format!("STRATA_API_DIALECT={name}: this server does not have the prompt template of {name} yet")),
        Some(d) => Ok(d),
    }
}

/// At the start: whether the family can be served.
pub fn check() -> Result<(), String> {
    served().as_ref().map(|_| ()).map_err(Clone::clone)
}

pub fn current() -> &'static Dialect {
    served().as_ref().expect("checked at the start")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_family_reports_its_own_levels() {
        let of = |name| {
            let mut entry = json!({"id": "m"});
            Dialect::named(name).unwrap().describe(&mut entry);
            entry
        };
        assert_eq!(of("qwen4"), json!({"id": "m", "reasoning_efforts": ["off", "low", "high", "xhigh"], "thinking_off": true}));
        assert_eq!(of("mistral"), json!({"id": "m", "reasoning_efforts": ["low", "medium", "high"], "thinking_off": false}));
        for d in &ALL {
            assert!(d.levels.contains(&d.default) && d.levels.is_sorted_by_key(|l| ORDER.iter().position(|o| o == l).unwrap()), "{}", d.name);
        }
    }

    #[test]
    fn a_family_without_a_template_is_not_served() {
        assert_eq!(choose(None).unwrap().name, "qwen4");
        assert_eq!(choose(Some("")).unwrap().name, "qwen4");
        assert!(choose(Some("mistral")).unwrap_err().contains("prompt template"));
        assert!(choose(Some("gpt")).is_err());
        assert_eq!(Dialect::of_arch("qwen4exp_q4_lite").unwrap().name, "qwen4");
        assert!(Dialect::of_arch("hy4").is_none());
    }
}
