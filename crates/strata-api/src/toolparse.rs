// The model-output parser: reasoning / answer / tool calls out of the text the engine writes.
//
// A literal port of `OutputParser` and the call-body functions of the Python server (serve/frontend.py of the production install:
// `param_end`, `call_end`, `function_end`, `opener_at`, `parse_tool_call`, `coerce_value`, `json_args`, `json_tool_call`, ...), kept
// in the same order and with the same names so a change there can be followed here. Its oracle is the Python parser itself:
// bench/serve/parser_oracle.py dumps what `OutputParser` makes of production's own parser corpus and of seeded mutations of it, and
// `strata-api --parse` must give the same answer text, reasoning text and calls for every one of them.
//
// Not ported (the output is the same without them): the streaming view of a call's arguments (`_scan`, `_close_scan`, and the
// compaction of the scanned body); a call is reported when it is complete.
//
// Offsets are byte offsets; every tag is ASCII, so they agree with Python's character offsets wherever the Python code compares them
// with the tags.
use crate::mini_re::{group, py_space, Re};

use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

pub const THINK_END: &str = "</think>";
pub const CALL_START: &str = "<tool_call>";
pub const CALL_END: &str = "</tool_call>";
const FUNCTION_CALLS_START: &str = "<function_calls>";
const FUNCTION_CALLS_END: &str = "</function_calls>";
const PARAM_START: &str = "<parameter=";
const PARAM_END: &str = "</parameter>";
const FUNC_START: &str = "<function=";
const FUNC_END: &str = "</function>";
const ARGS_START: &str = "<arguments>";
const RCALL_MAX: usize = 32768;
const CLOSE_LOOKAHEAD_CHARS: usize = 1500;
const PREFIX_LOOKBACK: usize = 256;
const FOLLOWERS: [&str; 3] = ["</<", "</invoke>", "<parameter name="];
const NOT_PARAMS: [&str; 3] = ["function", "think", "parameter"];

macro_rules! re {
    ($name:ident, $pat:expr) => {
        re!($name, $pat, "");
    };
    ($name:ident, $pat:expr, $flags:expr) => {
        fn $name() -> &'static Re {
            static R: OnceLock<Re> = OnceLock::new();
            R.get_or_init(|| Re::new($pat, $flags))
        }
    };
}

re!(loose_open, r"<\s*(?:function\s*[=:]\s*|=\s*)?([A-Za-z0-9_.\-]+)\s*>");
re!(loose_part, r"<\s*(?:function[ \t]*[=:]?\s*|=\s*)?[A-Za-z0-9_.\-]*\s*$");
re!(missing_func_open, r"function\s*=\s*([A-Za-z0-9_.\-]+)\s*>");
re!(prefix_spaced, r"(<function=\s*(?:tools|functions|default_api)[ \t]+)([^<>\s]+)\s*>");
re!(prefix_part, r"<function=\s*(?:tools|functions|default_api)[ \t]+[^<>\s]{0,80}\s*$");
re!(prefix_bare, r"(<tool_call>\s*)<function=\s*(tools|functions|default_api)\s*>(.*?)</function>", "S");
re!(prefix_bare_open, r"<tool_call>\s*<function=\s*(tools|functions|default_api)\s*>(?!.*</function>)", "S");
re!(misspelt_open, r"<tool-?call>(\s*)<function=(\s*[^<>\s]+\s*)>");
re!(misspelt_part, r"<tool-?call>\s*<function=[^<>]{0,80}$|<tool-?call>\s*(?:<(?:f(?:u(?:n(?:c(?:t(?:i(?:o(?:n)?)?)?)?)?)?)?)?)?$");
re!(invoke_open, r#"<invoke\s+name="([^"<>\n]+)"\s*>"#);
re!(invoke_part, r#"<(?:i(?:n(?:v(?:o(?:k(?:e(?:\s+(?:n(?:a(?:m(?:e(?:=(?:"[^"<>\n]*"?)?)?)?)?)?)?)?)?)?)?)?)?)?\s*$"#);
re!(invoke_param, r#"((?:<invoke\s+name="[^"<>\n]+"\s*>|</parameter>)\s*)<parameter\s+name="([^"<>\n]+)"\s*>"#);
re!(invoke_end, r#"(?:</parameter>|<invoke\s+name="[^"<>\n]+"\s*>)\s*</invoke>"#);
re!(quoted_open, r"<function=[^<>\s]+>\s*(?:<parameter=|</function>)");
re!(damaged_opener, r"<=[^<>\s]+>");
re!(damaged_opener_part, r"<=[^<>\s]*");
re!(stray_closer, r"</(?!parameter>|function>|tool_call>)[^<>\s=/]+>\s*");
re!(stray_closer_part, r"</(?!parameter>|function>|tool_call>)[^<>\s=/]*");
re!(stub, r"(?:</?[ \t]*\n|<[/=]?[^<>\s=/]+>[ \t]*\n)\s*");
re!(stub_part, r"</?[ \t]*|<[/=]?[^<>\s=/]*>?[ \t]*");
re!(colon_opener, r"<parameter=([^<>\s:=]+):[ \t]*([^\n<>]*)\n");
re!(bare_opener, r"<(?:/|=)?([^<>\s=/]+)>");
re!(named_opener, r#"<parameter\s+name\s*=\s*"?([^"<>\s]+)"?\s*>"#);
re!(opener_part, r"<[/=]?[^<>\s=/]*");
re!(json_fence, r"```[ \t]*(?:json)?[ \t]*\r?\n\s*", "I");
re!(call_after_wrapper, r"<tool_call>\s*<function=\s*[^<>\s]+\s*>");
re!(function_open_loose, r"<function=(\s*[^<>\s]+\s*)>");
re!(function_open_part, r"<function=\s*[^<>\s]*\s*");
re!(function_cut, r"<function=([^<>\s]+)[ \t]*\n");
re!(function_partial_name, r"function\s*=\s*([A-Za-z0-9_.\-]*)");
re!(call_head, r"\s*<function=([^<>\n]*)>");
re!(param_names_in_body, r"<parameter=\s*([^<>\s]+?)\s*>");
re!(int_text, r"[+-]?[0-9]+");
re!(number_text, r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?");

// ------------------------------------------------------------------------------------------------ Python string helpers

fn lstrip(s: &str) -> &str {
    s.trim_start_matches(py_space)
}
fn rstrip(s: &str) -> &str {
    s.trim_end_matches(py_space)
}
fn strip(s: &str) -> &str {
    s.trim_matches(py_space)
}
/// `s.find(pat, start)`
fn find_at(s: &str, pat: &str, start: usize) -> Option<usize> {
    if start > s.len() {
        return None;
    }
    s[start..].find(pat).map(|i| i + start)
}
/// `s.startswith(pat, at)`
fn starts_at(s: &str, pat: &str, at: usize) -> bool {
    at <= s.len() && s[at..].starts_with(pat)
}
/// `s.count(pat, 0, end)`
fn count_to(s: &str, pat: &str, end: usize) -> usize {
    let mut n = 0;
    let mut i = 0;
    while let Some(k) = find_at(&s[..end], pat, i) {
        n += 1;
        i = k + pat.len();
    }
    n
}
fn char_before(s: &str, i: usize) -> Option<char> {
    s[..i].chars().next_back()
}
fn floor_boundary(s: &str, mut i: usize) -> usize {
    i = i.min(s.len());
    while !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}
fn any_starts(tags: &[&str], text: &str) -> bool {
    tags.iter().any(|t| t.starts_with(text))
}
fn is_partial(tag: &str, text: &str) -> bool {
    tag.starts_with(text)
}

// ------------------------------------------------------------------------------------------------ types

#[derive(Debug, Clone)]
pub struct Call {
    pub name: String,
    pub arguments: Map<String, Value>,
    /// the id announced with `Ev::ToolStart` (empty until the parser gives one)
    pub id: String,
}

#[derive(Debug, Clone)]
pub enum Ev {
    Content(String),
    Reasoning(String),
    /// stream_tools: the model has started writing a call (its name is known)
    ToolStart { id: String, name: String },
    /// stream_tools: a piece of the call's JSON arguments
    ToolArgs { id: String, text: String },
    Call(Call),
}

static CALL_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// `call_` + 24 hex digits, as the Python server's ids look (unique per process and time; not a secret)
pub fn new_call_id() -> String {
    let n = CALL_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0) as u64;
    let mut x = t ^ n.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 29;
    format!("call_{:016x}{:08x}", x, (n as u32) ^ ((t >> 20) as u32))
}

/// `json.dumps(value, ensure_ascii=False)`: the separators are `", "` and `": "`.
pub fn py_dumps(v: &Value) -> String {
    let mut out = String::new();
    py_dump(v, &mut out);
    out
}

fn py_dump(v: &Value, out: &mut String) {
    match v {
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                py_dump(x, out);
            }
            out.push(']');
        }
        Value::Object(m) => {
            out.push('{');
            for (i, (k, x)) in m.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&serde_json::to_string(k).unwrap());
                out.push_str(": ");
                py_dump(x, out);
            }
            out.push('}');
        }
        other => out.push_str(&other.to_string()),
    }
}

fn dump_str(s: &str) -> String {
    serde_json::to_string(s).unwrap()
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Ss {
    Name,
    Between,
    Str,
    Raw,
    FunctionDone,
    Done,
}

/// The streaming view of the call body being read (`self.s*` of the Python parser).
struct Scan {
    sp: usize,
    ss: Ss,
    call: Option<(String, String)>,
    first: bool,
    val_started: bool,
    declared: Vec<(String, Option<Declared>)>,
    held: Vec<(String, Value)>,
    set: HashSet<String>,
    names: Option<Names>,
    closer: Option<String>,
    pname: Option<String>,
    raw_pname: Option<String>,
    vstart: usize,
}

impl Scan {
    fn new() -> Scan {
        Scan { sp: 0, ss: Ss::Name, call: None, first: true, val_started: false, declared: Vec::new(), held: Vec::new(), set: HashSet::new(), names: None, closer: None, pname: None, raw_pname: None, vstart: 0 }
    }
    fn declared_of(&self, name: &str) -> Option<&Declared> {
        self.declared.iter().find(|(k, _)| k == name).and_then(|(_, d)| d.as_ref())
    }
    fn declared_names(&self) -> Names {
        self.declared.iter().map(|(k, _)| k.clone()).collect()
    }
    fn hold(&mut self, k: &str, v: Value) {
        self.held.retain(|(n, _)| n != k);
        self.held.push((k.to_string(), v));
    }
}

type Names = HashSet<String>;

/// A parameter's declared JSON type: one name or a union of them (`declared_type`).
#[derive(Debug, Clone, PartialEq)]
pub enum Declared {
    One(String),
    Many(Vec<String>),
}

impl Declared {
    fn declares(&self, kind: &str) -> bool {
        match self {
            Declared::One(k) => k == kind,
            Declared::Many(v) => v.iter().any(|k| k == kind),
        }
    }
    fn is_string_only(&self) -> bool {
        match self {
            Declared::One(k) => k == "string",
            Declared::Many(v) => v.len() == 1 && v[0] == "string",
        }
    }
}

fn declares(d: Option<&Declared>, kind: &str) -> bool {
    d.is_some_and(|d| d.declares(kind))
}

pub fn declared_type(prop: Option<&Value>, depth: usize) -> Option<Declared> {
    let prop = prop?.as_object()?;
    if depth > 8 {
        return None;
    }
    if let Some(t) = prop.get("type") {
        return match t {
            Value::String(s) => Some(Declared::One(s.clone())),
            Value::Array(a) => Some(Declared::Many(a.iter().filter_map(|x| x.as_str().map(String::from)).collect())),
            _ => None,
        };
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(branches) = prop.get(key).and_then(Value::as_array).filter(|b| !b.is_empty()) {
            let mut out: Vec<String> = Vec::new();
            for b in branches {
                match declared_type(Some(b), depth + 1)? {
                    Declared::One(x) => {
                        if !out.contains(&x) {
                            out.push(x)
                        }
                    }
                    Declared::Many(xs) => {
                        for x in xs {
                            if !out.contains(&x) {
                                out.push(x)
                            }
                        }
                    }
                }
            }
            return Some(if out.len() == 1 { Declared::One(out.pop().unwrap()) } else { Declared::Many(out) });
        }
    }
    None
}

pub enum Coerced {
    Skip,
    Val(Value),
}

fn json_kind(v: &Value) -> &'static str {
    match v {
        Value::Bool(_) => "boolean",
        Value::Number(n) if n.is_i64() || n.is_u64() => "integer",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
        Value::Null => "null",
    }
}

fn allowed(v: &Value, d: Option<&Declared>) -> bool {
    let k = json_kind(v);
    declares(d, k) || (k == "integer" && declares(d, "number"))
}

fn loads(text: &str) -> Option<Value> {
    serde_json::from_str::<Value>(text).ok()
}

pub fn coerce_value(value: &str, declared: Option<&Declared>, notes: &mut Vec<String>) -> Coerced {
    if declared.is_some_and(Declared::is_string_only) {
        return Coerced::Val(Value::String(value.into()));
    }
    let boolean = match declared {
        Some(Declared::One(k)) => k == "boolean",
        Some(Declared::Many(v)) => v.iter().any(|k| k == "boolean") && !v.iter().any(|k| k == "string"),
        None => false,
    };
    let s = strip(value);
    if boolean {
        let low = s.to_lowercase();
        if low == "true" || low == "false" {
            return Coerced::Val(Value::Bool(low == "true"));
        }
    }
    if declared.is_some() && !declares(declared, "string") && (s.is_empty() || matches!(s.to_lowercase().as_str(), "null" | "none")) {
        return if declares(declared, "null") { Coerced::Val(Value::Null) } else { Coerced::Skip };
    }
    let v = match loads(value) {
        Some(v) => v,
        None => {
            if !declares(declared, "string") {
                if declares(declared, "integer") && int_text().fullmatch(s).is_some() {
                    if let Ok(n) = s.trim_start_matches('+').parse::<i64>() {
                        return Coerced::Val(Value::from(n));
                    }
                }
                if declares(declared, "number") && number_text().fullmatch(s).is_some() {
                    if let Ok(n) = s.parse::<f64>() {
                        if n.is_finite() {
                            return Coerced::Val(serde_json::Number::from_f64(n).map_or(Value::Null, Value::Number));
                        }
                    }
                }
            }
            let l = lstrip(value);
            if !(l.starts_with('[') || l.starts_with('{') || l.starts_with('`')) || declares(declared, "string") {
                return Coerced::Val(Value::String(value.into()));
            }
            return match crate::normalize::lenient_json(value) {
                Some(v) => {
                    notes.push(format!("a damaged JSON {} argument was read as written", if v.is_array() { "array" } else { "object" }));
                    Coerced::Val(v)
                }
                None => Coerced::Val(Value::String(value.into())),
            };
        }
    };
    if declares(declared, "string") && !allowed(&v, declared) {
        return Coerced::Val(Value::String(value.into()));
    }
    if let Value::String(text) = &v {
        if (declares(declared, "array") || declares(declared, "object")) && {
            let l = lstrip(text);
            l.starts_with('[') || l.starts_with('{')
        } {
            return match loads(text) {
                Some(inner) => Coerced::Val(inner),
                None => coerce_value(text, declared, notes),
            };
        }
    }
    Coerced::Val(v)
}

// ------------------------------------------------------------------------------------------------ call-body helpers

#[derive(PartialEq, Clone, Copy)]
enum Verdict {
    End,
    Continue,
    Hold,
}

re!(close_seq, r"(?:</function>)?\s*</tool_call>");

fn close_verdict(after: &str, final_: bool) -> Verdict {
    let m = close_seq().match_at(after, 0).map(|c| c[0].unwrap().1);
    match m {
        None => {
            let tail = if let Some(t) = after.strip_prefix(FUNC_END) { lstrip(t) } else { after };
            if !final_ && CALL_END.starts_with(tail) {
                return Verdict::Hold;
            }
            if !after.starts_with(FUNC_END) || tail.starts_with(CALL_START) || tail.starts_with(FUNC_START) {
                return Verdict::End;
            }
            if !final_ && (CALL_START.starts_with(tail) || FUNC_START.starts_with(tail)) {
                return Verdict::Hold;
            }
            if tail.contains(PARAM_END) || tail.contains(FUNC_END) || tail.contains(CALL_END) {
                return Verdict::Continue;
            }
            if final_ || tail.chars().count() > CLOSE_LOOKAHEAD_CHARS {
                return Verdict::End;
            }
            Verdict::Hold
        }
        Some(end) => {
            let rest = lstrip(&after[end..]);
            if rest.is_empty() {
                return if final_ { Verdict::End } else { Verdict::Hold };
            }
            if rest.starts_with(CALL_START) {
                return Verdict::End;
            }
            if !final_ && CALL_START.starts_with(rest) {
                return Verdict::Hold;
            }
            if rest.contains(CALL_START) {
                return Verdict::End;
            }
            if rest.contains(PARAM_END) || rest.contains(CALL_END) || rest.contains(FUNC_END) {
                return Verdict::Continue;
            }
            if final_ || rest.chars().count() > CLOSE_LOOKAHEAD_CHARS {
                return Verdict::End;
            }
            Verdict::Hold
        }
    }
}

/// The result of `_follower_form` / `_stub_follows`: Python's True / None / False.
#[derive(PartialEq, Clone, Copy)]
enum Tri {
    Yes,
    Maybe,
    No,
}

fn follower_form(after: &str) -> Tri {
    if damaged_opener().match_at(after, 0).is_some() {
        return Tri::Yes;
    }
    if damaged_opener_part().fullmatch(after).is_some() {
        return Tri::Maybe;
    }
    if let Some(m) = stray_closer().match_at(after, 0) {
        let rest = &after[m[0].unwrap().1..];
        if rest.starts_with(CALL_END) {
            return Tri::Yes;
        }
        return if rest.is_empty() || CALL_END.starts_with(rest) { Tri::Maybe } else { Tri::No };
    }
    if stray_closer_part().fullmatch(after).is_some() {
        Tri::Maybe
    } else {
        Tri::No
    }
}

fn stub_next() -> &'static [&'static str] {
    &[PARAM_END, "<parameter=", "</function>", "</tool_call>", "</<", "</invoke>", "<parameter name="]
}

fn stub_follows(after: &str) -> Tri {
    if after.starts_with(PARAM_END) {
        return Tri::Yes;
    }
    if let Some(m) = stub().match_at(after, 0) {
        let rest = &after[m[0].unwrap().1..];
        if stub_next().iter().any(|t| rest.starts_with(t)) {
            return Tri::Yes;
        }
        return if rest.is_empty() || stub_next().iter().any(|t| t.starts_with(rest)) { Tri::Maybe } else { Tri::No };
    }
    if stub_part().fullmatch(after).is_some() {
        Tri::Maybe
    } else {
        Tri::No
    }
}

pub fn param_name(opener: &str, declared: Option<&Names>) -> Option<String> {
    let l = lstrip(opener);
    let end = l.find(|c: char| py_space(c) || c == '<' || c == '>').unwrap_or(l.len());
    let name = &l[..end];
    if declared.is_some_and(|d| d.contains(name)) {
        return Some(name.into());
    }
    if name.is_empty() || NOT_PARAMS.contains(&name) || matches!(name.to_lowercase().as_str(), "null" | "none") {
        return None;
    }
    Some(name.into())
}

fn nested_close(text: &str, at: usize) -> bool {
    let head = &text[..at];
    let opens: Vec<usize> = head.match_indices(PARAM_START).map(|(i, _)| i).collect();
    if opens.len() <= count_to(text, PARAM_END, at) {
        return false;
    }
    !text[*opens.last().unwrap()..at].contains('\n')
}

fn close_len(text: &str, at: usize, closer: Option<&str>) -> usize {
    if starts_at(text, PARAM_END, at) {
        return PARAM_END.len();
    }
    if let Some(c) = closer {
        if starts_at(text, c, at) {
            return c.len();
        }
    }
    0
}

/// Where a parameter value in `text` ends: -1 none yet, -2 a candidate whose follower has not arrived.
pub fn param_end(text: &str, final_: bool, name: Option<&str>, hold: bool, allow_reopen: bool, names: Option<&Names>, closer: Option<&str>) -> i64 {
    let nxt = |start: usize| -> Option<usize> {
        let a = find_at(text, PARAM_END, start);
        let b = closer.and_then(|c| find_at(text, c, start));
        match (a, b) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    };
    let mut at = nxt(0);
    while let Some(pos) = at {
        if quoted_open().find_all(&text[..pos], 0).len() <= count_to(text, FUNC_END, pos) {
            if hold && starts_at(text, PARAM_END, pos) && nested_close(text, pos) {
                let skip_to = pos + PARAM_END.len();
                let nafter = lstrip(&text[skip_to..]);
                if nafter.starts_with(FUNC_END) || nafter.starts_with(CALL_END) {
                    match close_verdict(nafter, final_) {
                        Verdict::End => return skip_to as i64,
                        Verdict::Hold => return -2,
                        Verdict::Continue => {}
                    }
                } else if nafter.starts_with(PARAM_START) {
                    match nafter.find('>') {
                        None => return if final_ { skip_to as i64 } else { -2 },
                        Some(gt) => {
                            let ok = names.map_or(true, |n| n.is_empty())
                                || param_name(&nafter[PARAM_START.len()..gt], None).is_some_and(|p| names.unwrap().contains(&p));
                            if ok {
                                return skip_to as i64;
                            }
                        }
                    }
                } else if !final_ && (nafter.is_empty() || FUNC_END.starts_with(nafter) || CALL_END.starts_with(nafter) || PARAM_START.starts_with(nafter)) {
                    return -2;
                }
                at = nxt(pos + 1);
                continue;
            }
            let after = lstrip(&text[pos + close_len(text, pos, closer)..]);
            if after.starts_with(PARAM_START) {
                match after.find('>') {
                    None => return if final_ { pos as i64 } else { -2 },
                    Some(gt) => {
                        if !allow_reopen || name.is_none() || strip(&after[PARAM_START.len()..gt]) != name.unwrap() {
                            return pos as i64;
                        }
                    }
                }
            } else if after.starts_with(FUNC_END) || after.starts_with(CALL_END) {
                let verdict = if hold { close_verdict(after, final_) } else { Verdict::End };
                match verdict {
                    Verdict::End => return pos as i64,
                    Verdict::Hold => return -2,
                    Verdict::Continue => {}
                }
            } else if FOLLOWERS.iter().any(|f| after.starts_with(f)) || follower_form(after) == Tri::Yes {
                return pos as i64;
            } else if names.is_some_and(|n| !n.is_empty()) && !matches!(opener_at(after, names, final_), Opener::None | Opener::Pending) {
                return pos as i64;
            } else if names.is_some() && stub_follows(after) == Tri::Yes {
                return pos as i64;
            } else if after.is_empty()
                || PARAM_START.starts_with(after)
                || FUNC_END.starts_with(after)
                || CALL_END.starts_with(after)
                || FOLLOWERS.iter().any(|t| t.starts_with(after))
                || follower_form(after) == Tri::Maybe
                || (names.is_some_and(|n| !n.is_empty()) && matches!(opener_at(after, names, final_), Opener::Pending))
                || (names.is_some() && stub_follows(after) == Tri::Maybe)
            {
                return if final_ { pos as i64 } else { -2 };
            }
        }
        at = nxt(pos + 1);
    }
    -1
}

pub enum Opener {
    None,
    Pending,
    /// (name or None = read and dropped, length, the colon form's inline value)
    Found(Option<String>, usize, Option<String>),
}

pub fn opener_at(s: &str, names: Option<&Names>, final_: bool) -> Opener {
    let truthy = names.is_some_and(|n| !n.is_empty());
    if s.starts_with(PARAM_START) {
        let line = s.split('\n').next().unwrap();
        if let Some(gt) = line.find('>') {
            return Opener::Found(param_name(&s[PARAM_START.len()..gt], names), gt + 1, None);
        }
        if let Some(m) = colon_opener().match_at(s, 0) {
            let mut value = strip(group(s, &m, 2)).to_string();
            if value.starts_with('"') {
                value.remove(0);
                if value.ends_with('"') {
                    value.pop();
                }
            }
            let end = m[0].unwrap().1;
            // tail = re.match(r"\s*" + re.escape(PARAM_END), s[m.end():])
            let rest = &s[end..];
            let tail = lstrip(rest).starts_with(PARAM_END).then(|| rest.len() - lstrip(rest).len() + PARAM_END.len());
            if tail.is_none() && !final_ && PARAM_END.starts_with(lstrip(rest)) {
                return Opener::Pending;
            }
            return Opener::Found(param_name(group(s, &m, 1), names), end + tail.unwrap_or(0), Some(value));
        }
        if !s.contains('\n') {
            if !s.contains('>') && !final_ {
                return Opener::Pending;
            }
            return match s.find('>') {
                Some(gt) => Opener::Found(param_name(&s[PARAM_START.len()..gt], names), gt + 1, None),
                None => Opener::None,
            };
        }
        return Opener::Found(None, line.len(), None);
    }
    if truthy {
        let names = names.unwrap();
        if let Some(m) = named_opener().match_at(s, 0) {
            let n = group(s, &m, 1);
            return if names.contains(n) { Opener::Found(Some(n.into()), m[0].unwrap().1, None) } else { Opener::None };
        }
        if !final_
            && names.iter().any(|n| format!("<parameter name=\"{n}\">").starts_with(s) || format!("<parameter name={n}>").starts_with(s))
        {
            return Opener::Pending;
        }
        if let Some(m) = bare_opener().match_at(s, 0) {
            let n = group(s, &m, 1);
            return if names.contains(n) { Opener::Found(Some(n.into()), m[0].unwrap().1, None) } else { Opener::None };
        }
        if !final_ && opener_part().fullmatch(s).is_some() && names.iter().any(|n| n.starts_with(s.trim_start_matches(['<', '/', '=']))) {
            return Opener::Pending;
        }
    }
    Opener::None
}

/// Where a tool call's body ends (`call_end`): the `</tool_call>` after the call's own `</function>`. -1: not complete yet.
pub fn call_end(text: &str, final_: bool, hold: bool, names: Option<&Names>) -> i64 {
    let mut seen: Names = HashSet::new();
    let s = lstrip(text);
    let mut pos = text.len() - s.len();
    if !s.starts_with(FUNC_START) {
        return if !FUNC_START.starts_with(s) { text.find(CALL_END).map_or(-1, |i| i as i64) } else { -1 };
    }
    let Some(gt) = find_at(text, ">", pos) else { return -1 };
    pos = gt + 1;
    loop {
        let rest = &text[pos..];
        let s = lstrip(rest);
        pos += rest.len() - s.len();
        let got = if names.is_some_and(|n| !n.is_empty()) && !s.starts_with(FUNC_END) {
            let avail: Names = names.unwrap().difference(&seen).cloned().collect();
            Some(opener_at(s, Some(&avail), final_))
        } else {
            None
        };
        match got {
            Some(Opener::Pending) => return -1,
            Some(Opener::Found(name, len, Some(_inline))) => {
                if let Some(n) = name {
                    seen.insert(n);
                } else {
                    seen.insert(String::new());
                }
                pos += len;
            }
            Some(Opener::None) | None if s.starts_with(PARAM_START) => {
                let Some(gt) = find_at(text, ">", pos) else { return -1 };
                let pname = param_name(text[pos..gt].split_once('=').unwrap().1, names);
                let avail: Option<Names> = names.map(|n| {
                    let mut a: Names = n.difference(&seen).cloned().collect();
                    if let Some(p) = &pname {
                        a.remove(p);
                    }
                    a
                });
                let end = param_end(&text[gt + 1..], final_, pname.as_deref(), hold, true, avail.as_ref().filter(|_| names.is_some_and(|n| !n.is_empty())), None);
                if end < 0 {
                    return -1;
                }
                seen.insert(pname.unwrap_or_default());
                pos = gt + 1 + end as usize + close_len(&text[gt + 1..], end as usize, None);
            }
            Some(Opener::Found(name, length, None)) => {
                let closer = name.as_ref().filter(|n| s.starts_with(&format!("<{n}>"))).map(|n| format!("</{n}>"));
                let mut avail: Names = names.unwrap().difference(&seen).cloned().collect();
                if let Some(n) = &name {
                    avail.remove(n);
                }
                let end = param_end(&text[pos + length..], final_, name.as_deref(), hold, true, Some(&avail), closer.as_deref());
                if end < 0 {
                    return -1;
                }
                seen.insert(name.unwrap_or_default());
                pos = pos + length + end as usize + close_len(&text[pos + length..], end as usize, closer.as_deref());
            }
            _ => {
                if s.starts_with(FUNC_END) {
                    let rest = &text[pos + FUNC_END.len()..];
                    let s = lstrip(rest);
                    if s.starts_with(CALL_END) {
                        return (pos + FUNC_END.len() + rest.len() - s.len()) as i64;
                    }
                    return if CALL_END.starts_with(s) { -1 } else { find_at(text, CALL_END, pos).map_or(-1, |i| i as i64) };
                } else if s.is_empty() || PARAM_START.starts_with(s) || FUNC_END.starts_with(s) {
                    return -1;
                } else {
                    return find_at(text, CALL_END, pos).map_or(-1, |i| i as i64);
                }
            }
        }
    }
}

pub fn function_end(text: &str) -> i64 {
    let s = lstrip(text);
    let mut pos = text.len() - s.len();
    if !s.starts_with(FUNC_START) {
        return -1;
    }
    let Some(gt) = find_at(text, ">", pos) else { return -1 };
    pos = gt + 1;
    loop {
        let rest = &text[pos..];
        let s = lstrip(rest);
        pos += rest.len() - s.len();
        if s.starts_with(PARAM_START) {
            let Some(gt) = find_at(text, ">", pos) else { return -1 };
            let pname = param_name(text[pos..gt].split_once('=').unwrap().1, None);
            let end = param_end(&text[gt + 1..], false, pname.as_deref(), false, true, None, None);
            if end < 0 {
                return -1;
            }
            pos = gt + 1 + end as usize + PARAM_END.len();
        } else if s.starts_with(FUNC_END) {
            return (pos + FUNC_END.len()) as i64;
        } else {
            return -1;
        }
    }
}

fn props_of(schema: Option<&Value>) -> Map<String, Value> {
    schema
        .and_then(|s| s.get("parameters"))
        .and_then(|p| p.get("properties"))
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default()
}

fn names_of(props: &Map<String, Value>) -> Names {
    props.keys().cloned().collect()
}

/// `json_args`: `s` starts with `<arguments>` + a JSON object, closed by `</arguments>`, the stray `</parameter>`, or nothing.
fn json_args(s: &str, props: &Map<String, Value>, notes: &mut Vec<String>) -> Option<(Map<String, Value>, usize)> {
    let t = &s[ARGS_START.len()..];
    let body = lstrip(t);
    let mut it = serde_json::Deserializer::from_str(body).into_iter::<Value>();
    let obj = it.next()?.ok()?;
    let end = it.byte_offset();
    let Value::Object(obj) = obj else { return None };
    let after = &body[end..];
    let ws = after.len() - lstrip(after).len();
    let tail_len = {
        let r = &after[ws..];
        if r.starts_with("</arguments>") {
            ws + "</arguments>".len()
        } else if r.starts_with(PARAM_END) {
            ws + PARAM_END.len()
        } else {
            ws
        }
    };
    let mut args = Map::new();
    for (k, v) in obj {
        let declared = declared_type(props.get(&k), 0);
        let mut v = v;
        if let Value::String(text) = &v {
            if declared.is_some() && !declares(declared.as_ref(), "string") {
                match coerce_value(text, declared.as_ref(), notes) {
                    Coerced::Skip => continue,
                    Coerced::Val(x) => v = x,
                }
            }
        }
        args.insert(k, v);
    }
    Some((args, ARGS_START.len() + (t.len() - body.len()) + end + tail_len))
}

fn unwrap_arguments(args: &Map<String, Value>, props: &Map<String, Value>) -> bool {
    args.len() == 1 && args.get("arguments").is_some_and(Value::is_object) && !props.contains_key("arguments")
}

fn invoke_to_template(raw: &str) -> String {
    let body = lstrip(raw);
    let m = invoke_open().match_at(body, 0).expect("an <invoke> opener");
    let sub = |text: &str| -> String {
        let re = invoke_param();
        let mut out = String::new();
        let mut last = 0;
        for c in re.find_all(text, 0) {
            let (a, b) = c[0].unwrap();
            out.push_str(&text[last..a]);
            out.push_str(group(text, &c, 1));
            out.push_str(PARAM_START);
            out.push_str(group(text, &c, 2));
            out.push('>');
            last = b;
        }
        out.push_str(&text[last..]);
        out
    };
    let body2 = sub(&sub(body));
    // the first substitution may have changed offsets: the opener is re-read from the rewritten body
    let m2 = invoke_open().match_at(&body2, 0).unwrap_or(m);
    let body3 = format!("{FUNC_START}{}>{}", group(&body2, &m2, 1), &body2[m2[0].unwrap().1..]);
    match body3.strip_suffix("</invoke>") {
        Some(b) => format!("{b}{FUNC_END}"),
        None => body3,
    }
}

fn json_tool_call(body: &str, schemas: &HashMap<String, Value>) -> Option<Call> {
    let mut body = strip(body).to_string();
    if let Some(m) = json_fence().match_at(&body, 0) {
        let rest = rstrip(&body[m[0].unwrap().1..]).to_string();
        body = rest.strip_suffix("```").unwrap_or(&rest).to_string();
    }
    let obj = loads(&body)?;
    let obj = obj.as_object()?;
    let name = obj.get("name")?.as_str()?;
    if !schemas.contains_key(name) {
        return None;
    }
    let mut args = obj.get("arguments").or_else(|| obj.get("parameters")).cloned().unwrap_or_else(|| Value::Object(Map::new()));
    if let Value::String(t) = &args {
        args = loads(t)?;
    }
    if args.is_null() {
        args = Value::Object(Map::new());
    }
    match args {
        Value::Object(arguments) => Some(Call { name: name.into(), arguments, id: String::new() }),
        _ => None,
    }
}

/// `parse_tool_call`: `<function=NAME>\n<parameter=P>\nVALUE\n</parameter>...</function>` -> the call; Err for a malformed one.
pub fn parse_tool_call(body: &str, schema: Option<&Value>, notes: &mut Vec<String>, recover: bool) -> Result<Call, String> {
    let body = strip(body);
    if !body.starts_with(FUNC_START) || !body.contains('>') {
        return Err(format!("malformed tool call: {}", body.chars().take(80).collect::<String>()));
    }
    let gt0 = body.find('>').unwrap();
    let name = strip(&body[FUNC_START.len()..gt0]).to_string();
    let mut rest: String = body[gt0 + 1..].to_string();
    let props = props_of(schema);
    let prop_names = names_of(&props);
    let mut args: Map<String, Value> = Map::new();
    if recover && lstrip(&rest).starts_with(ARGS_START) {
        let r = lstrip(&rest).to_string();
        let Some((got, len)) = json_args(&r, &props, notes) else {
            return Err(format!("malformed tool call: {}", body.chars().take(80).collect::<String>()));
        };
        for (k, v) in got {
            args.insert(k, v);
        }
        rest = r[len..].to_string();
    } else if recover && lstrip(&rest).starts_with('{') {
        let r = lstrip(&rest).to_string();
        if let Some((got, len)) = json_args(&format!("{ARGS_START}{r}"), &props, notes) {
            let tail = &r[len - ARGS_START.len()..];
            let t = lstrip(tail);
            let t = t.strip_prefix(FUNC_END).unwrap_or(t);
            if lstrip(t).is_empty() {
                for (k, v) in got {
                    args.insert(k, v);
                }
                rest = String::new();
            }
        }
    }
    let (mut openers, mut dropped) = (0usize, 0usize);
    loop {
        let unset: Option<Names> = recover.then(|| prop_names.iter().filter(|n| !args.contains_key(*n)).cloned().collect());
        let s = lstrip(&rest).to_string();
        let mut got = if recover && !s.starts_with(PARAM_START) { opener_at_opt(&s, unset.as_ref(), true) } else { None };
        let mut s = s;
        if got.is_none() {
            if !rest.contains("<parameter=") {
                break;
            }
            rest = rest[rest.find("<parameter=").unwrap()..].to_string();
            if recover {
                got = opener_at_opt(&rest, unset.as_ref(), true);
            }
            if got.is_none() {
                // the old reading (a `<parameter=` with no `>` raises)
                let Some(gt) = rest.find('>') else {
                    return Err("substring not found".into());
                };
                got = Some((param_name(&rest[PARAM_START.len()..gt], Some(&prop_names)), gt + 1, None));
            }
            s = rest.clone();
        }
        let (pname, length, inline) = got.unwrap();
        openers += 1;
        if pname.is_none() {
            dropped += 1;
        }
        let closer = if recover { pname.as_ref().filter(|p| s.starts_with(&format!("<{p}>"))).map(|p| format!("</{p}>")) } else { None };
        rest = s[length..].to_string();
        let declared = pname.as_ref().and_then(|p| declared_type(props.get(p), 0));
        let value: String;
        if let Some(inl) = inline {
            value = inl;
        } else {
            let others: Option<Names> = recover.then(|| prop_names.iter().filter(|n| !args.contains_key(*n) && Some(*n) != pname.as_ref()).cloned().collect());
            let reopen = declared.is_none() || declares(declared.as_ref(), "string");
            let end = param_end(&rest, true, pname.as_deref(), true, reopen, others.as_ref(), closer.as_deref());
            let mut v = if end >= 0 { rest[..end as usize].to_string() } else { rest.clone() };
            rest = if end >= 0 { rest[end as usize + close_len(&rest, end as usize, closer.as_deref())..].to_string() } else { String::new() };
            if v.starts_with('\n') {
                v.remove(0);
            }
            if v.ends_with('\n') {
                v.pop();
            }
            value = v;
        }
        if let Some(p) = &pname {
            match coerce_value(&value, declared.as_ref(), notes) {
                Coerced::Skip => {}
                Coerced::Val(v) => {
                    // Python: `args[pname] = v` keeps the first position of an existing key (so does IndexMap::insert)
                    args.insert(p.clone(), v);
                }
            }
        }
    }
    if recover && openers > 0 && dropped == openers && args.is_empty() {
        return Err(format!("malformed tool call: no readable parameter: {}", body.chars().take(80).collect::<String>()));
    }
    if recover && unwrap_arguments(&args, &props) {
        if let Some(Value::Object(inner)) = args.get("arguments").cloned() {
            args = inner;
        }
    }
    Ok(Call { name, arguments: args, id: String::new() })
}

fn opener_at_opt(s: &str, names: Option<&Names>, final_: bool) -> Option<(Option<String>, usize, Option<String>)> {
    match opener_at(s, names, final_) {
        Opener::Found(n, l, i) => Some((n, l, i)),
        Opener::None => None,
        // `got == "pending"` is truthy in Python: it is used as the tuple's unpacking would fail; with final=True it is never returned
        Opener::Pending => None,
    }
}

// ------------------------------------------------------------------------------------------------ the parser

#[derive(Clone, Copy, PartialEq, Debug)]
enum State {
    Reasoning,
    Content,
    RCall,
    Call,
    Json,
    Invoke,
}

pub struct Parser {
    /// NemoChonk's replies have a format of their own (nemo.rs)
    nemo: Option<Box<crate::nemo::Reply>>,
    state: State,
    buf: String,
    lead: bool,
    schemas: HashMap<String, Value>,
    aliases: HashMap<String, String>,
    deferred: bool,
    declared_only: bool,
    recover: bool,
    pub unread: usize,
    /// the names (first few) of those that named a tool the request did not declare
    pub unread_names: Vec<String>,
    pub notes: Vec<String>,
    pending: Vec<(String, Option<Call>)>,
    after_think: bool,
    fence: String,
    line: String,
    ticks: usize,
    prev_blank: bool,
    indented: bool,
    bare: bool,
    rbare: bool,
    batch: bool,
    final_: bool,
    held: String,
    json_lead: String,
    call_end_checked: usize,
    function_end_checked: usize,
    stream_tools: bool,
    scan: Scan,
}

fn tool_name(t: &Value) -> Option<String> {
    t.get("name").and_then(Value::as_str).map(String::from)
}

impl Parser {
    /// `tools`: flat tool dicts (`name`, `parameters`), as the Python server hands them to `OutputParser`.
    pub fn new(thinking: bool, tools: &[Value], recover: bool, declared_only: bool, deferred: bool) -> Parser {
        let mut schemas: HashMap<String, Value> = HashMap::new();
        for t in tools {
            if let Some(n) = tool_name(t) {
                schemas.insert(n, t.clone());
            }
        }
        let mut aliases: HashMap<String, HashSet<String>> = HashMap::new();
        let mut add = |alias: String, name: &str| {
            aliases.entry(alias).or_default().insert(name.to_string());
        };
        let names: Vec<String> = schemas.keys().cloned().collect();
        for name in &names {
            if name.contains('.') {
                let (namespace, member) = name.rsplit_once('.').unwrap();
                for alias in [format!("{namespace}__{member}"), format!("{namespace}={member}"), format!("{namespace}_{member}"), member.to_string()] {
                    add(alias, name);
                }
            }
        }
        for name in &names {
            if name.contains("__") {
                add(name.replace("__", "_"), name);
                let last = name.rsplit_once("__").unwrap().1;
                if !last.is_empty() {
                    add(last.to_string(), name);
                }
            }
        }
        for name in &names {
            if !name.is_empty() {
                for prefix in ["tools.", "functions.", "default_api."] {
                    add(format!("{prefix}{name}"), name);
                }
            }
        }
        for name in &names {
            if name.is_empty() || name.contains('.') {
                continue;
            }
            if let Some(rest) = name.strip_prefix("mcp__") {
                if rest.contains("__") {
                    add(rest.to_string(), name);
                    add(format!("mcp__{}", rest.rsplit_once("__").unwrap().1), name);
                }
            } else if !name.contains("__") {
                add(format!("mcp__{name}"), name);
            }
        }
        let aliases = aliases
            .into_iter()
            .filter(|(alias, set)| set.len() == 1 && !schemas.contains_key(alias))
            .map(|(alias, set)| (alias, set.into_iter().next().unwrap()))
            .collect();
        Parser {
            nemo: None,
            state: if thinking { State::Reasoning } else { State::Content },
            buf: String::new(),
            lead: false,
            schemas,
            aliases,
            deferred,
            declared_only,
            recover,
            unread: 0,
            unread_names: Vec::new(),
            notes: Vec::new(),
            pending: Vec::new(),
            after_think: false,
            fence: String::new(),
            line: String::new(),
            ticks: 0,
            prev_blank: false,
            indented: false,
            bare: false,
            rbare: false,
            batch: false,
            final_: false,
            held: String::new(),
            json_lead: String::new(),
            call_end_checked: 0,
            function_end_checked: 0,
            stream_tools: false,
            scan: Scan::new(),
        }
    }

    /// Reads NemoChonk's format from now on.
    pub fn for_nemo(mut self, thinking: bool) -> Parser {
        self.nemo = Some(Box::new(crate::nemo::Reply::new(thinking)));
        self
    }

    /// stream_tools: also report a call while it is being written (`Ev::ToolStart`, `Ev::ToolArgs`).
    pub fn streaming(mut self) -> Parser {
        self.stream_tools = true;
        self
    }

    /// Reasoning is being written (the state the server counts `reasoning_tokens` in).
    pub fn reasoning_now(&self) -> bool {
        self.nemo.as_ref().map_or(matches!(self.state, State::Reasoning | State::RCall), |n| n.reasoning_now())
    }

    /// A call is being written (a stop string does not run across it).
    pub fn in_call(&self) -> bool {
        self.nemo.as_ref().map_or(matches!(self.state, State::Call | State::Json | State::Invoke), |n| n.in_call())
    }

    /// Python `parser.state == "reasoning"` (not the reasoning inside a call): what the thinking budget counts.
    pub fn is_reasoning(&self) -> bool {
        self.nemo.as_ref().map_or(self.state == State::Reasoning, |n| n.is_reasoning())
    }

    /// Python `parser.state == "content"`.
    pub fn is_content(&self) -> bool {
        self.nemo.as_ref().map_or(self.state == State::Content, |n| n.is_content())
    }

    /// Python `parser.state == "reasoning" and parser.buf == THINK_END`: the output stopped on a held `</think>`, which is the end of the thinking.
    pub fn holds_think_end(&self) -> bool {
        self.state == State::Reasoning && self.buf == THINK_END
    }

    /// Nothing is held back: a clean point to close the thinking at (Python `parser.clean`: no buffer, nothing held; the call body that Python
    /// compacts into chunks exists only inside a call, where this is not asked).
    pub fn clean(&self) -> bool {
        self.nemo.as_ref().is_none_or(|n| !n.in_call()) && self.buf.is_empty() && self.held.is_empty()
    }

    pub fn alias<'a>(&'a self, name: &'a str) -> &'a str {
        self.aliases.get(name).map_or(name, String::as_str)
    }

    /// A call that named a tool the request did not declare.
    pub fn not_declared(&mut self, name: &str) {
        self.unread += 1;
        if self.unread_names.len() < 5 {
            self.unread_names.push(name.chars().take(80).collect());
        }
    }

    pub fn callable(&self, name: &str) -> bool {
        if self.schemas.is_empty() {
            return !self.declared_only;
        }
        self.schemas.contains_key(name) || self.aliases.contains_key(name) || self.deferred
    }

    // ------------------------------------------------------------ code tracking (fences, backticks, indentation)

    fn track(&mut self, text: &str) {
        if !text.contains('\n') {
            self.line.push_str(text);
            return;
        }
        let parts: Vec<&str> = text.split('\n').collect();
        for (k, part) in parts.iter().enumerate() {
            if k < parts.len() - 1 {
                let line = format!("{}{}", self.line, part);
                self.line.clear();
                let s = lstrip(&line);
                let was_fenced = !self.fence.is_empty();
                if !self.fence.is_empty() {
                    let fc = self.fence.chars().next().unwrap();
                    let run = s.len() - s.trim_start_matches(fc).len();
                    if run >= self.fence.len() {
                        self.fence.clear();
                    }
                } else if (s.starts_with("```") || s.starts_with("~~~")) && !s[3..].contains(&s[..3]) {
                    let c = s.chars().next().unwrap();
                    self.fence = c.to_string().repeat(s.len() - s.trim_start_matches(c).len());
                } else if s.is_empty() {
                    self.ticks = 0;
                } else if self.ticks % 2 == 1 {
                    self.ticks = (self.ticks + line.matches('`').count()) % 2;
                } else {
                    let after_last = line.rfind('`').map_or("", |i| &line[i + 1..]);
                    let first = strip(after_last).chars().next();
                    self.ticks = usize::from(line.matches('`').count() % 2 == 1 && matches!(first, None | Some('<')));
                }
                if was_fenced || !self.fence.is_empty() {
                    self.prev_blank = false;
                    self.indented = false;
                } else if s.is_empty() {
                    self.prev_blank = true;
                } else if line.starts_with("    ") || line.starts_with('\t') {
                    self.indented = self.prev_blank || self.indented;
                    self.prev_blank = false;
                } else {
                    self.prev_blank = false;
                    self.indented = false;
                }
            } else if !part.is_empty() {
                self.line.push_str(part);
            }
        }
    }

    fn in_indented_block(&self) -> bool {
        (self.prev_blank || self.indented) && (self.line.starts_with("    ") || self.line.starts_with('\t'))
    }

    fn opener_ok(&self) -> bool {
        self.fence.is_empty() && strip(&self.line).is_empty() && self.ticks % 2 == 0 && !self.in_indented_block()
    }

    fn in_code(&self) -> bool {
        !self.fence.is_empty() || (self.ticks + self.line.matches('`').count()) % 2 == 1 || self.in_indented_block()
    }

    fn snap(&self) -> (String, String, usize, bool, bool) {
        (self.fence.clone(), self.line.clone(), self.ticks, self.prev_blank, self.indented)
    }

    fn restore(&mut self, s: (String, String, usize, bool, bool)) {
        (self.fence, self.line, self.ticks, self.prev_blank, self.indented) = s;
    }

    fn reset_track(&mut self) {
        self.fence.clear();
        self.line.clear();
        self.ticks = 0;
        self.prev_blank = false;
        self.indented = false;
    }

    fn ok_at(&mut self, p: usize) -> bool {
        let snap = self.snap();
        let head = self.buf[..p].to_string();
        self.track(&head);
        let ok = self.opener_ok();
        self.restore(snap);
        ok
    }

    fn opens_at(&mut self, p: usize) -> bool {
        if self.state == State::Reasoning {
            return self.ok_at(p);
        }
        let snap = self.snap();
        let head = self.buf[..p].to_string();
        self.track(&head);
        let ok = !self.in_code();
        self.restore(snap);
        ok
    }

    fn emit_reasoning(&mut self, text: &str) -> Ev {
        self.track(text);
        Ev::Reasoning(text.to_string())
    }

    fn emit_content(&mut self, text: &str) -> Ev {
        self.track(text);
        Ev::Content(text.to_string())
    }

    // ------------------------------------------------------------ small decisions

    fn loose_open(&self, after: &str) -> Option<Result<(String, usize), ()>> {
        // None: no; Some(Ok((name, len))): an opener; Some(Err(())): "wait"
        if let Some(m) = loose_open().match_at(after, 0) {
            let name = group(after, &m, 1);
            return if self.callable(name) { Some(Ok((name.to_string(), m[0].unwrap().1))) } else { None };
        }
        if after.contains('>') || after.contains('\n') || !after.starts_with('<') {
            return None;
        }
        if loose_part().match_at(after, 0).is_some() {
            let bare = strip(after[1..].trim_start_matches(py_space).trim_start_matches('='));
            let after1 = lstrip(&after[1..]);
            if after1.starts_with('=') || after1.starts_with("function") {
                return Some(Err(()));
            }
            if self.schemas.keys().chain(self.aliases.keys()).any(|k| k.starts_with(bare)) {
                return Some(Err(()));
            }
        }
        None
    }

    fn follower(&self, after: &str) -> &'static str {
        if after.starts_with(FUNC_START) {
            return "call";
        }
        if let Some(m) = missing_func_open().match_at(after, 0) {
            return if self.callable(group(after, &m, 1)) { "missing" } else { "text" };
        }
        if !after.contains('\n') {
            let partial = strip(after);
            if !partial.is_empty() && "function=".starts_with(partial) {
                return "wait";
            }
            if let Some(m) = function_partial_name().fullmatch(partial) {
                let typed = group(partial, &m, 1);
                if self.schemas.keys().any(|n| n.starts_with(typed)) {
                    return "wait";
                }
            }
        }
        if after.starts_with(PARAM_START) {
            let Some(gt) = after.find('>') else {
                return if !after.contains('\n') { "wait" } else { "text" };
            };
            return if self.schemas.contains_key(&after[PARAM_START.len()..gt]) { "param" } else { "text" };
        }
        if after.starts_with('{') {
            return if !self.schemas.is_empty() { "json" } else { "text" };
        }
        if after.starts_with("```") || (!after.is_empty() && "```".starts_with(after)) {
            if let Some(m) = json_fence().match_at(after, 0) {
                let rest = &after[m[0].unwrap().1..];
                if rest.starts_with('{') {
                    return if !self.schemas.is_empty() { "json" } else { "text" };
                }
                return if rest.is_empty() { "wait" } else { "text" };
            }
            return if !after.contains('\n') { "wait" } else { "text" };
        }
        if after.is_empty() || FUNC_START.starts_with(after) || PARAM_START.starts_with(after) {
            return "wait";
        }
        "text"
    }

    /// `_bare_opener`: (position, decided); (-1, false) for none.
    fn bare_opener(&mut self) -> (i64, bool) {
        let mut p = self.buf.find(FUNC_START);
        while let Some(pos) = p {
            if self.ok_at(pos) {
                let gt = find_at(&self.buf, ">", pos);
                let raw_name = &self.buf[pos + FUNC_START.len()..gt.unwrap_or(self.buf.len())];
                let name = strip(raw_name).to_string();
                let name = self.alias(&name).to_string();
                let simple = {
                    let t = strip(raw_name);
                    !t.contains(['<', '>']) && !t.contains(py_space) && {
                        // fullmatch(r"\s*[^<>\s]*\s*"): only outer white space allowed
                        raw_name.trim_matches(py_space) == t
                    }
                };
                if gt.is_none() && simple {
                    return (pos as i64, false);
                }
                if gt.is_some() && self.schemas.contains_key(&name) {
                    return (pos as i64, true);
                }
            }
            p = find_at(&self.buf, FUNC_START, pos + 1);
        }
        (-1, false)
    }

    /// `_dialect_opener`: (position, "fc" | "invoke" | "hold") or None.
    fn dialect_opener(&mut self) -> Option<(usize, &'static str)> {
        let mut found: Option<(usize, &'static str)> = None;
        for tag in [FUNCTION_CALLS_START, "<invoke "] {
            let mut p = self.buf.find(tag);
            while let Some(pos) = p {
                if found.is_some_and(|f| pos >= f.0) {
                    break;
                }
                let (ok, rest): (bool, String);
                if tag == "<invoke " {
                    ok = self.ok_at(pos);
                    rest = self.buf[pos..].to_string();
                } else {
                    ok = self.opens_at(pos);
                    rest = lstrip(&self.buf[pos + tag.len()..]).to_string();
                    if ok && rest.is_empty() {
                        found = Some((pos, "hold"));
                        break;
                    }
                }
                if ok {
                    if let Some(m) = invoke_open().match_at(&rest, 0) {
                        let after = &rest[m[0].unwrap().1..];
                        let line_end = lstrip_ht(after).chars().next();
                        if tag == "<invoke " {
                            if line_end.is_none() {
                                found = Some((pos, "hold"));
                                break;
                            }
                            if line_end == Some('\n') && self.callable(group(&rest, &m, 1)) {
                                found = Some((pos, "invoke"));
                                break;
                            }
                        } else if self.callable(group(&rest, &m, 1)) {
                            found = Some((pos, "fc"));
                            break;
                        }
                    } else if invoke_part().match_at(&rest, 0).is_some() && !rest.contains('\n') {
                        found = Some((pos, "hold"));
                        break;
                    }
                }
                p = find_at(&self.buf, tag, pos + 1);
            }
        }
        found
    }

    fn bare_in_reasoning(&mut self) -> Option<(usize, bool)> {
        let (b, decided) = self.bare_opener();
        (b >= 0).then_some((b as usize, decided))
    }

    /// `_quoted_think_end`: Some(true/false), None while the character after the tag has not arrived.
    fn quoted_think_end(&mut self, i: usize) -> Option<bool> {
        let head = format!("{}{}", self.line, &self.buf[..i]);
        let before = if i > 0 { char_before(&self.buf, i) } else { self.line.chars().next_back() };
        let after = self.buf[i + THINK_END.len()..].to_string();
        if before == Some('`') && head.len() - head.trim_end_matches('`').len() >= 3 {
            return Some(false);
        }
        let b = match before {
            Some(c @ ('"' | '\'' | '`')) => c,
            _ => {
                let snap = self.snap();
                let t = self.buf[..i].to_string();
                self.track(&t);
                let (line_now, ticks_now) = (self.line.clone(), self.ticks);
                self.restore(snap);
                if (rstrip(&line_now).ends_with('`') || strip(&line_now).is_empty()) && (ticks_now + line_now.matches('`').count()) % 2 == 1 {
                    if strip(&after).is_empty() {
                        return None;
                    }
                    return Some(lstrip(&after).starts_with('`'));
                }
                return Some(false);
            }
        };
        if after.is_empty() {
            return None;
        }
        let a0 = after.chars().next().unwrap();
        if a0 == b {
            return Some(true);
        }
        let prev = {
            let mut it = head.chars().rev();
            it.next();
            it.next()
        };
        if let Some(p) = prev {
            if !py_space(p) && !"([{<=:,;".contains(p) {
                return Some(false);
            }
        }
        Some(a0 != '\r' && a0 != '\n')
    }

    fn stray_think_at(&self) -> Option<usize> {
        let mut k = self.buf.find(THINK_END);
        while let Some(pos) = k {
            let before = &self.buf[..pos];
            let last_line = match before.rsplit_once('\n') {
                Some((_, l)) => l.to_string(),
                None => format!("{}{}", self.line, before),
            };
            if strip(&last_line).is_empty() {
                return Some(pos);
            }
            k = find_at(&self.buf, THINK_END, pos + 1);
        }
        None
    }

    fn release(&mut self, deliver: bool) -> Vec<Ev> {
        let mut out = Vec::new();
        for (raw, call) in std::mem::take(&mut self.pending) {
            match call {
                Some(mut call) if deliver => {
                    call.id = new_call_id();
                    out.push(Ev::Call(call))
                }
                _ => {
                    if !raw.is_empty() {
                        out.push(self.emit_reasoning(&raw));
                    }
                }
            }
        }
        out
    }

    fn reset_scan(&mut self) {
        self.call_end_checked = 0;
        self.function_end_checked = 0;
        self.scan = Scan::new();
    }

    fn call_names(&self) -> Option<Names> {
        if !self.recover {
            return None;
        }
        let m = call_head().match_at(&self.buf, 0)?;
        let name = strip(group(&self.buf, &m, 1)).to_string();
        let name = self.alias(&name).to_string();
        let props = props_of(self.schemas.get(&name));
        (!props.is_empty()).then(|| names_of(&props))
    }

    fn function_end_cached(&mut self) -> i64 {
        let base = if self.function_end_checked == usize::MAX { 0 } else { self.function_end_checked };
        let start = floor_boundary(&self.buf, base.saturating_sub(FUNC_END.len() - 1));
        if find_at(&self.buf, FUNC_END, start).is_none() {
            self.function_end_checked = self.buf.len();
            return -1;
        }
        let end = function_end(&self.buf);
        self.function_end_checked = if end >= 0 { usize::MAX } else { self.buf.len() };
        end
    }

    fn wrapped_call_end(&mut self) -> i64 {
        if self.call_end_checked != usize::MAX {
            let start = floor_boundary(&self.buf, self.call_end_checked.saturating_sub(CALL_END.len() - 1));
            if find_at(&self.buf, CALL_END, start).is_none() {
                self.call_end_checked = self.buf.len();
                return -1;
            }
        }
        let names = self.call_names();
        let end = call_end(&self.buf, self.final_, true, names.as_ref());
        let pending = end < 0 && !self.final_ && call_end(&self.buf, true, true, names.as_ref()) >= 0;
        self.call_end_checked = if end >= 0 || pending { usize::MAX } else { self.buf.len() };
        end
    }

    /// Length of the longest suffix of `text` that is a proper prefix of one of `tags`.
    fn hold_len(text: &str, tags: &[&str]) -> usize {
        let mut best = 0;
        for tag in tags {
            if tag.len() <= 1 {
                continue;
            }
            for (idx, _) in text.char_indices() {
                let suffix = &text[idx..];
                if suffix.len() < tag.len() && tag.starts_with(suffix) {
                    best = best.max(suffix.len());
                    break;
                }
            }
        }
        best
    }

    fn tool_by_params(&self, names: &[String]) -> Option<String> {
        let mut found = Vec::new();
        for (tname, schema) in &self.schemas {
            let params = schema.get("parameters").cloned().unwrap_or(Value::Null);
            let props = params.get("properties").and_then(Value::as_object);
            let required: Vec<String> = params.get("required").and_then(Value::as_array).map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default();
            if !names.is_empty() && names.iter().all(|n| props.is_some_and(|p| p.contains_key(n))) && required.iter().all(|r| names.contains(r)) {
                found.push(tname.clone());
            }
        }
        (found.len() == 1).then(|| found.remove(0))
    }

    /// `_opener`: `<toolcall>` / `<tool-call>` followed by `<function=NAME>` of a declared tool is `<tool_call>`.
    fn opener_fix(&mut self, fresh: usize) -> String {
        let start = floor_boundary(&self.buf, self.buf.len().saturating_sub(fresh + PREFIX_LOOKBACK));
        if !self.buf[start..].contains("<tool") {
            return String::new();
        }
        let buf = self.buf.clone();
        let mut pos = start;
        let mut out = String::new();
        let mut changed = false;
        let matches = misspelt_open().find_all(&buf, start);
        for m in matches {
            let name = strip(group(&buf, &m, 2)).to_string();
            let name = self.alias(&name).to_string();
            let (a, b) = m[0].unwrap();
            if self.schemas.contains_key(&name) && self.opens_at(a) {
                out.push_str(&buf[pos..a]);
                out.push_str(CALL_START);
                out.push_str(group(&buf, &m, 1));
                out.push_str(FUNC_START);
                out.push_str(group(&buf, &m, 2));
                out.push('>');
                pos = b;
                changed = true;
            }
        }
        let mut buf = if changed { format!("{}{}{}", &buf[..start], out, &buf[pos..]) } else { buf };
        let mut tail = misspelt_part().search(&buf, start).map(|m| buf[m[0].unwrap().0..].to_string()).unwrap_or_default();
        if tail.is_empty() {
            let n = buf.chars().count().min(11);
            for k in (6..=n).rev() {
                let suffix: String = buf.chars().skip(buf.chars().count() - k).collect();
                if ["<toolcall>", "<tool-call>"].iter().any(|w| w.starts_with(&suffix)) && suffix != "<tool_" {
                    tail = suffix;
                    break;
                }
            }
        }
        let mut held = String::new();
        if !tail.is_empty() {
            held = tail.clone();
            buf.truncate(buf.len() - tail.len());
        }
        self.buf = buf;
        held
    }

    /// `_prefixed`: a call written `<function=tools NAME>` is the call NAME, and `<function=tools>` the one declared tool that fits
    /// its parameters. Returns the tail of a call still arriving, which `feed` holds back until the next delta.
    fn prefixed(&mut self, fresh: usize) -> String {
        let mut held = self.opener_fix(fresh);
        let start = floor_boundary(&self.buf, self.buf.len().saturating_sub(fresh + PREFIX_LOOKBACK));
        let original = self.buf[start..].to_string();
        let mut buf = original.clone();
        if buf.contains("<function=") {
            // _PREFIX_SPACED.sub
            let re = prefix_spaced();
            let mut out = String::new();
            let mut last = 0;
            for m in re.find_all(&buf, 0) {
                let (a, b) = m[0].unwrap();
                out.push_str(&buf[last..a]);
                let name = strip(group(&buf, &m, 2));
                if self.schemas.contains_key(name) {
                    out.push_str(&format!("<function={name}>"));
                } else {
                    out.push_str(&buf[a..b]);
                }
                last = b;
            }
            out.push_str(&buf[last..]);
            buf = out;
            if let Some(m) = prefix_part().search(&buf, 0) {
                if held.is_empty() {
                    let at = m[0].unwrap().0;
                    held = buf[at..].to_string();
                    buf.truncate(at);
                }
            }
            if self.recover {
                let re = prefix_bare();
                let mut out = String::new();
                let mut last = 0;
                for m in re.find_all(&buf, 0) {
                    let (a, b) = m[0].unwrap();
                    out.push_str(&buf[last..a]);
                    let body = group(&buf, &m, 3);
                    let names: Vec<String> = param_names_in_body().find_all(body, 0).iter().map(|c| group(body, c, 1).to_string()).collect();
                    let tool = if self.schemas.contains_key(group(&buf, &m, 2)) { None } else { self.tool_by_params(&names) };
                    match tool {
                        Some(t) => out.push_str(&format!("{}<function={t}>{body}</function>", group(&buf, &m, 1))),
                        None => out.push_str(&buf[a..b]),
                    }
                    last = b;
                }
                out.push_str(&buf[last..]);
                buf = out;
                if let Some(m) = prefix_bare_open().search(&buf, 0) {
                    let at = m[0].unwrap().0;
                    if !self.schemas.contains_key(group(&buf, &m, 1)) && held.is_empty() && buf.len() - at <= RCALL_MAX {
                        held = buf[at..].to_string();
                        buf.truncate(at);
                    }
                }
            }
            if buf != original {
                self.buf = format!("{}{}", &self.buf[..start], buf);
            }
        }
        held
    }

    // ------------------------------------------------------------ feeding

    pub fn feed(&mut self, delta: &str) -> Vec<Ev> {
        if let Some(mut n) = self.nemo.take() {
            let out = n.feed(&mut crate::nemo::Names(self), delta);
            self.nemo = Some(n);
            return out;
        }
        let mut delta = delta.to_string();
        if !self.held.is_empty() {
            delta = format!("{}{}", std::mem::take(&mut self.held), delta);
        }
        self.buf.push_str(&delta);
        if !self.schemas.is_empty() && !delta.is_empty() {
            self.held = self.prefixed(delta.len());
        }
        self.feed_inner()
    }

    fn feed_inner(&mut self) -> Vec<Ev> {
        let mut out: Vec<Ev> = Vec::new();
        loop {
            match self.state {
                State::RCall => {
                    let lead = if self.rbare { 0 } else { CALL_START.len() };
                    let body = self.buf[lead.min(self.buf.len())..].to_string();
                    let mut end = call_end(&body, false, false, None);
                    let think = body.find(THINK_END);
                    let mut drop = CALL_END.len();
                    let f = function_end(&body);
                    if f >= 0 && (end < 0 || f < end) && {
                        let n = lstrip(&body[f as usize..]);
                        call_after_wrapper().match_at(n, 0).is_some()
                    } {
                        end = f;
                        drop = 0;
                    }
                    if self.rbare {
                        end = f;
                        drop = 0;
                    }
                    if end >= 0 && think.map_or(true, |t| t as i64 >= end) {
                        let end = end as usize;
                        let mut call = None;
                        {
                            let head = strip(&body[..end]);
                            let name = head.get(FUNC_START.len()..).map(|t| strip(t.split('>').next().unwrap_or("")).to_string()).unwrap_or_default();
                            let name = self.alias(&name).to_string();
                            if self.callable(&name) {
                                let schema = self.schemas.get(&name).cloned();
                                if let Ok(mut c) = parse_tool_call(&body[..end], schema.as_ref(), &mut self.notes, self.recover) {
                                    c.name = name;
                                    call = Some(c);
                                }
                            }
                        }
                        let raw = self.buf[..lead + end + drop].to_string();
                        if call.is_some() || !self.pending.is_empty() {
                            self.pending.push((raw, call));
                        } else {
                            out.push(self.emit_reasoning(&raw));
                        }
                        self.buf = body[end + drop..].to_string();
                        self.state = State::Reasoning;
                        self.rbare = false;
                    } else if let Some(t) = think {
                        out.extend(self.release(false));
                        let raw = self.buf[..lead + t].to_string();
                        out.push(self.emit_reasoning(&raw));
                        self.buf = body[t..].to_string();
                        self.state = State::Reasoning;
                        self.rbare = false;
                    } else if body.len() > RCALL_MAX {
                        out.extend(self.release(false));
                        let raw = std::mem::take(&mut self.buf);
                        out.push(self.emit_reasoning(&raw));
                        self.state = State::Reasoning;
                        self.rbare = false;
                    } else {
                        return out;
                    }
                }
                State::Reasoning => {
                    if !self.pending.is_empty() {
                        let stripped = lstrip(&self.buf).to_string();
                        if stripped.len() < self.buf.len() {
                            let n = self.buf.len() - stripped.len();
                            let ws = self.buf[..n].to_string();
                            self.pending.last_mut().unwrap().0.push_str(&ws);
                            self.buf = stripped;
                        }
                        if self.buf.is_empty() {
                            return out;
                        }
                        let bare = if self.recover && !self.schemas.is_empty() { self.bare_in_reasoning() } else { None };
                        if self.buf.starts_with(CALL_START) {
                            self.state = State::RCall;
                        } else if bare.is_some_and(|b| b.0 == 0) {
                            if !bare.unwrap().1 {
                                return out;
                            }
                            self.state = State::RCall;
                            self.rbare = true;
                        } else if self.buf.starts_with(THINK_END) {
                            out.extend(self.release(true));
                        } else if CALL_START.starts_with(&self.buf)
                            || THINK_END.starts_with(&self.buf)
                            || (bare.is_none() && self.recover && !self.schemas.is_empty() && FUNC_START.starts_with(&self.buf))
                        {
                            return out;
                        } else {
                            out.extend(self.release(false));
                        }
                        continue;
                    }
                    let i = self.buf.find(THINK_END);
                    let tool = if !self.schemas.is_empty() { self.buf.find(CALL_START) } else { None };
                    let bare = if self.recover && !self.schemas.is_empty() { self.bare_in_reasoning() } else { None };
                    if let Some((bp, decided)) = bare {
                        if i.map_or(true, |i| bp < i) && tool.map_or(true, |t| bp < t) {
                            if bp > 0 {
                                let raw = self.buf[..bp].to_string();
                                out.push(self.emit_reasoning(&raw));
                                self.buf = self.buf[bp..].to_string();
                            }
                            if !decided {
                                return out;
                            }
                            self.state = State::RCall;
                            self.rbare = true;
                            continue;
                        }
                    }
                    if let Some(t) = tool {
                        if i.map_or(true, |i| t < i) {
                            if t > 0 {
                                let raw = self.buf[..t].to_string();
                                out.push(self.emit_reasoning(&raw));
                            }
                            if self.opener_ok() {
                                self.buf = self.buf[t..].to_string();
                                self.state = State::RCall;
                            } else {
                                out.push(self.emit_reasoning(CALL_START));
                                self.buf = self.buf[t + CALL_START.len()..].to_string();
                            }
                            continue;
                        }
                    }
                    let Some(i) = i else {
                        let tags: &[&str] = if !self.schemas.is_empty() {
                            if self.recover { &[THINK_END, CALL_START, FUNC_START] } else { &[THINK_END, CALL_START] }
                        } else {
                            &[THINK_END]
                        };
                        let keep = Self::hold_len(&self.buf, tags);
                        if self.buf.len() > keep {
                            let n = self.buf.len() - keep;
                            let raw = self.buf[..n].to_string();
                            out.push(self.emit_reasoning(&raw));
                            self.buf = self.buf[n..].to_string();
                        }
                        return out;
                    };
                    let quoted = self.quoted_think_end(i);
                    match quoted {
                        None => {
                            if i > 0 {
                                let raw = self.buf[..i].to_string();
                                out.push(self.emit_reasoning(&raw));
                                self.buf = self.buf[i..].to_string();
                            }
                            return out;
                        }
                        Some(true) => {
                            let raw = self.buf[..i + THINK_END.len()].to_string();
                            out.push(self.emit_reasoning(&raw));
                            self.buf = self.buf[i + THINK_END.len()..].to_string();
                            continue;
                        }
                        Some(false) => {}
                    }
                    if i > 0 {
                        let raw = self.buf[..i].to_string();
                        out.push(self.emit_reasoning(&raw));
                    }
                    self.buf = self.buf[i + THINK_END.len()..].to_string();
                    self.state = State::Content;
                    self.lead = true;
                    self.after_think = true;
                    self.reset_track();
                }
                State::Content => {
                    if let Some(ev) = self.content_step(&mut out) {
                        match ev {
                            Step::Continue => continue,
                            Step::Return => return out,
                        }
                    }
                }
                State::Json => {
                    let Some(i) = self.buf.find(CALL_END) else { return out };
                    let call = json_tool_call(strip(&self.buf[..i]), &self.schemas);
                    let lead_nl = std::mem::take(&mut self.json_lead);
                    match &call {
                        None => {
                            self.unread += 1;
                            let raw = format!("{lead_nl}{CALL_START}{}", &self.buf[..i + CALL_END.len()]);
                            out.push(self.emit_content(&raw));
                        }
                        Some(c) => {
                            let mut c = c.clone();
                            c.id = new_call_id();
                            out.push(Ev::Call(c))
                        }
                    }
                    self.buf = self.buf[i + CALL_END.len()..].to_string();
                    self.state = State::Content;
                    self.lead = call.is_some();
                }
                State::Invoke => {
                    let Some(m) = invoke_end().search(&self.buf, 0) else { return out };
                    let m_end = m[0].unwrap().1;
                    let rest = self.buf[m_end..].to_string();
                    let tail = lstrip(&rest).to_string();
                    if tail.is_empty() && !self.final_ {
                        return out;
                    }
                    if !tail.is_empty() && (CALL_END.starts_with(&tail) || FUNCTION_CALLS_END.starts_with(&tail)) && !self.final_ {
                        return out;
                    }
                    let closer = if tail.starts_with(CALL_END) {
                        Some(CALL_END)
                    } else if tail.starts_with(FUNCTION_CALLS_END) {
                        Some(FUNCTION_CALLS_END)
                    } else {
                        None
                    };
                    let drop = closer.map_or(0, |c| rest.len() - tail.len() + c.len());
                    let raw = self.buf[..m_end].to_string();
                    let mut call = None;
                    if let Some(om) = invoke_open().match_at(lstrip(&raw), 0) {
                        let name = group(lstrip(&raw), &om, 1).to_string();
                        let name = self.alias(&name).to_string();
                        let schema = self.schemas.get(&name).cloned();
                        if let Ok(mut c) = parse_tool_call(&invoke_to_template(&raw), schema.as_ref(), &mut self.notes, true) {
                            c.name = name;
                            call = Some(c);
                        }
                    }
                    match &call {
                        None => {
                            let text = format!("{CALL_START}{raw}{}", if drop > 0 { CALL_END } else { "" });
                            out.push(self.emit_content(&text));
                        }
                        Some(c) => {
                            let mut c = c.clone();
                            c.id = new_call_id();
                            out.push(Ev::Call(c))
                        }
                    }
                    self.buf = self.buf[m_end + drop..].to_string();
                    self.state = State::Content;
                    self.lead = call.is_some();
                }
                State::Call => {
                    let mut drop: Option<usize> = None;
                    let mut i: i64;
                    if self.bare {
                        i = self.function_end_cached();
                        if i >= 0 {
                            let tail = &self.buf[i as usize..];
                            let after = lstrip(tail);
                            if after.starts_with(CALL_END) {
                                drop = Some(tail.len() - after.len() + CALL_END.len());
                            } else if !after.is_empty() && !CALL_END.starts_with(after) {
                                drop = Some(0);
                            }
                        }
                    } else {
                        i = self.wrapped_call_end();
                        if i >= 0 {
                            drop = Some(CALL_END.len());
                        }
                        let f = self.function_end_cached();
                        let mut nxt = if f >= 0 { lstrip(&self.buf[f as usize..]).to_string() } else { String::new() };
                        if call_after_wrapper().match_at(&nxt, 0).is_some() {
                            i = f;
                            drop = Some(0);
                        }
                        if self.recover {
                            if nxt.starts_with(PARAM_START) && self.follower(&nxt) == "param" {
                                let at = self.buf.len() - nxt.len();
                                self.buf = format!("{}{FUNC_START}{}", &self.buf[..at], &nxt[PARAM_START.len()..]);
                                nxt = self.buf[at..].to_string();
                            }
                            if nxt.starts_with(FUNC_START) {
                                i = f;
                                drop = Some(0);
                                self.batch = true;
                            }
                        }
                    }
                    if self.stream_tools {
                        if i >= 0 {
                            let whole = std::mem::take(&mut self.buf);
                            let final_ = std::mem::replace(&mut self.final_, true);
                            self.buf = whole[..i as usize].to_string();
                            out.extend(self.scan());
                            out.extend(self.close_scan());
                            self.buf = whole;
                            self.final_ = final_;
                        } else {
                            out.extend(self.scan());
                        }
                    }
                    let Some(drop) = drop.filter(|_| i >= 0) else { return out };
                    let i = i as usize;
                    let body = self.buf[..i].to_string();
                    self.buf = self.buf[i + drop..].to_string();
                    let batch = std::mem::replace(&mut self.batch, false);
                    let evs = self.finish_call(&body);
                    let last_is_call = matches!(evs.last(), Some(Ev::Call(_)));
                    out.extend(evs);
                    if batch && last_is_call {
                        self.state = State::Call;
                        self.lead = false;
                    }
                }
            }
        }
    }

    fn finish_call(&mut self, body: &str) -> Vec<Ev> {
        let b = strip(body);
        let raw_name = b.get(FUNC_START.len()..).map(|t| t.split('>').next().unwrap_or("")).unwrap_or("").to_string();
        let name = strip(&raw_name).to_string();
        let name = self.alias(&name).to_string();
        let bare = std::mem::replace(&mut self.bare, false);
        let result = if raw_name != strip(&raw_name) && !self.schemas.contains_key(&name) {
            Err("whitespace tool name is not declared".to_string())
        } else {
            let schema = self.schemas.get(&name).cloned();
            parse_tool_call(body, schema.as_ref(), &mut self.notes, self.recover)
        };
        match result {
            Ok(mut call) => {
                call.name = name;
                call.id = match &self.scan.call {
                    Some((id, _)) => id.clone(),
                    None => new_call_id(),
                };
                self.reset_scan();
                self.state = State::Content;
                self.lead = true;
                vec![Ev::Call(call)]
            }
            Err(_) => {
                self.reset_scan();
                self.state = State::Content;
                let raw = if bare { body.to_string() } else { format!("{CALL_START}{body}{CALL_END}") };
                vec![self.emit_content(&raw)]
            }
        }
    }

    /// The answer state of `_feed`; None = fell through to the end of the loop body (more to do), else what to do next.
    fn content_step(&mut self, out: &mut Vec<Ev>) -> Option<Step> {
        if self.lead {
            let stripped = self.buf.trim_start_matches('\n').to_string();
            if stripped.is_empty() {
                self.buf.clear();
                return Some(Step::Return);
            }
            self.buf = stripped;
            self.lead = false;
        }
        let i = self.buf.find(CALL_START);
        let stray = if self.after_think { self.stray_think_at() } else { None };
        if let Some(sp) = stray {
            if i.map_or(true, |i| sp < i) {
                if sp > 0 {
                    let raw = self.buf[..sp].to_string();
                    out.push(self.emit_content(&raw));
                }
                self.buf = self.buf[sp + THINK_END.len()..].to_string();
                self.reset_track();
                self.lead = true;
                return Some(Step::Continue);
            }
        }
        let (b, decided) = if self.recover && !self.schemas.is_empty() { self.bare_opener() } else { (-1, false) };
        if b >= 0 && i.map_or(true, |i| (b as usize) < i) {
            let mut j = b as usize;
            while j > 0 && matches!(self.buf.as_bytes()[j - 1], b'\n' | b' ' | b'\t') {
                j -= 1;
            }
            if j > 0 && !strip(&self.buf[..j]).is_empty() {
                let raw = self.buf[..j].to_string();
                out.push(self.emit_content(&raw));
            }
            if !decided {
                self.buf = self.buf[j..].to_string();
                return Some(Step::Return);
            }
            self.buf = self.buf[b as usize..].to_string();
            self.state = State::Call;
            self.bare = true;
            return Some(Step::Continue);
        }
        let dialect = if self.recover && !self.schemas.is_empty() { self.dialect_opener() } else { None };
        if let Some((p, what)) = dialect {
            if i.map_or(true, |i| p < i) {
                if what == "hold" {
                    let mut j = p;
                    while j > 0 && self.buf.as_bytes()[j - 1] == b'\n' {
                        j -= 1;
                    }
                    if j > 0 {
                        let raw = self.buf[..j].to_string();
                        out.push(self.emit_content(&raw));
                    }
                    self.buf = self.buf[j..].to_string();
                    return Some(Step::Return);
                }
                if what == "fc" {
                    self.buf = format!("{}{CALL_START}{}", &self.buf[..p], &self.buf[p + FUNCTION_CALLS_START.len()..]);
                    if let Some(q) = find_at(&self.buf, FUNCTION_CALLS_END, p) {
                        self.buf = format!("{}{CALL_END}{}", &self.buf[..q], &self.buf[q + FUNCTION_CALLS_END.len()..]);
                    }
                } else {
                    self.buf = format!("{}{CALL_START}\n{}", &self.buf[..p], &self.buf[p..]);
                }
                return Some(Step::Continue);
            }
        }
        let Some(i) = i else {
            let mut tags: Vec<&str> = if self.after_think { vec![CALL_START, THINK_END] } else { vec![CALL_START] };
            if self.recover && !self.schemas.is_empty() {
                tags.push(FUNCTION_CALLS_START);
                tags.push("<invoke ");
            }
            let mut j = self.buf.len() - Self::hold_len(&self.buf, &tags);
            if self.recover && !self.schemas.is_empty() {
                let k = self.buf.rfind('\n').map_or(0, |n| n + 1);
                let tail = self.buf[k..].to_string();
                let opener = tail.trim_start_matches([' ', '\t']);
                if !tail.is_empty() && FUNC_START.starts_with(opener) && self.ok_at(k + tail.len() - opener.len()) {
                    j = j.min(k);
                }
            }
            while j > 0 && self.buf.as_bytes()[j - 1] == b'\n' {
                j -= 1;
            }
            if j > 0 {
                let raw = self.buf[..j].to_string();
                out.push(self.emit_content(&raw));
                self.buf = self.buf[j..].to_string();
            }
            return Some(Step::Return);
        };
        let snap = self.snap();
        let head = self.buf[..i].to_string();
        self.track(&head);
        let in_code = self.in_code();
        self.restore(snap);
        if in_code {
            let raw = self.buf[..i + CALL_START.len()].to_string();
            out.push(self.emit_content(&raw));
            self.buf = self.buf[i + CALL_START.len()..].to_string();
            return Some(Step::Continue);
        }
        let mut after = lstrip(&self.buf[i + CALL_START.len()..]).to_string();
        if self.recover && !self.schemas.is_empty() && after.starts_with("<i") {
            let m = invoke_open().match_at(&after, 0);
            let line_end = m.as_ref().and_then(|m| lstrip_ht(&after[m[0].unwrap().1..]).chars().next());
            if m.is_some() && line_end.is_none() {
                return Some(Step::Return);
            }
            if let Some(m) = &m {
                if line_end == Some('\n') && self.callable(group(&after, m, 1)) {
                    if i > 0 && !strip(&self.buf[..i]).is_empty() {
                        let raw = self.buf[..i].trim_end_matches('\n').to_string();
                        out.push(self.emit_content(&raw));
                    }
                    self.buf = self.buf[i + CALL_START.len()..].to_string();
                    self.state = State::Invoke;
                    return Some(Step::Continue);
                }
            }
            if m.is_none() && invoke_part().match_at(&after, 0).is_some() && !after.contains('\n') {
                let mut j = i;
                while j > 0 && self.buf.as_bytes()[j - 1] == b'\n' {
                    j -= 1;
                }
                if j > 0 {
                    let raw = self.buf[..j].to_string();
                    out.push(self.emit_content(&raw));
                    self.buf = self.buf[j..].to_string();
                }
                return Some(Step::Return);
            }
        }
        if !self.schemas.is_empty() && !after.starts_with(FUNC_START) {
            match self.loose_open(&after) {
                Some(Err(())) => {
                    let mut j = i;
                    while j > 0 && self.buf.as_bytes()[j - 1] == b'\n' {
                        j -= 1;
                    }
                    if j > 0 {
                        let raw = self.buf[..j].to_string();
                        out.push(self.emit_content(&raw));
                        self.buf = self.buf[j..].to_string();
                    }
                    return Some(Step::Return);
                }
                Some(Ok((name, len))) => {
                    let at = self.buf.len() - after.len();
                    self.buf = format!("{}{FUNC_START}{name}>{}", &self.buf[..at], &after[len..]);
                    return Some(Step::Continue);
                }
                None => {}
            }
        }
        let kind = if self.recover { Some(self.follower(&after)) } else { None };
        if after.starts_with('<') && kind.is_none() && !FUNC_START.starts_with(&after) && !after.starts_with(FUNC_START) {
            self.unread += 1;
        }
        if matches!(kind, Some("param") | Some("json") | Some("missing")) {
            let kind = kind.unwrap();
            let raw_lead = self.buf[..i].to_string();
            if i > 0 && !strip(&raw_lead).is_empty() {
                let stripped = raw_lead.trim_end_matches('\n').to_string();
                self.json_lead = if kind == "json" { raw_lead[stripped.len()..].to_string() } else { String::new() };
                out.push(self.emit_content(&stripped));
            } else {
                self.json_lead = if kind == "json" { raw_lead } else { String::new() };
            }
            let mut rest = self.buf[i + CALL_START.len()..].to_string();
            if kind == "param" {
                let at = rest.len() - after.len();
                rest = format!("{}{FUNC_START}{}", &rest[..at], &after[PARAM_START.len()..]);
            } else if kind == "missing" {
                let m = missing_func_open().match_at(&after, 0).unwrap();
                let at = rest.len() - after.len();
                rest = format!("{}{FUNC_START}{}>{}", &rest[..at], group(&after, &m, 1), &after[m[0].unwrap().1..]);
            }
            self.buf = rest;
            self.state = if kind == "json" { State::Json } else { State::Call };
            return Some(Step::Continue);
        }
        if kind == Some("wait") {
            after = String::new();
        }
        if self.recover {
            if let Some(cut) = function_cut().match_at(&after, 0) {
                let n = group(&after, &cut, 1).to_string();
                if self.schemas.contains_key(self.alias(&n)) {
                    let at = self.buf.len() - after.len();
                    self.buf = format!("{}{FUNC_START}{n}>\n{}", &self.buf[..at], &after[cut[0].unwrap().1..]);
                    return Some(Step::Continue);
                }
            }
        }
        let mut is_call = function_open_loose().match_at(&after, 0);
        if let Some(m) = &is_call {
            let raw_name = group(&after, m, 1);
            let name = strip(raw_name).to_string();
            let name = self.alias(&name).to_string();
            if raw_name != strip(raw_name) && !self.schemas.contains_key(&name) {
                is_call = None;
            }
        }
        let is_partial = FUNC_START.starts_with(after.as_str()) || function_open_part().fullmatch(&after).is_some();
        if is_call.is_none() && !is_partial {
            let raw = self.buf[..i + CALL_START.len()].to_string();
            out.push(self.emit_content(&raw));
            self.buf = self.buf[i + CALL_START.len()..].to_string();
            return Some(Step::Continue);
        }
        if is_call.is_none() {
            let mut j = i;
            while j > 0 && self.buf.as_bytes()[j - 1] == b'\n' {
                j -= 1;
            }
            if j > 0 {
                let raw = self.buf[..j].to_string();
                out.push(self.emit_content(&raw));
                self.buf = self.buf[j..].to_string();
            }
            return Some(Step::Return);
        }
        if !self.schemas.is_empty() || self.declared_only {
            let gt = after.find('>');
            let nl = after.find('\n');
            if gt.is_none() && nl.is_none() {
                let mut j = i;
                while j > 0 && self.buf.as_bytes()[j - 1] == b'\n' {
                    j -= 1;
                }
                if j > 0 {
                    let raw = self.buf[..j].to_string();
                    out.push(self.emit_content(&raw));
                    self.buf = self.buf[j..].to_string();
                }
                return Some(Step::Return);
            }
            if let Some(g) = gt {
                if nl.map_or(true, |n| g < n) && !self.callable(strip(&after[FUNC_START.len()..g])) {
                    self.unread += 1;
                    if self.unread_names.len() < 5 {
                        self.unread_names.push(strip(&after[FUNC_START.len()..g]).chars().take(80).collect());
                    }
                    let raw = self.buf[..i + CALL_START.len()].to_string();
                    out.push(self.emit_content(&raw));
                    self.buf = self.buf[i + CALL_START.len()..].to_string();
                    return Some(Step::Continue);
                }
            }
        }
        if i > 0 && !strip(&self.buf[..i]).is_empty() {
            let raw = self.buf[..i].trim_end_matches('\n').to_string();
            out.push(self.emit_content(&raw));
        }
        self.buf = self.buf[i + CALL_START.len()..].to_string();
        self.state = State::Call;
        Some(Step::Continue)
    }

    /// End of generation: flush what is held. `reason`: how the turn ended ("stop", "length", ...).
    pub fn finish(&mut self, reason: Option<&str>) -> Vec<Ev> {
        if let Some(mut n) = self.nemo.take() {
            let out = n.finish(&mut crate::nemo::Names(self), matches!(reason, None | Some("stop")));
            self.nemo = Some(n);
            return out;
        }
        let mut out = Vec::new();
        if !self.held.is_empty() {
            let h = std::mem::take(&mut self.held);
            self.buf.push_str(&h);
        }
        let natural = matches!(reason, None | Some("stop"));
        if !self.buf.is_empty() && matches!(self.state, State::Call | State::RCall | State::Invoke) {
            self.final_ = true;
            out.extend(self.feed_inner());
        }
        if self.state == State::RCall && natural {
            let body = self.buf[if self.rbare { 0 } else { CALL_START.len().min(self.buf.len()) }..].to_string();
            let f = function_end(&body);
            let name = if f >= 0 {
                lstrip(&body).get(FUNC_START.len()..).map(|t| strip(t.split('>').next().unwrap_or("")).to_string()).unwrap_or_default()
            } else {
                String::new()
            };
            let name = self.alias(&name).to_string();
            if f >= 0 && strip(&body[f as usize..]).is_empty() && self.callable(&name) {
                let schema = self.schemas.get(&name).cloned();
                if let Ok(mut call) = parse_tool_call(&body[..f as usize], schema.as_ref(), &mut self.notes, self.recover) {
                    call.name = name;
                    let raw = std::mem::take(&mut self.buf);
                    self.pending.push((raw, Some(call)));
                    self.state = State::Reasoning;
                    self.rbare = false;
                }
            }
        }
        if !self.pending.is_empty() {
            let deliver = natural && self.state == State::Reasoning && self.buf.is_empty();
            out.extend(self.release(deliver));
        }
        if self.state == State::Call && self.bare && function_end(&self.buf) >= 0 {
            let i = function_end(&self.buf) as usize;
            let body = self.buf[..i].to_string();
            let rest = strip(&self.buf[i..]).to_string();
            self.buf.clear();
            out.extend(self.finish_call(&body));
            if !rest.is_empty() && !CALL_END.starts_with(&rest) {
                out.push(self.emit_content(&rest));
            }
            return out;
        }
        if self.state == State::Call && self.stream_tools && self.scan.call.is_some() {
            out.extend(self.scan());
            if self.scan.ss == Ss::FunctionDone && strip(&self.buf[self.scan.sp.min(self.buf.len())..]).is_empty() && natural {
                // a natural end right after </function>: the call is whole
                out.extend(self.close_scan());
                let (id, sname) = self.scan.call.clone().unwrap();
                let schema = self.schemas.get(&sname).cloned();
                let body = self.buf.clone();
                match parse_tool_call(&body, schema.as_ref(), &mut self.notes, self.recover) {
                    Ok(mut call) => {
                        call.name = sname;
                        call.id = id;
                        out.push(Ev::Call(call));
                    }
                    Err(e) if e.contains("no readable parameter") => {}
                    Err(_) => {
                        let mut call = Call { name: sname, arguments: Map::new(), id };
                        call.arguments = Map::new();
                        out.push(Ev::Call(call));
                    }
                }
            } else if self.scan.ss == Ss::FunctionDone {
                let text = format!("{CALL_START}{}", self.buf);
                out.push(self.emit_content(&text));
            }
            self.buf.clear();
            self.reset_scan();
            return out;
        }
        if self.state == State::Reasoning && self.buf == THINK_END {
            self.buf.clear();
            self.state = State::Content;
        }
        if !self.buf.is_empty() {
            let text = if matches!(self.state, State::Call | State::Json | State::Invoke) && !self.bare {
                format!("{CALL_START}{}", self.buf)
            } else {
                self.buf.clone()
            };
            let ev = match self.state {
                State::Reasoning | State::RCall => Ev::Reasoning(text),
                _ => Ev::Content(text),
            };
            out.push(ev);
            self.buf.clear();
        }
        out
    }
}

enum Step {
    Continue,
    Return,
}

fn lstrip_ht(s: &str) -> &str {
    s.trim_start_matches([' ', '\t'])
}

// ------------------------------------------------------------------------------------------------ streamed call arguments

impl Parser {
    fn scan(&mut self) -> Vec<Ev> {
        let buf = std::mem::take(&mut self.buf);
        let out = self.scan_in(&buf);
        self.buf = buf;
        out
    }

    fn args(&self, out: &mut Vec<Ev>, text: String) {
        if !text.is_empty() {
            if let Some((id, _)) = &self.scan.call {
                out.push(Ev::ToolArgs { id: id.clone(), text });
            }
        }
    }

    fn scan_in(&mut self, buf: &str) -> Vec<Ev> {
        let mut out: Vec<Ev> = Vec::new();
        loop {
            let sp = self.scan.sp.min(buf.len());
            let rest = &buf[sp..];
            match self.scan.ss {
                Ss::Name => {
                    let Some(a) = rest.find(FUNC_START) else { return out };
                    let Some(b) = find_at(rest, ">", a + FUNC_START.len()) else { return out };
                    let raw_name = &rest[a + FUNC_START.len()..b];
                    let name = strip(raw_name).to_string();
                    let name = self.alias(&name).to_string();
                    if raw_name != strip(raw_name) && !self.schemas.contains_key(&name) {
                        return out;
                    }
                    let id = new_call_id();
                    let props = props_of(self.schemas.get(&name));
                    self.scan.declared = props.iter().map(|(k, v)| (k.clone(), declared_type(Some(v), 0))).collect();
                    self.scan.call = Some((id.clone(), name.clone()));
                    out.push(Ev::ToolStart { id, name });
                    self.args(&mut out, "{".into());
                    self.scan.sp += b + 1;
                    self.scan.ss = Ss::Between;
                }
                Ss::Between => {
                    let stripped = lstrip(rest);
                    self.scan.sp += rest.len() - stripped.len();
                    let mut got: Option<Opener> = None;
                    let call_name = self.scan.call.as_ref().map(|c| c.1.clone()).unwrap_or_default();
                    if self.recover && stripped.starts_with('{') && self.scan.set.is_empty() {
                        let props = props_of(self.schemas.get(&call_name));
                        let mut scratch = Vec::new();
                        let Some((obj, len)) = json_args(&format!("{ARGS_START}{stripped}"), &props, &mut scratch) else { return out };
                        let tail = strip(&stripped[len - ARGS_START.len()..]);
                        if tail.is_empty() || tail.starts_with(FUNC_END) || FUNC_END.starts_with(tail) {
                            for (k, v) in obj {
                                self.scan.set.insert(k.clone());
                                self.scan.hold(&k, v);
                            }
                            self.scan.sp += len - ARGS_START.len();
                            continue;
                        }
                    }
                    if self.recover && (stripped.starts_with(ARGS_START) || (!stripped.is_empty() && ARGS_START.starts_with(stripped))) {
                        let props = props_of(self.schemas.get(&call_name));
                        let mut scratch = Vec::new();
                        let whole = if stripped.starts_with(ARGS_START) { json_args(stripped, &props, &mut scratch) } else { None };
                        let Some((obj, len)) = whole else { return out };
                        for (k, v) in obj {
                            self.scan.set.insert(k.clone());
                            self.scan.hold(&k, v);
                        }
                        self.scan.sp += len;
                        continue;
                    }
                    if self.recover && !stripped.starts_with(FUNC_END) {
                        let unset: Names = self.scan.declared_names().difference(&self.scan.set).cloned().collect();
                        let o = opener_at(stripped, Some(&unset), self.final_);
                        match o {
                            Opener::Pending => return out,
                            Opener::None if !stripped.starts_with(PARAM_START) => {
                                let Some(k) = stripped.find(PARAM_START) else { return out };
                                self.scan.sp += k;
                                continue;
                            }
                            Opener::None => {}
                            found => got = Some(found),
                        }
                    }
                    if got.is_some() || stripped.starts_with(PARAM_START) {
                        let (pname, length, inline) = match got {
                            Some(Opener::Found(n, l, i)) => (n, l, i),
                            _ => {
                                let Some(b) = stripped.find('>') else { return out };
                                let names = self.scan.declared_names();
                                (param_name(&stripped[PARAM_START.len()..b], Some(&names)), b + 1, None)
                            }
                        };
                        self.scan.sp += length;
                        self.scan.raw_pname = pname.clone();
                        self.scan.pname = pname.clone();
                        self.scan.names = self.recover.then(|| {
                            let mut n: Names = self.scan.declared_names().difference(&self.scan.set).cloned().collect();
                            if let Some(p) = &pname {
                                n.remove(p);
                            }
                            n
                        });
                        self.scan.closer = match (&pname, self.recover) {
                            (Some(p), true) if stripped.starts_with(&format!("<{p}>")) => Some(format!("</{p}>")),
                            _ => None,
                        };
                        if let Some(inl) = inline {
                            let declared = pname.as_ref().and_then(|p| self.scan.declared_of(p).cloned());
                            let v = match &pname {
                                Some(_) => coerce_value(&inl, declared.as_ref(), &mut Vec::new()),
                                None => Coerced::Skip,
                            };
                            let p = pname.clone().unwrap_or_default();
                            let plain_string = matches!(&declared, Some(Declared::One(k)) if k == "string");
                            match v {
                                Coerced::Val(v) if plain_string => {
                                    let text = format!("{}{}:{}", if self.scan.first { "" } else { "," }, dump_str(&p), py_dumps(&v));
                                    self.args(&mut out, text);
                                    self.scan.first = false;
                                    self.scan.set.insert(p);
                                }
                                Coerced::Val(v) => {
                                    self.scan.set.insert(p.clone());
                                    self.scan.hold(&p, v);
                                }
                                Coerced::Skip => {}
                            }
                            continue;
                        }
                        let plain_string = pname.as_ref().is_some_and(|p| matches!(self.scan.declared_of(p), Some(Declared::One(k)) if k == "string"));
                        if plain_string {
                            let p = pname.clone().unwrap();
                            self.scan.set.insert(p.clone());
                            let text = format!("{}{}:\"", if self.scan.first { "" } else { "," }, dump_str(&p));
                            self.args(&mut out, text);
                            self.scan.first = false;
                            self.scan.ss = Ss::Str;
                            self.scan.val_started = false;
                        } else {
                            self.scan.ss = Ss::Raw;
                        }
                    } else if stripped.starts_with(FUNC_END) {
                        self.scan.sp += FUNC_END.len();
                        self.scan.ss = Ss::FunctionDone;
                    } else {
                        return out;
                    }
                }
                Ss::Str => {
                    let mut rest = rest;
                    if !self.scan.val_started {
                        if rest.is_empty() {
                            return out;
                        }
                        if rest.starts_with('\n') {
                            self.scan.sp += 1;
                            rest = &rest[1..];
                        }
                        self.scan.val_started = true;
                        self.scan.vstart = self.scan.sp;
                    }
                    let closer = self.scan.closer.clone();
                    let has_close = rest.contains(PARAM_END) || closer.as_deref().is_some_and(|c| rest.contains(c));
                    let mut end = if has_close {
                        param_end(&buf[self.scan.vstart..], self.final_, self.scan.pname.as_deref(), true, true, self.scan.names.as_ref(), closer.as_deref())
                    } else {
                        -1
                    };
                    if end >= 0 {
                        end -= (self.scan.sp - self.scan.vstart) as i64;
                    }
                    if end >= 0 {
                        let end = end as usize;
                        let mut value = &rest[..end];
                        if let Some(v) = value.strip_suffix('\n') {
                            value = v;
                        }
                        let dumped = dump_str(value);
                        self.args(&mut out, format!("{}\"", &dumped[1..dumped.len() - 1]));
                        self.scan.sp += end + close_len(rest, end, closer.as_deref());
                        self.scan.ss = Ss::Between;
                        continue;
                    }
                    let mut safe = if end == -2 {
                        let mut ks = vec![rest.find(PARAM_END)];
                        if let Some(c) = &closer {
                            ks.push(rest.find(c.as_str()));
                        }
                        ks.into_iter().flatten().min().unwrap_or(0)
                    } else {
                        let tags: Vec<&str> = match &closer {
                            Some(c) => vec![PARAM_END, c.as_str()],
                            None => vec![PARAM_END],
                        };
                        rest.len() - Self::hold_len(rest, &tags)
                    };
                    if safe > 0 && rest.as_bytes()[safe - 1] == b'\n' {
                        safe -= 1;
                    }
                    if safe > 0 {
                        let dumped = dump_str(&rest[..safe]);
                        self.args(&mut out, dumped[1..dumped.len() - 1].to_string());
                        self.scan.sp += safe;
                    }
                    return out;
                }
                Ss::Raw => {
                    let declared = self.scan.raw_pname.as_ref().and_then(|p| self.scan.declared_of(p).cloned());
                    let reopen = declared.is_none() || declares(declared.as_ref(), "string");
                    let end = param_end(rest, self.final_, self.scan.pname.as_deref(), true, reopen, self.scan.names.as_ref(), self.scan.closer.as_deref());
                    if end < 0 {
                        return out;
                    }
                    let end = end as usize;
                    let mut value = &rest[..end];
                    if let Some(v) = value.strip_prefix('\n') {
                        value = v;
                    }
                    if let Some(v) = value.strip_suffix('\n') {
                        value = v;
                    }
                    if let Some(p) = self.scan.raw_pname.clone() {
                        if let Coerced::Val(v) = coerce_value(value, declared.as_ref(), &mut Vec::new()) {
                            self.scan.set.insert(p.clone());
                            self.scan.hold(&p, v);
                        }
                    }
                    self.scan.sp += end + close_len(rest, end, self.scan.closer.as_deref());
                    self.scan.ss = Ss::Between;
                }
                Ss::FunctionDone | Ss::Done => return out,
            }
        }
    }

    /// `_close_scan`: close the streamed JSON once the call's boundary is confirmed.
    fn close_scan(&mut self) -> Vec<Ev> {
        let mut out = Vec::new();
        if self.scan.call.is_none() || self.scan.ss == Ss::Done {
            return out;
        }
        let mut tail = String::new();
        if self.scan.ss == Ss::Str {
            tail.push('"');
        } else if self.scan.ss == Ss::Raw {
            if let Some(p) = self.scan.raw_pname.clone() {
                let text = strip_nl(&self.buf[self.scan.sp.min(self.buf.len())..]).to_string();
                self.scan.hold(&p, Value::String(text));
            }
        }
        let mut held: Vec<(String, Value)> = std::mem::take(&mut self.scan.held);
        if self.recover && self.scan.first {
            let map: Map<String, Value> = held.iter().cloned().collect();
            let props: Map<String, Value> = Map::new();
            let declared_has_arguments = self.scan.declared.iter().any(|(k, _)| k == "arguments");
            let _ = props;
            if map.len() == 1 && map.get("arguments").is_some_and(Value::is_object) && !declared_has_arguments {
                if let Some(Value::Object(inner)) = map.get("arguments") {
                    held = inner.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
                }
            }
        }
        for (k, v) in held {
            tail.push_str(&format!("{}{}:{}", if self.scan.first { "" } else { "," }, dump_str(&k), py_dumps(&v)));
            self.scan.first = false;
        }
        tail.push('}');
        self.args(&mut out, tail);
        self.scan.ss = Ss::Done;
        out
    }
}

/// `s.strip("\n")`
fn strip_nl(s: &str) -> &str {
    s.trim_matches('\n')
}

/// What a whole turn came to.
pub struct Whole {
    pub content: String,
    pub reasoning: String,
    pub calls: Vec<Call>,
    pub unread: usize,
    pub notes: usize,
    /// stream_tools: calls announced (name, arguments so far) that never finished
    pub announced: Vec<(String, String)>,
}

/// The text of a whole turn through the parser. `finish`: how the turn ended. `PARSE_CHUNK=n` feeds it n characters at a time (the
/// server feeds a token at a time: the result must not depend on it); `PARSE_STREAM=1` is the server's stream_tools mode.
pub fn parse_whole(text: &str, tools: &[Value], thinking: bool, finish: &str) -> Whole {
    let mut p = Parser::new(thinking, tools, true, true, false);
    let stream = std::env::var("PARSE_STREAM").is_ok_and(|v| v == "1");
    if stream {
        p = p.streaming();
    }
    let chunk: usize = std::env::var("PARSE_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let mut events = Vec::new();
    if chunk == 0 {
        events.extend(p.feed(text));
    } else {
        let chars: Vec<char> = text.chars().collect();
        for piece in chars.chunks(chunk) {
            events.extend(p.feed(&piece.iter().collect::<String>()));
        }
    }
    events.extend(p.finish(Some(finish)));
    let mut w = Whole { content: String::new(), reasoning: String::new(), calls: Vec::new(), unread: p.unread, notes: p.notes.len(), announced: Vec::new() };
    let mut started: Vec<(String, String, String)> = Vec::new();
    for e in events {
        match e {
            Ev::Content(t) => w.content.push_str(&t),
            Ev::Reasoning(t) => w.reasoning.push_str(&t),
            Ev::ToolStart { id, name } => started.push((id, name, String::new())),
            Ev::ToolArgs { id, text } => {
                if let Some(s) = started.iter_mut().find(|s| s.0 == id) {
                    s.2.push_str(&text);
                }
            }
            Ev::Call(c) => {
                started.retain(|s| s.0 != c.id);
                w.calls.push(c);
            }
        }
    }
    w.announced = started.into_iter().map(|(_, n, a)| (n, a)).collect();
    w
}
