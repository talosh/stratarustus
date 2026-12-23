// Tool-call markup that is no call: the port of `dead_markup_tail`, `markup_names` and `closest_declared` (serve/server_parts/core.py). The reply says what
// was wrong with it (`strata_rejected_tool_calls`, `strata_unread_tool_markup`). The Python server's one retry of such a reply (`ToolMarkupHold`) is not
// here because it never runs for this model: it is armed only for a server without a model family (`self.family is None`), and Qwen4 has one.
use crate::mini_re::py_space;
use serde_json::{json, Value};

const CALL: &str = "<tool_call>";
const CALL_END: &str = "</tool_call>";
const FUNC: &str = "<function=";
const FUNC_END: &str = "</function>";

fn line_start(before: &str) -> bool {
    let head = before.trim_end_matches([' ', '\t']);
    head.is_empty() || head.ends_with('\n')
}

fn last_at_line_start(text: &str, tag: &str) -> Option<usize> {
    text.match_indices(tag).map(|(i, _)| i).filter(|i| line_start(&text[..*i])).last()
}

/// The markup `text` ends in: where its run of blocks starts, and "cut_off" or "unreadable".
pub fn dead_tail(text: &str) -> Option<(usize, &'static str)> {
    let s = text.trim_end_matches(py_space);
    let (mut found, mut end) = (None, s.len());
    loop {
        let part = &s[..end];
        let (whole, bare) = (last_at_line_start(part, CALL), last_at_line_start(part, FUNC));
        let is_bare = bare.is_some_and(|b| whole.is_none_or(|w| b > w && part[w..b].contains(CALL_END)));
        let Some(i) = (if is_bare { bare } else { whole }) else { break };
        let (body, closer) = (&part[i..], if is_bare { FUNC_END } else { CALL_END });
        let closed = body.find(closer);
        if closed.is_some_and(|k| !body[k + closer.len()..].trim_matches(py_space).is_empty()) {
            break; // the block closed and text follows it
        }
        let reason = match found {
            None if closed.is_some() || body.ends_with(FUNC_END) => "unreadable",
            None => "cut_off",
            Some(_) if closed.is_none() => break, // an unclosed block before the last one: the run starts after it
            Some((_, r)) => r,
        };
        found = Some((i, reason));
        end = part[..i].trim_end_matches(py_space).len();
    }
    found.filter(|(start, _)| s[..*start].matches("```").count() % 2 == 0)
}

/// The names written in `<function=NAME>` openers, and in JSON calls.
pub fn names(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for (i, _) in text.match_indices(FUNC) {
        let rest = &text[i + FUNC.len()..];
        if let Some(end) = rest.find(['<', '>', '\n']).filter(|e| *e > 0 && rest.as_bytes()[*e] == b'>') {
            out.push(rest[..end].trim_matches(py_space).into());
        }
    }
    let json_call = crate::mini_re::Re::new("<tool_call>\\s*\\{[^{}]*?\"name\"\\s*:\\s*\"([^\"\\\\\n]+)\"", "S");
    for (i, _) in text.match_indices(CALL) {
        if let Some((a, b)) = json_call.match_at(text, i).and_then(|m| m[1]) {
            let name = text[a..b].trim_matches(py_space);
            if !name.is_empty() && !out.iter().any(|n| n == name) {
                out.push(name.into());
            }
        }
    }
    out
}

/// `difflib.SequenceMatcher(None, a, b).ratio()` (names are short: no junk heuristic).
fn ratio(a: &[char], b: &[char]) -> f64 {
    fn matched(a: &[char], b: &[char]) -> usize {
        let (mut best, mut at) = (0, (0, 0));
        let mut before = vec![0usize; b.len() + 1];
        for i in 0..a.len() {
            let mut row = vec![0usize; b.len() + 1];
            for j in 0..b.len() {
                if a[i] == b[j] {
                    row[j + 1] = before[j] + 1;
                    if row[j + 1] > best {
                        (best, at) = (row[j + 1], (i + 1 - row[j + 1], j + 1 - row[j + 1]));
                    }
                }
            }
            before = row;
        }
        if best == 0 {
            return 0;
        }
        best + matched(&a[..at.0], &b[..at.1]) + matched(&a[at.0 + best..], &b[at.1 + best..])
    }
    match a.len() + b.len() {
        0 => 1.0,
        n => 2.0 * matched(a, b) as f64 / n as f64,
    }
}

/// `closest_declared`: the declared tool an undeclared name comes closest to; only a hint, never called.
pub fn closest<'a>(name: &str, declared: &'a [String]) -> Option<&'a str> {
    let norm = |s: &str| s.to_lowercase().chars().filter(|c| !matches!(c, '_' | '-' | '.') && !py_space(*c)).collect::<String>();
    let n = norm(name);
    if name.is_empty() {
        return None;
    }
    let inside: Vec<&String> = declared.iter().filter(|d| Some(norm(d)).is_some_and(|d| !d.is_empty() && (n.contains(&d) || d.contains(&n)))).collect();
    if let [one] = inside[..] {
        return Some(one);
    }
    let word: Vec<char> = name.to_lowercase().chars().collect();
    let scored = declared.iter().map(|d| d.to_lowercase()).map(|d| (ratio(&d.chars().collect::<Vec<_>>(), &word), d)).filter(|(r, _)| *r >= 0.75);
    let best = scored.max_by(|a, b| a.partial_cmp(b).expect("no NaN"))?.1;
    declared.iter().find(|d| d.to_lowercase() == best).map(String::as_str)
}

/// `strata_rejected_tool_calls`: the names the model called that the request did not declare.
pub fn rejected(unread: &[String], declared: &[String]) -> Vec<Value> {
    unread
        .iter()
        .map(|name| match closest(name, declared) {
            Some(near) => json!({"name": name, "reason": "undeclared", "closest_declared": near}),
            None => json!({"name": name, "reason": "undeclared"}),
        })
        .collect()
}

/// `strata_unread_tool_markup` for the text of the reply: it ends in markup that is no call and that `rejected` does not name already.
pub fn unread_tail(text: &str, rejected: &[Value]) -> Option<Value> {
    let (start, reason) = dead_tail(text)?;
    let named = names(&text[start..]);
    (!rejected.iter().any(|e| named.iter().any(|n| e["name"] == **n))).then(|| json!({"reason": reason, "chars": text.chars().count() - text[..start].chars().count()}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reply_that_ends_in_markup() {
        assert_eq!(dead_tail("Hi.\n<tool_call>\n<function=a>\n"), Some((4, "cut_off")));
        assert_eq!(dead_tail("<tool_call>x</tool_call>\n<tool_call>y</tool_call>\n"), Some((0, "unreadable")));
        assert_eq!(dead_tail("<function=a>x</function>"), Some((0, "unreadable")));
        for alive in ["<tool_call>x</tool_call> and more", "say <tool_call>", "```\n<tool_call>x", "plain"] {
            assert_eq!(dead_tail(alive), None, "{alive}");
        }
        assert_eq!(names("<function=a> <tool_call>\n{\"name\": \"b\"}"), ["a", "b"]);
    }

    #[test]
    fn the_closest_declared_name() {
        let d: Vec<String> = ["read", "write_file", "search"].map(String::from).into();
        assert_eq!(closest("read_file", &d), Some("read"));
        assert_eq!(closest("serach", &d), Some("search")); // ratio 0.83
        assert_eq!(closest("banana", &d), None);
    }
}
