//! Reading a big request body with several threads.
//!
//! A chat that is re-sent whole is tens of megabytes of JSON, nearly all of it the `messages` array. `serde_json::from_slice` reads that at about 400 MB/s on
//! one thread (158 ms for 66 MB). Here one pass over the bytes finds where each element of the top-level `messages` array starts and ends (a scan that
//! only follows strings, escapes and brackets, 8-16 bytes at a time), the elements are read by `serde_json` on several threads, and the document is put
//! together again in the order it was written.
//!
//! The result is what `serde_json::from_slice(body)` gives, or an error where that gives one: every piece is read by `serde_json` (so every byte of the
//! text is checked by it), and the scan itself checks the punctuation between the pieces (`{` `:` `,` `]` `}`), so a document that is not JSON is never
//! accepted. A body this does not understand (no `messages` array at the top level, a duplicate `messages` key, anything odd) goes to `from_slice`.
use serde_json::{Map, Value};

/// Bodies under this size are read by `from_slice` straight away: the threads would cost more than they save. `STRATA_API_SPLIT_FROM=<bytes>` changes it
/// (the checks run with 1, so that every request they send goes the long way).
const SPLIT_FROM: usize = 1 << 20;

fn split_from() -> usize {
    static FROM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *FROM.get_or_init(|| std::env::var("STRATA_API_SPLIT_FROM").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(SPLIT_FROM))
}
/// An element of the array this size or smaller is not worth a thread of its own: the work is cut into this many bytes at least.
const CHUNK_MIN: usize = 256 << 10;

pub fn parse(body: &[u8]) -> Result<Value, serde_json::Error> {
    if body.len() >= split_from() {
        if let Some(value) = split(body) {
            return Ok(value);
        }
    }
    serde_json::from_slice(body)
}

fn skip_ws(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\n' | b'\r') {
        i += 1;
    }
    i
}

/// Index just past the string that starts at `b[i] == b'"'`, or None when it does not end. Escapes are skipped (the content is checked by serde_json later).
fn string_end(b: &[u8], i: usize) -> Option<usize> {
    let mut j = i + 1;
    loop {
        // the next quote or backslash, 16 bytes at a time (SSE2: part of x86-64, not an AVX instruction)
        j = next_quote_or_backslash(b, j)?;
        if b[j] == b'"' {
            return Some(j + 1);
        }
        j += 2; // a backslash and the byte it escapes
        if j > b.len() {
            return None;
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn next_quote_or_backslash(b: &[u8], mut j: usize) -> Option<usize> {
    use std::arch::x86_64::*;
    // SAFETY: SSE2 is always there on x86-64; every load is of 16 bytes inside `b`.
    unsafe {
        let quote = _mm_set1_epi8(b'"' as i8);
        let slash = _mm_set1_epi8(b'\\' as i8);
        while j + 16 <= b.len() {
            let chunk = _mm_loadu_si128(b.as_ptr().add(j) as *const __m128i);
            let hit = _mm_or_si128(_mm_cmpeq_epi8(chunk, quote), _mm_cmpeq_epi8(chunk, slash));
            let mask = _mm_movemask_epi8(hit) as u32;
            if mask != 0 {
                return Some(j + mask.trailing_zeros() as usize);
            }
            j += 16;
        }
    }
    b[j.min(b.len())..].iter().position(|c| *c == b'"' || *c == b'\\').map(|p| j + p)
}

#[cfg(not(target_arch = "x86_64"))]
fn next_quote_or_backslash(b: &[u8], j: usize) -> Option<usize> {
    b[j.min(b.len())..].iter().position(|c| *c == b'"' || *c == b'\\').map(|p| j + p)
}

/// Index just past the value that starts at `b[i]`: a string, an object or array (counting brackets, strings skipped), or a bare word (number, true, false,
/// null: up to the next `,` `}` `]` or space). None when it does not end. The value's content is not checked here.
fn value_end(b: &[u8], i: usize) -> Option<usize> {
    match *b.get(i)? {
        b'"' => string_end(b, i),
        b'{' | b'[' => {
            let mut depth = 0usize;
            let mut j = i;
            while j < b.len() {
                match b[j] {
                    b'"' => j = string_end(b, j)? - 1,
                    b'{' | b'[' => depth += 1,
                    b'}' | b']' => {
                        depth -= 1;
                        if depth == 0 {
                            return Some(j + 1);
                        }
                    }
                    _ => {}
                }
                j += 1;
            }
            None
        }
        b',' | b'}' | b']' | b':' => None,
        _ => {
            let mut j = i;
            while j < b.len() && !matches!(b[j], b',' | b'}' | b']' | b' ' | b'\t' | b'\n' | b'\r') {
                j += 1;
            }
            Some(j)
        }
    }
}

fn split(b: &[u8]) -> Option<Value> {
    let mut i = skip_ws(b, 0);
    if b.get(i) != Some(&b'{') {
        return None;
    }
    i = skip_ws(b, i + 1);
    let mut object = Map::new();
    let mut elements: Option<Vec<(usize, usize)>> = None;
    let mut slot = 0usize; // where `messages` sits among the keys, to put it back
    let mut keys = 0usize;
    if b.get(i) == Some(&b'}') {
        return None; // an empty object: nothing to split
    }
    loop {
        // "key"
        if b.get(i) != Some(&b'"') {
            return None;
        }
        let key_end = string_end(b, i)?;
        let key: String = serde_json::from_slice(&b[i..key_end]).ok()?;
        i = skip_ws(b, key_end);
        if b.get(i) != Some(&b':') {
            return None;
        }
        i = skip_ws(b, i + 1);
        if key == "messages" {
            if elements.is_some() || b.get(i) != Some(&b'[') {
                return None; // twice, or not an array: let serde_json decide
            }
            // the array's elements
            let mut spans = Vec::new();
            i = skip_ws(b, i + 1);
            if b.get(i) != Some(&b']') {
                loop {
                    let end = value_end(b, i)?;
                    spans.push((i, end));
                    i = skip_ws(b, end);
                    match b.get(i) {
                        Some(b',') => i = skip_ws(b, i + 1),
                        Some(b']') => break,
                        _ => return None,
                    }
                }
            }
            i += 1; // the ]
            elements = Some(spans);
            slot = keys;
            object.insert(key, Value::Null); // its place; filled in below
        } else {
            let end = value_end(b, i)?;
            let value: Value = serde_json::from_slice(&b[i..end]).ok()?;
            object.insert(key, value);
            i = end;
        }
        keys += 1;
        i = skip_ws(b, i);
        match b.get(i) {
            Some(b',') => i = skip_ws(b, i + 1),
            Some(b'}') => {
                i += 1;
                break;
            }
            _ => return None,
        }
    }
    if skip_ws(b, i) != b.len() {
        return None;
    }
    let spans = elements?;
    let _ = slot;
    // cut the elements into pieces of about the same number of bytes, one thread each
    let total: usize = spans.iter().map(|(s, e)| e - s).sum();
    let workers = std::thread::available_parallelism().map_or(1, |p| p.get()).min(12).min((total / CHUNK_MIN).max(1));
    let per = total / workers + 1;
    let mut pieces: Vec<&[(usize, usize)]> = Vec::new();
    let (mut from, mut bytes) = (0usize, 0usize);
    for (n, (s, e)) in spans.iter().enumerate() {
        bytes += e - s;
        if bytes >= per && pieces.len() + 1 < workers {
            pieces.push(&spans[from..=n]);
            from = n + 1;
            bytes = 0;
        }
    }
    pieces.push(&spans[from..]);
    let parsed: Vec<Option<Vec<Value>>> = std::thread::scope(|scope| {
        let handles: Vec<_> = pieces
            .iter()
            .map(|piece| {
                scope.spawn(move || {
                    let mut out = Vec::with_capacity(piece.len());
                    for (s, e) in piece.iter() {
                        out.push(serde_json::from_slice::<Value>(&b[*s..*e]).ok()?);
                    }
                    Some(out)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().ok().flatten()).collect()
    });
    let mut messages = Vec::with_capacity(spans.len());
    for part in parsed {
        messages.extend(part?);
    }
    object.insert("messages".into(), Value::Array(messages));
    Some(Value::Object(object))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn same(text: &str) {
        let a = serde_json::from_slice::<Value>(text.as_bytes());
        let b = split(text.as_bytes());
        match (a, b) {
            (Ok(a), Some(b)) => assert_eq!(a, b, "{text}"),
            (Ok(_), None) => {} // not understood: parse() would use serde_json
            (Err(_), Some(_)) => panic!("accepted a document serde_json refuses: {text}"),
            (Err(_), None) => {}
        }
    }

    #[test]
    fn equals_serde_json_on_good_and_bad_documents() {
        let message = r#"{"role":"user","content":"a \"quoted\" \\ text }]{ é 🧪","n":[1,2.5e3,-0,true,null,{"x":[[]]}]}"#;
        let docs = [
            format!(r#"{{"model":"m","messages":[{message},{message}],"tools":[{{"a":1}}],"stream":true}}"#),
            format!(r#"{{ "messages" : [ {message} , {message} ] , "z" : "}}]" }}"#),
            format!(r#"{{"a":1,"messages":[{message}]}}"#),
            format!(r#"{{"messages":[{message}],"a":{{"messages":[1]}}}}"#),
            r#"{"messages":[]}"#.to_string(),
            r#"{"messages":[1,"two",[3],{"four":4},null,true,5.5]}"#.to_string(),
            // not JSON
            format!(r#"{{"messages":[{message} {message}]}}"#),
            format!(r#"{{"messages":[{message},,{message}]}}"#),
            format!(r#"{{"messages":[{message},]}}"#),
            format!(r#"{{"messages":[{message}]"#),
            format!(r#"{{"messages":[{message}]}} x"#),
            format!(r#"{{"messages" [{message}]}}"#),
            format!(r#"{{"messages":[{message}] "a":1}}"#),
            format!(r#"{{"messages":[{message}],"a":}}"#),
            format!(r#"{{"messages":[{message}],"a" 1}}"#),
            format!(r#"{{"messages":[{{"a":1}}}}]}}"#),
            r#"{"messages":[{"a":"unterminated}]}"#.to_string(),
            r#"{"messages":[{"a":1}],"messages":[2]}"#.to_string(),
            r#"{"messages":{"a":1}}"#.to_string(),
            r#"[1,2]"#.to_string(),
            r#"{"messages":[tru]}"#.to_string(),
            r#"{"messages":[01]}"#.to_string(),
        ];
        for doc in docs {
            same(&doc);
        }
    }

    #[test]
    fn many_elements_over_several_threads_keep_their_order() {
        let mut text = String::from(r#"{"model":"m","messages":["#);
        for n in 0..40_000 {
            if n > 0 {
                text.push(',');
            }
            text.push_str(&format!(r#"{{"role":"user","content":"message number {n} {}","i":{n}}}"#, "x".repeat(n % 50)));
        }
        text.push_str(r#"],"tail":[1,2,3]}"#);
        assert!(text.len() > SPLIT_FROM);
        let a: Value = serde_json::from_slice(text.as_bytes()).unwrap();
        let b = parse(text.as_bytes()).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.as_object().unwrap().keys().collect::<Vec<_>>(), b.as_object().unwrap().keys().collect::<Vec<_>>());
    }

    #[test]
    fn mutated_documents_never_get_through_when_serde_json_refuses_them() {
        let base = r#"{"model":"m","messages":[{"role":"user","content":"hi \"there\" \\"},{"role":"assistant","content":null,"tool_calls":[{"id":"c","function":{"name":"f","arguments":"{}"}}]}],"tools":[],"n":1}"#;
        let bytes = base.as_bytes();
        let mut seed = 0x2545F4914F6CDD1Du64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..20_000 {
            let mut doc = bytes.to_vec();
            for _ in 0..(1 + next() % 3) {
                let at = (next() as usize) % doc.len();
                match next() % 3 {
                    0 => doc[at] = b"{}[],:\" \\x1"[(next() as usize) % 11],
                    1 => {
                        doc.remove(at);
                    }
                    _ => doc.insert(at, b"{}[],:\"\\"[(next() as usize) % 8]),
                }
            }
            if let Ok(text) = std::str::from_utf8(&doc) {
                same(text);
            }
        }
    }
}
