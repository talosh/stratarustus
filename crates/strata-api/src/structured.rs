// JSON response formats (`response_format`, `text.format`): the schema goes into the prompt once, and the answer is checked before it is delivered.
// A port of serve/structured.py. The engine has no grammar decoder: an answer that fails the check is an error, never retried or passed on.
//
// The Python server checks an answer against its JSON schema only where the package `jsonschema` is installed, and otherwise that it is one JSON
// object. Neither production host's environment asks for the package, and this server does the second: the schema is in the prompt, the check is
// "one JSON object, no key twice".
use crate::normalize::py_float;
use serde::de::{Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{json, Map, Value};

/// How the answer of a request with a JSON format is checked.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Check {
    repair_escapes: bool,
}

/// `json.dumps(v, ensure_ascii=False, separators=(",", ":"))`
fn compact(v: &Value, out: &mut String) {
    match v {
        Value::Array(items) => {
            out.push('[');
            for (i, x) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                compact(x, out);
            }
            out.push(']');
        }
        Value::Object(m) => {
            out.push('{');
            for (i, (k, x)) in m.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&crate::normalize::dumps(&Value::String(k.clone()), false));
                out.push(':');
                compact(x, out);
            }
            out.push('}');
        }
        Value::Number(n) if n.is_f64() => out.push_str(&py_float(n.as_f64().unwrap_or(0.0))),
        other => out.push_str(&crate::normalize::dumps(other, false)),
    }
}

/// Every value `node` accepts is a JSON object (`_only_objects`).
fn only_objects(node: &Value, root: &Value, refs: &[&str]) -> bool {
    let Some(o) = node.as_object() else { return false };
    if o.get("type").is_some_and(|t| t == "object") {
        return true;
    }
    if let Some(r) = o.get("$ref").and_then(Value::as_str).filter(|r| r.starts_with('#') && !refs.contains(r)) {
        let mut target = root;
        for part in r[1..].split('/').skip(1) {
            let Some(next) = target.as_object().and_then(|t| t.get(&part.replace("~1", "/").replace("~0", "~"))) else { return false };
            target = next;
        }
        return only_objects(target, root, &[refs, &[r]].concat());
    }
    let branches = |key: &str| o.get(key).and_then(Value::as_array);
    ["anyOf", "oneOf"].iter().any(|k| branches(k).is_some_and(|b| !b.is_empty() && b.iter().all(|x| only_objects(x, root, refs))))
        || branches("allOf").is_some_and(|b| b.iter().any(|x| only_objects(x, root, refs)))
}

fn local_refs(node: &Value) -> bool {
    match node {
        Value::Object(o) => o.iter().all(|(k, v)| !(matches!(k.as_str(), "$ref" | "$dynamicRef") && v.as_str().is_some_and(|r| !r.starts_with('#'))) && local_refs(v)),
        Value::Array(a) => a.iter().all(local_refs),
        _ => true,
    }
}

/// `prepare_format`: the directive goes into the system message of the (normalised) conversation. None: plain text was asked for.
pub fn prepare(format: Option<&Value>, messages: &mut Vec<Value>, with_tools: bool) -> Result<Option<Check>, String> {
    let format = match format {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::Object(o)) => o,
        Some(_) => return Err("response_format must be an object".into()),
    };
    let object = json!({"type": "object"});
    let schema = match format.get("type").and_then(Value::as_str) {
        Some("text") => return Ok(None),
        Some("json_object") => &object,
        Some("json_schema") => {
            let spec = format.get("json_schema").and_then(Value::as_object);
            let schema = spec.and_then(|s| s.get("schema")).filter(|s| s.is_object()).ok_or("response_format.json_schema needs a schema object")?;
            let spec = spec.expect("has a schema");
            if !spec.get("name").and_then(Value::as_str).is_some_and(|n| !n.is_empty()) {
                return Err("response_format.json_schema needs a name".into());
            }
            if spec.get("strict").is_some_and(|s| !s.is_boolean()) {
                return Err("response_format.json_schema.strict must be boolean".into());
            }
            if !only_objects(schema, schema, &[]) {
                return Err("response_format schema must accept only JSON objects at its root (type object, or anyOf/oneOf of object schemas)".into());
            }
            schema
        }
        _ => return Err("response_format.type must be text, json_object or json_schema".into()),
    };
    if !local_refs(schema) {
        return Err("response_format supports only local schema references (#...)".into());
    }
    let mut directive = String::from(
        "OUTPUT FORMAT REQUIREMENT: Return exactly one JSON object matching the JSON Schema below. No Markdown, headings, code fences, commentary, or text \
         outside the JSON. Use every required field, correct types, and only allowed fields. Put all requested writing inside the appropriate JSON string \
         fields.\nJSON Schema:\n",
    );
    compact(schema, &mut directive);
    if with_tools {
        directive.push_str("\nThis applies only to your final answer. To use a tool, call it as usual; the JSON object is what you write once you are done with the tools.");
    }
    match messages.first_mut().filter(|m| m["role"] == "system") {
        Some(first) => match &mut first["content"] {
            Value::Array(parts) => parts.push(json!({"type": "text", "text": directive})),
            content => *content = Value::String(format!("{}\n\n{directive}", content.as_str().unwrap_or(""))),
        },
        None => messages.insert(0, json!({"role": "system", "content": directive})),
    }
    Ok(Some(Check { repair_escapes: format.get("repair_latex_escapes") == Some(&Value::Bool(true)) }))
}

/// `extract_json`: the first JSON object in `text` (inside a code fence when there is one), else the text from its first `{`.
pub fn extract(text: &str) -> &str {
    let mut s = text.trim_matches(crate::mini_re::py_space);
    if s.starts_with("```") {
        if let Some(first) = s.find('\n') {
            if let Some(end) = s[first + 1..].find("```") {
                s = s[first + 1..first + 1 + end].trim_matches(crate::mini_re::py_space);
            }
        }
    }
    let Some(start) = s.find('{') else { return s };
    for (i, _) in s[..start].match_indices('[') {
        if s[i + 1..start].chars().all(|c| c == '[' || crate::mini_re::py_space(c)) {
            return &s[i..];
        }
        let mut values = serde_json::Deserializer::from_str(&s[i..]).into_iter::<Value>();
        if let Some(Ok(Value::Array(_))) = values.next() {
            let end = i + values.byte_offset();
            if end > start {
                return &s[i..end];
            }
        }
    }
    let (mut depth, mut in_string, mut escaped) = (0usize, false, false);
    for (i, b) in s.bytes().enumerate().skip(start) {
        match b {
            _ if escaped => escaped = false,
            b'\\' if in_string => escaped = true,
            b'"' => in_string = !in_string,
            b'{' if !in_string => depth += 1,
            b'}' if !in_string => {
                depth -= 1;
                if depth == 0 {
                    return &s[start..=i];
                }
            }
            _ => {}
        }
    }
    &s[start..]
}

/// `repair_latex_escapes`: every backslash that does not start a valid JSON escape is doubled.
fn repair(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 16);
    let mut rest = text;
    while let Some(at) = rest.find('\\') {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        let next = rest[1..].chars().next();
        let take = match next {
            Some('\\' | '"' | '/' | 'b' | 'f' | 'n' | 'r' | 't') => 2,
            Some('u') if rest.len() >= 6 && rest.as_bytes()[2..6].iter().all(u8::is_ascii_hexdigit) => 6,
            _ => {
                out.push_str("\\\\");
                rest = &rest[1..];
                continue;
            }
        };
        out.push_str(&rest[..take]);
        rest = &rest[take..];
    }
    out + rest
}

/// A JSON value in which no object has a key twice.
struct Unique(Value);

impl<'de> Deserialize<'de> for Unique {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Unique;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a JSON value")
            }
            fn visit_bool<E>(self, v: bool) -> Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_i64<E>(self, v: i64) -> Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_u64<E>(self, v: u64) -> Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_f64<E>(self, v: f64) -> Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_str<E>(self, v: &str) -> Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_unit<E>(self) -> Result<Unique, E> {
                Ok(Unique(Value::Null))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut a: A) -> Result<Unique, A::Error> {
                let mut out = Vec::new();
                while let Some(Unique(v)) = a.next_element()? {
                    out.push(v);
                }
                Ok(Unique(Value::Array(out)))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut a: A) -> Result<Unique, A::Error> {
                let mut out = Map::new();
                while let Some((k, Unique(v))) = a.next_entry::<String, Unique>()? {
                    if out.contains_key(&k) {
                        return Err(serde::de::Error::custom(format!("duplicate JSON key: {k}")));
                    }
                    out.insert(k, v);
                }
                Ok(Unique(Value::Object(out)))
            }
        }
        d.deserialize_any(V)
    }
}

/// `validated_json`: the answer as canonical JSON, or why it is not what was asked for.
pub fn validated(text: &str, check: Check, finish: &str) -> Result<String, String> {
    if finish != "stop" {
        return Err(format!("structured output was incomplete (finish_reason={finish}); increase the output budget"));
    }
    let found = extract(text);
    let value = match serde_json::from_str::<Unique>(found) {
        Ok(v) => v.0,
        Err(why) => match serde_json::from_str::<Unique>(&repair(found)) {
            Ok(v) if check.repair_escapes => {
                println!("[strata] structured output: repaired backslashes that were not valid JSON escapes");
                v.0
            }
            _ => {
                let why = why.to_string();
                // Python names the key alone
                let why = if why.starts_with("duplicate") { why.rsplit_once(" at line").map_or(&*why, |(w, _)| w) } else { &why };
                return Err(format!("model did not return valid JSON: {why}"));
            }
        },
    };
    if !value.is_object() {
        return Err("model output failed the JSON Schema at /: the answer is not a JSON object".into());
    }
    let mut out = String::new();
    compact(&value, &mut out);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_answer_is_one_json_object() {
        let c = Check { repair_escapes: false };
        let ok = |t: &str| validated(t, c, "stop");
        assert_eq!(ok("```json\n{\"a\": 1.0, \"b\": [1, \"x\"]}\n```").unwrap(), r#"{"a":1.0,"b":[1,"x"]}"#);
        assert_eq!(ok("Here: {\"a\": \"}\"} done").unwrap(), r#"{"a":"}"}"#);
        assert!(ok("[{\"a\": 1}]").unwrap_err().contains("not a JSON object"));
        assert!(ok("{\"a\": 1, \"a\": 2}").unwrap_err().contains("duplicate JSON key: a"));
        assert!(ok("no").is_err() && ok("{\"a\": NaN}").is_err() && ok(r#"{"a": "\alpha"}"#).is_err());
        assert_eq!(validated(r#"{"a": "\alpha"}"#, Check { repair_escapes: true }, "stop").unwrap(), r#"{"a":"\\alpha"}"#);
        assert!(validated("{}", c, "length").unwrap_err().contains("finish_reason=length"));
    }

    #[test]
    fn the_schema_goes_into_the_system_message() {
        let mut m = vec![json!({"role": "user", "content": "hi"})];
        let f = json!({"type": "json_schema", "json_schema": {"name": "n", "schema": {"anyOf": [{"$ref": "#/$defs/a"}], "$defs": {"a": {"type": "object"}}}}});
        assert!(prepare(Some(&f), &mut m, false).unwrap().is_some());
        assert!(m[0]["role"] == "system" && m[0]["content"].as_str().unwrap().ends_with(r##"{"anyOf":[{"$ref":"#/$defs/a"}],"$defs":{"a":{"type":"object"}}}"##));
        prepare(Some(&json!({"type": "json_object"})), &mut m, true).unwrap();
        assert_eq!(m.len(), 2);
        for bad in [json!({"type": "json_schema", "json_schema": {"name": "n", "schema": {"type": "array"}}}), json!({"type": "xml"}), json!(3)] {
            assert!(prepare(Some(&bad), &mut m, false).is_err());
        }
    }
}
