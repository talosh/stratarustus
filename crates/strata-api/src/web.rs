// Who may talk to this server from a browser, and the web page's files: the Python server's Host check (DNS rebinding), its Origin rules for pages of
// other sites, the CORS headers of `cors_origins`, and `serve/web` (serve/server_parts/http_api.py, serve/webfiles.py). The rules of a run config come in
// through the environment (`runconfig`): STRATA_ALLOWED_HOSTS, STRATA_API_TRUSTED_ORIGINS, STRATA_API_CORS_ORIGINS, STRATA_API_WEB.
use hyper::header::{HeaderMap, HeaderValue, CONTENT_TYPE};
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

const LOOPBACK_NAMES: [&str; 3] = ["localhost", "127.0.0.1", "::1"];

#[derive(Default, Debug)]
pub struct Rules {
    any_host: bool,
    names: Vec<String>,
    trusted: Vec<String>,
    cors: Vec<String>,
}

/// The name in a Host header or an origin's `host[:port]`: "Example.com:8080" -> "example.com", "[::1]:8095" -> "::1"; "" when malformed.
fn host_name(value: &str) -> String {
    let v = value.trim().to_lowercase();
    let digits = |p: &str| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit());
    if let Some(rest) = v.strip_prefix('[') {
        return match rest.split_once(']') {
            Some((name, rest)) if rest.is_empty() || rest.strip_prefix(':').is_some_and(digits) => name.into(),
            _ => String::new(),
        };
    }
    let mut v = v.as_str();
    match v.matches(':').count() {
        0 => {}
        1 => {
            let (name, port) = v.split_once(':').unwrap();
            if !digits(port) {
                return String::new();
            }
            v = name;
        }
        _ => return v.into(), // a bare IPv6 address (a config entry)
    }
    let v = v.trim_end_matches('.');
    if !v.is_empty() && v.chars().all(|c| c.is_alphanumeric() || "-._".contains(c)) { v.into() } else { String::new() }
}

/// `allowed_hosts`: host names, "*" or ".example.com" (it and every name below it); a scheme, port or path is dropped.
pub fn allowed_hosts(items: &[String]) -> Result<Vec<String>, String> {
    let mut out: Vec<String> = Vec::new();
    for raw in items {
        let mut x = raw.trim().to_lowercase();
        if x != "*" {
            let rest = x.split_once("://").map_or(x.as_str(), |p| p.1).split('/').next().unwrap_or("").to_string();
            let dot = rest.starts_with('.');
            let name = host_name(if dot { &rest[1..] } else { &rest });
            if name.is_empty() {
                return Err(format!("allowed_hosts: '{raw}' is not a host name like strata.example.com"));
            }
            x = if dot { format!(".{name}") } else { name };
        }
        if !out.contains(&x) {
            out.push(x);
        }
    }
    Ok(out)
}

/// A config's origin list: `scheme://host[:port]`, no path; "*" only where `wildcard` allows it. A wrong entry stops the start.
pub fn origins(items: &[String], key: &str, wildcard: bool) -> Result<Vec<String>, String> {
    items
        .iter()
        .map(|x| {
            let x = x.trim().trim_end_matches('/');
            if x == "*" && wildcard {
                return Ok(x.to_string());
            }
            match x.split_once("://") {
                Some(("http" | "https", rest)) if !rest.is_empty() && !rest.contains(['/', '*']) => Ok(x.to_string()),
                _ => Err(format!("{key}: '{x}' is not an origin like https://chat.example.com{}", if wildcard { "" } else { " (no wildcards here)" })),
            }
        })
        .collect()
}

fn list(name: &str) -> Vec<String> {
    std::env::var(name).unwrap_or_default().split(',').filter(|x| !x.trim().is_empty()).map(str::to_string).collect()
}

impl Rules {
    pub fn new(bind: &str, hosts: &[String], trusted: &[String], cors: &[String]) -> Result<Rules, String> {
        let hosts = allowed_hosts(hosts)?;
        let trusted = origins(trusted, "trusted_origins", false)?;
        let mut names: Vec<String> = LOOPBACK_NAMES.iter().map(|n| n.to_string()).collect();
        let bind = host_name(bind);
        if !LOOPBACK_NAMES.contains(&bind.as_str()) {
            if let Ok(pc) = std::fs::read_to_string("/proc/sys/kernel/hostname") {
                let pc = pc.trim().to_lowercase();
                names.extend([format!("{pc}.local"), pc]);
            }
            names.push("host.docker.internal".into());
        }
        if !bind.is_empty() && bind != "0.0.0.0" && bind != "::" {
            names.push(bind);
        }
        names.extend(hosts.iter().filter(|h| *h != "*").cloned());
        names.extend(trusted.iter().map(|o| host_name(o.split_once("://").map_or(o, |p| p.1))).filter(|n| !n.is_empty()));
        Ok(Rules { any_host: hosts.iter().any(|h| h == "*"), names, trusted, cors: origins(cors, "cors_origins", true)? })
    }

    pub fn from_env(bind: &str) -> Result<Rules, String> {
        Rules::new(bind, &list("STRATA_ALLOWED_HOSTS"), &list("STRATA_API_TRUSTED_ORIGINS"), &list("STRATA_API_CORS_ORIGINS"))
    }

    fn known(&self, name: &str) -> bool {
        self.names.iter().any(|n| n == name || n.strip_prefix('.').is_some_and(|base| name == base || name.ends_with(n.as_str())))
    }

    /// DNS rebinding: a page of another site whose name points at this address carries that site's name in Host. An IP passes, and no Host at all.
    fn host_allowed(&self, host: &str) -> bool {
        if self.any_host || host.trim().is_empty() {
            return true;
        }
        let name = host_name(host);
        !name.is_empty() && (name.parse::<IpAddr>().is_ok() || name == "localhost" || name.ends_with(".localhost") || self.known(&name))
    }

    /// The Host check of a request without an API key: the message of the 403, or None.
    pub fn refused_host(&self, headers: &HeaderMap) -> Option<String> {
        let host = text(headers, "host")?;
        (!self.host_allowed(&host)).then(|| {
            let shown = crate::chat::py_repr(&host.as_str().into());
            eprintln!("[strata] refused a request for Host {shown}: not a name this server answers to (add it to \"allowed_hosts\" in the config or STRATA_ALLOWED_HOSTS, or set an API key)");
            format!(
                "Host {shown} is not allowed (DNS rebinding protection). Reaching Strata under this name on purpose? Add it to \"allowed_hosts\" in the config \
                 (strata-<model>.json) or to the STRATA_ALLOWED_HOSTS environment variable, or set an API key (\"api_key\"), which turns this check off"
            )
        })
    }

    /// An Origin that may use the model without an API key. No IP passes on trust, nor "null"; an origin of another scheme (an extension, an app) does.
    fn origin_allowed(&self, origin: &str, host: &str) -> bool {
        let origin = origin.trim().trim_end_matches('/');
        if self.trusted.iter().chain(&self.cors).any(|o| o == origin || o == "*") {
            return true;
        }
        let lower = origin.to_lowercase();
        let Some((scheme, rest)) = lower.split_once("://").filter(|p| !p.0.is_empty()) else { return false };
        if scheme != "http" && scheme != "https" || !host.is_empty() && rest == host.trim().to_lowercase() {
            return true;
        }
        let name = host_name(rest);
        !name.is_empty() && (LOOPBACK_NAMES.contains(&name.as_str()) || name.ends_with(".localhost") || self.known(&name))
    }

    /// A `/v1` request of a page of another site, without an API key: the status and message to refuse it with. `body`: a POST, which must say it is JSON.
    pub fn foreign_page(&self, headers: &HeaderMap, body: bool) -> Option<(u16, String)> {
        let origin = text(headers, "origin")?;
        if !self.origin_allowed(&origin, &text(headers, "host").unwrap_or_default()) {
            eprintln!("[strata] refused an API request from the web page '{origin}' (no API key; add its host to \"allowed_hosts\" or its origin to \"cors_origins\" in the config)");
            return Some((403, format!(
                "web pages of {origin} may not use this server without an API key; set \"api_key\", or add the page's host to \"allowed_hosts\" (or its origin to \"cors_origins\") in the config"
            )));
        }
        (body && !is_json(headers)).then(|| (415, "send application/json".into()))
    }

    /// A page of another origin sent this (no Origin: not a browser).
    pub fn foreign_origin(&self, headers: &HeaderMap) -> bool {
        let origin = text(headers, "origin").unwrap_or_default();
        let origin = origin.trim_end_matches('/');
        !origin.is_empty()
            && origin.split_once("://").map_or(origin, |p| p.1) != text(headers, "host").unwrap_or_default()
            && !self.trusted.iter().any(|t| t == origin)
    }

    /// Settings, the model's state and the like: only JSON (a form cannot send it without a preflight this server never grants), only from the own page.
    pub fn own_page(&self, headers: &HeaderMap, what: &str) -> Option<(u16, String)> {
        if !is_json(headers) {
            return Some((415, "send application/json".into()));
        }
        self.foreign_origin(headers).then(|| (403, format!("{what} only from Strata's own page (or an origin in the config's trusted_origins)")))
    }

    /// The CORS headers of an answer: API paths only, and only for the origins the config lists.
    pub fn cors(&self, path: &str, asked: &HeaderMap, out: &mut HeaderMap) {
        if self.cors.is_empty() || !path.starts_with("/v1/") {
            return;
        }
        let origin = text(asked, "origin").unwrap_or_default();
        let origin = origin.trim_end_matches('/');
        let allow = if self.cors.iter().any(|o| o == "*") {
            "*"
        } else if !origin.is_empty() && self.cors.iter().any(|o| o == origin) {
            out.insert("vary", HeaderValue::from_static("Origin"));
            origin
        } else {
            return;
        };
        if let Ok(allow) = HeaderValue::from_str(allow) {
            out.insert("access-control-allow-origin", allow);
        }
        out.insert("access-control-allow-methods", HeaderValue::from_static("GET, POST, OPTIONS"));
        let names = asked.get("access-control-request-headers").filter(|v| !v.is_empty()).cloned();
        out.insert("access-control-allow-headers", names.unwrap_or(HeaderValue::from_static("Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta")));
        out.insert("access-control-max-age", HeaderValue::from_static("600"));
    }
}

/// A header's value, each byte one character (as Python's http.server reads it).
fn text(headers: &HeaderMap, name: &str) -> Option<String> {
    headers.get(name).map(|v| v.as_bytes().iter().map(|b| *b as char).collect())
}

fn is_json(headers: &HeaderMap) -> bool {
    headers.get(CONTENT_TYPE).is_some_and(|v| v.as_bytes().starts_with(b"application/json"))
}

/// `%2F` and the like in a path.
pub fn unquote(text: &str) -> String {
    let (raw, mut out, mut i) = (text.as_bytes(), Vec::with_capacity(text.len()), 0);
    while i < raw.len() {
        let code = raw.get(i + 1..i + 3).filter(|_| raw[i] == b'%').and_then(|h| std::str::from_utf8(h).ok()).and_then(|h| u8::from_str_radix(h, 16).ok());
        out.push(code.unwrap_or(raw[i]));
        i += if code.is_some() { 3 } else { 1 };
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// `serve/web` of the installation (STRATA_API_WEB); None: this server has no page.
fn dir() -> Option<&'static Path> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| std::env::var_os("STRATA_API_WEB").map(PathBuf::from).filter(|d| d.is_dir())).as_deref()
}

pub struct Asset {
    pub body: Vec<u8>,
    pub kind: &'static str,
    pub headers: &'static [(&'static str, &'static str)],
}

/// A file of the web page by its path (no trailing slash; "" is the page). `None`: not one of the page's paths; `Some(None)`: one, but there is no such file.
/// Only listed names and types are ever opened, and never one outside the page's own folders.
pub fn asset(path: &str) -> Option<Option<Asset>> {
    asset_in(dir(), path)
}

fn asset_in(web: Option<&Path>, path: &str) -> Option<Option<Asset>> {
    const FRESH: &[(&str, &str)] = &[("cache-control", "no-cache")];
    let flat = |name: &str| !name.is_empty() && !name.starts_with('.') && !name.contains(['/', '\\', '\0']);
    let ext = |name: &str| Path::new(name).extension().and_then(|e| e.to_str()).unwrap_or("").to_string();
    let found: Option<(PathBuf, &'static str, &'static [(&'static str, &'static str)])> = if path.is_empty() {
        // the chat's preview is a sandboxed frame; this keeps it from navigating away to a web page
        web.map(|w| (w.join("index.html"), "text/html; charset=utf-8", &[("content-security-policy", "frame-src 'none'")][..]))
    } else if path == "/api-monitor" {
        web.map(|w| (w.join("monitor.html"), "text/html; charset=utf-8", &[][..]))
    } else if let Some(name) = path.strip_prefix("/fonts/") {
        web.filter(|_| flat(name) && name.ends_with(".woff2")).map(|w| (w.join("fonts").join(name), "font/woff2", &[("cache-control", "max-age=86400")][..]))
    } else if let Some(name) = path.strip_prefix("/web/locales/") {
        web.filter(|_| locale(name)).map(|w| (w.join("locales").join(name), "application/json; charset=utf-8", FRESH))
    } else if let Some(name) = path.strip_prefix("/web/vendor/") {
        let kind = match ext(name).as_str() {
            "js" => "text/javascript; charset=utf-8",
            "css" => "text/css; charset=utf-8",
            "woff2" => "font/woff2",
            _ => "",
        };
        let clean = name.starts_with("katex/") && !kind.is_empty() && !name.contains(['\\', ':', '%', '\0']) && !name.contains("..");
        web.filter(|_| clean).and_then(|w| {
            let root = w.join("vendor/katex").canonicalize().ok()?;
            let file = w.join("vendor").join(name).canonicalize().ok()?;
            file.starts_with(&root).then_some((file, kind, FRESH))
        })
    } else if let Some(name) = path.strip_prefix("/web/") {
        let kind = match ext(name).as_str() {
            "css" => "text/css; charset=utf-8",
            "js" => "text/javascript; charset=utf-8",
            "svg" => "image/svg+xml",
            _ => "",
        };
        web.filter(|_| flat(name) && !kind.is_empty()).map(|w| (w.join(name), kind, FRESH))
    } else {
        return None;
    };
    Some(found.and_then(|(file, kind, headers)| Some(Asset { body: std::fs::read(file).ok()?, kind, headers })))
}

/// `de.json`, `pt-BR.json`
fn locale(name: &str) -> bool {
    let Some(stem) = name.strip_suffix(".json") else { return false };
    let (lang, region) = stem.split_once('-').map_or((stem, None), |(l, r)| (l, Some(r)));
    (2..=3).contains(&lang.len()) && lang.bytes().all(|b| b.is_ascii_lowercase()) && region.is_none_or(|r| r.len() == 2 && r.bytes().all(|b| b.is_ascii_uppercase()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn headers(pairs: &[(&'static str, &str)]) -> HeaderMap {
        pairs.iter().map(|(k, v)| (hyper::header::HeaderName::from_static(k), HeaderValue::from_str(v).unwrap())).collect()
    }

    fn rules(hosts: &[&str], trusted: &[&str], cors: &[&str]) -> Rules {
        let v = |x: &[&str]| x.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        Rules::new("127.0.0.1", &v(hosts), &v(trusted), &v(cors)).unwrap()
    }

    #[test]
    fn a_rebinding_name_is_refused_and_an_address_is_not() {
        let r = rules(&[".example.com"], &["https://chat.site.org"], &[]);
        for ok in ["127.0.0.1:8080", "[::1]:8080", "localhost", "a.localhost:1", "192.168.1.5", "example.com", "x.example.com:9", "chat.site.org", ""] {
            assert!(r.host_allowed(ok), "{ok}");
        }
        for no in ["evil.com", "notexample.com", "localhost.evil.com", "[::1", "a:b", "evil.com:80x"] {
            assert!(!r.host_allowed(no), "{no}");
        }
        assert!(rules(&["*"], &[], &[]).host_allowed("evil.com"));
    }

    #[test]
    fn only_allowed_pages_use_the_api() {
        let r = rules(&[], &[], &["https://ok.site"]);
        let status = |o: &str, kind: &str| r.foreign_page(&headers(&[("origin", o), ("host", "10.0.0.2:8080"), ("content-type", kind)]), true).map(|x| x.0);
        for ok in ["http://10.0.0.2:8080", "http://localhost:3000", "https://ok.site", "chrome-extension://abc"] {
            assert_eq!(status(ok, "application/json"), None, "{ok}");
        }
        for no in ["null", "", "https://evil.com", "http://10.0.0.2:9999", "https://ok.site.evil.com"] {
            assert_eq!(status(no, "application/json"), Some(403), "{no}");
        }
        assert_eq!(status("http://localhost:3000", "text/plain"), Some(415));
        assert!(r.foreign_page(&headers(&[("content-type", "text/plain")]), true).is_none());
        // changing settings: this server's own page only, whatever cors_origins says
        assert_eq!(r.own_page(&headers(&[("origin", "https://ok.site"), ("content-type", "application/json")]), "x").map(|x| x.0), Some(403));
        assert_eq!(r.own_page(&headers(&[("origin", "http://10.0.0.2:8080"), ("host", "10.0.0.2:8080"), ("content-type", "application/json")]), "x"), None);
    }

    #[test]
    fn a_wrong_rule_stops_the_start() {
        let v = |x: &str| vec![x.to_string()];
        assert!(Rules::new("127.0.0.1", &v("a b"), &[], &[]).is_err());
        assert!(Rules::new("127.0.0.1", &[], &v("*"), &[]).is_err());
        assert!(Rules::new("127.0.0.1", &[], &[], &v("https://a.b/path")).is_err());
    }

    #[test]
    fn the_page_never_leaves_its_folders() {
        let dir = std::env::temp_dir().join(format!("strata-api-web-{}", std::process::id()));
        for (name, text) in [("index.html", "page"), ("app.js", "js"), ("secret.txt", "no"), ("vendor/katex/dist/k.js", "k"), ("vendor/other.js", "no"), ("locales/pt-BR.json", "{}"), ("fonts/a.woff2", "f")] {
            std::fs::create_dir_all(dir.join(name).parent().unwrap()).unwrap();
            std::fs::write(dir.join(name), text).unwrap();
        }
        let got = |p: &str| asset_in(Some(&dir), p).map(|a| a.map(|a| String::from_utf8(a.body).unwrap()));
        assert_eq!(got(""), Some(Some("page".into())));
        assert_eq!(got("/web/app.js"), Some(Some("js".into())));
        assert_eq!(got("/web/vendor/katex/dist/k.js"), Some(Some("k".into())));
        assert_eq!(got("/web/locales/pt-BR.json"), Some(Some("{}".into())));
        assert_eq!(got("/fonts/a.woff2"), Some(Some("f".into())));
        for no in ["/web/secret.txt", "/web/../web/app.js", "/web/vendor/other.js", "/web/vendor/katex/../other.js", "/web/locales/../app.js", "/web/vendor/katex/%2e%2e/x.js", "/fonts/../index.html"] {
            assert_eq!(got(no), Some(None), "{no}");
        }
        assert!(got("/v1/models").is_none());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
