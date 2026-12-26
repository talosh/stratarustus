//! Exercise HTTP/1.1 in process over a duplex pipe, with a real child process but no sockets or GPUs.
use super::*;
use tokio::io::{AsyncReadExt, AsyncWriteExt, DuplexStream};
use tokio::time::timeout;

const MOCK: &str = r#"
set -eu
printf 'INFO engine=mock\nREADY 16 stop\n'
stopped=0
while read -r cmd max rest; do
    test "$cmd" = GEN
    ids=${rest##* }
    case "$ids" in
        1) printf 'T 11\nT 12\nDONE 2 1 1 1 length 0 0 %s 0 0\n' "$stopped" ;;
        2) printf 'T 13\n'
           read -r stop
           test "$stop" = STOP
           stopped=1
           printf 'DONE 1 1 1 1 cancel 0 0 0 0 0\n' ;;
        3) exit 1 ;;
        *) exit 2 ;;
    esac
done
"#;

const NORMAL: &str = r#"{"prompt_ids":[1],"max_tokens":2}"#;
const STREAM: &str = r#"{"prompt_ids":[1],"max_tokens":2,"stream":true}"#;

async fn request(api: &Api, method: &str, path: &str, auth: &str, body: &str) -> DuplexStream {
    let (mut client, server) = tokio::io::duplex(4096);
    tokio::spawn(serve_connection(api.clone(), server));
    client
        .write_all(
            format!(
                "{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\
                 {auth}Content-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .as_bytes(),
        )
        .await
        .unwrap();
    client
}

async fn read_request(api: &Api, method: &str, path: &str, auth: &str, body: &str) -> String {
    let mut client = request(api, method, path, auth, body).await;
    let mut response = String::new();
    client.read_to_string(&mut response).await.unwrap();
    response
}

async fn generate_request(api: &Api, body: &str) -> String {
    const BEARER: &str = "Authorization: Bearer test-only-key\r\n";
    read_request(api, "POST", "/internal/generate", BEARER, body).await
}

#[tokio::test]
async fn http_and_engine_protocol() {
    timeout(Duration::from_secs(10), exercise()).await.unwrap();
}

async fn exercise() {
    let (api, _worker) = start_api(
        "smoke".into(),
        "test-only-key".into(),
        &"sh".into(),
        &["-c".into(), MOCK.into()],
        None, false,
    )
    .await
    .unwrap();
    let response = read_request(&api, "GET", "/health", "", "").await;
    assert!(response.starts_with("HTTP/1.1 200") && response.contains(r#""max_context":16"#));
    let response = read_request(&api, "GET", "/v1/models", "", "").await;
    assert!(response.starts_with("HTTP/1.1 401"));
    let response = read_request(
        &api,
        "GET",
        "/v1/models/smoke",
        "x-api-key: test-only-key\r\n",
        "",
    )
    .await;
    assert!(response.starts_with("HTTP/1.1 200") && response.contains(r#""id":"smoke""#));
    assert!(response.contains(r#""reasoning_efforts":["off","low","high","xhigh"]"#) && response.contains(r#""thinking_off":true"#));
    let response = generate_request(&api, r#"{"prompt_ids":[1],"max_tokens":16}"#).await;
    assert!(response.starts_with("HTTP/1.1 400"));
    let response = generate_request(&api, NORMAL).await;
    assert!(response.starts_with("HTTP/1.1 200") && response.contains(r#""token_ids":[11,12]"#));
    let response = generate_request(&api, STREAM).await;
    assert!(response.contains("text/event-stream") && response.contains(r#""type":"done""#));
    assert_eq!(response.matches(r#""type":"token""#).count(), 2);

    let mut client = request(
        &api,
        "POST",
        "/internal/generate",
        "Authorization: Bearer test-only-key\r\n",
        r#"{"prompt_ids":[2],"max_tokens":2,"stream":true}"#,
    )
    .await;
    let mut output = Vec::new();
    while !output.windows(7).any(|bytes| bytes == b"\"id\":13") {
        output.push(client.read_u8().await.unwrap());
    }
    assert!(generate_request(&api, NORMAL)
        .await
        .starts_with("HTTP/1.1 429"));
    drop(client);
    let response = loop {
        let response = generate_request(&api, NORMAL).await;
        if !response.starts_with("HTTP/1.1 429") {
            break response;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    };
    assert!(response.starts_with("HTTP/1.1 200") && response.contains(r#""reused_tokens":1"#));

    let response = generate_request(&api, r#"{"prompt_ids":[3],"max_tokens":2}"#).await;
    assert!(response.starts_with("HTTP/1.1 502"));
    let response = read_request(&api, "GET", "/health", "", "").await;
    assert!(response.starts_with("HTTP/1.1 503"));
    assert!(generate_request(&api, NORMAL)
        .await
        .starts_with("HTTP/1.1 503"));
}

#[tokio::test]
async fn child_is_restarted_after_failure() {
    let (api, _worker) = start_api(
        "smoke".into(),
        "test-only-key".into(),
        &"sh".into(),
        &["-c".into(), MOCK.into()],
        Some(Duration::from_millis(100)), false,
    )
    .await
    .unwrap();
    let failed = generate_request(&api, r#"{"prompt_ids":[3],"max_tokens":2}"#).await;
    assert!(failed.starts_with("HTTP/1.1 502"));
    assert!(read_request(&api, "GET", "/health", "", "")
        .await
        .starts_with("HTTP/1.1 503"));
    timeout(Duration::from_secs(3), async {
        while !api.loaded() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    assert!(generate_request(&api, NORMAL)
        .await
        .starts_with("HTTP/1.1 200"));
}

#[tokio::test]
#[ignore = "requires STRATA_API_TOKENIZER pointing to the Q6 pack tokenizer directory"]
async fn chat_http_with_q6_tokenizer() {
    timeout(Duration::from_secs(20), exercise_chat())
        .await
        .unwrap();
}

async fn exercise_chat() {
    const CHAT_MOCK: &str = r#"
set -eu
printf 'READY 2048 stop\n'
while read -r line; do
    case "$line" in STOP) continue ;; GEN\ *) ;; *) exit 2 ;; esac
    case "$line" in *" 248045,"*) ;; *) exit 3 ;; esac
    case "$line" in
        "GEN 31 "*)
            for id in 7730 31626 248069 15666 10838 100 103 498 48964 60; do
                printf 'T %s\n' "$id"
            done
            read -r stop
            test "$stop" = STOP
            printf 'DONE 10 23 1 1 cancel 0 0 12 0 0\n'
            ;;
        "GEN 32 "*)
            for id in 248069 248058 198 27 1628 28 20377 29 198 27 15704 28 8656 29 198 57590 198 510 15704 29 198 510 1628 29 198 248059 248046; do
                printf 'T %s\n' "$id"
            done
            printf 'DONE 26 78 1 1 stop 0 0 0 0 0\n'
            ;;
        "GEN 33 "*)
            case "$line" in *" logprobs=2 logit_bias=7730:-100 "*) ;; *) exit 5 ;; esac
            printf 'T 248069\nLP -1\nT 15666\nLP -0.5 15666:-0.5 57590:-1.5\nT 248046\nLP -0.25\nDONE 3 23 1 1 stop 0 0 0 0 0\n'
            ;;
        *) exit 4 ;;
    esac
done
"#;
    let (mut api, _worker) = start_api(
        "smoke".into(),
        "test-only-key".into(),
        &"sh".into(),
        &["-c".into(), CHAT_MOCK.into()],
        None, false,
    )
    .await
    .unwrap();
    let pack = env::var_os("STRATA_API_TOKENIZER").unwrap();
    api.tokenizer = Some(Arc::new(
        tokenizer::Tokenizer::load(std::path::Path::new(&pack)).unwrap(),
    ));
    const AUTH: &str = "Authorization: Bearer test-only-key\r\n";
    const PATH: &str = "/v1/chat/completions";
    let body = r#"{"model":"smoke","messages":[{"role":"user","content":"Hi"}],"max_tokens":31,"temperature":0,"stop":" [STOP]"}"#;
    let reply = read_request(&api, "POST", PATH, AUTH, body).await;
    let json: Value = serde_json::from_str(reply.split_once("\r\n\r\n").unwrap().1).unwrap();
    assert_eq!(json["choices"][0]["message"]["content"], "Answer 🧪");
    assert_eq!(
        json["choices"][0]["message"]["reasoning_content"],
        "Our reasoning"
    );
    assert_eq!(json["choices"][0]["finish_reason"], "stop");
    assert_eq!(json["usage"]["prompt_tokens_details"]["cached_tokens"], 12);

    let body = r#"{"model":"smoke","messages":[{"role":"user","content":"Look it up"}],"temperature":0,"max_tokens":32,"stream":true,"stream_options":{"include_usage":true},"tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]}"#;
    let reply = read_request(&api, "POST", PATH, AUTH, body).await;
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    assert!(
        reply.contains(r#""arguments":"{\"city\":\"Paris\"}""#),
        "{reply}"
    );
    assert!(reply.contains(r#""finish_reason":"tool_calls""#));
    assert!(reply.contains(r#""completion_tokens":26"#));
    assert!(reply.contains("data: [DONE]\n\n"));
    assert!(!reply.contains("<|im_end|>"));
    let body = r#"{"messages":[{"role":"user","content":"Hi"}],"max_tokens":33,"temperature":0,
                   "logprobs":true,"top_logprobs":2,"logit_bias":{"7730":-100}}"#;
    let reply = read_request(&api, "POST", PATH, AUTH, body).await;
    let json: Value = serde_json::from_str(reply.split_once("\r\n\r\n").unwrap().1).unwrap();
    let entry = &json["choices"][0]["logprobs"]["content"][0];
    assert_eq!(entry["token"], "Answer");
    assert_eq!(entry["logprob"], -0.5);
    assert_eq!(entry["top_logprobs"][1]["token"], "Paris");
}

#[tokio::test]
async fn shutdown_reaps_an_active_engine() {
    let (api, worker) = start_api(
        "smoke".into(),
        "test-only-key".into(),
        &"sh".into(),
        &["-c".into(), MOCK.into()],
        Some(Duration::from_millis(100)), false,
    )
    .await
    .unwrap();
    let mut client = request(
        &api,
        "POST",
        "/internal/generate",
        "Authorization: Bearer test-only-key\r\n",
        r#"{"prompt_ids":[2],"max_tokens":2,"stream":true}"#,
    )
    .await;
    timeout(Duration::from_secs(3), async {
        let mut output = Vec::new();
        while !output.windows(7).any(|bytes| bytes == b"\"id\":13") {
            output.push(client.read_u8().await.unwrap());
        }
        api.shutdown.send_replace(true);
        worker.await.unwrap();
    })
    .await
    .unwrap();
    assert!(!api.loaded());
}

// The chat route with seamless: needs the real Qwen4 tokenizer files (STRATA_API_TOKENIZER); skipped without them.
const MOCK_CHAT: &str = r#"
set -eu
printf 'INFO engine=mock\nREADY 147456 stop\n'
while read -r cmd rest; do
    printf '%s\n' "$rest" | awk '{print $NF}' >> "$MOCK_GENS"
    printf 'T 248046\nDONE 1 1 1 1 stop 0 0 0 0 0\n'
done
"#;

fn chat_message(i: usize) -> serde_json::Value {
    let role = if i % 2 == 0 { "user" } else { "assistant" };
    serde_json::json!({"role": role, "content": format!("message number {i} with some words to tokenize")})
}

async fn chat(api: &Api, extra: &str, body: serde_json::Value) -> String {
    let body = body.to_string();
    let (mut client, server) = tokio::io::duplex(1 << 16);
    tokio::spawn(serve_connection(api.clone(), server));
    client
        .write_all(
            format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nAuthorization: Bearer test-only-key\r\n{extra}Content-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .as_bytes(),
        )
        .await
        .unwrap();
    let mut response = String::new();
    client.read_to_string(&mut response).await.unwrap();
    response
}

#[tokio::test]
async fn chat_with_seamless_whole_and_tail_give_the_same_prompt() {
    let Some(tokenizer) = std::env::var_os("STRATA_API_TOKENIZER") else {
        eprintln!("skipped: STRATA_API_TOKENIZER is not set");
        return;
    };
    let gens = std::env::temp_dir().join(format!("strata-api-gens-{}", std::process::id()));
    std::env::set_var("MOCK_GENS", &gens);
    let _ = std::fs::remove_file(&gens);
    let (mut api, _worker) =
        start_api("smoke".into(), "test-only-key".into(), &"sh".into(), &["-c".into(), MOCK_CHAT.into()], None, false).await.unwrap();
    api.tokenizer = Some(Arc::new(tokenizer::Tokenizer::load(std::path::Path::new(&tokenizer)).unwrap()));
    let history: Vec<serde_json::Value> = (0..30).map(chat_message).collect();
    // a record that replaces the first 20 messages by a memory
    let normalised = normalize::normalize(&serde_json::json!({"messages": history})).unwrap();
    let key = normalize::chain(&normalised[..20], b"").pop().unwrap();
    let record: seamless::Record = serde_json::from_value(serde_json::json!({
        "key": key, "k": 20, "strip_to": 0, "created": 1.0,
        "replacement": [{"role": "user", "content": "[Working memory carried over] the first twenty messages were about words."}]
    }))
    .unwrap();
    api.seamless = Some(Arc::new(seamless::Seamless::with_records(vec![record], 3)));
    let opt_in = "X-Strata-Seamless: 1\r\n";

    let whole = chat(&api, opt_in, serde_json::json!({"model": "smoke", "messages": history, "max_tokens": 4})).await;
    assert!(whole.starts_with("HTTP/1.1 200"), "{whole}");
    let lower = whole.to_lowercase();
    assert!(lower.contains(&format!("x-strata-seamless: compacted; replaced=20; prompt=")) && lower.contains(&format!("base={key}")), "{whole}");
    assert!(lower.contains(&format!("x-strata-context: {}\r\n", api.reported_context())), "{whole}");
    let tail = chat(&api, opt_in, serde_json::json!({"model": "smoke", "messages": history[20..], "max_tokens": 4, "strata_base": {"key": key, "k": 20}})).await;
    assert!(tail.starts_with("HTTP/1.1 200"), "{tail}");
    let header = |r: &str| r.lines().find(|l| l.to_lowercase().starts_with("x-strata-seamless")).unwrap().to_lowercase();
    assert_eq!(header(&whole), header(&tail));
    let sent: Vec<String> = std::fs::read_to_string(&gens).unwrap().lines().map(str::to_string).collect();
    assert_eq!(sent.len(), 2);
    assert_eq!(sent[0], sent[1], "the engine got different prompts for the whole history and for the tail");

    let lost = chat(&api, opt_in, serde_json::json!({"model": "smoke", "messages": history[20..], "strata_base": {"key": "f".repeat(64), "k": 20}})).await;
    assert!(lost.starts_with("HTTP/1.1 409") && lost.contains("strata_base_unknown"), "{lost}");
    let off = chat(&api, "", serde_json::json!({"model": "smoke", "messages": history[20..], "strata_base": {"key": key, "k": 20}})).await;
    assert!(off.starts_with("HTTP/1.1 409"), "{off}");
    // response_format is served since T089: this mock's reply is not JSON, and the client is told so
    let format = chat(&api, "", serde_json::json!({"model": "smoke", "messages": history, "response_format": {"type": "json_object"}})).await;
    assert!(format.starts_with("HTTP/1.1 502") && format.contains("structured_output_failed"), "{format}");
    let _ = std::fs::remove_file(&gens);
}

/// A mock of the engine that also speaks the background-job lines (bench/serve/mock_jobs_engine.py): the commands written through
/// `Api::bg` reach it, and its job lines come back on `Api::job_lines`, whether the engine is idle or a reply is being read.
#[tokio::test]
async fn job_lines_pass_through_while_idle_and_while_generating() {
    let mock = concat!(env!("CARGO_MANIFEST_DIR"), "/../../bench/serve/mock_jobs_engine.py");
    let (api, _worker) = start_api("smoke".into(), "test-only-key".into(), &"python3".into(), &[mock.into(), "--serve".into()], None, false)
        .await
        .unwrap();
    let mut lines = api.job_lines.lock().unwrap().take().unwrap();
    // idle: a prefill job answers with JACK, JP and JDONE
    api.bg.send("JOB t1 prefill 1,2,3,4".into()).unwrap();
    let mut got = Vec::new();
    while !got.iter().any(|l: &String| l.starts_with("JDONE t1")) {
        got.push(timeout(Duration::from_secs(5), lines.recv()).await.unwrap().unwrap());
    }
    assert_eq!(got.first().map(String::as_str), Some("JACK t1"));
    assert!(got.iter().any(|l| l.starts_with("JP t1 4 4")), "{got:?}");
    // a generation job's tokens, then the same during a foreground reply: the reply is not disturbed and no job line is lost
    api.bg.send("JOB t2 gen 200 temperature=0.6 5,6,7".into()).unwrap();
    let reply = generate_request(&api, r#"{"prompt_ids":[1,2,3],"max_tokens":4}"#).await;
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    let mut tokens = 0;
    loop {
        let l = timeout(Duration::from_secs(5), lines.recv()).await.unwrap().unwrap();
        if l.starts_with("JT t2 ") {
            tokens += 1;
        }
        if l.starts_with("JDONE t2 ") {
            assert!(l.ends_with(" stop"), "{l}");
            break;
        }
    }
    assert!(tokens > 10, "the memory's tokens arrived ({tokens})");
    // the engine generation counter starts at 1
    assert_eq!(api.engine_gen.load(std::sync::atomic::Ordering::Acquire), 1);
}
