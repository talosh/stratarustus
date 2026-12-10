//! Exercise HTTP/1.1 in process over a duplex pipe, with a real child process but no sockets or GPUs.
use super::*;
use tokio::io::{AsyncReadExt, AsyncWriteExt, DuplexStream};
use tokio::time::timeout;

const MOCK: &str = r#"
set -eu
printf 'INFO engine=mock\nREADY 16 stop\n'
stopped=0
while read -r cmd max temperature top_p top_k min_p seed ids; do
    test "$cmd" = GEN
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
    let api = start_api(
        "smoke".into(),
        "test-only-key".into(),
        &"sh".into(),
        &["-c".into(), MOCK.into()],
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
