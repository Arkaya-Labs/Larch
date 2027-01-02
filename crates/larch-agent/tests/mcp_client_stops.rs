//! The MCP client against servers that misbehave: one that never stops printing, never reads, never
//! ends its list or never finishes starting. A stop, a turn-off or a limit ends each wait, and no
//! error shows a key.
#![cfg(unix)]

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use larch_agent::mcp::client::{Client, McpError, Server, Transport};
use serde_json::json;

/// A stdio server in Python: `HELLO` answers initialize; `body` handles every other message `m`.
fn py(body: &str) -> Transport {
    let head = r#"
import json, sys, time, os
def out(x):
    sys.stdout.write(json.dumps(x) + "\n"); sys.stdout.flush()
def reply(m, r):
    out({"jsonrpc": "2.0", "id": m["id"], "result": r})
while True:
    line = sys.stdin.readline()
    if not line: break
    m = json.loads(line)
    if "id" not in m: continue
    if m["method"] == "initialize":
        reply(m, {"protocolVersion": "2025-11-25", "capabilities": {}, "serverInfo": {"name": "s"}})
        continue
"#;
    let body: String = body.lines().map(|l| format!("    {l}\n")).collect();
    Transport::Stdio {
        command: "python3".into(),
        args: vec!["-c".into(), format!("{head}{body}")],
        env: BTreeMap::new(),
        secret_args: vec![],
    }
}

/// `work` on a thread; its result, or `None` when it has not ended `within`.
fn within<T: Send + 'static>(
    within: Duration,
    work: impl FnOnce() -> T + Send + 'static,
) -> Option<T> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || tx.send(work()));
    rx.recv_timeout(within).ok()
}

/// A server that reports progress 100 times a second and never answers.
const CHATTY: &str = r#"
while True:
    out({"jsonrpc": "2.0", "method": "notifications/message", "params": {"level": "info", "data": "still working"}})
    time.sleep(0.01)
"#;

#[test]
fn stop_ends_a_call_to_a_server_that_keeps_logging() {
    let client = Arc::new(Client::connect(&py(CHATTY), None).unwrap());
    let stop = Arc::new(AtomicBool::new(false));
    let (c, s) = (client.clone(), stop.clone());
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(200));
        s.store(true, Ordering::Relaxed);
    });
    let got = within(Duration::from_secs(10), move || {
        c.call_or_stop("x", &json!({}), &stop)
    });
    assert!(got.is_some(), "10 s after Stop the call still waits");
}

#[test]
fn an_endless_tools_list_ends() {
    let body = r#"reply(m, {"tools": [], "nextCursor": "again"})"#;
    let client = Arc::new(Client::connect(&py(body), None).unwrap());
    let got = within(Duration::from_secs(40), move || {
        client.tools().map(|t| t.len())
    });
    assert!(
        got.is_some(),
        "tools/list never ends: every page is empty and names a next one"
    );
}

#[test]
fn turning_off_a_server_that_is_still_starting_returns() {
    let slow = Transport::Stdio {
        command: "sleep".into(),
        args: vec!["600".into()],
        env: BTreeMap::new(),
        secret_args: vec![],
    };
    let server = Server::new("slow", slow, None);
    let s = server.clone();
    std::thread::spawn(move || s.connect().map(|t| t.len()));
    std::thread::sleep(Duration::from_millis(500));
    let got = within(Duration::from_secs(20), move || server.close());
    assert!(
        got.is_some(),
        "Turn off still waits after 20 s for a server that is starting"
    );
}

#[test]
fn an_error_never_holds_the_urls_key() {
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let t = Transport::Http {
        url: format!("http://127.0.0.1:{port}/mcp?apiKey=SECRET-IN-URL"),
        headers: BTreeMap::new(),
    };
    let e = Client::connect(&t, None).err().unwrap().to_string();
    assert!(!e.contains("SECRET-IN-URL"), "{e}");
}

#[test]
fn an_error_never_holds_a_header_value() {
    let t = Transport::Http {
        url: "http://127.0.0.1:9/mcp".into(),
        // A key pasted with a stray line break or a non-breaking space.
        headers: BTreeMap::from([(
            "Authorization".to_string(),
            "Bearer SECRET-KEY\n".to_string(),
        )]),
    };
    let e = Client::connect(&t, None).err().unwrap().to_string();
    assert!(!e.contains("SECRET-KEY"), "{e}");
}

#[test]
fn a_reply_with_a_null_error_is_its_result() {
    let body = r#"out({"jsonrpc": "2.0", "id": m["id"], "error": None, "result": {"content": [{"type": "text", "text": "fine"}]}})"#;
    let client = Client::connect(&py(body), None).unwrap();
    assert_eq!(client.call("x", &json!({})), Ok(Ok("fine".into())));
}

/// The server stops reading its input while it sends requests of its own: Larch's answers fill the
/// pipe, and the write has no limit.
#[test]
fn a_server_that_does_not_read_cannot_hold_a_call_past_stop() {
    let body = r#"
pad = "p" * 900
for i in range(3000):
    out({"jsonrpc": "2.0", "id": pad + str(i), "method": "ping"})
time.sleep(600)
"#;
    let client = Arc::new(Client::connect(&py(body), None).unwrap());
    let stop = Arc::new(AtomicBool::new(false));
    let s = stop.clone();
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_secs(2));
        s.store(true, Ordering::Relaxed);
    });
    let got = within(Duration::from_secs(15), move || {
        client.call_or_stop("x", &json!({}), &stop).is_err()
    });
    assert!(
        got.is_some(),
        "13 s after Stop the call is still writing to the pipe"
    );
}

#[cfg(target_os = "linux")]
fn rss_mb() -> u64 {
    let s = std::fs::read_to_string("/proc/self/statm").unwrap();
    (s.split(' ').nth(1).unwrap().parse::<u64>().unwrap() * 4096) >> 20
}

#[cfg(target_os = "linux")]
#[test]
fn an_idle_servers_output_does_not_pile_up() {
    // After its tools are listed it prints 200 MB of log lines to stdout; no request is running.
    let body = r#"
reply(m, {"tools": []})
for _ in range(2000):
    sys.stdout.write(("x" * 1000 + "\n") * 100)
sys.stdout.flush()
"#;
    let client = Client::connect(&py(body), None).unwrap();
    client.tools().unwrap();
    let before = rss_mb();
    std::thread::sleep(Duration::from_secs(8));
    let grew = rss_mb().saturating_sub(before);
    assert!(grew < 50, "an idle server's output holds {grew} MB");
}

/// A remote server that takes its time: a stop returns at once, and the next call goes out on a new
/// connection.
#[test]
fn a_stopped_http_call_returns_at_once() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/mcp", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            std::thread::spawn(move || {
                let mut from = BufReader::new(&stream);
                let (mut line, mut length) = (String::new(), 0);
                while from.read_line(&mut line).unwrap_or(0) > 2 {
                    let lower = line.to_ascii_lowercase();
                    if let Some(n) = lower.strip_prefix("content-length:") {
                        length = n.trim().parse().unwrap();
                    }
                    line.clear();
                }
                let mut body = vec![0; length];
                from.read_exact(&mut body).unwrap();
                let m: serde_json::Value = serde_json::from_slice(&body).unwrap();
                if m["params"]["name"] == "slow" {
                    std::thread::sleep(Duration::from_secs(60));
                }
                let result = json!({"protocolVersion": "2025-11-25", "tools": [], "content": []});
                let reply = json!({"jsonrpc": "2.0", "id": m["id"], "result": result}).to_string();
                let _ = write!(
                    &stream,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
                     Connection: close\r\n\r\n{reply}",
                    reply.len()
                );
            });
        }
    });
    let headers = BTreeMap::new();
    let server = Server::new("far", Transport::Http { url, headers }, None);
    server.connect().unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let set = Arc::clone(&stop);
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(300));
        set.store(true, Ordering::Relaxed);
    });
    let started = Instant::now();
    let got = server.call_or_stop("slow", &json!({}), &stop);
    assert_eq!(got, Err(McpError::Cancelled));
    assert_eq!(server.call("quick", &json!({})), Ok(Ok(String::new())));
    assert!(started.elapsed() < Duration::from_secs(20));
}
