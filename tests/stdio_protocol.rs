//! End-to-end stdio protocol tests for the `rag-server-mcp` binary.
//!
//! These drive the real binary over NDJSON on stdin/stdout — the same
//! transport Goose uses — so the stateless MCP 2026-07-28 dispatch path,
//! the legacy stateful handshake, and the stdin hardening invariants are
//! all exercised against the shipped code path rather than an in-process
//! stand-in.

use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

const RESPONSE_TIMEOUT: Duration = Duration::from_secs(30);

/// 1 MiB cap enforced by `read_stdin_line` in `main.rs`.
const MAX_REQUEST_LINE_BYTES: usize = 1024 * 1024;

static NEXT_DB: AtomicU64 = AtomicU64::new(0);

/// Repo resources dir (`tokenizer.json` + `extensions/vec0.so`).
///
/// Pinned explicitly so the tests don't depend on where the server binary
/// was compiled from — e.g. a `cargo package` verification build embeds
/// the packaged crate copy as `CARGO_MANIFEST_DIR`, which has no gitignored
/// `vec0.so` and would otherwise fail at startup.
fn resources_dir() -> String {
    format!("{}/resources", env!("CARGO_MANIFEST_DIR"))
}

struct Server {
    child: Child,
    stdin: Option<ChildStdin>,
    responses: Receiver<String>,
    stderr: Arc<Mutex<String>>,
    stderr_handle: Option<thread::JoinHandle<()>>,
    db_path: PathBuf,
}

impl Server {
    fn start() -> Self {
        let exe = env!("CARGO_BIN_EXE_rag-server-mcp");
        let id = NEXT_DB.fetch_add(1, Ordering::Relaxed);
        let db_path = std::env::temp_dir().join(format!(
            "rag-server-mcp-stdio-test-{}-{id}.db",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&db_path);

        let mut child = Command::new(exe)
            .env("RAG_DB_PATH", &db_path)
            .env("RAG_RESOURCES_DIR", resources_dir())
            .env("RUST_LOG", "rag_server_mcp=info")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn rag-server-mcp");

        let stdin = child.stdin.take().expect("stdin piped");
        let stdout = child.stdout.take().expect("stdout piped");
        let stderr = child.stderr.take().expect("stderr piped");

        let (tx, responses) = channel();
        thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let Ok(line) = line else { break };
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        let stderr_buf = Arc::new(Mutex::new(String::new()));
        let stderr_buf_thread = Arc::clone(&stderr_buf);
        let stderr_handle = thread::spawn(move || {
            for line in BufReader::new(stderr).lines() {
                let Ok(line) = line else { break };
                if let Ok(mut buf) = stderr_buf_thread.lock() {
                    buf.push_str(&line);
                    buf.push('\n');
                }
            }
        });

        Self {
            child,
            stdin: Some(stdin),
            responses,
            stderr: stderr_buf,
            stderr_handle: Some(stderr_handle),
            db_path,
        }
    }

    fn stderr_snapshot(&self) -> String {
        self.stderr.lock().map_or_default(|buf| buf.clone())
    }

    fn send_raw(&mut self, bytes: &[u8]) {
        let stdin = self.stdin.as_mut().expect("stdin open");
        stdin.write_all(bytes).expect("write request bytes");
        stdin.write_all(b"\n").expect("write newline");
        stdin.flush().expect("flush stdin");
    }

    fn send(&mut self, value: &Value) {
        self.send_raw(value.to_string().as_bytes());
    }

    /// Read the next stdout line and parse it as JSON-RPC. Any non-JSON
    /// byte on stdout is a protocol violation and fails the test.
    fn recv(&self) -> Value {
        let line = match self.responses.recv_timeout(RESPONSE_TIMEOUT) {
            Ok(line) => line,
            Err(RecvTimeoutError::Timeout) => panic!(
                "timed out waiting for a JSON-RPC frame; stderr so far:\n{}",
                self.stderr_snapshot()
            ),
            Err(RecvTimeoutError::Disconnected) => {
                // The server exited before answering (e.g. startup error).
                // Give the stderr reader a moment to drain the final lines.
                thread::sleep(Duration::from_millis(50));
                panic!(
                    "server closed stdout before responding; stderr:\n{}",
                    self.stderr_snapshot()
                );
            }
        };
        serde_json::from_str(&line)
            .unwrap_or_else(|e| panic!("stdout line is not JSON ({e}): {line:?}"))
    }

    /// Close stdin (clean EOF shutdown), assert a zero exit status, and
    /// return everything the server logged on stderr.
    fn shutdown(mut self) -> String {
        drop(self.stdin.take());
        let status = self.child.wait().expect("wait for server");
        assert!(
            status.success(),
            "server exited with {status}; stderr:\n{}",
            self.stderr_snapshot()
        );
        self.stderr_handle
            .take()
            .expect("stderr handle")
            .join()
            .expect("stderr reader thread");
        let stderr = self.stderr_snapshot();
        for suffix in ["", "-wal", "-shm"] {
            let _ = std::fs::remove_file(format!("{}{suffix}", self.db_path.display()));
        }
        stderr
    }
}

fn request(id: u64, method: &str) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "method": method })
}

fn tool_has_name(tools: &Value, name: &str) -> bool {
    tools
        .as_array()
        .is_some_and(|list| list.iter().any(|tool| tool["name"].as_str() == Some(name)))
}

#[test]
fn stateless_probe_works_without_initialize() {
    let mut server = Server::start();

    // tools/list as the very first message — no initialize handshake.
    server.send(&request(1, "tools/list"));
    let list = server.recv();
    assert_eq!(list["id"], 1);
    assert!(
        tool_has_name(&list["result"]["tools"], "query"),
        "tools/list missing `query`: {list}"
    );

    // server/discover (MCP 2026-07-28): a DiscoverResult — `resultType`
    // plus a `supportedVersions` list, with server identity in `_meta`.
    // Answering with the initialize shape breaks typed clients.
    server.send(&request(2, "server/discover"));
    let discover = server.recv();
    assert_eq!(discover["id"], 2);
    assert_eq!(discover["result"]["resultType"], "complete");
    assert_eq!(
        discover["result"]["supportedVersions"],
        json!(["2026-07-28"])
    );
    assert_eq!(discover["result"]["capabilities"], json!({ "tools": {} }));
    assert!(discover["result"].get("protocolVersion").is_none());
    let server_info = &discover["result"]["_meta"]["io.modelcontextprotocol/serverInfo"];
    assert_eq!(server_info["name"], "rag-server-mcp");
    assert_eq!(server_info["version"], env!("CARGO_PKG_VERSION"));

    // ping.
    server.send(&request(3, "ping"));
    let pong = server.recv();
    assert_eq!(pong["id"], 3);
    assert_eq!(pong["result"], json!({}));

    // tools/call as an immediate follow-up — no initialize anywhere.
    server.send(&json!({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "tools/call",
        "params": { "name": "list_collections", "arguments": {} }
    }));
    let call = server.recv();
    assert_eq!(call["id"], 4);
    assert!(call["error"].is_null(), "unexpected error: {call}");
    assert!(
        call["result"]["content"][0]["text"].is_string(),
        "expected text content: {call}"
    );

    let stderr = server.shutdown();
    assert!(
        stderr.contains("listening on stdio"),
        "expected startup log on stderr, got: {stderr:?}"
    );
}

#[test]
fn legacy_stateful_handshake_still_works() {
    let mut server = Server::start();

    server.send(&json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": { "name": "legacy-client", "version": "1.0.0" }
        }
    }));
    let init = server.recv();
    assert_eq!(init["id"], 1);
    assert_eq!(init["result"]["protocolVersion"], "2025-06-18");
    assert_eq!(init["result"]["capabilities"], json!({ "tools": {} }));
    assert_eq!(init["result"]["serverInfo"]["name"], "rag-server-mcp");
    assert_eq!(
        init["result"]["serverInfo"]["version"],
        env!("CARGO_PKG_VERSION")
    );

    // Notification: must not produce a frame, so the ping response is the
    // very next stdout line.
    server.send(&json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }));
    server.send(&request(2, "tools/list"));
    let list = server.recv();
    assert_eq!(list["id"], 2);
    assert!(tool_has_name(&list["result"]["tools"], "query"));

    server.send(&json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": { "name": "list_collections", "arguments": {} }
    }));
    let call = server.recv();
    assert_eq!(call["id"], 3);
    assert!(call["error"].is_null(), "unexpected error: {call}");

    server.shutdown();
}

#[test]
fn malformed_input_recovers_and_notifications_stay_silent() {
    let mut server = Server::start();

    // Invalid UTF-8 request line → -32700 with id null.
    server.send_raw(b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"\xff\xfe\"}");
    let bad_utf8 = server.recv();
    assert_eq!(bad_utf8["id"], Value::Null);
    assert_eq!(bad_utf8["error"]["code"], -32700);

    // Oversized line (1 MiB cap + 1 byte) → -32700, line drained.
    let huge = vec![b'a'; MAX_REQUEST_LINE_BYTES + 1];
    server.send_raw(&huge);
    let too_long = server.recv();
    assert_eq!(too_long["id"], Value::Null);
    assert_eq!(too_long["error"]["code"], -32700);

    // Notifications emit nothing on stdout; the ping proves it.
    server.send(&json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }));
    server.send(&json!({
        "jsonrpc": "2.0",
        "method": "notifications/cancelled",
        "params": { "requestId": 99 }
    }));
    server.send(&json!({ "jsonrpc": "2.0", "method": "notifications/progress" }));
    server.send(&request(7, "ping"));
    let pong = server.recv();
    assert_eq!(pong["id"], 7);
    assert_eq!(pong["result"], json!({}));

    // Still healthy after malformed input.
    server.send(&request(8, "tools/list"));
    let list = server.recv();
    assert_eq!(list["id"], 8);
    assert!(tool_has_name(&list["result"]["tools"], "query"));

    server.shutdown();
}

#[test]
fn params_meta_is_accepted_over_stdio() {
    let mut server = Server::start();

    server.send(&json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list",
        "params": {
            "_meta": {
                "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                "io.modelcontextprotocol/clientCapabilities": { "tools": {} },
                "io.modelcontextprotocol/clientInfo": { "name": "goose", "version": "1.64.0" },
                "traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
            }
        }
    }));
    let list = server.recv();
    assert_eq!(list["id"], 1);
    assert!(tool_has_name(&list["result"]["tools"], "query"));

    server.send(&json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "_meta": {
                "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                "io.modelcontextprotocol/clientInfo": { "name": "goose", "version": "1.64.0" }
            },
            "name": "list_collections",
            "arguments": {
                "_meta": { "custom/trace": "abc" }
            }
        }
    }));
    let call = server.recv();
    assert_eq!(call["id"], 2);
    assert!(call["error"].is_null(), "unexpected error: {call}");

    server.shutdown();
}
