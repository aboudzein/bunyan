//! End-to-end tests for the feature-gated `bunyan-mnemonic-mcp` JSON-RPC 2.0 server.
//!
//! Covers both in-process `McpServer::serve` protocol verification and full
//! subprocess stdio execution (`initialize` -> `tools/list` -> save -> link ->
//! due -> review -> shutdown -> reopen SQLite persistence check).

use std::io::{BufRead, BufReader, Cursor, Write};
use std::process::{Command, Stdio};

use bunyan_mnemonic::mcp::McpServer;
use bunyan_mnemonic::{ScopeId, SqliteStore};
use serde_json::{Value, json};

struct TempDirGuard {
    dir: std::path::PathBuf,
}

impl TempDirGuard {
    fn new(label: &str) -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir =
            std::env::temp_dir().join(format!("bunyan-mcp-{label}-{}-{nanos}", std::process::id()));
        Self { dir }
    }

    fn db_path(&self) -> std::path::PathBuf {
        self.dir.join("sub").join("mnemonic.db")
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn send_call(id: i64, name: &str, arguments: &Value) -> String {
    serde_json::to_string(&json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "tools/call",
        "params": {
            "name": name,
            "arguments": arguments,
        }
    }))
    .unwrap()
}

fn decode_tool_payload(resp: &Value) -> Value {
    assert_eq!(resp["result"]["isError"], Value::Bool(false), "resp={resp}");
    let text = resp["result"]["content"][0]["text"]
        .as_str()
        .expect("tool text content");
    serde_json::from_str(text).expect("valid tool JSON payload")
}

fn build_in_process_requests(t0: i64) -> String {
    let requests = [
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "protocolVersion": "2025-03-26", "clientInfo": { "name": "test" } }
        })
        .to_string(),
        json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }).to_string(),
        json!({ "jsonrpc": "2.0", "id": 2, "method": "ping" }).to_string(),
        json!({ "jsonrpc": "2.0", "id": 3, "method": "tools/list" }).to_string(),
        send_call(
            4,
            "mnemonic_save_concept",
            &json!({
                "id": "dual-write",
                "title": "Dual-Write Problem",
                "intuition": "Updating two independent stores without a shared commit protocol leaves partial crashes inconsistent.",
                "where_it_breaks": "Crash between DB commit and broker publish.",
                "topics": ["distributed"],
                "sources": [{ "uri": "ddia://ch11", "excerpt": "Dual writes are unsafe." }],
                "now_unix_secs": t0
            }),
        ),
        send_call(
            5,
            "mnemonic_save_concept",
            &json!({
                "id": "outbox",
                "title": "Transactional Outbox",
                "intuition": "Persist domain state and event record inside one local ACID transaction, then relay asynchronously.",
                "where_it_breaks": "Relay delivers at-least-once so consumers must deduplicate.",
                "topics": ["distributed", "storage"],
                "now_unix_secs": t0
            }),
        ),
        send_call(
            6,
            "mnemonic_link_concepts",
            &json!({
                "from": "outbox",
                "to": "dual-write",
                "kind": "requires",
                "rationale": "Understanding outbox presupposes knowing why dual writes fail.",
                "now_unix_secs": t0
            }),
        ),
        send_call(
            7,
            "mnemonic_search",
            &json!({
                "query": "ACID",
                "topic": "storage",
                "now_unix_secs": t0
            }),
        ),
        send_call(
            8,
            "mnemonic_due",
            &json!({ "limit": 5, "now_unix_secs": t0 }),
        ),
        send_call(
            9,
            "mnemonic_record_review",
            &json!({
                "concept_id": "dual-write",
                "rating": "good",
                "prompt_used": "Under what exact crash does dual-write diverge?",
                "response_summary": "When DB commits and process crashes before broker publish.",
                "reviewed_at_unix_secs": t0
            }),
        ),
        send_call(
            10,
            "mnemonic_neighborhood",
            &json!({
                "concept_id": "dual-write",
                "max_hops": 1,
                "now_unix_secs": t0 + 86_400
            }),
        ),
        "{broken json".to_owned(),
        json!({ "jsonrpc": "2.0", "id": 11, "method": "unknown/method" }).to_string(),
        send_call(12, "nonexistent_tool", &json!({})),
        send_call(
            13,
            "mnemonic_link_concepts",
            &json!({ "from": "outbox", "to": "outbox", "kind": "extends" }),
        ),
        json!({ "jsonrpc": "2.0", "id": 14, "method": "shutdown" }).to_string(),
    ];
    format!("{}\n", requests.join("\n"))
}

#[test]
fn in_process_mcp_protocol_and_all_six_tools() {
    let store = SqliteStore::open_in_memory().expect("open in-memory sqlite");
    let mut server = McpServer::new(store, ScopeId::new("inproc"));
    let input = build_in_process_requests(1_796_100_000);

    let mut out_bytes = Vec::new();
    server
        .serve(Cursor::new(input.as_bytes()), &mut out_bytes)
        .expect("serve completes cleanly");

    let out_str = String::from_utf8(out_bytes).expect("valid utf8");
    let responses: Vec<Value> = out_str
        .lines()
        .map(|l| serde_json::from_str(l).expect("valid JSON line"))
        .collect();

    // 16 lines sent, 1 notification (`notifications/initialized`) produces no response -> 15 lines.
    assert_eq!(responses.len(), 15);
    assert_eq!(responses[0]["result"]["protocolVersion"], "2025-03-26");
    assert_eq!(
        responses[0]["result"]["serverInfo"]["name"],
        "bunyan-mnemonic"
    );
    assert_eq!(responses[1]["id"], 2);
    assert_eq!(responses[1]["result"], json!({}));

    let tools: Vec<&str> = responses[2]["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    assert_eq!(
        tools,
        vec![
            "mnemonic_save_concept",
            "mnemonic_link_concepts",
            "mnemonic_due",
            "mnemonic_record_review",
            "mnemonic_search",
            "mnemonic_neighborhood",
        ]
    );

    let search = decode_tool_payload(&responses[6]);
    assert_eq!(search["total_matches"], 1);
    assert_eq!(search["items"][0]["concept"]["id"], "outbox");

    // `dual-write` has 0 unready prerequisites so it ranks before `outbox`.
    let due = decode_tool_payload(&responses[7]);
    assert_eq!(due["count"], 2);
    assert_eq!(due["items"][0]["queue"]["concept_id"], "dual-write");
    assert_eq!(due["items"][0]["queue"]["prerequisites_ready"], true);
    assert_eq!(due["items"][1]["queue"]["concept_id"], "outbox");
    assert_eq!(due["items"][1]["queue"]["prerequisites_ready"], false);
    assert!(due["items"][0]["suggested_prompt"]["question"].is_string());

    // Initial Good review yields FSRS-5 S_0(Good) = w[2] = 3.173 days.
    let review = decode_tool_payload(&responses[8]);
    let stability = review["state_after"]["stability"].as_f64().unwrap();
    assert!((stability - 3.173).abs() < 1e-6);
    assert_eq!(review["review_count"], 1);

    let hood = decode_tool_payload(&responses[9]);
    assert_eq!(hood["related_concepts"][0]["id"], "outbox");
    assert_eq!(hood["links"].as_array().unwrap().len(), 1);
    assert_eq!(hood["total_reviews"], 1);

    // Error paths: parse error (-32700), method not found (-32601), invalid params (-32602), tool domain error.
    assert_eq!(responses[10]["error"]["code"], -32700);
    assert_eq!(responses[11]["error"]["code"], -32601);
    assert_eq!(responses[12]["error"]["code"], -32602);
    assert_eq!(responses[13]["result"]["isError"], Value::Bool(true));
    assert_eq!(responses[14]["id"], 14);
    assert_eq!(responses[14]["result"], json!({}));
}

fn run_stdio_session(db_path: &std::path::Path, scope: &str, lines: &[String]) -> Vec<Value> {
    let bin = env!("CARGO_BIN_EXE_bunyan-mnemonic-mcp");
    let mut child = Command::new(bin)
        .arg("--db")
        .arg(db_path)
        .arg("--scope")
        .arg(scope)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn bunyan-mnemonic-mcp");

    {
        let mut stdin = child.stdin.take().expect("stdin piped");
        for line in lines {
            writeln!(stdin, "{line}").expect("write request");
        }
        stdin.flush().expect("flush stdin");
    }

    let stdout = child.stdout.take().expect("stdout piped");
    let mut responses = Vec::new();
    for line in BufReader::new(stdout).lines() {
        let line = line.expect("read stdout line");
        let parsed: Value =
            serde_json::from_str(&line).expect("every stdout line must be valid JSON-RPC");
        responses.push(parsed);
    }

    let status = child.wait().expect("wait for mcp process");
    assert!(status.success(), "mcp process exited with {status}");
    responses
}

fn build_session1_requests(t0: i64) -> Vec<String> {
    vec![
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "protocolVersion": "2025-03-26" }
        })
        .to_string(),
        json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }).to_string(),
        json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }).to_string(),
        send_call(
            3,
            "mnemonic_save_concept",
            &json!({
                "id": "wal",
                "title": "Write-Ahead Logging",
                "intuition": "Append mutation records sequentially before modifying B-tree pages.",
                "where_it_breaks": "Fails durability if fsync is skipped or ordered after page overwrite.",
                "topics": ["databases"],
                "now_unix_secs": t0
            }),
        ),
        send_call(
            4,
            "mnemonic_save_concept",
            &json!({
                "id": "checkpoint",
                "title": "WAL Checkpoint",
                "intuition": "Copy committed WAL frames back into the primary database file.",
                "topics": ["databases"],
                "now_unix_secs": t0
            }),
        ),
        send_call(
            5,
            "mnemonic_link_concepts",
            &json!({
                "from": "checkpoint",
                "to": "wal",
                "kind": "requires",
                "rationale": "Checkpointing truncates frames written by WAL.",
                "now_unix_secs": t0
            }),
        ),
        send_call(6, "mnemonic_due", &json!({ "now_unix_secs": t0 })),
        send_call(
            7,
            "mnemonic_record_review",
            &json!({
                "concept_id": "wal",
                "rating": "good",
                "prompt_used": "Why is sequential WAL append crash-safe?",
                "response_summary": "Appending + fsync keeps an atomic redo record before dirtying pages.",
                "reviewed_at_unix_secs": t0
            }),
        ),
        json!({ "jsonrpc": "2.0", "id": 8, "method": "shutdown" }).to_string(),
    ]
}

#[test]
fn stdio_subprocess_end_to_end_and_sqlite_reopen_persistence() {
    let guard = TempDirGuard::new("stdio-e2e");
    let db_path = guard.db_path();
    let t0 = 1_796_100_000_i64;

    // Session 1: initialize -> tools/list -> save -> link -> due -> record_review -> shutdown
    let session1 = build_session1_requests(t0);
    let resp1 = run_stdio_session(&db_path, "study-room", &session1);
    assert_eq!(resp1.len(), 8);
    assert_eq!(resp1[1]["result"]["tools"].as_array().unwrap().len(), 6);
    assert_eq!(
        decode_tool_payload(&resp1[5])["items"][0]["queue"]["concept_id"],
        "wal"
    );
    assert_eq!(decode_tool_payload(&resp1[6])["review_count"], 1);
    assert_eq!(resp1[7]["id"], 8);

    // Session 2: completely fresh process opening the same SQLite file on day +5
    let day5 = t0 + 5 * 86_400;
    let session2 = vec![
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "protocolVersion": "2025-03-26" }
        })
        .to_string(),
        send_call(
            2,
            "mnemonic_neighborhood",
            &json!({ "concept_id": "wal", "max_hops": 1, "now_unix_secs": day5 }),
        ),
        send_call(3, "mnemonic_due", &json!({ "now_unix_secs": day5 })),
        json!({ "jsonrpc": "2.0", "id": 4, "method": "shutdown" }).to_string(),
    ];

    let resp2 = run_stdio_session(&db_path, "study-room", &session2);
    assert_eq!(resp2.len(), 4);

    let hood = decode_tool_payload(&resp2[1]);
    assert_eq!(hood["snapshot"]["concept"]["id"], "wal");
    assert_eq!(hood["snapshot"]["state"]["review_count"], 1);
    assert_eq!(hood["snapshot"]["health"], "Due");
    assert_eq!(hood["related_concepts"][0]["id"], "checkpoint");
    assert_eq!(hood["links"].as_array().unwrap().len(), 1);
    assert_eq!(hood["total_reviews"], 1);

    let due_day5 = decode_tool_payload(&resp2[2]);
    assert_eq!(due_day5["count"], 2);
}
