//! End-to-end JSON-RPC 2.0 + SQLite persistence tests for `bunyan-compact-mcp`.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

struct McpHarness {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: i64,
}

impl McpHarness {
    fn spawn(db_path: &std::path::Path, scope: &str) -> Self {
        let bin = env!("CARGO_BIN_EXE_bunyan-compact-mcp");
        let mut child = Command::new(bin)
            .arg("--db")
            .arg(db_path)
            .arg("--scope")
            .arg(scope)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn bunyan-compact-mcp");

        let stdin = child.stdin.take().expect("stdin");
        let stdout = BufReader::new(child.stdout.take().expect("stdout"));
        Self {
            child,
            stdin,
            stdout,
            next_id: 1,
        }
    }

    fn request(&mut self, method: &str, params: &Value) -> Value {
        let id = self.next_id;
        self.next_id += 1;
        let payload = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        let line = serde_json::to_string(&payload).expect("serialize request");
        writeln!(self.stdin, "{line}").expect("write request");
        self.stdin.flush().expect("flush request");

        let mut resp_line = String::new();
        let read = self
            .stdout
            .read_line(&mut resp_line)
            .expect("read response");
        assert!(read > 0, "unexpected EOF from MCP server");
        let parsed: Value = serde_json::from_str(&resp_line).expect("valid JSON-RPC response");
        assert_eq!(parsed["id"], json!(id));
        parsed
    }

    fn notify(&mut self, method: &str, params: &Value) {
        let payload = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        });
        let line = serde_json::to_string(&payload).expect("serialize notification");
        writeln!(self.stdin, "{line}").expect("write notification");
        self.stdin.flush().expect("flush notification");
    }

    fn call_tool(&mut self, name: &str, arguments: &Value) -> Value {
        let resp = self.request(
            "tools/call",
            &json!({
                "name": name,
                "arguments": arguments,
            }),
        );
        assert!(resp.get("error").is_none(), "JSON-RPC error: {resp}");
        let result = &resp["result"];
        assert_eq!(result["isError"], json!(false), "tool error: {result}");
        result["structuredContent"].clone()
    }
}

impl Drop for McpHarness {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[expect(clippy::too_many_lines)]
#[test]
fn mcp_server_exposes_six_tools_and_persists_across_restart() {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let db_path = std::env::temp_dir().join(format!("bunyan_compact_mcp_{nonce}.db"));

    let pointer_id: String;
    {
        let mut mcp = McpHarness::spawn(&db_path, "migration-ops");
        let init = mcp.request(
            "initialize",
            &json!({
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": { "name": "test-client", "version": "0.1" }
            }),
        );
        assert_eq!(
            init["result"]["serverInfo"]["name"],
            json!("bunyan-compact-mcp")
        );
        mcp.notify("notifications/initialized", &json!({}));

        let tools = mcp.request("tools/list", &json!({}));
        let names: Vec<String> = tools["result"]["tools"]
            .as_array()
            .expect("tools array")
            .iter()
            .map(|t| t["name"].as_str().unwrap_or("").to_owned())
            .collect();
        assert_eq!(
            names,
            vec![
                "compact_append_item",
                "compact_mark_epistemic",
                "compact_evaluate_trigger",
                "compact_run",
                "compact_page_in",
                "compact_estimate_cache_cost",
            ]
        );

        mcp.call_tool(
            "compact_append_item",
            &json!({
                "item_id": "sys-rule",
                "session_id": "sess-40",
                "kind": "system_rule",
                "content": "Never store plaintext API secrets in checkpoints.",
                "tokens": 60,
                "turn_index": 0,
                "timestamp": "2026-12-05T08:00:00Z"
            }),
        );
        mcp.call_tool(
            "compact_append_item",
            &json!({
                "item_id": "dec-alpha",
                "session_id": "sess-40",
                "kind": "decision",
                "content": "Target Provider-Alpha cluster.",
                "tokens": 80,
                "turn_index": 2,
                "timestamp": "2026-12-05T08:05:00Z"
            }),
        );
        mcp.call_tool(
            "compact_append_item",
            &json!({
                "item_id": "obs-alpha-bench",
                "session_id": "sess-40",
                "kind": "tool_output",
                "content": "Full 5000-token Provider-Alpha throughput trace.",
                "tokens": 5000,
                "turn_index": 4,
                "timestamp": "2026-12-05T08:10:00Z",
                "linked_tasks": ["switch-beta"]
            }),
        );

        let marked = mcp.call_tool(
            "compact_mark_epistemic",
            &json!({
                "item_id": "dec-alpha",
                "epistemic": "superseded",
                "by": "dec-beta"
            }),
        );
        assert_eq!(marked["epistemic"]["state"], json!("superseded"));

        let eval_reset = mcp.call_tool(
            "compact_evaluate_trigger",
            &json!({
                "session_id": "sess-40",
                "current_turn": 22,
                "projected_compact_tokens": 900,
                "remaining_turns": 8,
                "avg_new_tokens_per_turn": 600,
                "wake_packet_tokens": 100,
                "idle_secs": 60
            }),
        );
        assert_eq!(eval_reset["action"], json!("cold_reset_checkpoint"));

        let eval_mask = mcp.call_tool(
            "compact_evaluate_trigger",
            &json!({
                "session_id": "sess-40",
                "current_turn": 22,
                "projected_compact_tokens": 4_500,
                "remaining_turns": 1,
                "avg_new_tokens_per_turn": 200,
                "wake_packet_tokens": 100,
                "idle_secs": 60
            }),
        );
        assert_eq!(eval_mask["action"], json!("mask_in_place"));

        let est = mcp.call_tool(
            "compact_estimate_cache_cost",
            &json!({
                "current_tokens": 60_000,
                "compact_tokens": 6_000,
                "remaining_turns": 10,
                "avg_new_tokens_per_turn": 1_000,
                "wake_packet_tokens": 200,
                "idle_secs": 60
            }),
        );
        assert!((est["cold_reset"]["total_cost_usd"].as_f64().unwrap() - 0.09720).abs() < 1e-6);

        let receipt = mcp.call_tool(
            "compact_run",
            &json!({
                "session_id": "sess-40",
                "current_turn": 22,
                "target_token_budget": 1000,
                "last_k_turns": 2,
                "active_tasks": ["switch-beta"],
                "wake_packet": "Resume at Provider-Beta load verification.",
                "use_extractive_summarizer": false
            }),
        );
        assert_eq!(receipt["epistemically_pruned_count"], json!(1));
        assert_eq!(receipt["masked_count"], json!(1));
        assert!(
            receipt["rendered_markdown"]
                .as_str()
                .unwrap()
                .contains("Layer 0")
        );

        pointer_id = receipt["evicted_pointers"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["item_id"] == json!("obs-alpha-bench"))
            .unwrap()["pointer_id"]
            .as_str()
            .unwrap()
            .to_owned();
    }

    // Session 2: fresh process opening the same SQLite database recovers raw log cleanly.
    {
        let mut mcp2 = McpHarness::spawn(&db_path, "migration-ops");
        let paged = mcp2.call_tool(
            "compact_page_in",
            &json!({
                "pointer_id": pointer_id
            }),
        );
        assert_eq!(paged["integrity_verified"], json!(true));
        assert_eq!(
            paged["item"]["content"],
            json!("Full 5000-token Provider-Alpha throughput trace.")
        );
        assert_eq!(paged["item"]["tokens"], json!(5000));

        // Wrong tenant scope fails cleanly.
        let cross = mcp2.request(
            "tools/call",
            &json!({
                "name": "compact_page_in",
                "arguments": {
                    "scope": "other-tenant",
                    "pointer_id": pointer_id
                }
            }),
        );
        assert_eq!(cross["result"]["isError"], json!(true));
    }

    let _ = std::fs::remove_file(&db_path);
}
