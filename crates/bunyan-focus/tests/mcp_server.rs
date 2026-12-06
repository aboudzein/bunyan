//! End-to-end JSON-RPC 2.0 + SQLite persistence tests for `bunyan-focus-mcp`.

use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

struct McpHarness {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
}

impl McpHarness {
    fn spawn(db_path: &Path, default_scope: &str) -> Self {
        let bin = env!("CARGO_BIN_EXE_bunyan-focus-mcp");
        let mut child = Command::new(bin)
            .arg("--db")
            .arg(db_path)
            .arg("--scope")
            .arg(default_scope)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn bunyan-focus-mcp");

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
        self.stdin.flush().expect("flush");

        let mut resp_line = String::new();
        self.stdout
            .read_line(&mut resp_line)
            .expect("read response");
        serde_json::from_str(&resp_line).expect("parse JSON-RPC response")
    }

    fn notify(&mut self, method: &str, params: &Value) {
        let payload = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        });
        let line = serde_json::to_string(&payload).expect("serialize notification");
        writeln!(self.stdin, "{line}").expect("write notification");
        self.stdin.flush().expect("flush");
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
    let dir = std::env::temp_dir().join(format!("bunyan-focus-mcp-{nonce}"));
    let db_path = dir.join("focus.db");

    {
        let mut srv = McpHarness::spawn(&db_path, "release-v2-scope");
        let init = srv.request("initialize", &json!({}));
        assert_eq!(
            init["result"]["serverInfo"]["name"],
            json!("bunyan-focus-mcp")
        );
        srv.notify("notifications/initialized", &json!({}));

        let tools = srv.request("tools/list", &json!({}));
        let names: Vec<&str> = tools["result"]["tools"]
            .as_array()
            .expect("tools array")
            .iter()
            .filter_map(|t| t["name"].as_str())
            .collect();
        assert_eq!(
            names,
            vec![
                "focus_create_frame",
                "focus_route_turn",
                "focus_transition",
                "focus_update_dag",
                "focus_pack_context",
                "focus_inspect",
            ]
        );

        let created = srv.call_tool(
            "focus_create_frame",
            &json!({
                "id": "rel-v2",
                "title": "Release v2",
                "summary": "Ship v2 API gateway and docs",
                "pinned": true,
                "push": true,
                "timestamp": 1_765_000_000
            }),
        );
        assert_eq!(created["active_frame_id"], json!("rel-v2"));

        srv.call_tool(
            "focus_create_frame",
            &json!({
                "id": "hotfix",
                "title": "Hotfix Latency Bug",
                "summary": "Fix connection pool timeout",
                "push": true,
                "timestamp": 1_765_000_300
            }),
        );

        srv.call_tool(
            "focus_update_dag",
            &json!({
                "action": "add_step",
                "step_id": "s-1",
                "frame_id": "rel-v2",
                "title": "Tag release v2.0.0",
                "timestamp": 1_765_000_310
            }),
        );

        let routed = srv.call_tool(
            "focus_route_turn",
            &json!({
                "id": "t-1",
                "text": "Weekly Budget Review: audit Q4 travel ledger",
                "timestamp": 1_765_000_400
            }),
        );
        assert_eq!(routed["decision"]["kind"], json!("create_candidate"));

        let popped = srv.call_tool(
            "focus_transition",
            &json!({
                "action": "pop",
                "target_status": "completed",
                "timestamp": 1_765_000_500
            }),
        );
        assert_eq!(popped["detail"]["resumed"], json!("rel-v2"));

        let packed = srv.call_tool(
            "focus_pack_context",
            &json!({
                "budget_tokens": 180,
                "timestamp": 1_765_000_600
            }),
        );
        assert!(packed["used_tokens"].as_u64().expect("used") <= 180);
    }

    // Restart binary on same SQLite database and verify persisted state.
    {
        let mut srv2 = McpHarness::spawn(&db_path, "release-v2-scope");
        srv2.request("initialize", &json!({}));
        let inspected = srv2.call_tool("focus_inspect", &json!({}));
        assert_eq!(inspected["active_frame_id"], json!("rel-v2"));
        assert_eq!(inspected["stack"], json!(["rel-v2"]));
        assert_eq!(inspected["candidates"].as_array().unwrap().len(), 1);
        assert_eq!(inspected["ready_steps"], json!(["s-1"]));
    }

    let _ = std::fs::remove_dir_all(dir);
}
