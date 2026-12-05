//! End-to-end JSON-RPC 2.0 + SQLite persistence tests for `bunyan-revision-mcp`.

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
        let bin = env!("CARGO_BIN_EXE_bunyan-revision-mcp");
        let mut child = Command::new(bin)
            .arg("--db")
            .arg(db_path)
            .arg("--scope")
            .arg(scope)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn bunyan-revision-mcp");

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
    let db_path = std::env::temp_dir().join(format!("bunyan_revision_mcp_{nonce}.db"));

    // Session 1: initialize, list tools, assert -> register_dependency -> supersede -> contested.
    let conflict_id: String;
    {
        let mut mcp = McpHarness::spawn(&db_path, "release-ops");
        let init = mcp.request(
            "initialize",
            &json!({
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": { "name": "test-client", "version": "0.1.0" }
            }),
        );
        assert_eq!(
            init["result"]["serverInfo"]["name"],
            json!("bunyan-revision-mcp")
        );
        mcp.notify("notifications/initialized", &json!({}));

        let tools = mcp.request("tools/list", &json!({}));
        let tool_names: Vec<&str> = tools["result"]["tools"]
            .as_array()
            .expect("tools array")
            .iter()
            .filter_map(|t| t["name"].as_str())
            .collect();
        assert_eq!(
            tool_names,
            vec![
                "revision_assert_claim",
                "revision_retract_claim",
                "revision_register_dependency",
                "revision_resolve_conflict",
                "revision_query_beliefs",
                "revision_stale_dependents",
            ]
        );

        let r1 = mcp.call_tool(
            "revision_assert_claim",
            &json!({
                "claim_id": "c-v09",
                "entity": "repo:bunyan",
                "attribute": "latest_release",
                "value": "v0.9.0",
                "authority": "observed",
                "valid_from": "2026-12-01T00:00:00Z",
                "recorded_at": "2026-12-01T00:00:00Z"
            }),
        );
        assert!(r1["outcome"].get("Expanded").is_some());

        mcp.call_tool(
            "revision_register_dependency",
            &json!({
                "dependent_id": "PendingUpload(v0.9.0)",
                "kind": "artifact",
                "label": "Stage v0.9.0 package",
                "depends_on": ["c-v09"],
                "registered_at": "2026-12-01T01:00:00Z"
            }),
        );

        let r2 = mcp.call_tool(
            "revision_assert_claim",
            &json!({
                "claim_id": "c-v10",
                "entity": "repo:bunyan",
                "attribute": "latest_release",
                "value": "v0.10.0",
                "authority": "observed",
                "valid_from": "2026-12-03T00:00:00Z",
                "recorded_at": "2026-12-03T00:00:00Z"
            }),
        );
        assert!(r2["outcome"].get("Superseded").is_some());
        assert_eq!(
            r2["invalidation_events"].as_array().expect("events").len(),
            1
        );

        // Open a conflict on deployment region at the same valid_from timestamp.
        mcp.call_tool(
            "revision_assert_claim",
            &json!({
                "claim_id": "reg-eu",
                "entity": "service:api",
                "attribute": "primary_region",
                "value": "eu-west-1",
                "authority": "observed",
                "valid_from": "2026-12-04T12:00:00Z",
                "recorded_at": "2026-12-04T12:00:00Z"
            }),
        );
        let r_conf = mcp.call_tool(
            "revision_assert_claim",
            &json!({
                "claim_id": "reg-us",
                "entity": "service:api",
                "attribute": "primary_region",
                "value": "us-east-1",
                "authority": "observed",
                "valid_from": "2026-12-04T12:00:00Z",
                "recorded_at": "2026-12-04T12:00:10Z"
            }),
        );
        conflict_id = r_conf["outcome"]["Contested"]["conflict_id"]
            .as_str()
            .expect("conflict_id")
            .to_owned();
    }

    // Session 2: restart against the exact same SQLite DB file and verify state + conflict resolution + bitemporal query + retract.
    {
        let mut mcp = McpHarness::spawn(&db_path, "release-ops");
        mcp.request("initialize", &json!({}));

        let stale = mcp.call_tool("revision_stale_dependents", &json!({}));
        assert_eq!(stale["stale_dependents"].as_array().unwrap().len(), 1);
        assert_eq!(stale["invalidation_events"].as_array().unwrap().len(), 1);

        let tue = mcp.call_tool(
            "revision_query_beliefs",
            &json!({
                "valid_at": "2026-12-02T00:00:00Z",
                "recorded_at": "2026-12-02T00:00:00Z"
            }),
        );
        assert_eq!(tue["mode"], json!("bitemporal"));
        assert_eq!(tue["beliefs"][0]["value"], json!("v0.9.0"));

        let resolved = mcp.call_tool(
            "revision_resolve_conflict",
            &json!({
                "conflict_id": conflict_id,
                "winning_claim_id": "reg-eu",
                "resolved_at": "2026-12-04T13:00:00Z",
                "note": "Control plane confirmed eu-west-1"
            }),
        );
        assert!(resolved["outcome"].get("ConflictResolved").is_some());

        let retracted = mcp.call_tool(
            "revision_retract_claim",
            &json!({
                "claim_id": "reg-eu",
                "retracted_at": "2026-12-04T14:00:00Z",
                "note": "Migrated away"
            }),
        );
        assert!(retracted["outcome"].get("Retracted").is_some());

        let current = mcp.call_tool("revision_query_beliefs", &json!({}));
        assert_eq!(current["open_conflicts"].as_array().unwrap().len(), 0);
        let vals: Vec<&str> = current["beliefs"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|c| c["value"].as_str())
            .collect();
        assert_eq!(vals, vec!["v0.10.0"]);
    }

    let _ = std::fs::remove_file(&db_path);
    let _ = std::fs::remove_file(format!("{}-wal", db_path.display()));
    let _ = std::fs::remove_file(format!("{}-shm", db_path.display()));
}
