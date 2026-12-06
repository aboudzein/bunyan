//! End-to-end JSON-RPC 2.0 + SQLite persistence tests for `bunyan-ground-mcp`.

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
        let bin = env!("CARGO_BIN_EXE_bunyan-ground-mcp");
        let mut child = Command::new(bin)
            .arg("--db")
            .arg(db_path)
            .arg("--scope")
            .arg(scope)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn bunyan-ground-mcp");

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
    let dir = std::env::temp_dir().join(format!("bunyan-ground-mcp-{nonce}"));
    let db_path = dir.join("ground.db");

    let (prod_eid, extra_eid, bare_dec_id) = {
        let mut srv = McpHarness::spawn(&db_path, "release-ops");

        let init = srv.request("initialize", &json!({}));
        assert_eq!(
            init["result"]["serverInfo"]["name"],
            json!("bunyan-ground-mcp")
        );
        srv.notify("notifications/initialized", &json!({}));

        let tools = srv.request("tools/list", &json!({}));
        let tool_names: Vec<&str> = tools["result"]["tools"]
            .as_array()
            .expect("tools array")
            .iter()
            .filter_map(|t| t["name"].as_str())
            .collect();
        assert_eq!(
            tool_names,
            vec![
                "ground_ingest",
                "ground_split",
                "ground_merge",
                "ground_feedback",
                "ground_lookup",
                "ground_inspect",
            ]
        );

        let ingest_res = srv.call_tool(
            "ground_ingest",
            &json!({
                "mentions": [
                    {
                        "id": "m-prod",
                        "surface": "checkout-prod",
                        "entity_type": "service",
                        "observed_at": "2026-12-04T15:00:00Z",
                        "external_keys": [{ "kind": "deploy_env", "value": "production", "exclusive": true }],
                        "context_neighbors": [{ "relation": "runs_in", "neighbor": "cluster:eu-1" }]
                    },
                    {
                        "id": "m-demo",
                        "surface": "checkout-demo",
                        "entity_type": "service",
                        "observed_at": "2026-12-04T15:05:00Z",
                        "external_keys": [{ "kind": "deploy_env", "value": "demo", "exclusive": true }]
                    },
                    {
                        "id": "m-extra",
                        "surface": "staging-proxy",
                        "entity_type": "service",
                        "observed_at": "2026-12-04T15:10:00Z"
                    },
                    {
                        "id": "m-alex-1",
                        "surface": "Alex",
                        "entity_type": "person",
                        "observed_at": "2026-12-04T15:12:00Z",
                        "context_neighbors": [{ "relation": "owns", "neighbor": "repo:checkout-api" }]
                    },
                    {
                        "id": "m-alex-bare",
                        "surface": "Alex",
                        "entity_type": "person",
                        "observed_at": "2026-12-04T15:15:00Z"
                    }
                ],
                "claims": [
                    {
                        "id": "c-off-aws",
                        "subject_mention_id": "m-prod",
                        "raw_predicate": "migrated off",
                        "object_value": "aws",
                        "polarity": "retract",
                        "temporal_expr": "yesterday",
                        "observed_at": "2026-12-04T15:00:00Z"
                    }
                ]
            }),
        );
        assert_eq!(ingest_res["grounded_claims"].as_array().unwrap().len(), 1);
        assert_eq!(
            ingest_res["grounded_claims"][0]["slot"]["attribute"],
            json!("cloud_provider")
        );
        assert_eq!(ingest_res["grounded_claims"][0]["action"], json!("retract"));

        let prod_lookup = srv.call_tool("ground_lookup", &json!({ "query": "checkout-prod" }));
        let pid = prod_lookup["entities"][0]["id"]
            .as_str()
            .expect("prod eid")
            .to_owned();
        let extra_lookup = srv.call_tool("ground_lookup", &json!({ "query": "staging-proxy" }));
        let eid = extra_lookup["entities"][0]["id"]
            .as_str()
            .expect("extra eid")
            .to_owned();
        let dec_id = ingest_res["decisions"][4]["id"]
            .as_str()
            .expect("defer decision id")
            .to_owned();

        // Merge then reversibly split m-extra back out.
        let merge_ev = srv.call_tool(
            "ground_merge",
            &json!({
                "absorbed_entity_id": eid,
                "surviving_entity_id": pid,
                "reason": "test merge",
                "occurred_at": "2026-12-04T16:00:00Z"
            }),
        );
        assert_eq!(merge_ev["surviving_entity"], json!(pid));

        let split_ev = srv.call_tool(
            "ground_split",
            &json!({
                "source_entity_id": pid,
                "move_mentions": ["m-extra"],
                "reason": "revert bad merge",
                "occurred_at": "2026-12-04T16:05:00Z"
            }),
        );
        assert_eq!(split_ev["moved_mentions"], json!(["m-extra"]));

        (pid, eid, dec_id)
    };

    // Reopen SQLite DB in a fresh process and verify feedback + inspection state persisted.
    {
        let mut srv2 = McpHarness::spawn(&db_path, "release-ops");
        let _ = srv2.request("initialize", &json!({}));
        srv2.notify("notifications/initialized", &json!({}));

        let fb = srv2.call_tool(
            "ground_feedback",
            &json!({
                "decision_id": bare_dec_id,
                "true_same_entity": true,
                "note": "confirmed alex-core",
                "occurred_at": "2026-12-04T17:00:00Z"
            }),
        );
        assert!(!fb["resolved_merge"].is_null());

        let insp = srv2.call_tool("ground_inspect", &json!({}));
        assert_eq!(insp["grounded_claim_count"], json!(1));
        assert_eq!(insp["split_events"].as_array().unwrap().len(), 1);
        assert!(insp["entity_cannot_link_count"].as_u64().unwrap() >= 1);
        assert!(!prod_eid.is_empty() && !extra_eid.is_empty());
    }

    let _ = std::fs::remove_dir_all(&dir);
}
