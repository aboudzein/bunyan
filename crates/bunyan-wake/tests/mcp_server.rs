//! End-to-end JSON-RPC 2.0 + SQLite persistence tests for `bunyan-wake-mcp`.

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
        let bin = env!("CARGO_BIN_EXE_bunyan-wake-mcp");
        let mut child = Command::new(bin)
            .arg("--db")
            .arg(db_path)
            .arg("--scope")
            .arg(scope)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn bunyan-wake-mcp");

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
    let dir = std::env::temp_dir().join(format!("bunyan-wake-mcp-{nonce}"));
    let db_path = dir.join("wake.db");

    let (deferred_lease_id, alert_lease_id, alert_idem_key) = {
        let mut srv = McpHarness::spawn(&db_path, "ops-prod");

        let init = srv.request("initialize", &json!({}));
        assert_eq!(
            init["result"]["serverInfo"]["name"],
            json!("bunyan-wake-mcp")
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
                "wake_ingest_signal",
                "wake_poll_due",
                "wake_claim_lease",
                "wake_commit_outcome",
                "wake_reclaim_expired",
                "wake_source_stats",
            ]
        );

        // 1. Quiet-hours non-deadline VIP DM defers until 07:00.
        let defer_res = srv.call_tool(
            "wake_ingest_signal",
            &json!({
                "signal_id": "sig-night-vip",
                "target": "agent:main",
                "source": "vip:lead",
                "channel": "direct_message",
                "summary": "Morning review prep",
                "received_at": "2026-12-05T02:30:00Z",
                "is_vip_sender": true,
                "room_tokens": 40000,
                "is_quiet_hours": true,
                "quiet_hours_remaining_secs": 16200
            }),
        );
        assert_eq!(defer_res["decision"]["decision"], json!("defer_until"));
        assert!(defer_res["lease"].is_null());

        // 2. Poll at 07:00 flushes deferred lease.
        let poll_res = srv.call_tool("wake_poll_due", &json!({ "now": "2026-12-05T07:00:00Z" }));
        let polled_leases = poll_res["leases"].as_array().expect("leases array");
        assert_eq!(polled_leases.len(), 1);
        let deferred_lid = polled_leases[0]["lease_id"]
            .as_str()
            .expect("lease_id")
            .to_owned();

        // 3. Tier 1 billing email wakes immediately, then claim with short 30s TTL and simulate crash.
        let alert_res = srv.call_tool(
            "wake_ingest_signal",
            &json!({
                "signal_id": "sig-billing",
                "target": "agent:main",
                "source": "mail:billing@vendor.example",
                "channel": "email",
                "summary": "Overdue invoice requires payment",
                "received_at": "2026-12-05T15:00:00Z",
                "room_tokens": 40000,
                "wakes_this_hour": 1
            }),
        );
        assert_eq!(alert_res["decision"]["decision"], json!("wake_now"));
        let alert_lid = alert_res["lease"]["lease_id"]
            .as_str()
            .expect("alert lease_id")
            .to_owned();
        let idem_key = alert_res["lease"]["idempotency_key"]
            .as_str()
            .expect("idem")
            .to_owned();

        let claimed = srv.call_tool(
            "wake_claim_lease",
            &json!({
                "lease_id": alert_lid,
                "claimed_at": "2026-12-05T15:00:02Z",
                "ttl_secs": 30
            }),
        );
        assert_eq!(claimed["status"], json!("claimed"));
        assert_eq!(claimed["attempt"], json!(1));

        (deferred_lid, alert_lid, idem_key)
    };

    // Restart fresh MCP process on the exact same SQLite file -> verify recovery + calibration.
    {
        let mut srv = McpHarness::spawn(&db_path, "ops-prod");
        let _ = srv.request("initialize", &json!({}));

        // Reclaim expired claim -> re-claim keeps idempotency_key and sets attempt == 2.
        let reclaimed = srv.call_tool(
            "wake_reclaim_expired",
            &json!({ "now": "2026-12-05T15:01:00Z" }),
        );
        let rec_arr = reclaimed["reclaimed_leases"]
            .as_array()
            .expect("reclaimed array");
        assert_eq!(rec_arr.len(), 1);
        assert_eq!(rec_arr[0]["lease_id"], json!(alert_lease_id));
        assert_eq!(rec_arr[0]["idempotency_key"], json!(alert_idem_key));

        let replay_claim = srv.call_tool(
            "wake_claim_lease",
            &json!({
                "lease_id": alert_lease_id,
                "claimed_at": "2026-12-05T15:01:05Z",
                "ttl_secs": 120
            }),
        );
        assert_eq!(replay_claim["attempt"], json!(2));
        assert_eq!(replay_claim["idempotency_key"], json!(alert_idem_key));

        let committed = srv.call_tool(
            "wake_commit_outcome",
            &json!({
                "lease_id": alert_lease_id,
                "outcome": "no_reply",
                "completed_at": "2026-12-05T15:01:20Z"
            }),
        );
        assert_eq!(committed["lease"]["status"], json!("completed"));

        let stats = srv.call_tool(
            "wake_source_stats",
            &json!({ "source": "mail:billing@vendor.example" }),
        );
        assert_eq!(stats["stats"]["no_reply"], json!(1));
        assert!(stats["posterior_p"].as_f64().expect("p") < 0.90);

        // Deferred 07:00 lease also persisted in SQLite across restart.
        let all_stats = srv.call_tool("wake_source_stats", &json!({}));
        let leases = all_stats["leases"].as_array().expect("leases");
        assert!(
            leases
                .iter()
                .any(|l| l["lease_id"] == json!(deferred_lease_id))
        );

        // Different scope stays completely isolated.
        let other_scope = srv.call_tool("wake_source_stats", &json!({ "scope": "other-tenant" }));
        assert_eq!(other_scope["leases"].as_array().expect("empty").len(), 0);
    }

    let _ = std::fs::remove_dir_all(&dir);
}
