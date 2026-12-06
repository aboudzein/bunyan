//! End-to-end JSON-RPC 2.0 + SQLite persistence tests for `bunyan-perceive-mcp`.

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
        let bin = env!("CARGO_BIN_EXE_bunyan-perceive-mcp");
        let mut child = Command::new(bin)
            .arg("--db")
            .arg(db_path)
            .arg("--scope")
            .arg(default_scope)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn bunyan-perceive-mcp");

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
    let dir = std::env::temp_dir().join(format!("bunyan-perceive-mcp-{nonce}"));
    let db_path = dir.join("perceive.db");

    {
        let mut srv = McpHarness::spawn(&db_path, "ops-scope");
        let init = srv.request("initialize", &json!({}));
        assert_eq!(
            init["result"]["serverInfo"]["name"],
            json!("bunyan-perceive-mcp")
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
                "perceive_export_grammar",
                "perceive_prepare",
                "perceive_verify",
                "perceive_verify_span",
                "perceive_feedback",
                "perceive_inspect",
            ]
        );

        let grammar = srv.call_tool("perceive_export_grammar", &json!({}));
        assert!(
            grammar["gbnf_grammar"]
                .as_str()
                .expect("gbnf")
                .contains("should_mutate_belief")
        );

        let prep = srv.call_tool(
            "perceive_prepare",
            &json!({
                "id": "e-1",
                "sender_id": "u-tariq",
                "sender_name": "Tariq",
                "timestamp": 1_765_000_000,
                "text": "sounds good",
                "open_proposals": [{
                    "proposal_id": "p-meet",
                    "proposer": "Maya",
                    "text": "Meet at 6?"
                }]
            }),
        );
        assert_eq!(prep["open_proposals"].as_array().unwrap().len(), 1);

        let span_chk = srv.call_tool(
            "perceive_verify_span",
            &json!({
                "text": "تمَّ شحنُ البضاعة عبر الميناء",
                "quote": "تم شحن البضاعه"
            }),
        );
        assert_eq!(span_chk["verified"], json!(true));

        let verified = srv.call_tool(
            "perceive_verify",
            &json!({
                "id": "e-1",
                "sender_id": "u-tariq",
                "sender_name": "Tariq",
                "timestamp": 1_765_000_000,
                "text": "sounds good",
                "open_proposals": [{
                    "proposal_id": "p-meet",
                    "proposer": "Maya",
                    "text": "Meet at 6?"
                }],
                "run_stub": true
            }),
        );
        let dec_id = verified["decision_id"]
            .as_str()
            .expect("decision_id")
            .to_owned();
        assert_eq!(
            verified["fan_out"]["ground"]["raw_claims"]
                .as_array()
                .unwrap()
                .len(),
            1
        );

        let fb = srv.call_tool(
            "perceive_feedback",
            &json!({
                "decision_id": dec_id,
                "was_correct": true
            }),
        );
        assert_eq!(fb["feedback_count"], json!(1));
    }

    {
        let mut srv2 = McpHarness::spawn(&db_path, "ops-scope");
        srv2.request("initialize", &json!({}));
        let inspected = srv2.call_tool("perceive_inspect", &json!({}));
        assert_eq!(inspected["decision_count"], json!(1));
        assert_eq!(inspected["feedback_count"], json!(1));
    }

    let _ = std::fs::remove_dir_all(dir);
}
