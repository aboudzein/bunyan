//! JSON-RPC 2.0 / MCP tool descriptor and pure dispatcher behind Cargo feature `mcp`.
//!
//! Exposes six scoped tools backed by any [`PerceptionStore`] implementation:
//! - `perceive_export_grammar`
//! - `perceive_prepare`
//! - `perceive_verify`
//! - `perceive_verify_span`
//! - `perceive_feedback`
//! - `perceive_inspect`

use serde_json::{Value, json};

use crate::calibration::{GeneratedToken, TokenMarginSignal};
use crate::engine::PerceptionEngine;
use crate::envelope::{
    DecisionId, OpenProposal, PerceptionEnvelope, RecentTurn, ReplyContext, ScopeId,
    SenderIdentity, Timestamp,
};
use crate::ports::{DeterministicStubModel, PerceptionStore};
use crate::schema::{WIRE_SCHEMA_VERSION, export_gbnf_grammar, export_json_schema};
use crate::span::{SpanVerificationPolicy, verify_span};

/// MCP protocol version advertised during `initialize`.
pub const PROTOCOL_VERSION: &str = "2024-11-05";

/// Returns the JSON Schema descriptors for the six `bunyan-perceive` MCP tools.
#[expect(clippy::too_many_lines)]
pub fn tool_descriptors() -> Vec<Value> {
    let envelope_props = json!({
        "scope": { "type": "string" },
        "id": { "type": "string" },
        "channel": { "type": "string", "default": "direct_message" },
        "sender_id": { "type": "string" },
        "sender_name": { "type": "string" },
        "recipient_id": { "type": "string" },
        "recipient_name": { "type": "string" },
        "timestamp": { "type": "integer" },
        "text": { "type": "string" },
        "open_proposals": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "proposal_id": { "type": "string" },
                    "proposer": { "type": "string" },
                    "text": { "type": "string" }
                },
                "required": ["proposal_id", "proposer", "text"]
            }
        }
    });

    vec![
        json!({
            "name": "perceive_export_grammar",
            "description": "Export the canonical dual-track Draft 2020-12 JSON Schema and byte-matched llama.cpp GBNF grammar.",
            "inputSchema": {
                "type": "object",
                "properties": {}
            }
        }),
        json!({
            "name": "perceive_prepare",
            "description": "Prepare a Sans-I/O LiftRequest with deictic bindings, additive anchors, open proposals, JSON Schema, and GBNF grammar.",
            "inputSchema": {
                "type": "object",
                "properties": envelope_props,
                "required": ["id", "sender_id", "sender_name", "timestamp", "text"]
            }
        }),
        json!({
            "name": "perceive_verify",
            "description": "Verify raw model JSON output (or run the deterministic stub), check UTF-8 spans, enforce the strict mutation gate, calibrate decision-token margins, and emit 4-way fan-out packets.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scope": { "type": "string" },
                    "id": { "type": "string" },
                    "channel": { "type": "string" },
                    "sender_id": { "type": "string" },
                    "sender_name": { "type": "string" },
                    "recipient_id": { "type": "string" },
                    "recipient_name": { "type": "string" },
                    "timestamp": { "type": "integer" },
                    "text": { "type": "string" },
                    "open_proposals": { "type": "array" },
                    "raw_model_output": { "type": "string" },
                    "run_stub": { "type": "boolean", "default": false },
                    "margin_signal": {
                        "type": "object",
                        "properties": {
                            "key_field_min_prob": { "type": "number" },
                            "gate_geom_prob": { "type": "number" },
                            "mutation_gate_prob": { "type": "number" },
                            "mutation_gate_margin": { "type": "number" },
                            "seq_mean_logprob": { "type": "number" },
                            "forced_syntax_token_fraction": { "type": "number" }
                        }
                    }
                },
                "required": ["id", "sender_id", "sender_name", "timestamp", "text"]
            }
        }),
        json!({
            "name": "perceive_verify_span",
            "description": "Verify an evidence quote verbatim in UTF-8 bytes (with optional Arabic orthographic normalization) against message text and open proposals.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "text": { "type": "string" },
                    "quote": { "type": "string" },
                    "open_proposals": { "type": "array" },
                    "allow_arabic_normalization": { "type": "boolean", "default": true }
                },
                "required": ["text", "quote"]
            }
        }),
        json!({
            "name": "perceive_feedback",
            "description": "Record ground-truth outcome feedback for a past DecisionId to update online Platt calibration.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scope": { "type": "string" },
                    "decision_id": { "type": "string" },
                    "was_correct": { "type": "boolean" }
                },
                "required": ["decision_id", "was_correct"]
            }
        }),
        json!({
            "name": "perceive_inspect",
            "description": "Inspect scope Platt calibration state, conformal thresholds, feedback count, and recent perception decisions.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scope": { "type": "string" }
                }
            }
        }),
    ]
}

/// Pure JSON-RPC 2.0 dispatcher routing MCP requests against a [`PerceptionStore`].
pub struct McpDispatcher<S> {
    store: S,
    default_scope: ScopeId,
}

impl<S: std::fmt::Debug> std::fmt::Debug for McpDispatcher<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McpDispatcher")
            .field("store", &self.store)
            .field("default_scope", &self.default_scope)
            .finish()
    }
}

impl<S: PerceptionStore> McpDispatcher<S> {
    /// Creates a dispatcher backed by `store` and `default_scope`.
    pub fn new(store: S, default_scope: ScopeId) -> Self {
        Self {
            store,
            default_scope,
        }
    }

    /// Borrows the underlying store.
    pub fn store(&self) -> &S {
        &self.store
    }

    /// Parses one raw JSON-RPC line and dispatches it via [`Self::handle_request`].
    pub fn handle_line(&mut self, line: &str) -> Option<Value> {
        let req: Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(err) => {
                return Some(json_error(
                    &Value::Null,
                    -32700,
                    &format!("parse error: {err}"),
                ));
            }
        };
        self.handle_request(&req)
    }

    /// Dispatches one parsed JSON-RPC 2.0 request object, returning `None` for notifications.
    pub fn handle_request(&mut self, req: &Value) -> Option<Value> {
        let id = req.get("id").cloned();
        let Some(method) = req.get("method").and_then(Value::as_str) else {
            return id.map(|req_id| json_error(&req_id, -32600, "missing JSON-RPC method"));
        };
        let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

        let result = match method {
            "initialize" => Ok(json!({
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {
                    "tools": { "listChanged": false }
                },
                "serverInfo": {
                    "name": "bunyan-perceive-mcp",
                    "version": env!("CARGO_PKG_VERSION")
                }
            })),
            "notifications/initialized" => return None,
            "ping" => Ok(json!({})),
            "tools/list" => Ok(json!({ "tools": tool_descriptors() })),
            "tools/call" => self.handle_tool_call(&params),
            _ => {
                return id.map(|req_id| {
                    json_error(&req_id, -32601, &format!("method '{method}' not found"))
                });
            }
        };

        id.map(|req_id| match result {
            Ok(val) => json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": val
            }),
            Err((code, msg)) => json_error(&req_id, code, &msg),
        })
    }

    fn handle_tool_call(&mut self, params: &Value) -> Result<Value, (i64, String)> {
        let tool_name = params
            .get("name")
            .and_then(Value::as_str)
            .ok_or((-32602, "missing tool name".to_owned()))?;
        let args = params
            .get("arguments")
            .cloned()
            .unwrap_or_else(|| json!({}));

        let payload = match tool_name {
            "perceive_export_grammar" => Ok(json!({
                "schema_version": WIRE_SCHEMA_VERSION,
                "json_schema": export_json_schema(),
                "gbnf_grammar": export_gbnf_grammar(),
            })),
            "perceive_prepare" => self.tool_prepare(&args),
            "perceive_verify" => self.tool_verify(&args),
            "perceive_verify_span" => tool_verify_span(&args),
            "perceive_feedback" => self.tool_feedback(&args),
            "perceive_inspect" => self.tool_inspect(&args),
            other => return Err((-32601, format!("unknown tool '{other}'"))),
        };

        Ok(match payload {
            Ok(data) => tool_success(&data),
            Err(err_msg) => tool_error(&err_msg),
        })
    }

    fn resolve_scope(&self, args: &Value) -> ScopeId {
        args.get("scope")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map_or_else(|| self.default_scope.clone(), ScopeId::new)
    }

    fn load_engine(&self, scope: &ScopeId) -> Result<PerceptionEngine, String> {
        match self.store.load_snapshot(scope).map_err(|e| e.to_string())? {
            Some(snap) => PerceptionEngine::from_snapshot(snap).map_err(|e| e.to_string()),
            None => Ok(PerceptionEngine::new(scope.clone())),
        }
    }

    fn save_engine(&mut self, engine: &PerceptionEngine) -> Result<(), String> {
        self.store
            .save_snapshot(&engine.export_snapshot())
            .map_err(|e| e.to_string())
    }

    fn tool_prepare(&self, args: &Value) -> Result<Value, String> {
        let scope = self.resolve_scope(args);
        let env = parse_envelope(args, &scope)?;
        let engine = self.load_engine(&scope)?;
        let req = engine.prepare(&env, &[]).map_err(err_str)?;
        serde_json::to_value(req).map_err(err_str)
    }

    fn tool_verify(&mut self, args: &Value) -> Result<Value, String> {
        let scope = self.resolve_scope(args);
        let env = parse_envelope(args, &scope)?;
        let mut engine = self.load_engine(&scope)?;
        let run_stub = args
            .get("run_stub")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let decision = if run_stub || args.get("raw_model_output").is_none() {
            let stub = DeterministicStubModel::new();
            engine
                .perceive_with(&env, &[], &stub, None)
                .map_err(err_str)?
        } else {
            let raw = req_str(args, "raw_model_output")?;
            let signal = parse_margin_signal(args.get("margin_signal"), args.get("tokens"), &raw)?;
            engine
                .verify_and_finalize(&env, &raw, signal)
                .map_err(err_str)?
        };

        self.save_engine(&engine)?;
        serde_json::to_value(decision).map_err(err_str)
    }

    fn tool_feedback(&mut self, args: &Value) -> Result<Value, String> {
        let scope = self.resolve_scope(args);
        let decision_id = DecisionId::new(req_str(args, "decision_id")?);
        let was_correct = args
            .get("was_correct")
            .and_then(Value::as_bool)
            .ok_or_else(|| "missing boolean 'was_correct'".to_owned())?;

        let mut engine = self.load_engine(&scope)?;
        engine
            .record_outcome(&decision_id, was_correct)
            .map_err(err_str)?;
        self.save_engine(&engine)?;

        Ok(json!({
            "scope": scope.as_str(),
            "decision_id": decision_id.as_str(),
            "was_correct": was_correct,
            "calibrator": engine.calibrator(),
            "feedback_count": engine.feedback_count(),
        }))
    }

    fn tool_inspect(&self, args: &Value) -> Result<Value, String> {
        let scope = self.resolve_scope(args);
        let engine = self.load_engine(&scope)?;
        Ok(json!({
            "scope": scope.as_str(),
            "calibrator": engine.calibrator(),
            "thresholds": engine.thresholds(),
            "feedback_count": engine.feedback_count(),
            "decision_count": engine.decisions().len(),
            "decisions": engine.decisions(),
        }))
    }
}

fn tool_verify_span(args: &Value) -> Result<Value, String> {
    let text = req_str(args, "text")?;
    let quote = args
        .get("quote")
        .and_then(Value::as_str)
        .ok_or_else(|| "missing string 'quote'".to_owned())?;
    let allow_ar = args
        .get("allow_arabic_normalization")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let proposals = parse_open_proposals(args.get("open_proposals"))?;

    let env = PerceptionEnvelope::new(
        "span-check",
        "span-check",
        "check",
        SenderIdentity::new("check", "Check"),
        Timestamp::from_secs(0),
        text,
    )
    .with_open_proposals(proposals);

    let policy = SpanVerificationPolicy {
        allow_arabic_normalization: allow_ar,
        ..SpanVerificationPolicy::default()
    };

    match verify_span(quote, &env, &policy) {
        Ok(span) => Ok(json!({ "verified": true, "span": span })),
        Err(mismatch) => Ok(json!({ "verified": false, "mismatch": mismatch })),
    }
}

fn parse_envelope(args: &Value, scope: &ScopeId) -> Result<PerceptionEnvelope, String> {
    let id = req_str(args, "id")?;
    let channel = args
        .get("channel")
        .and_then(Value::as_str)
        .unwrap_or("direct_message");
    let sender_id = req_str(args, "sender_id")?;
    let sender_name = req_str(args, "sender_name")?;
    let ts = Timestamp::from_secs(req_i64(args, "timestamp")?);
    let text = req_str(args, "text")?;

    let mut env = PerceptionEnvelope::new(
        id,
        scope.clone(),
        channel,
        SenderIdentity::new(sender_id, sender_name),
        ts,
        text,
    );

    if let (Some(rid), Some(rname)) = (
        args.get("recipient_id").and_then(Value::as_str),
        args.get("recipient_name").and_then(Value::as_str),
    ) {
        env = env.with_recipient(SenderIdentity::new(rid, rname));
    }

    if let Some(reply) = args.get("reply_to").and_then(Value::as_object) {
        let tid = reply
            .get("turn_id")
            .and_then(Value::as_str)
            .unwrap_or("reply-0");
        let sname = reply
            .get("sender_name")
            .and_then(Value::as_str)
            .unwrap_or("Unknown");
        let rtext = reply
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if !rtext.is_empty() {
            env = env.with_reply_to(ReplyContext::new(tid, sname, rtext));
        }
    }

    let proposals = parse_open_proposals(args.get("open_proposals"))?;
    env = env.with_open_proposals(proposals);

    if let Some(turns_arr) = args.get("recent_turns").and_then(Value::as_array) {
        let mut turns = Vec::with_capacity(turns_arr.len());
        for t in turns_arr {
            let tid = t.get("turn_id").and_then(Value::as_str).unwrap_or("t");
            let sid = t.get("sender_id").and_then(Value::as_str).unwrap_or("u");
            let sname = t
                .get("sender_name")
                .and_then(Value::as_str)
                .unwrap_or("Participant");
            let tts = t
                .get("timestamp")
                .and_then(Value::as_i64)
                .unwrap_or(ts.as_secs());
            let turn_text = t.get("text").and_then(Value::as_str).unwrap_or_default();
            if !turn_text.is_empty() {
                turns.push(RecentTurn::new(
                    tid,
                    SenderIdentity::new(sid, sname),
                    Timestamp::from_secs(tts),
                    turn_text,
                ));
            }
        }
        env = env.with_recent_turns(turns);
    }

    Ok(env)
}

fn parse_open_proposals(val: Option<&Value>) -> Result<Vec<OpenProposal>, String> {
    let Some(arr) = val.and_then(Value::as_array) else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let pid = item
            .get("proposal_id")
            .and_then(Value::as_str)
            .ok_or_else(|| "open_proposal missing 'proposal_id'".to_owned())?;
        let proposer = item
            .get("proposer")
            .and_then(Value::as_str)
            .ok_or_else(|| "open_proposal missing 'proposer'".to_owned())?;
        let text = item
            .get("text")
            .and_then(Value::as_str)
            .ok_or_else(|| "open_proposal missing 'text'".to_owned())?;
        out.push(OpenProposal::new(pid, proposer, text));
    }
    Ok(out)
}

fn parse_margin_signal(
    margin_val: Option<&Value>,
    tokens_val: Option<&Value>,
    raw_json: &str,
) -> Result<Option<TokenMarginSignal>, String> {
    if let Some(m) = margin_val {
        let kmp = m
            .get("key_field_min_prob")
            .and_then(Value::as_f64)
            .unwrap_or(0.90);
        let ggp = m
            .get("gate_geom_prob")
            .and_then(Value::as_f64)
            .unwrap_or(0.92);
        let mgp = m
            .get("mutation_gate_prob")
            .and_then(Value::as_f64)
            .unwrap_or(0.93);
        let mgm = m
            .get("mutation_gate_margin")
            .and_then(Value::as_f64)
            .unwrap_or(5.0);
        let mut sig = TokenMarginSignal::from_decision_probs(kmp, ggp, mgp, mgm);
        if let Some(seq_lp) = m.get("seq_mean_logprob").and_then(Value::as_f64) {
            let frac = m
                .get("forced_syntax_token_fraction")
                .and_then(Value::as_f64)
                .unwrap_or(0.70);
            sig = sig.with_sequence_diagnostics(seq_lp, frac);
        }
        return Ok(Some(sig));
    }
    if let Some(tok_val) = tokens_val {
        let tokens: Vec<GeneratedToken> =
            serde_json::from_value(tok_val.clone()).map_err(err_str)?;
        return Ok(Some(crate::calibration::extract_token_margin_signal(
            raw_json, &tokens,
        )));
    }
    Ok(None)
}

fn json_error(id: &Value, code: i64, message: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message
        }
    })
}

fn tool_success(data: &Value) -> Value {
    let text = serde_json::to_string_pretty(data).unwrap_or_else(|_| "{}".to_owned());
    json!({
        "content": [{ "type": "text", "text": text }],
        "structuredContent": data,
        "isError": false
    })
}

fn tool_error(message: &str) -> Value {
    json!({
        "content": [{ "type": "text", "text": message }],
        "isError": true
    })
}

fn req_str(args: &Value, key: &str) -> Result<String, String> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .ok_or_else(|| format!("missing non-empty string '{key}'"))
}

fn req_i64(args: &Value, key: &str) -> Result<i64, String> {
    args.get(key)
        .and_then(Value::as_i64)
        .ok_or_else(|| format!("missing integer '{key}'"))
}

fn err_str(err: impl std::fmt::Display) -> String {
    err.to_string()
}
