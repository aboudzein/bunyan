//! JSON-RPC 2.0 / MCP tool descriptor and pure dispatcher behind Cargo feature `mcp`.
//!
//! Exposes six scoped tools backed by any [`FocusStore`] implementation:
//! - `focus_create_frame`
//! - `focus_route_turn`
//! - `focus_transition`
//! - `focus_update_dag`
//! - `focus_pack_context`
//! - `focus_inspect`

use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::engine::{FocusEngine, FocusStore};
use crate::frame::{
    CandidateId, FocusEdge, FocusFrame, FocusStatus, FocusStep, FrameId, NodeRef, ScopeId, StepId,
    StepStatus, Timestamp, TurnId, TurnRecord,
};
use crate::ports::{
    ClassifierScore, ClassifierTurnScorer, EmbeddingTurnScorer, HeuristicCandidateExtractor,
    LexicalTurnScorer, TableTurnClassifier,
};

/// MCP protocol version advertised during `initialize`.
pub const PROTOCOL_VERSION: &str = "2024-11-05";

/// Returns the JSON Schema descriptors for the six `bunyan-focus` MCP tools.
#[expect(clippy::too_many_lines)]
pub fn tool_descriptors() -> Vec<Value> {
    vec![
        json!({
            "name": "focus_create_frame",
            "description": "Create a new FocusFrame in a scope and optionally push it onto the Grosz & Sidner discourse focus stack.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scope": { "type": "string" },
                    "id": { "type": "string" },
                    "title": { "type": "string" },
                    "summary": { "type": "string" },
                    "priority": { "type": "number" },
                    "pinned": { "type": "boolean" },
                    "keywords": { "type": "array", "items": { "type": "string" } },
                    "constraints": { "type": "array", "items": { "type": "string" } },
                    "embedding": { "type": "array", "items": { "type": "number" } },
                    "push": { "type": "boolean", "default": true },
                    "timestamp": { "type": "integer" }
                },
                "required": ["id", "title", "timestamp"]
            }
        }),
        json!({
            "name": "focus_route_turn",
            "description": "Route an incoming conversation turn through Sticky-CRP 3-way gating (Attach | CreateCandidate | Abstain) using lexical BM25, optional embedding, or optional classifier scores.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scope": { "type": "string" },
                    "id": { "type": "string" },
                    "text": { "type": "string" },
                    "timestamp": { "type": "integer" },
                    "tags": { "type": "array", "items": { "type": "string" } },
                    "embedding": { "type": "array", "items": { "type": "number" } },
                    "classifier": {
                        "type": "object",
                        "properties": {
                            "frame_probs": { "type": "object" },
                            "new_topic_prob": { "type": "number" },
                            "confidence": { "type": "number" },
                            "rationale": { "type": "string" }
                        }
                    }
                },
                "required": ["id", "text", "timestamp"]
            }
        }),
        json!({
            "name": "focus_transition",
            "description": "Manipulate the discourse focus stack or candidate threads (push, pop, suspend, resume, complete, archive, promote_candidate, dismiss_candidate).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scope": { "type": "string" },
                    "action": {
                        "type": "string",
                        "enum": ["push", "pop", "suspend", "resume", "complete", "archive", "promote_candidate", "dismiss_candidate"]
                    },
                    "frame_id": { "type": "string" },
                    "candidate_id": { "type": "string" },
                    "target_status": { "type": "string", "enum": ["suspended", "completed", "archived"] },
                    "push": { "type": "boolean" },
                    "timestamp": { "type": "integer" }
                },
                "required": ["action", "timestamp"]
            }
        }),
        json!({
            "name": "focus_update_dag",
            "description": "Add steps, update step statuses, or insert validated Precedence / Dominance edges into the dual task DAG.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scope": { "type": "string" },
                    "action": { "type": "string", "enum": ["add_step", "update_step_status", "add_edge"] },
                    "step_id": { "type": "string" },
                    "frame_id": { "type": "string" },
                    "title": { "type": "string" },
                    "weight": { "type": "number" },
                    "status": { "type": "string", "enum": ["todo", "doing", "done", "blocked", "skipped"] },
                    "notes": { "type": "string" },
                    "kind": { "type": "string", "enum": ["precedence", "dominance"] },
                    "from_kind": { "type": "string", "enum": ["frame", "step"] },
                    "from_id": { "type": "string" },
                    "to_kind": { "type": "string", "enum": ["frame", "step"] },
                    "to_id": { "type": "string" },
                    "timestamp": { "type": "integer" }
                },
                "required": ["action", "timestamp"]
            }
        }),
        json!({
            "name": "focus_pack_context",
            "description": "Run MCKP 4-tier context packing under a strict token budget while enforcing active and pinned floor guarantees.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scope": { "type": "string" },
                    "budget_tokens": { "type": "integer", "minimum": 0 },
                    "timestamp": { "type": "integer" }
                },
                "required": ["budget_tokens", "timestamp"]
            }
        }),
        json!({
            "name": "focus_inspect",
            "description": "Inspect the full focus stack, frames, steps, DAG edges, ready/blocked steps, weighted progress rollup, ACT-R activations, and candidate threads.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scope": { "type": "string" },
                    "timestamp": { "type": "integer" }
                }
            }
        }),
    ]
}

/// Pure JSON-RPC 2.0 dispatcher routing MCP requests against a [`FocusStore`].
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

impl<S: FocusStore> McpDispatcher<S> {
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
                    "name": "bunyan-focus-mcp",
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
            "focus_create_frame" => self.tool_create_frame(&args),
            "focus_route_turn" => self.tool_route_turn(&args),
            "focus_transition" => self.tool_transition(&args),
            "focus_update_dag" => self.tool_update_dag(&args),
            "focus_pack_context" => self.tool_pack_context(&args),
            "focus_inspect" => self.tool_inspect(&args),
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

    fn load_engine(&self, scope: &ScopeId) -> Result<FocusEngine, String> {
        match self.store.load_snapshot(scope).map_err(|e| e.to_string())? {
            Some(snap) => FocusEngine::from_snapshot(snap).map_err(|e| e.to_string()),
            None => Ok(FocusEngine::new(scope.clone())),
        }
    }

    fn save_engine(&mut self, engine: &FocusEngine) -> Result<(), String> {
        self.store
            .save_snapshot(&engine.export_snapshot())
            .map_err(|e| e.to_string())
    }

    fn tool_create_frame(&mut self, args: &Value) -> Result<Value, String> {
        let scope = self.resolve_scope(args);
        let id = req_str(args, "id")?;
        let title = req_str(args, "title")?;
        let ts = Timestamp::new(req_i64(args, "timestamp")?);
        let push = args.get("push").and_then(Value::as_bool).unwrap_or(true);

        let mut frame = FocusFrame::new(id, scope.clone(), title, ts);
        if let Some(summary) = args.get("summary").and_then(Value::as_str) {
            frame = frame.with_summary(summary);
        }
        if let Some(priority) = args.get("priority").and_then(Value::as_f64) {
            frame = frame.with_priority(priority);
        }
        if let Some(pinned) = args.get("pinned").and_then(Value::as_bool) {
            frame = frame.with_pinned(pinned);
        }
        if let Some(kws) = opt_str_vec(args, "keywords") {
            frame = frame.with_keywords(kws);
        }
        if let Some(cons) = opt_str_vec(args, "constraints") {
            frame = frame.with_constraints(cons);
        }
        if let Some(emb) = opt_f64_vec(args, "embedding") {
            frame = frame.with_embedding(emb);
        }

        let mut engine = self.load_engine(&scope)?;
        let fid = frame.id.clone();
        engine.create_frame(frame, push).map_err(err_str)?;
        self.save_engine(&engine)?;

        Ok(json!({
            "scope": scope.as_str(),
            "frame_id": fid.as_str(),
            "active_frame_id": engine.active_frame().map(|f| f.id.as_str()),
            "stack": engine.focus_stack().iter().map(FrameId::as_str).collect::<Vec<_>>(),
        }))
    }

    fn tool_route_turn(&mut self, args: &Value) -> Result<Value, String> {
        let scope = self.resolve_scope(args);
        let id = req_str(args, "id")?;
        let text = req_str(args, "text")?;
        let ts = Timestamp::new(req_i64(args, "timestamp")?);

        let mut turn = TurnRecord::new(TurnId::new(id), scope.clone(), text, ts);
        if let Some(tags) = opt_str_vec(args, "tags") {
            turn = turn.with_tags(tags);
        }
        let has_emb = if let Some(emb) = opt_f64_vec(args, "embedding") {
            turn = turn.with_embedding(emb);
            true
        } else {
            false
        };

        let mut engine = self.load_engine(&scope)?;
        let extractor = HeuristicCandidateExtractor::new();
        let receipt = if let Some(cls_val) = args.get("classifier") {
            let mut probs = BTreeMap::new();
            if let Some(obj) = cls_val.get("frame_probs").and_then(Value::as_object) {
                for (k, v) in obj {
                    if let Some(p) = v.as_f64() {
                        probs.insert(FrameId::new(k), p);
                    }
                }
            }
            let new_p = cls_val
                .get("new_topic_prob")
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            let conf = cls_val
                .get("confidence")
                .and_then(Value::as_f64)
                .unwrap_or(1.0);
            let mut cs = ClassifierScore::new(probs, new_p, conf);
            if let Some(r) = cls_val.get("rationale").and_then(Value::as_str) {
                cs = cs.with_rationale(r);
            }
            let table = TableTurnClassifier::new().with_entry(turn.id.clone(), cs);
            let scorer = ClassifierTurnScorer::new(table);
            engine
                .route_turn_with(turn, &scorer, &extractor)
                .map_err(err_str)?
        } else if has_emb {
            let scorer = EmbeddingTurnScorer::new();
            engine
                .route_turn_with(turn, &scorer, &extractor)
                .map_err(err_str)?
        } else {
            let scorer = LexicalTurnScorer::new();
            engine
                .route_turn_with(turn, &scorer, &extractor)
                .map_err(err_str)?
        };

        self.save_engine(&engine)?;
        serde_json::to_value(receipt).map_err(err_str)
    }

    fn tool_transition(&mut self, args: &Value) -> Result<Value, String> {
        let scope = self.resolve_scope(args);
        let action = req_str(args, "action")?;
        let ts = Timestamp::new(req_i64(args, "timestamp")?);
        let mut engine = self.load_engine(&scope)?;

        let detail = match action.as_str() {
            "push" => {
                let fid = FrameId::new(req_str(args, "frame_id")?);
                let suspended = engine.push_focus(&fid, ts).map_err(err_str)?;
                json!({ "pushed": fid, "suspended": suspended })
            }
            "pop" => {
                let status = parse_focus_status(
                    args.get("target_status")
                        .and_then(Value::as_str)
                        .unwrap_or("completed"),
                )?;
                let (popped, resumed) = engine.pop_focus(status, ts).map_err(err_str)?;
                json!({ "popped": popped, "resumed": resumed, "status": status })
            }
            "suspend" => {
                let fid = FrameId::new(req_str(args, "frame_id")?);
                let resumed = engine.suspend_frame(&fid, ts).map_err(err_str)?;
                json!({ "suspended": fid, "resumed": resumed })
            }
            "resume" => {
                let fid = FrameId::new(req_str(args, "frame_id")?);
                let suspended = engine.resume_frame(&fid, ts).map_err(err_str)?;
                json!({ "resumed": fid, "suspended": suspended })
            }
            "complete" => {
                let fid = FrameId::new(req_str(args, "frame_id")?);
                let resumed = engine.complete_frame(&fid, ts).map_err(err_str)?;
                json!({ "completed": fid, "resumed": resumed })
            }
            "archive" => {
                let fid = FrameId::new(req_str(args, "frame_id")?);
                let resumed = engine.archive_frame(&fid, ts).map_err(err_str)?;
                json!({ "archived": fid, "resumed": resumed })
            }
            "promote_candidate" => {
                let cid = CandidateId::new(req_str(args, "candidate_id")?);
                let fid = args
                    .get("frame_id")
                    .and_then(Value::as_str)
                    .map(FrameId::new);
                let push = args.get("push").and_then(Value::as_bool).unwrap_or(true);
                let new_fid = engine
                    .promote_candidate(&cid, fid, push, ts)
                    .map_err(err_str)?;
                json!({ "promoted_frame_id": new_fid })
            }
            "dismiss_candidate" => {
                let cid = CandidateId::new(req_str(args, "candidate_id")?);
                let removed = engine.dismiss_candidate(&cid).map_err(err_str)?;
                json!({ "dismissed": removed.id })
            }
            other => return Err(format!("unknown transition action '{other}'")),
        };

        self.save_engine(&engine)?;
        Ok(json!({
            "scope": scope.as_str(),
            "action": action,
            "detail": detail,
            "stack": engine.focus_stack().iter().map(FrameId::as_str).collect::<Vec<_>>(),
        }))
    }

    fn tool_update_dag(&mut self, args: &Value) -> Result<Value, String> {
        let scope = self.resolve_scope(args);
        let action = req_str(args, "action")?;
        let ts = Timestamp::new(req_i64(args, "timestamp")?);
        let mut engine = self.load_engine(&scope)?;

        let detail = match action.as_str() {
            "add_step" => {
                let sid = req_str(args, "step_id")?;
                let fid = req_str(args, "frame_id")?;
                let title = req_str(args, "title")?;
                let mut step = FocusStep::new(sid.clone(), fid, title, ts);
                if let Some(w) = args.get("weight").and_then(Value::as_f64) {
                    step = step.with_weight(w);
                }
                if let Some(st) = args.get("status").and_then(Value::as_str) {
                    step = step.with_status(parse_step_status(st)?);
                }
                if let Some(notes) = args.get("notes").and_then(Value::as_str) {
                    step = step.with_notes(notes);
                }
                engine.add_step(step).map_err(err_str)?;
                json!({ "step_id": sid })
            }
            "update_step_status" => {
                let sid = StepId::new(req_str(args, "step_id")?);
                let st = parse_step_status(&req_str(args, "status")?)?;
                let notes = args
                    .get("notes")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);
                engine
                    .update_step_status(&sid, st, notes, ts)
                    .map_err(err_str)?;
                json!({ "step_id": sid, "status": st })
            }
            "add_edge" => {
                let kind = req_str(args, "kind")?;
                let from_id = req_str(args, "from_id")?;
                let to_id = req_str(args, "to_id")?;
                let from_kind = args
                    .get("from_kind")
                    .and_then(Value::as_str)
                    .unwrap_or("frame");
                let to_kind = args
                    .get("to_kind")
                    .and_then(Value::as_str)
                    .unwrap_or("frame");
                let mut edge = match kind.as_str() {
                    "dominance" => FocusEdge::dominance(from_id, to_id),
                    "precedence" => FocusEdge::precedence(
                        parse_node_ref(from_kind, &from_id)?,
                        parse_node_ref(to_kind, &to_id)?,
                    ),
                    other => return Err(format!("unknown edge kind '{other}'")),
                };
                if let Some(w) = args.get("weight").and_then(Value::as_f64) {
                    edge = edge.with_weight(w);
                }
                engine.add_edge(edge.clone(), ts).map_err(err_str)?;
                serde_json::to_value(edge).map_err(err_str)?
            }
            other => return Err(format!("unknown DAG action '{other}'")),
        };

        let ready = engine.ready_steps();
        let rollup = engine.progress_rollup().map_err(err_str)?;
        self.save_engine(&engine)?;

        Ok(json!({
            "scope": scope.as_str(),
            "action": action,
            "detail": detail,
            "ready_steps": ready,
            "progress": rollup,
        }))
    }

    fn tool_pack_context(&mut self, args: &Value) -> Result<Value, String> {
        let scope = self.resolve_scope(args);
        let budget_u64 = args
            .get("budget_tokens")
            .and_then(Value::as_u64)
            .ok_or_else(|| "missing integer 'budget_tokens'".to_owned())?;
        let budget_tokens =
            usize::try_from(budget_u64).map_err(|_| "budget_tokens exceeds usize".to_owned())?;
        let ts = Timestamp::new(req_i64(args, "timestamp")?);

        let mut engine = self.load_engine(&scope)?;
        let packed = engine
            .pack_context_recorded(budget_tokens, ts)
            .map_err(err_str)?;
        self.save_engine(&engine)?;
        serde_json::to_value(packed).map_err(err_str)
    }

    fn tool_inspect(&self, args: &Value) -> Result<Value, String> {
        let scope = self.resolve_scope(args);
        let engine = self.load_engine(&scope)?;
        let ts = args.get("timestamp").and_then(Value::as_i64).map_or_else(
            || {
                engine
                    .export_snapshot()
                    .last_active_at
                    .unwrap_or_else(|| Timestamp::new(0))
            },
            Timestamp::new,
        );

        let rollup = engine.progress_rollup().map_err(err_str)?;
        let activations = engine.activations(ts);
        let ready = engine.ready_steps();
        let blocked = engine.blocked_steps();

        Ok(json!({
            "scope": scope.as_str(),
            "active_frame_id": engine.active_frame().map(|f| f.id.as_str()),
            "stack": engine.focus_stack().iter().map(FrameId::as_str).collect::<Vec<_>>(),
            "frames": engine.frames().collect::<Vec<_>>(),
            "steps": engine.steps().collect::<Vec<_>>(),
            "edges": engine.edges(),
            "candidates": engine.candidates().collect::<Vec<_>>(),
            "ready_steps": ready,
            "blocked_steps": blocked,
            "progress": rollup,
            "activations": activations,
            "event_count": engine.events().len(),
        }))
    }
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

fn opt_str_vec(args: &Value, key: &str) -> Option<Vec<String>> {
    args.get(key).and_then(Value::as_array).map(|arr| {
        arr.iter()
            .filter_map(|v| v.as_str().map(ToOwned::to_owned))
            .collect()
    })
}

fn opt_f64_vec(args: &Value, key: &str) -> Option<Vec<f64>> {
    args.get(key)
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_f64).collect())
}

fn parse_focus_status(raw: &str) -> Result<FocusStatus, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "suspended" => Ok(FocusStatus::Suspended),
        "completed" => Ok(FocusStatus::Completed),
        "archived" => Ok(FocusStatus::Archived),
        "active" => Err("popped frame cannot keep active status".to_owned()),
        other => Err(format!("unknown focus status '{other}'")),
    }
}

fn parse_step_status(raw: &str) -> Result<StepStatus, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "todo" => Ok(StepStatus::Todo),
        "doing" => Ok(StepStatus::Doing),
        "done" => Ok(StepStatus::Done),
        "blocked" => Ok(StepStatus::Blocked),
        "skipped" => Ok(StepStatus::Skipped),
        other => Err(format!("unknown step status '{other}'")),
    }
}

fn parse_node_ref(kind: &str, id: &str) -> Result<NodeRef, String> {
    match kind.trim().to_ascii_lowercase().as_str() {
        "frame" => Ok(NodeRef::Frame(FrameId::new(id))),
        "step" => Ok(NodeRef::Step(StepId::new(id))),
        other => Err(format!("unknown node kind '{other}'")),
    }
}

fn err_str(err: impl std::fmt::Display) -> String {
    err.to_string()
}
