//! Minimal, dependency-light Model Context Protocol (MCP) JSON-RPC 2.0 server.
//!
//! Enabled via the `mcp` Cargo feature, [`McpServer`] exposes any
//! [`MnemonicStore`] implementation over newline-delimited JSON-RPC 2.0 lines
//! (`stdin` / `stdout`), keeping diagnostic logging out of the protocol stream.
//!
//! Supported methods:
//! - `initialize`
//! - `notifications/initialized`, `notifications/cancelled`
//! - `ping`
//! - `shutdown`
//! - `tools/list`
//! - `tools/call` for the six `mnemonic_*` tools:
//!   `mnemonic_save_concept`, `mnemonic_link_concepts`, `mnemonic_due`,
//!   `mnemonic_record_review`, `mnemonic_search`, and `mnemonic_neighborhood`.

use std::collections::HashMap;
use std::io::{self, BufRead, Write};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::concept::{Concept, ConceptId, ConceptLink, LinkKind, ScopeId, SourceRef, Timestamp};
use crate::engine::MnemonicEngine;
use crate::fsrs::{DEFAULT_DESIRED_RETENTION, Parameters, Rating};
use crate::graph::ConceptGraph;
use crate::prompt::DeterministicPromptEngine;
use crate::queue::{self, ConceptState, QueuePolicy};
use crate::store::MnemonicStore;

const SUPPORTED_PROTOCOL_VERSIONS: &[&str] = &["2025-06-18", "2025-03-26", "2024-11-05"];
const DEFAULT_PROTOCOL_VERSION: &str = "2025-03-26";

const PARSE_ERROR: i64 = -32700;
const INVALID_REQUEST: i64 = -32600;
const METHOD_NOT_FOUND: i64 = -32601;
const INVALID_PARAMS: i64 = -32602;

/// Outcome of processing one incoming newline-delimited JSON-RPC message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HandleOutcome {
    /// Emit this single-line JSON-RPC response and keep serving.
    Response(String),
    /// Notification or blank line: emit nothing and keep serving.
    NoResponse,
    /// Graceful `shutdown` handled; optionally emit final response, then exit.
    Shutdown(Option<String>),
}

/// Stateful MCP JSON-RPC 2.0 server wrapping a [`MnemonicEngine`].
#[derive(Debug)]
pub struct McpServer<S> {
    engine: MnemonicEngine<S>,
    default_scope: ScopeId,
}

impl<S: MnemonicStore> McpServer<S> {
    /// Creates an MCP server with default FSRS-5 parameters and `default_scope`.
    pub fn new(store: S, default_scope: ScopeId) -> Self {
        Self {
            engine: MnemonicEngine::with_defaults(store),
            default_scope,
        }
    }

    /// Creates an MCP server with custom FSRS-5 `params` and `default_scope`.
    pub fn with_parameters(store: S, params: Parameters, default_scope: ScopeId) -> Self {
        Self {
            engine: MnemonicEngine::new(store, params),
            default_scope,
        }
    }

    /// Borrows the underlying [`MnemonicEngine`].
    pub fn engine(&self) -> &MnemonicEngine<S> {
        &self.engine
    }

    /// Mutably borrows the underlying [`MnemonicEngine`].
    pub fn engine_mut(&mut self) -> &mut MnemonicEngine<S> {
        &mut self.engine
    }

    /// Processes a single incoming JSON-RPC 2.0 line and returns the [`HandleOutcome`].
    pub fn handle_line(&mut self, line: &str) -> HandleOutcome {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return HandleOutcome::NoResponse;
        }

        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(err) => {
                return HandleOutcome::Response(jsonrpc_err(
                    &Value::Null,
                    PARSE_ERROR,
                    &format!("invalid JSON: {err}"),
                ));
            }
        };

        let Some(obj) = req.as_object() else {
            return HandleOutcome::Response(jsonrpc_err(
                &Value::Null,
                INVALID_REQUEST,
                "JSON-RPC request must be an object",
            ));
        };

        let id = obj.get("id").cloned();
        let is_notification = id.is_none();

        if obj.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
            let err_id = id.unwrap_or(Value::Null);
            return HandleOutcome::Response(jsonrpc_err(
                &err_id,
                INVALID_REQUEST,
                "missing or unsupported jsonrpc version (expected \"2.0\")",
            ));
        }

        let Some(method) = obj.get("method").and_then(Value::as_str) else {
            let err_id = id.unwrap_or(Value::Null);
            return HandleOutcome::Response(jsonrpc_err(
                &err_id,
                INVALID_REQUEST,
                "missing string field 'method'",
            ));
        };

        let params = obj.get("params").cloned().unwrap_or(Value::Null);

        if is_notification {
            if method == "shutdown" {
                return HandleOutcome::Shutdown(None);
            }
            return HandleOutcome::NoResponse;
        }

        let req_id = id.unwrap_or(Value::Null);
        if method == "shutdown" {
            return HandleOutcome::Shutdown(Some(jsonrpc_ok(&req_id, &json!({}))));
        }

        HandleOutcome::Response(self.dispatch_request(&req_id, method, params))
    }

    /// Runs the newline-delimited stdio loop over `reader` and `writer` until EOF or `shutdown`.
    ///
    /// # Errors
    ///
    /// Returns any underlying I/O error from reading lines or writing/flushing responses.
    pub fn serve<R: BufRead, W: Write>(&mut self, reader: R, mut writer: W) -> io::Result<()> {
        for line_res in reader.lines() {
            let line = line_res?;
            match self.handle_line(&line) {
                HandleOutcome::Response(resp) => {
                    writeln!(writer, "{resp}")?;
                    writer.flush()?;
                }
                HandleOutcome::NoResponse => {}
                HandleOutcome::Shutdown(maybe_resp) => {
                    if let Some(resp) = maybe_resp {
                        writeln!(writer, "{resp}")?;
                        writer.flush()?;
                    }
                    break;
                }
            }
        }
        Ok(())
    }

    fn dispatch_request(&mut self, id: &Value, method: &str, params: Value) -> String {
        match method {
            "initialize" => jsonrpc_ok(id, &handle_initialize(&params)),
            "ping" => jsonrpc_ok(id, &json!({})),
            "tools/list" => jsonrpc_ok(id, &handle_tools_list()),
            "tools/call" => self.handle_tools_call(id, params),
            _ => jsonrpc_err(id, METHOD_NOT_FOUND, &format!("unknown method '{method}'")),
        }
    }

    fn handle_tools_call(&mut self, id: &Value, params: Value) -> String {
        #[derive(Deserialize)]
        struct CallParams {
            name: String,
            #[serde(default)]
            arguments: Value,
        }

        let parsed: CallParams = match serde_json::from_value(params) {
            Ok(p) => p,
            Err(err) => {
                return jsonrpc_err(
                    id,
                    INVALID_PARAMS,
                    &format!("invalid tools/call params: {err}"),
                );
            }
        };

        let args = if parsed.arguments.is_null() {
            json!({})
        } else {
            parsed.arguments
        };

        let tool_result = match parsed.name.as_str() {
            "mnemonic_save_concept" => self.tool_save_concept(args),
            "mnemonic_link_concepts" => self.tool_link_concepts(args),
            "mnemonic_due" => self.tool_due(args),
            "mnemonic_record_review" => self.tool_record_review(args),
            "mnemonic_search" => self.tool_search(args),
            "mnemonic_neighborhood" => self.tool_neighborhood(args),
            other => {
                return jsonrpc_err(id, INVALID_PARAMS, &format!("unknown tool '{other}'"));
            }
        };

        let body = match tool_result {
            Ok(payload) => tool_ok(&payload),
            Err(message) => tool_err(&message),
        };
        jsonrpc_ok(id, &body)
    }

    fn resolve_scope(&self, scope: Option<&str>) -> ScopeId {
        match scope.map(str::trim) {
            Some(s) if !s.is_empty() => ScopeId::new(s),
            _ => self.default_scope.clone(),
        }
    }

    fn tool_save_concept(&mut self, args: Value) -> Result<Value, String> {
        #[derive(Deserialize)]
        struct SourceInput {
            uri: String,
            #[serde(default)]
            excerpt: Option<String>,
        }
        #[derive(Deserialize)]
        struct Args {
            id: String,
            title: String,
            intuition: String,
            #[serde(default)]
            formal_anchor: Option<String>,
            #[serde(default)]
            where_it_breaks: Option<String>,
            #[serde(default)]
            topics: Vec<String>,
            #[serde(default)]
            sources: Vec<SourceInput>,
            #[serde(default)]
            scope: Option<String>,
            #[serde(default)]
            now_unix_secs: Option<i64>,
        }

        let input: Args = parse_args(args)?;
        let id_trimmed = input.id.trim();
        if id_trimmed.is_empty() {
            return Err("concept 'id' cannot be empty".to_owned());
        }

        let scope = self.resolve_scope(input.scope.as_deref());
        let concept_id = ConceptId::new(id_trimmed);
        let now = resolve_timestamp(input.now_unix_secs);

        let existing = self
            .engine
            .store()
            .get_concept(&scope, &concept_id)
            .map_err(|e| e.to_string())?;
        let created = existing.is_none();
        let created_at = existing.map_or(now, |c| c.created_at);

        let sources: Vec<SourceRef> = input
            .sources
            .into_iter()
            .map(|s| match s.excerpt {
                Some(ex) => SourceRef::new(s.uri).with_excerpt(ex),
                None => SourceRef::new(s.uri),
            })
            .collect();

        let concept = Concept {
            id: concept_id.clone(),
            scope: scope.clone(),
            title: input.title,
            intuition: input.intuition,
            formal_anchor: input.formal_anchor,
            where_it_breaks: input.where_it_breaks,
            topics: input.topics,
            sources,
            created_at,
            updated_at: now,
        };

        self.engine
            .capture_concept(concept.clone())
            .map_err(|e| e.to_string())?;
        let state = self
            .engine
            .store()
            .get_state(&scope, &concept_id)
            .map_err(|e| e.to_string())?;

        Ok(json!({
            "created": created,
            "concept": concept,
            "state": state,
        }))
    }

    fn tool_link_concepts(&mut self, args: Value) -> Result<Value, String> {
        #[derive(Deserialize)]
        struct Args {
            from: String,
            to: String,
            kind: String,
            #[serde(default)]
            rationale: Option<String>,
            #[serde(default)]
            scope: Option<String>,
            #[serde(default)]
            now_unix_secs: Option<i64>,
        }

        let input: Args = parse_args(args)?;
        let scope = self.resolve_scope(input.scope.as_deref());
        let kind = parse_link_kind(&input.kind)?;
        let now = resolve_timestamp(input.now_unix_secs);

        let mut link = ConceptLink::new(scope.clone(), input.from, input.to, kind, now);
        if let Some(rationale) = input.rationale
            && !rationale.trim().is_empty()
        {
            link = link.with_rationale(rationale);
        }

        self.engine
            .link_concepts(link.clone())
            .map_err(|e| e.to_string())?;

        let concepts = self
            .engine
            .store()
            .list_concepts(&scope)
            .map_err(|e| e.to_string())?;
        let links = self
            .engine
            .store()
            .list_links(&scope)
            .map_err(|e| e.to_string())?;
        let has_prerequisite_cycle = ConceptGraph::new(&concepts, &links).has_prerequisite_cycle();

        Ok(json!({
            "link": link,
            "has_prerequisite_cycle": has_prerequisite_cycle,
        }))
    }

    fn tool_due(&self, args: Value) -> Result<Value, String> {
        #[derive(Deserialize)]
        struct Args {
            #[serde(default)]
            scope: Option<String>,
            #[serde(default)]
            limit: Option<usize>,
            #[serde(default)]
            topic_focus: Option<String>,
            #[serde(default)]
            include_new: Option<bool>,
            #[serde(default)]
            include_upcoming: Option<bool>,
            #[serde(default)]
            desired_retention: Option<f64>,
            #[serde(default)]
            now_unix_secs: Option<i64>,
        }

        let input: Args = parse_args(args)?;
        let scope = self.resolve_scope(input.scope.as_deref());
        let now = resolve_timestamp(input.now_unix_secs);

        let desired_retention = input.desired_retention.unwrap_or(DEFAULT_DESIRED_RETENTION);
        if !desired_retention.is_finite() || desired_retention <= 0.0 || desired_retention >= 1.0 {
            return Err(format!(
                "desired_retention must be finite and in (0.0, 1.0), got {desired_retention}"
            ));
        }

        let policy = QueuePolicy {
            desired_retention,
            topic_focus: input.topic_focus,
            include_new: input.include_new.unwrap_or(true),
            include_upcoming: input.include_upcoming.unwrap_or(false),
            limit: Some(input.limit.unwrap_or(10).clamp(1, 100)),
            ..QueuePolicy::default()
        };

        let queue = self
            .engine
            .due_queue(&scope, now, &policy)
            .map_err(|e| e.to_string())?;

        let concepts = self
            .engine
            .store()
            .list_concepts(&scope)
            .map_err(|e| e.to_string())?;
        let concept_map: HashMap<ConceptId, Concept> =
            concepts.into_iter().map(|c| (c.id.clone(), c)).collect();
        let evaluator = DeterministicPromptEngine;

        let mut enriched = Vec::with_capacity(queue.len());
        for item in queue {
            let concept = concept_map.get(&item.concept_id);
            let suggested_prompt = self
                .engine
                .prompt_for_concept(&scope, &item.concept_id, &evaluator, None)
                .ok();
            enriched.push(json!({
                "queue": item,
                "intuition": concept.map(|c| &c.intuition),
                "formal_anchor": concept.and_then(|c| c.formal_anchor.as_ref()),
                "where_it_breaks": concept.and_then(|c| c.where_it_breaks.as_ref()),
                "topics": concept.map(|c| &c.topics),
                "suggested_prompt": suggested_prompt,
            }));
        }

        Ok(json!({
            "scope": scope,
            "evaluated_at": now.to_string(),
            "evaluated_at_unix_secs": now.unix_secs(),
            "count": enriched.len(),
            "items": enriched,
        }))
    }

    fn tool_record_review(&mut self, args: Value) -> Result<Value, String> {
        #[derive(Deserialize)]
        struct Args {
            concept_id: String,
            rating: String,
            #[serde(default)]
            prompt_used: Option<String>,
            #[serde(default)]
            response_summary: Option<String>,
            #[serde(default)]
            scope: Option<String>,
            #[serde(default)]
            reviewed_at_unix_secs: Option<i64>,
            #[serde(default)]
            now_unix_secs: Option<i64>,
        }

        let input: Args = parse_args(args)?;
        let scope = self.resolve_scope(input.scope.as_deref());
        let concept_id = ConceptId::new(input.concept_id.trim());
        let rating = parse_rating(&input.rating)?;
        let reviewed_at = resolve_timestamp(input.reviewed_at_unix_secs.or(input.now_unix_secs));

        let outcome = self
            .engine
            .record_review(
                &scope,
                &concept_id,
                rating,
                reviewed_at,
                input.prompt_used,
                input.response_summary,
            )
            .map_err(|e| e.to_string())?;

        let state = self
            .engine
            .store()
            .get_state(&scope, &concept_id)
            .map_err(|e| e.to_string())?;

        Ok(json!({
            "scope": scope,
            "concept_id": concept_id,
            "rating": rating.to_string(),
            "reviewed_at": reviewed_at.to_string(),
            "reviewed_at_unix_secs": reviewed_at.unix_secs(),
            "retrievability_before": outcome.retrievability_before,
            "state_after": outcome.state,
            "next_interval_days": outcome.next_interval_days,
            "stability_ratio": outcome.stability_ratio,
            "next_due_at": state.as_ref().and_then(|s| s.next_due_at).map(|t| t.to_string()),
            "review_count": state.as_ref().map_or(0, |s| s.review_count),
            "lapse_count": state.as_ref().map_or(0, |s| s.lapse_count),
        }))
    }

    fn tool_search(&self, args: Value) -> Result<Value, String> {
        #[derive(Deserialize)]
        struct Args {
            #[serde(default)]
            query: String,
            #[serde(default)]
            topic: Option<String>,
            #[serde(default)]
            limit: Option<usize>,
            #[serde(default)]
            scope: Option<String>,
            #[serde(default)]
            now_unix_secs: Option<i64>,
        }

        let input: Args = parse_args(args)?;
        let scope = self.resolve_scope(input.scope.as_deref());
        let now = resolve_timestamp(input.now_unix_secs);
        let needle = input.query.trim().to_ascii_lowercase();
        let topic_filter = input
            .topic
            .as_deref()
            .map(str::trim)
            .filter(|t| !t.is_empty());
        let limit = input.limit.unwrap_or(20).clamp(1, 200);
        let policy = QueuePolicy::default();

        let concepts = self
            .engine
            .store()
            .list_concepts(&scope)
            .map_err(|e| e.to_string())?;
        let states: HashMap<ConceptId, ConceptState> = self
            .engine
            .store()
            .list_states(&scope)
            .map_err(|e| e.to_string())?
            .into_iter()
            .map(|s| (s.concept_id.clone(), s))
            .collect();

        let mut scored: Vec<(u8, Concept, Option<f64>, String, u32, u32)> = Vec::new();
        for concept in concepts {
            if let Some(tf) = topic_filter
                && !concept.topics.iter().any(|t| t.eq_ignore_ascii_case(tf))
            {
                continue;
            }
            let Some(rank) = search_rank(&concept, &needle) else {
                continue;
            };
            let state = states.get(&concept.id);
            let retrievability = state.and_then(|s| queue::evaluate_retrievability(s, now));
            let health = queue::classify_health(retrievability, &policy).to_string();
            let review_count = state.map_or(0, |s| s.review_count);
            let lapse_count = state.map_or(0, |s| s.lapse_count);
            scored.push((
                rank,
                concept,
                retrievability,
                health,
                review_count,
                lapse_count,
            ));
        }

        scored.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.id.cmp(&b.1.id)));
        let total_matches = scored.len();
        scored.truncate(limit);

        let items: Vec<Value> = scored
            .into_iter()
            .map(
                |(_, c, retrievability, health, review_count, lapse_count)| {
                    json!({
                        "concept": c,
                        "retrievability": retrievability,
                        "health": health,
                        "review_count": review_count,
                        "lapse_count": lapse_count,
                    })
                },
            )
            .collect();

        Ok(json!({
            "scope": scope,
            "total_matches": total_matches,
            "items": items,
        }))
    }

    fn tool_neighborhood(&self, args: Value) -> Result<Value, String> {
        #[derive(Deserialize)]
        struct Args {
            concept_id: String,
            #[serde(default)]
            max_hops: Option<usize>,
            #[serde(default)]
            scope: Option<String>,
            #[serde(default)]
            now_unix_secs: Option<i64>,
        }

        let input: Args = parse_args(args)?;
        let scope = self.resolve_scope(input.scope.as_deref());
        let concept_id = ConceptId::new(input.concept_id.trim());
        let max_hops = input.max_hops.unwrap_or(1).clamp(1, 3);
        let now = resolve_timestamp(input.now_unix_secs);
        let policy = QueuePolicy::default();

        let snapshot = self
            .engine
            .concept_snapshot(&scope, &concept_id, now, &policy)
            .map_err(|e| e.to_string())?;

        let concepts = self
            .engine
            .store()
            .list_concepts(&scope)
            .map_err(|e| e.to_string())?;
        let links = self
            .engine
            .store()
            .list_links(&scope)
            .map_err(|e| e.to_string())?;
        let graph = ConceptGraph::new(&concepts, &links);
        let hood = graph.local_neighborhood(&concept_id, max_hops);

        let related_concepts: Vec<&Concept> =
            hood.as_ref().map_or_else(Vec::new, |h| h.related.clone());
        let neighborhood_links: Vec<&ConceptLink> =
            hood.as_ref().map_or_else(Vec::new, |h| h.links.clone());

        let reviews = self
            .engine
            .store()
            .list_reviews(&scope, &concept_id)
            .map_err(|e| e.to_string())?;
        let total_reviews = reviews.len();
        let start = total_reviews.saturating_sub(5);
        let recent_reviews = &reviews[start..];

        Ok(json!({
            "snapshot": snapshot,
            "max_hops": max_hops,
            "related_concepts": related_concepts,
            "links": neighborhood_links,
            "total_reviews": total_reviews,
            "recent_reviews": recent_reviews,
        }))
    }
}

fn handle_initialize(params: &Value) -> Value {
    let requested = params
        .get("protocolVersion")
        .and_then(Value::as_str)
        .unwrap_or(DEFAULT_PROTOCOL_VERSION);
    let protocol_version = if SUPPORTED_PROTOCOL_VERSIONS.contains(&requested) {
        requested
    } else {
        DEFAULT_PROTOCOL_VERSION
    };

    json!({
        "protocolVersion": protocol_version,
        "capabilities": {
            "tools": {
                "listChanged": false
            }
        },
        "serverInfo": {
            "name": "bunyan-mnemonic",
            "version": env!("CARGO_PKG_VERSION"),
        }
    })
}

fn handle_tools_list() -> Value {
    json!({
        "tools": [
            tool_def_save_concept(),
            tool_def_link_concepts(),
            tool_def_due(),
            tool_def_record_review(),
            tool_def_search(),
            tool_def_neighborhood(),
        ]
    })
}

fn tool_def_save_concept() -> Value {
    json!({
        "name": "mnemonic_save_concept",
        "description": "Save or update an atomic concept with core intuition, optional formal anchor, explicit failure boundary (where_it_breaks), topics, and source references.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "id": { "type": "string", "description": "Unique concept slug within the scope (e.g. 'transactional-outbox')." },
                "title": { "type": "string", "description": "Short human title for the atomic concept." },
                "intuition": { "type": "string", "description": "Why the mechanism holds and how it works in plain words." },
                "formal_anchor": { "type": "string", "description": "Optional equation, invariant, or precise technical statement." },
                "where_it_breaks": { "type": "string", "description": "Assumptions or edge cases under which the idea fails." },
                "topics": { "type": "array", "items": { "type": "string" }, "description": "Topic tags for session filtering." },
                "sources": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "uri": { "type": "string" },
                            "excerpt": { "type": "string" }
                        },
                        "required": ["uri"]
                    }
                },
                "scope": { "type": "string", "description": "Optional multi-tenant scope override." },
                "now_unix_secs": { "type": "integer", "description": "Optional deterministic UTC Unix seconds timestamp." }
            },
            "required": ["id", "title", "intuition"]
        }
    })
}

fn tool_def_link_concepts() -> Value {
    json!({
        "name": "mnemonic_link_concepts",
        "description": "Create or update a typed directed Zettelkasten link (from --[kind]--> to) between two concepts in the same scope.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "from": { "type": "string", "description": "Source concept ID." },
                "to": { "type": "string", "description": "Target concept ID." },
                "kind": {
                    "type": "string",
                    "enum": ["requires", "solves", "contrasts_with", "part_of", "extends"],
                    "description": "Directed relationship type."
                },
                "rationale": { "type": "string", "description": "Short explanation of why the relationship holds." },
                "scope": { "type": "string", "description": "Optional multi-tenant scope override." },
                "now_unix_secs": { "type": "integer", "description": "Optional deterministic UTC Unix seconds timestamp." }
            },
            "required": ["from", "to", "kind"]
        }
    })
}

fn tool_def_due() -> Value {
    json!({
        "name": "mnemonic_due",
        "description": "Evaluate live FSRS-5 retrievability and return concepts ranked by urgency and prerequisite readiness, together with suggested elaborative prompts.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scope": { "type": "string", "description": "Optional multi-tenant scope override." },
                "limit": { "type": "integer", "minimum": 1, "maximum": 100, "description": "Max concepts to return (default 10)." },
                "topic_focus": { "type": "string", "description": "Optional topic tag to boost in priority ranking." },
                "include_new": { "type": "boolean", "description": "Include never-reviewed concepts (default true)." },
                "include_upcoming": { "type": "boolean", "description": "Include non-due fading/solid concepts (default false)." },
                "desired_retention": { "type": "number", "description": "Target recall floor in (0, 1) (default 0.90)." },
                "now_unix_secs": { "type": "integer", "description": "Optional evaluation UTC Unix seconds timestamp." }
            }
        }
    })
}

fn tool_def_record_review() -> Value {
    json!({
        "name": "mnemonic_record_review",
        "description": "Apply a graded active-recall review (again, hard, good, easy) using FSRS-5, updating concept memory state and appending an immutable ReviewRecord.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "concept_id": { "type": "string", "description": "Reviewed concept ID." },
                "rating": {
                    "type": "string",
                    "enum": ["again", "hard", "good", "easy"],
                    "description": "Recall grade."
                },
                "prompt_used": { "type": "string", "description": "Elaborative question posed to the learner." },
                "response_summary": { "type": "string", "description": "Concise summary of the learner's explanation." },
                "scope": { "type": "string", "description": "Optional multi-tenant scope override." },
                "reviewed_at_unix_secs": { "type": "integer", "description": "Optional review timestamp in UTC Unix seconds." }
            },
            "required": ["concept_id", "rating"]
        }
    })
}

fn tool_def_search() -> Value {
    json!({
        "name": "mnemonic_search",
        "description": "Search stored concepts by keyword across ID, title, intuition, formal anchor, where_it_breaks, and topics, with live FSRS health metadata.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": { "type": "string", "description": "Case-insensitive keyword query (empty lists all concepts)." },
                "topic": { "type": "string", "description": "Optional exact topic filter." },
                "limit": { "type": "integer", "minimum": 1, "maximum": 200, "description": "Max concepts to return (default 20)." },
                "scope": { "type": "string", "description": "Optional multi-tenant scope override." },
                "now_unix_secs": { "type": "integer", "description": "Optional evaluation UTC Unix seconds timestamp." }
            }
        }
    })
}

fn tool_def_neighborhood() -> Value {
    json!({
        "name": "mnemonic_neighborhood",
        "description": "Fetch a concept's full live snapshot (DSR state, retrievability, prerequisite readiness), its Zettelkasten neighborhood, and recent review history.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "concept_id": { "type": "string", "description": "Focal concept ID." },
                "max_hops": { "type": "integer", "minimum": 1, "maximum": 3, "description": "Undirected traversal depth (default 1)." },
                "scope": { "type": "string", "description": "Optional multi-tenant scope override." },
                "now_unix_secs": { "type": "integer", "description": "Optional evaluation UTC Unix seconds timestamp." }
            },
            "required": ["concept_id"]
        }
    })
}

fn parse_args<T: for<'de> Deserialize<'de>>(args: Value) -> Result<T, String> {
    serde_json::from_value(args).map_err(|err| format!("invalid tool arguments: {err}"))
}

fn resolve_timestamp(unix_secs: Option<i64>) -> Timestamp {
    unix_secs.map_or_else(Timestamp::now, Timestamp::from_unix_secs)
}

fn parse_link_kind(raw: &str) -> Result<LinkKind, String> {
    let normalized = raw.trim().to_ascii_lowercase().replace(['-', ' '], "_");
    match normalized.as_str() {
        "requires" => Ok(LinkKind::Requires),
        "solves" => Ok(LinkKind::Solves),
        "contrasts_with" | "contrastswith" => Ok(LinkKind::ContrastsWith),
        "part_of" | "partof" => Ok(LinkKind::PartOf),
        "extends" => Ok(LinkKind::Extends),
        other => Err(format!(
            "unsupported link kind '{other}' (expected requires, solves, contrasts_with, part_of, or extends)"
        )),
    }
}

fn parse_rating(raw: &str) -> Result<Rating, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "again" | "1" => Ok(Rating::Again),
        "hard" | "2" => Ok(Rating::Hard),
        "good" | "3" => Ok(Rating::Good),
        "easy" | "4" => Ok(Rating::Easy),
        other => Err(format!(
            "unsupported rating '{other}' (expected again, hard, good, or easy)"
        )),
    }
}

fn search_rank(concept: &Concept, needle_lower: &str) -> Option<u8> {
    if needle_lower.is_empty() {
        return Some(3);
    }
    let id_lower = concept.id.as_str().to_ascii_lowercase();
    let title_lower = concept.title.to_ascii_lowercase();
    if id_lower == needle_lower || title_lower == needle_lower {
        return Some(0);
    }
    if id_lower.contains(needle_lower) || title_lower.contains(needle_lower) {
        return Some(1);
    }
    let in_body = concept
        .intuition
        .to_ascii_lowercase()
        .contains(needle_lower)
        || concept
            .formal_anchor
            .as_deref()
            .is_some_and(|s| s.to_ascii_lowercase().contains(needle_lower))
        || concept
            .where_it_breaks
            .as_deref()
            .is_some_and(|s| s.to_ascii_lowercase().contains(needle_lower))
        || concept
            .topics
            .iter()
            .any(|t| t.to_ascii_lowercase().contains(needle_lower));
    in_body.then_some(2)
}

fn tool_ok(payload: &impl Serialize) -> Value {
    let text = serde_json::to_string_pretty(payload).unwrap_or_else(|_| "{}".to_owned());
    json!({
        "content": [{ "type": "text", "text": text }],
        "isError": false,
    })
}

fn tool_err(message: &str) -> Value {
    json!({
        "content": [{ "type": "text", "text": message }],
        "isError": true,
    })
}

fn jsonrpc_ok(id: &Value, result: &Value) -> String {
    serde_json::to_string(&json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result,
    }))
    .unwrap_or_else(|_| r#"{"jsonrpc":"2.0","id":null,"result":{}}"#.to_owned())
}

fn jsonrpc_err(id: &Value, code: i64, message: &str) -> String {
    serde_json::to_string(&json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message,
        }
    }))
    .unwrap_or_else(|_| {
        r#"{"jsonrpc":"2.0","id":null,"error":{"code":-32603,"message":"internal serialization error"}}"#.to_owned()
    })
}
