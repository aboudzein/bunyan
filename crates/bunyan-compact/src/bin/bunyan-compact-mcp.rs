//! Stdio JSON-RPC 2.0 MCP server for `bunyan-compact`.
//!
//! Exposes six context-compaction, KV-cache analysis, and lossless `page_in`
//! tools backed by [`SqliteCompactStore`]:
//!
//! - `compact_append_item`
//! - `compact_mark_epistemic`
//! - `compact_evaluate_trigger`
//! - `compact_run`
//! - `compact_page_in`
//! - `compact_estimate_cache_cost`
//!
//! Configuration flags / environment variables:
//! - `--db <path>` or `BUNYAN_COMPACT_DB` (defaults to `~/.bunyan/compact.db`)
//! - `--scope <scope>` or `BUNYAN_COMPACT_SCOPE` (defaults to `"default"`)
//!
//! All diagnostic logs go strictly to `stderr` so `stdout` carries pure
//! newline-delimited JSON-RPC 2.0 messages.

use std::env;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::str::FromStr;

use bunyan_compact::{
    CacheLayer, ClaimRef, CompactEngine, CompactRequest, ContextItem,
    DeterministicExtractiveSummarizer, EpistemicState, ItemId, ItemKind, ScopeId, SessionId,
    SqliteCompactStore, TaskId, Timestamp, TriggerCheckRequest, parse_timestamp,
};
use serde_json::{Value, json};

const PROTOCOL_VERSION: &str = "2024-11-05";

struct Config {
    db_path: PathBuf,
    default_scope: ScopeId,
}

fn main() {
    let config = match parse_args() {
        Ok(Some(c)) => c,
        Ok(None) => return,
        Err(msg) => {
            eprintln!("bunyan-compact-mcp error: {msg}");
            std::process::exit(2);
        }
    };

    let store = match SqliteCompactStore::open(&config.db_path) {
        Ok(s) => s,
        Err(err) => {
            eprintln!(
                "failed to open compact SQLite database at '{}': {err}",
                config.db_path.display()
            );
            std::process::exit(1);
        }
    };

    eprintln!(
        "bunyan-compact-mcp listening on stdio (db={}, default_scope={})",
        config.db_path.display(),
        config.default_scope
    );

    let mut engine = CompactEngine::with_defaults(store);
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = stdout.lock();

    for line_res in stdin.lock().lines() {
        let line = match line_res {
            Ok(l) => l,
            Err(err) => {
                eprintln!("stdin read error: {err}");
                break;
            }
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(resp) = handle_line(&mut engine, &config.default_scope, trimmed) {
            let serialized = serde_json::to_string(&resp).unwrap_or_else(|e| {
                format!(
                    r#"{{"jsonrpc":"2.0","id":null,"error":{{"code":-32603,"message":"{e}"}}}}"#
                )
            });
            if let Err(err) = writeln!(out, "{serialized}") {
                eprintln!("stdout write error: {err}");
                break;
            }
            if let Err(err) = out.flush() {
                eprintln!("stdout flush error: {err}");
                break;
            }
        }
    }
}

fn parse_args() -> Result<Option<Config>, String> {
    let mut db_path: Option<PathBuf> = env::var_os("BUNYAN_COMPACT_DB").map(PathBuf::from);
    let mut default_scope =
        env::var("BUNYAN_COMPACT_SCOPE").unwrap_or_else(|_| "default".to_owned());

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--db" => {
                let val = args
                    .next()
                    .ok_or_else(|| "--db requires a file path argument".to_owned())?;
                db_path = Some(PathBuf::from(val));
            }
            "--scope" => {
                default_scope = args
                    .next()
                    .ok_or_else(|| "--scope requires a scope string argument".to_owned())?;
            }
            "--help" | "-h" => {
                eprintln!(
                    "bunyan-compact-mcp [--db <path>] [--scope <scope>]\n\n\
                     Environment variables:\n  \
                     BUNYAN_COMPACT_DB     SQLite path (default: ~/.bunyan/compact.db)\n  \
                     BUNYAN_COMPACT_SCOPE  Default ScopeId (default: default)"
                );
                return Ok(None);
            }
            other => return Err(format!("unknown argument '{other}'")),
        }
    }

    let resolved_db = match db_path {
        Some(p) => p,
        None => default_db_path(),
    };
    if default_scope.trim().is_empty() {
        return Err("default scope cannot be empty".to_owned());
    }

    Ok(Some(Config {
        db_path: resolved_db,
        default_scope: ScopeId::new(default_scope),
    }))
}

fn default_db_path() -> PathBuf {
    if let Some(home) = env::var_os("HOME") {
        PathBuf::from(home).join(".bunyan").join("compact.db")
    } else {
        PathBuf::from(".bunyan").join("compact.db")
    }
}

fn handle_line(
    engine: &mut CompactEngine<SqliteCompactStore>,
    default_scope: &ScopeId,
    line: &str,
) -> Option<Value> {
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

    let id = req.get("id").cloned();
    let Some(method) = req.get("method").and_then(Value::as_str) else {
        return id.map(|req_id| json_error(&req_id, -32600, "missing JSON-RPC method"));
    };
    let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

    let result = match method {
        "initialize" => Ok(json!({
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {
                "tools": {
                    "listChanged": false
                }
            },
            "serverInfo": {
                "name": "bunyan-compact-mcp",
                "version": env!("CARGO_PKG_VERSION")
            }
        })),
        "notifications/initialized" => return None,
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({ "tools": tool_definitions() })),
        "tools/call" => handle_tool_call(engine, default_scope, &params),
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

fn handle_tool_call(
    engine: &mut CompactEngine<SqliteCompactStore>,
    default_scope: &ScopeId,
    params: &Value,
) -> Result<Value, (i64, String)> {
    let tool_name = params
        .get("name")
        .and_then(Value::as_str)
        .ok_or((-32602, "missing tool name".to_owned()))?;
    let args = params
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| json!({}));

    let payload = match tool_name {
        "compact_append_item" => tool_append_item(engine, default_scope, &args),
        "compact_mark_epistemic" => tool_mark_epistemic(engine, default_scope, &args),
        "compact_evaluate_trigger" => tool_evaluate_trigger(engine, default_scope, &args),
        "compact_run" => tool_run(engine, default_scope, &args),
        "compact_page_in" => tool_page_in(engine, default_scope, &args),
        "compact_estimate_cache_cost" => tool_estimate_cache_cost(engine, &args),
        other => return Err((-32601, format!("unknown tool '{other}'"))),
    };

    match payload {
        Ok(data) => Ok(tool_success(&data)),
        Err(err_msg) => Ok(tool_error(&err_msg)),
    }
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

fn tool_append_item(
    engine: &mut CompactEngine<SqliteCompactStore>,
    default_scope: &ScopeId,
    args: &Value,
) -> Result<Value, String> {
    let scope = resolve_scope(args, default_scope);
    let item_id = required_str(args, "item_id")?;
    let session_id = required_str(args, "session_id")?;
    let kind_str = required_str(args, "kind")?;
    let kind = ItemKind::from_str(&kind_str).map_err(|e| e.to_string())?;
    let content = required_str(args, "content")?;
    let turn_index = required_u32(args, "turn_index")?;
    let timestamp = parse_opt_timestamp(args, "timestamp")?.unwrap_or_else(Timestamp::now);

    let mut item = ContextItem::new(
        item_id.clone(),
        scope.clone(),
        session_id.clone(),
        kind,
        content,
        turn_index,
        timestamp,
    );

    if let Some(tokens) = optional_u32(args, "tokens")? {
        item = item.with_tokens(tokens);
    }
    if let Some(layer_str) = optional_str(args, "layer") {
        let layer = CacheLayer::from_str(&layer_str).map_err(|e| e.to_string())?;
        item = item.with_layer(layer);
    }
    if let Some(tasks) = optional_string_vec(args, "linked_tasks") {
        item = item.with_linked_tasks(tasks.into_iter().map(TaskId::new).collect());
    }
    if let Some(claims) = optional_string_vec(args, "linked_claims") {
        item = item.with_linked_claims(claims.into_iter().map(ClaimRef::new).collect());
    }
    if let Some(ep_state) = parse_opt_epistemic(args)? {
        item = item.with_epistemic(ep_state);
    }
    if let Some(pinned) = args.get("pinned").and_then(Value::as_bool) {
        item = item.with_pinned(pinned);
    }
    if let Some(generation) = optional_u32(args, "summary_generation")? {
        item = item.with_summary_generation(generation);
    }

    let tokens = item.tokens;
    let layer = item.layer;
    engine.append_item(item).map_err(|e| e.to_string())?;

    Ok(json!({
        "status": "appended",
        "scope": scope.as_str(),
        "session_id": session_id,
        "item_id": item_id,
        "layer": layer.as_str(),
        "tokens": tokens,
    }))
}

fn tool_mark_epistemic(
    engine: &mut CompactEngine<SqliteCompactStore>,
    default_scope: &ScopeId,
    args: &Value,
) -> Result<Value, String> {
    let scope = resolve_scope(args, default_scope);
    let item_id = ItemId::new(required_str(args, "item_id")?);
    let epistemic = parse_required_epistemic(args)?;
    let updated = engine
        .mark_epistemic(&scope, &item_id, epistemic)
        .map_err(|e| e.to_string())?;

    Ok(json!({
        "scope": updated.scope.as_str(),
        "item_id": updated.id.as_str(),
        "epistemic": updated.epistemic,
    }))
}

fn tool_evaluate_trigger(
    engine: &CompactEngine<SqliteCompactStore>,
    default_scope: &ScopeId,
    args: &Value,
) -> Result<Value, String> {
    let scope = resolve_scope(args, default_scope);
    let session_id = SessionId::new(required_str(args, "session_id")?);
    let req = TriggerCheckRequest {
        scope,
        session_id,
        current_turn: required_u32(args, "current_turn")?,
        projected_compact_tokens: optional_u32(args, "projected_compact_tokens")?.unwrap_or(4_000),
        remaining_turns: optional_u32(args, "remaining_turns")?.unwrap_or(8),
        avg_new_tokens_per_turn: optional_u32(args, "avg_new_tokens_per_turn")?.unwrap_or(1_000),
        wake_packet_tokens: optional_u32(args, "wake_packet_tokens")?.unwrap_or(200),
        idle_secs: optional_u64(args, "idle_secs")?.unwrap_or(60),
    };
    let eval = engine.evaluate_trigger(&req).map_err(|e| e.to_string())?;
    serde_json::to_value(eval).map_err(|e| e.to_string())
}

fn tool_run(
    engine: &mut CompactEngine<SqliteCompactStore>,
    default_scope: &ScopeId,
    args: &Value,
) -> Result<Value, String> {
    let scope = resolve_scope(args, default_scope);
    let session_id = SessionId::new(required_str(args, "session_id")?);
    let current_turn = required_u32(args, "current_turn")?;
    let target_token_budget = required_u32(args, "target_token_budget")?;
    let last_k_turns = optional_u32(args, "last_k_turns")?.unwrap_or(4);
    let timestamp = parse_opt_timestamp(args, "timestamp")?.unwrap_or_else(Timestamp::now);
    let active_tasks = optional_string_vec(args, "active_tasks")
        .unwrap_or_default()
        .into_iter()
        .map(TaskId::new)
        .collect();

    let wake_items = match optional_str(args, "wake_packet") {
        Some(text) if !text.trim().is_empty() => vec![
            ContextItem::new(
                format!("wake-t{current_turn}"),
                scope.clone(),
                session_id.clone(),
                ItemKind::TaskState,
                text,
                current_turn,
                timestamp,
            )
            .with_layer(CacheLayer::WakePacket),
        ],
        _ => Vec::new(),
    };

    let req = CompactRequest {
        scope,
        session_id,
        current_turn,
        timestamp,
        target_token_budget,
        last_k_turns,
        active_tasks,
        wake_items,
        checkpoint_id: optional_str(args, "checkpoint_id").map(Into::into),
        remaining_turns: optional_u32(args, "remaining_turns")?.unwrap_or(8),
        avg_new_tokens_per_turn: optional_u32(args, "avg_new_tokens_per_turn")?.unwrap_or(1_000),
        idle_secs: optional_u64(args, "idle_secs")?.unwrap_or(60),
    };

    let use_summarizer = args
        .get("use_extractive_summarizer")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let max_summary_tokens = optional_u32(args, "max_summary_tokens")?.unwrap_or(400);

    let receipt = if use_summarizer {
        engine
            .compact_with_summarizer(req, &DeterministicExtractiveSummarizer, max_summary_tokens)
            .map_err(|e| e.to_string())?
    } else {
        engine.compact(req).map_err(|e| e.to_string())?
    };

    let rendered_markdown = receipt.checkpoint.render_markdown();
    let mut payload = serde_json::to_value(receipt).map_err(|e| e.to_string())?;
    if let Value::Object(ref mut map) = payload {
        map.insert(
            "rendered_markdown".to_owned(),
            Value::String(rendered_markdown),
        );
    }
    Ok(payload)
}

fn tool_page_in(
    engine: &CompactEngine<SqliteCompactStore>,
    default_scope: &ScopeId,
    args: &Value,
) -> Result<Value, String> {
    let scope = resolve_scope(args, default_scope);
    let pointer_id = required_str(args, "pointer_id")?;
    let paged = engine
        .page_in(&scope, &pointer_id)
        .map_err(|e| e.to_string())?;
    serde_json::to_value(paged).map_err(|e| e.to_string())
}

fn tool_estimate_cache_cost(
    engine: &CompactEngine<SqliteCompactStore>,
    args: &Value,
) -> Result<Value, String> {
    let current_tokens = required_u32(args, "current_tokens")?;
    let compact_tokens = required_u32(args, "compact_tokens")?;
    let remaining_turns = required_u32(args, "remaining_turns")?;
    let avg_new_tokens_per_turn = optional_u32(args, "avg_new_tokens_per_turn")?.unwrap_or(0);
    let wake_packet_tokens = optional_u32(args, "wake_packet_tokens")?.unwrap_or(0);
    let idle_secs = optional_u64(args, "idle_secs")?.unwrap_or(60);

    let comparison = engine.estimate_cache_cost(
        current_tokens,
        compact_tokens,
        remaining_turns,
        avg_new_tokens_per_turn,
        wake_packet_tokens,
        idle_secs,
    );
    serde_json::to_value(comparison).map_err(|e| e.to_string())
}

fn parse_opt_epistemic(args: &Value) -> Result<Option<EpistemicState>, String> {
    match optional_str(args, "epistemic") {
        Some(_) => parse_required_epistemic(args).map(Some),
        None => Ok(None),
    }
}

fn parse_required_epistemic(args: &Value) -> Result<EpistemicState, String> {
    let tag = required_str(args, "epistemic")?;
    match tag.trim().to_ascii_lowercase().as_str() {
        "active" => Ok(EpistemicState::Active),
        "contested" => Ok(EpistemicState::Contested),
        "superseded" => Ok(EpistemicState::Superseded {
            by: optional_str(args, "by").unwrap_or_else(|| "unknown".to_owned()),
        }),
        "retracted" => Ok(EpistemicState::Retracted),
        "stale_dependent" => Ok(EpistemicState::StaleDependent {
            invalidated_claim: optional_str(args, "invalidated_claim")
                .unwrap_or_else(|| "unknown".to_owned()),
        }),
        "unclassified" => Ok(EpistemicState::Unclassified),
        other => Err(format!("unknown epistemic state '{other}'")),
    }
}

fn resolve_scope(args: &Value, default_scope: &ScopeId) -> ScopeId {
    optional_str(args, "scope")
        .filter(|s| !s.trim().is_empty())
        .map_or_else(|| default_scope.clone(), ScopeId::new)
}

fn required_str(args: &Value, key: &str) -> Result<String, String> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .ok_or_else(|| format!("missing required string field '{key}'"))
}

fn optional_str(args: &Value, key: &str) -> Option<String> {
    args.get(key).and_then(Value::as_str).map(ToOwned::to_owned)
}

fn required_u32(args: &Value, key: &str) -> Result<u32, String> {
    optional_u32(args, key)?.ok_or_else(|| format!("missing required non-negative integer '{key}'"))
}

fn optional_u32(args: &Value, key: &str) -> Result<Option<u32>, String> {
    let Some(val) = args.get(key) else {
        return Ok(None);
    };
    let n = val
        .as_u64()
        .ok_or_else(|| format!("field '{key}' must be a non-negative integer"))?;
    u32::try_from(n)
        .map(Some)
        .map_err(|_| format!("field '{key}' exceeds u32 range"))
}

fn optional_u64(args: &Value, key: &str) -> Result<Option<u64>, String> {
    let Some(val) = args.get(key) else {
        return Ok(None);
    };
    val.as_u64()
        .map(Some)
        .ok_or_else(|| format!("field '{key}' must be a non-negative integer"))
}

fn optional_string_vec(args: &Value, key: &str) -> Option<Vec<String>> {
    args.get(key).and_then(Value::as_array).map(|arr| {
        arr.iter()
            .filter_map(Value::as_str)
            .map(ToOwned::to_owned)
            .collect()
    })
}

fn parse_opt_timestamp(args: &Value, key: &str) -> Result<Option<Timestamp>, String> {
    let Some(raw) = optional_str(args, key) else {
        return Ok(None);
    };
    parse_timestamp(&raw).map(Some).map_err(|e| e.to_string())
}

#[expect(clippy::too_many_lines)]
fn tool_definitions() -> Value {
    json!([
        {
            "name": "compact_append_item",
            "description": "Append a raw context item (system rule, constraint, decision, fact, task state, turn, or tool output) into persistent SQLite storage with explicit CacheLayer and EpistemicState.",
            "inputSchema": {
                "type": "object",
                "required": ["item_id", "session_id", "kind", "content", "turn_index"],
                "properties": {
                    "scope": { "type": "string" },
                    "item_id": { "type": "string" },
                    "session_id": { "type": "string" },
                    "kind": {
                        "type": "string",
                        "enum": ["system_rule", "constraint", "decision", "fact", "task_state", "user_turn", "assistant_turn", "tool_call", "tool_output", "summary"]
                    },
                    "layer": { "type": "string", "enum": ["frozen", "warm", "working", "wake_packet"] },
                    "content": { "type": "string" },
                    "tokens": { "type": "integer", "minimum": 0 },
                    "turn_index": { "type": "integer", "minimum": 0 },
                    "timestamp": { "type": "string" },
                    "linked_tasks": { "type": "array", "items": { "type": "string" } },
                    "linked_claims": { "type": "array", "items": { "type": "string" } },
                    "epistemic": {
                        "type": "string",
                        "enum": ["active", "contested", "superseded", "retracted", "stale_dependent", "unclassified"]
                    },
                    "by": { "type": "string", "description": "Superseding claim/turn ID when epistemic='superseded'." },
                    "invalidated_claim": { "type": "string", "description": "Invalidated premise ID when epistemic='stale_dependent'." },
                    "pinned": { "type": "boolean" },
                    "summary_generation": { "type": "integer", "minimum": 0 }
                }
            }
        },
        {
            "name": "compact_mark_epistemic",
            "description": "Update an item's epistemic validity state (active, contested, superseded, retracted, stale_dependent, unclassified) without deleting raw history.",
            "inputSchema": {
                "type": "object",
                "required": ["item_id", "epistemic"],
                "properties": {
                    "scope": { "type": "string" },
                    "item_id": { "type": "string" },
                    "epistemic": {
                        "type": "string",
                        "enum": ["active", "contested", "superseded", "retracted", "stale_dependent", "unclassified"]
                    },
                    "by": { "type": "string" },
                    "invalidated_claim": { "type": "string" }
                }
            }
        },
        {
            "name": "compact_evaluate_trigger",
            "description": "Inspect session tokens, maskable ToolOutput bloat, epistemic dirtiness, and KV-cache TTL age to decide ResumeWarm vs. MaskInPlace vs. ColdResetCheckpoint.",
            "inputSchema": {
                "type": "object",
                "required": ["session_id", "current_turn"],
                "properties": {
                    "scope": { "type": "string" },
                    "session_id": { "type": "string" },
                    "current_turn": { "type": "integer", "minimum": 0 },
                    "projected_compact_tokens": { "type": "integer", "minimum": 0 },
                    "remaining_turns": { "type": "integer", "minimum": 0 },
                    "avg_new_tokens_per_turn": { "type": "integer", "minimum": 0 },
                    "wake_packet_tokens": { "type": "integer", "minimum": 0 },
                    "idle_secs": { "type": "integer", "minimum": 0 }
                }
            }
        },
        {
            "name": "compact_run",
            "description": "Run Stage A Observation Masking & Epistemic Pruning plus Stage B Information-Bottleneck Knapsack Selection, persist lossless DiskPointers, and compile a stratified MemGPT Checkpoint.",
            "inputSchema": {
                "type": "object",
                "required": ["session_id", "current_turn", "target_token_budget"],
                "properties": {
                    "scope": { "type": "string" },
                    "session_id": { "type": "string" },
                    "current_turn": { "type": "integer", "minimum": 0 },
                    "target_token_budget": { "type": "integer", "minimum": 0 },
                    "last_k_turns": { "type": "integer", "minimum": 0 },
                    "active_tasks": { "type": "array", "items": { "type": "string" } },
                    "wake_packet": { "type": "string" },
                    "checkpoint_id": { "type": "string" },
                    "timestamp": { "type": "string" },
                    "remaining_turns": { "type": "integer", "minimum": 0 },
                    "avg_new_tokens_per_turn": { "type": "integer", "minimum": 0 },
                    "idle_secs": { "type": "integer", "minimum": 0 },
                    "use_extractive_summarizer": { "type": "boolean" },
                    "max_summary_tokens": { "type": "integer", "minimum": 0 }
                }
            }
        },
        {
            "name": "compact_page_in",
            "description": "Losslessly recover the full raw ContextItem behind an evicted or masked DiskPointer and verify its SHA-256 checksum.",
            "inputSchema": {
                "type": "object",
                "required": ["pointer_id"],
                "properties": {
                    "scope": { "type": "string" },
                    "pointer_id": { "type": "string" }
                }
            }
        },
        {
            "name": "compact_estimate_cache_cost",
            "description": "Compare multi-turn USD KV-cache cost across BrokenPrefix, StratifiedWarm, and ColdReset strategies and compute exact analytical break-even horizon K*.",
            "inputSchema": {
                "type": "object",
                "required": ["current_tokens", "compact_tokens", "remaining_turns"],
                "properties": {
                    "current_tokens": { "type": "integer", "minimum": 0 },
                    "compact_tokens": { "type": "integer", "minimum": 0 },
                    "remaining_turns": { "type": "integer", "minimum": 0 },
                    "avg_new_tokens_per_turn": { "type": "integer", "minimum": 0 },
                    "wake_packet_tokens": { "type": "integer", "minimum": 0 },
                    "idle_secs": { "type": "integer", "minimum": 0 }
                }
            }
        }
    ])
}
