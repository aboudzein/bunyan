//! Stdio JSON-RPC 2.0 MCP server for `bunyan-revision`.
//!
//! Exposes six belief-revision and truth-maintenance tools backed by
//! [`SqliteRevisionStore`]:
//!
//! - `revision_assert_claim`
//! - `revision_retract_claim`
//! - `revision_register_dependency`
//! - `revision_resolve_conflict`
//! - `revision_query_beliefs`
//! - `revision_stale_dependents`
//!
//! Configuration flags / environment variables:
//! - `--db <path>` or `BUNYAN_REVISION_DB` (defaults to `~/.bunyan/revision.db`)
//! - `--scope <scope>` or `BUNYAN_REVISION_SCOPE` (defaults to `"default"`)
//!
//! All diagnostic logs go strictly to `stderr` so `stdout` carries pure
//! newline-delimited JSON-RPC 2.0 messages.

use std::env;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::str::FromStr;

use bunyan_revision::{
    Authority, Cardinality, Claim, ClaimId, ConflictId, Dependency, RevisionEngine, RevisionStore,
    ScopeId, SlotKey, SourceRef, SqliteRevisionStore, Timestamp, parse_timestamp,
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
            eprintln!("bunyan-revision-mcp error: {msg}");
            std::process::exit(2);
        }
    };

    let store = match SqliteRevisionStore::open(&config.db_path) {
        Ok(s) => s,
        Err(err) => {
            eprintln!(
                "failed to open revision SQLite database at '{}': {err}",
                config.db_path.display()
            );
            std::process::exit(1);
        }
    };

    eprintln!(
        "bunyan-revision-mcp listening on stdio (db={}, default_scope={})",
        config.db_path.display(),
        config.default_scope
    );

    let mut engine = RevisionEngine::with_defaults(store);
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
    let mut db_path: Option<PathBuf> = env::var_os("BUNYAN_REVISION_DB").map(PathBuf::from);
    let mut default_scope =
        env::var("BUNYAN_REVISION_SCOPE").unwrap_or_else(|_| "default".to_owned());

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
                    "bunyan-revision-mcp [--db <path>] [--scope <scope>]\n\n\
                     Environment variables:\n  \
                     BUNYAN_REVISION_DB     SQLite path (default: ~/.bunyan/revision.db)\n  \
                     BUNYAN_REVISION_SCOPE  Default ScopeId (default: default)"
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
        PathBuf::from(home).join(".bunyan").join("revision.db")
    } else {
        PathBuf::from(".bunyan").join("revision.db")
    }
}

fn handle_line(
    engine: &mut RevisionEngine<SqliteRevisionStore>,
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

    // Notifications (no `id`) receive no response unless invalid JSON-RPC.
    let result = match method {
        "initialize" => Ok(json!({
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {
                "tools": {
                    "listChanged": false
                }
            },
            "serverInfo": {
                "name": "bunyan-revision-mcp",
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
    engine: &mut RevisionEngine<SqliteRevisionStore>,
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
        "revision_assert_claim" => tool_assert_claim(engine, default_scope, &args),
        "revision_retract_claim" => tool_retract_claim(engine, default_scope, &args),
        "revision_register_dependency" => tool_register_dependency(engine, default_scope, &args),
        "revision_resolve_conflict" => tool_resolve_conflict(engine, default_scope, &args),
        "revision_query_beliefs" => tool_query_beliefs(engine, default_scope, &args),
        "revision_stale_dependents" => tool_stale_dependents(engine, default_scope, &args),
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

fn tool_assert_claim(
    engine: &mut RevisionEngine<SqliteRevisionStore>,
    default_scope: &ScopeId,
    args: &Value,
) -> Result<Value, String> {
    let scope = resolve_scope(args, default_scope);
    let claim_id = required_str(args, "claim_id")?;
    let entity = required_str(args, "entity")?;
    let attribute = required_str(args, "attribute")?;
    let value = required_str(args, "value")?;
    let cardinality = match optional_str(args, "cardinality") {
        Some(c) => Cardinality::from_str(&c).map_err(|e| e.to_string())?,
        None => Cardinality::Functional,
    };
    let authority = match optional_str(args, "authority") {
        Some(a) => Authority::from_str(&a).map_err(|e| e.to_string())?,
        None => Authority::Observed,
    };

    let now = Timestamp::now();
    let recorded_at = parse_optional_ts(args, "recorded_at")?.unwrap_or(now);
    let valid_from = parse_optional_ts(args, "valid_from")?.unwrap_or(recorded_at);
    let valid_until = parse_optional_ts(args, "valid_until")?;

    let slot = match cardinality {
        Cardinality::Functional => SlotKey::functional(scope, entity, attribute),
        Cardinality::SetValued => SlotKey::set_valued(scope, entity, attribute),
    };

    let mut claim = Claim::new(claim_id, slot, value, valid_from, recorded_at, authority);
    if let Some(end) = valid_until {
        claim = claim.with_valid_until(end);
    }
    if let Some(conf) = args.get("confidence").and_then(Value::as_f64) {
        claim = claim.with_confidence(conf);
    }
    if let Some(note) = optional_str(args, "note") {
        claim = claim.with_note(note);
    }
    if let Some(uri) = optional_str(args, "source_uri") {
        let mut src = SourceRef::new(uri);
        if let Some(excerpt) = optional_str(args, "source_excerpt") {
            src = src.with_excerpt(excerpt);
        }
        claim = claim.with_source(src);
    }

    let receipt = engine.assert_claim(claim).map_err(|e| e.to_string())?;
    serde_json::to_value(receipt).map_err(|e| e.to_string())
}

fn tool_retract_claim(
    engine: &mut RevisionEngine<SqliteRevisionStore>,
    default_scope: &ScopeId,
    args: &Value,
) -> Result<Value, String> {
    let scope = resolve_scope(args, default_scope);
    let claim_id = ClaimId::new(required_str(args, "claim_id")?);
    let retracted_at = parse_optional_ts(args, "retracted_at")?.unwrap_or_else(Timestamp::now);
    let note = optional_str(args, "note");

    let receipt = engine
        .retract_claim(&scope, &claim_id, retracted_at, note)
        .map_err(|e| e.to_string())?;
    serde_json::to_value(receipt).map_err(|e| e.to_string())
}

fn tool_register_dependency(
    engine: &mut RevisionEngine<SqliteRevisionStore>,
    default_scope: &ScopeId,
    args: &Value,
) -> Result<Value, String> {
    let scope = resolve_scope(args, default_scope);
    let dependent_id = required_str(args, "dependent_id")?;
    let kind = optional_str(args, "kind").unwrap_or_else(|| "artifact".to_owned());
    let label = optional_str(args, "label").unwrap_or_else(|| dependent_id.clone());
    let registered_at = parse_optional_ts(args, "registered_at")?.unwrap_or_else(Timestamp::now);

    let depends_on: Vec<ClaimId> = args
        .get("depends_on")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(ClaimId::new)
                .collect()
        })
        .unwrap_or_default();

    let upstream: Vec<String> = args
        .get("depends_on_dependents")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(ToOwned::to_owned)
                .collect()
        })
        .unwrap_or_default();

    let dep = Dependency::new(
        scope.clone(),
        dependent_id.clone(),
        kind,
        label,
        depends_on,
        registered_at,
    )
    .with_upstream_dependents(upstream);

    engine.register_dependency(dep).map_err(|e| e.to_string())?;
    Ok(json!({
        "scope": scope.as_str(),
        "dependent_id": dependent_id,
        "status": "registered"
    }))
}

fn tool_resolve_conflict(
    engine: &mut RevisionEngine<SqliteRevisionStore>,
    default_scope: &ScopeId,
    args: &Value,
) -> Result<Value, String> {
    let scope = resolve_scope(args, default_scope);
    let conflict_id = ConflictId::new(required_str(args, "conflict_id")?);
    let winning_claim_id = ClaimId::new(required_str(args, "winning_claim_id")?);
    let resolved_at = parse_optional_ts(args, "resolved_at")?.unwrap_or_else(Timestamp::now);
    let note = optional_str(args, "note");

    let receipt = engine
        .resolve_conflict(&scope, &conflict_id, &winning_claim_id, resolved_at, note)
        .map_err(|e| e.to_string())?;
    serde_json::to_value(receipt).map_err(|e| e.to_string())
}

fn tool_query_beliefs(
    engine: &RevisionEngine<SqliteRevisionStore>,
    default_scope: &ScopeId,
    args: &Value,
) -> Result<Value, String> {
    let scope = resolve_scope(args, default_scope);
    let now = Timestamp::now();
    let valid_at = parse_optional_ts(args, "valid_at")?;
    let recorded_at = parse_optional_ts(args, "recorded_at")?;
    let entity_filter = optional_str(args, "entity");
    let attribute_filter = optional_str(args, "attribute");

    let (mode, mut beliefs) = match (valid_at, recorded_at) {
        (Some(vt), Some(rt)) => (
            "bitemporal",
            engine
                .as_of_bitemporal(&scope, vt, rt)
                .map_err(|e| e.to_string())?,
        ),
        (Some(vt), None) => (
            "valid_time",
            engine
                .as_of_valid_time(&scope, vt)
                .map_err(|e| e.to_string())?,
        ),
        (None, Some(rt)) => (
            "bitemporal",
            engine
                .as_of_bitemporal(&scope, rt, rt)
                .map_err(|e| e.to_string())?,
        ),
        (None, None) => (
            "active",
            engine
                .active_beliefs(&scope, now)
                .map_err(|e| e.to_string())?,
        ),
    };

    if let Some(ent) = &entity_filter {
        beliefs.retain(|c| c.slot.entity.as_str() == ent);
    }
    if let Some(attr) = &attribute_filter {
        beliefs.retain(|c| c.slot.attribute.as_str() == attr);
    }

    let open_conflicts = engine.open_conflicts(&scope).map_err(|e| e.to_string())?;
    Ok(json!({
        "scope": scope.as_str(),
        "mode": mode,
        "beliefs": beliefs,
        "open_conflicts": open_conflicts
    }))
}

fn tool_stale_dependents(
    engine: &RevisionEngine<SqliteRevisionStore>,
    default_scope: &ScopeId,
    args: &Value,
) -> Result<Value, String> {
    let scope = resolve_scope(args, default_scope);
    let stale = engine.stale_dependents(&scope).map_err(|e| e.to_string())?;
    let events = engine
        .store()
        .list_invalidation_events(&scope)
        .map_err(|e| e.to_string())?;
    Ok(json!({
        "scope": scope.as_str(),
        "stale_dependents": stale,
        "invalidation_events": events
    }))
}

fn resolve_scope(args: &Value, default_scope: &ScopeId) -> ScopeId {
    optional_str(args, "scope").map_or_else(|| default_scope.clone(), ScopeId::new)
}

fn required_str(args: &Value, key: &str) -> Result<String, String> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .ok_or_else(|| format!("missing or empty required string argument '{key}'"))
}

fn optional_str(args: &Value, key: &str) -> Option<String> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
}

fn parse_optional_ts(args: &Value, key: &str) -> Result<Option<Timestamp>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(num)) => num
            .as_i64()
            .map(Timestamp::from_unix_secs)
            .map(Some)
            .ok_or_else(|| format!("timestamp '{key}' must be an integer Unix timestamp")),
        Some(Value::String(s)) => {
            if s.trim().is_empty() {
                Ok(None)
            } else {
                parse_timestamp(s).map(Some).map_err(|e| e.to_string())
            }
        }
        Some(_) => Err(format!(
            "timestamp '{key}' must be an ISO-8601 UTC string or integer Unix seconds"
        )),
    }
}

fn tool_definitions() -> Value {
    json!([
        {
            "name": "revision_assert_claim",
            "description": "Assert a bi-temporal claim onto a functional or set-valued slot, applying AGM belief revision, epistemic entrenchment precedence, conflict detection, and Doyle TMS invalidation cascades.",
            "inputSchema": {
                "type": "object",
                "required": ["claim_id", "entity", "attribute", "value"],
                "properties": {
                    "scope": { "type": "string", "description": "Optional multi-tenant ScopeId (defaults to server scope)." },
                    "claim_id": { "type": "string" },
                    "entity": { "type": "string" },
                    "attribute": { "type": "string" },
                    "value": { "type": "string" },
                    "cardinality": { "type": "string", "enum": ["functional", "set_valued"] },
                    "authority": { "type": "string", "enum": ["inferred", "reported", "observed", "authoritative", "axiomatic"] },
                    "confidence": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                    "valid_from": { "type": "string", "description": "RFC3339 UTC timestamp or Unix seconds." },
                    "valid_until": { "type": "string", "description": "Optional exclusive valid-time end." },
                    "recorded_at": { "type": "string", "description": "Transaction timestamp (defaults to now)." },
                    "source_uri": { "type": "string" },
                    "source_excerpt": { "type": "string" },
                    "note": { "type": "string" }
                }
            }
        },
        {
            "name": "revision_retract_claim",
            "description": "Explicitly retract an active or contested claim (AGM contraction), cascading TMS invalidations and auto-resolving any 2-way conflict if one contender remains.",
            "inputSchema": {
                "type": "object",
                "required": ["claim_id"],
                "properties": {
                    "scope": { "type": "string" },
                    "claim_id": { "type": "string" },
                    "retracted_at": { "type": "string" },
                    "note": { "type": "string" }
                }
            }
        },
        {
            "name": "revision_register_dependency",
            "description": "Register a Doyle TMS justification link declaring that a downstream artifact, task, or derived belief depends on active claim IDs or upstream dependents.",
            "inputSchema": {
                "type": "object",
                "required": ["dependent_id"],
                "properties": {
                    "scope": { "type": "string" },
                    "dependent_id": { "type": "string" },
                    "kind": { "type": "string" },
                    "label": { "type": "string" },
                    "depends_on": { "type": "array", "items": { "type": "string" } },
                    "depends_on_dependents": { "type": "array", "items": { "type": "string" } },
                    "registered_at": { "type": "string" }
                }
            }
        },
        {
            "name": "revision_resolve_conflict",
            "description": "Resolve an open functional-slot conflict in favor of a winning claim ID, restoring the winner to Active and superseding losing contenders.",
            "inputSchema": {
                "type": "object",
                "required": ["conflict_id", "winning_claim_id"],
                "properties": {
                    "scope": { "type": "string" },
                    "conflict_id": { "type": "string" },
                    "winning_claim_id": { "type": "string" },
                    "resolved_at": { "type": "string" },
                    "note": { "type": "string" }
                }
            }
        },
        {
            "name": "revision_query_beliefs",
            "description": "Query current active beliefs, historical valid-time state (valid_at), or full bi-temporal belief snapshots (valid_at + recorded_at), along with any open conflicts.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scope": { "type": "string" },
                    "valid_at": { "type": "string" },
                    "recorded_at": { "type": "string" },
                    "entity": { "type": "string" },
                    "attribute": { "type": "string" }
                }
            }
        },
        {
            "name": "revision_stale_dependents",
            "description": "List all downstream dependents currently invalidated by superseded, retracted, contested, or expired claims plus persisted outbox invalidation events.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scope": { "type": "string" }
                }
            }
        }
    ])
}
