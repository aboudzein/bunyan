//! Stdio JSON-RPC 2.0 MCP server for `bunyan-wake`.
//!
//! Exposes six salience-cascade, coalescing, lease-management, and online
//! calibration tools backed by [`SqliteWakeStore`]:
//!
//! - `wake_ingest_signal`
//! - `wake_poll_due`
//! - `wake_claim_lease`
//! - `wake_commit_outcome`
//! - `wake_reclaim_expired`
//! - `wake_source_stats`
//!
//! Configuration flags / environment variables:
//! - `--db <path>` or `BUNYAN_WAKE_DB` (defaults to `~/.bunyan/wake.db`)
//! - `--scope <scope>` or `BUNYAN_WAKE_SCOPE` (defaults to `"default"`)
//!
//! Diagnostic logs go strictly to `stderr` so `stdout` carries pure
//! newline-delimited JSON-RPC 2.0 messages.

use std::env;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::str::FromStr;

use bunyan_wake::{
    ChannelKind, DeterministicStubClassifier, KnownContext, LeaseId, RuntimeState, ScopeId, Signal,
    SourceKey, SqliteWakeStore, Timestamp, WakeEngine, WakeOutcome, parse_timestamp,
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
            eprintln!("bunyan-wake-mcp error: {msg}");
            std::process::exit(2);
        }
    };

    let store = match SqliteWakeStore::open(&config.db_path) {
        Ok(s) => s,
        Err(err) => {
            eprintln!(
                "failed to open wake SQLite database at '{}': {err}",
                config.db_path.display()
            );
            std::process::exit(1);
        }
    };

    eprintln!(
        "bunyan-wake-mcp listening on stdio (db={}, default_scope={})",
        config.db_path.display(),
        config.default_scope
    );

    let mut engine = WakeEngine::with_classifier(store, DeterministicStubClassifier::new());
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
    let mut db_path: Option<PathBuf> = env::var_os("BUNYAN_WAKE_DB").map(PathBuf::from);
    let mut default_scope = env::var("BUNYAN_WAKE_SCOPE").unwrap_or_else(|_| "default".to_owned());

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
                    "bunyan-wake-mcp [--db <path>] [--scope <scope>]\n\n\
                     Environment variables:\n  \
                     BUNYAN_WAKE_DB     SQLite path (default: ~/.bunyan/wake.db)\n  \
                     BUNYAN_WAKE_SCOPE  Default ScopeId (default: default)"
                );
                return Ok(None);
            }
            other => return Err(format!("unknown argument '{other}'")),
        }
    }

    let resolved_db = db_path.unwrap_or_else(default_db_path);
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
        PathBuf::from(home).join(".bunyan").join("wake.db")
    } else {
        PathBuf::from(".bunyan").join("wake.db")
    }
}

fn handle_line(
    engine: &mut WakeEngine<SqliteWakeStore, DeterministicStubClassifier>,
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
                "name": "bunyan-wake-mcp",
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
    engine: &mut WakeEngine<SqliteWakeStore, DeterministicStubClassifier>,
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
        "wake_ingest_signal" => tool_ingest_signal(engine, default_scope, &args),
        "wake_poll_due" => tool_poll_due(engine, default_scope, &args),
        "wake_claim_lease" => tool_claim_lease(engine, default_scope, &args),
        "wake_commit_outcome" => tool_commit_outcome(engine, default_scope, &args),
        "wake_reclaim_expired" => tool_reclaim_expired(engine, default_scope, &args),
        "wake_source_stats" => tool_source_stats(engine, default_scope, &args),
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

fn tool_ingest_signal(
    engine: &mut WakeEngine<SqliteWakeStore, DeterministicStubClassifier>,
    default_scope: &ScopeId,
    args: &Value,
) -> Result<Value, String> {
    let scope = resolve_scope(args, default_scope);
    let signal_id = required_str(args, "signal_id")?;
    let target = required_str(args, "target")?;
    let source = required_str(args, "source")?;
    let channel_raw = required_str(args, "channel")?;
    let channel = ChannelKind::from_str(&channel_raw).map_err(|e| e.to_string())?;
    let summary = optional_str(args, "summary").unwrap_or_default();
    let received_at = parse_optional_ts(args, "received_at")?.unwrap_or_else(Timestamp::now);

    let mut ctx = KnownContext::default();
    if optional_bool(args, "is_vip_sender") {
        ctx = ctx.with_vip(true);
    }
    if let Some(rank) = args
        .get("goal_rank")
        .and_then(Value::as_u64)
        .and_then(|v| u8::try_from(v).ok())
    {
        ctx = ctx.with_goal_rank(rank);
    }
    if let Some(dl) = parse_optional_ts(args, "valid_until")? {
        ctx = ctx.with_valid_until(dl);
    }
    if optional_bool(args, "has_list_unsubscribe") {
        ctx = ctx.with_list_unsubscribe(true);
    }
    if optional_bool(args, "is_bulk") {
        ctx = ctx.with_bulk(true);
    }
    if optional_bool(args, "state_unchanged") {
        ctx = ctx.with_state_unchanged(true);
    }
    if optional_bool(args, "explicit_mention") {
        ctx = ctx.with_explicit_mention(true);
    }

    let mut runtime = RuntimeState::default();
    if let Some(tokens) = args.get("room_tokens").and_then(Value::as_u64) {
        runtime = runtime.with_room_tokens(tokens);
    }
    if let Some(wakes) = args
        .get("wakes_this_hour")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
    {
        runtime = runtime.with_wakes_this_hour(wakes);
    }
    let is_quiet = optional_bool(args, "is_quiet_hours");
    let rem_quiet = args
        .get("quiet_hours_remaining_secs")
        .and_then(Value::as_i64);
    if is_quiet || rem_quiet.is_some() {
        runtime = runtime.with_quiet_hours(is_quiet, rem_quiet);
    }
    if optional_bool(args, "warm_cache") {
        runtime = runtime.with_warm_cache(true);
    }

    let signal = Signal::new(
        scope,
        signal_id,
        target,
        source,
        channel,
        received_at,
        summary,
    )
    .with_context(ctx);
    let receipt = engine
        .ingest_signal(signal, &runtime)
        .map_err(|e| e.to_string())?;
    serde_json::to_value(receipt).map_err(|e| e.to_string())
}

fn tool_poll_due(
    engine: &mut WakeEngine<SqliteWakeStore, DeterministicStubClassifier>,
    default_scope: &ScopeId,
    args: &Value,
) -> Result<Value, String> {
    let scope = resolve_scope(args, default_scope);
    let now = parse_optional_ts(args, "now")?.unwrap_or_else(Timestamp::now);
    let leases = engine.poll_due(&scope, now).map_err(|e| e.to_string())?;
    Ok(json!({
        "scope": scope.as_str(),
        "polled_at": now.to_string(),
        "leases": leases
    }))
}

fn tool_claim_lease(
    engine: &mut WakeEngine<SqliteWakeStore, DeterministicStubClassifier>,
    default_scope: &ScopeId,
    args: &Value,
) -> Result<Value, String> {
    let scope = resolve_scope(args, default_scope);
    let lease_id = LeaseId::new(required_str(args, "lease_id")?);
    let claimed_at = parse_optional_ts(args, "claimed_at")?.unwrap_or_else(Timestamp::now);
    let ttl_secs = args.get("ttl_secs").and_then(Value::as_i64);
    let lease = engine
        .claim_lease(&scope, &lease_id, claimed_at, ttl_secs)
        .map_err(|e| e.to_string())?;
    serde_json::to_value(lease).map_err(|e| e.to_string())
}

fn tool_commit_outcome(
    engine: &mut WakeEngine<SqliteWakeStore, DeterministicStubClassifier>,
    default_scope: &ScopeId,
    args: &Value,
) -> Result<Value, String> {
    let scope = resolve_scope(args, default_scope);
    let lease_id = LeaseId::new(required_str(args, "lease_id")?);
    let outcome_raw = required_str(args, "outcome")?;
    let outcome = WakeOutcome::from_str(&outcome_raw).map_err(|e| e.to_string())?;
    let completed_at = parse_optional_ts(args, "completed_at")?.unwrap_or_else(Timestamp::now);
    let receipt = engine
        .commit_outcome(&scope, &lease_id, outcome, completed_at)
        .map_err(|e| e.to_string())?;
    serde_json::to_value(receipt).map_err(|e| e.to_string())
}

fn tool_reclaim_expired(
    engine: &mut WakeEngine<SqliteWakeStore, DeterministicStubClassifier>,
    default_scope: &ScopeId,
    args: &Value,
) -> Result<Value, String> {
    let scope = resolve_scope(args, default_scope);
    let now = parse_optional_ts(args, "now")?.unwrap_or_else(Timestamp::now);
    let reclaimed = engine
        .reclaim_expired(&scope, now)
        .map_err(|e| e.to_string())?;
    Ok(json!({
        "scope": scope.as_str(),
        "reclaimed_at": now.to_string(),
        "reclaimed_leases": reclaimed
    }))
}

fn tool_source_stats(
    engine: &WakeEngine<SqliteWakeStore, DeterministicStubClassifier>,
    default_scope: &ScopeId,
    args: &Value,
) -> Result<Value, String> {
    let scope = resolve_scope(args, default_scope);
    if let Some(source) = optional_str(args, "source") {
        let stats = engine
            .source_stats(&scope, &SourceKey::new(source))
            .map_err(|e| e.to_string())?;
        let posterior_p = stats.as_ref().map(bunyan_wake::SourceStats::posterior_p);
        return Ok(json!({
            "scope": scope.as_str(),
            "stats": stats,
            "posterior_p": posterior_p
        }));
    }

    let sources = engine
        .list_source_stats(&scope)
        .map_err(|e| e.to_string())?;
    let buckets = engine
        .list_pending_buckets(&scope)
        .map_err(|e| e.to_string())?;
    let leases = engine.list_leases(&scope).map_err(|e| e.to_string())?;
    Ok(json!({
        "scope": scope.as_str(),
        "sources": sources,
        "pending_buckets": buckets,
        "leases": leases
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

fn optional_bool(args: &Value, key: &str) -> bool {
    args.get(key).and_then(Value::as_bool).unwrap_or(false)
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
            "name": "wake_ingest_signal",
            "description": "Evaluate an incoming signal through the 3-tier salience cascade, VoC gating, quiet-hours deferral, and leaky integrate-and-fire coalescing, minting a durable WakeLease if triggered.",
            "inputSchema": {
                "type": "object",
                "required": ["signal_id", "target", "source", "channel"],
                "properties": {
                    "scope": { "type": "string", "description": "Multi-tenant ScopeId (defaults to server scope)." },
                    "signal_id": { "type": "string" },
                    "target": { "type": "string" },
                    "source": { "type": "string" },
                    "channel": { "type": "string", "enum": ["direct_message", "group_mention", "email", "system_alert", "revision_invalidation", "scheduled_timer"] },
                    "summary": { "type": "string" },
                    "received_at": { "type": "string", "description": "RFC3339 UTC timestamp or Unix seconds." },
                    "is_vip_sender": { "type": "boolean" },
                    "goal_rank": { "type": "integer", "minimum": 1 },
                    "valid_until": { "type": "string" },
                    "has_list_unsubscribe": { "type": "boolean" },
                    "is_bulk": { "type": "boolean" },
                    "state_unchanged": { "type": "boolean" },
                    "explicit_mention": { "type": "boolean" },
                    "room_tokens": { "type": "integer", "minimum": 0 },
                    "wakes_this_hour": { "type": "integer", "minimum": 0 },
                    "is_quiet_hours": { "type": "boolean" },
                    "quiet_hours_remaining_secs": { "type": "integer", "minimum": 0 },
                    "warm_cache": { "type": "boolean" }
                }
            }
        },
        {
            "name": "wake_poll_due",
            "description": "Poll pending integrate-and-fire and quiet-hours deferral buckets whose deadline has arrived, minting durable WakeLeases for surviving batches.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scope": { "type": "string" },
                    "now": { "type": "string" }
                }
            }
        },
        {
            "name": "wake_claim_lease",
            "description": "Claim exclusive ownership of a Pending WakeLease with a bounded TTL so duplicate workers cannot double-execute the same batch.",
            "inputSchema": {
                "type": "object",
                "required": ["lease_id"],
                "properties": {
                    "scope": { "type": "string" },
                    "lease_id": { "type": "string" },
                    "claimed_at": { "type": "string" },
                    "ttl_secs": { "type": "integer", "minimum": 1 }
                }
            }
        },
        {
            "name": "wake_commit_outcome",
            "description": "Commit a completed WakeLease outcome (acted, no_reply, or missed_urgency), updating Beta-Bernoulli source statistics and asymmetric thresholds.",
            "inputSchema": {
                "type": "object",
                "required": ["lease_id", "outcome"],
                "properties": {
                    "scope": { "type": "string" },
                    "lease_id": { "type": "string" },
                    "outcome": { "type": "string", "enum": ["acted", "no_reply", "missed_urgency"] },
                    "completed_at": { "type": "string" }
                }
            }
        },
        {
            "name": "wake_reclaim_expired",
            "description": "Reclaim expired Claimed leases back to Pending while preserving idempotency_key and incrementing attempt on next claim.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scope": { "type": "string" },
                    "now": { "type": "string" }
                }
            }
        },
        {
            "name": "wake_source_stats",
            "description": "Inspect online Beta-Bernoulli calibration statistics (or list all sources, pending buckets, and leases inside scope).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scope": { "type": "string" },
                    "source": { "type": "string" }
                }
            }
        }
    ])
}
