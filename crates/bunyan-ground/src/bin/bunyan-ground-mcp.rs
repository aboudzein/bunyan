//! Stdio JSON-RPC 2.0 MCP server for `bunyan-ground`.
//!
//! Exposes six entity, relation, predicate (`EDC`), and UTC temporal grounding
//! tools backed by [`SqliteGroundStore`]:
//!
//! - `ground_ingest`
//! - `ground_split`
//! - `ground_merge`
//! - `ground_feedback`
//! - `ground_lookup`
//! - `ground_inspect`
//!
//! Configuration flags / environment variables:
//! - `--db <path>` or `BUNYAN_GROUND_DB` (defaults to `~/.bunyan/ground.db`)
//! - `--scope <scope>` or `BUNYAN_GROUND_SCOPE` (defaults to `"default"`)
//!
//! Diagnostic logs go strictly to `stderr` so `stdout` carries pure
//! newline-delimited JSON-RPC 2.0 messages.

use std::env;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::str::FromStr;

use bunyan_ground::{
    ContextEdge, CostProfile, DecisionId, DeterministicStubExtractor, EntityId, EntityType,
    ExternalKey, FeedbackOutcome, GroundEngine, IngestBatch, Mention, MentionId, Polarity,
    RawClaim, RawTemporalExpr, ScopeId, SqliteGroundStore, Timestamp, parse_timestamp,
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
            eprintln!("bunyan-ground-mcp error: {msg}");
            std::process::exit(2);
        }
    };

    let store = match SqliteGroundStore::open(&config.db_path) {
        Ok(s) => s,
        Err(err) => {
            eprintln!(
                "failed to open ground SQLite database at '{}': {err}",
                config.db_path.display()
            );
            std::process::exit(1);
        }
    };

    eprintln!(
        "bunyan-ground-mcp listening on stdio (db={}, default_scope={})",
        config.db_path.display(),
        config.default_scope
    );

    let mut engine = GroundEngine::with_defaults(store);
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
    let mut db_path: Option<PathBuf> = env::var_os("BUNYAN_GROUND_DB").map(PathBuf::from);
    let mut default_scope =
        env::var("BUNYAN_GROUND_SCOPE").unwrap_or_else(|_| "default".to_owned());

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
                    "bunyan-ground-mcp [--db <path>] [--scope <scope>]\n\n\
                     Environment variables:\n  \
                     BUNYAN_GROUND_DB     SQLite path (default: ~/.bunyan/ground.db)\n  \
                     BUNYAN_GROUND_SCOPE  Default ScopeId (default: default)"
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
        PathBuf::from(home).join(".bunyan").join("ground.db")
    } else {
        PathBuf::from(".bunyan").join("ground.db")
    }
}

fn handle_line(
    engine: &mut GroundEngine<SqliteGroundStore>,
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
                "name": "bunyan-ground-mcp",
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
    engine: &mut GroundEngine<SqliteGroundStore>,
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
        "ground_ingest" => tool_ingest(engine, default_scope, &args),
        "ground_split" => tool_split(engine, default_scope, &args),
        "ground_merge" => tool_merge(engine, default_scope, &args),
        "ground_feedback" => tool_feedback(engine, default_scope, &args),
        "ground_lookup" => tool_lookup(engine, default_scope, &args),
        "ground_inspect" => tool_inspect(engine, default_scope, &args),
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

fn tool_ingest(
    engine: &mut GroundEngine<SqliteGroundStore>,
    default_scope: &ScopeId,
    args: &Value,
) -> Result<Value, String> {
    let scope = resolve_scope(args, default_scope);
    let cost_profile = parse_cost_profile_arg(args)?;

    if let Some(text) = optional_str(args, "text") {
        let observed_at = parse_optional_ts(args, "observed_at")?.unwrap_or_else(Timestamp::now);
        let source_ref = optional_str(args, "source_ref").unwrap_or_default();
        if let Some(cp) = cost_profile {
            engine
                .set_cost_profile(&scope, &cp)
                .map_err(|e| e.to_string())?;
        }
        let receipt = engine
            .ingest_text(
                &scope,
                &DeterministicStubExtractor::new(),
                &text,
                observed_at,
                &source_ref,
            )
            .map_err(|e| e.to_string())?;
        return serde_json::to_value(receipt).map_err(|e| e.to_string());
    }

    let mentions = parse_mentions(&scope, args.get("mentions"))?;
    let claims = parse_claims(&scope, args.get("claims"))?;
    let mut batch = IngestBatch::new(scope, mentions, claims);
    if let Some(cp) = cost_profile {
        batch = batch.with_cost_profile(cp);
    }

    let receipt = engine.ingest(batch).map_err(|e| e.to_string())?;
    serde_json::to_value(receipt).map_err(|e| e.to_string())
}

fn parse_mentions(scope: &ScopeId, raw: Option<&Value>) -> Result<Vec<Mention>, String> {
    let Some(arr) = raw.and_then(Value::as_array) else {
        return Err("ground_ingest requires either 'text' or a 'mentions' array".to_owned());
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let id = required_str(item, "id")?;
        let surface = required_str(item, "surface")?;
        let entity_type = optional_str(item, "entity_type")
            .map_or(Ok(EntityType::Unknown), |s| EntityType::from_str(&s))
            .map_err(|e| e.to_string())?;
        let observed_at = parse_optional_ts(item, "observed_at")?.unwrap_or_else(Timestamp::now);

        let mut mention = Mention::new(id, scope.clone(), surface, entity_type, observed_at);
        if let Some(ctx) = optional_str(item, "context_text") {
            mention = mention.with_context_text(ctx);
        }
        if let Some(sr) = optional_str(item, "source_ref") {
            mention = mention.with_source_ref(sr);
        }
        if let Some(keys) = item.get("external_keys").and_then(Value::as_array) {
            for k in keys {
                let kind = required_str(k, "kind")?;
                let value = required_str(k, "value")?;
                let exclusive = k.get("exclusive").and_then(Value::as_bool).unwrap_or(true);
                mention = mention.with_external_key(ExternalKey {
                    kind,
                    value,
                    exclusive,
                });
            }
        }
        if let Some(nbrs) = item.get("context_neighbors").and_then(Value::as_array) {
            for n in nbrs {
                let rel = optional_str(n, "relation").unwrap_or_else(|| "related_to".to_owned());
                let nbr = required_str(n, "neighbor")?;
                let weight = n.get("weight").and_then(Value::as_f64).unwrap_or(1.0);
                mention
                    .context_neighbors
                    .push(ContextEdge::new(rel, nbr).with_weight(weight));
            }
        }
        out.push(mention);
    }
    Ok(out)
}

fn parse_claims(scope: &ScopeId, raw: Option<&Value>) -> Result<Vec<RawClaim>, String> {
    let Some(arr) = raw.and_then(Value::as_array) else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let id = required_str(item, "id")?;
        let subject_mention_id = required_str(item, "subject_mention_id")?;
        let raw_predicate = required_str(item, "raw_predicate")?;
        let object_value = required_str(item, "object_value")?;
        let observed_at = parse_optional_ts(item, "observed_at")?.unwrap_or_else(Timestamp::now);
        let polarity = optional_str(item, "polarity")
            .map_or(Ok(Polarity::Assert), |s| Polarity::from_str(&s))
            .map_err(|e| e.to_string())?;
        let authority = optional_str(item, "authority").unwrap_or_else(|| "reported".to_owned());
        let confidence = item
            .get("confidence")
            .and_then(Value::as_f64)
            .unwrap_or(0.85);

        let mut claim = RawClaim::new(
            id,
            scope.clone(),
            subject_mention_id,
            raw_predicate,
            object_value,
            observed_at,
        )
        .with_polarity(polarity)
        .with_authority(authority, confidence);

        if let Some(def) = optional_str(item, "predicate_definition") {
            claim = claim.with_definition(def);
        }
        if let Some(obj_mid) = optional_str(item, "object_mention_id") {
            claim = claim.with_object_mention(obj_mid);
        }
        if let Some(sr) = optional_str(item, "source_ref") {
            claim = claim.with_source_ref(sr);
        }
        if let Some(expr_text) = optional_str(item, "temporal_expr") {
            claim = claim.with_temporal(RawTemporalExpr::relative(expr_text));
        }
        out.push(claim);
    }
    Ok(out)
}

fn tool_split(
    engine: &mut GroundEngine<SqliteGroundStore>,
    default_scope: &ScopeId,
    args: &Value,
) -> Result<Value, String> {
    let scope = resolve_scope(args, default_scope);
    let source_id = EntityId::new(required_str(args, "source_entity_id")?);
    let reason = optional_str(args, "reason").unwrap_or_else(|| "operator split".to_owned());
    let occurred_at = parse_optional_ts(args, "occurred_at")?.unwrap_or_else(Timestamp::now);

    if let Some(move_arr) = args.get("move_mentions").and_then(Value::as_array) {
        let mentions: Vec<MentionId> = move_arr
            .iter()
            .filter_map(Value::as_str)
            .map(MentionId::new)
            .collect();
        let event = engine
            .split_by_mentions(&scope, &source_id, &mentions, reason, occurred_at)
            .map_err(|e| e.to_string())?;
        return serde_json::to_value(event).map_err(|e| e.to_string());
    }

    let keep_phrases = parse_string_list(args.get("keep_phrases"))?;
    let split_phrases = parse_string_list(args.get("split_phrases"))?;
    let event = engine
        .split_by_phrases(
            &scope,
            &source_id,
            &keep_phrases,
            &split_phrases,
            reason,
            occurred_at,
        )
        .map_err(|e| e.to_string())?;
    serde_json::to_value(event).map_err(|e| e.to_string())
}

fn tool_merge(
    engine: &mut GroundEngine<SqliteGroundStore>,
    default_scope: &ScopeId,
    args: &Value,
) -> Result<Value, String> {
    let scope = resolve_scope(args, default_scope);
    let absorbed = EntityId::new(required_str(args, "absorbed_entity_id")?);
    let surviving = EntityId::new(required_str(args, "surviving_entity_id")?);
    let reason = optional_str(args, "reason").unwrap_or_else(|| "operator merge".to_owned());
    let occurred_at = parse_optional_ts(args, "occurred_at")?.unwrap_or_else(Timestamp::now);

    let event = engine
        .merge(&scope, &absorbed, &surviving, reason, occurred_at)
        .map_err(|e| e.to_string())?;
    serde_json::to_value(event).map_err(|e| e.to_string())
}

fn tool_feedback(
    engine: &mut GroundEngine<SqliteGroundStore>,
    default_scope: &ScopeId,
    args: &Value,
) -> Result<Value, String> {
    let scope = resolve_scope(args, default_scope);
    let decision_id = DecisionId::new(required_str(args, "decision_id")?);
    let true_same_entity = args
        .get("true_same_entity")
        .and_then(Value::as_bool)
        .ok_or_else(|| "missing required boolean argument 'true_same_entity'".to_owned())?;
    let note = optional_str(args, "note");
    let occurred_at = parse_optional_ts(args, "occurred_at")?.unwrap_or_else(Timestamp::now);

    let res = engine
        .record_feedback(
            &scope,
            &decision_id,
            FeedbackOutcome {
                true_same_entity,
                note,
            },
            occurred_at,
        )
        .map_err(|e| e.to_string())?;
    serde_json::to_value(res).map_err(|e| e.to_string())
}

fn tool_lookup(
    engine: &GroundEngine<SqliteGroundStore>,
    default_scope: &ScopeId,
    args: &Value,
) -> Result<Value, String> {
    let scope = resolve_scope(args, default_scope);
    let query = optional_str(args, "query").unwrap_or_default();
    let res = engine.lookup(&scope, &query).map_err(|e| e.to_string())?;
    serde_json::to_value(res).map_err(|e| e.to_string())
}

fn tool_inspect(
    engine: &GroundEngine<SqliteGroundStore>,
    default_scope: &ScopeId,
    args: &Value,
) -> Result<Value, String> {
    let scope = resolve_scope(args, default_scope);
    let res = engine.inspect(&scope).map_err(|e| e.to_string())?;
    serde_json::to_value(res).map_err(|e| e.to_string())
}

fn parse_cost_profile_arg(args: &Value) -> Result<Option<CostProfile>, String> {
    let Some(val) = args.get("cost_profile") else {
        return Ok(None);
    };
    if let Some(preset) = val.as_str() {
        return CostProfile::from_preset(preset)
            .map(Some)
            .map_err(|e| e.to_string());
    }
    let profile: CostProfile = serde_json::from_value(val.clone()).map_err(|e| e.to_string())?;
    profile.validate().map_err(|e| e.to_string())?;
    Ok(Some(profile))
}

fn parse_string_list(val: Option<&Value>) -> Result<Vec<String>, String> {
    let Some(arr) = val.and_then(Value::as_array) else {
        return Err("expected array of non-empty phrase strings".to_owned());
    };
    Ok(arr
        .iter()
        .filter_map(Value::as_str)
        .map(ToOwned::to_owned)
        .collect())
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
        Some(Value::Number(n)) => n
            .as_i64()
            .map(|s| Some(Timestamp::from_secs(s)))
            .ok_or_else(|| format!("invalid integer timestamp '{key}'")),
        Some(Value::String(s)) => parse_timestamp(s).map(Some).map_err(|e| e.to_string()),
        Some(_) => Err(format!("invalid timestamp type for '{key}'")),
    }
}

fn tool_definitions() -> Value {
    json!([
        {
            "name": "ground_ingest",
            "description": "Ingest raw mentions and claims (or plain text) through Stage 0 ExternalKey guards, dual-graph collective entity resolution, calibrated 3-way Bayes risk gating, EDC predicate alignment, and UTC temporal grounding.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scope": { "type": "string" },
                    "cost_profile": { "description": "'critical', 'standard', 'casual', or custom cost object" },
                    "text": { "type": "string" },
                    "observed_at": { "type": ["string", "integer"] },
                    "source_ref": { "type": "string" },
                    "mentions": { "type": "array", "items": { "type": "object" } },
                    "claims": { "type": "array", "items": { "type": "object" } }
                }
            }
        },
        {
            "name": "ground_split",
            "description": "Reversibly split a polluted entity cluster by explicit mention IDs or natural-language keep_phrases / split_phrases, adding permanent Cannot-Link walls and surfacing indecisive mentions as ambiguous_mentions.",
            "inputSchema": {
                "type": "object",
                "required": ["source_entity_id"],
                "properties": {
                    "scope": { "type": "string" },
                    "source_entity_id": { "type": "string" },
                    "move_mentions": { "type": "array", "items": { "type": "string" } },
                    "keep_phrases": { "type": "array", "items": { "type": "string" } },
                    "split_phrases": { "type": "array", "items": { "type": "string" } },
                    "reason": { "type": "string" },
                    "occurred_at": { "type": ["string", "integer"] }
                }
            }
        },
        {
            "name": "ground_merge",
            "description": "Merge two compatible entity clusters while strictly honoring Cannot-Link walls, EntityType compatibility, and exclusive ExternalKey invariants.",
            "inputSchema": {
                "type": "object",
                "required": ["absorbed_entity_id", "surviving_entity_id"],
                "properties": {
                    "scope": { "type": "string" },
                    "absorbed_entity_id": { "type": "string" },
                    "surviving_entity_id": { "type": "string" },
                    "reason": { "type": "string" },
                    "occurred_at": { "type": ["string", "integer"] }
                }
            }
        },
        {
            "name": "ground_feedback",
            "description": "Attach ground-truth feedback to a decision receipt to calibrate ECE bins, adapt asymmetric risk thresholds, and resolve provisional Defer decisions.",
            "inputSchema": {
                "type": "object",
                "required": ["decision_id", "true_same_entity"],
                "properties": {
                    "scope": { "type": "string" },
                    "decision_id": { "type": "string" },
                    "true_same_entity": { "type": "boolean" },
                    "note": { "type": "string" },
                    "occurred_at": { "type": ["string", "integer"] }
                }
            }
        },
        {
            "name": "ground_lookup",
            "description": "Search grounded entities, raw mentions, and EDC-canonicalized claims inside a scope by entity ID, canonical name, alias, or external key.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scope": { "type": "string" },
                    "query": { "type": "string" }
                }
            }
        },
        {
            "name": "ground_inspect",
            "description": "Inspect all clusters, attribute specs, calibration ECE metrics, constraint counts, and merge/split topology events for a scope.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scope": { "type": "string" }
                }
            }
        }
    ])
}
