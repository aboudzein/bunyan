//! Stdio JSON-RPC 2.0 MCP server binary for `bunyan-perceive`.

use std::env;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;

use bunyan_perceive::{McpDispatcher, ScopeId, SqlitePerceptionStore};

struct Config {
    db_path: PathBuf,
    default_scope: ScopeId,
}

fn main() {
    let config = match parse_args() {
        Ok(Some(c)) => c,
        Ok(None) => return,
        Err(msg) => {
            eprintln!("bunyan-perceive-mcp error: {msg}");
            std::process::exit(2);
        }
    };

    let store = match SqlitePerceptionStore::open(&config.db_path) {
        Ok(s) => s,
        Err(err) => {
            eprintln!(
                "failed to open perceive SQLite database at '{}': {err}",
                config.db_path.display()
            );
            std::process::exit(1);
        }
    };

    eprintln!(
        "bunyan-perceive-mcp listening on stdio (db={}, default_scope={})",
        config.db_path.display(),
        config.default_scope
    );

    let mut dispatcher = McpDispatcher::new(store, config.default_scope);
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
        if let Some(resp) = dispatcher.handle_line(trimmed) {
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
    let mut db_path: Option<PathBuf> = env::var_os("BUNYAN_PERCEIVE_DB").map(PathBuf::from);
    let mut default_scope =
        env::var("BUNYAN_PERCEIVE_SCOPE").unwrap_or_else(|_| "default".to_owned());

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
                    "bunyan-perceive-mcp [--db <path>] [--scope <scope>]\n\n\
                     Environment variables:\n  \
                     BUNYAN_PERCEIVE_DB     SQLite path (default: ~/.bunyan/perceive.db)\n  \
                     BUNYAN_PERCEIVE_SCOPE  Default ScopeId (default: default)"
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
        PathBuf::from(home).join(".bunyan").join("perceive.db")
    } else {
        PathBuf::from(".bunyan").join("perceive.db")
    }
}
