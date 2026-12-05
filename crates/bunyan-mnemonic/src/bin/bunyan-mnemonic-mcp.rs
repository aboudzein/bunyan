//! Stdio MCP JSON-RPC 2.0 server binary for `bunyan-mnemonic`.
//!
//! Reads newline-delimited JSON-RPC 2.0 requests from `stdin` and writes
//! responses exclusively to `stdout`, sending any startup or fatal diagnostics
//! to `stderr`.

use std::env;
use std::io;
use std::path::PathBuf;
use std::process::ExitCode;

use bunyan_mnemonic::mcp::McpServer;
use bunyan_mnemonic::{ScopeId, SqliteStore};

struct Config {
    db_path: PathBuf,
    scope: ScopeId,
}

enum ParseOutcome {
    Run(Config),
    ExitOk,
    ExitErr(String),
}

fn main() -> ExitCode {
    match parse_args(env::args().skip(1)) {
        ParseOutcome::ExitOk => ExitCode::SUCCESS,
        ParseOutcome::ExitErr(msg) => {
            eprintln!("bunyan-mnemonic-mcp: {msg}");
            eprintln!("run with --help for usage");
            ExitCode::from(2)
        }
        ParseOutcome::Run(cfg) => run(cfg),
    }
}

fn run(cfg: Config) -> ExitCode {
    let store = match SqliteStore::open(&cfg.db_path) {
        Ok(s) => s,
        Err(err) => {
            eprintln!(
                "bunyan-mnemonic-mcp: failed to open SQLite store at '{}': {err}",
                cfg.db_path.display()
            );
            return ExitCode::FAILURE;
        }
    };

    let mut server = McpServer::new(store, cfg.scope);
    let stdin = io::stdin();
    let stdout = io::stdout();
    if let Err(err) = server.serve(stdin.lock(), stdout.lock()) {
        eprintln!("bunyan-mnemonic-mcp: stdio loop failed: {err}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn parse_args<I: IntoIterator<Item = String>>(args: I) -> ParseOutcome {
    let mut db_override: Option<PathBuf> = None;
    let mut scope_override: Option<String> = None;
    let mut iter = args.into_iter();

    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_help();
                return ParseOutcome::ExitOk;
            }
            "-V" | "--version" => {
                eprintln!("bunyan-mnemonic-mcp {}", env!("CARGO_PKG_VERSION"));
                return ParseOutcome::ExitOk;
            }
            "--db" => match iter.next() {
                Some(val) if !val.trim().is_empty() => db_override = Some(PathBuf::from(val)),
                _ => return ParseOutcome::ExitErr("--db requires a non-empty path".to_owned()),
            },
            "--scope" => match iter.next() {
                Some(val) if !val.trim().is_empty() => scope_override = Some(val),
                _ => return ParseOutcome::ExitErr("--scope requires a non-empty value".to_owned()),
            },
            _ if arg.starts_with("--db=") => {
                let val = arg.trim_start_matches("--db=");
                if val.trim().is_empty() {
                    return ParseOutcome::ExitErr("--db requires a non-empty path".to_owned());
                }
                db_override = Some(PathBuf::from(val));
            }
            _ if arg.starts_with("--scope=") => {
                let val = arg.trim_start_matches("--scope=");
                if val.trim().is_empty() {
                    return ParseOutcome::ExitErr("--scope requires a non-empty value".to_owned());
                }
                scope_override = Some(val.to_owned());
            }
            other => {
                return ParseOutcome::ExitErr(format!("unknown argument '{other}'"));
            }
        }
    }

    let db_path = db_override.unwrap_or_else(default_db_path);
    let scope_str = scope_override
        .or_else(|| env::var("BUNYAN_MNEMONIC_SCOPE").ok())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "default".to_owned());

    ParseOutcome::Run(Config {
        db_path,
        scope: ScopeId::new(scope_str),
    })
}

fn default_db_path() -> PathBuf {
    if let Ok(path) = env::var("BUNYAN_MNEMONIC_DB")
        && !path.trim().is_empty()
    {
        return PathBuf::from(path);
    }
    if let Some(home) = env::var_os("HOME").or_else(|| env::var_os("USERPROFILE")) {
        return PathBuf::from(home).join(".bunyan").join("mnemonic.db");
    }
    PathBuf::from(".bunyan").join("mnemonic.db")
}

fn print_help() {
    eprintln!(
        "bunyan-mnemonic-mcp {} — stdio MCP server for bunyan-mnemonic\n\
         \n\
         USAGE:\n\
         \t  bunyan-mnemonic-mcp [--db <PATH>] [--scope <ID>]\n\
         \n\
         OPTIONS:\n\
         \t  --db <PATH>     SQLite database file [env: BUNYAN_MNEMONIC_DB, default: ~/.bunyan/mnemonic.db]\n\
         \t  --scope <ID>    Default multi-tenant scope [env: BUNYAN_MNEMONIC_SCOPE, default: default]\n\
         \t  -h, --help      Print help to stderr\n\
         \t  -V, --version   Print version to stderr",
        env!("CARGO_PKG_VERSION")
    );
}
