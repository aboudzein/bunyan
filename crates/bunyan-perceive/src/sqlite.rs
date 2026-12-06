//! SQLite persistence adapter ([`SqlitePerceptionStore`]) behind Cargo feature `sqlite`.
//!
//! Uses bundled SQLite (`rusqlite` with `bundled`), WAL journaling, foreign key
//! enforcement, transactional `schema_migrations`, and strict `(scope, ...)`
//! multi-tenant isolation across snapshots and indexed perception decisions.

use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, OptionalExtension, params};

use crate::calibration::CascadeAction;
use crate::engine::PerceptionEngine;
use crate::envelope::{PerceiveError, ScopeId, Timestamp};
use crate::ports::{PerceptionSnapshot, PerceptionStore};

const SCHEMA_V1: &str = r"
CREATE TABLE IF NOT EXISTS schema_migrations (
    version    INTEGER PRIMARY KEY,
    applied_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS perceive_snapshots (
    scope           TEXT PRIMARY KEY,
    schema_version  INTEGER NOT NULL,
    feedback_count  INTEGER NOT NULL,
    decision_count  INTEGER NOT NULL,
    updated_at      INTEGER NOT NULL,
    snapshot_json   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS perceive_decisions (
    scope                 TEXT NOT NULL,
    decision_id           TEXT NOT NULL,
    envelope_id           TEXT NOT NULL,
    cascade_action        TEXT NOT NULL,
    calibrated_confidence REAL NOT NULL,
    mutated_belief_count  INTEGER NOT NULL,
    observed_at           INTEGER NOT NULL,
    PRIMARY KEY (scope, decision_id),
    FOREIGN KEY (scope) REFERENCES perceive_snapshots (scope) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_perceive_decisions_scope_action
    ON perceive_decisions (scope, cascade_action, observed_at);
";

/// SQLite-backed implementation of [`PerceptionStore`] featuring WAL journaling,
/// foreign keys, versioned schema migrations, and `(scope, ...)` isolation.
pub struct SqlitePerceptionStore {
    conn: Connection,
}

impl std::fmt::Debug for SqlitePerceptionStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SqlitePerceptionStore")
            .finish_non_exhaustive()
    }
}

impl SqlitePerceptionStore {
    /// Opens (or creates) a persistent SQLite database at `path` with WAL mode,
    /// foreign keys, and schema migrations applied.
    ///
    /// # Errors
    /// Returns [`PerceiveError::Storage`] if directory creation, opening, or
    /// schema initialization fails.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, PerceiveError> {
        let path_ref = path.as_ref();
        if let Some(parent) = path_ref.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| {
                PerceiveError::Storage(format!(
                    "failed to create sqlite directory '{}': {e}",
                    parent.display()
                ))
            })?;
        }
        let conn = Connection::open(path_ref).map_err(sql_err)?;
        conn.pragma_update(None, "journal_mode", "WAL")
            .map_err(sql_err)?;
        conn.pragma_update(None, "busy_timeout", 5000)
            .map_err(sql_err)?;
        Self::init_connection(conn)
    }

    /// Opens an isolated in-memory SQLite database with foreign keys enabled and
    /// schema migrations applied.
    ///
    /// # Errors
    /// Returns [`PerceiveError::Storage`] if initialization fails.
    pub fn open_in_memory() -> Result<Self, PerceiveError> {
        let conn = Connection::open_in_memory().map_err(sql_err)?;
        Self::init_connection(conn)
    }

    fn init_connection(conn: Connection) -> Result<Self, PerceiveError> {
        conn.pragma_update(None, "foreign_keys", "ON")
            .map_err(sql_err)?;
        conn.execute_batch(SCHEMA_V1).map_err(sql_err)?;

        let existing: Option<i64> = conn
            .query_row(
                "SELECT version FROM schema_migrations WHERE version = 1",
                [],
                |row| row.get(0),
            )
            .optional()
            .map_err(sql_err)?;

        if existing.is_none() {
            let applied_at = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0_i64, |d| i64::try_from(d.as_secs()).unwrap_or(0));
            conn.execute(
                "INSERT INTO schema_migrations (version, applied_at) VALUES (1, ?1)",
                params![applied_at],
            )
            .map_err(sql_err)?;
        }

        Ok(Self { conn })
    }

    /// Returns the highest applied schema migration version (`1`).
    ///
    /// # Errors
    /// Returns [`PerceiveError::Storage`] if querying migrations fails.
    pub fn schema_version(&self) -> Result<i64, PerceiveError> {
        self.conn
            .query_row(
                "SELECT COALESCE(MAX(version), 0) FROM schema_migrations",
                [],
                |row| row.get(0),
            )
            .map_err(sql_err)
    }
}

impl PerceptionStore for SqlitePerceptionStore {
    fn save_snapshot(&mut self, snapshot: &PerceptionSnapshot) -> Result<(), PerceiveError> {
        let json_payload = serde_json::to_string(snapshot).map_err(json_err)?;
        let feedback_count = i64::try_from(snapshot.feedback_count)
            .map_err(|_| PerceiveError::Storage("feedback count overflow".to_owned()))?;
        let decision_count = i64::try_from(snapshot.decisions.len())
            .map_err(|_| PerceiveError::Storage("decision count overflow".to_owned()))?;
        let updated_at = snapshot.last_updated_at.map_or(0, Timestamp::as_secs);
        let scope = snapshot.scope.as_str();

        let tx = self.conn.transaction().map_err(sql_err)?;
        tx.execute(
            "INSERT INTO perceive_snapshots (
                scope, schema_version, feedback_count, decision_count, updated_at, snapshot_json
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6)
             ON CONFLICT(scope) DO UPDATE SET
                schema_version = excluded.schema_version,
                feedback_count = excluded.feedback_count,
                decision_count = excluded.decision_count,
                updated_at     = excluded.updated_at,
                snapshot_json  = excluded.snapshot_json",
            params![
                scope,
                i64::from(snapshot.schema_version),
                feedback_count,
                decision_count,
                updated_at,
                json_payload
            ],
        )
        .map_err(sql_err)?;

        tx.execute(
            "DELETE FROM perceive_decisions WHERE scope = ?1",
            params![scope],
        )
        .map_err(sql_err)?;

        for dec in &snapshot.decisions {
            let action_label = match dec.cascade_action {
                CascadeAction::AcceptLocal => "accept_local",
                CascadeAction::Escalate { .. } => "escalate",
                CascadeAction::Abstain { .. } => "abstain",
            };
            let mutated_count = i64::try_from(dec.mutated_belief_count())
                .map_err(|_| PerceiveError::Storage("mutated count overflow".to_owned()))?;
            tx.execute(
                "INSERT INTO perceive_decisions (
                    scope, decision_id, envelope_id, cascade_action,
                    calibrated_confidence, mutated_belief_count, observed_at
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                params![
                    scope,
                    dec.decision_id.as_str(),
                    dec.envelope_id.as_str(),
                    action_label,
                    dec.calibrated_confidence,
                    mutated_count,
                    dec.timestamp.as_secs()
                ],
            )
            .map_err(sql_err)?;
        }

        tx.commit().map_err(sql_err)?;
        Ok(())
    }

    fn load_snapshot(&self, scope: &ScopeId) -> Result<Option<PerceptionSnapshot>, PerceiveError> {
        let json_opt: Option<String> = self
            .conn
            .query_row(
                "SELECT snapshot_json FROM perceive_snapshots WHERE scope = ?1",
                params![scope.as_str()],
                |row| row.get(0),
            )
            .optional()
            .map_err(sql_err)?;

        let Some(raw) = json_opt else {
            return Ok(None);
        };
        let snapshot: PerceptionSnapshot = serde_json::from_str(&raw).map_err(json_err)?;
        let _ = PerceptionEngine::from_snapshot(snapshot.clone())?;
        Ok(Some(snapshot))
    }

    fn list_scopes(&self) -> Result<Vec<ScopeId>, PerceiveError> {
        let mut stmt = self
            .conn
            .prepare("SELECT scope FROM perceive_snapshots ORDER BY scope ASC")
            .map_err(sql_err)?;
        let rows = stmt
            .query_map([], |row| row.get::<_, String>(0))
            .map_err(sql_err)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(ScopeId::new(row.map_err(sql_err)?));
        }
        Ok(out)
    }

    fn delete_scope(&mut self, scope: &ScopeId) -> Result<(), PerceiveError> {
        self.conn
            .execute(
                "DELETE FROM perceive_snapshots WHERE scope = ?1",
                params![scope.as_str()],
            )
            .map_err(sql_err)?;
        Ok(())
    }
}

#[expect(clippy::needless_pass_by_value)]
fn sql_err(err: rusqlite::Error) -> PerceiveError {
    PerceiveError::Storage(err.to_string())
}

#[expect(clippy::needless_pass_by_value)]
fn json_err(err: serde_json::Error) -> PerceiveError {
    PerceiveError::Storage(format!("snapshot serialization error: {err}"))
}
