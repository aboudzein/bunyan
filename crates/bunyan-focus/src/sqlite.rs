//! SQLite persistence adapter ([`SqliteFocusStore`]) behind Cargo feature `sqlite`.
//!
//! Uses bundled SQLite (`rusqlite` with `bundled`), WAL journaling, foreign key
//! enforcement, transactional `schema_migrations`, and strict `(scope, ...)`
//! multi-tenant isolation across snapshots and indexed frame metadata.

use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, OptionalExtension, params};

use crate::engine::{FocusEngine, FocusStore};
use crate::frame::{FocusError, FocusSnapshot, ScopeId, Timestamp};

const SCHEMA_V1: &str = r"
CREATE TABLE IF NOT EXISTS schema_migrations (
    version    INTEGER PRIMARY KEY,
    applied_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS focus_snapshots (
    scope           TEXT PRIMARY KEY,
    schema_version  INTEGER NOT NULL,
    active_frame_id TEXT,
    frame_count     INTEGER NOT NULL,
    updated_at      INTEGER NOT NULL,
    snapshot_json   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS focus_frames (
    scope      TEXT NOT NULL,
    id         TEXT NOT NULL,
    title      TEXT NOT NULL,
    status     TEXT NOT NULL,
    priority   REAL NOT NULL,
    pinned     INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    PRIMARY KEY (scope, id),
    FOREIGN KEY (scope) REFERENCES focus_snapshots (scope) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_focus_frames_scope_status
    ON focus_frames (scope, status);
";

/// SQLite-backed implementation of [`FocusStore`] featuring WAL journaling,
/// foreign keys, versioned schema migrations, and `(scope, ...)` isolation.
pub struct SqliteFocusStore {
    conn: Connection,
}

impl std::fmt::Debug for SqliteFocusStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SqliteFocusStore").finish_non_exhaustive()
    }
}

impl SqliteFocusStore {
    /// Opens (or creates) a persistent SQLite database at `path` with WAL mode,
    /// foreign keys, and schema migrations applied.
    ///
    /// # Errors
    /// Returns [`FocusError::Storage`] if directory creation, opening, or
    /// schema initialization fails.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, FocusError> {
        let path_ref = path.as_ref();
        if let Some(parent) = path_ref.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| {
                FocusError::Storage(format!(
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
    /// Returns [`FocusError::Storage`] if initialization fails.
    pub fn open_in_memory() -> Result<Self, FocusError> {
        let conn = Connection::open_in_memory().map_err(sql_err)?;
        Self::init_connection(conn)
    }

    fn init_connection(conn: Connection) -> Result<Self, FocusError> {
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
    /// Returns [`FocusError::Storage`] if querying migrations fails.
    pub fn schema_version(&self) -> Result<i64, FocusError> {
        self.conn
            .query_row(
                "SELECT COALESCE(MAX(version), 0) FROM schema_migrations",
                [],
                |row| row.get(0),
            )
            .map_err(sql_err)
    }
}

impl FocusStore for SqliteFocusStore {
    fn save_snapshot(&mut self, snapshot: &FocusSnapshot) -> Result<(), FocusError> {
        let json_payload = serde_json::to_string(snapshot).map_err(json_err)?;
        let active_id = snapshot.stack.last().map(|id| id.as_str().to_owned());
        let frame_count = i64::try_from(snapshot.frames.len())
            .map_err(|_| FocusError::Storage("frame count overflow".to_owned()))?;
        let updated_at = snapshot.last_active_at.map_or(0, Timestamp::as_secs);
        let scope = snapshot.scope.as_str();

        let tx = self.conn.transaction().map_err(sql_err)?;
        tx.execute(
            "INSERT INTO focus_snapshots (
                scope, schema_version, active_frame_id, frame_count, updated_at, snapshot_json
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6)
             ON CONFLICT(scope) DO UPDATE SET
                schema_version  = excluded.schema_version,
                active_frame_id = excluded.active_frame_id,
                frame_count     = excluded.frame_count,
                updated_at      = excluded.updated_at,
                snapshot_json   = excluded.snapshot_json",
            params![
                scope,
                i64::from(snapshot.schema_version),
                active_id,
                frame_count,
                updated_at,
                json_payload
            ],
        )
        .map_err(sql_err)?;

        tx.execute("DELETE FROM focus_frames WHERE scope = ?1", params![scope])
            .map_err(sql_err)?;

        for frame in &snapshot.frames {
            tx.execute(
                "INSERT INTO focus_frames (
                    scope, id, title, status, priority, pinned, updated_at
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                params![
                    scope,
                    frame.id.as_str(),
                    frame.title,
                    frame.status.as_str(),
                    frame.priority,
                    i64::from(frame.pinned),
                    frame.updated_at.as_secs()
                ],
            )
            .map_err(sql_err)?;
        }

        tx.commit().map_err(sql_err)?;
        Ok(())
    }

    fn load_snapshot(&self, scope: &ScopeId) -> Result<Option<FocusSnapshot>, FocusError> {
        let json_opt: Option<String> = self
            .conn
            .query_row(
                "SELECT snapshot_json FROM focus_snapshots WHERE scope = ?1",
                params![scope.as_str()],
                |row| row.get(0),
            )
            .optional()
            .map_err(sql_err)?;

        let Some(raw) = json_opt else {
            return Ok(None);
        };
        let snapshot: FocusSnapshot = serde_json::from_str(&raw).map_err(json_err)?;
        // Validate structural invariants on restore.
        let _ = FocusEngine::from_snapshot(snapshot.clone())?;
        Ok(Some(snapshot))
    }

    fn list_scopes(&self) -> Result<Vec<ScopeId>, FocusError> {
        let mut stmt = self
            .conn
            .prepare("SELECT scope FROM focus_snapshots ORDER BY scope ASC")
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

    fn delete_scope(&mut self, scope: &ScopeId) -> Result<(), FocusError> {
        self.conn
            .execute(
                "DELETE FROM focus_snapshots WHERE scope = ?1",
                params![scope.as_str()],
            )
            .map_err(sql_err)?;
        Ok(())
    }
}

#[expect(clippy::needless_pass_by_value)]
fn sql_err(err: rusqlite::Error) -> FocusError {
    FocusError::Storage(err.to_string())
}

#[expect(clippy::needless_pass_by_value)]
fn json_err(err: serde_json::Error) -> FocusError {
    FocusError::Storage(format!("snapshot serialization error: {err}"))
}
