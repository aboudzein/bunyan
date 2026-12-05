//! Feature-gated SQLite adapter ([`SqliteCompactStore`]) implementing
//! [`CompactStore`].
//!
//! Enabled via `--features sqlite` (or `--features mcp`). Uses `rusqlite` with
//! bundled SQLite compiled directly in, keeping the default `bunyan-compact`
//! core zero-I/O and free of database dependencies.
//!
//! # Guarantees
//!
//! - `PRAGMA journal_mode = WAL`, `PRAGMA foreign_keys = ON`, and
//!   `PRAGMA busy_timeout = 5000` for file-backed stores.
//! - Versioned `schema_migrations` tracking.
//! - Multi-tenant `(scope, id)` and `(scope, pointer_id)` primary keys with
//!   cascading foreign-key integrity from `disk_pointers` to `context_items`.

use std::fs;
use std::path::Path;
use std::str::FromStr;

use rusqlite::{Connection, ErrorCode, OptionalExtension, Row, params};

use crate::checkpoint::Checkpoint;
use crate::item::{
    CacheLayer, ClaimRef, ContextItem, DiskPointer, EpistemicState, ItemId, ItemKind, ScopeId,
    SessionId, TaskId, Timestamp,
};
use crate::store::{CompactStore, StoreError};

const SCHEMA_V1: &str = r"
CREATE TABLE IF NOT EXISTS schema_migrations (
    version    INTEGER PRIMARY KEY,
    applied_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS context_items (
    scope              TEXT NOT NULL,
    id                 TEXT NOT NULL,
    session_id         TEXT NOT NULL,
    kind               TEXT NOT NULL,
    layer              TEXT NOT NULL,
    content            TEXT NOT NULL,
    tokens             INTEGER NOT NULL,
    turn_index         INTEGER NOT NULL,
    timestamp          INTEGER NOT NULL,
    linked_tasks_json  TEXT NOT NULL,
    linked_claims_json TEXT NOT NULL,
    epistemic_json     TEXT NOT NULL,
    pinned             INTEGER NOT NULL,
    summary_generation INTEGER NOT NULL,
    disk_pointer_json  TEXT,
    PRIMARY KEY (scope, id)
);

CREATE INDEX IF NOT EXISTS idx_context_items_session
    ON context_items (scope, session_id, turn_index, id);

CREATE TABLE IF NOT EXISTS disk_pointers (
    scope            TEXT NOT NULL,
    pointer_id       TEXT NOT NULL,
    item_id          TEXT NOT NULL,
    session_id       TEXT NOT NULL,
    original_tokens  INTEGER NOT NULL,
    content_sha256   TEXT NOT NULL,
    summary_stub     TEXT NOT NULL,
    stub_tokens      INTEGER NOT NULL,
    PRIMARY KEY (scope, pointer_id),
    FOREIGN KEY (scope, item_id) REFERENCES context_items (scope, id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS checkpoints (
    scope           TEXT NOT NULL,
    id              TEXT NOT NULL,
    session_id      TEXT NOT NULL,
    created_at      INTEGER NOT NULL,
    at_turn         INTEGER NOT NULL,
    generation      INTEGER NOT NULL,
    checkpoint_json TEXT NOT NULL,
    PRIMARY KEY (scope, id)
);

CREATE INDEX IF NOT EXISTS idx_checkpoints_session
    ON checkpoints (scope, session_id, generation, id);
";

/// SQLite-backed implementation of [`CompactStore`] featuring WAL mode,
/// foreign keys, versioned `schema_migrations`, and full persistence for raw
/// context items, lossless disk pointers, and compiled checkpoints.
pub struct SqliteCompactStore {
    conn: Connection,
}

impl std::fmt::Debug for SqliteCompactStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SqliteCompactStore").finish_non_exhaustive()
    }
}

impl SqliteCompactStore {
    /// Opens (or creates) a persistent SQLite database at `path` with WAL
    /// journaling, foreign keys, and schema migrations applied.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Backend`] if parent directories cannot be created
    /// or SQLite initialization fails.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, StoreError> {
        let path_ref = path.as_ref();
        if let Some(parent) = path_ref.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| {
                StoreError::Backend(format!(
                    "failed to create sqlite directory '{}': {e}",
                    parent.display()
                ))
            })?;
        }
        let conn = Connection::open(path_ref).map_err(|e| sql_err(&e))?;
        conn.pragma_update(None, "journal_mode", "WAL")
            .map_err(|e| sql_err(&e))?;
        conn.pragma_update(None, "busy_timeout", 5000)
            .map_err(|e| sql_err(&e))?;
        Self::init_connection(conn)
    }

    /// Opens an isolated in-memory SQLite database with foreign keys enabled
    /// and schema migrations applied.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Backend`] if SQLite initialization fails.
    pub fn open_in_memory() -> Result<Self, StoreError> {
        let conn = Connection::open_in_memory().map_err(|e| sql_err(&e))?;
        Self::init_connection(conn)
    }

    fn init_connection(conn: Connection) -> Result<Self, StoreError> {
        conn.pragma_update(None, "foreign_keys", "ON")
            .map_err(|e| sql_err(&e))?;
        conn.execute_batch(SCHEMA_V1).map_err(|e| sql_err(&e))?;

        let existing: Option<i64> = conn
            .query_row(
                "SELECT version FROM schema_migrations WHERE version = 1",
                [],
                |row| row.get(0),
            )
            .optional()
            .map_err(|e| sql_err(&e))?;
        if existing.is_none() {
            conn.execute(
                "INSERT INTO schema_migrations (version, applied_at) VALUES (1, ?1)",
                params![Timestamp::now().unix_secs()],
            )
            .map_err(|e| sql_err(&e))?;
        }

        Ok(Self { conn })
    }

    /// Returns the highest applied schema migration version (`1`).
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Backend`] if querying `schema_migrations` fails.
    pub fn schema_version(&self) -> Result<i64, StoreError> {
        self.conn
            .query_row(
                "SELECT COALESCE(MAX(version), 0) FROM schema_migrations",
                [],
                |row| row.get(0),
            )
            .map_err(|e| sql_err(&e))
    }
}

impl CompactStore for SqliteCompactStore {
    fn append_item(&mut self, item: ContextItem) -> Result<(), StoreError> {
        let linked_tasks_json =
            serde_json::to_string(&item.linked_tasks).map_err(|e| json_err(&e))?;
        let linked_claims_json =
            serde_json::to_string(&item.linked_claims).map_err(|e| json_err(&e))?;
        let epistemic_json = serde_json::to_string(&item.epistemic).map_err(|e| json_err(&e))?;
        let disk_pointer_json = item
            .disk_pointer
            .as_ref()
            .map(serde_json::to_string)
            .transpose()
            .map_err(|e| json_err(&e))?;

        let insert_res = self.conn.execute(
            "INSERT INTO context_items (
                scope, id, session_id, kind, layer, content, tokens, turn_index,
                timestamp, linked_tasks_json, linked_claims_json, epistemic_json,
                pinned, summary_generation, disk_pointer_json
            ) VALUES (
                ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8,
                ?9, ?10, ?11, ?12,
                ?13, ?14, ?15
            )",
            params![
                item.scope.as_str(),
                item.id.as_str(),
                item.session_id.as_str(),
                item.kind.as_str(),
                item.layer.as_str(),
                item.content,
                i64::from(item.tokens),
                i64::from(item.turn_index),
                item.timestamp.unix_secs(),
                linked_tasks_json,
                linked_claims_json,
                epistemic_json,
                i64::from(item.pinned),
                i64::from(item.summary_generation),
                disk_pointer_json,
            ],
        );

        match insert_res {
            Ok(_) => Ok(()),
            Err(rusqlite::Error::SqliteFailure(err, _))
                if err.code == ErrorCode::ConstraintViolation =>
            {
                Err(StoreError::DuplicateItem {
                    scope: item.scope,
                    id: item.id,
                })
            }
            Err(err) => Err(sql_err(&err)),
        }
    }

    fn get_item(&self, scope: &ScopeId, id: &ItemId) -> Result<Option<ContextItem>, StoreError> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT
                    scope, id, session_id, kind, layer, content, tokens, turn_index,
                    timestamp, linked_tasks_json, linked_claims_json, epistemic_json,
                    pinned, summary_generation, disk_pointer_json
                 FROM context_items
                 WHERE scope = ?1 AND id = ?2",
            )
            .map_err(|e| sql_err(&e))?;
        let mut rows = stmt
            .query(params![scope.as_str(), id.as_str()])
            .map_err(|e| sql_err(&e))?;
        match rows.next().map_err(|e| sql_err(&e))? {
            Some(row) => Ok(Some(decode_item(row)?)),
            None => Ok(None),
        }
    }

    fn list_session_items(
        &self,
        scope: &ScopeId,
        session_id: &SessionId,
    ) -> Result<Vec<ContextItem>, StoreError> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT
                    scope, id, session_id, kind, layer, content, tokens, turn_index,
                    timestamp, linked_tasks_json, linked_claims_json, epistemic_json,
                    pinned, summary_generation, disk_pointer_json
                 FROM context_items
                 WHERE scope = ?1 AND session_id = ?2
                 ORDER BY turn_index ASC, id ASC",
            )
            .map_err(|e| sql_err(&e))?;
        let mut rows = stmt
            .query(params![scope.as_str(), session_id.as_str()])
            .map_err(|e| sql_err(&e))?;
        let mut out = Vec::new();
        while let Some(row) = rows.next().map_err(|e| sql_err(&e))? {
            out.push(decode_item(row)?);
        }
        Ok(out)
    }

    fn update_epistemic_state(
        &mut self,
        scope: &ScopeId,
        id: &ItemId,
        epistemic: EpistemicState,
    ) -> Result<ContextItem, StoreError> {
        let epistemic_json = serde_json::to_string(&epistemic).map_err(|e| json_err(&e))?;
        let changed = self
            .conn
            .execute(
                "UPDATE context_items SET epistemic_json = ?3 WHERE scope = ?1 AND id = ?2",
                params![scope.as_str(), id.as_str(), epistemic_json],
            )
            .map_err(|e| sql_err(&e))?;
        if changed == 0 {
            return Err(StoreError::ItemNotFound {
                scope: scope.clone(),
                id: id.clone(),
            });
        }
        self.get_item(scope, id)?
            .ok_or_else(|| StoreError::ItemNotFound {
                scope: scope.clone(),
                id: id.clone(),
            })
    }

    fn record_disk_pointer(&mut self, pointer: DiskPointer) -> Result<(), StoreError> {
        let exists: Option<i64> = self
            .conn
            .query_row(
                "SELECT 1 FROM context_items WHERE scope = ?1 AND id = ?2",
                params![pointer.scope.as_str(), pointer.item_id.as_str()],
                |row| row.get(0),
            )
            .optional()
            .map_err(|e| sql_err(&e))?;
        if exists.is_none() {
            return Err(StoreError::ItemNotFound {
                scope: pointer.scope,
                id: pointer.item_id,
            });
        }

        self.conn
            .execute(
                "INSERT INTO disk_pointers (
                    scope, pointer_id, item_id, session_id, original_tokens,
                    content_sha256, summary_stub, stub_tokens
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
                ON CONFLICT(scope, pointer_id) DO UPDATE SET
                    item_id = excluded.item_id,
                    session_id = excluded.session_id,
                    original_tokens = excluded.original_tokens,
                    content_sha256 = excluded.content_sha256,
                    summary_stub = excluded.summary_stub,
                    stub_tokens = excluded.stub_tokens",
                params![
                    pointer.scope.as_str(),
                    pointer.pointer_id,
                    pointer.item_id.as_str(),
                    pointer.session_id.as_str(),
                    i64::from(pointer.original_tokens),
                    pointer.content_sha256,
                    pointer.summary_stub,
                    i64::from(pointer.stub_tokens),
                ],
            )
            .map_err(|e| sql_err(&e))?;
        Ok(())
    }

    fn lookup_disk_pointer(
        &self,
        scope: &ScopeId,
        pointer_id: &str,
    ) -> Result<Option<DiskPointer>, StoreError> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT
                    scope, pointer_id, item_id, session_id, original_tokens,
                    content_sha256, summary_stub, stub_tokens
                 FROM disk_pointers
                 WHERE scope = ?1 AND pointer_id = ?2",
            )
            .map_err(|e| sql_err(&e))?;
        let mut rows = stmt
            .query(params![scope.as_str(), pointer_id])
            .map_err(|e| sql_err(&e))?;
        match rows.next().map_err(|e| sql_err(&e))? {
            Some(row) => Ok(Some(decode_pointer(row)?)),
            None => Ok(None),
        }
    }

    fn save_checkpoint(&mut self, checkpoint: Checkpoint) -> Result<(), StoreError> {
        let json = serde_json::to_string(&checkpoint).map_err(|e| json_err(&e))?;
        self.conn
            .execute(
                "INSERT INTO checkpoints (
                    scope, id, session_id, created_at, at_turn, generation, checkpoint_json
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
                ON CONFLICT(scope, id) DO UPDATE SET
                    session_id = excluded.session_id,
                    created_at = excluded.created_at,
                    at_turn = excluded.at_turn,
                    generation = excluded.generation,
                    checkpoint_json = excluded.checkpoint_json",
                params![
                    checkpoint.scope.as_str(),
                    checkpoint.id.as_str(),
                    checkpoint.session_id.as_str(),
                    checkpoint.created_at.unix_secs(),
                    i64::from(checkpoint.at_turn),
                    i64::from(checkpoint.generation),
                    json,
                ],
            )
            .map_err(|e| sql_err(&e))?;
        Ok(())
    }

    fn latest_checkpoint(
        &self,
        scope: &ScopeId,
        session_id: &SessionId,
    ) -> Result<Option<Checkpoint>, StoreError> {
        let raw: Option<String> = self
            .conn
            .query_row(
                "SELECT checkpoint_json FROM checkpoints
                 WHERE scope = ?1 AND session_id = ?2
                 ORDER BY generation DESC, id DESC
                 LIMIT 1",
                params![scope.as_str(), session_id.as_str()],
                |row| row.get(0),
            )
            .optional()
            .map_err(|e| sql_err(&e))?;
        raw.map(|s| serde_json::from_str(&s).map_err(|e| json_err(&e)))
            .transpose()
    }

    fn list_checkpoints(
        &self,
        scope: &ScopeId,
        session_id: &SessionId,
    ) -> Result<Vec<Checkpoint>, StoreError> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT checkpoint_json FROM checkpoints
                 WHERE scope = ?1 AND session_id = ?2
                 ORDER BY generation ASC, id ASC",
            )
            .map_err(|e| sql_err(&e))?;
        let mut rows = stmt
            .query(params![scope.as_str(), session_id.as_str()])
            .map_err(|e| sql_err(&e))?;
        let mut out = Vec::new();
        while let Some(row) = rows.next().map_err(|e| sql_err(&e))? {
            let raw: String = row.get(0).map_err(|e| sql_err(&e))?;
            let cp: Checkpoint = serde_json::from_str(&raw).map_err(|e| json_err(&e))?;
            out.push(cp);
        }
        Ok(out)
    }
}

fn decode_item(row: &Row<'_>) -> Result<ContextItem, StoreError> {
    let scope: String = row.get(0).map_err(|e| sql_err(&e))?;
    let id: String = row.get(1).map_err(|e| sql_err(&e))?;
    let session_id: String = row.get(2).map_err(|e| sql_err(&e))?;
    let kind_str: String = row.get(3).map_err(|e| sql_err(&e))?;
    let layer_str: String = row.get(4).map_err(|e| sql_err(&e))?;
    let content: String = row.get(5).map_err(|e| sql_err(&e))?;
    let tokens_i64: i64 = row.get(6).map_err(|e| sql_err(&e))?;
    let turn_i64: i64 = row.get(7).map_err(|e| sql_err(&e))?;
    let timestamp_secs: i64 = row.get(8).map_err(|e| sql_err(&e))?;
    let linked_tasks_json: String = row.get(9).map_err(|e| sql_err(&e))?;
    let linked_claims_json: String = row.get(10).map_err(|e| sql_err(&e))?;
    let epistemic_json: String = row.get(11).map_err(|e| sql_err(&e))?;
    let pinned_i64: i64 = row.get(12).map_err(|e| sql_err(&e))?;
    let gen_i64: i64 = row.get(13).map_err(|e| sql_err(&e))?;
    let disk_pointer_json: Option<String> = row.get(14).map_err(|e| sql_err(&e))?;

    let kind = ItemKind::from_str(&kind_str).map_err(|e| StoreError::Backend(e.to_string()))?;
    let layer = CacheLayer::from_str(&layer_str).map_err(|e| StoreError::Backend(e.to_string()))?;
    let linked_tasks: Vec<TaskId> =
        serde_json::from_str(&linked_tasks_json).map_err(|e| json_err(&e))?;
    let linked_claims: Vec<ClaimRef> =
        serde_json::from_str(&linked_claims_json).map_err(|e| json_err(&e))?;
    let epistemic: EpistemicState =
        serde_json::from_str(&epistemic_json).map_err(|e| json_err(&e))?;
    let disk_pointer: Option<DiskPointer> = disk_pointer_json
        .map(|raw| serde_json::from_str(&raw).map_err(|e| json_err(&e)))
        .transpose()?;

    Ok(ContextItem {
        id: ItemId::new(id),
        scope: ScopeId::new(scope),
        session_id: SessionId::new(session_id),
        kind,
        layer,
        content,
        tokens: u32::try_from(tokens_i64).unwrap_or(0),
        turn_index: u32::try_from(turn_i64).unwrap_or(0),
        timestamp: Timestamp::from_unix_secs(timestamp_secs),
        linked_tasks,
        linked_claims,
        epistemic,
        pinned: pinned_i64 != 0,
        summary_generation: u32::try_from(gen_i64).unwrap_or(0),
        disk_pointer,
    })
}

fn decode_pointer(row: &Row<'_>) -> Result<DiskPointer, StoreError> {
    let scope: String = row.get(0).map_err(|e| sql_err(&e))?;
    let pointer_id: String = row.get(1).map_err(|e| sql_err(&e))?;
    let item_id: String = row.get(2).map_err(|e| sql_err(&e))?;
    let session_id: String = row.get(3).map_err(|e| sql_err(&e))?;
    let original_tokens_i64: i64 = row.get(4).map_err(|e| sql_err(&e))?;
    let content_sha256: String = row.get(5).map_err(|e| sql_err(&e))?;
    let summary_stub: String = row.get(6).map_err(|e| sql_err(&e))?;
    let stub_tokens_i64: i64 = row.get(7).map_err(|e| sql_err(&e))?;

    Ok(DiskPointer {
        pointer_id,
        item_id: ItemId::new(item_id),
        scope: ScopeId::new(scope),
        session_id: SessionId::new(session_id),
        original_tokens: u32::try_from(original_tokens_i64).unwrap_or(0),
        content_sha256,
        summary_stub,
        stub_tokens: u32::try_from(stub_tokens_i64).unwrap_or(0),
    })
}

fn sql_err(err: &rusqlite::Error) -> StoreError {
    StoreError::Backend(err.to_string())
}

fn json_err(err: &serde_json::Error) -> StoreError {
    StoreError::Backend(format!("json serialization error: {err}"))
}
