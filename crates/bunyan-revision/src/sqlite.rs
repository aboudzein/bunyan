//! Feature-gated SQLite adapter ([`SqliteRevisionStore`]) implementing
//! [`RevisionStore`].
//!
//! Enabled via `--features sqlite` (or `--features mcp`). Keeps `rusqlite`
//! (with `bundled` SQLite compiled directly in) isolated behind Cargo features
//! so the default `bunyan-revision` core retains zero database dependencies.
//!
//! # Schema & Outbox Guarantees
//!
//! - Uses `PRAGMA journal_mode = WAL`, `PRAGMA foreign_keys = ON`, and
//!   `PRAGMA busy_timeout = 5000` for file-backed databases.
//! - Records migrations explicitly inside `schema_migrations`.
//! - Stores `claims`, `dependencies`, `dependency_claims`, `conflicts`, and
//!   outbox-ready `invalidation_events` (`PRIMARY KEY (scope, event_id)` with
//!   `INSERT OR IGNORE` idempotency).

use std::fs;
use std::path::Path;
use std::str::FromStr;

use rusqlite::{Connection, OptionalExtension, params};

use crate::claim::{
    Authority, Claim, ClaimId, ClaimStatus, ConflictId, ConflictRecord, ConflictStatus, Dependency,
    DependentId, SourceRef,
};
use crate::revise::TransitionReason;
use crate::slot::{AttributeKey, Cardinality, EntityKey, ScopeId, SlotKey, Timestamp};
use crate::store::{RevisionStore, StoreError};
use crate::tms::InvalidationEvent;

const SCHEMA_V1: &str = r"
CREATE TABLE IF NOT EXISTS schema_migrations (
    version    INTEGER PRIMARY KEY,
    applied_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS claims (
    scope                TEXT NOT NULL,
    id                   TEXT NOT NULL,
    entity               TEXT NOT NULL,
    attribute            TEXT NOT NULL,
    cardinality          TEXT NOT NULL,
    value                TEXT NOT NULL,
    valid_from           INTEGER NOT NULL,
    valid_until          INTEGER,
    asserted_valid_until INTEGER,
    recorded_at          INTEGER NOT NULL,
    superseded_at        INTEGER,
    superseded_by        TEXT,
    authority_rank       INTEGER NOT NULL,
    confidence           REAL NOT NULL,
    sources_json         TEXT NOT NULL,
    status               TEXT NOT NULL,
    note                 TEXT,
    PRIMARY KEY (scope, id)
);

CREATE INDEX IF NOT EXISTS idx_claims_slot
    ON claims (scope, entity, attribute, valid_from);

CREATE INDEX IF NOT EXISTS idx_claims_status
    ON claims (scope, status);

CREATE TABLE IF NOT EXISTS dependencies (
    scope                       TEXT NOT NULL,
    dependent_id                TEXT NOT NULL,
    kind                        TEXT NOT NULL,
    label                       TEXT NOT NULL,
    depends_on_dependents_json  TEXT NOT NULL,
    registered_at               INTEGER NOT NULL,
    PRIMARY KEY (scope, dependent_id)
);

CREATE TABLE IF NOT EXISTS dependency_claims (
    scope        TEXT NOT NULL,
    dependent_id TEXT NOT NULL,
    claim_id     TEXT NOT NULL,
    PRIMARY KEY (scope, dependent_id, claim_id),
    FOREIGN KEY (scope, dependent_id) REFERENCES dependencies (scope, dependent_id) ON DELETE CASCADE,
    FOREIGN KEY (scope, claim_id)     REFERENCES claims (scope, id)                ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS conflicts (
    scope            TEXT NOT NULL,
    id               TEXT NOT NULL,
    entity           TEXT NOT NULL,
    attribute        TEXT NOT NULL,
    cardinality      TEXT NOT NULL,
    claim_ids_json   TEXT NOT NULL,
    opened_at        INTEGER NOT NULL,
    status           TEXT NOT NULL,
    resolved_at      INTEGER,
    winning_claim_id TEXT,
    resolution_note  TEXT,
    PRIMARY KEY (scope, id)
);

CREATE INDEX IF NOT EXISTS idx_conflicts_status
    ON conflicts (scope, status, opened_at);

CREATE TABLE IF NOT EXISTS invalidation_events (
    scope                TEXT NOT NULL,
    event_id             TEXT NOT NULL,
    dependent_id         TEXT NOT NULL,
    dependent_kind       TEXT NOT NULL,
    dependent_label      TEXT NOT NULL,
    invalidated_claim_id TEXT NOT NULL,
    reason               TEXT NOT NULL,
    superseded_by        TEXT,
    occurred_at          INTEGER NOT NULL,
    propagation_depth    INTEGER NOT NULL,
    via_dependent        TEXT,
    PRIMARY KEY (scope, event_id),
    FOREIGN KEY (scope, invalidated_claim_id) REFERENCES claims (scope, id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_invalidation_events_scope
    ON invalidation_events (scope, occurred_at, event_id);
";

/// Version 2: a dependency's further support sets, as a JSON list of claim-id lists.
const SCHEMA_V2: &str = r"
ALTER TABLE dependencies ADD COLUMN alternatives_json TEXT NOT NULL DEFAULT '[]';
";

/// SQLite-backed implementation of [`RevisionStore`] featuring WAL journaling,
/// foreign keys, schema migrations, and an Outbox `invalidation_events` table.
pub struct SqliteRevisionStore {
    conn: Connection,
}

impl std::fmt::Debug for SqliteRevisionStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SqliteRevisionStore")
            .finish_non_exhaustive()
    }
}

impl SqliteRevisionStore {
    /// Opens (or creates) a persistent SQLite database at `path`, configuring WAL
    /// mode, foreign keys, and applying pending schema migrations.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Backend`] if directory creation, file opening, or
    /// schema migration fails.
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
        let conn = Connection::open(path_ref).map_err(sql_err)?;
        conn.pragma_update(None, "journal_mode", "WAL")
            .map_err(sql_err)?;
        conn.pragma_update(None, "busy_timeout", 5000)
            .map_err(sql_err)?;
        Self::init_connection(conn)
    }

    /// Opens an isolated in-memory SQLite database with foreign keys enabled and
    /// all schema migrations applied.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Backend`] if SQLite initialization fails.
    pub fn open_in_memory() -> Result<Self, StoreError> {
        let conn = Connection::open_in_memory().map_err(sql_err)?;
        Self::init_connection(conn)
    }

    fn init_connection(conn: Connection) -> Result<Self, StoreError> {
        conn.pragma_update(None, "foreign_keys", "ON")
            .map_err(sql_err)?;
        conn.execute_batch(SCHEMA_V1).map_err(sql_err)?;

        for (version, schema) in [(1_i64, None), (2, Some(SCHEMA_V2))] {
            let existing: Option<i64> = conn
                .query_row(
                    "SELECT version FROM schema_migrations WHERE version = ?1",
                    params![version],
                    |row| row.get(0),
                )
                .optional()
                .map_err(sql_err)?;
            if existing.is_none() {
                if let Some(schema) = schema {
                    conn.execute_batch(schema).map_err(sql_err)?;
                }
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at) VALUES (?1, ?2)",
                    params![version, Timestamp::now().unix_secs()],
                )
                .map_err(sql_err)?;
            }
        }

        Ok(Self { conn })
    }

    /// Executes `SELECT` to confirm schema version (`2`). Useful in readiness checks.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Backend`] if the migrations table cannot be queried.
    pub fn schema_version(&self) -> Result<i64, StoreError> {
        self.conn
            .query_row(
                "SELECT COALESCE(MAX(version), 0) FROM schema_migrations",
                [],
                |row| row.get(0),
            )
            .map_err(sql_err)
    }
}

impl RevisionStore for SqliteRevisionStore {
    fn upsert_claim(&mut self, claim: Claim) -> Result<(), StoreError> {
        let sources_json = serde_json::to_string(&claim.sources).map_err(|e| json_err(&e))?;
        self.conn
            .execute(
                "INSERT INTO claims (
                    scope, id, entity, attribute, cardinality, value,
                    valid_from, valid_until, asserted_valid_until,
                    recorded_at, superseded_at, superseded_by,
                    authority_rank, confidence, sources_json, status, note
                ) VALUES (
                    ?1, ?2, ?3, ?4, ?5, ?6,
                    ?7, ?8, ?9,
                    ?10, ?11, ?12,
                    ?13, ?14, ?15, ?16, ?17
                )
                ON CONFLICT(scope, id) DO UPDATE SET
                    entity = excluded.entity,
                    attribute = excluded.attribute,
                    cardinality = excluded.cardinality,
                    value = excluded.value,
                    valid_from = excluded.valid_from,
                    valid_until = excluded.valid_until,
                    asserted_valid_until = excluded.asserted_valid_until,
                    recorded_at = excluded.recorded_at,
                    superseded_at = excluded.superseded_at,
                    superseded_by = excluded.superseded_by,
                    authority_rank = excluded.authority_rank,
                    confidence = excluded.confidence,
                    sources_json = excluded.sources_json,
                    status = excluded.status,
                    note = excluded.note",
                params![
                    claim.slot.scope.as_str(),
                    claim.id.as_str(),
                    claim.slot.entity.as_str(),
                    claim.slot.attribute.as_str(),
                    claim.slot.cardinality.to_string(),
                    claim.value,
                    claim.valid_from.unix_secs(),
                    claim.valid_until.map(Timestamp::unix_secs),
                    claim.asserted_valid_until.map(Timestamp::unix_secs),
                    claim.recorded_at.unix_secs(),
                    claim.superseded_at.map(Timestamp::unix_secs),
                    claim.superseded_by.as_ref().map(ClaimId::as_str),
                    i64::from(claim.authority.rank()),
                    claim.confidence,
                    sources_json,
                    claim.status.to_string(),
                    claim.note,
                ],
            )
            .map_err(sql_err)?;
        Ok(())
    }

    fn get_claim(&self, scope: &ScopeId, id: &ClaimId) -> Result<Option<Claim>, StoreError> {
        self.conn
            .query_row(
                "SELECT
                    scope, id, entity, attribute, cardinality, value,
                    valid_from, valid_until, asserted_valid_until,
                    recorded_at, superseded_at, superseded_by,
                    authority_rank, confidence, sources_json, status, note
                 FROM claims
                 WHERE scope = ?1 AND id = ?2",
                params![scope.as_str(), id.as_str()],
                row_to_claim,
            )
            .optional()
            .map_err(sql_err)?
            .transpose()
    }

    fn list_claims(&self, scope: &ScopeId) -> Result<Vec<Claim>, StoreError> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT
                    scope, id, entity, attribute, cardinality, value,
                    valid_from, valid_until, asserted_valid_until,
                    recorded_at, superseded_at, superseded_by,
                    authority_rank, confidence, sources_json, status, note
                 FROM claims
                 WHERE scope = ?1
                 ORDER BY id ASC",
            )
            .map_err(sql_err)?;

        let rows = stmt
            .query_map(params![scope.as_str()], row_to_claim)
            .map_err(sql_err)?;

        let mut out = Vec::new();
        for item in rows {
            out.push(item.map_err(sql_err)??);
        }
        Ok(out)
    }

    fn list_claims_for_slot(&self, slot: &SlotKey) -> Result<Vec<Claim>, StoreError> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT
                    scope, id, entity, attribute, cardinality, value,
                    valid_from, valid_until, asserted_valid_until,
                    recorded_at, superseded_at, superseded_by,
                    authority_rank, confidence, sources_json, status, note
                 FROM claims
                 WHERE scope = ?1 AND entity = ?2 AND attribute = ?3
                 ORDER BY id ASC",
            )
            .map_err(sql_err)?;

        let rows = stmt
            .query_map(
                params![
                    slot.scope.as_str(),
                    slot.entity.as_str(),
                    slot.attribute.as_str(),
                ],
                row_to_claim,
            )
            .map_err(sql_err)?;

        let mut out = Vec::new();
        for item in rows {
            out.push(item.map_err(sql_err)??);
        }
        Ok(out)
    }

    fn upsert_dependency(&mut self, dependency: Dependency) -> Result<(), StoreError> {
        for claim_id in dependency.all_claim_ids() {
            if self.get_claim(&dependency.scope, claim_id)?.is_none() {
                return Err(StoreError::ClaimNotFound {
                    scope: dependency.scope.clone(),
                    claim_id: claim_id.clone(),
                });
            }
        }

        let upstream_json =
            serde_json::to_string(&dependency.depends_on_dependents).map_err(|e| json_err(&e))?;
        let alternatives_json =
            serde_json::to_string(&dependency.alternatives).map_err(|e| json_err(&e))?;
        let tx = self.conn.transaction().map_err(sql_err)?;
        tx.execute(
            "INSERT INTO dependencies (
                scope, dependent_id, kind, label, depends_on_dependents_json, registered_at,
                alternatives_json
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
            ON CONFLICT(scope, dependent_id) DO UPDATE SET
                kind = excluded.kind,
                label = excluded.label,
                depends_on_dependents_json = excluded.depends_on_dependents_json,
                registered_at = excluded.registered_at,
                alternatives_json = excluded.alternatives_json",
            params![
                dependency.scope.as_str(),
                dependency.dependent_id.as_str(),
                dependency.kind,
                dependency.label,
                upstream_json,
                dependency.registered_at.unix_secs(),
                alternatives_json,
            ],
        )
        .map_err(sql_err)?;

        tx.execute(
            "DELETE FROM dependency_claims WHERE scope = ?1 AND dependent_id = ?2",
            params![dependency.scope.as_str(), dependency.dependent_id.as_str()],
        )
        .map_err(sql_err)?;

        for claim_id in &dependency.depends_on {
            tx.execute(
                "INSERT OR IGNORE INTO dependency_claims (scope, dependent_id, claim_id)
                 VALUES (?1, ?2, ?3)",
                params![
                    dependency.scope.as_str(),
                    dependency.dependent_id.as_str(),
                    claim_id.as_str(),
                ],
            )
            .map_err(sql_err)?;
        }

        tx.commit().map_err(sql_err)?;
        Ok(())
    }

    fn list_dependencies(&self, scope: &ScopeId) -> Result<Vec<Dependency>, StoreError> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT scope, dependent_id, kind, label, depends_on_dependents_json, registered_at,
                        alternatives_json
                 FROM dependencies
                 WHERE scope = ?1
                 ORDER BY dependent_id ASC",
            )
            .map_err(sql_err)?;

        let dep_rows = stmt
            .query_map(params![scope.as_str()], |row| {
                let scope_s: String = row.get(0)?;
                let dep_id_s: String = row.get(1)?;
                let kind: String = row.get(2)?;
                let label: String = row.get(3)?;
                let upstream_json: String = row.get(4)?;
                let registered_at: i64 = row.get(5)?;
                let alternatives_json: String = row.get(6)?;
                Ok((
                    scope_s,
                    dep_id_s,
                    kind,
                    label,
                    upstream_json,
                    registered_at,
                    alternatives_json,
                ))
            })
            .map_err(sql_err)?;

        let mut claim_stmt = self
            .conn
            .prepare(
                "SELECT claim_id FROM dependency_claims
                 WHERE scope = ?1 AND dependent_id = ?2
                 ORDER BY claim_id ASC",
            )
            .map_err(sql_err)?;

        let mut out = Vec::new();
        for row_res in dep_rows {
            let (scope_s, dep_id_s, kind, label, upstream_json, registered_at, alternatives_json) =
                row_res.map_err(sql_err)?;
            let depends_on_dependents: Vec<DependentId> =
                serde_json::from_str(&upstream_json).map_err(|e| json_err(&e))?;
            let alternatives: Vec<Vec<ClaimId>> =
                serde_json::from_str(&alternatives_json).map_err(|e| json_err(&e))?;

            let claim_rows = claim_stmt
                .query_map(params![&scope_s, &dep_id_s], |r| {
                    let cid: String = r.get(0)?;
                    Ok(ClaimId::new(cid))
                })
                .map_err(sql_err)?;

            let mut depends_on = Vec::new();
            for c_res in claim_rows {
                depends_on.push(c_res.map_err(sql_err)?);
            }

            out.push(Dependency {
                scope: ScopeId::new(scope_s),
                dependent_id: DependentId::new(dep_id_s),
                kind,
                label,
                depends_on,
                alternatives,
                depends_on_dependents,
                registered_at: Timestamp::from_unix_secs(registered_at),
            });
        }
        Ok(out)
    }

    fn upsert_conflict(&mut self, conflict: ConflictRecord) -> Result<(), StoreError> {
        let claim_ids_json =
            serde_json::to_string(&conflict.claim_ids).map_err(|e| json_err(&e))?;
        self.conn
            .execute(
                "INSERT INTO conflicts (
                    scope, id, entity, attribute, cardinality,
                    claim_ids_json, opened_at, status,
                    resolved_at, winning_claim_id, resolution_note
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
                ON CONFLICT(scope, id) DO UPDATE SET
                    entity = excluded.entity,
                    attribute = excluded.attribute,
                    cardinality = excluded.cardinality,
                    claim_ids_json = excluded.claim_ids_json,
                    opened_at = excluded.opened_at,
                    status = excluded.status,
                    resolved_at = excluded.resolved_at,
                    winning_claim_id = excluded.winning_claim_id,
                    resolution_note = excluded.resolution_note",
                params![
                    conflict.scope.as_str(),
                    conflict.id.as_str(),
                    conflict.slot.entity.as_str(),
                    conflict.slot.attribute.as_str(),
                    conflict.slot.cardinality.to_string(),
                    claim_ids_json,
                    conflict.opened_at.unix_secs(),
                    conflict.status.to_string(),
                    conflict.resolved_at.map(Timestamp::unix_secs),
                    conflict.winning_claim_id.as_ref().map(ClaimId::as_str),
                    conflict.resolution_note,
                ],
            )
            .map_err(sql_err)?;
        Ok(())
    }

    fn get_conflict(
        &self,
        scope: &ScopeId,
        id: &ConflictId,
    ) -> Result<Option<ConflictRecord>, StoreError> {
        self.conn
            .query_row(
                "SELECT
                    scope, id, entity, attribute, cardinality,
                    claim_ids_json, opened_at, status,
                    resolved_at, winning_claim_id, resolution_note
                 FROM conflicts
                 WHERE scope = ?1 AND id = ?2",
                params![scope.as_str(), id.as_str()],
                row_to_conflict,
            )
            .optional()
            .map_err(sql_err)?
            .transpose()
    }

    fn list_conflicts(&self, scope: &ScopeId) -> Result<Vec<ConflictRecord>, StoreError> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT
                    scope, id, entity, attribute, cardinality,
                    claim_ids_json, opened_at, status,
                    resolved_at, winning_claim_id, resolution_note
                 FROM conflicts
                 WHERE scope = ?1
                 ORDER BY id ASC",
            )
            .map_err(sql_err)?;

        let rows = stmt
            .query_map(params![scope.as_str()], row_to_conflict)
            .map_err(sql_err)?;

        let mut out = Vec::new();
        for item in rows {
            out.push(item.map_err(sql_err)??);
        }
        Ok(out)
    }

    fn append_invalidation_events(
        &mut self,
        events: &[InvalidationEvent],
    ) -> Result<usize, StoreError> {
        let tx = self.conn.transaction().map_err(sql_err)?;
        let mut inserted = 0usize;
        for ev in events {
            let depth_i64 = i64::try_from(ev.propagation_depth)
                .map_err(|_| StoreError::Backend("propagation_depth overflow".to_owned()))?;
            let changed = tx
                .execute(
                    "INSERT OR IGNORE INTO invalidation_events (
                        scope, event_id, dependent_id, dependent_kind, dependent_label,
                        invalidated_claim_id, reason, superseded_by,
                        occurred_at, propagation_depth, via_dependent
                    ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
                    params![
                        ev.scope.as_str(),
                        ev.event_id,
                        ev.dependent_id.as_str(),
                        ev.dependent_kind,
                        ev.dependent_label,
                        ev.invalidated_claim_id.as_str(),
                        ev.reason.to_string(),
                        ev.superseded_by.as_ref().map(ClaimId::as_str),
                        ev.occurred_at.unix_secs(),
                        depth_i64,
                        ev.via_dependent.as_ref().map(DependentId::as_str),
                    ],
                )
                .map_err(sql_err)?;
            inserted += changed;
        }
        tx.commit().map_err(sql_err)?;
        Ok(inserted)
    }

    fn list_invalidation_events(
        &self,
        scope: &ScopeId,
    ) -> Result<Vec<InvalidationEvent>, StoreError> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT
                    scope, event_id, dependent_id, dependent_kind, dependent_label,
                    invalidated_claim_id, reason, superseded_by,
                    occurred_at, propagation_depth, via_dependent
                 FROM invalidation_events
                 WHERE scope = ?1
                 ORDER BY occurred_at ASC, propagation_depth ASC, dependent_id ASC, invalidated_claim_id ASC, event_id ASC",
            )
            .map_err(sql_err)?;

        let rows = stmt
            .query_map(params![scope.as_str()], row_to_event)
            .map_err(sql_err)?;

        let mut out = Vec::new();
        for item in rows {
            out.push(item.map_err(sql_err)??);
        }
        Ok(out)
    }
}

fn row_to_claim(row: &rusqlite::Row<'_>) -> rusqlite::Result<Result<Claim, StoreError>> {
    let scope_s: String = row.get(0)?;
    let id_s: String = row.get(1)?;
    let entity_s: String = row.get(2)?;
    let attr_s: String = row.get(3)?;
    let card_s: String = row.get(4)?;
    let value: String = row.get(5)?;
    let valid_from: i64 = row.get(6)?;
    let valid_until: Option<i64> = row.get(7)?;
    let asserted_valid_until: Option<i64> = row.get(8)?;
    let recorded_at: i64 = row.get(9)?;
    let superseded_at: Option<i64> = row.get(10)?;
    let superseded_by: Option<String> = row.get(11)?;
    let authority_rank: i64 = row.get(12)?;
    let confidence: f64 = row.get(13)?;
    let sources_json: String = row.get(14)?;
    let status_s: String = row.get(15)?;
    let note: Option<String> = row.get(16)?;

    Ok((|| {
        let cardinality =
            Cardinality::from_str(&card_s).map_err(|e| StoreError::Backend(e.to_string()))?;
        let rank_u8 = u8::try_from(authority_rank)
            .map_err(|_| StoreError::Backend(format!("invalid authority rank {authority_rank}")))?;
        let authority = Authority::from_rank(rank_u8).ok_or_else(|| {
            StoreError::Backend(format!("unknown authority rank {authority_rank}"))
        })?;
        let status =
            ClaimStatus::from_str(&status_s).map_err(|e| StoreError::Backend(e.to_string()))?;
        let sources: Vec<SourceRef> =
            serde_json::from_str(&sources_json).map_err(|e| json_err(&e))?;

        Ok(Claim {
            id: ClaimId::new(id_s),
            slot: SlotKey {
                scope: ScopeId::new(scope_s),
                entity: EntityKey::new(entity_s),
                attribute: AttributeKey::new(attr_s),
                cardinality,
            },
            value,
            valid_from: Timestamp::from_unix_secs(valid_from),
            valid_until: valid_until.map(Timestamp::from_unix_secs),
            asserted_valid_until: asserted_valid_until.map(Timestamp::from_unix_secs),
            recorded_at: Timestamp::from_unix_secs(recorded_at),
            superseded_at: superseded_at.map(Timestamp::from_unix_secs),
            superseded_by: superseded_by.map(ClaimId::new),
            authority,
            confidence,
            sources,
            status,
            note,
        })
    })())
}

fn row_to_conflict(
    row: &rusqlite::Row<'_>,
) -> rusqlite::Result<Result<ConflictRecord, StoreError>> {
    let scope_s: String = row.get(0)?;
    let id_s: String = row.get(1)?;
    let entity_s: String = row.get(2)?;
    let attr_s: String = row.get(3)?;
    let card_s: String = row.get(4)?;
    let claim_ids_json: String = row.get(5)?;
    let opened_at: i64 = row.get(6)?;
    let status_s: String = row.get(7)?;
    let resolved_at: Option<i64> = row.get(8)?;
    let winning_claim_id: Option<String> = row.get(9)?;
    let resolution_note: Option<String> = row.get(10)?;

    Ok((|| {
        let cardinality =
            Cardinality::from_str(&card_s).map_err(|e| StoreError::Backend(e.to_string()))?;
        let claim_ids: Vec<ClaimId> =
            serde_json::from_str(&claim_ids_json).map_err(|e| json_err(&e))?;
        let status =
            ConflictStatus::from_str(&status_s).map_err(|e| StoreError::Backend(e.to_string()))?;
        Ok(ConflictRecord {
            id: ConflictId::new(id_s),
            scope: ScopeId::new(scope_s.clone()),
            slot: SlotKey {
                scope: ScopeId::new(scope_s),
                entity: EntityKey::new(entity_s),
                attribute: AttributeKey::new(attr_s),
                cardinality,
            },
            claim_ids,
            opened_at: Timestamp::from_unix_secs(opened_at),
            status,
            resolved_at: resolved_at.map(Timestamp::from_unix_secs),
            winning_claim_id: winning_claim_id.map(ClaimId::new),
            resolution_note,
        })
    })())
}

fn row_to_event(
    row: &rusqlite::Row<'_>,
) -> rusqlite::Result<Result<InvalidationEvent, StoreError>> {
    let scope_s: String = row.get(0)?;
    let event_id: String = row.get(1)?;
    let dependent_id_s: String = row.get(2)?;
    let dependent_kind: String = row.get(3)?;
    let dependent_label: String = row.get(4)?;
    let invalidated_claim_id_s: String = row.get(5)?;
    let reason_s: String = row.get(6)?;
    let superseded_by: Option<String> = row.get(7)?;
    let occurred_at: i64 = row.get(8)?;
    let propagation_depth: i64 = row.get(9)?;
    let via_dependent: Option<String> = row.get(10)?;

    Ok((|| {
        let reason = TransitionReason::from_str(&reason_s)
            .map_err(|e| StoreError::Backend(e.to_string()))?;
        let depth = usize::try_from(propagation_depth)
            .map_err(|_| StoreError::Backend("negative propagation_depth".to_owned()))?;
        Ok(InvalidationEvent {
            event_id,
            scope: ScopeId::new(scope_s),
            dependent_id: DependentId::new(dependent_id_s),
            dependent_kind,
            dependent_label,
            invalidated_claim_id: ClaimId::new(invalidated_claim_id_s),
            reason,
            superseded_by: superseded_by.map(ClaimId::new),
            occurred_at: Timestamp::from_unix_secs(occurred_at),
            propagation_depth: depth,
            via_dependent: via_dependent.map(DependentId::new),
        })
    })())
}

#[expect(clippy::needless_pass_by_value)]
fn sql_err(err: rusqlite::Error) -> StoreError {
    StoreError::Backend(err.to_string())
}

fn json_err(err: &serde_json::Error) -> StoreError {
    StoreError::Backend(format!("json serialization error: {err}"))
}
