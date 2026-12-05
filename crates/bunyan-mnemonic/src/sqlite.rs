//! Feature-gated SQLite storage adapter ([`SqliteStore`]) implementing [`MnemonicStore`].
//!
//! Enabled via the `sqlite` Cargo feature (which bundles SQLite via
//! `rusqlite`'s `bundled` feature, requiring zero system `libsqlite3` install).
//!
//! # Design Notes
//!
//! - **Multi-tenant isolation at the schema boundary:** Every table keys rows
//!   by `(scope, ...)` and enforces composite foreign keys
//!   `FOREIGN KEY (scope, id) REFERENCES concepts(scope, id) ON DELETE CASCADE`.
//!   A link whose target exists only in another scope is rejected both by explicit
//!   endpoint lookup (`StoreError::ConceptNotFound`, matching `InMemoryStore`) and
//!   by SQLite foreign-key constraints.
//! - **Safe upserts without cascade wipe:** `upsert_concept`, `add_link`, and
//!   `put_state` use `INSERT ... ON CONFLICT(...) DO UPDATE SET ...` rather
//!   than `INSERT OR REPLACE`, which in SQLite deletes and re-inserts the row
//!   and would otherwise trigger `ON DELETE CASCADE` on links, states, and logs.
//! - **WAL & lightweight migrations:** Opening a database enables
//!   `foreign_keys = ON`, `busy_timeout = 5000`, and `journal_mode = WAL`, then
//!   applies idempotent migrations tracked in `schema_migrations`.

use std::fs;
use std::path::Path;

use rusqlite::{Connection, OptionalExtension, Row, params};

use crate::concept::{
    Concept, ConceptId, ConceptLink, LinkKind, ReviewRecord, ScopeId, SourceRef, Timestamp,
};
use crate::fsrs::{MemoryState, Rating};
use crate::queue::ConceptState;
use crate::store::{MnemonicStore, StoreError};

const MIGRATION_V1_SQL: &str = r"
CREATE TABLE IF NOT EXISTS concepts (
    scope TEXT NOT NULL,
    id TEXT NOT NULL,
    title TEXT NOT NULL,
    intuition TEXT NOT NULL,
    formal_anchor TEXT,
    where_it_breaks TEXT,
    topics_json TEXT NOT NULL,
    sources_json TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    PRIMARY KEY (scope, id)
);

CREATE TABLE IF NOT EXISTS concept_links (
    scope TEXT NOT NULL,
    from_id TEXT NOT NULL,
    to_id TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('requires', 'solves', 'contrasts_with', 'part_of', 'extends')),
    rationale TEXT,
    created_at INTEGER NOT NULL,
    PRIMARY KEY (scope, from_id, to_id, kind),
    CHECK (from_id <> to_id),
    FOREIGN KEY (scope, from_id) REFERENCES concepts(scope, id) ON DELETE CASCADE,
    FOREIGN KEY (scope, to_id) REFERENCES concepts(scope, id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_concept_links_scope_from
    ON concept_links (scope, from_id);
CREATE INDEX IF NOT EXISTS idx_concept_links_scope_to
    ON concept_links (scope, to_id);

CREATE TABLE IF NOT EXISTS concept_states (
    scope TEXT NOT NULL,
    concept_id TEXT NOT NULL,
    difficulty REAL,
    stability REAL,
    last_reviewed_at INTEGER,
    next_due_at INTEGER,
    review_count INTEGER NOT NULL DEFAULT 0,
    lapse_count INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (scope, concept_id),
    CHECK ((difficulty IS NULL) = (stability IS NULL)),
    FOREIGN KEY (scope, concept_id) REFERENCES concepts(scope, id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_concept_states_scope_due
    ON concept_states (scope, next_due_at);

CREATE TABLE IF NOT EXISTS review_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scope TEXT NOT NULL,
    concept_id TEXT NOT NULL,
    reviewed_at INTEGER NOT NULL,
    rating INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 4),
    elapsed_days REAL NOT NULL,
    retrievability_before REAL NOT NULL,
    difficulty_before REAL,
    stability_before REAL,
    difficulty_after REAL NOT NULL,
    stability_after REAL NOT NULL,
    scheduled_interval_days REAL NOT NULL,
    prompt_used TEXT,
    response_summary TEXT,
    CHECK ((difficulty_before IS NULL) = (stability_before IS NULL)),
    FOREIGN KEY (scope, concept_id) REFERENCES concepts(scope, id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_review_records_scope_concept
    ON review_records (scope, concept_id, id);
";

const MIGRATIONS: &[(i64, &str, &str)] = &[(1, "initial_mnemonic_schema", MIGRATION_V1_SQL)];

/// SQLite-backed implementation of [`MnemonicStore`].
#[derive(Debug)]
pub struct SqliteStore {
    conn: Connection,
}

impl SqliteStore {
    /// Opens or creates a SQLite database at `path`, creating parent directories
    /// if necessary, configuring WAL mode and foreign keys, and applying pending
    /// schema migrations.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Backend`] if parent directory creation, opening the
    /// SQLite file, pragma configuration, or schema migration fails.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, StoreError> {
        let path_ref = path.as_ref();
        if let Some(parent) = path_ref.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|err| {
                StoreError::Backend(format!(
                    "failed to create directory '{}': {err}",
                    parent.display()
                ))
            })?;
        }

        let conn = Connection::open(path_ref).db_err()?;
        Self::init(conn)
    }

    /// Opens an isolated in-memory SQLite database with the full schema applied.
    ///
    /// Useful for fast parity tests and ephemeral sandboxes.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Backend`] if SQLite initialization or migration fails.
    pub fn open_in_memory() -> Result<Self, StoreError> {
        let conn = Connection::open_in_memory().db_err()?;
        Self::init(conn)
    }

    /// Returns the highest applied migration version recorded in `schema_migrations`.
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
            .db_err()
    }

    /// Returns the active SQLite `journal_mode` pragma in lowercase (for example,
    /// `"wal"` for file-backed stores or `"memory"` for in-memory stores).
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Backend`] if querying the pragma fails.
    pub fn journal_mode(&self) -> Result<String, StoreError> {
        let mode: String = self
            .conn
            .pragma_query_value(None, "journal_mode", |row| row.get(0))
            .db_err()?;
        Ok(mode.to_ascii_lowercase())
    }

    /// Returns `true` when SQLite foreign-key enforcement is enabled on this connection.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Backend`] if querying the pragma fails.
    pub fn foreign_keys_enabled(&self) -> Result<bool, StoreError> {
        let enabled: i64 = self
            .conn
            .pragma_query_value(None, "foreign_keys", |row| row.get(0))
            .db_err()?;
        Ok(enabled != 0)
    }

    fn init(mut conn: Connection) -> Result<Self, StoreError> {
        configure_connection(&conn)?;
        apply_migrations(&mut conn)?;
        Ok(Self { conn })
    }

    fn concept_exists(&self, scope: &ScopeId, id: &ConceptId) -> Result<bool, StoreError> {
        let found: Option<i64> = self
            .conn
            .query_row(
                "SELECT 1 FROM concepts WHERE scope = ?1 AND id = ?2",
                params![scope.as_str(), id.as_str()],
                |row| row.get(0),
            )
            .optional()
            .db_err()?;
        Ok(found.is_some())
    }

    fn require_concept(&self, scope: &ScopeId, id: &ConceptId) -> Result<(), StoreError> {
        if self.concept_exists(scope, id)? {
            Ok(())
        } else {
            Err(StoreError::ConceptNotFound {
                scope: scope.clone(),
                concept_id: id.clone(),
            })
        }
    }
}

impl MnemonicStore for SqliteStore {
    fn upsert_concept(&mut self, concept: Concept) -> Result<(), StoreError> {
        let topics_json = serde_json::to_string(&concept.topics).json_err()?;
        let sources_json = serde_json::to_string(&concept.sources).json_err()?;

        self.conn
            .execute(
                "INSERT INTO concepts (
                    scope, id, title, intuition, formal_anchor, where_it_breaks,
                    topics_json, sources_json, created_at, updated_at
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
                 ON CONFLICT(scope, id) DO UPDATE SET
                    title = excluded.title,
                    intuition = excluded.intuition,
                    formal_anchor = excluded.formal_anchor,
                    where_it_breaks = excluded.where_it_breaks,
                    topics_json = excluded.topics_json,
                    sources_json = excluded.sources_json,
                    created_at = excluded.created_at,
                    updated_at = excluded.updated_at",
                params![
                    concept.scope.as_str(),
                    concept.id.as_str(),
                    concept.title,
                    concept.intuition,
                    concept.formal_anchor,
                    concept.where_it_breaks,
                    topics_json,
                    sources_json,
                    concept.created_at.unix_secs(),
                    concept.updated_at.unix_secs(),
                ],
            )
            .db_err()?;
        Ok(())
    }

    fn get_concept(&self, scope: &ScopeId, id: &ConceptId) -> Result<Option<Concept>, StoreError> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT scope, id, title, intuition, formal_anchor, where_it_breaks,
                        topics_json, sources_json, created_at, updated_at
                 FROM concepts
                 WHERE scope = ?1 AND id = ?2",
            )
            .db_err()?;

        let mut rows = stmt.query(params![scope.as_str(), id.as_str()]).db_err()?;
        match rows.next().db_err()? {
            Some(row) => Ok(Some(decode_concept_row(row)?)),
            None => Ok(None),
        }
    }

    fn list_concepts(&self, scope: &ScopeId) -> Result<Vec<Concept>, StoreError> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT scope, id, title, intuition, formal_anchor, where_it_breaks,
                        topics_json, sources_json, created_at, updated_at
                 FROM concepts
                 WHERE scope = ?1
                 ORDER BY id ASC",
            )
            .db_err()?;

        let mut rows = stmt.query(params![scope.as_str()]).db_err()?;
        let mut out = Vec::new();
        while let Some(row) = rows.next().db_err()? {
            out.push(decode_concept_row(row)?);
        }
        Ok(out)
    }

    fn add_link(&mut self, link: ConceptLink) -> Result<(), StoreError> {
        self.require_concept(&link.scope, &link.from)?;
        self.require_concept(&link.scope, &link.to)?;

        self.conn
            .execute(
                "INSERT INTO concept_links (scope, from_id, to_id, kind, rationale, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)
                 ON CONFLICT(scope, from_id, to_id, kind) DO UPDATE SET
                    rationale = excluded.rationale,
                    created_at = excluded.created_at",
                params![
                    link.scope.as_str(),
                    link.from.as_str(),
                    link.to.as_str(),
                    link_kind_to_str(link.kind),
                    link.rationale,
                    link.created_at.unix_secs(),
                ],
            )
            .db_err()?;
        Ok(())
    }

    fn list_links(&self, scope: &ScopeId) -> Result<Vec<ConceptLink>, StoreError> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT scope, from_id, to_id, kind, rationale, created_at
                 FROM concept_links
                 WHERE scope = ?1
                 ORDER BY rowid ASC",
            )
            .db_err()?;

        let mut rows = stmt.query(params![scope.as_str()]).db_err()?;
        let mut out = Vec::new();
        while let Some(row) = rows.next().db_err()? {
            out.push(decode_link_row(row)?);
        }
        Ok(out)
    }

    fn get_state(
        &self,
        scope: &ScopeId,
        id: &ConceptId,
    ) -> Result<Option<ConceptState>, StoreError> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT scope, concept_id, difficulty, stability,
                        last_reviewed_at, next_due_at, review_count, lapse_count
                 FROM concept_states
                 WHERE scope = ?1 AND concept_id = ?2",
            )
            .db_err()?;

        let mut rows = stmt.query(params![scope.as_str(), id.as_str()]).db_err()?;
        match rows.next().db_err()? {
            Some(row) => Ok(Some(decode_state_row(row)?)),
            None => Ok(None),
        }
    }

    fn put_state(&mut self, state: ConceptState) -> Result<(), StoreError> {
        self.require_concept(&state.scope, &state.concept_id)?;

        let (difficulty, stability) = match state.memory {
            Some(mem) => (Some(mem.difficulty), Some(mem.stability)),
            None => (None, None),
        };
        let last_reviewed_at = state.last_reviewed_at.map(Timestamp::unix_secs);
        let next_due_at = state.next_due_at.map(Timestamp::unix_secs);

        self.conn
            .execute(
                "INSERT INTO concept_states (
                    scope, concept_id, difficulty, stability,
                    last_reviewed_at, next_due_at, review_count, lapse_count
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
                 ON CONFLICT(scope, concept_id) DO UPDATE SET
                    difficulty = excluded.difficulty,
                    stability = excluded.stability,
                    last_reviewed_at = excluded.last_reviewed_at,
                    next_due_at = excluded.next_due_at,
                    review_count = excluded.review_count,
                    lapse_count = excluded.lapse_count",
                params![
                    state.scope.as_str(),
                    state.concept_id.as_str(),
                    difficulty,
                    stability,
                    last_reviewed_at,
                    next_due_at,
                    i64::from(state.review_count),
                    i64::from(state.lapse_count),
                ],
            )
            .db_err()?;
        Ok(())
    }

    fn list_states(&self, scope: &ScopeId) -> Result<Vec<ConceptState>, StoreError> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT scope, concept_id, difficulty, stability,
                        last_reviewed_at, next_due_at, review_count, lapse_count
                 FROM concept_states
                 WHERE scope = ?1
                 ORDER BY concept_id ASC",
            )
            .db_err()?;

        let mut rows = stmt.query(params![scope.as_str()]).db_err()?;
        let mut out = Vec::new();
        while let Some(row) = rows.next().db_err()? {
            out.push(decode_state_row(row)?);
        }
        Ok(out)
    }

    fn append_review(&mut self, record: ReviewRecord) -> Result<(), StoreError> {
        self.require_concept(&record.scope, &record.concept_id)?;

        let (difficulty_before, stability_before) = match record.state_before {
            Some(mem) => (Some(mem.difficulty), Some(mem.stability)),
            None => (None, None),
        };

        self.conn
            .execute(
                "INSERT INTO review_records (
                    scope, concept_id, reviewed_at, rating, elapsed_days,
                    retrievability_before, difficulty_before, stability_before,
                    difficulty_after, stability_after, scheduled_interval_days,
                    prompt_used, response_summary
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
                params![
                    record.scope.as_str(),
                    record.concept_id.as_str(),
                    record.reviewed_at.unix_secs(),
                    i64::from(record.rating.as_u8()),
                    record.elapsed_days,
                    record.retrievability_before,
                    difficulty_before,
                    stability_before,
                    record.state_after.difficulty,
                    record.state_after.stability,
                    record.scheduled_interval_days,
                    record.prompt_used,
                    record.response_summary,
                ],
            )
            .db_err()?;
        Ok(())
    }

    fn list_reviews(
        &self,
        scope: &ScopeId,
        concept_id: &ConceptId,
    ) -> Result<Vec<ReviewRecord>, StoreError> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT scope, concept_id, reviewed_at, rating, elapsed_days,
                        retrievability_before, difficulty_before, stability_before,
                        difficulty_after, stability_after, scheduled_interval_days,
                        prompt_used, response_summary
                 FROM review_records
                 WHERE scope = ?1 AND concept_id = ?2
                 ORDER BY id ASC",
            )
            .db_err()?;

        let mut rows = stmt
            .query(params![scope.as_str(), concept_id.as_str()])
            .db_err()?;
        let mut out = Vec::new();
        while let Some(row) = rows.next().db_err()? {
            out.push(decode_review_row(row)?);
        }
        Ok(out)
    }
}

fn configure_connection(conn: &Connection) -> Result<(), StoreError> {
    conn.execute_batch(
        "PRAGMA foreign_keys = ON;
         PRAGMA busy_timeout = 5000;
         PRAGMA journal_mode = WAL;
         PRAGMA synchronous = NORMAL;",
    )
    .db_err()
}

fn apply_migrations(conn: &mut Connection) -> Result<(), StoreError> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            applied_at INTEGER NOT NULL
        );",
    )
    .db_err()?;

    let current_version: i64 = conn
        .query_row(
            "SELECT COALESCE(MAX(version), 0) FROM schema_migrations",
            [],
            |row| row.get(0),
        )
        .db_err()?;

    for &(version, name, sql) in MIGRATIONS {
        if version <= current_version {
            continue;
        }
        let tx = conn.transaction().db_err()?;
        tx.execute_batch(sql).db_err()?;
        tx.execute(
            "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?1, ?2, ?3)",
            params![version, name, Timestamp::now().unix_secs()],
        )
        .db_err()?;
        tx.commit().db_err()?;
    }

    Ok(())
}

fn decode_concept_row(row: &Row<'_>) -> Result<Concept, StoreError> {
    let scope: String = row.get(0).db_err()?;
    let id: String = row.get(1).db_err()?;
    let title: String = row.get(2).db_err()?;
    let intuition: String = row.get(3).db_err()?;
    let formal_anchor: Option<String> = row.get(4).db_err()?;
    let where_it_breaks: Option<String> = row.get(5).db_err()?;
    let topics_json: String = row.get(6).db_err()?;
    let sources_json: String = row.get(7).db_err()?;
    let created_at: i64 = row.get(8).db_err()?;
    let updated_at: i64 = row.get(9).db_err()?;

    let topics: Vec<String> = serde_json::from_str(&topics_json).json_err()?;
    let sources: Vec<SourceRef> = serde_json::from_str(&sources_json).json_err()?;

    Ok(Concept {
        id: ConceptId::new(id),
        scope: ScopeId::new(scope),
        title,
        intuition,
        formal_anchor,
        where_it_breaks,
        topics,
        sources,
        created_at: Timestamp::from_unix_secs(created_at),
        updated_at: Timestamp::from_unix_secs(updated_at),
    })
}

fn decode_link_row(row: &Row<'_>) -> Result<ConceptLink, StoreError> {
    let scope: String = row.get(0).db_err()?;
    let from: String = row.get(1).db_err()?;
    let to: String = row.get(2).db_err()?;
    let kind_raw: String = row.get(3).db_err()?;
    let rationale: Option<String> = row.get(4).db_err()?;
    let created_at: i64 = row.get(5).db_err()?;

    Ok(ConceptLink {
        scope: ScopeId::new(scope),
        from: ConceptId::new(from),
        to: ConceptId::new(to),
        kind: link_kind_from_str(&kind_raw)?,
        rationale,
        created_at: Timestamp::from_unix_secs(created_at),
    })
}

fn decode_state_row(row: &Row<'_>) -> Result<ConceptState, StoreError> {
    let scope: String = row.get(0).db_err()?;
    let concept_id: String = row.get(1).db_err()?;
    let difficulty: Option<f64> = row.get(2).db_err()?;
    let stability: Option<f64> = row.get(3).db_err()?;
    let last_reviewed_at: Option<i64> = row.get(4).db_err()?;
    let next_due_at: Option<i64> = row.get(5).db_err()?;
    let review_count: i64 = row.get(6).db_err()?;
    let lapse_count: i64 = row.get(7).db_err()?;

    let memory = decode_optional_memory(difficulty, stability)?;

    Ok(ConceptState {
        concept_id: ConceptId::new(concept_id),
        scope: ScopeId::new(scope),
        memory,
        last_reviewed_at: last_reviewed_at.map(Timestamp::from_unix_secs),
        next_due_at: next_due_at.map(Timestamp::from_unix_secs),
        review_count: u32::try_from(review_count)
            .map_err(|err| StoreError::Backend(format!("invalid review_count: {err}")))?,
        lapse_count: u32::try_from(lapse_count)
            .map_err(|err| StoreError::Backend(format!("invalid lapse_count: {err}")))?,
    })
}

fn decode_review_row(row: &Row<'_>) -> Result<ReviewRecord, StoreError> {
    let scope: String = row.get(0).db_err()?;
    let concept_id: String = row.get(1).db_err()?;
    let reviewed_at: i64 = row.get(2).db_err()?;
    let rating_raw: i64 = row.get(3).db_err()?;
    let elapsed_days: f64 = row.get(4).db_err()?;
    let retrievability_before: f64 = row.get(5).db_err()?;
    let difficulty_before: Option<f64> = row.get(6).db_err()?;
    let stability_before: Option<f64> = row.get(7).db_err()?;
    let difficulty_after: f64 = row.get(8).db_err()?;
    let stability_after: f64 = row.get(9).db_err()?;
    let scheduled_interval_days: f64 = row.get(10).db_err()?;
    let prompt_used: Option<String> = row.get(11).db_err()?;
    let response_summary: Option<String> = row.get(12).db_err()?;

    Ok(ReviewRecord {
        concept_id: ConceptId::new(concept_id),
        scope: ScopeId::new(scope),
        reviewed_at: Timestamp::from_unix_secs(reviewed_at),
        rating: rating_from_i64(rating_raw)?,
        elapsed_days,
        retrievability_before,
        state_before: decode_optional_memory(difficulty_before, stability_before)?,
        state_after: MemoryState {
            difficulty: difficulty_after,
            stability: stability_after,
        },
        scheduled_interval_days,
        prompt_used,
        response_summary,
    })
}

fn decode_optional_memory(
    difficulty: Option<f64>,
    stability: Option<f64>,
) -> Result<Option<MemoryState>, StoreError> {
    match (difficulty, stability) {
        (Some(d), Some(s)) => Ok(Some(MemoryState {
            difficulty: d,
            stability: s,
        })),
        (None, None) => Ok(None),
        _ => Err(StoreError::Backend(
            "corrupted memory state: difficulty and stability must both be NULL or non-NULL"
                .to_owned(),
        )),
    }
}

fn link_kind_to_str(kind: LinkKind) -> &'static str {
    match kind {
        LinkKind::Requires => "requires",
        LinkKind::Solves => "solves",
        LinkKind::ContrastsWith => "contrasts_with",
        LinkKind::PartOf => "part_of",
        LinkKind::Extends => "extends",
    }
}

fn link_kind_from_str(raw: &str) -> Result<LinkKind, StoreError> {
    match raw {
        "requires" => Ok(LinkKind::Requires),
        "solves" => Ok(LinkKind::Solves),
        "contrasts_with" => Ok(LinkKind::ContrastsWith),
        "part_of" => Ok(LinkKind::PartOf),
        "extends" => Ok(LinkKind::Extends),
        other => Err(StoreError::Backend(format!("unknown link kind '{other}'"))),
    }
}

fn rating_from_i64(raw: i64) -> Result<Rating, StoreError> {
    match raw {
        1 => Ok(Rating::Again),
        2 => Ok(Rating::Hard),
        3 => Ok(Rating::Good),
        4 => Ok(Rating::Easy),
        other => Err(StoreError::Backend(format!("unknown rating '{other}'"))),
    }
}

trait SqliteResultExt<T> {
    fn db_err(self) -> Result<T, StoreError>;
}

impl<T> SqliteResultExt<T> for Result<T, rusqlite::Error> {
    fn db_err(self) -> Result<T, StoreError> {
        self.map_err(|err| StoreError::Backend(err.to_string()))
    }
}

trait JsonResultExt<T> {
    fn json_err(self) -> Result<T, StoreError>;
}

impl<T> JsonResultExt<T> for Result<T, serde_json::Error> {
    fn json_err(self) -> Result<T, StoreError> {
        self.map_err(|err| StoreError::Backend(format!("JSON codec error: {err}")))
    }
}
