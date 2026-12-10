//! SQLite persistence adapter ([`SqliteWakeStore`]) behind Cargo feature `sqlite`.
//!
//! Uses bundled SQLite (`rusqlite` with `bundled`), WAL journaling, foreign key
//! enforcement, transactional `schema_migrations`, and strict `(scope, ...)`
//! multi-tenant primary keys across signals, buckets, leases, and online
//! `NO_REPLY` calibration statistics.

use std::fs;
use std::path::Path;
use std::str::FromStr;

use rusqlite::{Connection, OptionalExtension, Transaction, params};

use crate::bucket::PendingBucket;
use crate::calibrate::SourceStats;
use crate::lease::{IdempotencyKey, LeaseId, LeaseStatus, WakeLease, WakeOutcome};
use crate::signal::{
    ChannelKind, KnownContext, ScopeId, Signal, SignalId, SourceKey, TargetId, Timestamp,
};
use crate::store::{StoreError, WakeStore};

const SCHEMA_V1: &str = r"
CREATE TABLE IF NOT EXISTS schema_migrations (
    version    INTEGER PRIMARY KEY,
    applied_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS scope_sequences (
    scope    TEXT PRIMARY KEY,
    next_seq INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS signals (
    scope        TEXT NOT NULL,
    id           TEXT NOT NULL,
    target       TEXT NOT NULL,
    source       TEXT NOT NULL,
    channel      TEXT NOT NULL,
    received_at  INTEGER NOT NULL,
    summary      TEXT NOT NULL,
    context_json TEXT NOT NULL,
    PRIMARY KEY (scope, id)
);

CREATE INDEX IF NOT EXISTS idx_signals_scope_target
    ON signals (scope, target, received_at);

CREATE TABLE IF NOT EXISTS pending_buckets (
    scope           TEXT NOT NULL,
    target          TEXT NOT NULL,
    potential       REAL NOT NULL,
    last_updated_at INTEGER NOT NULL,
    opened_at       INTEGER NOT NULL,
    max_wait_at     INTEGER NOT NULL,
    leak_tau_secs   REAL NOT NULL,
    signal_ids_json TEXT NOT NULL,
    source_keys_json TEXT NOT NULL,
    peak_stakes     REAL NOT NULL,
    is_deferred     INTEGER NOT NULL,
    PRIMARY KEY (scope, target)
);

CREATE INDEX IF NOT EXISTS idx_buckets_due
    ON pending_buckets (scope, max_wait_at);

CREATE TABLE IF NOT EXISTS leases (
    scope            TEXT NOT NULL,
    lease_id         TEXT NOT NULL,
    idempotency_key  TEXT NOT NULL,
    target           TEXT NOT NULL,
    source_keys_json TEXT NOT NULL,
    created_at       INTEGER NOT NULL,
    claimed_at       INTEGER,
    expires_at       INTEGER,
    completed_at     INTEGER,
    outcome          TEXT,
    attempt          INTEGER NOT NULL,
    status           TEXT NOT NULL,
    reason           TEXT NOT NULL,
    PRIMARY KEY (scope, lease_id)
);

CREATE INDEX IF NOT EXISTS idx_leases_status
    ON leases (scope, status, expires_at);

CREATE TABLE IF NOT EXISTS lease_signals (
    scope     TEXT NOT NULL,
    lease_id  TEXT NOT NULL,
    position  INTEGER NOT NULL,
    signal_id TEXT NOT NULL,
    PRIMARY KEY (scope, lease_id, signal_id),
    FOREIGN KEY (scope, lease_id) REFERENCES leases (scope, lease_id) ON DELETE CASCADE,
    FOREIGN KEY (scope, signal_id) REFERENCES signals (scope, id)      ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS source_stats (
    scope            TEXT NOT NULL,
    source           TEXT NOT NULL,
    alpha_0          REAL NOT NULL,
    beta_0           REAL NOT NULL,
    acted            INTEGER NOT NULL,
    no_reply         INTEGER NOT NULL,
    missed_urgency   INTEGER NOT NULL,
    threshold_offset REAL NOT NULL,
    last_updated_at  INTEGER,
    PRIMARY KEY (scope, source)
);
";

/// v2: `drift_json` holds each source's forgetting and CUSUM state.
const SCHEMA_V2: &str = "ALTER TABLE source_stats ADD COLUMN drift_json TEXT;";

/// SQLite-backed implementation of [`WakeStore`] featuring WAL journaling,
/// foreign keys, schema migrations, and `(scope, ...)` multi-tenant isolation.
pub struct SqliteWakeStore {
    conn: Connection,
}

impl std::fmt::Debug for SqliteWakeStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SqliteWakeStore").finish_non_exhaustive()
    }
}

impl SqliteWakeStore {
    /// Opens (or creates) a persistent SQLite database at `path`, enabling WAL
    /// journaling, foreign keys, and schema migrations.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Backend`] if directory creation, opening, or
    /// schema initialization fails.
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
    /// Returns [`StoreError::Backend`] if initialization fails.
    pub fn open_in_memory() -> Result<Self, StoreError> {
        let conn = Connection::open_in_memory().map_err(sql_err)?;
        Self::init_connection(conn)
    }

    fn init_connection(conn: Connection) -> Result<Self, StoreError> {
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
            conn.execute(
                "INSERT INTO schema_migrations (version, applied_at) VALUES (1, ?1)",
                params![Timestamp::now().unix_secs()],
            )
            .map_err(sql_err)?;
        }

        // v2: forgetting / change-detection state per source (JSON `DriftState`).
        let has_v2: Option<i64> = conn
            .query_row(
                "SELECT version FROM schema_migrations WHERE version = 2",
                [],
                |row| row.get(0),
            )
            .optional()
            .map_err(sql_err)?;
        if has_v2.is_none() {
            conn.execute_batch(SCHEMA_V2).map_err(sql_err)?;
            conn.execute(
                "INSERT INTO schema_migrations (version, applied_at) VALUES (2, ?1)",
                params![Timestamp::now().unix_secs()],
            )
            .map_err(sql_err)?;
        }

        Ok(Self { conn })
    }

    /// Returns the highest applied migration version (`2`).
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

impl WakeStore for SqliteWakeStore {
    fn next_lease_sequence(&mut self, scope: &ScopeId) -> Result<u64, StoreError> {
        let seq: i64 = self
            .conn
            .query_row(
                "INSERT INTO scope_sequences (scope, next_seq) VALUES (?1, 1)
                 ON CONFLICT(scope) DO UPDATE SET next_seq = next_seq + 1
                 RETURNING next_seq",
                params![scope.as_str()],
                |row| row.get(0),
            )
            .map_err(sql_err)?;
        u64::try_from(seq).map_err(|_| StoreError::Backend("negative lease sequence".to_owned()))
    }

    fn record_signal(&mut self, signal: Signal) -> Result<(), StoreError> {
        let context_json = serde_json::to_string(&signal.context).map_err(|e| json_err(&e))?;
        let tx = self.conn.transaction().map_err(sql_err)?;
        let exists: Option<i64> = tx
            .query_row(
                "SELECT 1 FROM signals WHERE scope = ?1 AND id = ?2",
                params![signal.scope.as_str(), signal.id.as_str()],
                |row| row.get(0),
            )
            .optional()
            .map_err(sql_err)?;
        if exists.is_some() {
            return Err(StoreError::DuplicateSignal {
                scope: signal.scope,
                signal_id: signal.id,
            });
        }
        tx.execute(
            "INSERT INTO signals (
                scope, id, target, source, channel, received_at, summary, context_json
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                signal.scope.as_str(),
                signal.id.as_str(),
                signal.target.as_str(),
                signal.source.as_str(),
                signal.channel.as_str(),
                signal.received_at.unix_secs(),
                signal.summary,
                context_json,
            ],
        )
        .map_err(sql_err)?;
        tx.commit().map_err(sql_err)?;
        Ok(())
    }

    fn get_signal(&self, scope: &ScopeId, id: &SignalId) -> Result<Option<Signal>, StoreError> {
        self.conn
            .query_row(
                "SELECT scope, id, target, source, channel, received_at, summary, context_json
                 FROM signals
                 WHERE scope = ?1 AND id = ?2",
                params![scope.as_str(), id.as_str()],
                row_to_signal,
            )
            .optional()
            .map_err(sql_err)?
            .transpose()
    }

    fn list_signals(&self, scope: &ScopeId) -> Result<Vec<Signal>, StoreError> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT scope, id, target, source, channel, received_at, summary, context_json
                 FROM signals
                 WHERE scope = ?1
                 ORDER BY id ASC",
            )
            .map_err(sql_err)?;
        let rows = stmt
            .query_map(params![scope.as_str()], row_to_signal)
            .map_err(sql_err)?;
        let mut out = Vec::new();
        for item in rows {
            out.push(item.map_err(sql_err)??);
        }
        Ok(out)
    }

    fn get_bucket(
        &self,
        scope: &ScopeId,
        target: &TargetId,
    ) -> Result<Option<PendingBucket>, StoreError> {
        self.conn
            .query_row(
                "SELECT
                    scope, target, potential, last_updated_at, opened_at, max_wait_at,
                    leak_tau_secs, signal_ids_json, source_keys_json, peak_stakes, is_deferred
                 FROM pending_buckets
                 WHERE scope = ?1 AND target = ?2",
                params![scope.as_str(), target.as_str()],
                row_to_bucket,
            )
            .optional()
            .map_err(sql_err)?
            .transpose()
    }

    fn upsert_bucket(&mut self, bucket: PendingBucket) -> Result<(), StoreError> {
        let signal_ids_json =
            serde_json::to_string(&bucket.signal_ids).map_err(|e| json_err(&e))?;
        let source_keys_json =
            serde_json::to_string(&bucket.source_keys).map_err(|e| json_err(&e))?;
        self.conn
            .execute(
                "INSERT INTO pending_buckets (
                    scope, target, potential, last_updated_at, opened_at, max_wait_at,
                    leak_tau_secs, signal_ids_json, source_keys_json, peak_stakes, is_deferred
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
                 ON CONFLICT(scope, target) DO UPDATE SET
                    potential = excluded.potential,
                    last_updated_at = excluded.last_updated_at,
                    opened_at = excluded.opened_at,
                    max_wait_at = excluded.max_wait_at,
                    leak_tau_secs = excluded.leak_tau_secs,
                    signal_ids_json = excluded.signal_ids_json,
                    source_keys_json = excluded.source_keys_json,
                    peak_stakes = excluded.peak_stakes,
                    is_deferred = excluded.is_deferred",
                params![
                    bucket.scope.as_str(),
                    bucket.target.as_str(),
                    bucket.potential,
                    bucket.last_updated_at.unix_secs(),
                    bucket.opened_at.unix_secs(),
                    bucket.max_wait_at.unix_secs(),
                    bucket.leak_tau_secs,
                    signal_ids_json,
                    source_keys_json,
                    bucket.peak_stakes,
                    i64::from(bucket.is_deferred),
                ],
            )
            .map_err(sql_err)?;
        Ok(())
    }

    fn delete_bucket(&mut self, scope: &ScopeId, target: &TargetId) -> Result<(), StoreError> {
        self.conn
            .execute(
                "DELETE FROM pending_buckets WHERE scope = ?1 AND target = ?2",
                params![scope.as_str(), target.as_str()],
            )
            .map_err(sql_err)?;
        Ok(())
    }

    fn list_buckets(&self, scope: &ScopeId) -> Result<Vec<PendingBucket>, StoreError> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT
                    scope, target, potential, last_updated_at, opened_at, max_wait_at,
                    leak_tau_secs, signal_ids_json, source_keys_json, peak_stakes, is_deferred
                 FROM pending_buckets
                 WHERE scope = ?1
                 ORDER BY target ASC",
            )
            .map_err(sql_err)?;
        let rows = stmt
            .query_map(params![scope.as_str()], row_to_bucket)
            .map_err(sql_err)?;
        let mut out = Vec::new();
        for item in rows {
            out.push(item.map_err(sql_err)??);
        }
        Ok(out)
    }

    fn insert_lease(&mut self, lease: WakeLease) -> Result<(), StoreError> {
        let source_keys_json =
            serde_json::to_string(&lease.source_keys).map_err(|e| json_err(&e))?;
        let tx = self.conn.transaction().map_err(sql_err)?;
        tx.execute(
            "INSERT INTO leases (
                scope, lease_id, idempotency_key, target, source_keys_json,
                created_at, claimed_at, expires_at, completed_at, outcome,
                attempt, status, reason
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
            params![
                lease.scope.as_str(),
                lease.lease_id.as_str(),
                lease.idempotency_key.as_str(),
                lease.target.as_str(),
                source_keys_json,
                lease.created_at.unix_secs(),
                lease.claimed_at.map(Timestamp::unix_secs),
                lease.expires_at.map(Timestamp::unix_secs),
                lease.completed_at.map(Timestamp::unix_secs),
                lease.outcome.map(WakeOutcome::as_str),
                i64::from(lease.attempt),
                lease.status.as_str(),
                lease.reason,
            ],
        )
        .map_err(sql_err)?;

        for (idx, sig_id) in lease.signal_ids.iter().enumerate() {
            let pos = i64::try_from(idx)
                .map_err(|_| StoreError::Backend("signal position overflow".to_owned()))?;
            tx.execute(
                "INSERT INTO lease_signals (scope, lease_id, position, signal_id)
                 VALUES (?1, ?2, ?3, ?4)",
                params![
                    lease.scope.as_str(),
                    lease.lease_id.as_str(),
                    pos,
                    sig_id.as_str()
                ],
            )
            .map_err(sql_err)?;
        }
        tx.commit().map_err(sql_err)?;
        Ok(())
    }

    fn get_lease(
        &self,
        scope: &ScopeId,
        lease_id: &LeaseId,
    ) -> Result<Option<WakeLease>, StoreError> {
        load_lease_conn(&self.conn, scope, lease_id)
    }

    fn list_leases(&self, scope: &ScopeId) -> Result<Vec<WakeLease>, StoreError> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT lease_id FROM leases
                 WHERE scope = ?1
                 ORDER BY created_at ASC, lease_id ASC",
            )
            .map_err(sql_err)?;
        let rows = stmt
            .query_map(params![scope.as_str()], |row| row.get::<_, String>(0))
            .map_err(sql_err)?;
        let mut ids = Vec::new();
        for id in rows {
            ids.push(LeaseId::new(id.map_err(sql_err)?));
        }
        let mut out = Vec::with_capacity(ids.len());
        for lid in &ids {
            if let Some(lease) = load_lease_conn(&self.conn, scope, lid)? {
                out.push(lease);
            }
        }
        Ok(out)
    }

    fn claim_lease(
        &mut self,
        scope: &ScopeId,
        lease_id: &LeaseId,
        claimed_at: Timestamp,
        ttl_secs: i64,
    ) -> Result<WakeLease, StoreError> {
        let tx = self.conn.transaction().map_err(sql_err)?;
        let existing =
            load_lease_tx(&tx, scope, lease_id)?.ok_or_else(|| StoreError::LeaseNotFound {
                scope: scope.clone(),
                lease_id: lease_id.clone(),
            })?;

        if existing.status != LeaseStatus::Pending {
            return Err(StoreError::LeaseNotClaimable {
                scope: scope.clone(),
                lease_id: lease_id.clone(),
                status: existing.status,
            });
        }

        let next_attempt = existing.attempt.saturating_add(1);
        let expires_at = claimed_at.plus_secs(ttl_secs.max(1));
        tx.execute(
            "UPDATE leases
             SET status = ?3, attempt = ?4, claimed_at = ?5, expires_at = ?6
             WHERE scope = ?1 AND lease_id = ?2",
            params![
                scope.as_str(),
                lease_id.as_str(),
                LeaseStatus::Claimed.as_str(),
                i64::from(next_attempt),
                claimed_at.unix_secs(),
                expires_at.unix_secs(),
            ],
        )
        .map_err(sql_err)?;

        let updated =
            load_lease_tx(&tx, scope, lease_id)?.ok_or_else(|| StoreError::LeaseNotFound {
                scope: scope.clone(),
                lease_id: lease_id.clone(),
            })?;
        tx.commit().map_err(sql_err)?;
        Ok(updated)
    }

    fn complete_lease(
        &mut self,
        scope: &ScopeId,
        lease_id: &LeaseId,
        outcome: WakeOutcome,
        completed_at: Timestamp,
    ) -> Result<WakeLease, StoreError> {
        let tx = self.conn.transaction().map_err(sql_err)?;
        let existing =
            load_lease_tx(&tx, scope, lease_id)?.ok_or_else(|| StoreError::LeaseNotFound {
                scope: scope.clone(),
                lease_id: lease_id.clone(),
            })?;

        if existing.status != LeaseStatus::Claimed {
            return Err(StoreError::LeaseNotClaimed {
                scope: scope.clone(),
                lease_id: lease_id.clone(),
                status: existing.status,
            });
        }

        if let Some(exp) = existing.expires_at
            && completed_at >= exp
        {
            return Err(StoreError::LeaseExpired {
                scope: scope.clone(),
                lease_id: lease_id.clone(),
                expired_at: exp,
                attempted_at: completed_at,
            });
        }

        tx.execute(
            "UPDATE leases
             SET status = ?3, completed_at = ?4, expires_at = NULL, outcome = ?5
             WHERE scope = ?1 AND lease_id = ?2",
            params![
                scope.as_str(),
                lease_id.as_str(),
                LeaseStatus::Completed.as_str(),
                completed_at.unix_secs(),
                outcome.as_str(),
            ],
        )
        .map_err(sql_err)?;

        let updated =
            load_lease_tx(&tx, scope, lease_id)?.ok_or_else(|| StoreError::LeaseNotFound {
                scope: scope.clone(),
                lease_id: lease_id.clone(),
            })?;
        tx.commit().map_err(sql_err)?;
        Ok(updated)
    }

    fn reclaim_expired_leases(
        &mut self,
        scope: &ScopeId,
        now: Timestamp,
    ) -> Result<Vec<WakeLease>, StoreError> {
        let tx = self.conn.transaction().map_err(sql_err)?;
        let expired_ids = {
            let mut stmt = tx
                .prepare(
                    "SELECT lease_id FROM leases
                     WHERE scope = ?1
                       AND status = 'claimed'
                       AND expires_at IS NOT NULL
                       AND expires_at <= ?2
                     ORDER BY created_at ASC, lease_id ASC",
                )
                .map_err(sql_err)?;
            let rows = stmt
                .query_map(params![scope.as_str(), now.unix_secs()], |r| {
                    r.get::<_, String>(0)
                })
                .map_err(sql_err)?;
            let mut ids = Vec::new();
            for row in rows {
                ids.push(LeaseId::new(row.map_err(sql_err)?));
            }
            ids
        };

        let mut reclaimed = Vec::with_capacity(expired_ids.len());
        for lid in &expired_ids {
            tx.execute(
                "UPDATE leases
                 SET status = 'pending', claimed_at = NULL, expires_at = NULL
                 WHERE scope = ?1 AND lease_id = ?2",
                params![scope.as_str(), lid.as_str()],
            )
            .map_err(sql_err)?;
            if let Some(lease) = load_lease_tx(&tx, scope, lid)? {
                reclaimed.push(lease);
            }
        }
        tx.commit().map_err(sql_err)?;
        Ok(reclaimed)
    }

    fn get_source_stats(
        &self,
        scope: &ScopeId,
        source: &SourceKey,
    ) -> Result<Option<SourceStats>, StoreError> {
        self.conn
            .query_row(
                "SELECT
                    scope, source, alpha_0, beta_0, acted, no_reply,
                    missed_urgency, threshold_offset, last_updated_at, drift_json
                 FROM source_stats
                 WHERE scope = ?1 AND source = ?2",
                params![scope.as_str(), source.as_str()],
                row_to_source_stats,
            )
            .optional()
            .map_err(sql_err)?
            .transpose()
    }

    fn upsert_source_stats(&mut self, stats: SourceStats) -> Result<(), StoreError> {
        let acted = i64::try_from(stats.acted)
            .map_err(|_| StoreError::Backend("acted count overflow".to_owned()))?;
        let no_reply = i64::try_from(stats.no_reply)
            .map_err(|_| StoreError::Backend("no_reply count overflow".to_owned()))?;
        let missed = i64::try_from(stats.missed_urgency)
            .map_err(|_| StoreError::Backend("missed_urgency count overflow".to_owned()))?;
        let drift = serde_json::to_string(&stats.drift).map_err(|e| json_err(&e))?;
        self.conn
            .execute(
                "INSERT INTO source_stats (
                    scope, source, alpha_0, beta_0, acted, no_reply,
                    missed_urgency, threshold_offset, last_updated_at, drift_json
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
                 ON CONFLICT(scope, source) DO UPDATE SET
                    alpha_0 = excluded.alpha_0,
                    beta_0 = excluded.beta_0,
                    acted = excluded.acted,
                    no_reply = excluded.no_reply,
                    missed_urgency = excluded.missed_urgency,
                    threshold_offset = excluded.threshold_offset,
                    last_updated_at = excluded.last_updated_at,
                    drift_json = excluded.drift_json",
                params![
                    stats.scope.as_str(),
                    stats.source.as_str(),
                    stats.alpha_0,
                    stats.beta_0,
                    acted,
                    no_reply,
                    missed,
                    stats.threshold_offset,
                    stats.last_updated_at.map(Timestamp::unix_secs),
                    drift,
                ],
            )
            .map_err(sql_err)?;
        Ok(())
    }

    fn list_source_stats(&self, scope: &ScopeId) -> Result<Vec<SourceStats>, StoreError> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT
                    scope, source, alpha_0, beta_0, acted, no_reply,
                    missed_urgency, threshold_offset, last_updated_at, drift_json
                 FROM source_stats
                 WHERE scope = ?1
                 ORDER BY source ASC",
            )
            .map_err(sql_err)?;
        let rows = stmt
            .query_map(params![scope.as_str()], row_to_source_stats)
            .map_err(sql_err)?;
        let mut out = Vec::new();
        for item in rows {
            out.push(item.map_err(sql_err)??);
        }
        Ok(out)
    }
}

fn load_lease_conn(
    conn: &Connection,
    scope: &ScopeId,
    lease_id: &LeaseId,
) -> Result<Option<WakeLease>, StoreError> {
    let base = conn
        .query_row(
            "SELECT
                scope, lease_id, idempotency_key, target, source_keys_json,
                created_at, claimed_at, expires_at, completed_at, outcome,
                attempt, status, reason
             FROM leases
             WHERE scope = ?1 AND lease_id = ?2",
            params![scope.as_str(), lease_id.as_str()],
            row_to_lease_head,
        )
        .optional()
        .map_err(sql_err)?;
    let Some(head_res) = base else {
        return Ok(None);
    };
    let mut lease = head_res?;

    let mut sig_stmt = conn
        .prepare(
            "SELECT signal_id FROM lease_signals
             WHERE scope = ?1 AND lease_id = ?2
             ORDER BY position ASC",
        )
        .map_err(sql_err)?;
    let rows = sig_stmt
        .query_map(params![scope.as_str(), lease_id.as_str()], |r| {
            r.get::<_, String>(0)
        })
        .map_err(sql_err)?;
    for sig in rows {
        lease.signal_ids.push(SignalId::new(sig.map_err(sql_err)?));
    }
    Ok(Some(lease))
}

fn load_lease_tx(
    tx: &Transaction<'_>,
    scope: &ScopeId,
    lease_id: &LeaseId,
) -> Result<Option<WakeLease>, StoreError> {
    let base = tx
        .query_row(
            "SELECT
                scope, lease_id, idempotency_key, target, source_keys_json,
                created_at, claimed_at, expires_at, completed_at, outcome,
                attempt, status, reason
             FROM leases
             WHERE scope = ?1 AND lease_id = ?2",
            params![scope.as_str(), lease_id.as_str()],
            row_to_lease_head,
        )
        .optional()
        .map_err(sql_err)?;
    let Some(head_res) = base else {
        return Ok(None);
    };
    let mut lease = head_res?;

    let mut sig_stmt = tx
        .prepare(
            "SELECT signal_id FROM lease_signals
             WHERE scope = ?1 AND lease_id = ?2
             ORDER BY position ASC",
        )
        .map_err(sql_err)?;
    let rows = sig_stmt
        .query_map(params![scope.as_str(), lease_id.as_str()], |r| {
            r.get::<_, String>(0)
        })
        .map_err(sql_err)?;
    for sig in rows {
        lease.signal_ids.push(SignalId::new(sig.map_err(sql_err)?));
    }
    Ok(Some(lease))
}

fn row_to_signal(row: &rusqlite::Row<'_>) -> rusqlite::Result<Result<Signal, StoreError>> {
    let scope_s: String = row.get(0)?;
    let id_s: String = row.get(1)?;
    let target_s: String = row.get(2)?;
    let source_s: String = row.get(3)?;
    let channel_s: String = row.get(4)?;
    let received_at: i64 = row.get(5)?;
    let summary: String = row.get(6)?;
    let context_json: String = row.get(7)?;

    Ok((|| {
        let channel =
            ChannelKind::from_str(&channel_s).map_err(|e| StoreError::Backend(e.to_string()))?;
        let context: KnownContext =
            serde_json::from_str(&context_json).map_err(|e| json_err(&e))?;
        Ok(Signal {
            scope: ScopeId::new(scope_s),
            id: SignalId::new(id_s),
            target: TargetId::new(target_s),
            source: SourceKey::new(source_s),
            channel,
            received_at: Timestamp::from_unix_secs(received_at),
            summary,
            context,
        })
    })())
}

fn row_to_bucket(row: &rusqlite::Row<'_>) -> rusqlite::Result<Result<PendingBucket, StoreError>> {
    let scope_s: String = row.get(0)?;
    let target_s: String = row.get(1)?;
    let potential: f64 = row.get(2)?;
    let last_updated_at: i64 = row.get(3)?;
    let opened_at: i64 = row.get(4)?;
    let max_wait_at: i64 = row.get(5)?;
    let leak_tau_secs: f64 = row.get(6)?;
    let signal_ids_json: String = row.get(7)?;
    let source_keys_json: String = row.get(8)?;
    let peak_stakes: f64 = row.get(9)?;
    let is_deferred_i: i64 = row.get(10)?;

    Ok((|| {
        let signal_ids: Vec<SignalId> =
            serde_json::from_str(&signal_ids_json).map_err(|e| json_err(&e))?;
        let source_keys: Vec<SourceKey> =
            serde_json::from_str(&source_keys_json).map_err(|e| json_err(&e))?;
        Ok(PendingBucket {
            scope: ScopeId::new(scope_s),
            target: TargetId::new(target_s),
            potential,
            last_updated_at: Timestamp::from_unix_secs(last_updated_at),
            opened_at: Timestamp::from_unix_secs(opened_at),
            max_wait_at: Timestamp::from_unix_secs(max_wait_at),
            leak_tau_secs,
            signal_ids,
            source_keys,
            peak_stakes,
            is_deferred: is_deferred_i != 0,
        })
    })())
}

fn row_to_lease_head(row: &rusqlite::Row<'_>) -> rusqlite::Result<Result<WakeLease, StoreError>> {
    let scope_s: String = row.get(0)?;
    let lease_id_s: String = row.get(1)?;
    let idemp_s: String = row.get(2)?;
    let target_s: String = row.get(3)?;
    let source_keys_json: String = row.get(4)?;
    let created_at: i64 = row.get(5)?;
    let claimed_at: Option<i64> = row.get(6)?;
    let expires_at: Option<i64> = row.get(7)?;
    let completed_at: Option<i64> = row.get(8)?;
    let outcome_s: Option<String> = row.get(9)?;
    let attempt_i: i64 = row.get(10)?;
    let status_s: String = row.get(11)?;
    let reason: String = row.get(12)?;

    Ok((|| {
        let source_keys: Vec<SourceKey> =
            serde_json::from_str(&source_keys_json).map_err(|e| json_err(&e))?;
        let status =
            LeaseStatus::from_str(&status_s).map_err(|e| StoreError::Backend(e.to_string()))?;
        let outcome = outcome_s
            .as_deref()
            .map(WakeOutcome::from_str)
            .transpose()
            .map_err(|e| StoreError::Backend(e.to_string()))?;
        let attempt = u32::try_from(attempt_i)
            .map_err(|_| StoreError::Backend(format!("invalid attempt count {attempt_i}")))?;
        Ok(WakeLease {
            scope: ScopeId::new(scope_s),
            lease_id: LeaseId::new(lease_id_s),
            idempotency_key: IdempotencyKey::new(idemp_s),
            target: TargetId::new(target_s),
            source_keys,
            signal_ids: Vec::new(),
            created_at: Timestamp::from_unix_secs(created_at),
            claimed_at: claimed_at.map(Timestamp::from_unix_secs),
            expires_at: expires_at.map(Timestamp::from_unix_secs),
            completed_at: completed_at.map(Timestamp::from_unix_secs),
            outcome,
            attempt,
            status,
            reason,
        })
    })())
}

fn row_to_source_stats(
    row: &rusqlite::Row<'_>,
) -> rusqlite::Result<Result<SourceStats, StoreError>> {
    let scope_s: String = row.get(0)?;
    let source_s: String = row.get(1)?;
    let alpha_0: f64 = row.get(2)?;
    let beta_0: f64 = row.get(3)?;
    let acted_i: i64 = row.get(4)?;
    let no_reply_i: i64 = row.get(5)?;
    let missed_i: i64 = row.get(6)?;
    let threshold_offset: f64 = row.get(7)?;
    let last_updated_at: Option<i64> = row.get(8)?;
    let drift_json: Option<String> = row.get(9)?;

    Ok((|| {
        let acted = u64::try_from(acted_i)
            .map_err(|_| StoreError::Backend(format!("negative acted {acted_i}")))?;
        let no_reply = u64::try_from(no_reply_i)
            .map_err(|_| StoreError::Backend(format!("negative no_reply {no_reply_i}")))?;
        let missed_urgency = u64::try_from(missed_i)
            .map_err(|_| StoreError::Backend(format!("negative missed_urgency {missed_i}")))?;
        let drift = match drift_json {
            Some(text) => serde_json::from_str(&text).map_err(|e| json_err(&e))?,
            None => crate::calibrate::DriftState::default(),
        };
        Ok(SourceStats {
            scope: ScopeId::new(scope_s),
            source: SourceKey::new(source_s),
            alpha_0,
            beta_0,
            acted,
            no_reply,
            missed_urgency,
            threshold_offset,
            last_updated_at: last_updated_at.map(Timestamp::from_unix_secs),
            drift,
        })
    })())
}

#[expect(clippy::needless_pass_by_value)]
fn sql_err(err: rusqlite::Error) -> StoreError {
    StoreError::Backend(err.to_string())
}

fn json_err(err: &serde_json::Error) -> StoreError {
    StoreError::Backend(format!("JSON serialization error: {err}"))
}
