//! SQLite persistence adapter ([`SqliteGroundStore`]) behind Cargo feature `sqlite`.
//!
//! Uses bundled SQLite (`rusqlite` with `bundled`), WAL journaling, foreign key
//! enforcement, transactional `schema_migrations`, and strict `(scope, ...)`
//! multi-tenant isolation across entities, dual graphs, attribute registries,
//! calibration state, decision receipts, grounded claims, and cluster events.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use std::str::FromStr;

use rusqlite::{Connection, OptionalExtension, Transaction, params};

use crate::gate::{CalibrationState, CostProfile, DecisionReceipt};
use crate::graph::{AliasEdge, AliasGraph, ContextGraph, EdgeSource};
use crate::handshake::{GroundedClaim, SlotMergeEvent, SlotSplitEvent};
use crate::mention::{DecisionId, EntityId, EntityType, Mention, MentionId, ScopeId, Timestamp};
use crate::predicate::{AttributeRegistry, AttributeSpec};
use crate::store::{EntityRecord, GroundStore, StoreError};

const SCHEMA_V1: &str = r"
CREATE TABLE IF NOT EXISTS schema_migrations (
    version    INTEGER PRIMARY KEY,
    applied_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS scope_sequences (
    scope    TEXT PRIMARY KEY,
    next_seq INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS entities (
    scope             TEXT NOT NULL,
    id                TEXT NOT NULL,
    canonical_name    TEXT NOT NULL,
    entity_type       TEXT NOT NULL,
    aliases_json      TEXT NOT NULL,
    external_keys_json TEXT NOT NULL,
    mention_ids_json  TEXT NOT NULL,
    active_slots_json TEXT NOT NULL,
    provisional       INTEGER NOT NULL,
    created_at        INTEGER NOT NULL,
    updated_at        INTEGER NOT NULL,
    PRIMARY KEY (scope, id)
);

CREATE TABLE IF NOT EXISTS mentions (
    scope        TEXT NOT NULL,
    id           TEXT NOT NULL,
    entity_id    TEXT,
    payload_json TEXT NOT NULL,
    PRIMARY KEY (scope, id)
);

CREATE TABLE IF NOT EXISTS alias_edges (
    scope  TEXT NOT NULL,
    m1     TEXT NOT NULL,
    m2     TEXT NOT NULL,
    weight REAL NOT NULL,
    source TEXT NOT NULL,
    PRIMARY KEY (scope, m1, m2),
    FOREIGN KEY (scope, m1) REFERENCES mentions (scope, id) ON DELETE CASCADE,
    FOREIGN KEY (scope, m2) REFERENCES mentions (scope, id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS cluster_constraints (
    scope TEXT NOT NULL,
    kind  TEXT NOT NULL,
    a     TEXT NOT NULL,
    b     TEXT NOT NULL,
    PRIMARY KEY (scope, kind, a, b)
);

CREATE TABLE IF NOT EXISTS context_edges (
    scope  TEXT NOT NULL,
    u      TEXT NOT NULL,
    v      TEXT NOT NULL,
    weight REAL NOT NULL,
    PRIMARY KEY (scope, u, v)
);

CREATE TABLE IF NOT EXISTS attributes (
    scope     TEXT NOT NULL,
    attr_key  TEXT NOT NULL,
    spec_json TEXT NOT NULL,
    PRIMARY KEY (scope, attr_key)
);

CREATE TABLE IF NOT EXISTS scope_settings (
    scope             TEXT PRIMARY KEY,
    cost_profile_json TEXT,
    has_custom_attrs  INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS calibration_state (
    scope      TEXT PRIMARY KEY,
    state_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS decision_receipts (
    scope        TEXT NOT NULL,
    seq          INTEGER NOT NULL,
    id           TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    PRIMARY KEY (scope, id)
);

CREATE INDEX IF NOT EXISTS idx_decisions_scope_seq
    ON decision_receipts (scope, seq);

CREATE TABLE IF NOT EXISTS grounded_claims (
    scope             TEXT NOT NULL,
    seq               INTEGER NOT NULL,
    claim_id          TEXT NOT NULL,
    entity_id         TEXT NOT NULL,
    source_mention_id TEXT NOT NULL,
    payload_json      TEXT NOT NULL,
    PRIMARY KEY (scope, seq)
);

CREATE INDEX IF NOT EXISTS idx_claims_scope_entity
    ON grounded_claims (scope, entity_id);

CREATE TABLE IF NOT EXISTS cluster_events (
    scope        TEXT NOT NULL,
    seq          INTEGER NOT NULL,
    kind         TEXT NOT NULL,
    event_id     TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    PRIMARY KEY (scope, kind, event_id)
);

CREATE INDEX IF NOT EXISTS idx_cluster_events_scope_kind_seq
    ON cluster_events (scope, kind, seq);
";

/// SQLite-backed implementation of [`GroundStore`] featuring WAL journaling,
/// foreign keys, versioned schema migrations, and `(scope, ...)` isolation.
pub struct SqliteGroundStore {
    conn: Connection,
}

impl std::fmt::Debug for SqliteGroundStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SqliteGroundStore").finish_non_exhaustive()
    }
}

impl SqliteGroundStore {
    /// Opens (or creates) a persistent SQLite database at `path` with WAL mode,
    /// foreign keys, and schema migrations applied.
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
    /// schema migrations applied.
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
                params![Timestamp::now().as_secs()],
            )
            .map_err(sql_err)?;
        }

        Ok(Self { conn })
    }

    /// Returns the highest applied schema migration version (`1`).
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

impl GroundStore for SqliteGroundStore {
    fn next_sequence(&mut self, scope: &ScopeId) -> Result<u64, StoreError> {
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
        u64::try_from(seq).map_err(|_| StoreError::Backend("negative sequence".to_owned()))
    }

    fn load_entity(
        &self,
        scope: &ScopeId,
        id: &EntityId,
    ) -> Result<Option<EntityRecord>, StoreError> {
        self.conn
            .query_row(
                "SELECT
                    scope, id, canonical_name, entity_type, aliases_json,
                    external_keys_json, mention_ids_json, active_slots_json,
                    provisional, created_at, updated_at
                 FROM entities
                 WHERE scope = ?1 AND id = ?2",
                params![scope.as_str(), id.as_str()],
                row_to_entity,
            )
            .optional()
            .map_err(sql_err)?
            .transpose()
    }

    fn save_entity(&mut self, entity: EntityRecord) -> Result<(), StoreError> {
        let aliases_json = serde_json::to_string(&entity.aliases).map_err(|e| json_err(&e))?;
        let keys_json = serde_json::to_string(&entity.external_keys).map_err(|e| json_err(&e))?;
        let mentions_json = serde_json::to_string(&entity.mention_ids).map_err(|e| json_err(&e))?;
        let slots_json = serde_json::to_string(&entity.active_slots).map_err(|e| json_err(&e))?;

        self.conn
            .execute(
                "INSERT INTO entities (
                    scope, id, canonical_name, entity_type, aliases_json,
                    external_keys_json, mention_ids_json, active_slots_json,
                    provisional, created_at, updated_at
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
                 ON CONFLICT(scope, id) DO UPDATE SET
                    canonical_name = excluded.canonical_name,
                    entity_type = excluded.entity_type,
                    aliases_json = excluded.aliases_json,
                    external_keys_json = excluded.external_keys_json,
                    mention_ids_json = excluded.mention_ids_json,
                    active_slots_json = excluded.active_slots_json,
                    provisional = excluded.provisional,
                    created_at = excluded.created_at,
                    updated_at = excluded.updated_at",
                params![
                    entity.scope.as_str(),
                    entity.id.as_str(),
                    entity.canonical_name,
                    entity.entity_type.as_str(),
                    aliases_json,
                    keys_json,
                    mentions_json,
                    slots_json,
                    i64::from(entity.provisional),
                    entity.created_at.as_secs(),
                    entity.updated_at.as_secs(),
                ],
            )
            .map_err(sql_err)?;
        Ok(())
    }

    fn delete_entity(&mut self, scope: &ScopeId, id: &EntityId) -> Result<(), StoreError> {
        self.conn
            .execute(
                "DELETE FROM entities WHERE scope = ?1 AND id = ?2",
                params![scope.as_str(), id.as_str()],
            )
            .map_err(sql_err)?;
        Ok(())
    }

    fn list_entities(&self, scope: &ScopeId) -> Result<Vec<EntityRecord>, StoreError> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT
                    scope, id, canonical_name, entity_type, aliases_json,
                    external_keys_json, mention_ids_json, active_slots_json,
                    provisional, created_at, updated_at
                 FROM entities
                 WHERE scope = ?1
                 ORDER BY id ASC",
            )
            .map_err(sql_err)?;
        let rows = stmt
            .query_map(params![scope.as_str()], row_to_entity)
            .map_err(sql_err)?;
        let mut out = Vec::new();
        for item in rows {
            out.push(item.map_err(sql_err)??);
        }
        Ok(out)
    }

    fn load_alias_graph(&self, scope: &ScopeId) -> Result<AliasGraph, StoreError> {
        let mut graph = AliasGraph::new();

        {
            let mut stmt = self
                .conn
                .prepare(
                    "SELECT id, entity_id, payload_json FROM mentions WHERE scope = ?1 ORDER BY id ASC",
                )
                .map_err(sql_err)?;
            let rows = stmt
                .query_map(params![scope.as_str()], |row| {
                    let mid: String = row.get(0)?;
                    let eid: Option<String> = row.get(1)?;
                    let payload: String = row.get(2)?;
                    Ok((mid, eid, payload))
                })
                .map_err(sql_err)?;
            for item in rows {
                let (mid, eid, payload) = item.map_err(sql_err)?;
                let mention: Mention = serde_json::from_str(&payload).map_err(|e| json_err(&e))?;
                let mention_id = MentionId::new(mid);
                graph.mentions.insert(mention_id.clone(), mention);
                if let Some(eid_str) = eid {
                    graph.assignments.insert(mention_id, EntityId::new(eid_str));
                }
            }
        }

        {
            let mut stmt = self
                .conn
                .prepare(
                    "SELECT m1, m2, weight, source FROM alias_edges WHERE scope = ?1 ORDER BY m1 ASC, m2 ASC",
                )
                .map_err(sql_err)?;
            let rows = stmt
                .query_map(params![scope.as_str()], |row| {
                    let m1: String = row.get(0)?;
                    let m2: String = row.get(1)?;
                    let weight: f64 = row.get(2)?;
                    let src: String = row.get(3)?;
                    Ok((m1, m2, weight, src))
                })
                .map_err(sql_err)?;
            for item in rows {
                let (m1, m2, weight, src) = item.map_err(sql_err)?;
                let source = parse_edge_source(&src)?;
                graph.edges.push(AliasEdge {
                    m1: MentionId::new(m1),
                    m2: MentionId::new(m2),
                    weight,
                    source,
                });
            }
        }

        {
            let mut stmt = self
                .conn
                .prepare(
                    "SELECT kind, a, b FROM cluster_constraints WHERE scope = ?1 ORDER BY kind ASC, a ASC, b ASC",
                )
                .map_err(sql_err)?;
            let rows = stmt
                .query_map(params![scope.as_str()], |row| {
                    let kind: String = row.get(0)?;
                    let a: String = row.get(1)?;
                    let b: String = row.get(2)?;
                    Ok((kind, a, b))
                })
                .map_err(sql_err)?;
            for item in rows {
                let (kind, a, b) = item.map_err(sql_err)?;
                match kind.as_str() {
                    "must_link" => {
                        graph
                            .must_links
                            .insert((MentionId::new(a), MentionId::new(b)));
                    }
                    "cannot_link" => {
                        graph
                            .cannot_links
                            .insert((MentionId::new(a), MentionId::new(b)));
                    }
                    "entity_cannot_link" => {
                        graph
                            .entity_cannot_links
                            .insert((EntityId::new(a), EntityId::new(b)));
                    }
                    other => {
                        return Err(StoreError::Backend(format!(
                            "unknown constraint kind '{other}'"
                        )));
                    }
                }
            }
        }

        Ok(graph)
    }

    fn save_alias_graph(&mut self, scope: &ScopeId, graph: &AliasGraph) -> Result<(), StoreError> {
        let tx = self.conn.transaction().map_err(sql_err)?;
        tx.execute(
            "DELETE FROM alias_edges WHERE scope = ?1",
            params![scope.as_str()],
        )
        .map_err(sql_err)?;
        tx.execute(
            "DELETE FROM cluster_constraints WHERE scope = ?1",
            params![scope.as_str()],
        )
        .map_err(sql_err)?;
        tx.execute(
            "DELETE FROM mentions WHERE scope = ?1",
            params![scope.as_str()],
        )
        .map_err(sql_err)?;

        for (mid, mention) in &graph.mentions {
            let payload_json = serde_json::to_string(mention).map_err(|e| json_err(&e))?;
            let eid = graph.assignments.get(mid).map(EntityId::as_str);
            tx.execute(
                "INSERT INTO mentions (scope, id, entity_id, payload_json) VALUES (?1, ?2, ?3, ?4)",
                params![scope.as_str(), mid.as_str(), eid, payload_json],
            )
            .map_err(sql_err)?;
        }

        for edge in &graph.edges {
            tx.execute(
                "INSERT INTO alias_edges (scope, m1, m2, weight, source) VALUES (?1, ?2, ?3, ?4, ?5)",
                params![
                    scope.as_str(),
                    edge.m1.as_str(),
                    edge.m2.as_str(),
                    edge.weight,
                    edge_source_str(edge.source),
                ],
            )
            .map_err(sql_err)?;
        }

        insert_constraints(&tx, scope, "must_link", &graph.must_links)?;
        insert_constraints(&tx, scope, "cannot_link", &graph.cannot_links)?;
        for (e1, e2) in &graph.entity_cannot_links {
            tx.execute(
                "INSERT INTO cluster_constraints (scope, kind, a, b) VALUES (?1, 'entity_cannot_link', ?2, ?3)",
                params![scope.as_str(), e1.as_str(), e2.as_str()],
            )
            .map_err(sql_err)?;
        }

        tx.commit().map_err(sql_err)?;
        Ok(())
    }

    fn load_context_graph(&self, scope: &ScopeId) -> Result<ContextGraph, StoreError> {
        let mut graph = ContextGraph::new();
        let mut stmt = self
            .conn
            .prepare(
                "SELECT u, v, weight FROM context_edges WHERE scope = ?1 ORDER BY u ASC, v ASC",
            )
            .map_err(sql_err)?;
        let rows = stmt
            .query_map(params![scope.as_str()], |row| {
                let u: String = row.get(0)?;
                let v: String = row.get(1)?;
                let w: f64 = row.get(2)?;
                Ok((u, v, w))
            })
            .map_err(sql_err)?;
        for item in rows {
            let (u, v, w) = item.map_err(sql_err)?;
            graph.add_edge(&u, &v, w);
        }
        Ok(graph)
    }

    fn save_context_graph(
        &mut self,
        scope: &ScopeId,
        graph: &ContextGraph,
    ) -> Result<(), StoreError> {
        let tx = self.conn.transaction().map_err(sql_err)?;
        tx.execute(
            "DELETE FROM context_edges WHERE scope = ?1",
            params![scope.as_str()],
        )
        .map_err(sql_err)?;
        for (u, v, w) in graph.edges() {
            tx.execute(
                "INSERT INTO context_edges (scope, u, v, weight) VALUES (?1, ?2, ?3, ?4)",
                params![scope.as_str(), u, v, w],
            )
            .map_err(sql_err)?;
        }
        tx.commit().map_err(sql_err)?;
        Ok(())
    }

    fn load_attribute_registry(&self, scope: &ScopeId) -> Result<AttributeRegistry, StoreError> {
        let has_custom: Option<i64> = self
            .conn
            .query_row(
                "SELECT has_custom_attrs FROM scope_settings WHERE scope = ?1",
                params![scope.as_str()],
                |row| row.get(0),
            )
            .optional()
            .map_err(sql_err)?;
        if has_custom.unwrap_or(0) == 0 {
            return Ok(AttributeRegistry::with_engineering_defaults());
        }

        let mut reg = AttributeRegistry::new();
        let mut stmt = self
            .conn
            .prepare("SELECT spec_json FROM attributes WHERE scope = ?1 ORDER BY attr_key ASC")
            .map_err(sql_err)?;
        let rows = stmt
            .query_map(params![scope.as_str()], |row| row.get::<_, String>(0))
            .map_err(sql_err)?;
        for item in rows {
            let json = item.map_err(sql_err)?;
            let spec: AttributeSpec = serde_json::from_str(&json).map_err(|e| json_err(&e))?;
            reg.register(spec)
                .map_err(|e| StoreError::Backend(e.to_string()))?;
        }
        Ok(reg)
    }

    fn save_attribute_registry(
        &mut self,
        scope: &ScopeId,
        registry: &AttributeRegistry,
    ) -> Result<(), StoreError> {
        let tx = self.conn.transaction().map_err(sql_err)?;
        tx.execute(
            "INSERT INTO scope_settings (scope, has_custom_attrs) VALUES (?1, 1)
             ON CONFLICT(scope) DO UPDATE SET has_custom_attrs = 1",
            params![scope.as_str()],
        )
        .map_err(sql_err)?;
        tx.execute(
            "DELETE FROM attributes WHERE scope = ?1",
            params![scope.as_str()],
        )
        .map_err(sql_err)?;
        for spec in registry.list() {
            let spec_json = serde_json::to_string(&spec).map_err(|e| json_err(&e))?;
            tx.execute(
                "INSERT INTO attributes (scope, attr_key, spec_json) VALUES (?1, ?2, ?3)",
                params![scope.as_str(), spec.key.as_str(), spec_json],
            )
            .map_err(sql_err)?;
        }
        tx.commit().map_err(sql_err)?;
        Ok(())
    }

    fn load_cost_profile(&self, scope: &ScopeId) -> Result<CostProfile, StoreError> {
        let json: Option<Option<String>> = self
            .conn
            .query_row(
                "SELECT cost_profile_json FROM scope_settings WHERE scope = ?1",
                params![scope.as_str()],
                |row| row.get(0),
            )
            .optional()
            .map_err(sql_err)?;
        match json.flatten() {
            Some(raw) => serde_json::from_str(&raw).map_err(|e| json_err(&e)),
            None => Ok(CostProfile::standard()),
        }
    }

    fn save_cost_profile(
        &mut self,
        scope: &ScopeId,
        profile: &CostProfile,
    ) -> Result<(), StoreError> {
        let profile_json = serde_json::to_string(profile).map_err(|e| json_err(&e))?;
        self.conn
            .execute(
                "INSERT INTO scope_settings (scope, cost_profile_json, has_custom_attrs) VALUES (?1, ?2, 0)
                 ON CONFLICT(scope) DO UPDATE SET cost_profile_json = excluded.cost_profile_json",
                params![scope.as_str(), profile_json],
            )
            .map_err(sql_err)?;
        Ok(())
    }

    fn load_calibration(&self, scope: &ScopeId) -> Result<CalibrationState, StoreError> {
        let json: Option<String> = self
            .conn
            .query_row(
                "SELECT state_json FROM calibration_state WHERE scope = ?1",
                params![scope.as_str()],
                |row| row.get(0),
            )
            .optional()
            .map_err(sql_err)?;
        match json {
            Some(raw) => serde_json::from_str(&raw).map_err(|e| json_err(&e)),
            None => Ok(CalibrationState::default()),
        }
    }

    fn save_calibration(
        &mut self,
        scope: &ScopeId,
        state: &CalibrationState,
    ) -> Result<(), StoreError> {
        let state_json = serde_json::to_string(state).map_err(|e| json_err(&e))?;
        self.conn
            .execute(
                "INSERT INTO calibration_state (scope, state_json) VALUES (?1, ?2)
                 ON CONFLICT(scope) DO UPDATE SET state_json = excluded.state_json",
                params![scope.as_str(), state_json],
            )
            .map_err(sql_err)?;
        Ok(())
    }

    fn append_decision(&mut self, receipt: DecisionReceipt) -> Result<(), StoreError> {
        let exists: Option<i64> = self
            .conn
            .query_row(
                "SELECT 1 FROM decision_receipts WHERE scope = ?1 AND id = ?2",
                params![receipt.scope.as_str(), receipt.id.as_str()],
                |row| row.get(0),
            )
            .optional()
            .map_err(sql_err)?;
        if exists.is_some() {
            return Err(StoreError::Conflict(format!(
                "decision '{}' already exists in scope '{}'",
                receipt.id, receipt.scope
            )));
        }
        let next_seq: i64 = self
            .conn
            .query_row(
                "SELECT COALESCE(MAX(seq), 0) + 1 FROM decision_receipts WHERE scope = ?1",
                params![receipt.scope.as_str()],
                |row| row.get(0),
            )
            .map_err(sql_err)?;
        let payload = serde_json::to_string(&receipt).map_err(|e| json_err(&e))?;
        self.conn
            .execute(
                "INSERT INTO decision_receipts (scope, seq, id, payload_json) VALUES (?1, ?2, ?3, ?4)",
                params![receipt.scope.as_str(), next_seq, receipt.id.as_str(), payload],
            )
            .map_err(sql_err)?;
        Ok(())
    }

    fn load_decision(
        &self,
        scope: &ScopeId,
        id: &DecisionId,
    ) -> Result<Option<DecisionReceipt>, StoreError> {
        let json: Option<String> = self
            .conn
            .query_row(
                "SELECT payload_json FROM decision_receipts WHERE scope = ?1 AND id = ?2",
                params![scope.as_str(), id.as_str()],
                |row| row.get(0),
            )
            .optional()
            .map_err(sql_err)?;
        match json {
            Some(raw) => Ok(Some(serde_json::from_str(&raw).map_err(|e| json_err(&e))?)),
            None => Ok(None),
        }
    }

    fn update_decision(&mut self, receipt: DecisionReceipt) -> Result<(), StoreError> {
        let payload = serde_json::to_string(&receipt).map_err(|e| json_err(&e))?;
        let changed = self
            .conn
            .execute(
                "UPDATE decision_receipts SET payload_json = ?3 WHERE scope = ?1 AND id = ?2",
                params![receipt.scope.as_str(), receipt.id.as_str(), payload],
            )
            .map_err(sql_err)?;
        if changed == 0 {
            return Err(StoreError::NotFound {
                scope: receipt.scope,
                detail: format!("decision '{}'", receipt.id),
            });
        }
        Ok(())
    }

    fn list_decisions(&self, scope: &ScopeId) -> Result<Vec<DecisionReceipt>, StoreError> {
        let mut stmt = self
            .conn
            .prepare("SELECT payload_json FROM decision_receipts WHERE scope = ?1 ORDER BY seq ASC")
            .map_err(sql_err)?;
        let rows = stmt
            .query_map(params![scope.as_str()], |row| row.get::<_, String>(0))
            .map_err(sql_err)?;
        let mut out = Vec::new();
        for item in rows {
            let raw = item.map_err(sql_err)?;
            out.push(serde_json::from_str(&raw).map_err(|e| json_err(&e))?);
        }
        Ok(out)
    }

    fn append_grounded_claim(
        &mut self,
        scope: &ScopeId,
        claim: GroundedClaim,
    ) -> Result<(), StoreError> {
        let next_seq: i64 = self
            .conn
            .query_row(
                "SELECT COALESCE(MAX(seq), 0) + 1 FROM grounded_claims WHERE scope = ?1",
                params![scope.as_str()],
                |row| row.get(0),
            )
            .map_err(sql_err)?;
        let payload = serde_json::to_string(&claim).map_err(|e| json_err(&e))?;
        self.conn
            .execute(
                "INSERT INTO grounded_claims (scope, seq, claim_id, entity_id, source_mention_id, payload_json)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![
                    scope.as_str(),
                    next_seq,
                    claim.claim_id,
                    claim.slot.entity.as_str(),
                    claim.source_mention_id.as_str(),
                    payload,
                ],
            )
            .map_err(sql_err)?;
        Ok(())
    }

    fn list_grounded_claims(&self, scope: &ScopeId) -> Result<Vec<GroundedClaim>, StoreError> {
        let mut stmt = self
            .conn
            .prepare("SELECT payload_json FROM grounded_claims WHERE scope = ?1 ORDER BY seq ASC")
            .map_err(sql_err)?;
        let rows = stmt
            .query_map(params![scope.as_str()], |row| row.get::<_, String>(0))
            .map_err(sql_err)?;
        let mut out = Vec::new();
        for item in rows {
            let raw = item.map_err(sql_err)?;
            out.push(serde_json::from_str(&raw).map_err(|e| json_err(&e))?);
        }
        Ok(out)
    }

    fn reassign_claims_for_mentions(
        &mut self,
        scope: &ScopeId,
        from_entity: &EntityId,
        to_entity: &EntityId,
        moved_mentions: &BTreeSet<MentionId>,
    ) -> Result<(), StoreError> {
        if moved_mentions.is_empty() {
            return Ok(());
        }
        let tx = self.conn.transaction().map_err(sql_err)?;
        let mut updates: Vec<(i64, String)> = Vec::new();
        {
            let mut stmt = tx
                .prepare(
                    "SELECT seq, source_mention_id, payload_json
                     FROM grounded_claims
                     WHERE scope = ?1 AND entity_id = ?2
                     ORDER BY seq ASC",
                )
                .map_err(sql_err)?;
            let rows = stmt
                .query_map(params![scope.as_str(), from_entity.as_str()], |row| {
                    let seq: i64 = row.get(0)?;
                    let smid: String = row.get(1)?;
                    let payload: String = row.get(2)?;
                    Ok((seq, smid, payload))
                })
                .map_err(sql_err)?;
            for item in rows {
                let (seq, smid, payload) = item.map_err(sql_err)?;
                if moved_mentions.contains(&MentionId::new(smid)) {
                    let mut claim: GroundedClaim =
                        serde_json::from_str(&payload).map_err(|e| json_err(&e))?;
                    claim.slot.entity = to_entity.clone();
                    let next_json = serde_json::to_string(&claim).map_err(|e| json_err(&e))?;
                    updates.push((seq, next_json));
                }
            }
        }
        for (seq, next_json) in updates {
            tx.execute(
                "UPDATE grounded_claims SET entity_id = ?3, payload_json = ?4 WHERE scope = ?1 AND seq = ?2",
                params![scope.as_str(), seq, to_entity.as_str(), next_json],
            )
            .map_err(sql_err)?;
        }
        tx.commit().map_err(sql_err)?;
        Ok(())
    }

    fn append_merge_event(&mut self, event: SlotMergeEvent) -> Result<(), StoreError> {
        append_event_row(
            &self.conn,
            &event.scope,
            "merge",
            event.event_id.as_str(),
            &event,
        )
    }

    fn list_merge_events(&self, scope: &ScopeId) -> Result<Vec<SlotMergeEvent>, StoreError> {
        list_event_rows(&self.conn, scope, "merge")
    }

    fn append_split_event(&mut self, event: SlotSplitEvent) -> Result<(), StoreError> {
        append_event_row(
            &self.conn,
            &event.scope,
            "split",
            event.event_id.as_str(),
            &event,
        )
    }

    fn list_split_events(&self, scope: &ScopeId) -> Result<Vec<SlotSplitEvent>, StoreError> {
        list_event_rows(&self.conn, scope, "split")
    }
}

fn insert_constraints(
    tx: &Transaction<'_>,
    scope: &ScopeId,
    kind: &str,
    pairs: &BTreeSet<(MentionId, MentionId)>,
) -> Result<(), StoreError> {
    for (a, b) in pairs {
        tx.execute(
            "INSERT INTO cluster_constraints (scope, kind, a, b) VALUES (?1, ?2, ?3, ?4)",
            params![scope.as_str(), kind, a.as_str(), b.as_str()],
        )
        .map_err(sql_err)?;
    }
    Ok(())
}

fn append_event_row<T: serde::Serialize>(
    conn: &Connection,
    scope: &ScopeId,
    kind: &str,
    event_id: &str,
    payload: &T,
) -> Result<(), StoreError> {
    let next_seq: i64 = conn
        .query_row(
            "SELECT COALESCE(MAX(seq), 0) + 1 FROM cluster_events WHERE scope = ?1 AND kind = ?2",
            params![scope.as_str(), kind],
            |row| row.get(0),
        )
        .map_err(sql_err)?;
    let json = serde_json::to_string(payload).map_err(|e| json_err(&e))?;
    conn.execute(
        "INSERT INTO cluster_events (scope, seq, kind, event_id, payload_json)
         VALUES (?1, ?2, ?3, ?4, ?5)",
        params![scope.as_str(), next_seq, kind, event_id, json],
    )
    .map_err(sql_err)?;
    Ok(())
}

fn list_event_rows<T: serde::de::DeserializeOwned>(
    conn: &Connection,
    scope: &ScopeId,
    kind: &str,
) -> Result<Vec<T>, StoreError> {
    let mut stmt = conn
        .prepare(
            "SELECT payload_json FROM cluster_events WHERE scope = ?1 AND kind = ?2 ORDER BY seq ASC",
        )
        .map_err(sql_err)?;
    let rows = stmt
        .query_map(params![scope.as_str(), kind], |row| row.get::<_, String>(0))
        .map_err(sql_err)?;
    let mut out = Vec::new();
    for item in rows {
        let raw = item.map_err(sql_err)?;
        out.push(serde_json::from_str(&raw).map_err(|e| json_err(&e))?);
    }
    Ok(out)
}

fn row_to_entity(row: &rusqlite::Row<'_>) -> rusqlite::Result<Result<EntityRecord, StoreError>> {
    let scope_str: String = row.get(0)?;
    let id_str: String = row.get(1)?;
    let canonical_name: String = row.get(2)?;
    let entity_type_str: String = row.get(3)?;
    let aliases_json: String = row.get(4)?;
    let keys_json: String = row.get(5)?;
    let mentions_json: String = row.get(6)?;
    let slots_json: String = row.get(7)?;
    let provisional: i64 = row.get(8)?;
    let created_at: i64 = row.get(9)?;
    let updated_at: i64 = row.get(10)?;

    Ok((|| {
        let entity_type = EntityType::from_str(&entity_type_str)
            .map_err(|e| StoreError::Backend(e.to_string()))?;
        let aliases = serde_json::from_str(&aliases_json).map_err(|e| json_err(&e))?;
        let external_keys = serde_json::from_str(&keys_json).map_err(|e| json_err(&e))?;
        let mention_ids = serde_json::from_str(&mentions_json).map_err(|e| json_err(&e))?;
        let active_slots = serde_json::from_str(&slots_json).map_err(|e| json_err(&e))?;
        Ok(EntityRecord {
            id: EntityId::new(id_str),
            scope: ScopeId::new(scope_str),
            canonical_name,
            entity_type,
            aliases,
            external_keys,
            mention_ids,
            active_slots,
            provisional: provisional != 0,
            created_at: Timestamp::from_secs(created_at),
            updated_at: Timestamp::from_secs(updated_at),
        })
    })())
}

const fn edge_source_str(source: EdgeSource) -> &'static str {
    match source {
        EdgeSource::Stage0ExternalKey => "stage0_external_key",
        EdgeSource::BayesGate => "bayes_gate",
        EdgeSource::ManualMerge => "manual_merge",
        EdgeSource::SplitPartition => "split_partition",
    }
}

fn parse_edge_source(raw: &str) -> Result<EdgeSource, StoreError> {
    match raw {
        "stage0_external_key" => Ok(EdgeSource::Stage0ExternalKey),
        "bayes_gate" => Ok(EdgeSource::BayesGate),
        "manual_merge" => Ok(EdgeSource::ManualMerge),
        "split_partition" => Ok(EdgeSource::SplitPartition),
        other => Err(StoreError::Backend(format!(
            "unknown edge source '{other}'"
        ))),
    }
}

#[expect(clippy::needless_pass_by_value)]
fn sql_err(err: rusqlite::Error) -> StoreError {
    StoreError::Backend(err.to_string())
}

fn json_err(err: &serde_json::Error) -> StoreError {
    StoreError::Backend(err.to_string())
}
