//! Hexagonal persistence boundary ([`RevisionStore`]) and deterministic
//! [`InMemoryRevisionStore`].
//!
//! `bunyan-revision` keeps domain revision math, bi-temporal queries, and TMS
//! cascading strictly independent of storage. Any relational database, embedded
//! SQLite file (`sqlite` feature), or key-value backend implements
//! [`RevisionStore`] while inheriting identical multi-tenant invariants.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::claim::{Claim, ClaimId, ConflictId, ConflictRecord, Dependency, DependentId};
use crate::slot::{ScopeId, SlotKey};
use crate::tms::InvalidationEvent;

/// Errors returned by [`RevisionStore`] implementations.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum StoreError {
    /// Referenced claim does not exist in `scope`.
    #[error("claim '{claim_id}' not found in scope '{scope}'")]
    ClaimNotFound {
        /// Multi-tenant scope searched.
        scope: ScopeId,
        /// Missing claim identifier.
        claim_id: ClaimId,
    },

    /// Referenced conflict does not exist in `scope`.
    #[error("conflict '{conflict_id}' not found in scope '{scope}'")]
    ConflictNotFound {
        /// Multi-tenant scope searched.
        scope: ScopeId,
        /// Missing conflict identifier.
        conflict_id: ConflictId,
    },

    /// Attempted to link records belonging to different [`ScopeId`]s.
    #[error("cross-scope reference rejected (expected '{expected}', found '{actual}')")]
    CrossScopeReference {
        /// Owning scope.
        expected: ScopeId,
        /// Mismatched scope.
        actual: ScopeId,
    },

    /// Backend-specific persistence error.
    #[error("storage backend error: {0}")]
    Backend(String),
}

/// Hexagonal storage port for multi-tenant bi-temporal claims, conflicts,
/// justification dependencies, and outbox-ready invalidation events.
pub trait RevisionStore {
    /// Inserts or replaces a [`Claim`] inside `claim.slot.scope`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] if persistence fails.
    fn upsert_claim(&mut self, claim: Claim) -> Result<(), StoreError>;

    /// Fetches a single [`Claim`] by `(scope, id)`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] if the backend fails.
    fn get_claim(&self, scope: &ScopeId, id: &ClaimId) -> Result<Option<Claim>, StoreError>;

    /// Lists all [`Claim`]s belonging to `scope`, ordered deterministically.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] if the backend fails.
    fn list_claims(&self, scope: &ScopeId) -> Result<Vec<Claim>, StoreError>;

    /// Lists all [`Claim`]s addressing `(slot.scope, slot.entity, slot.attribute)`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] if the backend fails.
    fn list_claims_for_slot(&self, slot: &SlotKey) -> Result<Vec<Claim>, StoreError>;

    /// Inserts or updates a [`Dependency`] after verifying all referenced `depends_on`
    /// claim IDs exist in `dependency.scope`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::ClaimNotFound`] if any referenced claim is absent from
    /// `dependency.scope`.
    fn upsert_dependency(&mut self, dependency: Dependency) -> Result<(), StoreError>;

    /// Lists all [`Dependency`] records in `scope`, ordered deterministically.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] if the backend fails.
    fn list_dependencies(&self, scope: &ScopeId) -> Result<Vec<Dependency>, StoreError>;

    /// Inserts or replaces a [`ConflictRecord`] inside `conflict.scope`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] if persistence fails.
    fn upsert_conflict(&mut self, conflict: ConflictRecord) -> Result<(), StoreError>;

    /// Fetches a single [`ConflictRecord`] by `(scope, id)`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] if the backend fails.
    fn get_conflict(
        &self,
        scope: &ScopeId,
        id: &ConflictId,
    ) -> Result<Option<ConflictRecord>, StoreError>;

    /// Lists all [`ConflictRecord`]s in `scope`, ordered deterministically.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] if the backend fails.
    fn list_conflicts(&self, scope: &ScopeId) -> Result<Vec<ConflictRecord>, StoreError>;

    /// Appends outbox-ready [`InvalidationEvent`]s idempotently by `(scope, event_id)`,
    /// returning how many new rows were inserted.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] if persistence fails.
    fn append_invalidation_events(
        &mut self,
        events: &[InvalidationEvent],
    ) -> Result<usize, StoreError>;

    /// Lists all recorded [`InvalidationEvent`]s for `scope`, ordered deterministically.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] if the backend fails.
    fn list_invalidation_events(
        &self,
        scope: &ScopeId,
    ) -> Result<Vec<InvalidationEvent>, StoreError>;
}

/// Deterministic, scope-isolated in-memory implementation of [`RevisionStore`]
/// backed by ordered [`BTreeMap`] collections.
///
/// It serializes as a [`RevisionSnapshot`], so a host can keep the whole store in
/// one JSON document and load it back.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(into = "RevisionSnapshot", from = "RevisionSnapshot")]
pub struct InMemoryRevisionStore {
    claims: BTreeMap<(ScopeId, ClaimId), Claim>,
    dependencies: BTreeMap<(ScopeId, DependentId), Dependency>,
    conflicts: BTreeMap<(ScopeId, ConflictId), ConflictRecord>,
    events: BTreeMap<(ScopeId, String), InvalidationEvent>,
}

impl InMemoryRevisionStore {
    /// Creates an empty in-memory revision store.
    pub fn new() -> Self {
        Self::default()
    }

    /// Every record in the store, in key order.
    pub fn snapshot(&self) -> RevisionSnapshot {
        self.clone().into()
    }

    /// Rebuilds a store from a [`RevisionSnapshot`].
    pub fn from_snapshot(snapshot: RevisionSnapshot) -> Self {
        snapshot.into()
    }
}

/// Serializable copy of an [`InMemoryRevisionStore`]: plain lists, so it fits JSON.
#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
pub struct RevisionSnapshot {
    /// Every claim, held and closed ones included.
    pub claims: Vec<Claim>,
    /// Every registered dependency.
    pub dependencies: Vec<Dependency>,
    /// Every conflict record.
    pub conflicts: Vec<ConflictRecord>,
    /// The invalidation outbox.
    pub events: Vec<InvalidationEvent>,
}

impl From<InMemoryRevisionStore> for RevisionSnapshot {
    fn from(store: InMemoryRevisionStore) -> Self {
        Self {
            claims: store.claims.into_values().collect(),
            dependencies: store.dependencies.into_values().collect(),
            conflicts: store.conflicts.into_values().collect(),
            events: store.events.into_values().collect(),
        }
    }
}

impl From<RevisionSnapshot> for InMemoryRevisionStore {
    fn from(snapshot: RevisionSnapshot) -> Self {
        Self {
            claims: snapshot
                .claims
                .into_iter()
                .map(|c| ((c.slot.scope.clone(), c.id.clone()), c))
                .collect(),
            dependencies: snapshot
                .dependencies
                .into_iter()
                .map(|d| ((d.scope.clone(), d.dependent_id.clone()), d))
                .collect(),
            conflicts: snapshot
                .conflicts
                .into_iter()
                .map(|c| ((c.scope.clone(), c.id.clone()), c))
                .collect(),
            events: snapshot
                .events
                .into_iter()
                .map(|e| ((e.scope.clone(), e.event_id.clone()), e))
                .collect(),
        }
    }
}

impl RevisionStore for InMemoryRevisionStore {
    fn upsert_claim(&mut self, claim: Claim) -> Result<(), StoreError> {
        let key = (claim.slot.scope.clone(), claim.id.clone());
        self.claims.insert(key, claim);
        Ok(())
    }

    fn get_claim(&self, scope: &ScopeId, id: &ClaimId) -> Result<Option<Claim>, StoreError> {
        Ok(self.claims.get(&(scope.clone(), id.clone())).cloned())
    }

    fn list_claims(&self, scope: &ScopeId) -> Result<Vec<Claim>, StoreError> {
        Ok(self
            .claims
            .iter()
            .filter(|((s, _), _)| s == scope)
            .map(|(_, c)| c.clone())
            .collect())
    }

    fn list_claims_for_slot(&self, slot: &SlotKey) -> Result<Vec<Claim>, StoreError> {
        Ok(self
            .claims
            .iter()
            .filter(|((s, _), c)| s == &slot.scope && c.slot.same_address(slot))
            .map(|(_, c)| c.clone())
            .collect())
    }

    fn upsert_dependency(&mut self, dependency: Dependency) -> Result<(), StoreError> {
        for claim_id in dependency.all_claim_ids() {
            if !self
                .claims
                .contains_key(&(dependency.scope.clone(), claim_id.clone()))
            {
                return Err(StoreError::ClaimNotFound {
                    scope: dependency.scope.clone(),
                    claim_id: claim_id.clone(),
                });
            }
        }
        let key = (dependency.scope.clone(), dependency.dependent_id.clone());
        self.dependencies.insert(key, dependency);
        Ok(())
    }

    fn list_dependencies(&self, scope: &ScopeId) -> Result<Vec<Dependency>, StoreError> {
        Ok(self
            .dependencies
            .iter()
            .filter(|((s, _), _)| s == scope)
            .map(|(_, d)| d.clone())
            .collect())
    }

    fn upsert_conflict(&mut self, conflict: ConflictRecord) -> Result<(), StoreError> {
        let key = (conflict.scope.clone(), conflict.id.clone());
        self.conflicts.insert(key, conflict);
        Ok(())
    }

    fn get_conflict(
        &self,
        scope: &ScopeId,
        id: &ConflictId,
    ) -> Result<Option<ConflictRecord>, StoreError> {
        Ok(self.conflicts.get(&(scope.clone(), id.clone())).cloned())
    }

    fn list_conflicts(&self, scope: &ScopeId) -> Result<Vec<ConflictRecord>, StoreError> {
        Ok(self
            .conflicts
            .iter()
            .filter(|((s, _), _)| s == scope)
            .map(|(_, c)| c.clone())
            .collect())
    }

    fn append_invalidation_events(
        &mut self,
        events: &[InvalidationEvent],
    ) -> Result<usize, StoreError> {
        let mut inserted = 0usize;
        for ev in events {
            let key = (ev.scope.clone(), ev.event_id.clone());
            if let std::collections::btree_map::Entry::Vacant(slot) = self.events.entry(key) {
                slot.insert(ev.clone());
                inserted += 1;
            }
        }
        Ok(inserted)
    }

    fn list_invalidation_events(
        &self,
        scope: &ScopeId,
    ) -> Result<Vec<InvalidationEvent>, StoreError> {
        let mut out: Vec<InvalidationEvent> = self
            .events
            .iter()
            .filter(|((s, _), _)| s == scope)
            .map(|(_, ev)| ev.clone())
            .collect();
        out.sort_by(|a, b| {
            a.occurred_at
                .cmp(&b.occurred_at)
                .then_with(|| a.propagation_depth.cmp(&b.propagation_depth))
                .then_with(|| a.dependent_id.cmp(&b.dependent_id))
                .then_with(|| a.invalidated_claim_id.cmp(&b.invalidated_claim_id))
                .then_with(|| a.event_id.cmp(&b.event_id))
        });
        Ok(out)
    }
}
