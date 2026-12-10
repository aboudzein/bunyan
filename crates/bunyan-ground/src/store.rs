//! Hexagonal storage port ([`GroundStore`]) and deterministic in-memory
//! adapter ([`InMemoryGroundStore`]).
//!
//! Every store method takes an explicit [`ScopeId`] so tenants, projects, and
//! environments remain strictly isolated across both [`InMemoryGroundStore`]
//! and `SqliteGroundStore` (behind `--features sqlite`).

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::gate::{CalibrationState, CostProfile, DecisionReceipt};
use crate::graph::{AliasGraph, ContextGraph};
use crate::handshake::{GroundedClaim, SlotAddress, SlotMergeEvent, SlotSplitEvent};
use crate::mention::{
    DecisionId, EntityId, EntityType, ExternalKey, MentionId, ScopeId, Timestamp,
};
use crate::predicate::AttributeRegistry;

/// Errors raised by [`GroundStore`] implementations.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum StoreError {
    /// Requested entity or decision record does not exist in `scope`.
    #[error("record not found in scope '{scope}': {detail}")]
    NotFound {
        /// Multi-tenant scope.
        scope: ScopeId,
        /// Missing record description.
        detail: String,
    },
    /// Mention ID already exists in `scope`.
    #[error("duplicate mention '{mention_id}' in scope '{scope}'")]
    DuplicateMention {
        /// Multi-tenant scope.
        scope: ScopeId,
        /// Conflicting mention ID.
        mention_id: MentionId,
    },
    /// Storage state or invariant conflict.
    #[error("store conflict: {0}")]
    Conflict(String),
    /// Underlying persistence error (SQLite / I/O).
    #[error("store backend error: {0}")]
    Backend(String),
}

/// Canonical entity cluster persisted inside a [`ScopeId`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntityRecord {
    /// Unique entity identifier inside `scope`.
    pub id: EntityId,
    /// Multi-tenant scope.
    pub scope: ScopeId,
    /// Primary canonical display name.
    pub canonical_name: String,
    /// Coarse [`EntityType`].
    pub entity_type: EntityType,
    /// Distinct surface aliases observed across member mentions.
    pub aliases: BTreeSet<String>,
    /// Deterministic external keys bound to this entity.
    pub external_keys: Vec<ExternalKey>,
    /// All member mention IDs currently clustered into this entity.
    pub mention_ids: BTreeSet<MentionId>,
    /// Downstream canonical slot addresses touched by claims on this entity.
    pub active_slots: BTreeSet<SlotAddress>,
    /// `true` when created solely to isolate an uncertain `Defer` mention.
    pub provisional: bool,
    /// First-seen UTC timestamp.
    pub created_at: Timestamp,
    /// Last-updated UTC timestamp.
    pub updated_at: Timestamp,
}

impl EntityRecord {
    /// Creates a new entity record initialized from a single mention.
    pub fn new(
        id: EntityId,
        scope: ScopeId,
        canonical_name: impl Into<String>,
        entity_type: EntityType,
        provisional: bool,
        now: Timestamp,
    ) -> Self {
        let name = canonical_name.into();
        let mut aliases = BTreeSet::new();
        aliases.insert(name.clone());
        Self {
            id,
            scope,
            canonical_name: name,
            entity_type,
            aliases,
            external_keys: Vec::new(),
            mention_ids: BTreeSet::new(),
            active_slots: BTreeSet::new(),
            provisional,
            created_at: now,
            updated_at: now,
        }
    }
}

/// Hexagonal persistence interface for `bunyan-ground`.
pub trait GroundStore {
    /// Allocates and persists a strictly monotonic per-scope integer sequence ID.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Backend`] on persistence failure.
    fn next_sequence(&mut self, scope: &ScopeId) -> Result<u64, StoreError>;

    /// Loads one canonical entity by `(scope, id)`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Backend`] if reading fails.
    fn load_entity(
        &self,
        scope: &ScopeId,
        id: &EntityId,
    ) -> Result<Option<EntityRecord>, StoreError>;

    /// Inserts or updates a canonical entity record inside `entity.scope`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Backend`] if writing fails.
    fn save_entity(&mut self, entity: EntityRecord) -> Result<(), StoreError>;

    /// Deletes an entity record by `(scope, id)` (used after a cluster merge).
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Backend`] if deleting fails.
    fn delete_entity(&mut self, scope: &ScopeId, id: &EntityId) -> Result<(), StoreError>;

    /// Lists all canonical entities in `scope`, deterministically ordered by [`EntityId`].
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Backend`] if reading fails.
    fn list_entities(&self, scope: &ScopeId) -> Result<Vec<EntityRecord>, StoreError>;

    /// Loads the mutable [`AliasGraph`] for `scope`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Backend`] if reading fails.
    fn load_alias_graph(&self, scope: &ScopeId) -> Result<AliasGraph, StoreError>;

    /// Persists the mutable [`AliasGraph`] for `scope`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Backend`] if writing fails.
    fn save_alias_graph(&mut self, scope: &ScopeId, graph: &AliasGraph) -> Result<(), StoreError>;

    /// Loads the [`ContextGraph`] for `scope`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Backend`] if reading fails.
    fn load_context_graph(&self, scope: &ScopeId) -> Result<ContextGraph, StoreError>;

    /// Persists the [`ContextGraph`] for `scope`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Backend`] if writing fails.
    fn save_context_graph(
        &mut self,
        scope: &ScopeId,
        graph: &ContextGraph,
    ) -> Result<(), StoreError>;

    /// Loads the live [`AttributeRegistry`] for `scope`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Backend`] if reading fails.
    fn load_attribute_registry(&self, scope: &ScopeId) -> Result<AttributeRegistry, StoreError>;

    /// Persists the live [`AttributeRegistry`] for `scope`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Backend`] if writing fails.
    fn save_attribute_registry(
        &mut self,
        scope: &ScopeId,
        registry: &AttributeRegistry,
    ) -> Result<(), StoreError>;

    /// Loads the active [`CostProfile`] for `scope` (defaulting to [`CostProfile::standard`]).
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Backend`] if reading fails.
    fn load_cost_profile(&self, scope: &ScopeId) -> Result<CostProfile, StoreError>;

    /// Persists the active [`CostProfile`] for `scope`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Backend`] if writing fails.
    fn save_cost_profile(
        &mut self,
        scope: &ScopeId,
        profile: &CostProfile,
    ) -> Result<(), StoreError>;

    /// Loads the online [`CalibrationState`] for `scope`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Backend`] if reading fails.
    fn load_calibration(&self, scope: &ScopeId) -> Result<CalibrationState, StoreError>;

    /// Persists the online [`CalibrationState`] for `scope`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Backend`] if writing fails.
    fn save_calibration(
        &mut self,
        scope: &ScopeId,
        state: &CalibrationState,
    ) -> Result<(), StoreError>;

    /// Appends a new [`DecisionReceipt`] inside `receipt.scope`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Conflict`] if an identical decision ID already exists.
    fn append_decision(&mut self, receipt: DecisionReceipt) -> Result<(), StoreError>;

    /// Loads a [`DecisionReceipt`] by `(scope, id)`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Backend`] if reading fails.
    fn load_decision(
        &self,
        scope: &ScopeId,
        id: &DecisionId,
    ) -> Result<Option<DecisionReceipt>, StoreError>;

    /// Updates an existing [`DecisionReceipt`] (for attaching feedback).
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::NotFound`] if the decision ID does not exist.
    fn update_decision(&mut self, receipt: DecisionReceipt) -> Result<(), StoreError>;

    /// Lists all [`DecisionReceipt`]s in `scope` in insertion order.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Backend`] if reading fails.
    fn list_decisions(&self, scope: &ScopeId) -> Result<Vec<DecisionReceipt>, StoreError>;

    /// Appends a [`GroundedClaim`] emitted for `scope`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Backend`] if writing fails.
    fn append_grounded_claim(
        &mut self,
        scope: &ScopeId,
        claim: GroundedClaim,
    ) -> Result<(), StoreError>;

    /// Lists all [`GroundedClaim`]s emitted in `scope` in insertion order.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Backend`] if reading fails.
    fn list_grounded_claims(&self, scope: &ScopeId) -> Result<Vec<GroundedClaim>, StoreError>;

    /// Rewrites `slot.entity` on persisted [`GroundedClaim`]s whose
    /// `source_mention_id` moved from `from_entity` to `to_entity`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Backend`] if updating fails.
    fn reassign_claims_for_mentions(
        &mut self,
        scope: &ScopeId,
        from_entity: &EntityId,
        to_entity: &EntityId,
        moved_mentions: &BTreeSet<MentionId>,
    ) -> Result<(), StoreError>;

    /// Appends a [`SlotMergeEvent`] in `event.scope`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Backend`] if writing fails.
    fn append_merge_event(&mut self, event: SlotMergeEvent) -> Result<(), StoreError>;

    /// Lists all [`SlotMergeEvent`]s recorded in `scope`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Backend`] if reading fails.
    fn list_merge_events(&self, scope: &ScopeId) -> Result<Vec<SlotMergeEvent>, StoreError>;

    /// Appends a [`SlotSplitEvent`] in `event.scope`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Backend`] if writing fails.
    fn append_split_event(&mut self, event: SlotSplitEvent) -> Result<(), StoreError>;

    /// Lists all [`SlotSplitEvent`]s recorded in `scope`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Backend`] if reading fails.
    fn list_split_events(&self, scope: &ScopeId) -> Result<Vec<SlotSplitEvent>, StoreError>;
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
struct ScopeBucket {
    next_seq: u64,
    entities: BTreeMap<EntityId, EntityRecord>,
    alias_graph: AliasGraph,
    context_graph: ContextGraph,
    attribute_registry: AttributeRegistry,
    cost_profile: CostProfile,
    calibration: CalibrationState,
    decisions: Vec<DecisionReceipt>,
    claims: Vec<GroundedClaim>,
    merge_events: Vec<SlotMergeEvent>,
    split_events: Vec<SlotSplitEvent>,
}

impl Default for ScopeBucket {
    fn default() -> Self {
        Self {
            next_seq: 1,
            entities: BTreeMap::new(),
            alias_graph: AliasGraph::new(),
            context_graph: ContextGraph::new(),
            attribute_registry: AttributeRegistry::with_engineering_defaults(),
            cost_profile: CostProfile::standard(),
            calibration: CalibrationState::default(),
            decisions: Vec::new(),
            claims: Vec::new(),
            merge_events: Vec::new(),
            split_events: Vec::new(),
        }
    }
}

/// Deterministic zero-I/O [`GroundStore`] backed by `BTreeMap`s in memory.
///
/// It serializes whole (every scope's entities, graphs, registry, calibration,
/// receipts and events), so a host can keep it as one JSON document and load it back.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct InMemoryGroundStore {
    scopes: BTreeMap<ScopeId, ScopeBucket>,
}

impl InMemoryGroundStore {
    /// Creates an empty [`InMemoryGroundStore`].
    pub fn new() -> Self {
        Self::default()
    }

    fn scope_mut(&mut self, scope: &ScopeId) -> &mut ScopeBucket {
        self.scopes.entry(scope.clone()).or_default()
    }
}

impl GroundStore for InMemoryGroundStore {
    fn next_sequence(&mut self, scope: &ScopeId) -> Result<u64, StoreError> {
        let bucket = self.scope_mut(scope);
        let seq = bucket.next_seq;
        bucket.next_seq = bucket.next_seq.saturating_add(1);
        Ok(seq)
    }

    fn load_entity(
        &self,
        scope: &ScopeId,
        id: &EntityId,
    ) -> Result<Option<EntityRecord>, StoreError> {
        Ok(self
            .scopes
            .get(scope)
            .and_then(|b| b.entities.get(id).cloned()))
    }

    fn save_entity(&mut self, entity: EntityRecord) -> Result<(), StoreError> {
        let bucket = self.scope_mut(&entity.scope);
        bucket.entities.insert(entity.id.clone(), entity);
        Ok(())
    }

    fn delete_entity(&mut self, scope: &ScopeId, id: &EntityId) -> Result<(), StoreError> {
        self.scope_mut(scope).entities.remove(id);
        Ok(())
    }

    fn list_entities(&self, scope: &ScopeId) -> Result<Vec<EntityRecord>, StoreError> {
        Ok(self
            .scopes
            .get(scope)
            .map(|b| b.entities.values().cloned().collect())
            .unwrap_or_default())
    }

    fn load_alias_graph(&self, scope: &ScopeId) -> Result<AliasGraph, StoreError> {
        Ok(self
            .scopes
            .get(scope)
            .map(|b| b.alias_graph.clone())
            .unwrap_or_default())
    }

    fn save_alias_graph(&mut self, scope: &ScopeId, graph: &AliasGraph) -> Result<(), StoreError> {
        self.scope_mut(scope).alias_graph = graph.clone();
        Ok(())
    }

    fn load_context_graph(&self, scope: &ScopeId) -> Result<ContextGraph, StoreError> {
        Ok(self
            .scopes
            .get(scope)
            .map(|b| b.context_graph.clone())
            .unwrap_or_default())
    }

    fn save_context_graph(
        &mut self,
        scope: &ScopeId,
        graph: &ContextGraph,
    ) -> Result<(), StoreError> {
        self.scope_mut(scope).context_graph = graph.clone();
        Ok(())
    }

    fn load_attribute_registry(&self, scope: &ScopeId) -> Result<AttributeRegistry, StoreError> {
        Ok(self
            .scopes
            .get(scope)
            .map_or_else(AttributeRegistry::with_engineering_defaults, |b| {
                b.attribute_registry.clone()
            }))
    }

    fn save_attribute_registry(
        &mut self,
        scope: &ScopeId,
        registry: &AttributeRegistry,
    ) -> Result<(), StoreError> {
        self.scope_mut(scope).attribute_registry = registry.clone();
        Ok(())
    }

    fn load_cost_profile(&self, scope: &ScopeId) -> Result<CostProfile, StoreError> {
        Ok(self
            .scopes
            .get(scope)
            .map_or_else(CostProfile::standard, |b| b.cost_profile.clone()))
    }

    fn save_cost_profile(
        &mut self,
        scope: &ScopeId,
        profile: &CostProfile,
    ) -> Result<(), StoreError> {
        self.scope_mut(scope).cost_profile = profile.clone();
        Ok(())
    }

    fn load_calibration(&self, scope: &ScopeId) -> Result<CalibrationState, StoreError> {
        Ok(self
            .scopes
            .get(scope)
            .map(|b| b.calibration.clone())
            .unwrap_or_default())
    }

    fn save_calibration(
        &mut self,
        scope: &ScopeId,
        state: &CalibrationState,
    ) -> Result<(), StoreError> {
        self.scope_mut(scope).calibration = state.clone();
        Ok(())
    }

    fn append_decision(&mut self, receipt: DecisionReceipt) -> Result<(), StoreError> {
        let bucket = self.scope_mut(&receipt.scope);
        if bucket.decisions.iter().any(|d| d.id == receipt.id) {
            return Err(StoreError::Conflict(format!(
                "decision '{}' already exists in scope '{}'",
                receipt.id, receipt.scope
            )));
        }
        bucket.decisions.push(receipt);
        Ok(())
    }

    fn load_decision(
        &self,
        scope: &ScopeId,
        id: &DecisionId,
    ) -> Result<Option<DecisionReceipt>, StoreError> {
        Ok(self
            .scopes
            .get(scope)
            .and_then(|b| b.decisions.iter().find(|d| &d.id == id).cloned()))
    }

    fn update_decision(&mut self, receipt: DecisionReceipt) -> Result<(), StoreError> {
        let scope = receipt.scope.clone();
        let bucket = self.scope_mut(&scope);
        let Some(existing) = bucket.decisions.iter_mut().find(|d| d.id == receipt.id) else {
            return Err(StoreError::NotFound {
                scope,
                detail: format!("decision '{}'", receipt.id),
            });
        };
        *existing = receipt;
        Ok(())
    }

    fn list_decisions(&self, scope: &ScopeId) -> Result<Vec<DecisionReceipt>, StoreError> {
        Ok(self
            .scopes
            .get(scope)
            .map(|b| b.decisions.clone())
            .unwrap_or_default())
    }

    fn append_grounded_claim(
        &mut self,
        scope: &ScopeId,
        claim: GroundedClaim,
    ) -> Result<(), StoreError> {
        self.scope_mut(scope).claims.push(claim);
        Ok(())
    }

    fn list_grounded_claims(&self, scope: &ScopeId) -> Result<Vec<GroundedClaim>, StoreError> {
        Ok(self
            .scopes
            .get(scope)
            .map(|b| b.claims.clone())
            .unwrap_or_default())
    }

    fn reassign_claims_for_mentions(
        &mut self,
        scope: &ScopeId,
        from_entity: &EntityId,
        to_entity: &EntityId,
        moved_mentions: &BTreeSet<MentionId>,
    ) -> Result<(), StoreError> {
        let bucket = self.scope_mut(scope);
        for claim in &mut bucket.claims {
            if &claim.slot.entity == from_entity
                && moved_mentions.contains(&claim.source_mention_id)
            {
                claim.slot.entity = to_entity.clone();
            }
        }
        Ok(())
    }

    fn append_merge_event(&mut self, event: SlotMergeEvent) -> Result<(), StoreError> {
        self.scope_mut(&event.scope).merge_events.push(event);
        Ok(())
    }

    fn list_merge_events(&self, scope: &ScopeId) -> Result<Vec<SlotMergeEvent>, StoreError> {
        Ok(self
            .scopes
            .get(scope)
            .map(|b| b.merge_events.clone())
            .unwrap_or_default())
    }

    fn append_split_event(&mut self, event: SlotSplitEvent) -> Result<(), StoreError> {
        self.scope_mut(&event.scope).split_events.push(event);
        Ok(())
    }

    fn list_split_events(&self, scope: &ScopeId) -> Result<Vec<SlotSplitEvent>, StoreError> {
        Ok(self
            .scopes
            .get(scope)
            .map(|b| b.split_events.clone())
            .unwrap_or_default())
    }
}
