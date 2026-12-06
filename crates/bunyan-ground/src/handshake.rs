//! Typed downstream handshake structures compatible with `bunyan-revision`.
//!
//! `bunyan-ground` emits grounded slots, actions, and cluster topology events
//! cleanly without taking a direct Cargo dependency on `bunyan-revision` or
//! mutating downstream belief tables directly. Every [`GroundedClaim`] carries
//! a complete [`SlotAddress`], anchored UTC [`Timestamp`] bounds, and raw
//! [`MentionId`] provenance, while [`SlotMergeEvent`] and [`SlotSplitEvent`]
//! inform downstream truth-maintenance stores when entity boundaries shift.

use serde::{Deserialize, Serialize};

use crate::gate::DecisionReceipt;
use crate::mention::{AttributeKey, Cardinality, EntityId, EventId, MentionId, ScopeId, Timestamp};

/// Decoupled canonical slot address matching `bunyan-revision`'s `SlotKey` layout.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SlotAddress {
    /// Multi-tenant isolation scope.
    pub scope: ScopeId,
    /// Grounded canonical entity identifier.
    pub entity: EntityId,
    /// Canonicalized attribute key from EDC.
    pub attribute: AttributeKey,
    /// Locked cardinality rule for `(scope, attribute)`.
    pub cardinality: Cardinality,
}

impl SlotAddress {
    /// Creates a new [`SlotAddress`].
    pub fn new(
        scope: ScopeId,
        entity: EntityId,
        attribute: AttributeKey,
        cardinality: Cardinality,
    ) -> Self {
        Self {
            scope,
            entity,
            attribute,
            cardinality,
        }
    }
}

/// Action emitted for a grounded claim after polarity gating.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClaimAction {
    /// Assert or corroborate an active fact in the target slot.
    Assert,
    /// Retract a prior fact due to explicit negative polarity (`Polarity::Retract`).
    Retract,
}

/// Grounded, slot-addressed claim ready for `bunyan-revision::RevisionEngine`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroundedClaim {
    /// Deterministic or caller-assigned claim ID.
    pub claim_id: String,
    /// Canonical `(scope, entity, attribute, cardinality)` target slot.
    pub slot: SlotAddress,
    /// Whether this claim asserts or retracts the slot value.
    pub action: ClaimAction,
    /// Normalized object value string.
    pub value: String,
    /// Anchored UTC start of valid time.
    pub valid_from: Timestamp,
    /// Anchored UTC exclusive end of valid time, if bounded.
    pub valid_until: Option<Timestamp>,
    /// Transaction timestamp when the raw claim was observed.
    pub observed_at: Timestamp,
    /// Epistemic authority label forwarded downstream.
    pub authority: String,
    /// Confidence in `(0.0, 1.0]`.
    pub confidence: f64,
    /// Alias Graph provenance back to the originating surface mention.
    pub source_mention_id: MentionId,
    /// Provenance reference string.
    pub source_ref: String,
    /// Context-aware definition produced during EDC Stage 2.
    pub canonical_definition: String,
}

/// Speculative raw claim suppressed before downstream belief mutation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FilteredSpeculation {
    /// Originating [`RawClaim::id`](crate::mention::RawClaim::id).
    pub raw_claim_id: String,
    /// Subject entity identifier.
    pub entity: EntityId,
    /// Uncanonicalized predicate string.
    pub raw_predicate: String,
    /// Raw object value.
    pub value: String,
    /// Human-readable reason explaining why emission was suppressed.
    pub reason: String,
}

/// Typed topology event emitted when two entity clusters merge into one survivor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotMergeEvent {
    /// Unique deterministic merge event identifier.
    pub event_id: EventId,
    /// Multi-tenant scope.
    pub scope: ScopeId,
    /// Entity cluster whose mentions and slots were absorbed.
    pub absorbed_entity: EntityId,
    /// Surviving canonical entity cluster.
    pub surviving_entity: EntityId,
    /// Surface mention IDs transferred from `absorbed_entity` to `surviving_entity`.
    pub moved_mentions: Vec<MentionId>,
    /// Downstream slots whose entity key should migrate to `surviving_entity`.
    pub affected_slots: Vec<SlotAddress>,
    /// Reason why the merge happened.
    pub reason: String,
    /// UTC timestamp when the merge executed.
    pub occurred_at: Timestamp,
}

/// Typed topology event emitted when a polluted cluster splits reversibly.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotSplitEvent {
    /// Unique deterministic split event identifier.
    pub event_id: EventId,
    /// Multi-tenant scope.
    pub scope: ScopeId,
    /// Original cluster retaining `retained_mentions`.
    pub source_entity: EntityId,
    /// Newly materialized entity cluster receiving `moved_mentions`.
    pub new_entity: EntityId,
    /// Mention IDs partitioned into `new_entity`.
    pub moved_mentions: Vec<MentionId>,
    /// Mention IDs remaining inside `source_entity`.
    pub retained_mentions: Vec<MentionId>,
    /// Middle-zone indecisive mentions flagged by the 3-way gate rather than guessed.
    pub ambiguous_mentions: Vec<MentionId>,
    /// Downstream slots affected by the split and requiring revision replay.
    pub affected_slots: Vec<SlotAddress>,
    /// Count of permanent mention-level `Cannot-Link` constraints injected across the cut.
    pub cannot_link_pairs_added: usize,
    /// Number of `PairScorer` invocations needed for un-scored prose mentions during phrase split.
    pub scorer_calls: usize,
    /// Reason why the split occurred.
    pub reason: String,
    /// UTC timestamp when the split executed.
    pub occurred_at: Timestamp,
}

/// Complete receipt returned by [`GroundEngine::ingest`](crate::engine::GroundEngine::ingest).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroundReceipt {
    /// Multi-tenant scope processed.
    pub scope: ScopeId,
    /// Entity-resolution decisions recorded for mentions in this batch.
    pub decisions: Vec<DecisionReceipt>,
    /// Grounded claims emitted after EDC canonicalization, polarity gating, and UTC anchoring.
    pub grounded_claims: Vec<GroundedClaim>,
    /// Speculative claims intentionally dropped before downstream belief emission.
    pub filtered_speculations: Vec<FilteredSpeculation>,
    /// Automatic or Stage 0 cluster merges executed during ingestion.
    pub merge_events: Vec<SlotMergeEvent>,
    /// Automatic cluster splits triggered by incompatible external keys or entity types.
    pub split_events: Vec<SlotSplitEvent>,
    /// Mentions routed to `Defer` rather than merged silently.
    pub deferred_mentions: Vec<MentionId>,
}
