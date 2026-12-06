//! End-to-end [`GroundEngine`] façade unifying Stage 0 deterministic fast-path,
//! dual-graph collective entity resolution, calibrated 3-way Bayes risk gating,
//! reversible correlation clustering, EDC predicate alignment, and UTC temporal
//! grounding.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::cluster::{
    ClusterError, plan_merge, plan_split_by_mentions, plan_split_by_phrases, validate_constraints,
};
use crate::external_key::{detect_internal_cluster_conflict, evaluate_stage0};
use crate::gate::{
    CalibrationReport, CalibrationState, CostProfile, CostProfileError, DecisionReceipt,
    FeedbackOutcome, GateDecision, ResolutionStage, compute_thresholds, evaluate_gate,
};
use crate::graph::{
    AliasGraph, ContextGraph, EdgeSource, GraphConfig, blocking_candidates, entity_node_key,
    normalize_node_key, score_context_similarity,
};
use crate::handshake::{
    FilteredSpeculation, GroundReceipt, GroundedClaim, SlotAddress, SlotMergeEvent, SlotSplitEvent,
};
use crate::mention::{
    DecisionId, EntityId, EntityType, EventId, ExternalKey, Mention, MentionId, RawClaim, ScopeId,
    TimeInterval, Timestamp,
};
use crate::ports::{
    CandidateProfile, LexicalPairScorer, LexicalPredicateMatcher, MentionExtractor, PairScorer,
    PredicateMatcher, normalize_surface,
};
use crate::predicate::{
    AttributeSpec, DEFAULT_EDC_THRESHOLD, PredicateError, canonicalize_predicate, evaluate_polarity,
};
use crate::store::{EntityRecord, GroundStore, StoreError};
use crate::temporal::{TemporalError, anchor_temporal};

/// Unified error type returned by [`GroundEngine`] operations.
#[derive(Debug, Error)]
pub enum GroundError {
    /// Persistence error from the configured [`GroundStore`].
    #[error(transparent)]
    Store(#[from] StoreError),
    /// Invalid or non-positive cost profile.
    #[error(transparent)]
    CostProfile(#[from] CostProfileError),
    /// Correlation clustering constraint or split validation error.
    #[error(transparent)]
    Cluster(#[from] ClusterError),
    /// Attribute schema or cardinality lock conflict.
    #[error(transparent)]
    Predicate(#[from] PredicateError),
    /// Unrecognized or invalid UTC temporal expression.
    #[error(transparent)]
    Temporal(#[from] TemporalError),
    /// Referenced entity ID was not found in `scope`.
    #[error("entity '{id}' not found in scope '{scope}'")]
    EntityNotFound {
        /// Multi-tenant scope.
        scope: ScopeId,
        /// Missing entity ID.
        id: EntityId,
    },
    /// Referenced decision ID was not found in `scope`.
    #[error("decision '{id}' not found in scope '{scope}'")]
    DecisionNotFound {
        /// Multi-tenant scope.
        scope: ScopeId,
        /// Missing decision ID.
        id: DecisionId,
    },
    /// Claim referenced a mention not yet present in `scope`.
    #[error("claim '{claim_id}' references unknown mention '{mention_id}' in scope '{scope}'")]
    UnknownClaimMention {
        /// Multi-tenant scope.
        scope: ScopeId,
        /// Raw claim ID.
        claim_id: String,
        /// Unresolved subject mention ID.
        mention_id: MentionId,
    },
    /// Feedback was already submitted for this decision receipt.
    #[error("feedback already recorded for decision '{id}' in scope '{scope}'")]
    DuplicateFeedback {
        /// Multi-tenant scope.
        scope: ScopeId,
        /// Decision receipt ID.
        id: DecisionId,
    },
}

/// Scoped batch of raw mentions and uncanonicalized claims handed to [`GroundEngine::ingest`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IngestBatch {
    /// Multi-tenant scope receiving the batch.
    pub scope: ScopeId,
    /// Surface mentions observed.
    pub mentions: Vec<Mention>,
    /// Uncanonicalized claims referencing those (or previously ingested) mentions.
    #[serde(default)]
    pub claims: Vec<RawClaim>,
    /// Optional cost-profile override applied to `scope` prior to gating.
    #[serde(default)]
    pub cost_profile: Option<CostProfile>,
}

impl IngestBatch {
    /// Constructs a new [`IngestBatch`] for `scope`.
    pub fn new(scope: impl Into<ScopeId>, mentions: Vec<Mention>, claims: Vec<RawClaim>) -> Self {
        Self {
            scope: scope.into(),
            mentions,
            claims,
            cost_profile: None,
        }
    }

    /// Overrides the scope's [`CostProfile`] for this batch and subsequent calls.
    #[must_use]
    pub fn with_cost_profile(mut self, profile: CostProfile) -> Self {
        self.cost_profile = Some(profile);
        self
    }
}

/// Result returned by [`GroundEngine::record_feedback`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeedbackReceipt {
    /// Updated [`DecisionReceipt`] carrying the feedback label.
    pub decision: DecisionReceipt,
    /// Updated scope calibration metrics and active thresholds.
    pub calibration: CalibrationReport,
    /// Optional automatic merge triggered when a `Defer` decision was confirmed (`true_same_entity = true`).
    pub resolved_merge: Option<SlotMergeEvent>,
}

/// Entity lookup summary returned by [`GroundEngine::lookup`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LookupResult {
    /// Matching canonical entities in `scope`.
    pub entities: Vec<EntityRecord>,
    /// Grounded claims attached to those entities.
    pub claims: Vec<GroundedClaim>,
    /// Raw surface mentions attached to those entities.
    pub mentions: Vec<Mention>,
}

/// Complete diagnostic snapshot of a scope returned by [`GroundEngine::inspect`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScopeInspection {
    /// Multi-tenant scope inspected.
    pub scope: ScopeId,
    /// All canonical entities in `scope`.
    pub entities: Vec<EntityRecord>,
    /// Live canonical attributes in `scope`.
    pub attributes: Vec<AttributeSpec>,
    /// Calibration metrics, cost profile, and active gate cutoffs.
    pub calibration: CalibrationReport,
    /// Number of mentions tracked in the `AliasGraph`.
    pub mention_count: usize,
    /// Number of `Must-Link` mention pairs.
    pub must_link_count: usize,
    /// Number of permanent mention-level `Cannot-Link` pairs.
    pub cannot_link_count: usize,
    /// Number of permanent entity-level `Cannot-Link` walls.
    pub entity_cannot_link_count: usize,
    /// Total entity-resolution decisions recorded.
    pub decision_count: usize,
    /// Total grounded claims emitted.
    pub grounded_claim_count: usize,
    /// Recorded cluster merge events.
    pub merge_events: Vec<SlotMergeEvent>,
    /// Recorded reversible cluster split events.
    pub split_events: Vec<SlotSplitEvent>,
}

/// Unified zero-I/O grounding engine parameterized over storage (`S`),
/// pair scoring (`P`), and EDC predicate matching (`M`).
pub struct GroundEngine<S, P = LexicalPairScorer, M = LexicalPredicateMatcher> {
    store: S,
    scorer: P,
    matcher: M,
    graph_config: GraphConfig,
    edc_threshold: f64,
}

impl<S, P, M> std::fmt::Debug for GroundEngine<S, P, M>
where
    S: std::fmt::Debug,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GroundEngine")
            .field("store", &self.store)
            .field("graph_config", &self.graph_config)
            .field("edc_threshold", &self.edc_threshold)
            .finish_non_exhaustive()
    }
}

impl<S: GroundStore> GroundEngine<S, LexicalPairScorer, LexicalPredicateMatcher> {
    /// Builds a [`GroundEngine`] with offline zero-I/O lexical baseline ports.
    pub fn with_defaults(store: S) -> Self {
        Self::with_ports(
            store,
            LexicalPairScorer::new(),
            LexicalPredicateMatcher::new(),
        )
    }
}

impl<S: GroundStore, P: PairScorer, M: PredicateMatcher> GroundEngine<S, P, M> {
    /// Builds a [`GroundEngine`] with custom hexagonal ports.
    pub fn with_ports(store: S, scorer: P, matcher: M) -> Self {
        Self {
            store,
            scorer,
            matcher,
            graph_config: GraphConfig::default(),
            edc_threshold: DEFAULT_EDC_THRESHOLD,
        }
    }

    /// Overrides the graph blending configuration.
    #[must_use]
    pub const fn with_graph_config(mut self, config: GraphConfig) -> Self {
        self.graph_config = config;
        self
    }

    /// Overrides the EDC semantic + domain acceptance threshold (`default = 0.65`).
    #[must_use]
    pub const fn with_edc_threshold(mut self, threshold: f64) -> Self {
        self.edc_threshold = threshold.clamp(0.0, 1.0);
        self
    }

    /// Borrows the underlying store.
    pub const fn store(&self) -> &S {
        &self.store
    }

    /// Mutably borrows the underlying store.
    pub const fn store_mut(&mut self) -> &mut S {
        &mut self.store
    }

    /// Registers a canonical attribute in `scope`, enforcing cardinality lock.
    ///
    /// # Errors
    ///
    /// Returns [`GroundError::Predicate`] if `spec.key` already exists with a
    /// conflicting [`Cardinality`](crate::mention::Cardinality).
    pub fn register_attribute(
        &mut self,
        scope: &ScopeId,
        spec: AttributeSpec,
    ) -> Result<(), GroundError> {
        let mut reg = self.store.load_attribute_registry(scope)?;
        reg.register(spec)?;
        self.store.save_attribute_registry(scope, &reg)?;
        Ok(())
    }

    /// Sets the active [`CostProfile`] for `scope`.
    ///
    /// # Errors
    ///
    /// Returns [`GroundError::CostProfile`] if any cost component is non-positive or non-finite.
    pub fn set_cost_profile(
        &mut self,
        scope: &ScopeId,
        profile: &CostProfile,
    ) -> Result<(), GroundError> {
        profile.validate()?;
        self.store.save_cost_profile(scope, profile)?;
        Ok(())
    }

    /// Runs a [`MentionExtractor`] over raw text and ingests the extracted batch.
    ///
    /// # Errors
    ///
    /// Propagates any error from [`GroundEngine::ingest`].
    pub fn ingest_text(
        &mut self,
        scope: &ScopeId,
        extractor: &dyn MentionExtractor,
        text: &str,
        observed_at: Timestamp,
        source_ref: &str,
    ) -> Result<GroundReceipt, GroundError> {
        let (mentions, claims) = extractor.extract(scope, text, observed_at, source_ref);
        self.ingest(IngestBatch::new(scope.clone(), mentions, claims))
    }

    /// Ingests a batch of raw mentions and claims inside `batch.scope`.
    ///
    /// # Errors
    ///
    /// Returns [`GroundError`] if a duplicate mention ID appears, an entity
    /// constraint is violated, a claim references an unknown mention, or a
    /// temporal expression fails validation.
    #[expect(clippy::too_many_lines)]
    pub fn ingest(&mut self, batch: IngestBatch) -> Result<GroundReceipt, GroundError> {
        let scope = batch.scope.clone();
        if let Some(profile) = batch.cost_profile {
            profile.validate()?;
            self.store.save_cost_profile(&scope, &profile)?;
        }

        let mut alias_graph = self.store.load_alias_graph(&scope)?;
        let mut context_graph = self.store.load_context_graph(&scope)?;
        let mut registry = self.store.load_attribute_registry(&scope)?;
        let cost_profile = self.store.load_cost_profile(&scope)?;
        let calibration = self.store.load_calibration(&scope)?;

        let mut receipt = GroundReceipt {
            scope: scope.clone(),
            decisions: Vec::new(),
            grounded_claims: Vec::new(),
            filtered_speculations: Vec::new(),
            merge_events: Vec::new(),
            split_events: Vec::new(),
            deferred_mentions: Vec::new(),
        };

        for mention in batch.mentions {
            if alias_graph.mentions.contains_key(&mention.id) {
                return Err(StoreError::DuplicateMention {
                    scope: scope.clone(),
                    mention_id: mention.id,
                }
                .into());
            }

            let entities = self.store.list_entities(&scope)?;
            let decision = self.ground_single_mention(
                &scope,
                &mention,
                &entities,
                &mut alias_graph,
                &mut context_graph,
                &cost_profile,
                &calibration,
                &mut receipt,
            )?;

            self.store.append_decision(decision.clone())?;
            if matches!(decision.decision, GateDecision::Defer { .. }) {
                receipt.deferred_mentions.push(mention.id.clone());
            }
            receipt.decisions.push(decision);
        }

        // Persist graph mutations before grounding claims so every claim sees updated clusters.
        validate_constraints(&alias_graph)?;
        self.store.save_alias_graph(&scope, &alias_graph)?;
        self.store.save_context_graph(&scope, &context_graph)?;

        for raw_claim in batch.claims {
            let Some(subject_entity_id) = alias_graph
                .assignments
                .get(&raw_claim.subject_mention_id)
                .cloned()
            else {
                return Err(GroundError::UnknownClaimMention {
                    scope: scope.clone(),
                    claim_id: raw_claim.id,
                    mention_id: raw_claim.subject_mention_id,
                });
            };

            let Some(mut subject_entity) = self.store.load_entity(&scope, &subject_entity_id)?
            else {
                return Err(GroundError::EntityNotFound {
                    scope: scope.clone(),
                    id: subject_entity_id,
                });
            };

            // Connect object mention / literal into the ContextGraph for future tie-breaking.
            let subj_node = entity_node_key(&subject_entity.id);
            if let Some(obj_mid) = &raw_claim.object_mention_id
                && let Some(obj_eid) = alias_graph.assignments.get(obj_mid)
            {
                context_graph.add_edge(&subj_node, &entity_node_key(obj_eid), 1.0);
            } else if !raw_claim.object_value.trim().is_empty() {
                let obj_node = format!("val:{}", normalize_node_key(&raw_claim.object_value));
                context_graph.add_edge(&subj_node, &obj_node, 0.75);
            }

            // Epistemic polarity gate: drop Speculate cleanly without mutating state.
            let Some(action) = evaluate_polarity(raw_claim.polarity) else {
                receipt.filtered_speculations.push(FilteredSpeculation {
                    raw_claim_id: raw_claim.id,
                    entity: subject_entity.id,
                    raw_predicate: raw_claim.raw_predicate,
                    value: raw_claim.object_value,
                    reason: "filtered Speculate polarity claim prior to downstream emission"
                        .to_owned(),
                });
                continue;
            };

            // EDC (Extract -> Define -> Canonicalize) + live cardinality lock.
            let edc = canonicalize_predicate(
                &raw_claim,
                subject_entity.entity_type,
                &mut registry,
                &self.matcher,
                self.edc_threshold,
            );

            // Deterministic UTC temporal anchoring.
            let interval = match &raw_claim.temporal {
                Some(expr) => anchor_temporal(expr, raw_claim.observed_at)?,
                None => TimeInterval::open_from(raw_claim.observed_at),
            };

            let slot = SlotAddress::new(
                scope.clone(),
                subject_entity.id.clone(),
                edc.attribute,
                edc.cardinality,
            );
            subject_entity.active_slots.insert(slot.clone());
            subject_entity.updated_at = raw_claim.observed_at.max(subject_entity.updated_at);
            self.store.save_entity(subject_entity)?;

            let grounded = GroundedClaim {
                claim_id: raw_claim.id,
                slot,
                action,
                value: raw_claim.object_value,
                valid_from: interval.start,
                valid_until: interval.end,
                observed_at: raw_claim.observed_at,
                authority: raw_claim.authority,
                confidence: raw_claim.confidence.clamp(0.01, 1.0),
                source_mention_id: raw_claim.subject_mention_id,
                source_ref: raw_claim.source_ref,
                canonical_definition: edc.definition,
            };

            self.store.append_grounded_claim(&scope, grounded.clone())?;
            receipt.grounded_claims.push(grounded);
        }

        self.store.save_attribute_registry(&scope, &registry)?;
        self.store.save_context_graph(&scope, &context_graph)?;
        Ok(receipt)
    }

    #[expect(clippy::too_many_arguments, clippy::too_many_lines)]
    fn ground_single_mention(
        &mut self,
        scope: &ScopeId,
        mention: &Mention,
        entities: &[EntityRecord],
        alias_graph: &mut AliasGraph,
        context_graph: &mut ContextGraph,
        cost_profile: &CostProfile,
        calibration: &CalibrationState,
        receipt: &mut GroundReceipt,
    ) -> Result<DecisionReceipt, GroundError> {
        let seq = self.store.next_sequence(scope)?;
        let decision_id = DecisionId::new(format!("dec-{seq}"));
        alias_graph
            .mentions
            .insert(mention.id.clone(), mention.clone());

        // Stage 0 deterministic fast-path via ExternalKey & EntityType.
        let stage0 = evaluate_stage0(mention, entities);

        // Immediately record permanent mention-level Cannot-Link walls for Stage 0 conflicts.
        let mut stage0_blocked_entities = BTreeSet::new();
        for (blocked_eid, _) in &stage0.cannot_link_targets {
            stage0_blocked_entities.insert(blocked_eid.clone());
            if let Some(ent) = entities.iter().find(|e| &e.id == blocked_eid) {
                for other_mid in &ent.mention_ids {
                    alias_graph.add_cannot_link(mention.id.clone(), other_mid.clone());
                }
            }
        }

        let valid_stage0_targets: Vec<EntityId> = stage0
            .must_link_targets
            .iter()
            .map(|(eid, _)| eid.clone())
            .filter(|eid| {
                !stage0_blocked_entities.contains(eid)
                    && !alias_graph.mention_cannot_link_entity(&mention.id, eid)
            })
            .collect();

        if let Some(first_eid) = valid_stage0_targets.first() {
            let mut survivor_id = first_eid.clone();
            // Deduplicate and merge compatible Stage 0 target clusters if safe.
            for other_eid in valid_stage0_targets.iter().skip(1) {
                if other_eid != &survivor_id
                    && !alias_graph.entities_cannot_link(&survivor_id, other_eid)
                    && let (Some(absorbed), Some(surviving)) = (
                        self.store.load_entity(scope, other_eid)?,
                        self.store.load_entity(scope, &survivor_id)?,
                    )
                    && let Ok(plan) = plan_merge(
                        scope,
                        &absorbed,
                        &surviving,
                        alias_graph,
                        EventId::new(format!("evt-merge-{}", self.store.next_sequence(scope)?)),
                        "Stage 0 shared ExternalKey unification",
                        mention.observed_at,
                    )
                {
                    let moved =
                        self.apply_merge_plan(scope, &plan.event, alias_graph, context_graph)?;
                    receipt.merge_events.push(moved);
                    survivor_id = plan.event.surviving_entity;
                }
            }

            let mut target = self
                .store
                .load_entity(scope, &survivor_id)?
                .ok_or_else(|| GroundError::EntityNotFound {
                    scope: scope.clone(),
                    id: survivor_id.clone(),
                })?;
            attach_mention_to_entity(
                &mut target,
                mention,
                alias_graph,
                context_graph,
                5.0,
                EdgeSource::Stage0ExternalKey,
                true,
            );
            self.store.save_entity(target.clone())?;

            // If this attachment surfaced a late exclusive ExternalKey or EntityType clash
            // against unkeyed earlier cluster members, split automatically!
            let cluster_mentions: Vec<Mention> = target
                .mention_ids
                .iter()
                .filter_map(|id| alias_graph.mentions.get(id).cloned())
                .collect();
            if let Some(conflict) = detect_internal_cluster_conflict(&target, &cluster_mentions) {
                let split_seq = self.store.next_sequence(scope)?;
                let new_eid = EntityId::new(format!("ent-{split_seq}"));
                let ev_id = EventId::new(format!("evt-split-{split_seq}"));
                if let Ok(plan) = plan_split_by_mentions(
                    scope,
                    &target,
                    new_eid,
                    &conflict.conflicting_mentions,
                    alias_graph,
                    ev_id,
                    format!("automatic Stage 0 cluster split: {:?}", conflict.conflict),
                    mention.observed_at,
                ) {
                    let split_ev = self.apply_split_plan(
                        scope,
                        &plan,
                        alias_graph,
                        context_graph,
                        mention.observed_at,
                    )?;
                    receipt.split_events.push(split_ev);
                }
            }

            let assigned_entity = alias_graph
                .assignments
                .get(&mention.id)
                .cloned()
                .unwrap_or(survivor_id);
            let thresholds = compute_thresholds(cost_profile);
            return Ok(DecisionReceipt {
                id: decision_id,
                scope: scope.clone(),
                mention_id: mention.id.clone(),
                candidate_entity: Some(assigned_entity.clone()),
                stage: ResolutionStage::Stage0ExternalKey,
                raw_probability: 1.0,
                calibrated_probability: 1.0,
                decision: GateDecision::Link {
                    target_entity: assigned_entity,
                },
                thresholds,
                cost_profile: cost_profile.clone(),
                scorer_invoked: false,
                timestamp: mention.observed_at,
                feedback: None,
            });
        }

        // Stage 1: Blocking + Dual-Graph Context Disambiguation + Calibrated 3-Way Gate.
        let mut blocked = stage0_blocked_entities;
        for entity in entities {
            if alias_graph.mention_cannot_link_entity(&mention.id, &entity.id) {
                blocked.insert(entity.id.clone());
            }
        }

        let candidates = blocking_candidates(mention, entities, context_graph, &blocked);
        let m_neighbors: BTreeSet<String> = mention
            .context_neighbors
            .iter()
            .map(|e| normalize_node_key(&e.neighbor))
            .collect();

        let mut best: Option<(EntityId, f64, f64)> = None;
        let mut scorer_invoked = false;

        for cid in candidates {
            let Some(entity) = entities.iter().find(|e| e.id == cid) else {
                continue;
            };
            let profile = build_candidate_profile(entity, alias_graph, context_graph);
            let pair_score = self.scorer.score_pair(mention, &profile);
            scorer_invoked = true;
            let breakdown = score_context_similarity(
                context_graph,
                &m_neighbors,
                &profile.context_neighbors,
                pair_score.text_similarity,
                &self.graph_config,
            );
            let raw_p = breakdown.blended_score.clamp(0.0, 1.0);
            let cal_p = calibration.calibrate(raw_p);

            let replace = best.as_ref().is_none_or(|(_, _, cur_cal)| cal_p > *cur_cal);
            if replace {
                best = Some((cid, raw_p, cal_p));
            }
        }

        let (best_cand, raw_p, cal_p) = match best {
            Some((eid, rp, cp)) => (Some(eid), rp, cp),
            None => (None, 0.0, 0.0),
        };

        let (decision, thresholds) = evaluate_gate(cal_p, best_cand.clone(), cost_profile);
        match &decision {
            GateDecision::Link { target_entity } => {
                let mut target =
                    self.store
                        .load_entity(scope, target_entity)?
                        .ok_or_else(|| GroundError::EntityNotFound {
                            scope: scope.clone(),
                            id: target_entity.clone(),
                        })?;
                target.provisional = false;
                let edge_w = (2.0 * cal_p).clamp(0.5, 4.0);
                attach_mention_to_entity(
                    &mut target,
                    mention,
                    alias_graph,
                    context_graph,
                    edge_w,
                    EdgeSource::BayesGate,
                    false,
                );
                self.store.save_entity(target)?;
            }
            GateDecision::Defer { .. } => {
                let ent_seq = self.store.next_sequence(scope)?;
                let eid = EntityId::new(format!("ent-{ent_seq}"));
                let mut rec = EntityRecord::new(
                    eid,
                    scope.clone(),
                    mention.surface.clone(),
                    mention.entity_type,
                    true,
                    mention.observed_at,
                );
                attach_mention_to_entity(
                    &mut rec,
                    mention,
                    alias_graph,
                    context_graph,
                    0.5,
                    EdgeSource::BayesGate,
                    false,
                );
                self.store.save_entity(rec)?;
            }
            GateDecision::SpawnNew => {
                let ent_seq = self.store.next_sequence(scope)?;
                let eid = EntityId::new(format!("ent-{ent_seq}"));
                let mut rec = EntityRecord::new(
                    eid,
                    scope.clone(),
                    mention.surface.clone(),
                    mention.entity_type,
                    false,
                    mention.observed_at,
                );
                attach_mention_to_entity(
                    &mut rec,
                    mention,
                    alias_graph,
                    context_graph,
                    1.0,
                    EdgeSource::BayesGate,
                    false,
                );
                self.store.save_entity(rec)?;
            }
        }

        Ok(DecisionReceipt {
            id: decision_id,
            scope: scope.clone(),
            mention_id: mention.id.clone(),
            candidate_entity: best_cand,
            stage: ResolutionStage::Stage1BayesGate,
            raw_probability: raw_p,
            calibrated_probability: cal_p,
            decision,
            thresholds,
            cost_profile: cost_profile.clone(),
            scorer_invoked,
            timestamp: mention.observed_at,
            feedback: None,
        })
    }

    /// Merges `absorbed_id` into `surviving_id` inside `scope` while checking
    /// `Cannot-Link` walls, `EntityType` compatibility, and exclusive `ExternalKey`s.
    ///
    /// # Errors
    ///
    /// Returns [`GroundError::EntityNotFound`] or [`GroundError::Cluster`].
    pub fn merge(
        &mut self,
        scope: &ScopeId,
        absorbed_id: &EntityId,
        surviving_id: &EntityId,
        reason: impl Into<String>,
        occurred_at: Timestamp,
    ) -> Result<SlotMergeEvent, GroundError> {
        let absorbed = self.store.load_entity(scope, absorbed_id)?.ok_or_else(|| {
            GroundError::EntityNotFound {
                scope: scope.clone(),
                id: absorbed_id.clone(),
            }
        })?;
        let surviving = self
            .store
            .load_entity(scope, surviving_id)?
            .ok_or_else(|| GroundError::EntityNotFound {
                scope: scope.clone(),
                id: surviving_id.clone(),
            })?;

        let mut alias_graph = self.store.load_alias_graph(scope)?;
        let mut context_graph = self.store.load_context_graph(scope)?;
        let seq = self.store.next_sequence(scope)?;
        let event_id = EventId::new(format!("evt-merge-{seq}"));
        let plan = plan_merge(
            scope,
            &absorbed,
            &surviving,
            &alias_graph,
            event_id,
            reason,
            occurred_at,
        )?;

        let event =
            self.apply_merge_plan(scope, &plan.event, &mut alias_graph, &mut context_graph)?;
        validate_constraints(&alias_graph)?;
        self.store.save_alias_graph(scope, &alias_graph)?;
        self.store.save_context_graph(scope, &context_graph)?;
        self.store.append_merge_event(event.clone())?;
        Ok(event)
    }

    /// Attaches a late [`ExternalKey`] onto an existing mention inside `scope`,
    /// automatically triggering a reversible cluster split and injecting
    /// permanent `Cannot-Link` walls if the key contradicts another member of the
    /// same entity cluster.
    ///
    /// # Errors
    ///
    /// Returns [`GroundError::Store`], [`GroundError::EntityNotFound`], or
    /// [`GroundError::Cluster`] if persistence or splitting fails.
    pub fn attach_external_key(
        &mut self,
        scope: &ScopeId,
        mention_id: &MentionId,
        key: ExternalKey,
        occurred_at: Timestamp,
    ) -> Result<Option<SlotSplitEvent>, GroundError> {
        let mut alias_graph = self.store.load_alias_graph(scope)?;
        let Some(mention) = alias_graph.mentions.get_mut(mention_id) else {
            return Err(StoreError::NotFound {
                scope: scope.clone(),
                detail: format!("mention '{mention_id}'"),
            }
            .into());
        };
        let pair = key.normalized_pair();
        if !mention
            .external_keys
            .iter()
            .any(|k| k.normalized_pair() == pair)
        {
            mention.external_keys.push(key.clone());
        }

        let Some(entity_id) = alias_graph.assignments.get(mention_id).cloned() else {
            self.store.save_alias_graph(scope, &alias_graph)?;
            return Ok(None);
        };
        let mut entity = self.store.load_entity(scope, &entity_id)?.ok_or_else(|| {
            GroundError::EntityNotFound {
                scope: scope.clone(),
                id: entity_id.clone(),
            }
        })?;
        merge_external_keys(&mut entity.external_keys, &[key]);
        entity.updated_at = occurred_at.max(entity.updated_at);
        self.store.save_entity(entity.clone())?;

        let cluster_mentions: Vec<Mention> = entity
            .mention_ids
            .iter()
            .filter_map(|id| alias_graph.mentions.get(id).cloned())
            .collect();
        let mut split_event = None;
        if let Some(conflict) = detect_internal_cluster_conflict(&entity, &cluster_mentions) {
            let mut context_graph = self.store.load_context_graph(scope)?;
            let split_seq = self.store.next_sequence(scope)?;
            let new_eid = EntityId::new(format!("ent-{split_seq}"));
            let ev_id = EventId::new(format!("evt-split-{split_seq}"));
            let plan = plan_split_by_mentions(
                scope,
                &entity,
                new_eid,
                &conflict.conflicting_mentions,
                &alias_graph,
                ev_id,
                format!("automatic Stage 0 cluster split: {:?}", conflict.conflict),
                occurred_at,
            )?;
            let ev = self.apply_split_plan(
                scope,
                &plan,
                &mut alias_graph,
                &mut context_graph,
                occurred_at,
            )?;
            validate_constraints(&alias_graph)?;
            self.store.save_context_graph(scope, &context_graph)?;
            self.store.append_split_event(ev.clone())?;
            split_event = Some(ev);
        }

        self.store.save_alias_graph(scope, &alias_graph)?;
        Ok(split_event)
    }

    /// Splits explicit `move_mentions` out of `source_id` into a newly allocated
    /// entity, adding permanent `Cannot-Link` walls across the cut.
    ///
    /// # Errors
    ///
    /// Returns [`GroundError::EntityNotFound`] or [`GroundError::Cluster`].
    pub fn split_by_mentions(
        &mut self,
        scope: &ScopeId,
        source_id: &EntityId,
        move_mentions: &[MentionId],
        reason: impl Into<String>,
        occurred_at: Timestamp,
    ) -> Result<SlotSplitEvent, GroundError> {
        let source = self.store.load_entity(scope, source_id)?.ok_or_else(|| {
            GroundError::EntityNotFound {
                scope: scope.clone(),
                id: source_id.clone(),
            }
        })?;
        let mut alias_graph = self.store.load_alias_graph(scope)?;
        let mut context_graph = self.store.load_context_graph(scope)?;
        let seq = self.store.next_sequence(scope)?;
        let new_entity_id = EntityId::new(format!("ent-{seq}"));
        let event_id = EventId::new(format!("evt-split-{seq}"));

        let plan = plan_split_by_mentions(
            scope,
            &source,
            new_entity_id,
            move_mentions,
            &alias_graph,
            event_id,
            reason,
            occurred_at,
        )?;

        let event = self.apply_split_plan(
            scope,
            &plan,
            &mut alias_graph,
            &mut context_graph,
            occurred_at,
        )?;
        validate_constraints(&alias_graph)?;
        self.store.save_alias_graph(scope, &alias_graph)?;
        self.store.save_context_graph(scope, &context_graph)?;
        self.store.append_split_event(event.clone())?;
        Ok(event)
    }

    /// Splits a polluted cluster using natural-language `keep_phrases` and
    /// `split_phrases`, invoking `PairScorer` only on un-scored prose mentions
    /// and exposing indecisive mentions as `ambiguous_mentions`.
    ///
    /// # Errors
    ///
    /// Returns [`GroundError::EntityNotFound`] or [`GroundError::Cluster`].
    pub fn split_by_phrases(
        &mut self,
        scope: &ScopeId,
        source_id: &EntityId,
        keep_phrases: &[String],
        split_phrases: &[String],
        reason: impl Into<String>,
        occurred_at: Timestamp,
    ) -> Result<SlotSplitEvent, GroundError> {
        let source = self.store.load_entity(scope, source_id)?.ok_or_else(|| {
            GroundError::EntityNotFound {
                scope: scope.clone(),
                id: source_id.clone(),
            }
        })?;
        let mut alias_graph = self.store.load_alias_graph(scope)?;
        let mut context_graph = self.store.load_context_graph(scope)?;
        let cost_profile = self.store.load_cost_profile(scope)?;
        let seq = self.store.next_sequence(scope)?;
        let new_entity_id = EntityId::new(format!("ent-{seq}"));
        let event_id = EventId::new(format!("evt-split-{seq}"));

        let plan = plan_split_by_phrases(
            scope,
            &source,
            new_entity_id,
            keep_phrases,
            split_phrases,
            &alias_graph,
            &self.scorer,
            &cost_profile,
            event_id,
            reason,
            occurred_at,
        )?;

        let event = self.apply_split_plan(
            scope,
            &plan,
            &mut alias_graph,
            &mut context_graph,
            occurred_at,
        )?;
        validate_constraints(&alias_graph)?;
        self.store.save_alias_graph(scope, &alias_graph)?;
        self.store.save_context_graph(scope, &context_graph)?;
        self.store.append_split_event(event.clone())?;
        Ok(event)
    }

    /// Records ground-truth feedback on a persisted [`DecisionReceipt`],
    /// updating ECE calibration bins, Platt parameters, and cost thresholds.
    ///
    /// When the decision was `Defer { candidate_entity: Some(cand) }`, positive
    /// feedback (`true_same_entity = true`) merges the provisional cluster into
    /// `cand`, while negative feedback (`false`) installs a permanent `Cannot-Link`
    /// wall against `cand`.
    ///
    /// # Errors
    ///
    /// Returns [`GroundError::DecisionNotFound`] or [`GroundError::DuplicateFeedback`].
    pub fn record_feedback(
        &mut self,
        scope: &ScopeId,
        decision_id: &DecisionId,
        outcome: FeedbackOutcome,
        occurred_at: Timestamp,
    ) -> Result<FeedbackReceipt, GroundError> {
        let mut receipt = self
            .store
            .load_decision(scope, decision_id)?
            .ok_or_else(|| GroundError::DecisionNotFound {
                scope: scope.clone(),
                id: decision_id.clone(),
            })?;
        if receipt.feedback.is_some() {
            return Err(GroundError::DuplicateFeedback {
                scope: scope.clone(),
                id: decision_id.clone(),
            });
        }

        let mut cost_profile = self.store.load_cost_profile(scope)?;
        let mut calibration = self.store.load_calibration(scope)?;
        calibration.update(&receipt, &outcome, &mut cost_profile);
        let is_same = outcome.true_same_entity;
        receipt.feedback = Some(outcome);

        self.store.update_decision(receipt.clone())?;
        self.store.save_calibration(scope, &calibration)?;
        self.store.save_cost_profile(scope, &cost_profile)?;

        let mut resolved_merge = None;
        if let GateDecision::Defer {
            candidate_entity: Some(cand_eid),
        } = &receipt.decision
        {
            let mut alias_graph = self.store.load_alias_graph(scope)?;
            if let Some(cur_eid) = alias_graph.assignments.get(&receipt.mention_id).cloned()
                && cur_eid != *cand_eid
            {
                if is_same {
                    if let (Some(absorbed), Some(surviving)) = (
                        self.store.load_entity(scope, &cur_eid)?,
                        self.store.load_entity(scope, cand_eid)?,
                    ) {
                        let seq = self.store.next_sequence(scope)?;
                        let mut context_graph = self.store.load_context_graph(scope)?;
                        if let Ok(plan) = plan_merge(
                            scope,
                            &absorbed,
                            &surviving,
                            &alias_graph,
                            EventId::new(format!("evt-merge-{seq}")),
                            "resolved Defer via confirmed feedback",
                            occurred_at,
                        ) {
                            let ev = self.apply_merge_plan(
                                scope,
                                &plan.event,
                                &mut alias_graph,
                                &mut context_graph,
                            )?;
                            self.store.save_alias_graph(scope, &alias_graph)?;
                            self.store.save_context_graph(scope, &context_graph)?;
                            self.store.append_merge_event(ev.clone())?;
                            resolved_merge = Some(ev);
                        }
                    }
                } else {
                    alias_graph.add_entity_cannot_link(cur_eid.clone(), cand_eid.clone());
                    if let Some(mut ent) = self.store.load_entity(scope, &cur_eid)? {
                        ent.provisional = false;
                        self.store.save_entity(ent)?;
                    }
                    self.store.save_alias_graph(scope, &alias_graph)?;
                }
            }
        }

        let thresholds = compute_thresholds(&cost_profile);
        let report = CalibrationReport {
            total_feedback: calibration.total_feedback,
            raw_ece: calibration.raw_ece(),
            calibrated_ece: calibration.calibrated_ece(),
            temperature: calibration.temperature,
            bias: calibration.bias,
            cost_profile,
            thresholds,
        };

        Ok(FeedbackReceipt {
            decision: receipt,
            calibration: report,
            resolved_merge,
        })
    }

    /// Looks up canonical entities matching `query` by entity ID, canonical name,
    /// alias, or external key value inside `scope`.
    ///
    /// # Errors
    ///
    /// Returns [`GroundError::Store`] if loading fails.
    pub fn lookup(&self, scope: &ScopeId, query: &str) -> Result<LookupResult, GroundError> {
        let q_norm = normalize_surface(query);
        let q_raw_lower = query.trim().to_ascii_lowercase();
        let all_entities = self.store.list_entities(scope)?;
        let alias_graph = self.store.load_alias_graph(scope)?;
        let all_claims = self.store.list_grounded_claims(scope)?;

        let matched_entities: Vec<EntityRecord> = all_entities
            .into_iter()
            .filter(|e| {
                if q_norm.is_empty() {
                    return true;
                }
                e.id.as_str().to_ascii_lowercase() == q_raw_lower
                    || normalize_surface(&e.canonical_name).contains(&q_norm)
                    || e.aliases
                        .iter()
                        .any(|a| normalize_surface(a).contains(&q_norm))
                    || e.external_keys.iter().any(|k| {
                        k.normalized_value() == q_raw_lower
                            || format!("{}:{}", k.normalized_kind(), k.normalized_value())
                                == q_raw_lower
                    })
            })
            .collect();

        let matched_ids: BTreeSet<EntityId> =
            matched_entities.iter().map(|e| e.id.clone()).collect();
        let claims = all_claims
            .into_iter()
            .filter(|c| matched_ids.contains(&c.slot.entity))
            .collect();
        let mut mentions = Vec::new();
        for ent in &matched_entities {
            for mid in &ent.mention_ids {
                if let Some(m) = alias_graph.mentions.get(mid) {
                    mentions.push(m.clone());
                }
            }
        }

        Ok(LookupResult {
            entities: matched_entities,
            claims,
            mentions,
        })
    }

    /// Inspects the complete grounding state of `scope`.
    ///
    /// # Errors
    ///
    /// Returns [`GroundError::Store`] if loading fails.
    pub fn inspect(&self, scope: &ScopeId) -> Result<ScopeInspection, GroundError> {
        let entities = self.store.list_entities(scope)?;
        let registry = self.store.load_attribute_registry(scope)?;
        let cost_profile = self.store.load_cost_profile(scope)?;
        let calibration = self.store.load_calibration(scope)?;
        let alias_graph = self.store.load_alias_graph(scope)?;
        let decisions = self.store.list_decisions(scope)?;
        let claims = self.store.list_grounded_claims(scope)?;
        let merge_events = self.store.list_merge_events(scope)?;
        let split_events = self.store.list_split_events(scope)?;

        let thresholds = compute_thresholds(&cost_profile);
        Ok(ScopeInspection {
            scope: scope.clone(),
            entities,
            attributes: registry.list(),
            calibration: CalibrationReport {
                total_feedback: calibration.total_feedback,
                raw_ece: calibration.raw_ece(),
                calibrated_ece: calibration.calibrated_ece(),
                temperature: calibration.temperature,
                bias: calibration.bias,
                cost_profile,
                thresholds,
            },
            mention_count: alias_graph.mentions.len(),
            must_link_count: alias_graph.must_links.len(),
            cannot_link_count: alias_graph.cannot_links.len(),
            entity_cannot_link_count: alias_graph.entity_cannot_links.len(),
            decision_count: decisions.len(),
            grounded_claim_count: claims.len(),
            merge_events,
            split_events,
        })
    }

    fn apply_merge_plan(
        &mut self,
        scope: &ScopeId,
        event: &SlotMergeEvent,
        alias_graph: &mut AliasGraph,
        context_graph: &mut ContextGraph,
    ) -> Result<SlotMergeEvent, GroundError> {
        let absorbed = self
            .store
            .load_entity(scope, &event.absorbed_entity)?
            .ok_or_else(|| GroundError::EntityNotFound {
                scope: scope.clone(),
                id: event.absorbed_entity.clone(),
            })?;
        let mut surviving = self
            .store
            .load_entity(scope, &event.surviving_entity)?
            .ok_or_else(|| GroundError::EntityNotFound {
                scope: scope.clone(),
                id: event.surviving_entity.clone(),
            })?;

        if matches!(surviving.entity_type, EntityType::Unknown)
            && !matches!(absorbed.entity_type, EntityType::Unknown)
        {
            surviving.entity_type = absorbed.entity_type;
        }
        surviving.aliases.extend(absorbed.aliases);
        merge_external_keys(&mut surviving.external_keys, &absorbed.external_keys);
        for mid in &absorbed.mention_ids {
            surviving.mention_ids.insert(mid.clone());
            alias_graph
                .assignments
                .insert(mid.clone(), surviving.id.clone());
        }
        for slot in &absorbed.active_slots {
            let mut moved_slot = slot.clone();
            moved_slot.entity = surviving.id.clone();
            surviving.active_slots.insert(moved_slot);
        }
        surviving.provisional = false;
        surviving.updated_at = event.occurred_at.max(surviving.updated_at);

        let moved_set: BTreeSet<MentionId> = event.moved_mentions.iter().cloned().collect();
        self.store.reassign_claims_for_mentions(
            scope,
            &event.absorbed_entity,
            &event.surviving_entity,
            &moved_set,
        )?;
        context_graph.redirect_entity_node(&event.absorbed_entity, &event.surviving_entity);
        self.store.save_entity(surviving)?;
        self.store.delete_entity(scope, &event.absorbed_entity)?;

        Ok(event.clone())
    }

    fn apply_split_plan(
        &mut self,
        scope: &ScopeId,
        plan: &crate::cluster::SplitPlan,
        alias_graph: &mut AliasGraph,
        context_graph: &mut ContextGraph,
        occurred_at: Timestamp,
    ) -> Result<SlotSplitEvent, GroundError> {
        let ev = &plan.event;
        let mut source = self
            .store
            .load_entity(scope, &ev.source_entity)?
            .ok_or_else(|| GroundError::EntityNotFound {
                scope: scope.clone(),
                id: ev.source_entity.clone(),
            })?;

        let moved_set: BTreeSet<MentionId> = ev.moved_mentions.iter().cloned().collect();
        let moved_mentions: Vec<Mention> = ev
            .moved_mentions
            .iter()
            .filter_map(|id| alias_graph.mentions.get(id).cloned())
            .collect();
        let retained_mentions: Vec<Mention> = source
            .mention_ids
            .iter()
            .filter(|id| !moved_set.contains(*id))
            .filter_map(|id| alias_graph.mentions.get(id).cloned())
            .collect();

        // Rebuild source entity fields strictly from retained + ambiguous mentions.
        source.mention_ids.retain(|id| !moved_set.contains(id));
        rebuild_entity_metadata(&mut source, &retained_mentions, occurred_at);

        // Materialize new entity strictly from moved mentions.
        let (first_name, first_type) = moved_mentions.first().map_or_else(
            || (ev.new_entity.as_str().to_owned(), EntityType::Unknown),
            |m| (m.surface.clone(), m.entity_type),
        );
        let mut new_entity = EntityRecord::new(
            ev.new_entity.clone(),
            scope.clone(),
            first_name,
            first_type,
            false,
            occurred_at,
        );
        for mid in &ev.moved_mentions {
            new_entity.mention_ids.insert(mid.clone());
            alias_graph
                .assignments
                .insert(mid.clone(), ev.new_entity.clone());
        }
        rebuild_entity_metadata(&mut new_entity, &moved_mentions, occurred_at);

        // Record cross-cut edges & permanent Cannot-Link walls.
        for (m1, m2) in &plan.cannot_link_pairs {
            alias_graph.add_cannot_link(m1.clone(), m2.clone());
            alias_graph.upsert_edge(m1.clone(), m2.clone(), -5.0, EdgeSource::SplitPartition);
        }
        alias_graph.add_entity_cannot_link(ev.source_entity.clone(), ev.new_entity.clone());

        // Migrate grounded claims originating from moved mentions onto new_entity.
        let mut migrated_slots = BTreeSet::new();
        let existing_claims = self.store.list_grounded_claims(scope)?;
        for claim in &existing_claims {
            if claim.slot.entity == ev.source_entity && moved_set.contains(&claim.source_mention_id)
            {
                let mut slot = claim.slot.clone();
                slot.entity = ev.new_entity.clone();
                migrated_slots.insert(slot);
            }
        }
        new_entity.active_slots = migrated_slots;
        self.store.reassign_claims_for_mentions(
            scope,
            &ev.source_entity,
            &ev.new_entity,
            &moved_set,
        )?;

        // Refresh context edges for new entity.
        let new_node = entity_node_key(&new_entity.id);
        for m in &moved_mentions {
            for nbr in &m.context_neighbors {
                context_graph.add_edge(&new_node, &nbr.neighbor, nbr.weight);
            }
        }

        self.store.save_entity(source)?;
        self.store.save_entity(new_entity)?;
        Ok(ev.clone())
    }
}

fn attach_mention_to_entity(
    entity: &mut EntityRecord,
    mention: &Mention,
    alias_graph: &mut AliasGraph,
    context_graph: &mut ContextGraph,
    edge_weight: f64,
    source: EdgeSource,
    add_must_link: bool,
) {
    if matches!(entity.entity_type, EntityType::Unknown)
        && !matches!(mention.entity_type, EntityType::Unknown)
    {
        entity.entity_type = mention.entity_type;
    }
    entity.aliases.insert(mention.surface.clone());
    merge_external_keys(&mut entity.external_keys, &mention.external_keys);

    if let Some(anchor_mid) = entity.mention_ids.iter().next().cloned() {
        alias_graph.upsert_edge(mention.id.clone(), anchor_mid.clone(), edge_weight, source);
        if add_must_link {
            alias_graph.add_must_link(mention.id.clone(), anchor_mid);
        }
    }

    entity.mention_ids.insert(mention.id.clone());
    entity.updated_at = mention.observed_at.max(entity.updated_at);
    alias_graph
        .assignments
        .insert(mention.id.clone(), entity.id.clone());

    let ent_node = entity_node_key(&entity.id);
    for nbr in &mention.context_neighbors {
        context_graph.add_edge(&ent_node, &nbr.neighbor, nbr.weight);
    }
}

fn merge_external_keys(target: &mut Vec<ExternalKey>, incoming: &[ExternalKey]) {
    for key in incoming {
        let pair = key.normalized_pair();
        if !target.iter().any(|k| k.normalized_pair() == pair) {
            target.push(key.clone());
        }
    }
}

fn rebuild_entity_metadata(
    entity: &mut EntityRecord,
    mentions: &[Mention],
    occurred_at: Timestamp,
) {
    entity.aliases.clear();
    entity.external_keys.clear();
    let mut concrete_type = EntityType::Unknown;
    for (idx, m) in mentions.iter().enumerate() {
        if idx == 0 {
            entity.canonical_name.clone_from(&m.surface);
        }
        if matches!(concrete_type, EntityType::Unknown)
            && !matches!(m.entity_type, EntityType::Unknown)
        {
            concrete_type = m.entity_type;
        }
        entity.aliases.insert(m.surface.clone());
        merge_external_keys(&mut entity.external_keys, &m.external_keys);
    }
    if entity.aliases.is_empty() {
        entity.aliases.insert(entity.canonical_name.clone());
    }
    entity.entity_type = concrete_type;
    entity.updated_at = occurred_at.max(entity.updated_at);
}

fn build_candidate_profile(
    entity: &EntityRecord,
    alias_graph: &AliasGraph,
    context_graph: &ContextGraph,
) -> CandidateProfile {
    let mut ctx_parts = Vec::new();
    let mut ctx_neighbors = context_graph.neighbors(&entity_node_key(&entity.id));
    for mid in &entity.mention_ids {
        if let Some(m) = alias_graph.mentions.get(mid) {
            if !m.context_text.trim().is_empty() {
                ctx_parts.push(m.context_text.clone());
            }
            for nbr in &m.context_neighbors {
                ctx_neighbors.insert(normalize_node_key(&nbr.neighbor));
            }
        }
    }
    // Note: normalized surface / alias comparison stays consistent with LexicalPairScorer.
    let _ = normalize_surface(&entity.canonical_name);

    CandidateProfile {
        entity_id: entity.id.clone(),
        canonical_name: entity.canonical_name.clone(),
        entity_type: entity.entity_type,
        aliases: entity.aliases.clone(),
        external_keys: entity.external_keys.clone(),
        context_neighbors: ctx_neighbors,
        context_text: ctx_parts.join(" "),
    }
}
