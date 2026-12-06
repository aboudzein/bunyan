//! **Reversible Correlation Clustering** minimizing signed disagreement cost
//! under permanent `Must-Link` and `Cannot-Link` constraints.
//!
//! Instead of making irreversible greedy merges, `bunyan-ground` preserves the
//! full [`AliasGraph`] and minimizes correlation-clustering disagreement cost:
//!
//! `Cost(C) = sum_{w > 0, C(u) != C(v)} w + sum_{w < 0, C(u) == C(v)} |w|`
//!
//! Operators and downstream systems can safely:
//! - [`plan_merge`]: combine compatible clusters while honoring `Cannot-Link`
//!   and exclusive [`ExternalKey`](crate::mention::ExternalKey) guards.
//! - [`plan_split_by_mentions`]: cleanly extract a known mention subset and
//!   erect permanent `Cannot-Link` walls so the entities never re-merge.
//! - [`plan_split_by_phrases`]: split a polluted cluster using natural-language
//!   keep/split phrases, touching `PairScorer` **only** on un-scored prose
//!   mentions and holding indecisive middle mentions in `ambiguous_mentions` via
//!   the 3-way Bayes risk gate rather than silently guessing.

use std::collections::{BTreeMap, BTreeSet};

use thiserror::Error;

use crate::gate::{CostProfile, GateThresholds, compute_thresholds};
use crate::graph::{AliasEdge, AliasGraph, entity_node_key, ordered_mention_pair};
use crate::handshake::{SlotAddress, SlotMergeEvent, SlotSplitEvent};
use crate::mention::{EntityId, EventId, Mention, MentionId, ScopeId, Timestamp};
use crate::ports::{CandidateProfile, PairScorer, normalize_surface, tokenize};
use crate::store::EntityRecord;

/// Errors raised when planning or validating correlation-clustering mutations.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ClusterError {
    /// Two mentions joined by a hard `Must-Link` constraint landed in distinct clusters.
    #[error("must-link constraint violated between mentions '{m1}' and '{m2}'")]
    MustLinkViolation {
        /// First mention.
        m1: MentionId,
        /// Second mention.
        m2: MentionId,
    },
    /// Two mentions separated by a permanent `Cannot-Link` constraint landed in the same cluster.
    #[error("cannot-link constraint violated between mentions '{m1}' and '{m2}'")]
    CannotLinkViolation {
        /// First mention.
        m1: MentionId,
        /// Second mention.
        m2: MentionId,
    },
    /// Two entities separated by a permanent entity-level wall cannot merge.
    #[error("cannot-link wall forbids merging entities '{e1}' and '{e2}'")]
    EntityCannotLinkViolation {
        /// First entity.
        e1: EntityId,
        /// Second entity.
        e2: EntityId,
    },
    /// Split must partition mentions into two non-empty subsets.
    #[error("invalid split on '{entity}': {reason}")]
    InvalidSplit {
        /// Target entity ID.
        entity: EntityId,
        /// Explanation.
        reason: String,
    },
    /// Incompatible [`EntityType`](crate::mention::EntityType) or exclusive [`ExternalKey`](crate::mention::ExternalKey) prevented merging.
    #[error("merge rejected between '{absorbed}' and '{surviving}': {reason}")]
    IncompatibleMerge {
        /// Absorbed entity.
        absorbed: EntityId,
        /// Surviving entity.
        surviving: EntityId,
        /// Stage 0 conflict explanation.
        reason: String,
    },
}

/// Output of [`plan_merge`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MergePlan {
    /// Emitted [`SlotMergeEvent`] ready for downstream belief migration.
    pub event: SlotMergeEvent,
}

/// Output of [`plan_split_by_mentions`] or [`plan_split_by_phrases`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitPlan {
    /// Emitted [`SlotSplitEvent`] detailing retained, moved, and ambiguous mentions.
    pub event: SlotSplitEvent,
    /// Permanent mention-level `Cannot-Link` constraints to inject across the cut.
    pub cannot_link_pairs: Vec<(MentionId, MentionId)>,
}

/// Computes exact correlation-clustering disagreement cost `Cost(C)` over all
/// signed edges in `edges` for partition `assignments`.
pub fn disagreement_cost(edges: &[AliasEdge], assignments: &BTreeMap<MentionId, EntityId>) -> f64 {
    let mut cost = 0.0;
    for edge in edges {
        let Some(c1) = assignments.get(&edge.m1) else {
            continue;
        };
        let Some(c2) = assignments.get(&edge.m2) else {
            continue;
        };
        if edge.weight > 0.0 && c1 != c2 {
            cost += edge.weight;
        } else if edge.weight < 0.0 && c1 == c2 {
            cost += edge.weight.abs();
        }
    }
    cost
}

/// Computes the exact delta in disagreement cost `Cost(join) - Cost(singleton)`
/// when placing `mention_id` inside `candidate_entity`.
///
/// A negative delta means joining `candidate_entity` strictly reduces total
/// correlation-clustering disagreement cost.
pub fn merge_delta_cost(
    mention_id: &MentionId,
    candidate_entity: &EntityId,
    edges: &[AliasEdge],
    assignments: &BTreeMap<MentionId, EntityId>,
) -> f64 {
    let mut delta = 0.0;
    for edge in edges {
        let other = if &edge.m1 == mention_id {
            &edge.m2
        } else if &edge.m2 == mention_id {
            &edge.m1
        } else {
            continue;
        };
        if assignments.get(other) == Some(candidate_entity) {
            if edge.weight > 0.0 {
                // Avoid cutting a positive edge.
                delta -= edge.weight;
            } else if edge.weight < 0.0 {
                // Joining across a negative edge incurs penalty.
                delta += edge.weight.abs();
            }
        }
    }
    delta
}

/// Verifies every `Must-Link` and `Cannot-Link` invariant inside `alias_graph`.
///
/// # Errors
///
/// Returns [`ClusterError::MustLinkViolation`], [`ClusterError::CannotLinkViolation`],
/// or [`ClusterError::EntityCannotLinkViolation`] on the first broken constraint.
pub fn validate_constraints(alias_graph: &AliasGraph) -> Result<(), ClusterError> {
    for (m1, m2) in &alias_graph.must_links {
        if let (Some(c1), Some(c2)) = (
            alias_graph.assignments.get(m1),
            alias_graph.assignments.get(m2),
        ) && c1 != c2
        {
            return Err(ClusterError::MustLinkViolation {
                m1: m1.clone(),
                m2: m2.clone(),
            });
        }
    }

    for (m1, m2) in &alias_graph.cannot_links {
        if let (Some(c1), Some(c2)) = (
            alias_graph.assignments.get(m1),
            alias_graph.assignments.get(m2),
        ) && c1 == c2
        {
            return Err(ClusterError::CannotLinkViolation {
                m1: m1.clone(),
                m2: m2.clone(),
            });
        }
    }

    Ok(())
}

/// Validates and plans merging `absorbed` into `surviving` inside `scope`.
///
/// # Errors
///
/// Returns [`ClusterError::EntityCannotLinkViolation`] or
/// [`ClusterError::IncompatibleMerge`] if a hard wall, type clash, or
/// exclusive [`ExternalKey`](crate::mention::ExternalKey) conflict blocks merging.
pub fn plan_merge(
    scope: &ScopeId,
    absorbed: &EntityRecord,
    surviving: &EntityRecord,
    alias_graph: &AliasGraph,
    event_id: EventId,
    reason: impl Into<String>,
    occurred_at: Timestamp,
) -> Result<MergePlan, ClusterError> {
    if absorbed.id == surviving.id {
        return Err(ClusterError::IncompatibleMerge {
            absorbed: absorbed.id.clone(),
            surviving: surviving.id.clone(),
            reason: "cannot merge an entity with itself".to_owned(),
        });
    }

    if !absorbed.entity_type.is_compatible(surviving.entity_type) {
        return Err(ClusterError::IncompatibleMerge {
            absorbed: absorbed.id.clone(),
            surviving: surviving.id.clone(),
            reason: format!(
                "entity type clash ({} vs {})",
                absorbed.entity_type, surviving.entity_type
            ),
        });
    }

    for ka in &absorbed.external_keys {
        let (ak, av) = ka.normalized_pair();
        for ks in &surviving.external_keys {
            let (sk, sv) = ks.normalized_pair();
            if ak == sk && (ka.exclusive || ks.exclusive) && av != sv {
                return Err(ClusterError::IncompatibleMerge {
                    absorbed: absorbed.id.clone(),
                    surviving: surviving.id.clone(),
                    reason: format!("exclusive external key '{ak}' conflict ('{av}' vs '{sv}')"),
                });
            }
        }
    }

    if alias_graph.entities_cannot_link(&absorbed.id, &surviving.id) {
        return Err(ClusterError::EntityCannotLinkViolation {
            e1: absorbed.id.clone(),
            e2: surviving.id.clone(),
        });
    }

    let moved_mentions: Vec<MentionId> = absorbed.mention_ids.iter().cloned().collect();
    let affected_slots: Vec<SlotAddress> = absorbed.active_slots.iter().cloned().collect();

    Ok(MergePlan {
        event: SlotMergeEvent {
            event_id,
            scope: scope.clone(),
            absorbed_entity: absorbed.id.clone(),
            surviving_entity: surviving.id.clone(),
            moved_mentions,
            affected_slots,
            reason: reason.into(),
            occurred_at,
        },
    })
}

/// Plans an explicit reversible split moving `move_mentions` out of
/// `source_entity` into `new_entity`, verifying `Must-Link` preservation and
/// emitting permanent `Cannot-Link` walls across the cut.
///
/// # Errors
///
/// Returns [`ClusterError::InvalidSplit`] if `move_mentions` leaves either side
/// empty or references unknown mentions, or [`ClusterError::MustLinkViolation`]
/// if splitting would cut a hard `Must-Link` pair.
#[expect(clippy::too_many_arguments)]
pub fn plan_split_by_mentions(
    scope: &ScopeId,
    source_entity: &EntityRecord,
    new_entity_id: EntityId,
    move_mentions: &[MentionId],
    alias_graph: &AliasGraph,
    event_id: EventId,
    reason: impl Into<String>,
    occurred_at: Timestamp,
) -> Result<SplitPlan, ClusterError> {
    let move_set: BTreeSet<MentionId> = move_mentions.iter().cloned().collect();
    if move_set.is_empty() {
        return Err(ClusterError::InvalidSplit {
            entity: source_entity.id.clone(),
            reason: "move_mentions must not be empty".to_owned(),
        });
    }

    for mid in &move_set {
        if !source_entity.mention_ids.contains(mid) {
            return Err(ClusterError::InvalidSplit {
                entity: source_entity.id.clone(),
                reason: format!("mention '{mid}' does not belong to source entity"),
            });
        }
    }

    let retained: Vec<MentionId> = source_entity
        .mention_ids
        .iter()
        .filter(|m| !move_set.contains(*m))
        .cloned()
        .collect();
    if retained.is_empty() {
        return Err(ClusterError::InvalidSplit {
            entity: source_entity.id.clone(),
            reason: "split would leave source entity with zero mentions".to_owned(),
        });
    }

    let retained_set: BTreeSet<MentionId> = retained.iter().cloned().collect();
    for (m1, m2) in &alias_graph.must_links {
        let crosses = (retained_set.contains(m1) && move_set.contains(m2))
            || (retained_set.contains(m2) && move_set.contains(m1));
        if crosses {
            return Err(ClusterError::MustLinkViolation {
                m1: m1.clone(),
                m2: m2.clone(),
            });
        }
    }

    let cannot_link_pairs = build_cross_cut_walls(&retained, &move_set);
    let moved: Vec<MentionId> = move_set.into_iter().collect();
    let affected_slots: Vec<SlotAddress> = source_entity.active_slots.iter().cloned().collect();

    Ok(SplitPlan {
        event: SlotSplitEvent {
            event_id,
            scope: scope.clone(),
            source_entity: source_entity.id.clone(),
            new_entity: new_entity_id,
            moved_mentions: moved,
            retained_mentions: retained,
            ambiguous_mentions: Vec::new(),
            affected_slots,
            cannot_link_pairs_added: cannot_link_pairs.len(),
            scorer_calls: 0,
            reason: reason.into(),
            occurred_at,
        },
        cannot_link_pairs,
    })
}

/// Plans a natural-language phrase split on `source_entity`.
///
/// 1. Resolves `keep_phrases` and `split_phrases` directly onto cluster anchor
///    mentions (plus `Must-Link` companions) with **zero** `PairScorer` calls.
/// 2. Partitions mentions with decisive existing signed edges in `alias_graph`
///    against those anchors without invoking `PairScorer`.
/// 3. Invokes `scorer` **only** on remaining un-scored prose mentions, running
///    the 3-way Bayes risk gate (`compute_thresholds(cost_profile)`) so
///    indecisive middle mentions go to `ambiguous_mentions` instead of guessing.
/// 4. Injects permanent `Cannot-Link` walls between every `(retained, moved)` pair.
///
/// # Errors
///
/// Returns [`ClusterError::InvalidSplit`] when anchors cannot be resolved on
/// both sides or when neither side holds at least one mention, or
/// [`ClusterError::MustLinkViolation`] if anchors conflict on a hard `Must-Link`.
#[expect(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn plan_split_by_phrases(
    scope: &ScopeId,
    source_entity: &EntityRecord,
    new_entity_id: EntityId,
    keep_phrases: &[String],
    split_phrases: &[String],
    alias_graph: &AliasGraph,
    scorer: &dyn PairScorer,
    cost_profile: &CostProfile,
    event_id: EventId,
    reason: impl Into<String>,
    occurred_at: Timestamp,
) -> Result<SplitPlan, ClusterError> {
    if source_entity.mention_ids.len() < 2 {
        return Err(ClusterError::InvalidSplit {
            entity: source_entity.id.clone(),
            reason: "source entity needs at least 2 mentions to split".to_owned(),
        });
    }

    let mut cluster_mentions: Vec<&Mention> = source_entity
        .mention_ids
        .iter()
        .filter_map(|id| alias_graph.mentions.get(id))
        .collect();
    cluster_mentions.sort_by(|a, b| a.id.cmp(&b.id));

    let mut retained_set = BTreeSet::new();
    let mut moved_set = BTreeSet::new();

    for m in &cluster_mentions {
        let hit_keep = mention_matches_any_phrase(m, keep_phrases);
        let hit_split = mention_matches_any_phrase(m, split_phrases);
        match (hit_keep, hit_split) {
            (true, false) => {
                retained_set.insert(m.id.clone());
            }
            (false, true) => {
                moved_set.insert(m.id.clone());
            }
            _ => {}
        }
    }

    if retained_set.is_empty() || moved_set.is_empty() {
        return Err(ClusterError::InvalidSplit {
            entity: source_entity.id.clone(),
            reason: format!(
                "phrase anchors incomplete (keep anchors={}, split anchors={})",
                retained_set.len(),
                moved_set.len()
            ),
        });
    }

    // Expand Must-Link closures within the cluster before touching any scorer.
    expand_must_link_closure(
        &source_entity.mention_ids,
        alias_graph,
        &mut retained_set,
        &mut moved_set,
    )?;

    let keep_profile = build_anchor_profile(
        &source_entity.id,
        &source_entity.canonical_name,
        &retained_set,
        alias_graph,
    );
    let split_profile = build_anchor_profile(
        &new_entity_id,
        split_phrases.first().map_or("split-target", String::as_str),
        &moved_set,
        alias_graph,
    );

    let thresholds: GateThresholds = compute_thresholds(cost_profile);
    let mut ambiguous_set = BTreeSet::new();
    let mut scorer_calls: usize = 0;

    for m in &cluster_mentions {
        if retained_set.contains(&m.id) || moved_set.contains(&m.id) {
            continue;
        }

        // First try existing signed AliasGraph edges to keep vs split anchors.
        let (w_keep, w_split) =
            signed_anchor_affinity(&m.id, &retained_set, &moved_set, alias_graph);
        let margin = w_split - w_keep;
        if w_keep.abs() > 0.0 || w_split.abs() > 0.0 {
            if margin >= 0.50 {
                moved_set.insert(m.id.clone());
                continue;
            }
            if margin <= -0.50 {
                retained_set.insert(m.id.clone());
                continue;
            }
        }

        // Only un-scored or tied prose mentions hit the PairScorer port.
        let s_keep = scorer
            .score_pair(m, &keep_profile)
            .text_similarity
            .clamp(0.0, 1.0);
        let s_split = scorer
            .score_pair(m, &split_profile)
            .text_similarity
            .clamp(0.0, 1.0);
        scorer_calls = scorer_calls.saturating_add(2);

        let denom = s_split + s_keep;
        let p_move = if denom <= 1e-9 { 0.5 } else { s_split / denom };

        let stays = if thresholds.two_way_collapsed {
            p_move < thresholds.collapse_threshold
        } else {
            p_move <= thresholds.t_low
        };
        let moves = if thresholds.two_way_collapsed {
            p_move >= thresholds.collapse_threshold
        } else {
            p_move >= thresholds.t_high
        };

        if moves {
            moved_set.insert(m.id.clone());
        } else if stays {
            retained_set.insert(m.id.clone());
        } else {
            // Indecisive middle mention: hold untouched in ambiguous_mentions instead of guessing.
            ambiguous_set.insert(m.id.clone());
        }
    }

    let retained_mentions: Vec<MentionId> = retained_set.into_iter().collect();
    let moved_mentions: Vec<MentionId> = moved_set.iter().cloned().collect();
    let ambiguous_mentions: Vec<MentionId> = ambiguous_set.into_iter().collect();
    let cannot_link_pairs = build_cross_cut_walls(&retained_mentions, &moved_set);
    let affected_slots: Vec<SlotAddress> = source_entity.active_slots.iter().cloned().collect();

    Ok(SplitPlan {
        event: SlotSplitEvent {
            event_id,
            scope: scope.clone(),
            source_entity: source_entity.id.clone(),
            new_entity: new_entity_id,
            moved_mentions,
            retained_mentions,
            ambiguous_mentions,
            affected_slots,
            cannot_link_pairs_added: cannot_link_pairs.len(),
            scorer_calls,
            reason: reason.into(),
            occurred_at,
        },
        cannot_link_pairs,
    })
}

fn expand_must_link_closure(
    cluster_ids: &BTreeSet<MentionId>,
    alias_graph: &AliasGraph,
    retained: &mut BTreeSet<MentionId>,
    moved: &mut BTreeSet<MentionId>,
) -> Result<(), ClusterError> {
    let mut changed = true;
    while changed {
        changed = false;
        for (m1, m2) in &alias_graph.must_links {
            if !cluster_ids.contains(m1) || !cluster_ids.contains(m2) {
                continue;
            }
            let r1 = retained.contains(m1);
            let r2 = retained.contains(m2);
            let mv1 = moved.contains(m1);
            let mv2 = moved.contains(m2);
            if (r1 && mv2) || (r2 && mv1) {
                return Err(ClusterError::MustLinkViolation {
                    m1: m1.clone(),
                    m2: m2.clone(),
                });
            }
            if r1 && !r2 {
                retained.insert(m2.clone());
                changed = true;
            } else if r2 && !r1 {
                retained.insert(m1.clone());
                changed = true;
            } else if mv1 && !mv2 {
                moved.insert(m2.clone());
                changed = true;
            } else if mv2 && !mv1 {
                moved.insert(m1.clone());
                changed = true;
            }
        }
    }
    Ok(())
}

fn signed_anchor_affinity(
    mention_id: &MentionId,
    retained: &BTreeSet<MentionId>,
    moved: &BTreeSet<MentionId>,
    alias_graph: &AliasGraph,
) -> (f64, f64) {
    let mut w_keep = 0.0;
    let mut w_split = 0.0;
    for anchor in retained {
        if let Some(w) = alias_graph.edge_weight(mention_id, anchor) {
            w_keep += w;
        }
    }
    for anchor in moved {
        if let Some(w) = alias_graph.edge_weight(mention_id, anchor) {
            w_split += w;
        }
    }
    (w_keep, w_split)
}

fn build_anchor_profile(
    entity_id: &EntityId,
    fallback_name: &str,
    anchors: &BTreeSet<MentionId>,
    alias_graph: &AliasGraph,
) -> CandidateProfile {
    let mut aliases = BTreeSet::new();
    let mut external_keys = Vec::new();
    let mut context_neighbors = BTreeSet::new();
    let mut context_parts = Vec::new();
    let mut canonical_name = fallback_name.to_owned();
    let mut entity_type = crate::mention::EntityType::Unknown;

    for (idx, mid) in anchors.iter().enumerate() {
        if let Some(m) = alias_graph.mentions.get(mid) {
            if idx == 0 {
                canonical_name.clone_from(&m.surface);
                entity_type = m.entity_type;
            }
            aliases.insert(m.surface.clone());
            external_keys.extend(m.external_keys.clone());
            for nbr in &m.context_neighbors {
                context_neighbors.insert(entity_node_key(entity_id));
                context_neighbors.insert(nbr.neighbor.to_ascii_lowercase());
            }
            if !m.context_text.trim().is_empty() {
                context_parts.push(m.context_text.clone());
            }
        }
    }

    CandidateProfile {
        entity_id: entity_id.clone(),
        canonical_name,
        entity_type,
        aliases,
        external_keys,
        context_neighbors,
        context_text: context_parts.join(" "),
    }
}

fn mention_matches_any_phrase(mention: &Mention, phrases: &[String]) -> bool {
    if phrases.is_empty() {
        return false;
    }
    let m_norm = normalize_surface(&format!("{} {}", mention.surface, mention.context_text));
    let m_tokens = tokenize(&m_norm);
    for phrase in phrases {
        let p_norm = normalize_surface(phrase);
        if p_norm.is_empty() {
            continue;
        }
        if m_norm.contains(&p_norm) {
            return true;
        }
        if mention
            .external_keys
            .iter()
            .any(|k| normalize_surface(&format!("{} {}", k.kind, k.value)).contains(&p_norm))
        {
            return true;
        }
        let p_tokens = tokenize(&p_norm);
        if !p_tokens.is_empty() && p_tokens.is_subset(&m_tokens) {
            return true;
        }
    }
    false
}

fn build_cross_cut_walls(
    retained: &[MentionId],
    moved: &BTreeSet<MentionId>,
) -> Vec<(MentionId, MentionId)> {
    let mut pairs = BTreeSet::new();
    for r in retained {
        for m in moved {
            if r != m {
                pairs.insert(ordered_mention_pair(r.clone(), m.clone()));
            }
        }
    }
    pairs.into_iter().collect()
}
