//! **Stage 0 deterministic fast-path** grounded on [`ExternalKey`]s and
//! [`EntityType`] compatibility.
//!
//! When an upstream webhook, repository record, or structured tool payload
//! supplies deterministic external keys (such as `github_repo:org/checkout-api`
//! or `deploy_env:production`), there is zero reason to guess with a fuzzy
//! scorer or LLM:
//!
//! - **Exact `(kind, value)` match** (with compatible [`EntityType`]) emits an
//!   immediate deterministic `Must-Link` without invoking `PairScorer`.
//! - **Exclusive `kind` mismatch** (e.g. `deploy_env = "production"` vs
//!   `deploy_env = "demo"`) or an **`EntityType` clash** (e.g. `Service` vs
//!   `Environment`) emits a hard `Cannot-Link` guard.
//! - **Late internal conflict** inside an existing entity cluster automatically
//!   triggers a reversible cluster split + permanent `Cannot-Link` wall.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::mention::{EntityId, EntityType, ExternalKey, Mention, MentionId};
use crate::store::EntityRecord;

/// Reason a candidate entity or cluster was blocked by Stage 0 deterministic rules.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Stage0Conflict {
    /// Two mentions or an entity and mention disagree on an exclusive [`ExternalKey`] `kind`.
    ExclusiveKeyMismatch {
        /// Normalized exclusive key kind.
        key_kind: String,
        /// First value observed.
        first_value: String,
        /// Conflicting distinct value observed.
        second_value: String,
    },
    /// Concrete entity types cannot refer to the same object (e.g. `Person` vs `Service`).
    EntityTypeClash {
        /// First concrete [`EntityType`].
        first_type: EntityType,
        /// Conflicting concrete [`EntityType`].
        second_type: EntityType,
    },
}

/// Deterministic Stage 0 matches and hard blocks computed for one incoming [`Mention`].
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Stage0Evaluation {
    /// Entities matching at least one `(kind, value)` external key cleanly.
    pub must_link_targets: Vec<(EntityId, ExternalKey)>,
    /// Entities strictly forbidden from merging with this mention.
    pub cannot_link_targets: Vec<(EntityId, Stage0Conflict)>,
}

/// Conflict detected inside an existing entity cluster after new evidence arrives.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InternalClusterConflict {
    /// Entity whose members now violate a Stage 0 exclusivity invariant.
    pub entity_id: EntityId,
    /// Minority subset of mentions that must be split out into a fresh cluster.
    pub conflicting_mentions: Vec<MentionId>,
    /// Underlying Stage 0 conflict reason.
    pub conflict: Stage0Conflict,
}

/// Evaluates Stage 0 deterministic [`ExternalKey`] and [`EntityType`] guards for
/// `mention` against existing entities in the same scope.
pub fn evaluate_stage0(mention: &Mention, entities: &[EntityRecord]) -> Stage0Evaluation {
    let mut eval = Stage0Evaluation::default();

    for entity in entities {
        if !mention.entity_type.is_compatible(entity.entity_type) {
            eval.cannot_link_targets.push((
                entity.id.clone(),
                Stage0Conflict::EntityTypeClash {
                    first_type: mention.entity_type,
                    second_type: entity.entity_type,
                },
            ));
            continue;
        }

        let mut conflict: Option<Stage0Conflict> = None;
        let mut matched_key: Option<ExternalKey> = None;

        for m_key in &mention.external_keys {
            let (mk, mv) = m_key.normalized_pair();
            if mk.is_empty() || mv.is_empty() {
                continue;
            }
            for e_key in &entity.external_keys {
                let (ek, ev) = e_key.normalized_pair();
                if mk != ek {
                    continue;
                }
                if mv == ev {
                    if matched_key.is_none() {
                        matched_key = Some(m_key.clone());
                    }
                } else if m_key.exclusive || e_key.exclusive {
                    conflict = Some(Stage0Conflict::ExclusiveKeyMismatch {
                        key_kind: mk.clone(),
                        first_value: mv.clone(),
                        second_value: ev,
                    });
                    break;
                }
            }
            if conflict.is_some() {
                break;
            }
        }

        if let Some(c) = conflict {
            eval.cannot_link_targets.push((entity.id.clone(), c));
        } else if let Some(k) = matched_key {
            eval.must_link_targets.push((entity.id.clone(), k));
        }
    }

    eval
}

/// Inspects all mentions belonging to `entity` and detects if attaching a new
/// key or type introduced an internal [`EntityType`] clash or exclusive
/// [`ExternalKey`] contradiction requiring automatic cluster splitting.
pub fn detect_internal_cluster_conflict(
    entity: &EntityRecord,
    mentions: &[Mention],
) -> Option<InternalClusterConflict> {
    if mentions.len() < 2 {
        return None;
    }

    // 1. Concrete EntityType clash inside the cluster.
    let mut by_type: BTreeMap<EntityType, Vec<MentionId>> = BTreeMap::new();
    for m in mentions {
        if !matches!(m.entity_type, EntityType::Unknown) {
            by_type.entry(m.entity_type).or_default().push(m.id.clone());
        }
    }
    if by_type.len() >= 2 {
        let mut groups: Vec<(EntityType, Vec<MentionId>)> = by_type.into_iter().collect();
        // Keep the earliest/largest group in place and split out the conflicting minority.
        groups.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(&b.0)));
        let first_type = groups[0].0;
        let second_type = groups[1].0;
        let conflicting = groups[1].1.clone();
        return Some(InternalClusterConflict {
            entity_id: entity.id.clone(),
            conflicting_mentions: conflicting,
            conflict: Stage0Conflict::EntityTypeClash {
                first_type,
                second_type,
            },
        });
    }

    // 2. Exclusive ExternalKey kind holding distinct values inside the cluster.
    let mut by_kind_value: BTreeMap<String, BTreeMap<String, Vec<MentionId>>> = BTreeMap::new();
    for m in mentions {
        for key in &m.external_keys {
            if !key.exclusive {
                continue;
            }
            let (k, v) = key.normalized_pair();
            if k.is_empty() || v.is_empty() {
                continue;
            }
            by_kind_value
                .entry(k)
                .or_default()
                .entry(v)
                .or_default()
                .push(m.id.clone());
        }
    }

    for (key_kind, value_map) in by_kind_value {
        if value_map.len() >= 2 {
            let mut groups: Vec<(String, Vec<MentionId>)> = value_map.into_iter().collect();
            groups.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(&b.0)));
            let first_value = groups[0].0.clone();
            let second_value = groups[1].0.clone();
            let conflicting = groups[1].1.clone();
            if !conflicting.is_empty() && conflicting.len() < mentions.len() {
                return Some(InternalClusterConflict {
                    entity_id: entity.id.clone(),
                    conflicting_mentions: conflicting,
                    conflict: Stage0Conflict::ExclusiveKeyMismatch {
                        key_kind,
                        first_value,
                        second_value,
                    },
                });
            }
        }
    }

    None
}
