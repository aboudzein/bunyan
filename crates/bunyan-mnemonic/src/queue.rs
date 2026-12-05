//! Live retrievability evaluation, concept health classification, and queue ranking.
//!
//! Spaced repetition algorithms decide *when* one concept decays; a learning
//! queue decides *which* concept deserves the learner's next minute of attention.
//!
//! # Ranking Philosophy
//!
//! 1. **Surface what is closest to the cliff first:** among [`ConceptHealth::Due`]
//!    concepts, lower current retrievability $R(t, S)$ ranks higher, because
//!    retrieving right before forgetting yields the largest FSRS stability boost
//!    (desirable difficulty) before a lapse occurs.
//! 2. **Respect prerequisite readiness:** if concept `A` is due, *and* its
//!    prerequisite `B` has itself lapsed or gone stale, `A` takes a readiness
//!    penalty so `B` rises ahead of `A`. Reinforcing foundations first prevents
//!    brittle memorization of upper-level concepts.
//! 3. **Honor topic focus gently:** a matching topic tag boosts priority without
//!    hiding critical lapses elsewhere.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::concept::{Concept, ConceptId, ScopeId, Timestamp};
use crate::fsrs::{self, DEFAULT_DESIRED_RETENTION, MemoryState};
use crate::graph::ConceptGraph;

/// Persisted scheduling snapshot for one [`Concept`] inside a [`ScopeId`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConceptState {
    /// Concept identifier.
    pub concept_id: ConceptId,
    /// Multi-tenant scope identifier.
    pub scope: ScopeId,
    /// Current FSRS DSR memory state (`None` before the first review).
    pub memory: Option<MemoryState>,
    /// UTC timestamp of the most recent review.
    pub last_reviewed_at: Option<Timestamp>,
    /// Projected UTC timestamp when retrievability reaches `desired_retention`.
    pub next_due_at: Option<Timestamp>,
    /// Total completed reviews (including initial review).
    pub review_count: u32,
    /// Total reviews graded [`fsrs::Rating::Again`] after initial encounter.
    pub lapse_count: u32,
}

impl ConceptState {
    /// Constructs a fresh unreviewed state record for a newly captured concept.
    pub fn new_unreviewed(scope: impl Into<ScopeId>, concept_id: impl Into<ConceptId>) -> Self {
        Self {
            concept_id: concept_id.into(),
            scope: scope.into(),
            memory: None,
            last_reviewed_at: None,
            next_due_at: None,
            review_count: 0,
            lapse_count: 0,
        }
    }
}

/// Qualitative recall band derived from instantaneous retrievability at `now`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ConceptHealth {
    /// Concept has never been reviewed (`memory.is_none()`).
    New,
    /// Instantaneous recall probability is well above the forgetting threshold.
    Solid,
    /// Recall probability sits in the buffer zone right above `desired_retention`.
    Fading,
    /// Recall probability has fallen to or below `desired_retention` (due for review).
    Due,
}

impl fmt::Display for ConceptHealth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::New => "new",
            Self::Solid => "solid",
            Self::Fading => "fading",
            Self::Due => "due",
        };
        f.write_str(label)
    }
}

/// Policy knobs shaping how [`build_queue`] classifies and orders concepts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QueuePolicy {
    /// Recall probability floor separating [`ConceptHealth::Due`] from [`ConceptHealth::Fading`].
    pub desired_retention: f64,
    /// Margin above `desired_retention` treated as [`ConceptHealth::Fading`] (default `0.05`).
    pub fading_margin: f64,
    /// Minimum retrievability required for a prerequisite to count as "ready" (default `0.75`).
    pub prerequisite_readiness_floor: f64,
    /// Optional topic tag to prioritize in the session (exact case-insensitive match).
    pub topic_focus: Option<String>,
    /// Whether never-reviewed (`New`) concepts appear in the returned queue.
    pub include_new: bool,
    /// Whether non-due (`Fading` and `Solid`) concepts appear for optional early study.
    pub include_upcoming: bool,
    /// Maximum number of items returned (`None` returns all eligible concepts).
    pub limit: Option<usize>,
}

impl Default for QueuePolicy {
    fn default() -> Self {
        Self {
            desired_retention: DEFAULT_DESIRED_RETENTION,
            fading_margin: 0.05,
            prerequisite_readiness_floor: 0.75,
            topic_focus: None,
            include_new: true,
            include_upcoming: false,
            limit: None,
        }
    }
}

/// Ranked entry in a learner's review queue, explaining *why* it was prioritized.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QueueItem {
    /// Concept identifier.
    pub concept_id: ConceptId,
    /// Concept title.
    pub title: String,
    /// Health classification at the evaluation timestamp.
    pub health: ConceptHealth,
    /// Current retrievability (`None` if unreviewed).
    pub retrievability: Option<f64>,
    /// Days past `next_due_at` (`0.0` if not overdue or unreviewed).
    pub overdue_days: f64,
    /// `true` if every transitive prerequisite currently meets `prerequisite_readiness_floor`.
    pub prerequisites_ready: bool,
    /// Transitive prerequisites that are currently unreviewed or below the readiness floor.
    pub unready_prerequisites: Vec<ConceptId>,
    /// `true` if the concept matches `policy.topic_focus`.
    pub topic_match: bool,
    /// Composite priority score used to order the queue (higher means review sooner).
    pub priority_score: f64,
}

/// Evaluates instantaneous retrievability $R(t, S)$ for a [`ConceptState`] at `now`.
///
/// Returns `None` if the concept has never been reviewed (`memory` or
/// `last_reviewed_at` is `None`). If `now` precedes `last_reviewed_at`, clamps
/// elapsed time at `0.0` so retrievability is `1.0`.
pub fn evaluate_retrievability(state: &ConceptState, now: Timestamp) -> Option<f64> {
    let mem = state.memory?;
    let last = state.last_reviewed_at?;
    let elapsed = now.days_since(last).max(0.0);
    Some(fsrs::retrievability(elapsed, mem.stability))
}

/// Classifies a concept's [`ConceptHealth`] from its live retrievability and [`QueuePolicy`].
pub fn classify_health(retrievability: Option<f64>, policy: &QueuePolicy) -> ConceptHealth {
    match retrievability {
        None => ConceptHealth::New,
        Some(r) => {
            let solid_floor = (policy.desired_retention + policy.fading_margin).min(0.99);
            if r <= policy.desired_retention {
                ConceptHealth::Due
            } else if r < solid_floor {
                ConceptHealth::Fading
            } else {
                ConceptHealth::Solid
            }
        }
    }
}

/// Evaluates all concepts at `now`, inspects prerequisite readiness via `graph`,
/// and returns a ranked review queue governed by `policy`.
pub fn build_queue<S: std::hash::BuildHasher>(
    concepts: &[Concept],
    states: &HashMap<ConceptId, ConceptState, S>,
    graph: &ConceptGraph<'_>,
    now: Timestamp,
    policy: &QueuePolicy,
) -> Vec<QueueItem> {
    // Precompute live retrievability once so readiness checks across the graph are O(1).
    let live_r: HashMap<&ConceptId, Option<f64>> = concepts
        .iter()
        .map(|c| {
            let r = states
                .get(&c.id)
                .and_then(|s| evaluate_retrievability(s, now));
            (&c.id, r)
        })
        .collect();

    let mut items = Vec::new();

    for concept in concepts {
        let state = states.get(&concept.id);
        let r = live_r.get(&concept.id).copied().flatten();
        let health = classify_health(r, policy);

        let include = match health {
            ConceptHealth::Due => true,
            ConceptHealth::New => policy.include_new,
            ConceptHealth::Fading | ConceptHealth::Solid => policy.include_upcoming,
        };
        if !include {
            continue;
        }

        let readiness = graph.prerequisite_readiness(
            &concept.id,
            |prereq_id| live_r.get(prereq_id).copied().flatten(),
            policy.prerequisite_readiness_floor,
        );

        let topic_match = policy.topic_focus.as_ref().is_some_and(|focus| {
            concept
                .topics
                .iter()
                .any(|topic| topic.eq_ignore_ascii_case(focus))
        });

        let overdue_days = state
            .and_then(|s| s.next_due_at)
            .map_or(0.0, |due| now.days_since(due).max(0.0));

        let score = priority_score(
            health,
            r,
            readiness.is_ready,
            readiness.unready.len(),
            topic_match,
        );

        items.push(QueueItem {
            concept_id: concept.id.clone(),
            title: concept.title.clone(),
            health,
            retrievability: r,
            overdue_days,
            prerequisites_ready: readiness.is_ready,
            unready_prerequisites: readiness
                .unready
                .into_iter()
                .map(|u| u.concept_id)
                .collect(),
            topic_match,
            priority_score: score,
        });
    }

    items.sort_by(|a, b| {
        b.priority_score
            .partial_cmp(&a.priority_score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.concept_id.cmp(&b.concept_id))
    });

    if let Some(limit) = policy.limit {
        items.truncate(limit);
    }

    items
}

fn priority_score(
    health: ConceptHealth,
    retrievability: Option<f64>,
    prerequisites_ready: bool,
    unready_count: usize,
    topic_match: bool,
) -> f64 {
    let r = retrievability.unwrap_or(0.0);
    match health {
        ConceptHealth::Due => {
            // Lower retrievability => higher score (closer to complete forgetting).
            let mut score = 100.0 + (1.0 - r) * 100.0;
            if !prerequisites_ready {
                // Defer slightly so an unready prerequisite rises ahead of this dependent.
                score -= 35.0;
            }
            if topic_match {
                score += 12.0;
            }
            score
        }
        ConceptHealth::New => {
            // Foundations (zero unready prerequisites) rank ahead of dependent new concepts.
            #[expect(clippy::cast_precision_loss)]
            let prereq_penalty = ((unready_count as f64) * 15.0).min(30.0);
            50.0 - prereq_penalty + if topic_match { 10.0 } else { 0.0 }
        }
        ConceptHealth::Fading => 25.0 + (1.0 - r) * 20.0 + if topic_match { 5.0 } else { 0.0 },
        ConceptHealth::Solid => (1.0 - r) * 10.0 + if topic_match { 2.0 } else { 0.0 },
    }
}
