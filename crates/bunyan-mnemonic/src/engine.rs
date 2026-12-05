//! End-to-end [`MnemonicEngine`] façade uniting capture, linking, queueing,
//! elaborative prompting, and FSRS-5 review updates.
//!
//! Notice how thin this orchestration layer is: every non-trivial invariant lives
//! in a pure, testable helper module (`fsrs`, `graph`, `queue`), while
//! [`MnemonicEngine`] simply validates scope boundaries, reads/writes through
//! [`MnemonicStore`], and stitches the workflow together.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::concept::{Concept, ConceptId, ConceptLink, ReviewRecord, ScopeId, Timestamp};
use crate::fsrs::{self, FsrsError, Parameters, Rating, ReviewOutcome};
use crate::graph::{ConceptGraph, PrerequisiteReadiness};
use crate::prompt::{PromptError, PromptStyle, RecallEvaluator, RecallPrompt};
use crate::queue::{self, ConceptHealth, ConceptState, QueueItem, QueuePolicy};
use crate::store::{MnemonicStore, StoreError};

/// Top-level error returned by [`MnemonicEngine`] operations.
#[derive(Debug, Error)]
pub enum MnemonicError {
    /// FSRS scheduling parameter or elapsed-time validation error.
    #[error(transparent)]
    Fsrs(#[from] FsrsError),

    /// Storage backend error.
    #[error(transparent)]
    Store(#[from] StoreError),

    /// Prompt generation or evaluation error.
    #[error(transparent)]
    Prompt(#[from] PromptError),

    /// Invalid domain input (such as blank concept title or intuition).
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// A concept cannot link to itself.
    #[error("cannot link concept '{0}' to itself")]
    SelfLink(ConceptId),

    /// Attempted to record a review strictly earlier than the previous review.
    #[error("review timestamp {attempted_at} precedes last review timestamp {last_reviewed_at}")]
    TimeWentBackwards {
        /// Timestamp of the last recorded review.
        last_reviewed_at: Timestamp,
        /// Rejected review timestamp.
        attempted_at: Timestamp,
    },
}

/// Complete live view of a single concept at a point in time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConceptSnapshot {
    /// Stored atomic concept.
    pub concept: Concept,
    /// Current scheduling state (default unreviewed if never reviewed).
    pub state: ConceptState,
    /// Instantaneous recall probability at the query timestamp (`None` if unreviewed).
    pub retrievability: Option<f64>,
    /// Qualitative memory health band.
    pub health: ConceptHealth,
    /// Readiness of all transitive prerequisites.
    pub readiness: PrerequisiteReadiness,
}

/// Coordinates the full human memory lifecycle over any [`MnemonicStore`].
#[derive(Debug, Clone)]
pub struct MnemonicEngine<S> {
    store: S,
    params: Parameters,
}

impl<S: MnemonicStore> MnemonicEngine<S> {
    /// Creates an engine backed by `store` using custom FSRS-5 `params`.
    pub fn new(store: S, params: Parameters) -> Self {
        Self { store, params }
    }

    /// Creates an engine backed by `store` with canonical FSRS-5 defaults (`R = 0.90`).
    pub fn with_defaults(store: S) -> Self {
        Self::new(store, Parameters::default())
    }

    /// Borrows the underlying store.
    pub fn store(&self) -> &S {
        &self.store
    }

    /// Mutably borrows the underlying store.
    pub fn store_mut(&mut self) -> &mut S {
        &mut self.store
    }

    /// Returns the active FSRS-5 parameters.
    pub fn parameters(&self) -> &Parameters {
        &self.params
    }

    /// Captures or updates a [`Concept`], ensuring an initial [`ConceptState`] exists.
    ///
    /// # Errors
    ///
    /// Returns [`MnemonicError::InvalidInput`] if `title` or `intuition` is blank,
    /// or propagates [`StoreError`].
    pub fn capture_concept(&mut self, concept: Concept) -> Result<(), MnemonicError> {
        if concept.title.trim().is_empty() {
            return Err(MnemonicError::InvalidInput(
                "concept title cannot be empty".to_owned(),
            ));
        }
        if concept.intuition.trim().is_empty() {
            return Err(MnemonicError::InvalidInput(
                "concept intuition cannot be empty".to_owned(),
            ));
        }

        let scope = concept.scope.clone();
        let id = concept.id.clone();
        self.store.upsert_concept(concept)?;

        if self.store.get_state(&scope, &id)?.is_none() {
            self.store
                .put_state(ConceptState::new_unreviewed(scope, id))?;
        }
        Ok(())
    }

    /// Adds a directed [`ConceptLink`] between two concepts in the same scope.
    ///
    /// # Errors
    ///
    /// Returns [`MnemonicError::SelfLink`] if `link.from == link.to`, or
    /// [`StoreError::ConceptNotFound`] if either endpoint is missing from `link.scope`.
    pub fn link_concepts(&mut self, link: ConceptLink) -> Result<(), MnemonicError> {
        if link.from == link.to {
            return Err(MnemonicError::SelfLink(link.from));
        }
        self.store.add_link(link)?;
        Ok(())
    }

    /// Evaluates every concept in `scope` at `now` and returns the ranked review queue.
    ///
    /// # Errors
    ///
    /// Propagates any [`StoreError`] from reading concepts, links, or states.
    pub fn due_queue(
        &self,
        scope: &ScopeId,
        now: Timestamp,
        policy: &QueuePolicy,
    ) -> Result<Vec<QueueItem>, MnemonicError> {
        let concepts = self.store.list_concepts(scope)?;
        let links = self.store.list_links(scope)?;
        let states_vec = self.store.list_states(scope)?;
        let states: HashMap<ConceptId, ConceptState> = states_vec
            .into_iter()
            .map(|s| (s.concept_id.clone(), s))
            .collect();

        let graph = ConceptGraph::new(&concepts, &links);
        Ok(queue::build_queue(&concepts, &states, &graph, now, policy))
    }

    /// Generates an elaborative active-recall prompt for `(scope, concept_id)`
    /// grounded in its 1-hop Zettelkasten neighborhood.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::ConceptNotFound`] if the concept does not exist in `scope`,
    /// or propagates [`PromptError`].
    pub fn prompt_for_concept<E: RecallEvaluator>(
        &self,
        scope: &ScopeId,
        concept_id: &ConceptId,
        evaluator: &E,
        preferred_style: Option<PromptStyle>,
    ) -> Result<RecallPrompt, MnemonicError> {
        let concepts = self.store.list_concepts(scope)?;
        let links = self.store.list_links(scope)?;
        let graph = ConceptGraph::new(&concepts, &links);

        let neighborhood =
            graph
                .local_neighborhood(concept_id, 1)
                .ok_or_else(|| StoreError::ConceptNotFound {
                    scope: scope.clone(),
                    concept_id: concept_id.clone(),
                })?;

        Ok(evaluator.generate_prompt(&neighborhood, preferred_style)?)
    }

    /// Applies one graded active-recall review at `reviewed_at`, updating
    /// [`ConceptState`] and appending an immutable [`ReviewRecord`].
    ///
    /// # Errors
    ///
    /// - [`StoreError::ConceptNotFound`] if `(scope, concept_id)` does not exist.
    /// - [`MnemonicError::TimeWentBackwards`] if `reviewed_at` precedes `last_reviewed_at`.
    /// - [`FsrsError`] or [`StoreError`] on validation/storage failure.
    pub fn record_review(
        &mut self,
        scope: &ScopeId,
        concept_id: &ConceptId,
        rating: Rating,
        reviewed_at: Timestamp,
        prompt_used: Option<String>,
        response_summary: Option<String>,
    ) -> Result<ReviewOutcome, MnemonicError> {
        let exists = self.store.get_concept(scope, concept_id)?.is_some();
        if !exists {
            return Err(StoreError::ConceptNotFound {
                scope: scope.clone(),
                concept_id: concept_id.clone(),
            }
            .into());
        }

        let prev_state = self
            .store
            .get_state(scope, concept_id)?
            .unwrap_or_else(|| ConceptState::new_unreviewed(scope.clone(), concept_id.clone()));

        let elapsed_days = match prev_state.last_reviewed_at {
            Some(last) => {
                if reviewed_at < last {
                    return Err(MnemonicError::TimeWentBackwards {
                        last_reviewed_at: last,
                        attempted_at: reviewed_at,
                    });
                }
                reviewed_at.days_since(last)
            }
            None => 0.0,
        };

        let outcome = fsrs::review(prev_state.memory, elapsed_days, rating, &self.params)?;

        let mut next_state = prev_state.clone();
        next_state.memory = Some(outcome.state);
        next_state.last_reviewed_at = Some(reviewed_at);
        next_state.next_due_at = Some(reviewed_at.plus_days(outcome.next_interval_days));
        next_state.review_count = prev_state.review_count.saturating_add(1);
        if prev_state.memory.is_some() && rating == Rating::Again {
            next_state.lapse_count = prev_state.lapse_count.saturating_add(1);
        }

        self.store.put_state(next_state)?;
        self.store.append_review(ReviewRecord {
            concept_id: concept_id.clone(),
            scope: scope.clone(),
            reviewed_at,
            rating,
            elapsed_days,
            retrievability_before: outcome.retrievability_before,
            state_before: prev_state.memory,
            state_after: outcome.state,
            scheduled_interval_days: outcome.next_interval_days,
            prompt_used,
            response_summary,
        })?;

        Ok(outcome)
    }

    /// Builds a live [`ConceptSnapshot`] at `now`, combining concept content,
    /// live retrievability, health band, and transitive prerequisite readiness.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::ConceptNotFound`] if the concept does not exist in `scope`.
    pub fn concept_snapshot(
        &self,
        scope: &ScopeId,
        concept_id: &ConceptId,
        now: Timestamp,
        policy: &QueuePolicy,
    ) -> Result<ConceptSnapshot, MnemonicError> {
        let concept = self.store.get_concept(scope, concept_id)?.ok_or_else(|| {
            StoreError::ConceptNotFound {
                scope: scope.clone(),
                concept_id: concept_id.clone(),
            }
        })?;
        let concepts = self.store.list_concepts(scope)?;
        let links = self.store.list_links(scope)?;
        let states_vec = self.store.list_states(scope)?;
        let states: HashMap<ConceptId, ConceptState> = states_vec
            .into_iter()
            .map(|s| (s.concept_id.clone(), s))
            .collect();

        let state = states
            .get(concept_id)
            .cloned()
            .unwrap_or_else(|| ConceptState::new_unreviewed(scope.clone(), concept_id.clone()));
        let retrievability = queue::evaluate_retrievability(&state, now);
        let health = queue::classify_health(retrievability, policy);

        let graph = ConceptGraph::new(&concepts, &links);
        let readiness = graph.prerequisite_readiness(
            concept_id,
            |prereq_id| {
                states
                    .get(prereq_id)
                    .and_then(|s| queue::evaluate_retrievability(s, now))
            },
            policy.prerequisite_readiness_floor,
        );

        Ok(ConceptSnapshot {
            concept,
            state,
            retrievability,
            health,
            readiness,
        })
    }
}
