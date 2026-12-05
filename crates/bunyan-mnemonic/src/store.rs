//! Hexagonal persistence boundary ([`MnemonicStore`]) and a clean [`InMemoryStore`].
//!
//! `bunyan-mnemonic` deliberately stays agnostic about *where* concepts, links,
//! states, and review logs live. Any relational database, embedded key-value
//! store, or markdown folder can implement [`MnemonicStore`] while inheriting the
//! exact same FSRS scheduler, concept graph, and queue logic.
//!
//! [`InMemoryStore`] implements the port using ordered `BTreeMap` collections so
//! tests, examples, and teaching walkthroughs run deterministically with zero setup.

use std::collections::BTreeMap;

use thiserror::Error;

use crate::concept::{Concept, ConceptId, ConceptLink, ReviewRecord, ScopeId};
use crate::queue::ConceptState;

/// Errors returned by [`MnemonicStore`] implementations.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum StoreError {
    /// Referenced concept does not exist in the specified scope.
    #[error("concept '{concept_id}' not found in scope '{scope}'")]
    ConceptNotFound {
        /// Multi-tenant scope searched.
        scope: ScopeId,
        /// Missing concept identifier.
        concept_id: ConceptId,
    },

    /// Attempted to link or access concepts across mismatched scopes.
    #[error("cannot link concepts across scopes (expected '{expected}', found '{actual}')")]
    CrossScopeLink {
        /// Link's declared scope.
        expected: ScopeId,
        /// Mismatched endpoint scope.
        actual: ScopeId,
    },

    /// Backend-specific persistence error.
    #[error("storage backend error: {0}")]
    Backend(String),
}

/// Hexagonal storage port for multi-tenant concept memory.
///
/// Every method accepts a [`ScopeId`] (or scope-tagged struct) so implementations
/// enforce tenant/corpus isolation at the storage boundary.
pub trait MnemonicStore {
    /// Inserts or replaces a concept within its declared [`ScopeId`].
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] if persistence fails.
    fn upsert_concept(&mut self, concept: Concept) -> Result<(), StoreError>;

    /// Fetches a single concept by `(scope, id)`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] if the backend fails.
    fn get_concept(&self, scope: &ScopeId, id: &ConceptId) -> Result<Option<Concept>, StoreError>;

    /// Lists all concepts belonging to `scope`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] if the backend fails.
    fn list_concepts(&self, scope: &ScopeId) -> Result<Vec<Concept>, StoreError>;

    /// Persists a directed [`ConceptLink`] after verifying both endpoints exist
    /// inside `link.scope`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::ConceptNotFound`] if either endpoint is missing in `link.scope`.
    fn add_link(&mut self, link: ConceptLink) -> Result<(), StoreError>;

    /// Lists all concept links belonging to `scope`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] if the backend fails.
    fn list_links(&self, scope: &ScopeId) -> Result<Vec<ConceptLink>, StoreError>;

    /// Fetches the current scheduling [`ConceptState`] for `(scope, id)`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] if the backend fails.
    fn get_state(
        &self,
        scope: &ScopeId,
        id: &ConceptId,
    ) -> Result<Option<ConceptState>, StoreError>;

    /// Inserts or updates a [`ConceptState`] within `state.scope`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] if persistence fails.
    fn put_state(&mut self, state: ConceptState) -> Result<(), StoreError>;

    /// Lists all scheduling states belonging to `scope`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] if the backend fails.
    fn list_states(&self, scope: &ScopeId) -> Result<Vec<ConceptState>, StoreError>;

    /// Appends an immutable [`ReviewRecord`] to the scope's review history.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] if persistence fails.
    fn append_review(&mut self, record: ReviewRecord) -> Result<(), StoreError>;

    /// Lists all recorded reviews for `(scope, concept_id)` in chronological append order.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] if the backend fails.
    fn list_reviews(
        &self,
        scope: &ScopeId,
        concept_id: &ConceptId,
    ) -> Result<Vec<ReviewRecord>, StoreError>;
}

/// Deterministic, scope-isolated in-memory implementation of [`MnemonicStore`].
#[derive(Debug, Default, Clone)]
pub struct InMemoryStore {
    concepts: BTreeMap<(ScopeId, ConceptId), Concept>,
    links: BTreeMap<ScopeId, Vec<ConceptLink>>,
    states: BTreeMap<(ScopeId, ConceptId), ConceptState>,
    reviews: BTreeMap<(ScopeId, ConceptId), Vec<ReviewRecord>>,
}

impl InMemoryStore {
    /// Creates an empty in-memory store.
    pub fn new() -> Self {
        Self::default()
    }
}

impl MnemonicStore for InMemoryStore {
    fn upsert_concept(&mut self, concept: Concept) -> Result<(), StoreError> {
        let key = (concept.scope.clone(), concept.id.clone());
        self.concepts.insert(key, concept);
        Ok(())
    }

    fn get_concept(&self, scope: &ScopeId, id: &ConceptId) -> Result<Option<Concept>, StoreError> {
        Ok(self.concepts.get(&(scope.clone(), id.clone())).cloned())
    }

    fn list_concepts(&self, scope: &ScopeId) -> Result<Vec<Concept>, StoreError> {
        Ok(self
            .concepts
            .iter()
            .filter(|((s, _), _)| s == scope)
            .map(|(_, c)| c.clone())
            .collect())
    }

    fn add_link(&mut self, link: ConceptLink) -> Result<(), StoreError> {
        let from_key = (link.scope.clone(), link.from.clone());
        if !self.concepts.contains_key(&from_key) {
            return Err(StoreError::ConceptNotFound {
                scope: link.scope,
                concept_id: link.from,
            });
        }
        let to_key = (link.scope.clone(), link.to.clone());
        if !self.concepts.contains_key(&to_key) {
            return Err(StoreError::ConceptNotFound {
                scope: link.scope,
                concept_id: link.to,
            });
        }

        let scope_links = self.links.entry(link.scope.clone()).or_default();
        // Avoid duplicate identical edges while allowing rationale updates.
        if let Some(existing) = scope_links
            .iter_mut()
            .find(|l| l.from == link.from && l.to == link.to && l.kind == link.kind)
        {
            *existing = link;
        } else {
            scope_links.push(link);
        }
        Ok(())
    }

    fn list_links(&self, scope: &ScopeId) -> Result<Vec<ConceptLink>, StoreError> {
        Ok(self.links.get(scope).cloned().unwrap_or_default())
    }

    fn get_state(
        &self,
        scope: &ScopeId,
        id: &ConceptId,
    ) -> Result<Option<ConceptState>, StoreError> {
        Ok(self.states.get(&(scope.clone(), id.clone())).cloned())
    }

    fn put_state(&mut self, state: ConceptState) -> Result<(), StoreError> {
        let key = (state.scope.clone(), state.concept_id.clone());
        self.states.insert(key, state);
        Ok(())
    }

    fn list_states(&self, scope: &ScopeId) -> Result<Vec<ConceptState>, StoreError> {
        Ok(self
            .states
            .iter()
            .filter(|((s, _), _)| s == scope)
            .map(|(_, st)| st.clone())
            .collect())
    }

    fn append_review(&mut self, record: ReviewRecord) -> Result<(), StoreError> {
        let key = (record.scope.clone(), record.concept_id.clone());
        self.reviews.entry(key).or_default().push(record);
        Ok(())
    }

    fn list_reviews(
        &self,
        scope: &ScopeId,
        concept_id: &ConceptId,
    ) -> Result<Vec<ReviewRecord>, StoreError> {
        Ok(self
            .reviews
            .get(&(scope.clone(), concept_id.clone()))
            .cloned()
            .unwrap_or_default())
    }
}
