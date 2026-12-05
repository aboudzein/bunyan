//! Hexagonal storage port ([`CompactStore`]) and deterministic `BTreeMap`-backed
//! in-memory reference adapter ([`InMemoryCompactStore`]).
//!
//! Every operation takes an explicit [`ScopeId`] so tenants, workspaces, and
//! independent agents share a single store cleanly without cross-scope leaks.

use std::collections::BTreeMap;

use thiserror::Error;

use crate::checkpoint::Checkpoint;
use crate::item::{
    CheckpointId, ContextItem, DiskPointer, EpistemicState, ItemId, ScopeId, SessionId,
};

/// Persistence errors returned by a [`CompactStore`] backend.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum StoreError {
    /// Requested context item does not exist in `scope`.
    #[error("item '{id}' not found in scope '{scope}'")]
    ItemNotFound {
        /// Tenant scope queried.
        scope: ScopeId,
        /// Missing item identifier.
        id: ItemId,
    },
    /// Attempted to append an item ID that already exists in `scope`.
    #[error("duplicate item '{id}' in scope '{scope}'")]
    DuplicateItem {
        /// Tenant scope.
        scope: ScopeId,
        /// Duplicate item identifier.
        id: ItemId,
    },
    /// Requested lossless disk pointer does not exist in `scope`.
    #[error("disk pointer '{pointer_id}' not found in scope '{scope}'")]
    PointerNotFound {
        /// Tenant scope queried.
        scope: ScopeId,
        /// Missing pointer identifier.
        pointer_id: String,
    },
    /// Underlying storage backend error (for example SQLite I/O or lock failure).
    #[error("storage backend error: {0}")]
    Backend(String),
}

/// Synchronous hexagonal storage port for context items, lossless disk
/// pointers, and compiled compaction checkpoints.
pub trait CompactStore {
    /// Appends a raw [`ContextItem`] to the persistent log.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::DuplicateItem`] if `(item.scope, item.id)` already exists,
    /// or [`StoreError::Backend`] on underlying persistence failures.
    fn append_item(&mut self, item: ContextItem) -> Result<(), StoreError>;

    /// Fetches a raw [`ContextItem`] scoped by `(scope, id)`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Backend`] if the underlying storage lookup fails.
    fn get_item(&self, scope: &ScopeId, id: &ItemId) -> Result<Option<ContextItem>, StoreError>;

    /// Lists all raw items belonging to `(scope, session_id)` in deterministic
    /// `(turn_index ASC, id ASC)` order.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Backend`] if the underlying storage query fails.
    fn list_session_items(
        &self,
        scope: &ScopeId,
        session_id: &SessionId,
    ) -> Result<Vec<ContextItem>, StoreError>;

    /// Updates an existing item's [`EpistemicState`] in place inside `scope`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::ItemNotFound`] if `(scope, id)` does not exist, or
    /// [`StoreError::Backend`] on underlying storage failure.
    fn update_epistemic_state(
        &mut self,
        scope: &ScopeId,
        id: &ItemId,
        epistemic: EpistemicState,
    ) -> Result<ContextItem, StoreError>;

    /// Records or updates a lossless [`DiskPointer`] while keeping the
    /// underlying raw [`ContextItem`] untouched for future `page_in`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::ItemNotFound`] if the referenced `(scope, item_id)`
    /// does not exist, or [`StoreError::Backend`] on underlying storage failure.
    fn record_disk_pointer(&mut self, pointer: DiskPointer) -> Result<(), StoreError>;

    /// Looks up a [`DiskPointer`] scoped by `(scope, pointer_id)`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Backend`] if the underlying storage lookup fails.
    fn lookup_disk_pointer(
        &self,
        scope: &ScopeId,
        pointer_id: &str,
    ) -> Result<Option<DiskPointer>, StoreError>;

    /// Persists a compiled [`Checkpoint`] inside `(checkpoint.scope, checkpoint.id)`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Backend`] if writing the checkpoint fails.
    fn save_checkpoint(&mut self, checkpoint: Checkpoint) -> Result<(), StoreError>;

    /// Returns the newest compiled [`Checkpoint`] for `(scope, session_id)`, if any.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Backend`] if querying checkpoints fails.
    fn latest_checkpoint(
        &self,
        scope: &ScopeId,
        session_id: &SessionId,
    ) -> Result<Option<Checkpoint>, StoreError>;

    /// Lists all compiled [`Checkpoint`]s for `(scope, session_id)` ordered by
    /// `(generation ASC, id ASC)`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Backend`] if listing checkpoints fails.
    fn list_checkpoints(
        &self,
        scope: &ScopeId,
        session_id: &SessionId,
    ) -> Result<Vec<Checkpoint>, StoreError>;
}

/// Deterministic zero-I/O `BTreeMap`-backed implementation of [`CompactStore`].
#[derive(Debug, Clone, Default)]
pub struct InMemoryCompactStore {
    items: BTreeMap<(ScopeId, ItemId), ContextItem>,
    pointers: BTreeMap<(ScopeId, String), DiskPointer>,
    checkpoints: BTreeMap<(ScopeId, CheckpointId), Checkpoint>,
}

impl InMemoryCompactStore {
    /// Creates an empty in-memory store.
    pub fn new() -> Self {
        Self::default()
    }
}

impl CompactStore for InMemoryCompactStore {
    fn append_item(&mut self, item: ContextItem) -> Result<(), StoreError> {
        let key = (item.scope.clone(), item.id.clone());
        if self.items.contains_key(&key) {
            return Err(StoreError::DuplicateItem {
                scope: item.scope,
                id: item.id,
            });
        }
        self.items.insert(key, item);
        Ok(())
    }

    fn get_item(&self, scope: &ScopeId, id: &ItemId) -> Result<Option<ContextItem>, StoreError> {
        Ok(self.items.get(&(scope.clone(), id.clone())).cloned())
    }

    fn list_session_items(
        &self,
        scope: &ScopeId,
        session_id: &SessionId,
    ) -> Result<Vec<ContextItem>, StoreError> {
        let mut out: Vec<ContextItem> = self
            .items
            .iter()
            .filter(|((item_scope, _), item)| item_scope == scope && &item.session_id == session_id)
            .map(|(_, item)| item.clone())
            .collect();
        out.sort_by(|a, b| {
            a.turn_index
                .cmp(&b.turn_index)
                .then_with(|| a.id.cmp(&b.id))
        });
        Ok(out)
    }

    fn update_epistemic_state(
        &mut self,
        scope: &ScopeId,
        id: &ItemId,
        epistemic: EpistemicState,
    ) -> Result<ContextItem, StoreError> {
        let key = (scope.clone(), id.clone());
        let Some(existing) = self.items.get_mut(&key) else {
            return Err(StoreError::ItemNotFound {
                scope: scope.clone(),
                id: id.clone(),
            });
        };
        existing.epistemic = epistemic;
        Ok(existing.clone())
    }

    fn record_disk_pointer(&mut self, pointer: DiskPointer) -> Result<(), StoreError> {
        let item_key = (pointer.scope.clone(), pointer.item_id.clone());
        if !self.items.contains_key(&item_key) {
            return Err(StoreError::ItemNotFound {
                scope: pointer.scope,
                id: pointer.item_id,
            });
        }
        let ptr_key = (pointer.scope.clone(), pointer.pointer_id.clone());
        self.pointers.insert(ptr_key, pointer);
        Ok(())
    }

    fn lookup_disk_pointer(
        &self,
        scope: &ScopeId,
        pointer_id: &str,
    ) -> Result<Option<DiskPointer>, StoreError> {
        Ok(self
            .pointers
            .get(&(scope.clone(), pointer_id.to_owned()))
            .cloned())
    }

    fn save_checkpoint(&mut self, checkpoint: Checkpoint) -> Result<(), StoreError> {
        let key = (checkpoint.scope.clone(), checkpoint.id.clone());
        self.checkpoints.insert(key, checkpoint);
        Ok(())
    }

    fn latest_checkpoint(
        &self,
        scope: &ScopeId,
        session_id: &SessionId,
    ) -> Result<Option<Checkpoint>, StoreError> {
        let mut all = self.list_checkpoints(scope, session_id)?;
        Ok(all.pop())
    }

    fn list_checkpoints(
        &self,
        scope: &ScopeId,
        session_id: &SessionId,
    ) -> Result<Vec<Checkpoint>, StoreError> {
        let mut out: Vec<Checkpoint> = self
            .checkpoints
            .iter()
            .filter(|((cp_scope, _), cp)| cp_scope == scope && &cp.session_id == session_id)
            .map(|(_, cp)| cp.clone())
            .collect();
        out.sort_by(|a, b| {
            a.generation
                .cmp(&b.generation)
                .then_with(|| a.id.cmp(&b.id))
        });
        Ok(out)
    }
}
