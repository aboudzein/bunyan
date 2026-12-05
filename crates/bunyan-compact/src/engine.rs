//! End-to-end [`CompactEngine`] façade coordinating Stage A masking &
//! epistemic pruning, Stage B information-bottleneck knapsack selection,
//! `MemGPT` virtual-context checkpoint compilation, lossless `page_in`, and
//! KV-cache cost estimation.

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::cache::{
    CacheCostComparison, CachePricing, SessionCacheMetrics, TriggerConfig, TriggerEvaluation,
    compare_cache_strategies, evaluate_trigger, sha256_hex,
};
use crate::checkpoint::{
    Checkpoint, CheckpointError, CompileCheckpointInput, Summarizer, compile_checkpoint,
    compile_checkpoint_with_summarizer,
};
use crate::item::{
    CheckpointId, ContextItem, DiskPointer, EpistemicState, ItemId, ScopeId, SessionId, TaskId,
    Timestamp,
};
use crate::mask::{MaskPolicy, run_stage_a};
use crate::score::{KeepScoreBreakdown, ScoringConfig, select_under_budget};
use crate::store::{CompactStore, StoreError};

/// Unified errors returned by [`CompactEngine`].
#[derive(Debug, Error)]
pub enum CompactError {
    /// Storage layer error.
    #[error(transparent)]
    Store(#[from] StoreError),
    /// Checkpoint or anti-drift summarization error.
    #[error(transparent)]
    Checkpoint(#[from] CheckpointError),
    /// Caller supplied a zero budget or invalid configuration.
    #[error("invalid compaction request: {0}")]
    InvalidRequest(String),
}

/// Complete engine policy configuration aggregating Stage A, Stage B, KV-cache
/// pricing, and trigger thresholds.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct CompactConfig {
    /// Stage A deterministic observation masking and epistemic pruning policy.
    pub mask: MaskPolicy,
    /// Stage B information-bottleneck scoring parameters.
    pub scoring: ScoringConfig,
    /// Provider KV-cache write/read pricing and TTL configuration.
    pub pricing: CachePricing,
    /// Warm-resume vs. in-place-mask vs. cold-reset trigger thresholds.
    pub trigger: TriggerConfig,
}

/// Request arguments passed to [`CompactEngine::compact`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactRequest {
    /// Multi-tenant workspace scope.
    pub scope: ScopeId,
    /// Session identifier inside `scope`.
    pub session_id: SessionId,
    /// Current turn index (used for observation window and recency decay).
    pub current_turn: u32,
    /// Compilation timestamp.
    pub timestamp: Timestamp,
    /// Hard upper token budget enforced across the surviving checkpoint.
    pub target_token_budget: u32,
    /// Number of trailing turns pinned unconditionally for short-term continuity.
    pub last_k_turns: u32,
    /// Currently active tasks driving task-relevance scoring.
    pub active_tasks: Vec<TaskId>,
    /// Optional dynamic Layer 3 wake packet items placed strictly at the tail.
    pub wake_items: Vec<ContextItem>,
    /// Optional explicit checkpoint ID (defaults to `ckpt-<session>-g<gen>`).
    pub checkpoint_id: Option<CheckpointId>,
    /// Expected remaining session turns (`K`) for KV-cache ROI projection.
    pub remaining_turns: u32,
    /// Expected average new tokens per future turn (`d`).
    pub avg_new_tokens_per_turn: u32,
    /// Idle duration in seconds since the prior provider request.
    pub idle_secs: u64,
}

/// Transparent audit receipt emitted by every [`CompactEngine::compact`] run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompactionReceipt {
    /// Compiled MemGPT-style checkpoint persisted into the store.
    pub checkpoint: Checkpoint,
    /// Total tokens across the session before compaction.
    pub tokens_before: u32,
    /// Surviving tokens in the compiled checkpoint (bounded by `target_token_budget`
    /// plus any caller-injected `wake_items`).
    pub tokens_after: u32,
    /// Number of bulky `ToolOutput` items masked in place by Stage A.
    pub masked_count: usize,
    /// Number of items hard-evicted by Stage A epistemic pruning.
    pub epistemically_pruned_count: usize,
    /// Number of items evicted by Stage B knapsack budget selection.
    pub knapsack_evicted_count: usize,
    /// Tokens reclaimed purely by Stage A masking.
    pub tokens_saved_by_masking: u32,
    /// Tokens reclaimed purely by Stage A epistemic pruning.
    pub tokens_saved_by_epistemic_pruning: u32,
    /// Lossless pointers persisted in the store for future `page_in`.
    pub evicted_pointers: Vec<DiskPointer>,
    /// Per-item score decomposition produced during Stage B.
    pub score_breakdowns: Vec<KeepScoreBreakdown>,
    /// Pinned items dropped only when the caller's budget was smaller than all pins.
    pub dropped_pinned: Vec<ItemId>,
    /// Projected multi-turn KV-cache cost comparison (`BrokenPrefix` vs.
    /// `StratifiedWarm` vs. `ColdReset`).
    pub cache_cost_comparison: CacheCostComparison,
}

/// Result returned by [`CompactEngine::page_in`] verifying lossless recovery.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PagedInItem {
    /// Pointer metadata used for retrieval.
    pub pointer: DiskPointer,
    /// Full raw [`ContextItem`] recovered from persistent storage.
    pub item: ContextItem,
    /// `true` iff `sha256_hex(item.content.as_bytes()) == pointer.content_sha256`.
    pub integrity_verified: bool,
}

/// Request inputs for [`CompactEngine::evaluate_trigger`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TriggerCheckRequest {
    /// Multi-tenant workspace scope.
    pub scope: ScopeId,
    /// Session identifier inside `scope`.
    pub session_id: SessionId,
    /// Current turn index.
    pub current_turn: u32,
    /// Projected post-compaction token size if compacted now.
    pub projected_compact_tokens: u32,
    /// Remaining turns `K` expected in the session.
    pub remaining_turns: u32,
    /// Average new tokens per turn `d`.
    pub avg_new_tokens_per_turn: u32,
    /// Dynamic tail wake packet tokens `w`.
    pub wake_packet_tokens: u32,
    /// Seconds elapsed since previous provider request.
    pub idle_secs: u64,
}

/// Primary zero-I/O context compaction orchestrator parameterized over [`CompactStore`].
#[derive(Debug, Clone)]
pub struct CompactEngine<S: CompactStore> {
    store: S,
    config: CompactConfig,
}

impl<S: CompactStore> CompactEngine<S> {
    /// Creates an engine with default configuration around `store`.
    pub fn with_defaults(store: S) -> Self {
        Self {
            store,
            config: CompactConfig::default(),
        }
    }

    /// Creates an engine with explicit configuration around `store`.
    pub const fn new(store: S, config: CompactConfig) -> Self {
        Self { store, config }
    }

    /// Borrows the underlying store immutably.
    pub const fn store(&self) -> &S {
        &self.store
    }

    /// Borrows the underlying store mutably.
    pub const fn store_mut(&mut self) -> &mut S {
        &mut self.store
    }

    /// Borrows the active engine configuration.
    pub const fn config(&self) -> &CompactConfig {
        &self.config
    }

    /// Appends a raw [`ContextItem`] to the store.
    ///
    /// # Errors
    ///
    /// Returns [`CompactError::Store`] if `(item.scope, item.id)` already exists
    /// or the storage backend fails.
    pub fn append_item(&mut self, item: ContextItem) -> Result<(), CompactError> {
        self.store.append_item(item)?;
        Ok(())
    }

    /// Transitions an item's [`EpistemicState`] inside `scope` (for instance
    /// marking an old decision `Superseded` or an observation `StaleDependent`
    /// when `bunyan-revision` emits an invalidation cascade).
    ///
    /// # Errors
    ///
    /// Returns [`CompactError::Store`] if `(scope, id)` is missing or updating
    /// the backend store fails.
    pub fn mark_epistemic(
        &mut self,
        scope: &ScopeId,
        id: &ItemId,
        epistemic: EpistemicState,
    ) -> Result<ContextItem, CompactError> {
        Ok(self.store.update_epistemic_state(scope, id, epistemic)?)
    }

    /// Inspects a session's current tokens, maskable `ToolOutput` volume,
    /// epistemic dirtiness, and provider TTL to recommend [`TriggerAction`](crate::TriggerAction).
    ///
    /// # Errors
    ///
    /// Returns [`CompactError::Store`] if reading session items fails.
    pub fn evaluate_trigger(
        &self,
        req: &TriggerCheckRequest,
    ) -> Result<TriggerEvaluation, CompactError> {
        let items = self.store.list_session_items(&req.scope, &req.session_id)?;
        let stage_a = run_stage_a(&items, req.current_turn, &self.config.mask);
        let metrics = SessionCacheMetrics {
            current_tokens: stage_a.tokens_before,
            projected_compact_tokens: req.projected_compact_tokens.min(stage_a.tokens_before),
            remaining_turns: req.remaining_turns,
            avg_new_tokens_per_turn: req.avg_new_tokens_per_turn,
            wake_packet_tokens: req.wake_packet_tokens,
            idle_secs: req.idle_secs,
            maskable_tokens: stage_a.tokens_saved_by_masking,
            epistemic_dirty_tokens: stage_a.tokens_saved_by_epistemic_pruning,
        };
        Ok(evaluate_trigger(
            &metrics,
            &self.config.pricing,
            &self.config.trigger,
        ))
    }

    /// Runs the full two-stage compaction pipeline without lossy prose summarization.
    ///
    /// # Errors
    ///
    /// Returns [`CompactError::Store`] if loading session items or persisting
    /// disk pointers/checkpoints fails.
    pub fn compact(&mut self, req: CompactRequest) -> Result<CompactionReceipt, CompactError> {
        self.run_compact::<crate::checkpoint::DeterministicExtractiveSummarizer>(req, None, 0)
    }

    /// Runs the full two-stage compaction pipeline with an optional [`Summarizer`]
    /// over strictly raw (`summary_generation == 0`) Stage B evicted items.
    ///
    /// # Errors
    ///
    /// Returns [`CompactError::Checkpoint`] if the anti-drift guard rejects any
    /// input or `summarizer` fails, or [`CompactError::Store`] on storage failure.
    pub fn compact_with_summarizer<M: Summarizer>(
        &mut self,
        req: CompactRequest,
        summarizer: &M,
        max_summary_tokens: u32,
    ) -> Result<CompactionReceipt, CompactError> {
        self.run_compact(req, Some(summarizer), max_summary_tokens)
    }

    /// Restores the original unmasked raw [`ContextItem`] for a [`DiskPointer`]
    /// and verifies its SHA-256 integrity digest.
    ///
    /// # Errors
    ///
    /// Returns [`CompactError::Store`] (`PointerNotFound` / `ItemNotFound`) if
    /// the pointer or underlying raw item is absent in `scope`.
    pub fn page_in(&self, scope: &ScopeId, pointer_id: &str) -> Result<PagedInItem, CompactError> {
        let Some(pointer) = self.store.lookup_disk_pointer(scope, pointer_id)? else {
            return Err(CompactError::Store(StoreError::PointerNotFound {
                scope: scope.clone(),
                pointer_id: pointer_id.to_owned(),
            }));
        };
        let Some(item) = self.store.get_item(scope, &pointer.item_id)? else {
            return Err(CompactError::Store(StoreError::ItemNotFound {
                scope: scope.clone(),
                id: pointer.item_id,
            }));
        };
        let actual_hash = sha256_hex(item.content.as_bytes());
        Ok(PagedInItem {
            integrity_verified: actual_hash == pointer.content_sha256,
            pointer,
            item,
        })
    }

    /// Pure KV-cache cost estimator comparing `BrokenPrefix`, `StratifiedWarm`,
    /// and `ColdReset`.
    pub fn estimate_cache_cost(
        &self,
        current_tokens: u32,
        compact_tokens: u32,
        remaining_turns: u32,
        avg_new_tokens_per_turn: u32,
        wake_packet_tokens: u32,
        idle_secs: u64,
    ) -> CacheCostComparison {
        compare_cache_strategies(
            current_tokens,
            compact_tokens,
            remaining_turns,
            avg_new_tokens_per_turn,
            wake_packet_tokens,
            idle_secs,
            &self.config.pricing,
        )
    }

    fn run_compact<M: Summarizer>(
        &mut self,
        req: CompactRequest,
        summarizer: Option<&M>,
        max_summary_tokens: u32,
    ) -> Result<CompactionReceipt, CompactError> {
        let items = self.store.list_session_items(&req.scope, &req.session_id)?;
        let stage_a = run_stage_a(&items, req.current_turn, &self.config.mask);
        let stage_b = select_under_budget(
            &stage_a.surviving,
            req.current_turn,
            &req.active_tasks,
            req.target_token_budget,
            req.last_k_turns,
            &self.config.scoring,
        );

        let mut all_pointers = Vec::new();
        for pruned in &stage_a.pruned_epistemic {
            self.store.record_disk_pointer(pruned.pointer.clone())?;
            all_pointers.push(pruned.pointer.clone());
        }
        for masked in &stage_a.masked_records {
            self.store.record_disk_pointer(masked.pointer.clone())?;
            all_pointers.push(masked.pointer.clone());
        }
        for evicted in &stage_b.evicted {
            self.store.record_disk_pointer(evicted.pointer.clone())?;
            all_pointers.push(evicted.pointer.clone());
        }

        let generation = self
            .store
            .latest_checkpoint(&req.scope, &req.session_id)?
            .map_or(1, |prev| prev.generation.saturating_add(1));

        let checkpoint_id = req
            .checkpoint_id
            .unwrap_or_else(|| CheckpointId::new(format!("ckpt-{}-g{generation}", req.session_id)));

        let compile_input = CompileCheckpointInput {
            id: checkpoint_id,
            scope: req.scope.clone(),
            session_id: req.session_id.clone(),
            created_at: req.timestamp,
            at_turn: req.current_turn,
            generation,
            selected: &stage_b.selected,
            evicted_pointers: all_pointers,
            wake_packet: req.wake_items,
        };

        let checkpoint = match summarizer {
            Some(model) => {
                let raw_evicted: Vec<ContextItem> = stage_b
                    .evicted
                    .iter()
                    .filter(|ev| !ev.evicted_for_epistemic)
                    .filter_map(|ev| self.store.get_item(&req.scope, &ev.item_id).ok().flatten())
                    .filter(|item| {
                        item.summary_generation == 0 && item.kind != crate::ItemKind::Summary
                    })
                    .collect();
                compile_checkpoint_with_summarizer(
                    compile_input,
                    &raw_evicted,
                    model,
                    max_summary_tokens,
                    &req.active_tasks,
                )?
            }
            None => compile_checkpoint(compile_input),
        };

        self.store.save_checkpoint(checkpoint.clone())?;

        let wake_tokens = checkpoint.prefix_fingerprint.wake_tokens;
        let cache_cost_comparison = compare_cache_strategies(
            stage_a.tokens_before,
            checkpoint.total_tokens,
            req.remaining_turns,
            req.avg_new_tokens_per_turn,
            wake_tokens,
            req.idle_secs,
            &self.config.pricing,
        );

        let tokens_after = checkpoint.total_tokens;
        let evicted_pointers = checkpoint.evicted_pointers.clone();

        Ok(CompactionReceipt {
            checkpoint,
            tokens_before: stage_a.tokens_before,
            tokens_after,
            masked_count: stage_a.masked_records.len(),
            epistemically_pruned_count: stage_a.pruned_epistemic.len(),
            knapsack_evicted_count: stage_b.evicted.len(),
            tokens_saved_by_masking: stage_a.tokens_saved_by_masking,
            tokens_saved_by_epistemic_pruning: stage_a.tokens_saved_by_epistemic_pruning,
            evicted_pointers,
            score_breakdowns: stage_b.breakdowns,
            dropped_pinned: stage_b.dropped_pinned,
            cache_cost_comparison,
        })
    }
}
