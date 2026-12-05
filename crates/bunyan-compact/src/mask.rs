//! Stage A deterministic **Observation Masking** and **Epistemic Pruning**.
//!
//! # Scientific Intuition
//!
//! Empirical agent benchmarks (*The Complexity Trap*, `JetBrains` Research & TUM,
//! `NeurIPS` 2025) demonstrate that coding-agent context bloat is overwhelmingly
//! dominated by stale **tool observations** (stack traces, directory dumps,
//! test logs) rather than reasoning turns. Simply masking bulky `ToolOutput`
//! payloads outside a recent observation window `W` with compact disk
//! references cuts inference cost by 50–57% while matching or outperforming
//! lossy LLM summarization on downstream solve rates.
//!
//! Crucially, Stage A pairs observation masking with **Epistemic Pruning**:
//! any item whose [`EpistemicState`] is `Superseded`, `Retracted`, or
//! `StaleDependent` is evicted immediately to a lossless [`DiskPointer`] so
//! outdated facts stop acting as high-similarity distractors (*Context Rot*,
//! Chroma 2025). [`EpistemicState::Contested`] items are **never** pruned here
//! so unresolved contradictions stay surfaced for explicit adjudication.
//!
//! # Token Conservation Invariant
//!
//! For any input slice, Stage A guarantees exact accounting:
//!
//! ```text
//! tokens_after + tokens_saved_by_masking + tokens_saved_by_epistemic_pruning == tokens_before
//! ```

use serde::{Deserialize, Serialize};

use crate::cache::sha256_hex;
use crate::item::{ContextItem, DiskPointer, EpistemicState, ItemId, ItemKind, estimate_tokens};

/// Policy governing Stage A deterministic masking and epistemic pruning.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MaskPolicy {
    /// Number of trailing turns `W` whose `ToolOutput` items stay unmasked in full.
    ///
    /// An item is considered outside the window when
    /// `item.turn_index < current_turn.saturating_sub(observation_window_turns)`.
    pub observation_window_turns: u32,
    /// Minimum token count required before an aged `ToolOutput` is masked.
    pub min_mask_tokens: u32,
    /// Optional fixed stub token count (primarily for deterministic benchmarking
    /// or host-calibrated stub billing; `None` estimates tokens directly from the
    /// rendered stub string).
    pub fixed_stub_tokens: Option<u32>,
    /// Whether `Superseded`, `Retracted`, and `StaleDependent` items are pruned
    /// directly in Stage A (recommended: `true`).
    pub prune_epistemic: bool,
}

impl Default for MaskPolicy {
    fn default() -> Self {
        Self {
            observation_window_turns: 10,
            min_mask_tokens: 200,
            fixed_stub_tokens: None,
            prune_epistemic: true,
        }
    }
}

/// Audit record for a single bulky `ToolOutput` replaced by a compact lossless pointer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MaskedObservation {
    /// Identifier of the masked item.
    pub item_id: ItemId,
    /// Raw token length prior to masking.
    pub original_tokens: u32,
    /// Compact stub token length remaining inside the prompt.
    pub stub_tokens: u32,
    /// Exact tokens reclaimed (`original_tokens - stub_tokens`).
    pub tokens_saved: u32,
    /// Lossless pointer referencing the full raw item on disk.
    pub pointer: DiskPointer,
}

/// Audit record for an item evicted by Stage A epistemic pruning.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpistemicPruneRecord {
    /// Identifier of the pruned item.
    pub item_id: ItemId,
    /// Epistemic reason (`Superseded`, `Retracted`, or `StaleDependent`).
    pub reason: EpistemicState,
    /// Raw token length evicted from the active window.
    pub original_tokens: u32,
    /// Lossless pointer preserving auditability and `page_in` recovery.
    pub pointer: DiskPointer,
}

/// Complete output of Stage A (`run_stage_a`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaskStageOutcome {
    /// Items forwarded to Stage B information-bottleneck scoring.
    pub surviving: Vec<ContextItem>,
    /// Items archived out of the window because they hold invalidated beliefs.
    pub pruned_epistemic: Vec<EpistemicPruneRecord>,
    /// Bulky tool outputs masked in place with compact lossless disk pointers.
    pub masked_records: Vec<MaskedObservation>,
    /// Total tokens across all input items before Stage A.
    pub tokens_before: u32,
    /// Total tokens across `surviving` after Stage A.
    pub tokens_after: u32,
    /// Sum of tokens reclaimed by replacing aged `ToolOutput` items with stubs.
    pub tokens_saved_by_masking: u32,
    /// Sum of tokens reclaimed by pruning invalidated beliefs.
    pub tokens_saved_by_epistemic_pruning: u32,
    /// Overall Stage A retention yield `(tokens_before - tokens_after) / tokens_before`.
    pub mask_yield_ratio: f64,
}

/// Runs Stage A deterministic observation masking and epistemic pruning over `items`.
///
/// The original `items` slice is never mutated in place; `surviving` holds
/// cloned items with masked stubs swapped into place while [`DiskPointer`]
/// entries preserve SHA-256 digests of the untouched raw bytes for [`page_in`](crate::CompactEngine::page_in).
pub fn run_stage_a(
    items: &[ContextItem],
    current_turn: u32,
    policy: &MaskPolicy,
) -> MaskStageOutcome {
    let window_cutoff = current_turn.saturating_sub(policy.observation_window_turns);

    let mut surviving = Vec::with_capacity(items.len());
    let mut pruned_epistemic = Vec::new();
    let mut masked_records = Vec::new();
    let mut tokens_before: u32 = 0;
    let mut tokens_after: u32 = 0;
    let mut tokens_saved_by_masking: u32 = 0;
    let mut tokens_saved_by_epistemic_pruning: u32 = 0;

    for item in items {
        tokens_before = tokens_before.saturating_add(item.tokens);

        if policy.prune_epistemic && item.epistemic.is_prunable() {
            let pointer_id = DiskPointer::deterministic_id(&item.scope, &item.session_id, &item.id);
            let stub = format!(
                "[pruned: {}, {} tokens, ref {}]",
                item.epistemic.kind_tag(),
                item.tokens,
                pointer_id
            );
            let stub_tokens = estimate_tokens(&stub).min(item.tokens);
            let pointer = DiskPointer {
                pointer_id,
                item_id: item.id.clone(),
                scope: item.scope.clone(),
                session_id: item.session_id.clone(),
                original_tokens: item.tokens,
                content_sha256: sha256_hex(item.content.as_bytes()),
                summary_stub: stub,
                stub_tokens,
            };
            tokens_saved_by_epistemic_pruning =
                tokens_saved_by_epistemic_pruning.saturating_add(item.tokens);
            pruned_epistemic.push(EpistemicPruneRecord {
                item_id: item.id.clone(),
                reason: item.epistemic.clone(),
                original_tokens: item.tokens,
                pointer,
            });
            continue;
        }

        let eligible_for_mask = item.kind == ItemKind::ToolOutput
            && item.disk_pointer.is_none()
            && item.tokens >= policy.min_mask_tokens
            && item.turn_index < window_cutoff;

        if eligible_for_mask {
            let pointer_id = DiskPointer::deterministic_id(&item.scope, &item.session_id, &item.id);
            let stub = format!("[masked: {} tokens, ref {}]", item.tokens, pointer_id);
            let stub_tokens = policy
                .fixed_stub_tokens
                .unwrap_or_else(|| estimate_tokens(&stub))
                .min(item.tokens);
            let tokens_saved = item.tokens.saturating_sub(stub_tokens);

            let pointer = DiskPointer {
                pointer_id,
                item_id: item.id.clone(),
                scope: item.scope.clone(),
                session_id: item.session_id.clone(),
                original_tokens: item.tokens,
                content_sha256: sha256_hex(item.content.as_bytes()),
                summary_stub: stub.clone(),
                stub_tokens,
            };

            let mut masked_item = item.clone();
            masked_item.content = stub;
            masked_item.tokens = stub_tokens;
            masked_item.disk_pointer = Some(pointer.clone());

            tokens_after = tokens_after.saturating_add(stub_tokens);
            tokens_saved_by_masking = tokens_saved_by_masking.saturating_add(tokens_saved);

            masked_records.push(MaskedObservation {
                item_id: item.id.clone(),
                original_tokens: item.tokens,
                stub_tokens,
                tokens_saved,
                pointer,
            });
            surviving.push(masked_item);
            continue;
        }

        tokens_after = tokens_after.saturating_add(item.tokens);
        surviving.push(item.clone());
    }

    let mask_yield_ratio = if tokens_before == 0 {
        0.0
    } else {
        f64::from(tokens_before.saturating_sub(tokens_after)) / f64::from(tokens_before)
    };

    MaskStageOutcome {
        surviving,
        pruned_epistemic,
        masked_records,
        tokens_before,
        tokens_after,
        tokens_saved_by_masking,
        tokens_saved_by_epistemic_pruning,
        mask_yield_ratio,
    }
}
