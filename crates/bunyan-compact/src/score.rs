//! Stage B **Information-Bottleneck Retention Scoring** and **Budgeted
//! Knapsack Selection**.
//!
//! # Formal Grounding
//!
//! In Tishby, Pereira & Bialek's **Information Bottleneck** (1999), an optimal
//! compressed representation $Z$ of context history $H$ maximizes mutual
//! information with the downstream target query/answer $Y$ while compressing
//! the source history:
//!
//! $$\max_{p(z \mid h)} I(Z; Y) - \beta \, I(H; Z)$$
//!
//! In *Context Compaction Theory* (2026), exact selection solves a **0/1
//! Knapsack** over candidate context items $x \in H$ under a hard token budget
//! $B$:
//!
//! $$\max_{S \subseteq H} \sum_{x \in S} V(x) \quad \text{s.t.} \quad \sum_{x \in S} \text{tok}(x) \le B$$
//!
//! Each item's transparent, inspectable utility $V(x)$ and value density
//! $\rho(x)$ factor into five interpretable components:
//!
//! $$V(x) = E(x) \cdot R(x, T_{\text{active}}) \cdot W(\text{kind}(x)) \cdot D(\Delta t, x) \cdot G(g(x))$$
//! $$\rho(x) = \frac{V(x)}{\max(\text{tok}(x), 1)}$$
//!
//! - $E(x)$ — Epistemic validity (`0.0` for superseded/retracted/stale, `1.0`
//!   for active/unclassified, `1.2` for contested beliefs).
//! - $R(x, T_{\text{active}})$ — Task relevance (`0.70 + 0.30 * overlap_ratio`
//!   when linked to an active task, `0.20` when linked only to inactive tasks,
//!   `0.40` when unlinked).
//! - $W(\text{kind}(x))$ — Structural weight (`SystemRule = 3.0`, `Constraint = 2.5`,
//!   ..., `ToolOutput = 0.5`).
//! - $D(\Delta t, x) = 2^{-\Delta t / h}$ — Half-life recency decay, floored at
//!   `structural_recency_floor = 0.75` for invariants (`SystemRule`,
//!   `Constraint`, `Decision`, and `Contested`) so Turn-1 laws never fade.
//! - $G(g(x)) = 2^{-\max(g(x) - 1, 0)}$ — Summary-generation anti-drift
//!   penalty (`1.0` for raw items or first-generation summaries).
//!
//! To eliminate the classic greedy knapsack failure mode (where tiny dense
//! fillers block a high-value anchor item), [`select_under_budget`] evaluates
//! **Modified Density-Greedy Knapsack** (Martello & Toth 1990), taking the
//! maximum total $V(S)$ between the density-greedy set and the best single
//! fitting item — guaranteeing at least $\frac{1}{2}$ of exact optimum in
//! $O(n \log n)$ time.

use std::cmp::Ordering;
use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::cache::sha256_hex;
use crate::item::{ContextItem, DiskPointer, ItemId, ItemKind, TaskId};

/// Tunable parameters for [`score_item`] and [`select_under_budget`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScoringConfig {
    /// Multiplier $E(x)$ applied to [`EpistemicState::Contested`](crate::EpistemicState::Contested).
    pub contested_boost: f64,
    /// Recency half-life $h$ measured in turns.
    pub half_life_turns: f64,
    /// Minimum recency factor $D(\Delta t, x)$ preserved for structural invariants
    /// (`SystemRule`, `Constraint`, `Decision`) and `Contested` beliefs.
    pub structural_recency_floor: f64,
    /// Relevance $R(x)$ when an item carries no `linked_tasks`.
    pub unlinked_task_relevance: f64,
    /// Relevance $R(x)$ when an item's `linked_tasks` are all outside `active_tasks`.
    pub inactive_task_relevance: f64,
    /// Minimum relevance $R(x)$ when an item matches at least one active task
    /// (`active_task_base_relevance + (1.0 - active_task_base_relevance) * overlap_ratio`).
    pub active_task_base_relevance: f64,
}

impl Default for ScoringConfig {
    fn default() -> Self {
        Self {
            contested_boost: 1.2,
            half_life_turns: 12.0,
            structural_recency_floor: 0.75,
            unlinked_task_relevance: 0.40,
            inactive_task_relevance: 0.20,
            active_task_base_relevance: 0.70,
        }
    }
}

impl ScoringConfig {
    /// Returns the structural constraint weight $W(\text{kind})$ for each [`ItemKind`].
    pub const fn kind_weight(&self, kind: ItemKind) -> f64 {
        match kind {
            ItemKind::SystemRule => 3.0,
            ItemKind::Constraint => 2.5,
            ItemKind::Decision => 2.2,
            ItemKind::TaskState => 2.0,
            ItemKind::Fact => 1.6,
            ItemKind::UserTurn => 1.2,
            ItemKind::AssistantTurn | ItemKind::Summary => 1.0,
            ItemKind::ToolCall => 0.7,
            ItemKind::ToolOutput => 0.5,
        }
    }
}

/// Reason why an item is pinned ahead of discretionary knapsack competition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PinReason {
    /// Immutable system rule or safety policy.
    SystemRule,
    /// Unresolved [`EpistemicState::Contested`](crate::EpistemicState::Contested) belief.
    ContestedBelief,
    /// Caller explicitly set `item.pinned = true`.
    ExplicitPin,
    /// Item sits inside the trailing `last_k_turns` raw continuity window.
    RecentTurnWindow,
}

/// Complete, auditable retention score decomposition for a single [`ContextItem`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KeepScoreBreakdown {
    /// Identifier of the scored item.
    pub item_id: ItemId,
    /// Item token length used as the knapsack weight.
    pub tokens: u32,
    /// Epistemic validity multiplier $E(x)$.
    pub epistemic_factor: f64,
    /// Task-relevance multiplier $R(x, T_{\text{active}})$.
    pub task_relevance: f64,
    /// Structural kind weight $W(\text{kind}(x))$.
    pub constraint_weight: f64,
    /// Half-life recency decay $D(\Delta t, x)$.
    pub recency_decay: f64,
    /// Anti-drift generation factor $G(g(x))$.
    pub generation_factor: f64,
    /// Composite utility $V(x) = E \cdot R \cdot W \cdot D \cdot G$.
    pub raw_value: f64,
    /// Knapsack token efficiency density $\rho(x) = V(x) / \max(\text{tok}(x), 1)$.
    pub utility_per_token: f64,
    /// Whether this item is pinned ahead of discretionary knapsack selection.
    pub is_pinned: bool,
    /// Specific pinning reason when `is_pinned` is `true`.
    pub pin_reason: Option<PinReason>,
}

/// Record of an item omitted from the active window during Stage B selection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvictedItem {
    /// Identifier of the evicted item.
    pub item_id: ItemId,
    /// Token count reclaimed by evicting this item.
    pub tokens: u32,
    /// Item's scored utility $V(x)$ at eviction time.
    pub raw_value: f64,
    /// Whether eviction occurred due to epistemic invalidation or token budget.
    pub evicted_for_epistemic: bool,
    /// Lossless pointer enabling subsequent `page_in` recovery.
    pub pointer: DiskPointer,
}

/// Full output of budgeted knapsack selection ([`select_under_budget`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KnapsackSelection {
    /// Surviving items sorted in canonical prompt order `(layer, turn_index, id)`.
    pub selected: Vec<ContextItem>,
    /// Evicted items accompanied by lossless disk pointers.
    pub evicted: Vec<EvictedItem>,
    /// Score breakdowns for every candidate evaluated (sorted by `item_id`).
    pub breakdowns: Vec<KeepScoreBreakdown>,
    /// Total tokens across `selected` (guaranteed `<= target_token_budget`).
    pub selected_tokens: u32,
    /// Tokens consumed by pinned items.
    pub pinned_tokens: u32,
    /// Pinned items that could not fit because `target_token_budget` was smaller
    /// than the aggregate pinned set.
    pub dropped_pinned: Vec<ItemId>,
    /// `true` when pinned items saturated the budget and left zero room for
    /// discretionary items (or overflowed into `dropped_pinned`).
    pub budget_exhausted_by_pins: bool,
}

/// Computes the interpretable [`KeepScoreBreakdown`] for a single [`ContextItem`].
pub fn score_item(
    item: &ContextItem,
    current_turn: u32,
    active_tasks: &[TaskId],
    last_k_turns: u32,
    config: &ScoringConfig,
) -> KeepScoreBreakdown {
    let epistemic_factor = item.epistemic.epistemic_factor(config.contested_boost);
    let task_relevance = compute_task_relevance(&item.linked_tasks, active_tasks, config);
    let constraint_weight = config.kind_weight(item.kind);

    let age_turns = f64::from(current_turn.saturating_sub(item.turn_index));
    let half_life = if config.half_life_turns > 0.0 {
        config.half_life_turns
    } else {
        1.0
    };
    let raw_decay = 0.5_f64.powf(age_turns / half_life);
    let recency_decay = if item.kind.is_structural() || item.epistemic.is_contested() {
        raw_decay.max(config.structural_recency_floor)
    } else {
        raw_decay
    };

    let excess_gen = i32::try_from(item.summary_generation.saturating_sub(1)).unwrap_or(10);
    let generation_factor = 0.5_f64.powi(excess_gen);

    let raw_value =
        epistemic_factor * task_relevance * constraint_weight * recency_decay * generation_factor;
    let denom = f64::from(item.tokens.max(1));
    let utility_per_token = raw_value / denom;

    let recent_cutoff = current_turn.saturating_add(1).saturating_sub(last_k_turns);
    let in_recent_window = last_k_turns > 0 && item.turn_index >= recent_cutoff;

    // Epistemically invalidated items never receive a pin override.
    let pin_reason = if epistemic_factor == 0.0 {
        None
    } else if item.kind == ItemKind::SystemRule {
        Some(PinReason::SystemRule)
    } else if item.epistemic.is_contested() {
        Some(PinReason::ContestedBelief)
    } else if item.pinned {
        Some(PinReason::ExplicitPin)
    } else if in_recent_window {
        Some(PinReason::RecentTurnWindow)
    } else {
        None
    };

    KeepScoreBreakdown {
        item_id: item.id.clone(),
        tokens: item.tokens,
        epistemic_factor,
        task_relevance,
        constraint_weight,
        recency_decay,
        generation_factor,
        raw_value,
        utility_per_token,
        is_pinned: pin_reason.is_some(),
        pin_reason,
    }
}

/// Runs **Modified Density-Greedy 0/1 Knapsack** over `items` under a strict
/// hard `target_token_budget`.
///
/// # Guarantees
/// - Epistemically invalidated items (`epistemic_factor == 0.0`) never survive.
/// - `selected_tokens <= target_token_budget` holds unconditionally, even if
///   the caller sets a budget smaller than the pinned set.
/// - Selected items are emitted in canonical prompt order `(layer, turn_index, id)`
///   to maximize prefix stability.
pub fn select_under_budget(
    items: &[ContextItem],
    current_turn: u32,
    active_tasks: &[TaskId],
    target_token_budget: u32,
    last_k_turns: u32,
    config: &ScoringConfig,
) -> KnapsackSelection {
    let mut entries: Vec<ScoredItemRef<'_>> = items
        .iter()
        .map(|item| ScoredItemRef {
            item,
            score: score_item(item, current_turn, active_tasks, last_k_turns, config),
        })
        .collect();

    let mut breakdowns: Vec<KeepScoreBreakdown> = entries.iter().map(|e| e.score.clone()).collect();
    breakdowns.sort_by(|a, b| a.item_id.cmp(&b.item_id));

    let mut selected = Vec::new();
    let mut evicted = Vec::new();
    let mut dropped_pinned = Vec::new();
    let mut pinned_pool = Vec::new();
    let mut discretionary_pool = Vec::new();

    for entry in entries.drain(..) {
        if entry.score.epistemic_factor == 0.0 {
            evicted.push(build_evicted(entry.item, entry.score.raw_value, true));
        } else if entry.score.is_pinned {
            pinned_pool.push(entry);
        } else {
            discretionary_pool.push(entry);
        }
    }

    // Order pins deterministically by priority tier, newest turn first, then ID.
    pinned_pool.sort_by(|a, b| {
        a.score
            .pin_reason
            .cmp(&b.score.pin_reason)
            .then_with(|| b.item.turn_index.cmp(&a.item.turn_index))
            .then_with(|| a.item.id.cmp(&b.item.id))
    });

    let mut used_tokens: u32 = 0;
    let mut budget_exhausted_by_pins = false;

    for entry in pinned_pool {
        if used_tokens.saturating_add(entry.item.tokens) <= target_token_budget {
            used_tokens = used_tokens.saturating_add(entry.item.tokens);
            selected.push(entry.item.clone());
        } else {
            budget_exhausted_by_pins = true;
            dropped_pinned.push(entry.item.id.clone());
            evicted.push(build_evicted(entry.item, entry.score.raw_value, false));
        }
    }

    let pinned_tokens = used_tokens;
    let remaining_budget = target_token_budget.saturating_sub(used_tokens);
    if remaining_budget == 0 && !discretionary_pool.is_empty() {
        budget_exhausted_by_pins = true;
    }

    let (chosen_selected, chosen_evicted) =
        run_modified_knapsack(discretionary_pool, remaining_budget);
    for item in chosen_selected {
        used_tokens = used_tokens.saturating_add(item.tokens);
        selected.push(item);
    }
    evicted.extend(chosen_evicted);

    selected.sort_by(|a, b| {
        a.layer
            .cmp(&b.layer)
            .then_with(|| a.turn_index.cmp(&b.turn_index))
            .then_with(|| a.id.cmp(&b.id))
    });
    evicted.sort_by(|a, b| a.item_id.cmp(&b.item_id));

    KnapsackSelection {
        selected,
        evicted,
        breakdowns,
        selected_tokens: used_tokens,
        pinned_tokens,
        dropped_pinned,
        budget_exhausted_by_pins,
    }
}

struct ScoredItemRef<'a> {
    item: &'a ContextItem,
    score: KeepScoreBreakdown,
}

fn run_modified_knapsack(
    mut pool: Vec<ScoredItemRef<'_>>,
    remaining_budget: u32,
) -> (Vec<ContextItem>, Vec<EvictedItem>) {
    // Strategy 1: Density-greedy pass sorted by descending utility_per_token.
    pool.sort_by(|a, b| {
        cmp_f64_desc(a.score.utility_per_token, b.score.utility_per_token)
            .then_with(|| cmp_f64_desc(a.score.raw_value, b.score.raw_value))
            .then_with(|| b.item.turn_index.cmp(&a.item.turn_index))
            .then_with(|| a.item.id.cmp(&b.item.id))
    });

    let mut greedy_indices = Vec::new();
    let mut greedy_tokens: u32 = 0;
    let mut greedy_value: f64 = 0.0;

    for (idx, entry) in pool.iter().enumerate() {
        if greedy_tokens.saturating_add(entry.item.tokens) <= remaining_budget {
            greedy_tokens = greedy_tokens.saturating_add(entry.item.tokens);
            greedy_value += entry.score.raw_value;
            greedy_indices.push(idx);
        }
    }

    // Strategy 2: Best single feasible item (Martello & Toth 1/2-OPT guarantee).
    let mut best_single_idx: Option<usize> = None;
    let mut best_single_value: f64 = 0.0;
    for (idx, entry) in pool.iter().enumerate() {
        if entry.item.tokens <= remaining_budget
            && (best_single_idx.is_none() || entry.score.raw_value > best_single_value)
        {
            best_single_idx = Some(idx);
            best_single_value = entry.score.raw_value;
        }
    }

    let chosen_set: BTreeSet<usize> = match best_single_idx {
        Some(best_idx) if best_single_value > greedy_value => {
            let mut single = BTreeSet::new();
            single.insert(best_idx);
            single
        }
        _ => greedy_indices.into_iter().collect(),
    };

    let mut selected = Vec::new();
    let mut evicted = Vec::new();
    for (idx, entry) in pool.into_iter().enumerate() {
        if chosen_set.contains(&idx) {
            selected.push(entry.item.clone());
        } else {
            evicted.push(build_evicted(entry.item, entry.score.raw_value, false));
        }
    }
    (selected, evicted)
}

fn compute_task_relevance(
    linked_tasks: &[TaskId],
    active_tasks: &[TaskId],
    config: &ScoringConfig,
) -> f64 {
    if linked_tasks.is_empty() {
        return config.unlinked_task_relevance;
    }
    let active_set: BTreeSet<&TaskId> = active_tasks.iter().collect();
    let unique_linked: BTreeSet<&TaskId> = linked_tasks.iter().collect();
    let overlap = unique_linked
        .iter()
        .filter(|task| active_set.contains(*task))
        .count();
    if overlap == 0 {
        return config.inactive_task_relevance;
    }
    let overlap_u32 = u32::try_from(overlap).unwrap_or(u32::MAX);
    let total_u32 = u32::try_from(unique_linked.len())
        .unwrap_or(u32::MAX)
        .max(1);
    let ratio = f64::from(overlap_u32) / f64::from(total_u32);
    config.active_task_base_relevance + (1.0 - config.active_task_base_relevance) * ratio
}

fn build_evicted(item: &ContextItem, raw_value: f64, evicted_for_epistemic: bool) -> EvictedItem {
    let pointer = item.disk_pointer.clone().unwrap_or_else(|| {
        let pointer_id = DiskPointer::deterministic_id(&item.scope, &item.session_id, &item.id);
        let stub = format!("[evicted: {} tokens, ref {}]", item.tokens, pointer_id);
        DiskPointer {
            pointer_id,
            item_id: item.id.clone(),
            scope: item.scope.clone(),
            session_id: item.session_id.clone(),
            original_tokens: item.tokens,
            content_sha256: sha256_hex(item.content.as_bytes()),
            summary_stub: stub,
            stub_tokens: 0,
        }
    });
    EvictedItem {
        item_id: item.id.clone(),
        tokens: item.tokens,
        raw_value,
        evicted_for_epistemic,
        pointer,
    }
}

fn cmp_f64_desc(a: f64, b: f64) -> Ordering {
    b.total_cmp(&a)
}
