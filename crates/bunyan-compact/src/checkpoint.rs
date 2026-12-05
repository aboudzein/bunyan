//! **Anti-Drift Structured Checkpoint Compiler** (`MemGPT` OS Virtual Context,
//! Packer et al. 2023).
//!
//! # Why Summary-of-Summary Loops Drift
//!
//! By the **Data Processing Inequality** (Cover & Thomas 2006), repeated
//! lossy transformations form a Markov chain `H -> Z1 -> Z2 -> ... -> Zg`
//! satisfying:
//!
//! ```text
//! I(H; Y) >= I(Z1; Y) >= I(Z2; Y) >= ... >= I(Zg; Y)
//! ```
//!
//! Each recursive re-summarization step irrevocably erases crisp edge cases,
//! constraints, and provenance—a failure mode empirically verified by Chroma's
//! *Context Rot* experiments. `bunyan-compact` prevents recursive summary
//! telephone in two ways:
//!
//! 1. **Compile structured state directly from the durable store** (immutable
//!    system rules, active constraints & decisions, open `Contested` conflicts,
//!    active task state, recent raw `last_k` turns, and a lossless
//!    [`DiskPointer`] index for `page_in`).
//! 2. **Enforce an explicit `summary_generation == 0` guard** ([`validate_anti_drift`])
//!    whenever an optional [`Summarizer`] port synthesizes a prose digest:
//!    items with `summary_generation >= 1` or [`ItemKind::Summary`] are
//!    rejected with [`CheckpointError::RecursiveSummaryDrift`].

use std::collections::BTreeMap;
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::cache::{PrefixFingerprint, StratifiedPrompt};
use crate::item::{
    CacheLayer, CheckpointId, ContextItem, DiskPointer, ItemId, ItemKind, ScopeId, SessionId,
    TaskId, Timestamp, estimate_tokens,
};

/// Errors emitted while compiling checkpoints or enforcing anti-drift bounds.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum CheckpointError {
    /// Attempted to feed an already-summarized item into a [`Summarizer`].
    #[error(
        "anti-drift violation on item '{item_id}': summary_generation {generation} >= 1 cannot be re-summarized"
    )]
    RecursiveSummaryDrift {
        /// Offending item identifier.
        item_id: ItemId,
        /// Observed summary generation depth.
        generation: u32,
    },
    /// External or custom [`Summarizer`] failed.
    #[error("summarizer failed: {0}")]
    SummarizerFailed(String),
}

/// Request passed to an optional [`Summarizer`] over strictly raw (`generation == 0`) items.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SummaryRequest {
    /// Strictly non-summary raw items evicted or queued for prose compression.
    pub raw_items: Vec<ContextItem>,
    /// Target token ceiling for the returned [`SummaryDraft`].
    pub max_tokens: u32,
    /// Active task focus guiding salient extractive selection.
    pub active_tasks: Vec<TaskId>,
}

/// Anchored first-generation prose summary produced by a [`Summarizer`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SummaryDraft {
    /// Compiled prose digest.
    pub content: String,
    /// Token count of `content`.
    pub tokens: u32,
    /// Raw item identifiers grounding this summary (never empty when summarizing items).
    pub source_item_ids: Vec<ItemId>,
    /// Always `1` for freshly compiled raw-provenance summaries.
    pub generation: u32,
}

/// Hexagonal model port for optional prose summarization of raw context items.
pub trait Summarizer {
    /// Summarizes strictly raw items (`generation == 0`) into a provenance-anchored digest.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::RecursiveSummaryDrift`] if any input item has
    /// `summary_generation >= 1`, or [`CheckpointError::SummarizerFailed`] if the
    /// underlying model adapter fails.
    fn summarize(&self, request: &SummaryRequest) -> Result<SummaryDraft, CheckpointError>;
}

/// Deterministic zero-I/O extractive summarizer compiling key first lines from
/// raw (`summary_generation == 0`) items without external LLM calls.
#[derive(Debug, Clone, Copy, Default)]
pub struct DeterministicExtractiveSummarizer;

impl Summarizer for DeterministicExtractiveSummarizer {
    fn summarize(&self, request: &SummaryRequest) -> Result<SummaryDraft, CheckpointError> {
        validate_anti_drift(&request.raw_items)?;
        let mut lines = Vec::new();
        let mut sources = Vec::new();
        let mut used_tokens: u32 = 0;

        for item in &request.raw_items {
            let first_line = item.content.lines().next().unwrap_or("").trim();
            if first_line.is_empty() {
                continue;
            }
            let snippet = format!(
                "- [turn {} | {}] {}",
                item.turn_index, item.kind, first_line
            );
            let snippet_tokens = estimate_tokens(&snippet);
            if used_tokens.saturating_add(snippet_tokens) > request.max_tokens {
                break;
            }
            used_tokens = used_tokens.saturating_add(snippet_tokens);
            sources.push(item.id.clone());
            lines.push(snippet);
        }

        let content = lines.join("\n");
        let tokens = estimate_tokens(&content);
        Ok(SummaryDraft {
            content,
            tokens,
            source_item_ids: sources,
            generation: 1,
        })
    }
}

/// Compiled, stratified `MemGPT`-style virtual-context checkpoint ready for
/// cold-cache handoff (`--resume` break / fresh session boot).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Checkpoint {
    /// Unique checkpoint identifier within `scope`.
    pub id: CheckpointId,
    /// Multi-tenant workspace scope.
    pub scope: ScopeId,
    /// Session identifier inside `scope`.
    pub session_id: SessionId,
    /// UTC compilation timestamp.
    pub created_at: Timestamp,
    /// Session turn index when compiled.
    pub at_turn: u32,
    /// Checkpoint epoch generation (`1` on first reset, incrementing across resets).
    pub generation: u32,
    /// Layer 0 immutable rules and schemas.
    pub system_rules: Vec<ContextItem>,
    /// Layer 1 non-contested constraints, architectural decisions, and verified facts.
    pub active_constraints: Vec<ContextItem>,
    /// Unresolved [`EpistemicState::Contested`](crate::EpistemicState::Contested) entries.
    pub open_conflicts: Vec<ContextItem>,
    /// Active task state items.
    pub active_tasks: Vec<ContextItem>,
    /// Recent trailing `last_k` turns and surviving working context.
    pub recent_turns: Vec<ContextItem>,
    /// Optional generation-1 prose summary grounded directly in raw items.
    pub optional_summary: Option<SummaryDraft>,
    /// Lossless externalized disk pointers enabling live [`page_in`](crate::CompactEngine::page_in).
    pub evicted_pointers: Vec<DiskPointer>,
    /// Layer 3 dynamic wake packet positioned at the prompt tail.
    pub wake_packet: Vec<ContextItem>,
    /// Canonical 4-layer SHA-256 prefix fingerprint.
    pub prefix_fingerprint: PrefixFingerprint,
    /// Total tokens across all prompt layers (including `optional_summary`).
    pub total_tokens: u32,
}

impl Checkpoint {
    /// Renders the compiled checkpoint into structured Markdown ordered strictly
    /// from stable prefix (`Frozen -> Warm -> Working`) down to the dynamic tail
    /// (`WakePacket`).
    pub fn render_markdown(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "# Session Checkpoint `{}` (gen {}, turn {})",
            self.id, self.generation, self.at_turn
        );

        render_section(
            &mut out,
            "## Layer 0 — Frozen System Rules",
            &self.system_rules,
        );
        render_section(
            &mut out,
            "## Layer 1 — Warm Active Constraints & Decisions",
            &self.active_constraints,
        );
        render_section(
            &mut out,
            "## Open Contested Conflicts",
            &self.open_conflicts,
        );
        render_section(&mut out, "## Layer 2 — Active Tasks", &self.active_tasks);
        render_section(
            &mut out,
            "## Layer 2 — Recent Working Turns",
            &self.recent_turns,
        );

        if let Some(summary) = &self.optional_summary
            && !summary.content.is_empty()
        {
            out.push_str("\n## Provenance-Anchored Summary (Gen 1)\n");
            out.push_str(&summary.content);
            out.push('\n');
        }

        if !self.evicted_pointers.is_empty() {
            out.push_str("\n## Evicted Disk Pointer Index (Lossless `page_in`)\n");
            for ptr in &self.evicted_pointers {
                let _ = writeln!(
                    out,
                    "- `{}` -> item `{}` ({} raw tok, sha256 `{}...`)",
                    ptr.pointer_id,
                    ptr.item_id,
                    ptr.original_tokens,
                    &ptr.content_sha256[..12.min(ptr.content_sha256.len())]
                );
            }
        }

        render_section(&mut out, "## Layer 3 — Wake Packet", &self.wake_packet);
        out
    }
}

/// Validates that no item in `items` has already undergone prior lossy
/// summarization (`summary_generation >= 1` or [`ItemKind::Summary`]).
///
/// # Errors
///
/// Returns [`CheckpointError::RecursiveSummaryDrift`] on the first item with
/// `summary_generation >= 1` or [`ItemKind::Summary`].
pub fn validate_anti_drift(items: &[ContextItem]) -> Result<(), CheckpointError> {
    for item in items {
        if item.summary_generation >= 1 || item.kind == ItemKind::Summary {
            return Err(CheckpointError::RecursiveSummaryDrift {
                item_id: item.id.clone(),
                generation: item.summary_generation.max(1),
            });
        }
    }
    Ok(())
}

/// Parameters for compiling a structured [`Checkpoint`] without summarizing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompileCheckpointInput<'a> {
    /// Deterministic or caller-supplied checkpoint identifier.
    pub id: CheckpointId,
    /// Tenant scope.
    pub scope: ScopeId,
    /// Session identifier.
    pub session_id: SessionId,
    /// Compilation timestamp.
    pub created_at: Timestamp,
    /// Current turn index.
    pub at_turn: u32,
    /// Checkpoint epoch counter (`1, 2, ...`).
    pub generation: u32,
    /// Items selected by Stage B knapsack.
    pub selected: &'a [ContextItem],
    /// Lossless pointers accumulated from Stage A + Stage B.
    pub evicted_pointers: Vec<DiskPointer>,
    /// Dynamic tail cues placed strictly in Layer 3.
    pub wake_packet: Vec<ContextItem>,
}

/// Compiles a zero-drift structured [`Checkpoint`] directly from selected items
/// and lossless disk pointers (no prose summarizer invoked).
pub fn compile_checkpoint(input: CompileCheckpointInput<'_>) -> Checkpoint {
    let mut system_rules = Vec::new();
    let mut open_conflicts = Vec::new();
    let mut active_constraints = Vec::new();
    let mut active_tasks = Vec::new();
    let mut recent_turns = Vec::new();
    let mut wake_items: Vec<ContextItem> = input
        .wake_packet
        .into_iter()
        .map(|mut item| {
            item.layer = CacheLayer::WakePacket;
            item
        })
        .collect();

    for item in input.selected {
        if item.layer == CacheLayer::WakePacket {
            wake_items.push(item.clone());
        } else if item.epistemic.is_contested() {
            open_conflicts.push(item.clone());
        } else {
            match item.kind {
                ItemKind::SystemRule => system_rules.push(item.clone()),
                ItemKind::Constraint | ItemKind::Decision | ItemKind::Fact => {
                    active_constraints.push(item.clone());
                }
                ItemKind::TaskState => active_tasks.push(item.clone()),
                ItemKind::UserTurn
                | ItemKind::AssistantTurn
                | ItemKind::ToolCall
                | ItemKind::ToolOutput
                | ItemKind::Summary => recent_turns.push(item.clone()),
            }
        }
    }

    let mut prompt_items: Vec<ContextItem> = input.selected.to_vec();
    for wake in &wake_items {
        if !prompt_items.iter().any(|existing| existing.id == wake.id) {
            prompt_items.push(wake.clone());
        }
    }
    let stratified = StratifiedPrompt::from_items(&prompt_items);
    let prefix_fingerprint = stratified.fingerprint();
    let total_tokens = prefix_fingerprint.total_tokens;

    Checkpoint {
        id: input.id,
        scope: input.scope,
        session_id: input.session_id,
        created_at: input.created_at,
        at_turn: input.at_turn,
        generation: input.generation,
        system_rules,
        active_constraints,
        open_conflicts,
        active_tasks,
        recent_turns,
        optional_summary: None,
        evicted_pointers: deduplicate_pointers(input.evicted_pointers),
        wake_packet: wake_items,
        prefix_fingerprint,
        total_tokens,
    }
}

/// Compiles a structured [`Checkpoint`] while optionally running a [`Summarizer`]
/// over evicted **raw (`generation == 0`)** items.
///
/// Enforces the anti-drift rule: if any item in `raw_evicted_items` already has
/// `summary_generation >= 1` or `kind == ItemKind::Summary`, this returns
/// `Err(CheckpointError::RecursiveSummaryDrift { .. })` instead of producing a
/// lossy summary of a summary.
///
/// # Errors
///
/// Returns [`CheckpointError::RecursiveSummaryDrift`] if any item in
/// `raw_evicted_items` is already a summary, or [`CheckpointError::SummarizerFailed`]
/// if `summarizer` returns an error.
pub fn compile_checkpoint_with_summarizer<M: Summarizer>(
    input: CompileCheckpointInput<'_>,
    raw_evicted_items: &[ContextItem],
    summarizer: &M,
    max_summary_tokens: u32,
    active_task_ids: &[TaskId],
) -> Result<Checkpoint, CheckpointError> {
    validate_anti_drift(raw_evicted_items)?;
    let summary = if raw_evicted_items.is_empty() || max_summary_tokens == 0 {
        None
    } else {
        let draft = summarizer.summarize(&SummaryRequest {
            raw_items: raw_evicted_items.to_vec(),
            max_tokens: max_summary_tokens,
            active_tasks: active_task_ids.to_vec(),
        })?;
        Some(draft)
    };

    let mut checkpoint = compile_checkpoint(input);
    if let Some(ref draft) = summary {
        checkpoint.total_tokens = checkpoint.total_tokens.saturating_add(draft.tokens);
    }
    checkpoint.optional_summary = summary;
    Ok(checkpoint)
}

fn deduplicate_pointers(pointers: Vec<DiskPointer>) -> Vec<DiskPointer> {
    let mut by_id = BTreeMap::new();
    for ptr in pointers {
        by_id.insert(ptr.pointer_id.clone(), ptr);
    }
    by_id.into_values().collect()
}

fn render_section(out: &mut String, heading: &str, items: &[ContextItem]) {
    if items.is_empty() {
        return;
    }
    out.push('\n');
    out.push_str(heading);
    out.push('\n');
    for item in items {
        let _ = writeln!(
            out,
            "- [t={} | {} | {}] {}",
            item.turn_index,
            item.kind,
            item.epistemic.kind_tag(),
            item.content
        );
    }
}
