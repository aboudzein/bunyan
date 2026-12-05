//! # `bunyan-compact`
//!
//! **Pure zero-I/O context compaction engine** — deterministic observation
//! masking, epistemic belief-revision pruning, information-bottleneck knapsack
//! selection, 4-layer KV-cache stratification, and lossless `MemGPT` disk paging,
//! with optional Cargo feature-gated SQLite storage (`sqlite`) and a stdio
//! JSON-RPC 2.0 MCP server (`mcp`).
//!
//! Long-horizon coding agents degrade long before hitting nominal model context
//! limits (*Context Rot*, Chroma 2025; *Lost in the Middle*, Liu et al. 2023).
//! Blindly summarizing everything destroys crisp constraints, breaks KV-cache
//! prefixes, and leaves superseded claims lingering as high-similarity
//! distractors. `bunyan-compact` solves this in four clean stages:
//!
//! 1. **Stage A — Observation Masking & Epistemic Pruning:** Replaces bulky aged
//!    `ToolOutput` payloads with deterministic lossless [`DiskPointer`] stubs
//!    (*The Complexity Trap*, `JetBrains` Research / TUM) while pruning
//!    `Superseded`, `Retracted`, and `StaleDependent` items (`0.0` factor) and
//!    keeping `Contested` beliefs surfaced (`1.2x` boost).
//! 2. **Stage B — Information-Bottleneck Knapsack Selection:** Scores every
//!    surviving item via `KeepScoreBreakdown` (`E * R * W * D * G`) and runs
//!    Modified Density-Greedy 0/1 Knapsack under a strict `target_token_budget`.
//! 3. **4-Layer Prefix Stratification & KV-Cache Trigger Policy:** Orders prompts
//!    strictly `Frozen -> Warm -> Working -> WakePacket`, verifies byte-stability
//!    with pure-Rust SHA-256 prefix fingerprints, and decides between
//!    `ResumeWarm`, `MaskInPlace`, and `ColdResetCheckpoint`.
//! 4. **Anti-Drift Checkpoints & Lossless `page_in`:** Compiles `MemGPT`-style
//!    structured checkpoints grounded directly in raw items (`summary_generation == 0`)
//!    while recovering any masked or evicted item byte-for-byte from storage.
//!
//! ---
//!
//! ## Reading Tour (Recommended Order)
//!
//! Study the crate straight down in numerical order:
//!
//! 1. [`item`] (`src/item.rs`) — Context primitives: [`ScopeId`], [`SessionId`],
//!    [`ItemId`], [`ItemKind`], [`CacheLayer`], [`EpistemicState`], [`DiskPointer`],
//!    [`ContextItem`], and dependency-free UTC [`Timestamp`].
//! 2. [`mask`] (`src/mask.rs`) — Stage A deterministic **Observation Masking**
//!    and **Epistemic Pruning** preserving exact token conservation.
//! 3. [`score`] (`src/score.rs`) — **Information-Bottleneck Retention Scoring**
//!    ([`KeepScoreBreakdown`]) and Modified Density-Greedy **0/1 Knapsack**.
//! 4. [`cache`] (`src/cache.rs`) — **4-Layer Stability Stratification**, pure
//!    FIPS 180-4 [`sha256_hex`] prefix fingerprints, **Cache-TTL Trigger Policy**,
//!    and exact 3-strategy USD cost comparison.
//! 5. [`checkpoint`] (`src/checkpoint.rs`) — **Anti-Drift Structured Checkpoint**
//!    compiler, optional [`Summarizer`] port enforcing `summary_generation == 0`
//!    provenance, and [`DeterministicExtractiveSummarizer`].
//! 6. [`store`] (`src/store.rs`) — Hexagonal [`CompactStore`] port and
//!    deterministic `BTreeMap`-backed [`InMemoryCompactStore`].
//! 7. [`engine`] (`src/engine.rs`) — End-to-end [`CompactEngine`] façade returning
//!    [`CompactionReceipt`] and SHA-256 verified [`PagedInItem`] restoration.
//!
//! Optional Cargo feature adapters inside this same crate folder:
//!
//! - `sqlite` (`src/sqlite.rs`) — Persistent ACID `SqliteCompactStore` using
//!   bundled SQLite with WAL mode, foreign keys, and `schema_migrations`.
//! - `mcp` (`src/bin/bunyan-compact-mcp.rs`) — Stdio JSON-RPC 2.0 MCP server
//!   exposing six tools (`bunyan-compact-mcp`).
//!
//! Next, run `cargo run -p bunyan-compact --example walkthrough` to watch a
//! 40-turn provider-reversal session compact cleanly.
//!
//! ---
//!
//! ## Quick Example
//!
//! ```rust
//! use bunyan_compact::{
//!     CompactEngine, CompactRequest, ContextItem, EpistemicState,
//!     InMemoryCompactStore, ItemId, ItemKind, ScopeId, SessionId, TaskId, Timestamp,
//! };
//!
//! let scope = ScopeId::new("demo-ws");
//! let session = SessionId::new("sess-1");
//! let ts = Timestamp::from_ymd(2026, 12, 5);
//!
//! let mut engine = CompactEngine::with_defaults(InMemoryCompactStore::new());
//! engine
//!     .append_item(
//!         ContextItem::new(
//!             "rule-1",
//!             scope.clone(),
//!             session.clone(),
//!             ItemKind::SystemRule,
//!             "Never store plaintext credentials in checkpoints.",
//!             0,
//!             ts,
//!         )
//!         .with_tokens(40),
//!     )
//!     .expect("append rule");
//! engine
//!     .append_item(
//!         ContextItem::new(
//!             "dec-old",
//!             scope.clone(),
//!             session.clone(),
//!             ItemKind::Decision,
//!             "Use Provider-Alpha SDK for regional inference.",
//!             2,
//!             ts,
//!         )
//!         .with_tokens(80)
//!         .with_epistemic(EpistemicState::Superseded {
//!             by: "dec-beta".to_owned(),
//!         }),
//!     )
//!     .expect("append old decision");
//! engine
//!     .append_item(
//!         ContextItem::new(
//!             "log-1",
//!             scope.clone(),
//!             session.clone(),
//!             ItemKind::ToolOutput,
//!             "Provider-Alpha verbose trace dump...",
//!             4,
//!             ts,
//!         )
//!         .with_tokens(3_000),
//!     )
//!     .expect("append tool log");
//!
//! let receipt = engine
//!     .compact(CompactRequest {
//!         scope: scope.clone(),
//!         session_id: session,
//!         current_turn: 20,
//!         timestamp: ts,
//!         target_token_budget: 500,
//!         last_k_turns: 2,
//!         active_tasks: vec![TaskId::new("migrate-beta")],
//!         wake_items: Vec::new(),
//!         checkpoint_id: None,
//!         remaining_turns: 8,
//!         avg_new_tokens_per_turn: 900,
//!         idle_secs: 60,
//!     })
//!     .expect("compact session");
//!
//! assert_eq!(receipt.epistemically_pruned_count, 1);
//! assert_eq!(receipt.masked_count, 1);
//! let ptr_id = receipt
//!     .evicted_pointers
//!     .iter()
//!     .find(|p| p.item_id == ItemId::new("log-1"))
//!     .expect("pointer for log-1")
//!     .pointer_id
//!     .clone();
//! let restored = engine.page_in(&scope, &ptr_id).expect("page_in");
//! assert!(restored.integrity_verified);
//! assert_eq!(restored.item.tokens, 3_000);
//! ```

pub mod cache;
pub mod checkpoint;
pub mod engine;
pub mod item;
pub mod mask;
pub mod score;
#[cfg(feature = "sqlite")]
pub mod sqlite;
pub mod store;

pub use cache::{
    CacheCostBreakdown, CacheCostComparison, CachePricing, PrefixFingerprint, SessionCacheMetrics,
    StratifiedPrompt, TriggerAction, TriggerConfig, TriggerEvaluation, break_even_turns,
    cached_prefix_tokens, compare_cache_strategies, evaluate_trigger, longest_common_prefix_tokens,
    sha256_hex,
};
pub use checkpoint::{
    Checkpoint, CheckpointError, CompileCheckpointInput, DeterministicExtractiveSummarizer,
    Summarizer, SummaryDraft, SummaryRequest, compile_checkpoint,
    compile_checkpoint_with_summarizer, validate_anti_drift,
};
pub use engine::{
    CompactConfig, CompactEngine, CompactError, CompactRequest, CompactionReceipt, PagedInItem,
    TriggerCheckRequest,
};
pub use item::{
    CacheLayer, CacheLayerParseError, CheckpointId, ClaimRef, ContextItem, DiskPointer,
    EpistemicState, ItemId, ItemKind, ItemKindParseError, SECONDS_PER_DAY, SECONDS_PER_HOUR,
    ScopeId, SessionId, TaskId, Timestamp, TimestampParseError, estimate_tokens, parse_timestamp,
};
pub use mask::{
    EpistemicPruneRecord, MaskPolicy, MaskStageOutcome, MaskedObservation, run_stage_a,
};
pub use score::{
    EvictedItem, KeepScoreBreakdown, KnapsackSelection, PinReason, ScoringConfig, score_item,
    select_under_budget,
};
#[cfg(feature = "sqlite")]
pub use sqlite::SqliteCompactStore;
pub use store::{CompactStore, InMemoryCompactStore, StoreError};
