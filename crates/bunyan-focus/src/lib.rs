//! # `bunyan-focus`
//!
//! **Zero-I/O discourse focus & task working-memory engine** — the sixth pillar
//! in the Bunyan workspace, preventing multi-thread chat thrashing, workspace
//! pollution, dependency deadlocks, and prompt-compaction thread amnesia.
//!
//! Long-running agents juggle interleaved projects (`"Release v2"`), sudden
//! interruptions (`"Hotfix Latency Bug"`), passing one-off tangents (`"Weekly
//! Budget Review"`), and multi-turn side quests (`"Research Paper Draft"`). Flat
//! prompt truncation drops suspended threads; naive similarity routing thrashes
//! between projects on single noisy phrases. `bunyan-focus` solves all four
//! failures cleanly:
//!
//! 1. **Grosz & Sidner Discourse Focus Stack (`router`):** `push`, `pop`,
//!    `suspend`, and `resume` track which thread currently owns attention while
//!    preserving suspended work underneath so completing an urgent interruption
//!    automatically resumes the paused goal.
//! 2. **Sticky-CRP 3-Way Turn Routing + Candidate Promotion (`router`, `ports`):**
//!    Stickiness `kappa` suppresses topic thrashing, a 3-way gate emits
//!    `Attach | CreateCandidate | Abstain`, and single-turn tangents stay in
//!    provisional [`CandidateFrame`]s until reinforced across recurring turns.
//! 3. **`ACT-R` Cognitive Activation (`activation`):** Combines power-law base-level
//!    forgetting `B_i = ln(sum_k t_k^(-d))` with fan-attenuated spreading
//!    activation `A_i = B_i + sum_j W_j * S_{ji}` across task links.
//! 4. **Dual `Precedence` + `Dominance` DAG (`dag`):** Rejects cycles
//!    deterministically, surfaces only unblocked actionable steps in
//!    `ready_steps()`, and rolls up weighted progress bottom-up from leaf steps
//!    through parent goals.
//! 5. **`MCKP` 4-Tier Context Packing (`packer`):** Chooses at most one tier
//!    (`Tier0Micro -> Tier3Deep`) per frame under token budget `B`, maximizing
//!    `ACT-R` utility while honoring active and pinned floor guarantees.
//!
//! ---
//!
//! ## Reading Tour (Recommended Order)
//!
//! Read the modules in exact numerical order from primitives up to the façade:
//!
//! 1. [`frame`] (`src/frame.rs`) — Typed IDs ([`ScopeId`], [`FrameId`], [`StepId`],
//!    [`TurnId`], [`CandidateId`]), UTC [`Timestamp`], [`FocusFrame`],
//!    [`FocusStep`], [`FocusEdge`], [`TurnRecord`], [`CandidateFrame`],
//!    [`FocusEvent`], and [`FocusSnapshot`].
//! 2. [`ports`] (`src/ports.rs`) — Hexagonal [`TurnScorer`] and
//!    [`CandidateSignalExtractor`] ports supporting zero-I/O `BM25`+recency
//!    ([`LexicalTurnScorer`]), dense embeddings ([`EmbeddingTurnScorer`]), and
//!    typed classifiers ([`ClassifierTurnScorer`]).
//! 3. [`activation`] (`src/activation.rs`) — `ACT-R` base-level decay `B_i`,
//!    fan-effect spreading `S_{ji}`, and logistic/softmax normalization.
//! 4. [`router`] (`src/router.rs`) — Grosz & Sidner stack operations, Sticky-CRP
//!    posteriors, 3-way routing gate, and candidate materialization.
//! 5. [`dag`] (`src/dag.rs`) — Dual `Precedence` + `Dominance` DAG cycle checks,
//!    topological sorting, blocked-step propagation, and bottom-up rollup.
//! 6. [`packer`] (`src/packer.rs`) — Exact floor-constrained 4-tier `MCKP`
//!    context packer under strict token budgets.
//! 7. [`engine`] (`src/engine.rs`) — [`FocusEngine`] coordinator,
//!    [`FocusStore`] port, and [`InMemoryFocusStore`].
//!
//! Optional Cargo feature adapters (inside this single crate folder):
//!
//! - `sqlite` (`src/sqlite.rs`) — Persistent ACID `SqliteFocusStore` with WAL
//!   mode, foreign keys, `schema_migrations`, and `(scope, ...)` isolation.
//! - `mcp` (`src/mcp.rs` + `src/bin/bunyan-focus-mcp.rs`) — Pure JSON-RPC 2.0
//!   dispatcher and stdio MCP server exposing six tools (`focus_create_frame`,
//!   `focus_route_turn`, `focus_transition`, `focus_update_dag`,
//!   `focus_pack_context`, `focus_inspect`).
//!
//! Next, run `cargo run -p bunyan-focus --example walkthrough` to trace an
//! interleaved multi-thread simulation step by step.
//!
//! ---
//!
//! ## Quick Example
//!
//! ```rust
//! use bunyan_focus::{
//!     FocusEngine, FocusFrame, FocusStatus, FocusStep, FrameId, RouteDecision,
//!     ScopeId, StepId, StepStatus, Timestamp, TurnRecord,
//! };
//!
//! let scope = ScopeId::new("workspace");
//! let t0 = Timestamp::from_ymd_hms(2026, 12, 6, 9, 0, 0);
//! let mut engine = FocusEngine::new(scope.clone());
//!
//! // Start Release v2 and push an urgent Hotfix interruption on top.
//! engine.create_frame(
//!     FocusFrame::new("rel-v2", scope.clone(), "Release v2", t0)
//!         .with_summary("Ship v2 API gateway and docs")
//!         .with_pinned(true),
//!     true,
//! )?;
//! engine.add_step(FocusStep::new("s-tag", "rel-v2", "Tag v2.0.0 release", t0))?;
//!
//! engine.create_frame(
//!     FocusFrame::new("hotfix", scope.clone(), "Hotfix Latency Bug", t0.plus_mins(5))
//!         .with_summary("Fix p99 cache timeout"),
//!     true,
//! )?;
//! assert_eq!(engine.active_frame().map(|f| f.id.as_str()), Some("hotfix"));
//!
//! // Single tangential turn stays a candidate instead of polluting the stack.
//! let tangent = TurnRecord::new(
//!     "t-1",
//!     scope.clone(),
//!     "Weekly Budget Review: check Q4 travel receipt totals",
//!     t0.plus_mins(10),
//! );
//! let receipt = engine.route_turn(tangent)?;
//! assert!(matches!(
//!     receipt.decision,
//!     RouteDecision::CreateCandidate { promoted_frame_id: None, .. }
//! ));
//! assert_eq!(engine.active_frame().map(|f| f.id.as_str()), Some("hotfix"));
//!
//! // Popping completed Hotfix resumes Release v2 automatically.
//! let (_popped, resumed) = engine.pop_focus(FocusStatus::Completed, t0.plus_mins(20))?;
//! assert_eq!(resumed, Some(FrameId::new("rel-v2")));
//! assert_eq!(engine.ready_steps(), vec![StepId::new("s-tag")]);
//!
//! let packed = engine.pack_context(220, t0.plus_mins(25))?;
//! assert!(packed.used_tokens <= 220);
//! # Ok::<(), bunyan_focus::FocusError>(())
//! ```

pub mod activation;
pub mod dag;
pub mod engine;
pub mod frame;
pub mod packer;
pub mod ports;
pub mod router;

#[cfg(feature = "sqlite")]
pub mod sqlite;

#[cfg(feature = "mcp")]
pub mod mcp;

pub use activation::{
    ActivationBreakdown, ActivationConfig, base_level_activation, compute_activations,
    record_access,
};
pub use dag::{
    FrameProgress, compute_blocked_steps, compute_progress_rollup, ready_steps, topological_order,
    validate_new_edge,
};
pub use engine::{FocusEngine, FocusStore, InMemoryFocusStore};
pub use frame::{
    CandidateFrame, CandidateId, EdgeKind, FocusConfig, FocusEdge, FocusError, FocusEvent,
    FocusFrame, FocusSnapshot, FocusStatus, FocusStep, FrameId, NodeRef, ScopeId, StepId,
    StepStatus, Timestamp, TurnId, TurnRecord, estimate_tokens,
};
pub use packer::{DetailTier, PackedContext, PackedFrameSelection, PackerConfig, TierOption};
pub use ports::{
    CandidateSignal, CandidateSignalExtractor, ClassifierScore, ClassifierTurnScorer,
    EmbeddingTurnScorer, FrameTurnScore, HeuristicCandidateExtractor, LexicalTurnScorer,
    TableTurnClassifier, TurnClassifier, TurnScorer, cosine_similarity, tokenize,
};
pub use router::{
    AbstainCandidate, RouteDecision, RouteReceipt, RouterConfig, pop_focus, push_focus,
    resume_frame, suspend_frame,
};

#[cfg(feature = "sqlite")]
pub use sqlite::SqliteFocusStore;

#[cfg(feature = "mcp")]
pub use mcp::{McpDispatcher, PROTOCOL_VERSION, tool_descriptors};
