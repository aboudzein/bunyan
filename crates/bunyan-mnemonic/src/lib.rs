//! # `bunyan-mnemonic`
//!
//! **Human concept memory and active recall** — built to be read like a clean
//! textbook and embedded anywhere without framework baggage.
//!
//! Rather than treating human learning as rote trivia flashcards, `bunyan-mnemonic`
//! unites three ideas from cognitive science and knowledge systems:
//!
//! 1. **Atomic, source-grounded concepts** with explicit failure boundaries
//!    (*where it breaks*), rather than bare question/answer pairs.
//! 2. **FSRS-5 (DSR)** spaced-repetition scheduling — separating *Difficulty*,
//!    *Stability*, and instantaneous *Retrievability* with a closed-form power
//!    forgetting curve.
//! 3. **Zettelkasten prerequisite graphs & elaborative interrogation** — ranking
//!    foundational gaps ahead of dependent topics and asking *why* / *contrast* /
//!    *where-it-breaks* questions.
//!
//! ---
//!
//! ## Reading Tour (Recommended Order)
//!
//! If you are reading this crate to learn how the system works from first
//! principles, read the modules in exact numerical order:
//!
//! 1. [`concept`] (`src/concept.rs`) — Domain primitives: [`ScopeId`], [`Concept`],
//!    [`ConceptLink`], [`LinkKind`], [`SourceRef`], and [`Timestamp`]. Zero math, zero I/O.
//! 2. [`fsrs`] (`src/fsrs.rs`) — Pure **FSRS-5** DSR equations (`retrievability`,
//!    `next_interval`, `initial_*`, `next_difficulty`, `stability_after_recall`,
//!    `stability_after_lapse`, `stability_same_day`), each documented with intuition,
//!    formula, cognitive motivation, and citation.
//! 3. [`graph`] (`src/graph.rs`) — Pure Zettelkasten [`ConceptGraph`] helpers:
//!    cycle-safe transitive prerequisites, cycle detection, readiness checks, and
//!    local neighborhood extraction.
//! 4. [`queue`] (`src/queue.rs`) — Live retrievability evaluation, [`ConceptHealth`]
//!    bands (`New`, `Solid`, `Fading`, `Due`), and prerequisite-aware priority ranking.
//! 5. [`prompt`] (`src/prompt.rs`) — Hexagonal [`ConceptDistiller`] and
//!    [`RecallEvaluator`] ports for elaborative interrogation, plus
//!    [`DeterministicPromptEngine`] for offline testing and simulations.
//! 6. [`store`] (`src/store.rs`) — Storage-agnostic [`MnemonicStore`] trait and
//!    the ordered [`InMemoryStore`] reference implementation.
//! 7. [`engine`] (`src/engine.rs`) — End-to-end [`MnemonicEngine`] façade tying
//!    capture, linking, queue construction, prompting, and FSRS updates together.
//! 8. `sqlite` (`src/sqlite.rs`, feature `sqlite`) — Persistent `SqliteStore`
//!    with bundled SQLite, WAL mode, versioned `schema_migrations`, and
//!    composite `(scope, id)` foreign-key isolation.
//! 9. `mcp` (`src/mcp.rs` & `src/bin/bunyan-mnemonic-mcp.rs`, feature `mcp`) —
//!    Newline-delimited JSON-RPC 2.0 stdio server (`bunyan-mnemonic-mcp`)
//!    exposing six tools paired with `plugin/SKILL.md`.
//!
//! Next, inspect `examples/walkthrough.rs` (`cargo run -p bunyan-mnemonic --example walkthrough`)
//! to watch the entire system run across a 30-day learning timeline.
//!
//! ---
//!
//! ## Cargo Feature Flags
//!
//! `bunyan-mnemonic` keeps its default build (`default = []`) 100% pure zero-I/O
//! (no database, network, or async runtime dependencies), while letting
//! applications and AI agents enable adapters in one line:
//!
//! - **Default (`default = []`):** Pure domain core, FSRS-5 equations, concept
//!   graph, queue ranking, prompt ports, `InMemoryStore`, and `MnemonicEngine`.
//! - **`sqlite`:** Compiles `sqlite::SqliteStore` with `rusqlite` (`bundled`),
//!   requiring no system `libsqlite3` installation.
//! - **`mcp`:** Enables `sqlite`, the `mcp::McpServer` JSON-RPC 2.0 protocol
//!   module, and the `bunyan-mnemonic-mcp` stdio binary.
//!
//! ---
//!
//! ## Quick Example
//!
//! ```rust
//! use bunyan_mnemonic::{
//!     Concept, ConceptId, InMemoryStore, MnemonicEngine, QueuePolicy, Rating, ScopeId, Timestamp,
//! };
//!
//! let scope = ScopeId::new("learner-1");
//! let day0 = Timestamp::from_ymd(2026, 12, 1);
//!
//! let mut engine = MnemonicEngine::with_defaults(InMemoryStore::new());
//! engine
//!     .capture_concept(
//!         Concept::new(
//!             "outbox",
//!             scope.clone(),
//!             "Transactional Outbox",
//!             "Write domain state and the outgoing event row inside one ACID transaction.",
//!             day0,
//!         )
//!         .with_where_it_breaks("Breaks if the relay lacks idempotency keys downstream."),
//!     )
//!     .expect("valid concept");
//!
//! // First active-recall review on day 0
//! let first = engine
//!     .record_review(&scope, &ConceptId::new("outbox"), Rating::Good, day0, None, None)
//!     .expect("initial review");
//! assert!(first.next_interval_days > 3.0);
//!
//! // Advance past the scheduled interval and verify the concept appears due
//! let day5 = day0.plus_days(5.0);
//! let queue = engine
//!     .due_queue(&scope, day5, &QueuePolicy::default())
//!     .expect("queue builds");
//! assert_eq!(queue.len(), 1);
//! assert_eq!(queue[0].concept_id, ConceptId::new("outbox"));
//! ```

pub mod concept;
pub mod engine;
pub mod fsrs;
pub mod graph;
#[cfg(feature = "mcp")]
pub mod mcp;
pub mod prompt;
pub mod queue;
#[cfg(feature = "sqlite")]
pub mod sqlite;
pub mod store;

pub use concept::{
    Concept, ConceptId, ConceptLink, LinkKind, ReviewRecord, SECONDS_PER_DAY, ScopeId, SourceRef,
    Timestamp,
};
pub use engine::{ConceptSnapshot, MnemonicEngine, MnemonicError};
pub use fsrs::{
    DECAY, DEFAULT_DESIRED_RETENTION, DEFAULT_WEIGHTS, FACTOR, FsrsError, MAX_DIFFICULTY,
    MAX_STABILITY, MIN_DIFFICULTY, MIN_STABILITY, MemoryState, Parameters, Rating, RatingPreview,
    ReviewOutcome,
};
pub use graph::{
    ConceptGraph, Direction, LocalNeighborhood, Neighbor, PrerequisiteReadiness,
    UnreadyPrerequisite,
};
pub use prompt::{
    ConceptDistiller, DeterministicPromptEngine, DistillRequest, DistilledConcept, PromptError,
    PromptStyle, RecallEvaluation, RecallEvaluator, RecallPrompt, SuggestedLink,
};
pub use queue::{
    ConceptHealth, ConceptState, QueueItem, QueuePolicy, build_queue, classify_health,
    evaluate_retrievability,
};
#[cfg(feature = "sqlite")]
pub use sqlite::SqliteStore;
pub use store::{InMemoryStore, MnemonicStore, StoreError};
