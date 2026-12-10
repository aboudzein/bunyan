//! # `bunyan-revision`
//!
//! **Bi-temporal AGM belief revision, epistemic entrenchment, and Doyle TMS
//! staleness tracking** — written as a clean, linear textbook in pure zero-I/O
//! Rust, with optional Cargo feature-gated SQLite storage and an MCP stdio server.
//!
//! Facts in engineering agents and knowledge systems do not merely grow — they
//! **move**, **expire**, **conflict**, and **invalidate downstream plans**.
//! `bunyan-revision` turns ad-hoc overwrites into four crisp primitives:
//!
//! 1. **Canonical Claim Slots & Scopes:** Multi-tenant [`ScopeId`] isolation with
//!    explicit [`Cardinality::Functional`] (at most one active truth per valid
//!    interval) vs. [`Cardinality::SetValued`] semantics.
//! 2. **Bi-Temporal Claims & Epistemic Entrenchment:** Separate valid-time
//!    `[valid_from, valid_until)` and transaction-time `[recorded_at, superseded_at)`
//!    plus five ordered [`Authority`] levels (`Inferred` to `Axiomatic`).
//! 3. **AGM Belief Revision & Explicit Contestation:** Non-destructive expansion,
//!    Noisy-OR reinforcement, entrenchment-aware supersession, explicit retraction,
//!    and [`ConflictRecord`] preservation whenever concurrent claims clash.
//! 4. **Doyle TMS Cascades & Transactional Outbox Receipts:** Cycle-safe
//!    invalidation propagation emitting idempotent [`InvalidationEvent`]s alongside
//!    every revision receipt. A [`Dependency`] may carry up to [`MAX_SUPPORT_SETS`]
//!    alternative support sets and stays valid while any one survives.
//! 5. **Held Claims & Trust Table:** a [`TrustTable`] decides which kinds of source
//!    may set a value and at what [`Authority`]; the rest are kept as
//!    [`ClaimStatus::Held`], recorded for audit but never part of the belief state.
//!    Retraction never deletes, so a retracted claim is its own tombstone.
//!
//! ---
//!
//! ## Reading Tour (Recommended Order)
//!
//! If you are studying this crate from first principles, read the modules in
//! exact numerical order:
//!
//! 1. [`slot`] (`src/slot.rs`) — Canonical slot identity: [`ScopeId`],
//!    [`EntityKey`], [`AttributeKey`], [`Cardinality`], [`SlotKey`], and
//!    dependency-free UTC [`Timestamp`] helpers.
//! 2. [`claim`] (`src/claim.rs`) — Bi-temporal [`Claim`], [`Authority`]
//!    epistemic entrenchment rank, [`ClaimStatus`], [`SourceRef`] provenance,
//!    [`ConflictRecord`], and [`Dependency`] justification links.
//! 3. [`revise`] (`src/revise.rs`) — Pure **AGM Belief Revision** (1985),
//!    Noisy-OR corroboration, bi-temporal supersession, explicit retraction,
//!    time expiry, and conflict adjudication.
//! 4. [`tms`] (`src/tms.rs`) — Pure **Doyle Truth Maintenance System** (1979)
//!    cycle-safe justification propagation emitting Outbox-ready
//!    [`InvalidationEvent`] values.
//! 5. [`query`] (`src/query.rs`) — Bi-temporal point-in-time lenses:
//!    [`active_beliefs`], [`as_of_valid_time`], [`as_of_bitemporal`],
//!    [`open_conflicts`], and [`stale_dependents`].
//! 6. [`store`] (`src/store.rs`) — Hexagonal [`RevisionStore`] port and
//!    deterministic `BTreeMap`-backed [`InMemoryRevisionStore`].
//! 7. [`engine`] (`src/engine.rs`) — End-to-end [`RevisionEngine`] façade
//!    returning structured [`RevisionReceipt`] values.
//!
//! Optional Cargo feature adapters (still inside this single crate folder):
//!
//! - `sqlite` (`src/sqlite.rs`) — Persistent ACID `SqliteRevisionStore` with
//!   WAL mode, foreign keys, `schema_migrations`, and an `invalidation_events`
//!   Outbox table.
//! - `mcp` (`src/bin/bunyan-revision-mcp.rs`) — Stdio JSON-RPC 2.0 MCP server
//!   exposing six tools for Claude Code, Codex, or other tool-using agents.
//!
//! Next, run `cargo run -p bunyan-revision --example walkthrough` to watch a full
//! software-release lifecycle unfold step by step.
//!
//! ---
//!
//! ## Quick Example
//!
//! ```rust
//! use bunyan_revision::{
//!     Authority, Claim, ClaimId, Dependency, DependentId, InMemoryRevisionStore,
//!     RevisionEngine, RevisionOutcome, ScopeId, SlotKey, Timestamp,
//! };
//!
//! let scope = ScopeId::new("release-ops");
//! let slot = SlotKey::functional(scope.clone(), "repo:bunyan", "latest_release");
//! let mon = Timestamp::from_ymd(2026, 12, 1);
//! let wed = mon.plus_days(2);
//!
//! let mut engine = RevisionEngine::with_defaults(InMemoryRevisionStore::new());
//!
//! // 1. Assert initial truth on Monday
//! engine
//!     .assert_claim(Claim::new("c-v09", slot.clone(), "v0.9.0", mon, mon, Authority::Observed))
//!     .expect("assert initial claim");
//!
//! // 2. Register a downstream pending upload justified by c-v09
//! engine
//!     .register_dependency(Dependency::new(
//!         scope.clone(),
//!         "PendingUpload(v0.9.0)",
//!         "artifact",
//!         "Stage v0.9.0 tarball upload",
//!         vec![ClaimId::new("c-v09")],
//!         mon,
//!     ))
//!     .expect("register dependency");
//!
//! // 3. Ship v0.10.0 on Wednesday -> supersedes v0.9.0 and emits an Outbox InvalidationEvent
//! let receipt = engine
//!     .assert_claim(Claim::new("c-v10", slot, "v0.10.0", wed, wed, Authority::Observed))
//!     .expect("supersede claim");
//! assert!(matches!(receipt.outcome, RevisionOutcome::Superseded { .. }));
//! assert_eq!(receipt.invalidation_events.len(), 1);
//! assert_eq!(
//!     receipt.invalidation_events[0].dependent_id,
//!     DependentId::new("PendingUpload(v0.9.0)")
//! );
//! assert_eq!(
//!     receipt.invalidation_events[0].superseded_by,
//!     Some(ClaimId::new("c-v10"))
//! );
//!
//! // 4. Bi-temporal replay: what did we believe on Tuesday about Tuesday?
//! let tue = mon.plus_days(1);
//! let past = engine.as_of_bitemporal(&scope, tue, tue).expect("bitemporal query");
//! assert_eq!(past.len(), 1);
//! assert_eq!(past[0].value, "v0.9.0");
//! ```

pub mod claim;
pub mod engine;
pub mod query;
pub mod revise;
pub mod slot;
pub mod store;
pub mod tms;

#[cfg(feature = "sqlite")]
pub mod sqlite;

pub use claim::{
    Authority, AuthorityParseError, Claim, ClaimId, ClaimStatus, ClaimStatusParseError, ConflictId,
    ConflictRecord, ConflictStatus, ConflictStatusParseError, Dependency, DependentId,
    MAX_SUPPORT_SETS, SourceRef, interval_contains, valid_intervals_overlap,
};
pub use engine::{RevisionEngine, RevisionError, RevisionReceipt};
pub use query::{
    active_beliefs, as_of_bitemporal, as_of_valid_time, open_conflicts, stale_dependents,
};
pub use revise::{
    Admission, ClaimTransition, RevisionOutcome, RevisionPlan, RevisionPolicy, TransitionReason,
    TransitionReasonParseError, TrustTable, combine_confidence, plan_conflict_resolution,
    plan_expirations, plan_retraction, plan_revision,
};
pub use slot::{
    AttributeKey, Cardinality, CardinalityParseError, EntityKey, SECONDS_PER_DAY, SECONDS_PER_HOUR,
    ScopeId, SlotKey, Timestamp, TimestampParseError, parse_timestamp,
};
#[cfg(feature = "sqlite")]
pub use sqlite::SqliteRevisionStore;
pub use store::{InMemoryRevisionStore, RevisionSnapshot, RevisionStore, StoreError};
pub use tms::{
    InvalidationEvent, StaleDependent, StaleReason, cascade_invalidations,
    cascade_invalidations_with, deterministic_event_id, find_stale_dependents,
    has_dependency_cycle,
};
