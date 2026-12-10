//! # `bunyan-wake`
//!
//! **Zero-I/O 3-tier salience cascade, Value of Computation (`VoC`) gating,
//! leaky integrate-and-fire coalescing, online `NO_REPLY` calibration, and
//! durable leased delivery** — written as a clean, linear textbook in pure Rust,
//! with optional Cargo feature-gated SQLite storage and an MCP stdio server.
//!
//! Always-on agents and event-driven workers face two symmetric failure modes:
//! waking on every webhook, poll, and chat ping burns tokens and shatters focus;
//! silently muting or dropping bursts misses time-critical incidents.
//! `bunyan-wake` resolves that trade-off from first principles:
//!
//! 1. **3-Tier Salience Cascade:** Deterministic `< 1 ms` header/metadata rules
//!    suppress bulk noise and unchanged timer polls up front, escalating only
//!    genuinely ambiguous stimuli to a typed System-1 [`SignalClassifier`] port.
//! 2. **Value of Computation (`VoC`) & Cost of Delay:** Compare expected
//!    avoided delay loss (`p * V * (1 - exp(-dt / tau))`) against instantaneous
//!    context-bloat, quadratic congestion, and quiet-hours disruption cost.
//! 3. **Leaky Integrate-and-Fire Coalescing:** Buffer fragmented daytime message
//!    bursts inside per-target decaying buckets so a four-line burst wakes the
//!    reasoning model once instead of four times.
//! 4. **Online `NO_REPLY` Calibration & Durable Leases:** Beta-Bernoulli source
//!    rates plus asymmetric false-negative recovery adapt thresholds online under
//!    a high-stakes safety floor, while leases guarantee at-least-once replay
//!    across worker crashes.
//!
//! ---
//!
//! ## Reading Tour (Recommended Order)
//!
//! Read the modules in exact numerical order to move cleanly from primitives up
//! to the engine façade:
//!
//! 1. [`signal`] (`src/signal.rs`) — Multi-tenant [`ScopeId`], [`TargetId`],
//!    [`SourceKey`], [`ChannelKind`], [`CategoryDistribution`], [`KnownContext`],
//!    [`Signal`], and dependency-free UTC [`Timestamp`] helpers.
//! 2. [`cascade`] (`src/cascade.rs`) — Deterministic **Tier 0** metadata filter,
//!    deadline boost, urgency-to-decay mapping, and hexagonal **Tier 1**
//!    [`SignalClassifier`] port (`NoopClassifier`, `DeterministicStubClassifier`).
//! 3. [`voc`] (`src/voc.rs`) — Pure **Russell & Wefald** Value of Computation
//!    math: [`delay_loss`], [`wake_cost`], [`net_value`], and [`WakeDecision`].
//! 4. [`bucket`] (`src/bucket.rs`) — **Lapicque / Tabuada** Leaky
//!    Integrate-and-Fire [`PendingBucket`] coalescing and quiet-hours deferral.
//! 5. [`calibrate`] (`src/calibrate.rs`) — Online **Beta-Bernoulli** per-source
//!    action rate [`SourceStats`], asymmetric FN/FP threshold shifts, and the
//!    minimum-stakes safety floor.
//! 6. [`lease`] (`src/lease.rs`) — Durable at-least-once [`WakeLease`],
//!    order-independent [`IdempotencyKey`], and closed-loop [`WakeOutcome`].
//! 7. [`store`] (`src/store.rs`) & [`engine`] (`src/engine.rs`) — Hexagonal
//!    [`WakeStore`] port, `BTreeMap`-backed [`InMemoryWakeStore`], and the
//!    end-to-end [`WakeEngine`] façade.
//!
//! Optional Cargo feature adapters (inside this single crate folder):
//!
//! - `sqlite` (`src/sqlite.rs`) — Persistent ACID `SqliteWakeStore` with WAL
//!   mode, foreign keys, `schema_migrations`, and `(scope, ...)` isolation.
//! - `mcp` (`src/bin/bunyan-wake-mcp.rs`) — Stdio JSON-RPC 2.0 MCP server
//!   exposing six tools for Claude Code, Codex, or external orchestrators.
//!
//! Next, run `cargo run -p bunyan-wake --example walkthrough` to trace a full
//! 24-hour multi-channel attention lifecycle.
//!
//! ---
//!
//! ## Quick Example
//!
//! ```rust
//! use bunyan_wake::{
//!     ChannelKind, InMemoryWakeStore, KnownContext, RuntimeState, Signal,
//!     Timestamp, WakeDecision, WakeEngine, WakeOutcome,
//! };
//!
//! let mut engine = WakeEngine::new(InMemoryWakeStore::new());
//! let t = Timestamp::from_ymd_hms(2026, 12, 5, 10, 15, 0);
//!
//! // VIP DM 60 minutes before a demo -> high expected delay loss -> WakeNow
//! let vip_dm = Signal::new(
//!     "ops",
//!     "sig-vip-1",
//!     "agent:main",
//!     "vip:lead",
//!     ChannelKind::DirectMessage,
//!     t,
//!     "Need latest latency metrics before 11:15 demo",
//! )
//! .with_context(
//!     KnownContext::default()
//!         .with_vip(true)
//!         .with_valid_until(t.plus_hours(1)),
//! );
//!
//! let runtime = RuntimeState::default()
//!     .with_room_tokens(40_000)
//!     .with_wakes_this_hour(1);
//!
//! let receipt = engine.ingest_signal(vip_dm, &runtime).expect("ingest");
//! assert!(matches!(receipt.decision, WakeDecision::WakeNow { .. }));
//!
//! let lease = receipt.lease.expect("minted lease");
//! let claimed = engine
//!     .claim_lease(&"ops".into(), &lease.lease_id, t.plus_secs(1), None)
//!     .expect("claim");
//! let committed = engine
//!     .commit_outcome(
//!         &"ops".into(),
//!         &claimed.lease_id,
//!         WakeOutcome::AckActed,
//!         t.plus_secs(15),
//!     )
//!     .expect("commit");
//! assert_eq!(committed.updated_sources[0].acted, 1);
//! ```

pub mod ask;
pub mod bucket;
pub mod calibrate;
pub mod cascade;
pub mod engine;
pub mod fit;
pub mod lease;
pub mod signal;
#[cfg(feature = "sqlite")]
pub mod sqlite;
pub mod store;
pub mod voc;

pub use ask::{
    AskConfig, AskThresholds, AskVerdict, act_or_ask, addressed_probability, ask_thresholds,
};
pub use bucket::{
    BucketConfig, BucketContribution, BucketOutcome, PendingBucket, decayed_potential,
    defer_signal, evaluate_threshold, integrate_signal,
};
pub use calibrate::{
    CalibratedParams, CalibrationConfig, DriftState, ForgettingConfig, SourceStats,
    effective_parameters, effective_parameters_at, record_outcome,
};
pub use cascade::{
    CascadeConfig, DeterministicStubClassifier, NoopClassifier, SignalClassifier, Tier0Result,
    Tier1Estimate, classify_signal, classify_tier0, hard_deadline_multiplier, urgency_to_tau_secs,
};
pub use engine::{CommitReceipt, IngestReceipt, WakeConfig, WakeEngine, WakeError};
pub use fit::{
    Confusion, FitConfig, FitReport, FitSample, RandomBaseline, best_threshold, confusion,
    fit_cost_constants,
};
pub use lease::{
    IdempotencyKey, LeaseId, LeaseStatus, LeaseStatusParseError, WakeLease, WakeOutcome,
    WakeOutcomeParseError, derive_idempotency_key,
};
pub use signal::{
    CategoryDistribution, CategoryWeights, ChannelKind, ChannelParseError, ClassificationTier,
    KnownContext, SECONDS_PER_DAY, SECONDS_PER_HOUR, ScopeId, Signal, SignalCategory,
    SignalClassification, SignalId, SourceKey, TargetId, Timestamp, TimestampParseError,
    parse_timestamp,
};
#[cfg(feature = "sqlite")]
pub use sqlite::SqliteWakeStore;
pub use store::{InMemoryWakeStore, StoreError, WakeStore, WakeStoreSnapshot};
pub use voc::{RuntimeState, VocConfig, WakeDecision, delay_loss, net_value, wake_cost};
