//! # `bunyan-ground`
//!
//! **Zero-I/O entity, relation, predicate (`EDC`), and UTC temporal grounding**
//! — sitting directly upstream of `bunyan-revision` to turn messy surface
//! mentions, open verbs, and relative timestamps into stable canonical slot
//! addresses, reversible clusters, and anchored validity intervals.
//!
//! Downstream belief revision fails silently whenever `"Alex"` (infra) and
//! `"Alex"` (mobile) merge into one identity, `"checkout-prod"` merges with
//! `"checkout-demo"`, `"migrated off"` misses `"cloud_provider"`, or
//! `"yesterday"` never resolves to UTC seconds. `bunyan-ground` prevents all
//! four failures from first principles:
//!
//! 1. **Stage 0 `ExternalKey` Fast-Path:** Deterministic `(kind, value)` keys
//!    auto-link with zero scorer/LLM calls, while differing values on an
//!    `exclusive` key (or [`EntityType`] clashes) raise hard `Cannot-Link`
//!    guards and automatically split polluted clusters.
//! 2. **Dual-Graph Disambiguation:** A [`ContextGraph`] blends lexical score
//!    with neighborhood Jaccard and natural-log `Adamic-Adar` (`1 / ln(deg)`)
//!    for homonym disambiguation, while an [`AliasGraph`] preserves every raw
//!    mention, signed edge, and `Must-Link` / `Cannot-Link` wall.
//! 3. **Calibrated 3-Way Bayes Risk Gate:** Minimizes asymmetric error loss
//!    via closed-form thresholds `T_low = C_D / C_FS` and `T_high = 1 - C_D / C_FM`,
//!    routing ambiguous middle scores to `Defer` instead of false-merging, and
//!    calibrating `ECE` online via [`GroundEngine::record_feedback`].
//! 4. **Reversible Correlation Clustering:** `merge()`, `split_by_mentions()`,
//!    and `split_by_phrases()` partition clusters cleanly, leaving indecisive
//!    prose mentions in `ambiguous_mentions` and erecting permanent `Cannot-Link`
//!    walls across cuts.
//! 5. **`EDC` Predicate Alignment & UTC / Allen Grounding:** Maps open predicates
//!    against a cardinality-locked [`AttributeRegistry`], gates polarity
//!    (`Assert` / `Retract` / filtered `Speculate`), anchors relative phrases
//!    to UTC half-open [`TimeInterval`]s, and classifies all 13 Allen relations.
//!
//! ---
//!
//! ## Reading Tour (Recommended Order)
//!
//! Read the modules in exact numerical order from primitives up to the façade:
//!
//! 1. [`mention`] (`src/mention.rs`) — [`ScopeId`], [`EntityId`], [`MentionId`],
//!    [`ExternalKey`], [`EntityType`], [`Mention`], [`RawClaim`], [`Polarity`],
//!    [`Cardinality`], and dependency-free UTC [`Timestamp`] / [`TimeInterval`].
//! 2. [`ports`] (`src/ports.rs`) — Hexagonal [`MentionExtractor`],
//!    [`PairScorer`], [`PredicateMatcher`] traits + offline baseline
//!    implementations.
//! 3. [`external_key`] (`src/external_key.rs`) — Stage 0 deterministic
//!    fast-path and late cluster conflict detection.
//! 4. [`graph`] (`src/graph.rs`) — Dual [`ContextGraph`] (blocking, Jaccard,
//!    natural-log `Adamic-Adar`, blended score) and [`AliasGraph`].
//! 5. [`gate`] (`src/gate.rs`) — [`CostProfile`], closed-form 3-way Bayes gate
//!    (`Link | Defer | SpawnNew`), [`DecisionReceipt`], and online `ECE`
//!    calibration.
//! 6. [`cluster`] (`src/cluster.rs`) — Reversible correlation clustering
//!    (`Cost(C)`, `plan_merge`, `plan_split_by_mentions`, `plan_split_by_phrases`).
//! 7. [`predicate`] (`src/predicate.rs`) — 3-stage `EDC` alignment, live
//!    [`AttributeRegistry`] with cardinality lock, and [`evaluate_polarity`].
//! 8. [`temporal`] (`src/temporal.rs`) — Deterministic UTC relative-date
//!    anchoring and all 13 [`AllenRelation`] variants.
//! 9. [`handshake`] (`src/handshake.rs`) — [`GroundedClaim`],
//!    [`SlotMergeEvent`], [`SlotSplitEvent`], and [`GroundReceipt`].
//! 10. [`store`] & [`engine`] — [`GroundStore`], [`InMemoryGroundStore`], and
//!     the [`GroundEngine`] façade.
//!
//! Optional Cargo feature adapters (inside this single crate folder):
//!
//! - `sqlite` (`src/sqlite.rs`) — Persistent ACID `SqliteGroundStore` with WAL
//!   mode, foreign keys, `schema_migrations`, and `(scope, ...)` isolation.
//! - `mcp` (`src/bin/bunyan-ground-mcp.rs`) — Stdio JSON-RPC 2.0 MCP server
//!   exposing six tools (`ground_ingest`, `ground_split`, `ground_merge`,
//!   `ground_feedback`, `ground_lookup`, `ground_inspect`).
//!
//! Next, run `cargo run -p bunyan-ground --example walkthrough` to watch a
//! multi-day release-ops grounding walkthrough execute end to end.
//!
//! ---
//!
//! ## Quick Example
//!
//! ```rust
//! use bunyan_ground::{
//!     ClaimAction, EntityType, ExternalKey, GroundEngine, InMemoryGroundStore,
//!     IngestBatch, Mention, Polarity, RawClaim, RawTemporalExpr, ScopeId,
//!     Timestamp,
//! };
//!
//! let scope = ScopeId::new("release-ops");
//! let fri = Timestamp::from_ymd_hms(2026, 12, 4, 15, 0, 0);
//! let mut engine = GroundEngine::with_defaults(InMemoryGroundStore::new());
//!
//! let prod = Mention::new("m-1", scope.clone(), "checkout-prod", EntityType::Service, fri)
//!     .with_external_key(ExternalKey::exclusive("deploy_env", "production"));
//! let demo = Mention::new("m-2", scope.clone(), "checkout-demo", EntityType::Service, fri)
//!     .with_external_key(ExternalKey::exclusive("deploy_env", "demo"));
//!
//! let claim = RawClaim::new("c-1", scope.clone(), "m-1", "migrated off", "aws", fri)
//!     .with_polarity(Polarity::Retract)
//!     .with_temporal(RawTemporalExpr::relative("yesterday"));
//!
//! let receipt = engine
//!     .ingest(IngestBatch::new(scope.clone(), vec![prod, demo], vec![claim]))
//!     .expect("ingest batch");
//!
//! assert_eq!(receipt.grounded_claims.len(), 1);
//! assert_eq!(receipt.grounded_claims[0].action, ClaimAction::Retract);
//! assert_eq!(receipt.grounded_claims[0].slot.attribute.as_str(), "cloud_provider");
//! assert_eq!(receipt.grounded_claims[0].valid_from, Timestamp::from_ymd(2026, 12, 3));
//! ```

pub mod cluster;
pub mod engine;
pub mod external_key;
pub mod gate;
pub mod graph;
pub mod handshake;
pub mod mention;
pub mod ports;
pub mod predicate;
pub mod store;
pub mod temporal;

#[cfg(feature = "sqlite")]
pub mod sqlite;

pub use cluster::{
    ClusterError, MergePlan, SplitPlan, disagreement_cost, merge_delta_cost, plan_merge,
    plan_split_by_mentions, plan_split_by_phrases, validate_constraints,
};
pub use engine::{
    FeedbackReceipt, GroundEngine, GroundError, IngestBatch, LookupResult, ScopeInspection,
};
pub use external_key::{
    InternalClusterConflict, Stage0Conflict, Stage0Evaluation, detect_internal_cluster_conflict,
    evaluate_stage0,
};
pub use gate::{
    CalibrationBin, CalibrationReport, CalibrationState, CostProfile, CostProfileError,
    DecisionReceipt, FeedbackOutcome, GateDecision, GateThresholds, ResolutionStage,
    compute_thresholds, evaluate_gate, expected_risks,
};
pub use graph::{
    AliasEdge, AliasGraph, ContextGraph, EdgeSource, GraphConfig, GraphScoreBreakdown, adamic_adar,
    blend_score, blocking_candidates, entity_node_key, neighborhood_jaccard, normalize_adamic_adar,
    normalize_node_key, ordered_entity_pair, ordered_mention_pair, score_context_similarity,
};
pub use handshake::{
    ClaimAction, FilteredSpeculation, GroundReceipt, GroundedClaim, SlotAddress, SlotMergeEvent,
    SlotSplitEvent,
};
pub use mention::{
    AttributeKey, Cardinality, CardinalityParseError, ContextEdge, DecisionId, EntityId,
    EntityType, EntityTypeParseError, EventId, ExternalKey, Mention, MentionId, Polarity,
    PolarityParseError, RawClaim, RawTemporalExpr, SECONDS_PER_DAY, SECONDS_PER_HOUR, ScopeId,
    TimeInterval, Timestamp, TimestampParseError, Weekday, WeekdayParseError, parse_timestamp,
};
pub use ports::{
    CandidateProfile, DeterministicStubExtractor, DeterministicStubScorer, LexicalPairScorer,
    LexicalPredicateMatcher, MentionExtractor, PairScore, PairScorer, PredicateMatch,
    PredicateMatcher,
};
pub use predicate::{
    AttributeRegistry, AttributeSpec, DEFAULT_EDC_THRESHOLD, EdcResult, PredicateError,
    canonicalize_predicate, evaluate_polarity,
};
#[cfg(feature = "sqlite")]
pub use sqlite::SqliteGroundStore;
pub use store::{EntityRecord, GroundStore, InMemoryGroundStore, StoreError};
pub use temporal::{
    AllenRelation, TemporalError, allen_relation, anchor_temporal, overlaps, validate_interval,
};
