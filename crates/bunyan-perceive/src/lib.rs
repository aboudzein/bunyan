//! # `bunyan-perceive`
//!
//! **Zero-I/O bilingual conversational perception engine** — the seventh pillar
//! in the Bunyan workspace, turning raw multilingual messages into calibrated,
//! span-verified, mutation-gated downstream handoffs without silently dropping
//! human nuance or waking frontier models on ambient banter.
//!
//! Compact local models (`~1.05 GB` `Q4_K_M`, `< 1.4 GB` VRAM) make reliable
//! edge perception practical, but empirical `v0` benchmarks uncovered four
//! failure modes that naive wrappers miss:
//!
//! 1. **Unconstrained JSON drift (`schema`):** Without constrained GBNF
//!    decoding, compact `1.7B` models hit only `11.7%` raw schema compliance
//!    versus `100.0%` under [`export_gbnf_grammar`].
//! 2. **Claim leakage past `should_mutate_belief: false` (`gate`):** Models
//!    still populate `claims[]` on sarcasm and ambient backchannels (`95%`
//!    false-belief poisoning unfiltered vs. `10%` strictly gated).
//! 3. **GBNF syntax-token saturation (`calibration`):** Averaging all output
//!    token logprobs saturates near `1.0` on forced JSON punctuation (`AUROC
//!    0.391`), whereas semantic decision-token probabilities and top-2 margins
//!    reach `AUROC 0.720–0.802` and drive remaining poisoning to `0%` under
//!    selective escalation.
//! 4. **Verbatim span grounding & bilingual deictic binding (`envelope`, `span`):**
//!    Binds `"I"`/`"you"`/`"أنا"`/`"أنت"` deterministically, extracts URLs,
//!    emails, PR refs, task keys, and ISO dates additively, and verifies every
//!    evidence quote byte-for-byte in UTF-8 (with optional Arabic normalization).
//!
//! ---
//!
//! ## Reading Tour (Recommended Order)
//!
//! Read the modules in exact numerical order from primitives up to the façade:
//!
//! 1. [`envelope`] (`src/envelope.rs`) — Typed IDs ([`ScopeId`], [`EnvelopeId`],
//!    [`TurnId`], [`ProposalId`], [`SenderId`], [`DecisionId`], [`ClaimId`]),
//!    UTC [`Timestamp`], [`PerceptionEnvelope`], [`resolve_deictic_bindings`],
//!    and additive [`DeterministicKeyExtractor`].
//! 2. [`schema`] (`src/schema.rs`) — [`DialogueAct`], [`EpistemicModality`],
//!    [`Polarity`], [`ClaimPolarity`], [`SocialTone`], [`CandidateLift`],
//!    [`export_json_schema`], [`export_gbnf_grammar`], and strict
//!    [`parse_candidate_lift`].
//! 3. [`span`] (`src/span.rs`) — Exact UTF-8 byte-span verifier
//!    ([`verify_span`]) and lossless Arabic orthographic normalizer
//!    ([`normalize_arabic_with_map`]).
//! 4. [`calibration`] (`src/calibration.rs`) — [`TokenMarginSignal`],
//!    [`diagnose_sequence_saturation`], [`PlattCalibrator`], split-conformal
//!    [`ConformalThresholds`], 3-way Bayes risk [`decide_cascade`], and
//!    `AUROC` / `ECE` / `Risk-Coverage` sweeps.
//! 5. [`gate`] (`src/gate.rs`) — Strict Track A [`evaluate_mutation_gate`],
//!    unconditional Track B [`SocialSignal`] preservation, and typed 4-way
//!    [`FanOutPackets`] (`Ground`, `Focus`, `Wake`, `Provenance`).
//! 6. [`ports`] (`src/ports.rs`) — Hexagonal [`PerceptionModel`], optional
//!    [`EntailmentVerifier`], [`PerceptionStore`], [`InMemoryPerceptionStore`],
//!    [`ReplayModel`], and [`DeterministicStubModel`].
//! 7. [`engine`] (`src/engine.rs`) — Sans-I/O [`PerceptionEngine`] coordinator
//!    implementing [`PerceptionEngine::prepare`] and
//!    [`PerceptionEngine::verify_and_finalize`].
//!
//! Optional Cargo feature adapters (inside this single crate folder):
//!
//! - `sqlite` (`src/sqlite.rs`) — Persistent ACID `SqlitePerceptionStore` with
//!   WAL mode, foreign keys, `schema_migrations`, and `(scope, ...)` isolation.
//! - `mcp` (`src/mcp.rs` + `src/bin/bunyan-perceive-mcp.rs`) — Pure JSON-RPC
//!   2.0 dispatcher and stdio MCP server exposing six tools
//!   (`perceive_export_grammar`, `perceive_prepare`, `perceive_verify`,
//!   `perceive_verify_span`, `perceive_feedback`, `perceive_inspect`).
//!
//! Next, run `cargo run -p bunyan-perceive --example walkthrough` to trace a
//! bilingual conversation step by step.
//!
//! ---
//!
//! ## Quick Example
//!
//! ```rust
//! use bunyan_perceive::{
//!     CascadeAction, DeterministicStubModel, OpenProposal, PerceptionEngine,
//!     PerceptionEnvelope, ScopeId, SenderIdentity, Timestamp,
//! };
//!
//! let scope = ScopeId::new("workspace");
//! let ts = Timestamp::from_ymd_hms(2026, 12, 6, 18, 0, 0);
//! let mut engine = PerceptionEngine::new(scope.clone());
//! let stub = DeterministicStubModel::new();
//!
//! // 1. Short confirmation with an open proposal confirms safely.
//! let confirmed_env = PerceptionEnvelope::new(
//!     "e-1",
//!     scope.clone(),
//!     "direct_message",
//!     SenderIdentity::new("u-tariq", "Tariq"),
//!     ts,
//!     "sounds good",
//! )
//! .with_open_proposal(OpenProposal::new("p-1", "Maya", "Meet at 6?"));
//!
//! let d1 = engine.perceive_with(&confirmed_env, &[], &stub, None)?;
//! assert_eq!(d1.cascade_action, CascadeAction::AcceptLocal);
//! assert_eq!(d1.mutated_belief_count(), 1);
//!
//! // 2. Same text without an open proposal stays ambient Track B Backchannel.
//! let ambient_env = PerceptionEnvelope::new(
//!     "e-2",
//!     scope,
//!     "group_chat",
//!     SenderIdentity::new("u-tariq", "Tariq"),
//!     ts.plus_mins(1),
//!     "sounds good",
//! );
//! let d2 = engine.perceive_with(&ambient_env, &[], &stub, None)?;
//! assert_eq!(d2.mutated_belief_count(), 0);
//! assert!(d2.social_signal.raw_text_preserved);
//! # Ok::<(), bunyan_perceive::PerceiveError>(())
//! ```

pub mod calibration;
pub mod engine;
pub mod envelope;
pub mod gate;
pub mod ports;
pub mod schema;
pub mod span;

#[cfg(feature = "sqlite")]
pub mod sqlite;

#[cfg(feature = "mcp")]
pub mod mcp;

pub use calibration::{
    CalibrationMetrics, CascadeAction, CascadeConfig, CascadeCosts, ConfidenceFeature,
    ConformalThresholds, FieldTokenStat, GeneratedToken, PlattCalibrator, ReliabilityBin,
    RiskCoveragePoint, RiskCoverageSample, SequenceSaturationReport, TokenMarginSignal,
    TopTokenLogprob, compute_auroc, compute_calibration_metrics, compute_risk_coverage_sweep,
    decide_cascade, diagnose_sequence_saturation, extract_token_margin_signal,
};
pub use engine::{
    PERCEPTION_SYSTEM_PROMPT, PerceptionConfig, PerceptionDecision, PerceptionEngine,
};
pub use envelope::{
    AnchorKind, ClaimId, DecisionId, DeicticBindings, DeicticTarget, DeterministicKeyExtractor,
    EnvelopeId, ExternalKey, ExtractedAnchor, OpenProposal, PerceiveError, PerceptionEnvelope,
    ProposalId, RecentTurn, ReplyContext, ScopeId, SenderId, SenderIdentity, TemporalAnchor,
    Timestamp, TimestampParseError, TurnId, is_unresolved_pronoun, parse_timestamp,
    resolve_deictic_bindings, resolve_pronoun_entity,
};
pub use gate::{
    FanOutContext, FanOutPackets, FocusHandoff, GateRejectionReason, GroundHandoff,
    GroundMentionPacket, GroundRawClaimPacket, MutationGatePolicy, MutationGateReport,
    MutationGateVerdict, ProvenanceHandoff, QuarantinedClaim, SocialSignal, VerifiedClaim,
    WakeCategoryHint, WakeHandoff, build_fan_out, build_social_signal, evaluate_mutation_gate,
    fnv1a_64_hex,
};
pub use ports::{
    DeterministicStubModel, EntailmentVerdict, EntailmentVerifier, InMemoryPerceptionStore,
    LiftRequest, ModelMeta, NoopEntailmentVerifier, PerceptionModel, PerceptionSnapshot,
    PerceptionStore, RawModelOutput, ReplayModel, TableEntailmentVerifier, format_user_prompt,
};
pub use schema::{
    CLAIM_POLARITY_VARIANTS, CandidateLift, ClaimPolarity, DIALOGUE_ACT_VARIANTS, DialogueAct,
    EpistemicModality, MODALITY_VARIANTS, POLARITY_VARIANTS, Polarity, SOCIAL_TONE_VARIANTS,
    SocialTone, TrackAClaim, TrackAOutput, TrackBSocial, WIRE_SCHEMA_VERSION, export_gbnf_grammar,
    export_json_schema, parse_candidate_lift,
};
pub use span::{
    SpanMatchMode, SpanMismatch, SpanMismatchReason, SpanSource, SpanVerificationPolicy,
    VerifiedSpan, normalize_arabic, normalize_arabic_with_map, verify_quote_in_text, verify_span,
};

#[cfg(feature = "sqlite")]
pub use sqlite::SqlitePerceptionStore;

#[cfg(feature = "mcp")]
pub use mcp::{McpDispatcher, PROTOCOL_VERSION, tool_descriptors};
