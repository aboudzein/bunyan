//! Hexagonal model, NLI entailment, and storage ports for `bunyan-perceive`.
//!
//! `bunyan-perceive` defines zero-I/O traits rather than embedding HTTP clients,
//! GGUF runtimes, or SQLite dependencies inside its core:
//!
//! - [`PerceptionModel`] — optional local or remote constrained-decoding engine
//!   when callers prefer `engine.perceive_with(...)` over explicit Sans-I/O
//!   [`PerceptionEngine::prepare`](crate::engine::PerceptionEngine::prepare) /
//!   [`PerceptionEngine::verify_and_finalize`](crate::engine::PerceptionEngine::verify_and_finalize).
//! - [`EntailmentVerifier`] — optional neural NLI cross-check confirming that an
//!   extracted claim is logically entailed by the source message/proposal.
//! - [`PerceptionStore`] — durable snapshot persistence port with a built-in
//!   zero-I/O [`InMemoryPerceptionStore`] (and optional `SqlitePerceptionStore`
//!   under `--features sqlite`).
//! - [`ReplayModel`] and [`DeterministicStubModel`] — deterministic in-memory
//!   adapters for replay benchmarks, walkthroughs, and CI tests.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::calibration::{ConformalThresholds, GeneratedToken, PlattCalibrator, TokenMarginSignal};
use crate::engine::{PerceptionConfig, PerceptionDecision};
use crate::envelope::{
    DeicticBindings, EnvelopeId, ExtractedAnchor, OpenProposal, PerceiveError, ScopeId, Timestamp,
};
use crate::schema::{
    CandidateLift, ClaimPolarity, DialogueAct, EpistemicModality, Polarity, SocialTone,
    TrackAClaim, TrackAOutput, TrackBSocial,
};

/// Metadata describing which model and decoding constraints produced an output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelMeta {
    /// Model identifier (`"LiquidAI/LFM3-1.7B-GGUF"`, `"stub"`, `"replay"`, etc.).
    pub model_id: String,
    /// Specific quant or revision string (`"Q4_K_M"`, `"Q8_0"`, `"v1"`).
    pub model_version: String,
    /// Optional quantization tag.
    #[serde(default)]
    pub quantization: Option<String>,
    /// Whether strict GBNF grammar constrained decoding was active.
    pub gbnf_constrained: bool,
}

impl Default for ModelMeta {
    fn default() -> Self {
        Self {
            model_id: "external".to_owned(),
            model_version: "gbnf-v1".to_owned(),
            quantization: None,
            gbnf_constrained: true,
        }
    }
}

/// Prepared model-invocation payload emitted by [`PerceptionEngine::prepare`](crate::engine::PerceptionEngine::prepare).
///
/// The host application sends `system_prompt`, `user_prompt`, and `gbnf_grammar`
/// (or `json_schema`) to its local `llama.cpp` server or remote endpoint, then
/// feeds the returned JSON string and token logprobs back into
/// [`PerceptionEngine::verify_and_finalize`](crate::engine::PerceptionEngine::verify_and_finalize).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LiftRequest {
    /// Originating envelope identifier.
    pub envelope_id: EnvelopeId,
    /// Multi-tenant isolation scope.
    pub scope: ScopeId,
    /// Zero-shot bilingual system prompt instructing Track B before Track A.
    pub system_prompt: String,
    /// Deterministic serialized user payload combining envelope, deictic bindings, and anchors.
    pub user_prompt: String,
    /// Draft 2020-12 JSON Schema locked to [`CandidateLift`].
    pub json_schema: Value,
    /// Exact `llama.cpp` GBNF grammar locked to [`CandidateLift`].
    pub gbnf_grammar: String,
    /// Precomputed first/second-person & relative-date bindings.
    pub deictic_bindings: DeicticBindings,
    /// Additive anchors extracted from the incoming message.
    pub extracted_anchors: Vec<ExtractedAnchor>,
    /// Merged active open proposals visible for this turn.
    pub open_proposals: Vec<OpenProposal>,
    /// Wire schema version (`WIRE_SCHEMA_VERSION`).
    pub schema_version: u32,
}

/// Raw constrained model response passed into verification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RawModelOutput {
    /// Raw JSON string emitted by the model.
    pub raw_json: String,
    /// Generated tokens with optional `top_logprobs` for margin extraction.
    #[serde(default)]
    pub tokens: Vec<GeneratedToken>,
    /// Optional precomputed [`TokenMarginSignal`] (when caller extracted logprobs externally).
    #[serde(default)]
    pub precomputed_signal: Option<TokenMarginSignal>,
    /// Model identification & grammar metadata.
    #[serde(default)]
    pub model_meta: ModelMeta,
    /// Optional observed inference latency in milliseconds.
    #[serde(default)]
    pub latency_ms: Option<f64>,
}

/// Port implemented by any local GGUF runtime or remote structured inference adapter.
pub trait PerceptionModel {
    /// Executes constrained perception decoding for `request`.
    ///
    /// # Errors
    /// Returns [`PerceiveError::ModelFailure`] if model execution fails.
    fn lift(&self, request: &LiftRequest) -> Result<RawModelOutput, PerceiveError>;
}

/// Optional neural NLI verification verdict for one candidate claim.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "verdict", rename_all = "snake_case")]
pub enum EntailmentVerdict {
    /// Source premise clearly entails the candidate claim.
    Entailed {
        /// Entailment probability in `[0.0, 1.0]`.
        score: f64,
    },
    /// Premise neither confirms nor refutes the candidate claim.
    Neutral {
        /// Entailment probability in `[0.0, 1.0]`.
        score: f64,
    },
    /// Premise contradicts the candidate claim.
    Contradicted {
        /// Entailment probability in `[0.0, 1.0]`.
        score: f64,
    },
}

impl EntailmentVerdict {
    /// Returns the underlying entailment score in `[0.0, 1.0]`.
    pub const fn entailment_score(self) -> f64 {
        match self {
            Self::Entailed { score } | Self::Neutral { score } | Self::Contradicted { score } => {
                score
            }
        }
    }
}

/// Optional neural NLI port double-checking candidate claims against envelope premises.
pub trait EntailmentVerifier {
    /// Scores whether `premise` supports `claim`.
    ///
    /// # Errors
    /// Returns [`PerceiveError::ModelFailure`] on verifier failure.
    fn verify(
        &self,
        premise: &str,
        claim: &TrackAClaim,
    ) -> Result<EntailmentVerdict, PerceiveError>;
}

/// Zero-I/O pass-through verifier accepting all span-grounded claims at score `1.0`.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoopEntailmentVerifier;

impl EntailmentVerifier for NoopEntailmentVerifier {
    fn verify(
        &self,
        _premise: &str,
        _claim: &TrackAClaim,
    ) -> Result<EntailmentVerdict, PerceiveError> {
        Ok(EntailmentVerdict::Entailed { score: 1.0 })
    }
}

/// Deterministic lookup-table NLI verifier keyed by `(entity, attribute, value)` or quote substring.
#[derive(Debug, Clone, Default)]
pub struct TableEntailmentVerifier {
    verdicts: BTreeMap<String, EntailmentVerdict>,
    default_score: f64,
}

impl TableEntailmentVerifier {
    /// Creates an empty lookup verifier with a default neutral/entailed score.
    pub const fn new(default_score: f64) -> Self {
        Self {
            verdicts: BTreeMap::new(),
            default_score,
        }
    }

    /// Registers an explicit [`EntailmentVerdict`] for `evidence_quote`.
    #[must_use]
    pub fn with_quote_verdict(
        mut self,
        evidence_quote: impl Into<String>,
        verdict: EntailmentVerdict,
    ) -> Self {
        self.verdicts.insert(evidence_quote.into(), verdict);
        self
    }
}

impl EntailmentVerifier for TableEntailmentVerifier {
    fn verify(
        &self,
        _premise: &str,
        claim: &TrackAClaim,
    ) -> Result<EntailmentVerdict, PerceiveError> {
        if let Some(&v) = self.verdicts.get(&claim.evidence_quote) {
            return Ok(v);
        }
        Ok(if self.default_score >= 0.5 {
            EntailmentVerdict::Entailed {
                score: self.default_score,
            }
        } else {
            EntailmentVerdict::Neutral {
                score: self.default_score,
            }
        })
    }
}

/// Full serializable snapshot of a `PerceptionEngine` scope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PerceptionSnapshot {
    /// Snapshot schema version (`1`).
    pub schema_version: u32,
    /// Multi-tenant isolation scope.
    pub scope: ScopeId,
    /// Active configuration for this scope.
    pub config: PerceptionConfig,
    /// Online Platt calibration state.
    pub calibrator: PlattCalibrator,
    /// Split-conformal risk-control cutoffs.
    pub thresholds: ConformalThresholds,
    /// Recorded recent perception decisions.
    pub decisions: Vec<PerceptionDecision>,
    /// Cumulative feedback observations applied via `record_outcome`.
    pub feedback_count: usize,
    /// UTC timestamp of the most recent recorded decision.
    #[serde(default)]
    pub last_updated_at: Option<Timestamp>,
}

/// Persistence port for saving and restoring scoped [`PerceptionSnapshot`]s.
pub trait PerceptionStore {
    /// Persists `snapshot` atomically, keyed by `snapshot.scope`.
    ///
    /// # Errors
    /// Returns [`PerceiveError::Storage`] on persistence failure.
    fn save_snapshot(&mut self, snapshot: &PerceptionSnapshot) -> Result<(), PerceiveError>;

    /// Loads the persisted snapshot for `scope`, or `None` if absent.
    ///
    /// # Errors
    /// Returns [`PerceiveError::Storage`] on storage/deserialization failure.
    fn load_snapshot(&self, scope: &ScopeId) -> Result<Option<PerceptionSnapshot>, PerceiveError>;

    /// Lists all stored [`ScopeId`]s sorted lexicographically.
    ///
    /// # Errors
    /// Returns [`PerceiveError::Storage`] on storage failure.
    fn list_scopes(&self) -> Result<Vec<ScopeId>, PerceiveError>;

    /// Deletes all persisted state for `scope`.
    ///
    /// # Errors
    /// Returns [`PerceiveError::Storage`] on storage failure.
    fn delete_scope(&mut self, scope: &ScopeId) -> Result<(), PerceiveError>;
}

/// Zero-I/O in-memory implementation of [`PerceptionStore`] backed by a `BTreeMap`.
#[derive(Debug, Clone, Default)]
pub struct InMemoryPerceptionStore {
    snapshots: BTreeMap<ScopeId, PerceptionSnapshot>,
}

impl InMemoryPerceptionStore {
    /// Creates an empty in-memory store.
    pub fn new() -> Self {
        Self::default()
    }
}

impl PerceptionStore for InMemoryPerceptionStore {
    fn save_snapshot(&mut self, snapshot: &PerceptionSnapshot) -> Result<(), PerceiveError> {
        self.snapshots
            .insert(snapshot.scope.clone(), snapshot.clone());
        Ok(())
    }

    fn load_snapshot(&self, scope: &ScopeId) -> Result<Option<PerceptionSnapshot>, PerceiveError> {
        Ok(self.snapshots.get(scope).cloned())
    }

    fn list_scopes(&self) -> Result<Vec<ScopeId>, PerceiveError> {
        Ok(self.snapshots.keys().cloned().collect())
    }

    fn delete_scope(&mut self, scope: &ScopeId) -> Result<(), PerceiveError> {
        self.snapshots.remove(scope);
        Ok(())
    }
}

/// Deterministic replay adapter keyed by [`EnvelopeId`] for empirical benchmarks.
#[derive(Debug, Clone, Default)]
pub struct ReplayModel {
    entries: BTreeMap<EnvelopeId, RawModelOutput>,
}

impl ReplayModel {
    /// Creates an empty replay table.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a pre-recorded [`RawModelOutput`] for `envelope_id`.
    #[must_use]
    pub fn with_output(
        mut self,
        envelope_id: impl Into<EnvelopeId>,
        output: RawModelOutput,
    ) -> Self {
        self.entries.insert(envelope_id.into(), output);
        self
    }

    /// Inserts a pre-recorded [`RawModelOutput`] mutably.
    pub fn insert(&mut self, envelope_id: impl Into<EnvelopeId>, output: RawModelOutput) {
        self.entries.insert(envelope_id.into(), output);
    }
}

impl PerceptionModel for ReplayModel {
    fn lift(&self, request: &LiftRequest) -> Result<RawModelOutput, PerceiveError> {
        self.entries
            .get(&request.envelope_id)
            .cloned()
            .ok_or_else(|| {
                PerceiveError::ModelFailure(format!(
                    "no replay output recorded for envelope '{}'",
                    request.envelope_id
                ))
            })
    }
}

/// Zero-I/O deterministic bilingual perception stub for examples and tests.
///
/// Inspects the serialized payload inside [`LiftRequest::user_prompt`] and emits
/// strict GBNF-compliant JSON + realistic [`TokenMarginSignal`]s without calling
/// any network or local LLM binary.
#[derive(Debug, Clone, Copy, Default)]
pub struct DeterministicStubModel;

impl DeterministicStubModel {
    /// Creates a new deterministic stub model.
    pub const fn new() -> Self {
        Self
    }
}

impl PerceptionModel for DeterministicStubModel {
    fn lift(&self, request: &LiftRequest) -> Result<RawModelOutput, PerceiveError> {
        let payload = extract_payload_json(&request.user_prompt)?;
        let incoming = payload["incoming_message"]
            .as_str()
            .unwrap_or_default()
            .trim();
        let sender_name = payload["sender"]["name"].as_str().unwrap_or("Speaker");
        let (lift, signal) = build_stub_lift(incoming, sender_name, request);

        let raw_json = serde_json::to_string(&lift).map_err(|err| {
            PerceiveError::ModelFailure(format!("failed to serialize stub lift: {err}"))
        })?;

        Ok(RawModelOutput {
            raw_json,
            tokens: Vec::new(),
            precomputed_signal: Some(signal),
            model_meta: ModelMeta {
                model_id: "deterministic-stub".to_owned(),
                model_version: "v1".to_owned(),
                quantization: None,
                gbnf_constrained: true,
            },
            latency_ms: Some(1.2),
        })
    }
}

fn stub_claim(
    entity: impl Into<String>,
    attribute: &str,
    value: impl Into<String>,
    polarity: ClaimPolarity,
    evidence_quote: impl Into<String>,
    temporal_expr: Option<String>,
) -> Vec<TrackAClaim> {
    vec![TrackAClaim {
        entity: entity.into(),
        attribute: attribute.to_owned(),
        value: value.into(),
        polarity,
        evidence_quote: evidence_quote.into(),
        temporal_expr,
    }]
}

fn build_stub_lift(
    incoming: &str,
    sender_name: &str,
    request: &LiftRequest,
) -> (CandidateLift, TokenMarginSignal) {
    let lower = incoming.to_lowercase();
    if let Some(pair) = build_special_or_retract_stub(incoming, &lower, sender_name) {
        return pair;
    }
    if let Some(pair) = build_confirm_or_commit_stub(incoming, &lower, request) {
        return pair;
    }
    let claims = stub_claim(
        sender_name,
        "reported_update",
        incoming,
        ClaimPolarity::Assert,
        incoming,
        None,
    );
    stub_pair(
        SocialTone::Professional,
        "Operational status update.",
        DialogueAct::Inform,
        EpistemicModality::Fact,
        Polarity::Assert,
        true,
        claims,
        (0.92, 0.94, 0.95, 7.1, -0.02, 0.70),
    )
}

fn build_special_or_retract_stub(
    incoming: &str,
    lower: &str,
    sender_name: &str,
) -> Option<(CandidateLift, TokenMarginSignal)> {
    let has_any = |needles: &[&str]| {
        needles
            .iter()
            .any(|n| lower.contains(n) || incoming.contains(n))
    };
    if has_any(&["private jet", "antarctica", "حمام زاجل", "بساط الريح"]) {
        return Some(stub_pair(
            SocialTone::Sarcastic,
            "Sarcastic hyperbole; preserve banter without mutating beliefs.",
            DialogueAct::Joke,
            EpistemicModality::NonLiteral,
            Polarity::Neutral,
            false,
            Vec::new(),
            (0.91, 0.94, 0.93, 6.2, -0.03, 0.72),
        ));
    }
    if lower.starts_with("if ") || has_any(&["maybe", "not sure", "مش متأكد", "لو تأخر"])
    {
        return Some(stub_pair(
            SocialTone::Uncertain,
            "Hedged speculation; wait for confirmation.",
            DialogueAct::Speculate,
            EpistemicModality::Uncertain,
            Polarity::Neutral,
            false,
            Vec::new(),
            (0.64, 0.74, 0.69, 0.95, -0.02, 0.75),
        ));
    }
    if has_any(&["cancel", "no way", "reject", "لغينا", "إلغاء"]) {
        let claims = stub_claim(
            sender_name,
            "agreement_status",
            "cancelled",
            ClaimPolarity::Retract,
            incoming,
            None,
        );
        return Some(stub_pair(
            SocialTone::Professional,
            "Explicit rejection or cancellation.",
            DialogueAct::Cancel,
            EpistemicModality::Fact,
            Polarity::Retract,
            true,
            claims,
            (0.95, 0.97, 0.98, 9.1, -0.02, 0.68),
        ));
    }
    None
}

fn build_confirm_or_commit_stub(
    incoming: &str,
    lower: &str,
    request: &LiftRequest,
) -> Option<(CandidateLift, TokenMarginSignal)> {
    let has_any = |needles: &[&str]| {
        needles
            .iter()
            .any(|n| lower.contains(n) || incoming.contains(n))
    };
    let is_short_confirm = matches!(
        lower,
        "sounds good" | "sounds good!" | "ok" | "okay" | "yes" | "yes please" | "agreed"
    ) || incoming == "تمام"
        || incoming.contains("يلا ممتاز");
    if is_short_confirm && let Some(prop) = request.open_proposals.first() {
        let claims = stub_claim(
            &prop.proposer,
            "proposal_confirmed",
            &prop.text,
            ClaimPolarity::Assert,
            &prop.text,
            None,
        );
        return Some(stub_pair(
            SocialTone::Warm,
            &format!("Confirmed open proposal '{}'.", prop.proposal_id),
            DialogueAct::Confirm,
            EpistemicModality::Fact,
            Polarity::Assert,
            true,
            claims,
            (0.94, 0.96, 0.97, 8.4, -0.02, 0.70),
        ));
    }
    if is_short_confirm {
        return Some(stub_pair(
            SocialTone::Warm,
            "Ambient positive acknowledgment with no open proposal.",
            DialogueAct::Backchannel,
            EpistemicModality::Fact,
            Polarity::Neutral,
            false,
            Vec::new(),
            (0.93, 0.95, 0.96, 7.8, -0.02, 0.71),
        ));
    }
    if has_any(&["i'll ", "i will ", "أنا رح", "بعتلك"]) {
        let temporal = request
            .deictic_bindings
            .temporal_anchors
            .first()
            .map(|a| a.resolved_utc_date.clone());
        let claims = stub_claim(
            "I",
            "action_commitment",
            incoming,
            ClaimPolarity::Assert,
            incoming,
            temporal,
        );
        return Some(stub_pair(
            SocialTone::Professional,
            "Speaker committed to follow-up action.",
            DialogueAct::Commit,
            EpistemicModality::Fact,
            Polarity::Assert,
            true,
            claims,
            (0.92, 0.95, 0.96, 7.6, -0.02, 0.69),
        ));
    }
    None
}

#[expect(clippy::too_many_arguments)]
fn stub_pair(
    social_tone: SocialTone,
    summary_notes: &str,
    dialogue_act: DialogueAct,
    modality: EpistemicModality,
    polarity: Polarity,
    should_mutate_belief: bool,
    claims: Vec<TrackAClaim>,
    sig: (f64, f64, f64, f64, f64, f64),
) -> (CandidateLift, TokenMarginSignal) {
    (
        CandidateLift {
            track_b: TrackBSocial {
                social_tone,
                summary_notes: summary_notes.to_owned(),
            },
            track_a: TrackAOutput {
                dialogue_act,
                modality,
                polarity,
                should_mutate_belief,
                claims,
            },
        },
        TokenMarginSignal::from_decision_probs(sig.0, sig.1, sig.2, sig.3)
            .with_sequence_diagnostics(sig.4, sig.5),
    )
}

fn extract_payload_json(user_prompt: &str) -> Result<Value, PerceiveError> {
    let start = user_prompt.find('{').ok_or_else(|| {
        PerceiveError::ModelFailure("user prompt missing JSON envelope payload".to_owned())
    })?;
    serde_json::from_str::<Value>(&user_prompt[start..]).map_err(|err| {
        PerceiveError::ModelFailure(format!("invalid JSON envelope payload in prompt: {err}"))
    })
}

/// Formats the deterministic prompt payload serialized inside [`LiftRequest::user_prompt`].
pub fn format_user_prompt(
    envelope: &crate::envelope::PerceptionEnvelope,
    open_proposals: &[OpenProposal],
    anchors: &[ExtractedAnchor],
    bindings: &DeicticBindings,
) -> String {
    let payload = json!({
        "timestamp": envelope.timestamp.to_iso8601(),
        "channel": envelope.channel,
        "sender": {
            "id": envelope.sender.id.as_str(),
            "name": envelope.sender.display_name,
        },
        "recipient": envelope.recipient.as_ref().map(|r| json!({
            "id": r.id.as_str(),
            "name": r.display_name,
        })),
        "reply_to": envelope.reply_to.as_ref().map(|r| json!({
            "turn_id": r.turn_id.as_str(),
            "sender_name": r.sender_name,
            "text": r.text,
        })),
        "open_proposals": open_proposals.iter().map(|p| json!({
            "proposal_id": p.proposal_id.as_str(),
            "proposer": p.proposer,
            "text": p.text,
        })).collect::<Vec<_>>(),
        "recent_turns": envelope.recent_turns.iter().map(|t| json!({
            "turn_id": t.turn_id.as_str(),
            "sender_name": t.sender.display_name,
            "timestamp": t.timestamp.to_iso8601(),
            "text": t.text,
        })).collect::<Vec<_>>(),
        "deictic_bindings": bindings,
        "extracted_anchors": anchors.iter().map(|a| json!({
            "kind": a.kind,
            "text": a.text,
            "external_key": a.external_key,
        })).collect::<Vec<_>>(),
        "incoming_message": envelope.text,
    });
    let pretty = serde_json::to_string_pretty(&payload).unwrap_or_else(|_| "{}".to_owned());
    format!(
        "Analyze the incoming_message in this conversation envelope and return ONLY valid dual-track JSON.\n\n{pretty}"
    )
}
