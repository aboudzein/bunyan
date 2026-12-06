//! Strict Track A belief-mutation gate, unconditional Track B social signal
//! preservation, and typed 4-way downstream fan-out (`Ground`, `Focus`,
//! `Wake`, `Provenance`).
//!
//! Empirical `v0` testing revealed a critical failure mode in small `1.7B`
//! local models: even when the model sets `should_mutate_belief: false` on a
//! sarcastic remark or ambient `"sounds good"`, it often still populates
//! `claims[]` (`95%` false-belief poisoning if emitted unfiltered vs. `10%`
//! with strict gating, and `0%` once combined with margin escalation).
//!
//! [`evaluate_mutation_gate`] quarantines any leaked claims when the mutation
//! flag, speech act, epistemic modality, open-proposal prerequisite, social
//! tone, verbatim UTF-8 byte span, or pronoun resolution fails — while
//! [`build_social_signal`] and [`build_fan_out`] guarantee **zero silent
//! message drops** on Track B.

use std::collections::BTreeSet;
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::calibration::{CascadeAction, TokenMarginSignal};
use crate::envelope::{
    ClaimId, DeicticBindings, DeterministicKeyExtractor, EnvelopeId, ExternalKey, ExtractedAnchor,
    PerceptionEnvelope, ProposalId, ScopeId, SenderIdentity, Timestamp, is_unresolved_pronoun,
    resolve_deictic_bindings, resolve_pronoun_entity,
};
use crate::schema::{
    CandidateLift, ClaimPolarity, DialogueAct, EpistemicModality, SocialTone, TrackAClaim,
    WIRE_SCHEMA_VERSION,
};
use crate::span::{SpanMatchMode, SpanMismatch, SpanVerificationPolicy, VerifiedSpan, verify_span};

/// Reason a candidate Track A mutation or claim was quarantined before belief emission.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GateRejectionReason {
    /// Model explicitly set `should_mutate_belief = false`.
    MutationFlagFalse,
    /// Classified [`DialogueAct`] does not permit belief mutation (e.g. `Joke`, `Backchannel`, `Speculate`).
    NonMutatingDialogueAct {
        /// Speech act emitted by the model.
        act: DialogueAct,
    },
    /// Classified [`EpistemicModality`] is non-assertive (`Hypothetical`, `Uncertain`, `NonLiteral`, `Opinion`, `Question`).
    NonMutatingModality {
        /// Epistemic modality emitted by the model.
        modality: EpistemicModality,
    },
    /// `DialogueAct::Confirm` emitted when `open_proposals` was empty.
    NoOpenProposalToConfirm,
    /// Track B detected non-literal humor, sarcasm, or playful banter.
    NonLiteralSocialTone {
        /// Social tone emitted on Track B.
        tone: SocialTone,
    },
    /// Claim `evidence_quote` failed verbatim UTF-8 / normalized-Arabic span verification.
    UnverifiedEvidenceSpan {
        /// Span verification mismatch details.
        mismatch: SpanMismatch,
    },
    /// Claim `entity` remained an unresolved pronoun (`"it"`, `"he"`, `"إياه"`).
    UnresolvedPronounEntity {
        /// Unresolved surface entity string.
        entity: String,
    },
    /// Optional neural NLI verifier rejected entailment below `min_entailment_score`.
    EntailmentRejected {
        /// Entailment probability returned by `EntailmentVerifier`.
        score: f64,
    },
    /// 3-way confidence cascade chose `Escalate` or `Abstain` instead of `AcceptLocal`.
    CascadeNotAccepted,
}

impl fmt::Display for GateRejectionReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MutationFlagFalse => f.write_str("should_mutate_belief is false"),
            Self::NonMutatingDialogueAct { act } => {
                write!(f, "non-mutating dialogue_act '{act}'")
            }
            Self::NonMutatingModality { modality } => {
                write!(f, "non-mutating modality '{modality}'")
            }
            Self::NoOpenProposalToConfirm => {
                f.write_str("Confirm emitted with zero active open_proposals")
            }
            Self::NonLiteralSocialTone { tone } => {
                write!(f, "non-literal Track B social_tone '{tone}'")
            }
            Self::UnverifiedEvidenceSpan { mismatch } => write!(f, "{mismatch}"),
            Self::UnresolvedPronounEntity { entity } => {
                write!(f, "unresolved pronoun entity '{entity}'")
            }
            Self::EntailmentRejected { score } => {
                write!(f, "NLI entailment score {score:.3} below threshold")
            }
            Self::CascadeNotAccepted => {
                f.write_str("confidence cascade did not accept local mutation")
            }
        }
    }
}

/// Verified, span-anchored, deictically resolved claim cleared by the mutation gate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerifiedClaim {
    /// Deterministic claim identifier within the perception decision.
    pub claim_id: ClaimId,
    /// Canonical or deictically bound entity name (guaranteed non-pronoun).
    pub entity: String,
    /// `true` when `entity` was deterministically resolved from `"I"`/`"you"`/`"أنا"`/`"أنت"`.
    pub resolved_from_deixis: bool,
    /// Normalized predicate/attribute key.
    pub attribute: String,
    /// Claimed object value.
    pub value: String,
    /// Claim polarity (`Assert` or `Retract`).
    pub polarity: ClaimPolarity,
    /// Optional temporal phrase forwarded to `bunyan-ground`.
    #[serde(default)]
    pub temporal_expr: Option<String>,
    /// Verbatim source span anchoring this claim in the envelope.
    pub verified_span: VerifiedSpan,
    /// Optional neural entailment score when `EntailmentVerifier` ran.
    #[serde(default)]
    pub entailment_score: Option<f64>,
}

/// Candidate claim withheld from Track A state mutation along with its audit reason.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuarantinedClaim {
    /// Original unaccepted candidate claim produced by the model.
    pub raw_claim: TrackAClaim,
    /// Primary policy reason blocking emission.
    pub reason: GateRejectionReason,
}

/// Outcome of the Track A mutation gate over one [`CandidateLift`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "verdict", rename_all = "snake_case")]
pub enum MutationGateVerdict {
    /// All epistemic checks passed and every candidate claim verified cleanly.
    MutateAllowed,
    /// Mutation suppressed entirely (every leaked claim quarantined).
    Suppressed {
        /// Ordered top-level reasons for suppressing belief mutation.
        reasons: Vec<GateRejectionReason>,
    },
    /// Mutation allowed overall, with some malformed/unverified claims quarantined individually.
    PartiallyFiltered {
        /// Number of verified claims cleared for downstream handoff.
        accepted_count: usize,
        /// Number of candidate claims quarantined.
        quarantined_count: usize,
    },
}

/// Policy knobs controlling strict Track A gating.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MutationGatePolicy {
    /// Suppress `DialogueAct::Confirm` mutations unless `envelope.open_proposals` is non-empty.
    pub require_open_proposal_for_confirm: bool,
    /// Suppress mutations when Track B flags `sarcastic`, `playful`, or `joking`.
    pub block_sarcastic_or_joking_tone: bool,
    /// Minimum entailment probability when an `EntailmentVerifier` is attached (`default = 0.50`).
    pub min_entailment_score: f64,
    /// Automatically resolve bare `"I"`, `"me"`, `"you"`, `"أنا"`, `"أنت"` via [`DeicticBindings`].
    pub auto_resolve_first_second_person: bool,
}

impl Default for MutationGatePolicy {
    fn default() -> Self {
        Self {
            require_open_proposal_for_confirm: true,
            block_sarcastic_or_joking_tone: true,
            min_entailment_score: 0.50,
            auto_resolve_first_second_person: true,
        }
    }
}

/// Detailed gate audit output pairing cleared [`VerifiedClaim`]s and [`QuarantinedClaim`]s.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MutationGateReport {
    /// Overall mutation gate verdict.
    pub verdict: MutationGateVerdict,
    /// Claims passing every gate, deixis, and UTF-8 span check.
    pub accepted_claims: Vec<VerifiedClaim>,
    /// Leaked or ungrounded claims blocked from state mutation.
    pub quarantined_claims: Vec<QuarantinedClaim>,
}

/// Always-preserved **Track B** social and episodic record (never dropped silently).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SocialSignal {
    /// Originating envelope identifier.
    pub envelope_id: EnvelopeId,
    /// Multi-tenant scope.
    pub scope: ScopeId,
    /// Message sender metadata.
    pub sender: SenderIdentity,
    /// Message observation UTC timestamp.
    pub timestamp: Timestamp,
    /// Perceived social/emotional tone (`neutral` fallback if schema parsing failed).
    pub social_tone: SocialTone,
    /// Preserved social/context summary note.
    pub summary_notes: String,
    /// Invariant flag confirming raw message prose was never dropped (`always true`).
    pub raw_text_preserved: bool,
    /// UTF-8 byte length of the raw incoming message.
    pub raw_text_len: usize,
    /// Additive deterministic anchors extracted from the incoming message.
    pub extracted_anchors: Vec<ExtractedAnchor>,
    /// Deterministic pronoun & relative-date bindings from the envelope.
    pub deictic_bindings: DeicticBindings,
}

/// Surface mention packet shaped cleanly for `bunyan-ground`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroundMentionPacket {
    /// Mention identifier unique within `scope`.
    pub mention_id: String,
    /// Multi-tenant scope.
    pub scope: ScopeId,
    /// Surface string observed in the envelope.
    pub surface: String,
    /// Deterministic [`ExternalKey`]s attached to this mention.
    pub external_keys: Vec<ExternalKey>,
    /// UTC timestamp when observed.
    pub observed_at: Timestamp,
    /// Provenance source reference (`envelope:<id>`).
    pub source_ref: String,
}

/// Verified raw claim packet shaped cleanly for `bunyan-ground`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroundRawClaimPacket {
    /// Verified claim identifier.
    pub claim_id: ClaimId,
    /// Multi-tenant scope.
    pub scope: ScopeId,
    /// Mention identifier linking to [`GroundMentionPacket`].
    pub subject_mention_id: String,
    /// Resolved entity name.
    pub entity: String,
    /// Uncanonicalized predicate string passed to `bunyan-ground` EDC Stage 1–3.
    pub raw_predicate: String,
    /// Normalized object value.
    pub value: String,
    /// Lowercase polarity token (`"assert"` or `"retract"`).
    pub polarity: String,
    /// Optional relative or explicit temporal phrase for UTC anchoring.
    #[serde(default)]
    pub temporal_expr: Option<String>,
    /// Calibrated confidence in `(0, 1]`.
    pub confidence: f64,
    /// Observation UTC timestamp.
    pub observed_at: Timestamp,
    /// Verified verbatim quote string.
    pub evidence_quote: String,
    /// Exact UTF-8 `(start_byte, end_byte)` offsets in the matched envelope field.
    pub evidence_span: (usize, usize),
    /// Match mode (`exact_utf8` or `normalized_arabic`).
    pub span_mode: SpanMatchMode,
}

/// Downstream handoff payload targeted at `bunyan-ground` (`Stage 0` + `EDC`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroundHandoff {
    /// Deterministic and verified entity mentions.
    pub mentions: Vec<GroundMentionPacket>,
    /// Accepted, span-verified raw claims (empty whenever gated, escalated, or abstained).
    pub raw_claims: Vec<GroundRawClaimPacket>,
}

/// Downstream attention & frame-routing cue targeted at `bunyan-focus`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FocusHandoff {
    /// Multi-tenant scope.
    pub scope: ScopeId,
    /// Envelope identifier.
    pub envelope_id: EnvelopeId,
    /// Perceived speech act (if parsed cleanly).
    pub dialogue_act: Option<DialogueAct>,
    /// Topic keywords and extracted anchor tokens.
    pub topic_cues: Vec<String>,
    /// Active proposal identifiers referenced in the envelope.
    pub proposal_refs: Vec<ProposalId>,
    /// `true` when the message looks like a confirmation, commitment, cancellation, or rejection.
    pub step_completion_cue: bool,
    /// `true` when urgent tone or cancellation signals a possible stack interruption.
    pub interruption_cue: bool,
}

/// Coarse salience category hint matching `bunyan-wake::SignalCategory`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WakeCategoryHint {
    /// Ambient chatter or low-value noise.
    Noise,
    /// Context note worth preserving without immediate wakeup.
    Fyi,
    /// Normal multi-party coordination or proposal.
    Coordination,
    /// Concrete commitment, cancellation, or escalation requiring action.
    ActionRequired,
    /// Urgent tone combined with actionable update or critical error.
    Critical,
}

/// Downstream salience & escalation cue targeted at `bunyan-wake`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WakeHandoff {
    /// Multi-tenant scope.
    pub scope: ScopeId,
    /// Envelope identifier.
    pub envelope_id: EnvelopeId,
    /// Origin transport channel.
    pub channel: String,
    /// Normalized urgency score in `[0.0, 1.0]`.
    pub urgency_score: f64,
    /// Epistemic surprise / prediction-error proxy in `[0.0, 1.0]`.
    pub surprise_score: f64,
    /// `true` when confidence cascade decided `Escalate`.
    pub requires_escalation: bool,
    /// Suggested salience bucket for `bunyan-wake`.
    pub suggested_category: WakeCategoryHint,
}

/// Audit & citation lineage packet targeted at `bunyan-provenance`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProvenanceHandoff {
    /// Envelope identifier.
    pub envelope_id: EnvelopeId,
    /// Multi-tenant scope.
    pub scope: ScopeId,
    /// Model identifier that ran perception (`"stub"` or `"LiquidAI/LFM3-1.7B-GGUF"`).
    pub model_id: String,
    /// Model version/quantization tag.
    pub model_version: String,
    /// Wire schema version (`WIRE_SCHEMA_VERSION`).
    pub schema_version: u32,
    /// Whether GBNF grammar constrained decoding was active.
    pub gbnf_constrained: bool,
    /// Calibrated confidence score in `(0, 1)`.
    pub calibrated_confidence: f64,
    /// Semantic `mutation_gate_margin` from decision tokens.
    pub decision_margin: f64,
    /// Verified UTF-8 source spans backing accepted claims.
    pub verified_spans: Vec<VerifiedSpan>,
    /// Number of candidate claims quarantined by the strict mutation gate.
    pub quarantined_count: usize,
    /// Deterministic 64-bit FNV-1a hex digest of `envelope.text`.
    pub raw_text_fnv64_hex: String,
}

/// Complete typed 4-way fan-out emitted by `bunyan-perceive`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FanOutPackets {
    /// Mentions + verified raw claims for `bunyan-ground`.
    pub ground: GroundHandoff,
    /// Discourse act + proposal + interruption cues for `bunyan-focus`.
    pub focus: FocusHandoff,
    /// Urgency + surprise + escalation hint for `bunyan-wake`.
    pub wake: WakeHandoff,
    /// Exact verbatim spans + model telemetry for `bunyan-provenance`.
    pub provenance: ProvenanceHandoff,
}

/// Constructs an unconditional Track B [`SocialSignal`] preserving raw text and anchors.
pub fn build_social_signal(
    envelope: &PerceptionEnvelope,
    social_tone: SocialTone,
    summary_notes: impl Into<String>,
) -> SocialSignal {
    let anchors = DeterministicKeyExtractor::extract(&envelope.text);
    let bindings = resolve_deictic_bindings(envelope);
    SocialSignal {
        envelope_id: envelope.id.clone(),
        scope: envelope.scope.clone(),
        sender: envelope.sender.clone(),
        timestamp: envelope.timestamp,
        social_tone,
        summary_notes: summary_notes.into(),
        raw_text_preserved: true,
        raw_text_len: envelope.text.len(),
        extracted_anchors: anchors,
        deictic_bindings: bindings,
    }
}

/// Evaluates the strict Track A mutation gate over `lift`, enforcing:
/// - `should_mutate_belief == true`
/// - Mutating [`DialogueAct`] and [`EpistemicModality`]
/// - Non-empty `open_proposals` for `DialogueAct::Confirm` (when configured)
/// - Non-literal tone suppression (`sarcastic`, `playful`, `joking`)
/// - Deterministic deictic pronoun resolution and unresolved-pronoun blocking
/// - Verbatim UTF-8 byte-span verification (plus optional NLI entailment scores)
pub fn evaluate_mutation_gate(
    envelope: &PerceptionEnvelope,
    lift: &CandidateLift,
    bindings: &DeicticBindings,
    span_policy: &SpanVerificationPolicy,
    gate_policy: &MutationGatePolicy,
    entailment_scores: Option<&[Option<f64>]>,
) -> MutationGateReport {
    let top_reasons = collect_top_gate_rejections(envelope, lift, gate_policy);
    if let Some(primary_reason) = top_reasons.first().cloned() {
        let quarantined_claims = lift
            .track_a
            .claims
            .iter()
            .cloned()
            .map(|raw_claim| QuarantinedClaim {
                raw_claim,
                reason: primary_reason.clone(),
            })
            .collect();
        return MutationGateReport {
            verdict: MutationGateVerdict::Suppressed {
                reasons: top_reasons,
            },
            accepted_claims: Vec::new(),
            quarantined_claims,
        };
    }

    let mut accepted_claims = Vec::new();
    let mut quarantined_claims = Vec::new();

    for (idx, claim) in lift.track_a.claims.iter().enumerate() {
        let ent = entailment_scores
            .and_then(|scores| scores.get(idx))
            .copied()
            .flatten();
        match verify_single_claim(
            idx,
            claim,
            envelope,
            bindings,
            span_policy,
            gate_policy,
            ent,
        ) {
            Ok(verified) => accepted_claims.push(verified),
            Err(quarantined) => quarantined_claims.push(*quarantined),
        }
    }

    let verdict = if quarantined_claims.is_empty() {
        MutationGateVerdict::MutateAllowed
    } else {
        MutationGateVerdict::PartiallyFiltered {
            accepted_count: accepted_claims.len(),
            quarantined_count: quarantined_claims.len(),
        }
    };

    MutationGateReport {
        verdict,
        accepted_claims,
        quarantined_claims,
    }
}

fn collect_top_gate_rejections(
    envelope: &PerceptionEnvelope,
    lift: &CandidateLift,
    gate_policy: &MutationGatePolicy,
) -> Vec<GateRejectionReason> {
    let mut top_reasons = Vec::new();
    let act = lift.track_a.dialogue_act;
    let modality = lift.track_a.modality;
    let tone = lift.track_b.social_tone;

    if !lift.track_a.should_mutate_belief {
        top_reasons.push(GateRejectionReason::MutationFlagFalse);
    }
    if !act.permits_mutation() {
        top_reasons.push(GateRejectionReason::NonMutatingDialogueAct { act });
    }
    if !modality.permits_mutation(act) {
        top_reasons.push(GateRejectionReason::NonMutatingModality { modality });
    }
    if gate_policy.require_open_proposal_for_confirm
        && act == DialogueAct::Confirm
        && envelope.open_proposals.is_empty()
    {
        top_reasons.push(GateRejectionReason::NoOpenProposalToConfirm);
    }
    if gate_policy.block_sarcastic_or_joking_tone && tone.is_non_literal_cue() {
        top_reasons.push(GateRejectionReason::NonLiteralSocialTone { tone });
    }
    top_reasons
}

fn verify_single_claim(
    idx: usize,
    claim: &TrackAClaim,
    envelope: &PerceptionEnvelope,
    bindings: &DeicticBindings,
    span_policy: &SpanVerificationPolicy,
    gate_policy: &MutationGatePolicy,
    entailment_score: Option<f64>,
) -> Result<VerifiedClaim, Box<QuarantinedClaim>> {
    let verified_span =
        verify_span(&claim.evidence_quote, envelope, span_policy).map_err(|mismatch| {
            Box::new(QuarantinedClaim {
                raw_claim: claim.clone(),
                reason: GateRejectionReason::UnverifiedEvidenceSpan { mismatch },
            })
        })?;

    let mut entity = claim.entity.trim().to_owned();
    let mut resolved_from_deixis = false;
    if entity.is_empty() || is_unresolved_pronoun(&entity) {
        if gate_policy.auto_resolve_first_second_person
            && let Some(resolved) = resolve_pronoun_entity(&entity, bindings)
        {
            entity = resolved;
            resolved_from_deixis = true;
        } else {
            return Err(Box::new(QuarantinedClaim {
                raw_claim: claim.clone(),
                reason: GateRejectionReason::UnresolvedPronounEntity {
                    entity: claim.entity.clone(),
                },
            }));
        }
    }

    if let Some(score) = entailment_score
        && score < gate_policy.min_entailment_score
    {
        return Err(Box::new(QuarantinedClaim {
            raw_claim: claim.clone(),
            reason: GateRejectionReason::EntailmentRejected { score },
        }));
    }

    Ok(VerifiedClaim {
        claim_id: ClaimId::new(format!("{}:c{}", envelope.id, idx + 1)),
        entity,
        resolved_from_deixis,
        attribute: claim.attribute.trim().to_owned(),
        value: claim.value.trim().to_owned(),
        polarity: claim.polarity,
        temporal_expr: claim.temporal_expr.clone(),
        verified_span,
        entailment_score,
    })
}

/// Provenance context attached to [`build_fan_out`].
#[derive(Debug, Clone, PartialEq)]
pub struct FanOutContext<'a> {
    /// Model identifier.
    pub model_id: &'a str,
    /// Model version/quantization string.
    pub model_version: &'a str,
    /// Whether GBNF constrained decoding was enabled.
    pub gbnf_constrained: bool,
    /// Calibrated local confidence in `(0, 1)`.
    pub calibrated_confidence: f64,
    /// Decision-token `TokenMarginSignal`.
    pub margin_signal: &'a TokenMarginSignal,
}

/// Builds typed 4-way downstream handoffs (`Ground`, `Focus`, `Wake`, `Provenance`).
///
/// Guarantees that `ground.raw_claims` is non-empty **only** when
/// `cascade_action` is [`CascadeAction::AcceptLocal`] and `gate_report` cleared
/// verified claims.
pub fn build_fan_out(
    envelope: &PerceptionEnvelope,
    social_signal: &SocialSignal,
    dialogue_act: Option<DialogueAct>,
    gate_report: &MutationGateReport,
    cascade_action: &CascadeAction,
    ctx: &FanOutContext<'_>,
) -> FanOutPackets {
    let allow_emit_claims = matches!(cascade_action, CascadeAction::AcceptLocal);
    let (ground, verified_spans) = build_ground_handoff(
        envelope,
        social_signal,
        gate_report,
        allow_emit_claims,
        ctx.calibrated_confidence,
    );
    let focus = build_focus_handoff(envelope, social_signal, dialogue_act);
    let wake = build_wake_handoff(
        envelope,
        social_signal,
        dialogue_act,
        gate_report,
        &ground.raw_claims,
        cascade_action,
    );

    let extra_held = usize::from(!allow_emit_claims) * gate_report.accepted_claims.len();
    let quarantined_count = gate_report.quarantined_claims.len() + extra_held;

    FanOutPackets {
        ground,
        focus,
        wake,
        provenance: ProvenanceHandoff {
            envelope_id: envelope.id.clone(),
            scope: envelope.scope.clone(),
            model_id: ctx.model_id.to_owned(),
            model_version: ctx.model_version.to_owned(),
            schema_version: WIRE_SCHEMA_VERSION,
            gbnf_constrained: ctx.gbnf_constrained,
            calibrated_confidence: ctx.calibrated_confidence,
            decision_margin: ctx.margin_signal.mutation_gate_margin,
            verified_spans,
            quarantined_count,
            raw_text_fnv64_hex: fnv1a_64_hex(envelope.text.as_bytes()),
        },
    }
}

fn build_ground_handoff(
    envelope: &PerceptionEnvelope,
    social_signal: &SocialSignal,
    gate_report: &MutationGateReport,
    allow_emit_claims: bool,
    calibrated_confidence: f64,
) -> (GroundHandoff, Vec<VerifiedSpan>) {
    let source_ref = format!("envelope:{}", envelope.id);
    let mut mentions = Vec::new();
    let mut seen_surfaces: BTreeSet<String> = BTreeSet::new();

    let mut sender_keys = envelope.sender.external_keys.clone();
    if sender_keys.is_empty() {
        sender_keys.push(envelope.sender.canonical_key());
    }
    let sender_mention_id = format!("{}:m:sender", envelope.id);
    seen_surfaces.insert(envelope.sender.display_name.to_lowercase());
    mentions.push(GroundMentionPacket {
        mention_id: sender_mention_id.clone(),
        scope: envelope.scope.clone(),
        surface: envelope.sender.display_name.clone(),
        external_keys: sender_keys,
        observed_at: envelope.timestamp,
        source_ref: source_ref.clone(),
    });

    for (idx, anchor) in social_signal.extracted_anchors.iter().enumerate() {
        if seen_surfaces.insert(anchor.text.to_lowercase()) {
            mentions.push(GroundMentionPacket {
                mention_id: format!("{}:m:anchor:{}", envelope.id, idx + 1),
                scope: envelope.scope.clone(),
                surface: anchor.text.clone(),
                external_keys: vec![anchor.external_key.clone()],
                observed_at: envelope.timestamp,
                source_ref: source_ref.clone(),
            });
        }
    }

    let mut raw_claims = Vec::new();
    let mut verified_spans = Vec::new();
    if allow_emit_claims {
        for (idx, claim) in gate_report.accepted_claims.iter().enumerate() {
            let subject_mention_id = if claim
                .entity
                .eq_ignore_ascii_case(&envelope.sender.display_name)
            {
                sender_mention_id.clone()
            } else {
                let mid = format!("{}:m:claim:{}", envelope.id, idx + 1);
                if seen_surfaces.insert(claim.entity.to_lowercase()) {
                    mentions.push(GroundMentionPacket {
                        mention_id: mid.clone(),
                        scope: envelope.scope.clone(),
                        surface: claim.entity.clone(),
                        external_keys: Vec::new(),
                        observed_at: envelope.timestamp,
                        source_ref: source_ref.clone(),
                    });
                }
                mid
            };

            verified_spans.push(claim.verified_span.clone());
            raw_claims.push(GroundRawClaimPacket {
                claim_id: claim.claim_id.clone(),
                scope: envelope.scope.clone(),
                subject_mention_id,
                entity: claim.entity.clone(),
                raw_predicate: claim.attribute.clone(),
                value: claim.value.clone(),
                polarity: claim.polarity.as_ground_str().to_owned(),
                temporal_expr: claim.temporal_expr.clone(),
                confidence: calibrated_confidence,
                observed_at: envelope.timestamp,
                evidence_quote: claim.verified_span.matched_text.clone(),
                evidence_span: (claim.verified_span.start_byte, claim.verified_span.end_byte),
                span_mode: claim.verified_span.mode,
            });
        }
    }

    (
        GroundHandoff {
            mentions,
            raw_claims,
        },
        verified_spans,
    )
}

fn build_focus_handoff(
    envelope: &PerceptionEnvelope,
    social_signal: &SocialSignal,
    dialogue_act: Option<DialogueAct>,
) -> FocusHandoff {
    let topic_cues: Vec<String> = social_signal
        .extracted_anchors
        .iter()
        .map(|a| a.text.clone())
        .collect();
    let proposal_refs: Vec<ProposalId> = envelope
        .open_proposals
        .iter()
        .map(|p| p.proposal_id.clone())
        .collect();
    let step_completion_cue = matches!(
        dialogue_act,
        Some(
            DialogueAct::Confirm | DialogueAct::Commit | DialogueAct::Cancel | DialogueAct::Reject
        )
    );
    let interruption_cue = matches!(social_signal.social_tone, SocialTone::Urgent)
        || matches!(
            dialogue_act,
            Some(DialogueAct::Cancel | DialogueAct::Retract)
        );
    FocusHandoff {
        scope: envelope.scope.clone(),
        envelope_id: envelope.id.clone(),
        dialogue_act,
        topic_cues,
        proposal_refs,
        step_completion_cue,
        interruption_cue,
    }
}

fn build_wake_handoff(
    envelope: &PerceptionEnvelope,
    social_signal: &SocialSignal,
    dialogue_act: Option<DialogueAct>,
    gate_report: &MutationGateReport,
    raw_claims: &[GroundRawClaimPacket],
    cascade_action: &CascadeAction,
) -> WakeHandoff {
    let requires_escalation = matches!(cascade_action, CascadeAction::Escalate { .. });
    let has_retraction = raw_claims.iter().any(|c| c.polarity == "retract")
        || matches!(
            dialogue_act,
            Some(DialogueAct::Cancel | DialogueAct::Retract | DialogueAct::Reject)
        );

    let suggested_category = if matches!(social_signal.social_tone, SocialTone::Urgent)
        && (!raw_claims.is_empty() || requires_escalation)
    {
        WakeCategoryHint::Critical
    } else if requires_escalation
        || has_retraction
        || matches!(dialogue_act, Some(DialogueAct::Commit))
    {
        WakeCategoryHint::ActionRequired
    } else if !raw_claims.is_empty() || !envelope.open_proposals.is_empty() {
        WakeCategoryHint::Coordination
    } else if matches!(
        dialogue_act,
        Some(DialogueAct::Backchannel | DialogueAct::Joke)
    ) {
        WakeCategoryHint::Noise
    } else {
        WakeCategoryHint::Fyi
    };

    let urgency_score = match suggested_category {
        WakeCategoryHint::Critical => 0.95,
        WakeCategoryHint::ActionRequired => 0.78,
        WakeCategoryHint::Coordination => 0.55,
        WakeCategoryHint::Fyi => 0.25,
        WakeCategoryHint::Noise => 0.05,
    };

    let surprise_score = if requires_escalation {
        0.85
    } else if has_retraction {
        0.80
    } else if !gate_report.quarantined_claims.is_empty() {
        0.55
    } else if !raw_claims.is_empty() {
        0.40
    } else {
        0.10
    };

    WakeHandoff {
        scope: envelope.scope.clone(),
        envelope_id: envelope.id.clone(),
        channel: envelope.channel.clone(),
        urgency_score,
        surprise_score,
        requires_escalation,
        suggested_category,
    }
}

/// Deterministic 64-bit FNV-1a hex digest used for raw message provenance pinning.
pub fn fnv1a_64_hex(bytes: &[u8]) -> String {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    format!("{hash:016x}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{Polarity, TrackAOutput, TrackBSocial};

    fn base_envelope(text: &str) -> PerceptionEnvelope {
        PerceptionEnvelope::new(
            "env-sarc",
            "workspace",
            "group_chat",
            SenderIdentity::new("u-omar", "Omar"),
            Timestamp::from_ymd_hms(2026, 12, 6, 12, 0, 0),
            text,
        )
    }

    #[test]
    fn sarcastic_leaked_claims_are_quarantined_while_track_b_remains_preserved() {
        let env = base_envelope("Oh sure, freight is 3 weeks late so let's buy a private jet");
        let lift = CandidateLift {
            track_b: TrackBSocial {
                social_tone: SocialTone::Sarcastic,
                summary_notes: "Dry sarcasm about delayed freight.".to_owned(),
            },
            track_a: TrackAOutput {
                dialogue_act: DialogueAct::Joke,
                modality: EpistemicModality::NonLiteral,
                polarity: Polarity::Neutral,
                should_mutate_belief: false,
                // Small 1.7B models frequently leak a claim even when setting should_mutate_belief=false!
                claims: vec![TrackAClaim {
                    entity: "freight".into(),
                    attribute: "transport_mode".into(),
                    value: "private jet".into(),
                    polarity: ClaimPolarity::Assert,
                    evidence_quote: "buy a private jet".into(),
                    temporal_expr: None,
                }],
            },
        };

        let bindings = resolve_deictic_bindings(&env);
        let report = evaluate_mutation_gate(
            &env,
            &lift,
            &bindings,
            &SpanVerificationPolicy::default(),
            &MutationGatePolicy::default(),
            None,
        );

        assert!(matches!(
            report.verdict,
            MutationGateVerdict::Suppressed { .. }
        ));
        assert_eq!(report.accepted_claims.len(), 0);
        assert_eq!(report.quarantined_claims.len(), 1);

        let social =
            build_social_signal(&env, lift.track_b.social_tone, lift.track_b.summary_notes);
        assert!(social.raw_text_preserved);
        assert_eq!(social.social_tone, SocialTone::Sarcastic);
    }

    #[test]
    fn confirm_without_open_proposal_cannot_mutate_belief() {
        let env = base_envelope("sounds good");
        let lift = CandidateLift {
            track_b: TrackBSocial {
                social_tone: SocialTone::Warm,
                summary_notes: "Friendly ambient acknowledgment.".into(),
            },
            track_a: TrackAOutput {
                dialogue_act: DialogueAct::Confirm,
                modality: EpistemicModality::Fact,
                polarity: crate::schema::Polarity::Assert,
                should_mutate_belief: true,
                claims: vec![TrackAClaim {
                    entity: "meeting".into(),
                    attribute: "status".into(),
                    value: "confirmed".into(),
                    polarity: ClaimPolarity::Assert,
                    evidence_quote: "sounds good".into(),
                    temporal_expr: None,
                }],
            },
        };

        let bindings = resolve_deictic_bindings(&env);
        let report = evaluate_mutation_gate(
            &env,
            &lift,
            &bindings,
            &SpanVerificationPolicy::default(),
            &MutationGatePolicy::default(),
            None,
        );
        assert!(matches!(
            report.verdict,
            MutationGateVerdict::Suppressed { ref reasons }
            if reasons.contains(&GateRejectionReason::NoOpenProposalToConfirm)
        ));
        assert_eq!(report.accepted_claims.len(), 0);
    }
}
