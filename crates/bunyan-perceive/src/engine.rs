//! Sans-I/O [`PerceptionEngine`] coordinator implementing `prepare` and
//! `verify_and_finalize`.
//!
//! Keep I/O completely outside `bunyan-perceive`:
//! 1. Call [`PerceptionEngine::prepare`] to bind pronouns, extract additive
//!    anchors, and emit a deterministic prompt + JSON Schema + GBNF grammar.
//! 2. Execute your local GGUF server (e.g. `llama-server`) or frontier fallback
//!    in your host runtime.
//! 3. Pass the raw JSON string and optional token logprob signals back to
//!    [`PerceptionEngine::verify_and_finalize`] to validate schema, ground
//!    verbatim UTF-8 spans, enforce the strict Track A mutation gate, evaluate
//!    the 3-way Bayes/conformal cascade, and emit typed 4-way fan-out packets.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::calibration::{
    CascadeAction, CascadeConfig, ConfidenceFeature, ConformalThresholds, PlattCalibrator,
    SequenceSaturationReport, TokenMarginSignal, decide_cascade, diagnose_sequence_saturation,
    extract_token_margin_signal,
};
use crate::envelope::{
    DecisionId, DeterministicKeyExtractor, EnvelopeId, OpenProposal, PerceiveError,
    PerceptionEnvelope, ScopeId, Timestamp, resolve_deictic_bindings,
};
use crate::gate::{
    FanOutContext, FanOutPackets, GateRejectionReason, MutationGatePolicy, MutationGateReport,
    MutationGateVerdict, SocialSignal, build_fan_out, build_social_signal, evaluate_mutation_gate,
};
use crate::ports::{
    EntailmentVerifier, LiftRequest, ModelMeta, PerceptionModel, PerceptionSnapshot,
    RawModelOutput, format_user_prompt,
};
use crate::schema::{
    CandidateLift, SocialTone, WIRE_SCHEMA_VERSION, export_gbnf_grammar, export_json_schema,
    parse_candidate_lift,
};
use crate::span::SpanVerificationPolicy;

/// Canonical zero-shot bilingual system prompt included in every [`LiftRequest`].
pub const PERCEPTION_SYSTEM_PROMPT: &str = "\
You are a bilingual (English, Modern Standard Arabic, Levantine Arabic, and Arabic-English code-switched) conversational perception gate.\n\
Output ONLY a single valid JSON object with track_b FIRST (social nuance) followed by track_a (epistemic gating & verbatim claims).\n\
Rules:\n\
1. Emit dialogue_act='Confirm' and should_mutate_belief=true ONLY when confirming an active item in open_proposals.\n\
2. When open_proposals is empty and the message is an ambient reaction ('sounds good', 'تمام'), emit dialogue_act='Backchannel', should_mutate_belief=false, claims=[].\n\
3. Capture sarcasm, jokes, and banter in track_b (social_tone + summary_notes), and set track_a.should_mutate_belief=false, claims=[] — NEVER promote jokes to beliefs.\n\
4. Copy every evidence_quote verbatim in original language/script from incoming_message or the confirmed open_proposal.\n\
5. Never emit unresolved pronouns ('I', 'it', 'he', 'إياه') as entity names.";

/// Tunable configuration governing calibration, cascade costs, span verification, and mutation gating.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PerceptionConfig {
    /// Wire schema version (`WIRE_SCHEMA_VERSION = 1`).
    pub schema_version: u32,
    /// Confidence signal extracted from decision tokens (`DecisionComposite` by default).
    pub confidence_feature: ConfidenceFeature,
    /// 3-way Bayes risk + split-conformal cascade parameters.
    pub cascade: CascadeConfig,
    /// Verbatim UTF-8 byte-span verification rules.
    pub span_policy: SpanVerificationPolicy,
    /// Strict Track A mutation gate rules.
    pub gate_policy: MutationGatePolicy,
    /// Target miscoverage level `alpha` for split-conformal calibration (`default = 0.10`).
    pub target_risk_alpha: f64,
    /// Online Platt SGD learning rate (`default = 0.15`).
    pub learning_rate: f64,
    /// Maximum decisions retained inside exported [`PerceptionSnapshot`] (`default = 512`).
    pub max_decisions_in_snapshot: usize,
}

impl Default for PerceptionConfig {
    fn default() -> Self {
        Self {
            schema_version: WIRE_SCHEMA_VERSION,
            confidence_feature: ConfidenceFeature::DecisionComposite,
            cascade: CascadeConfig::default(),
            span_policy: SpanVerificationPolicy::default(),
            gate_policy: MutationGatePolicy::default(),
            target_risk_alpha: 0.10,
            learning_rate: 0.15,
            max_decisions_in_snapshot: 512,
        }
    }
}

impl PerceptionConfig {
    /// Validates configuration invariants.
    ///
    /// # Errors
    /// Returns [`PerceiveError::InvalidConfig`] on invalid thresholds or costs.
    pub fn validate(&self) -> Result<(), PerceiveError> {
        self.cascade.costs.validate()?;
        if !self.target_risk_alpha.is_finite()
            || self.target_risk_alpha <= 0.0
            || self.target_risk_alpha >= 1.0
        {
            return Err(PerceiveError::InvalidConfig(
                "target_risk_alpha must lie strictly inside (0, 1)".to_owned(),
            ));
        }
        if !self.learning_rate.is_finite() || self.learning_rate <= 0.0 {
            return Err(PerceiveError::InvalidConfig(
                "learning_rate must be finite and positive".to_owned(),
            ));
        }
        if self.max_decisions_in_snapshot == 0 {
            return Err(PerceiveError::InvalidConfig(
                "max_decisions_in_snapshot must be at least 1".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Verified perception decision combining Track B preservation, strict Track A
/// gating, decision-token calibration, 3-way cascade action, and typed 4-way fan-out.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PerceptionDecision {
    /// Unique identifier for this decision receipt inside `scope`.
    pub decision_id: DecisionId,
    /// Originating [`PerceptionEnvelope::id`].
    pub envelope_id: EnvelopeId,
    /// Multi-tenant scope.
    pub scope: ScopeId,
    /// Message observation timestamp.
    pub timestamp: Timestamp,
    /// `true` when raw model output parsed strictly against the dual-track schema.
    pub schema_valid: bool,
    /// Present when `schema_valid` is `false`.
    #[serde(default)]
    pub parse_error: Option<String>,
    /// Verbatim raw model JSON (or malformed string) preserved for audit.
    pub raw_model_output: String,
    /// Parsed [`CandidateLift`] when `schema_valid` is `true`.
    #[serde(default)]
    pub candidate_lift: Option<CandidateLift>,
    /// Unconditional **Track B** social signal (never dropped).
    pub social_signal: SocialSignal,
    /// Decision-token probability and top-2 margin features.
    pub margin_signal: TokenMarginSignal,
    /// Diagnostic detecting GBNF syntax-token saturation vs decision certainty.
    pub saturation_report: SequenceSaturationReport,
    /// Raw decision-token score prior to Platt calibration.
    pub raw_confidence_score: f64,
    /// Calibrated probability in `(0, 1)`.
    pub calibrated_confidence: f64,
    /// 3-way cascade verdict (`AcceptLocal`, `Escalate`, or `Abstain`).
    pub cascade_action: CascadeAction,
    /// Strict mutation gate report pairing cleared and quarantined claims.
    pub gate_report: MutationGateReport,
    /// Typed 4-way downstream handoff (`Ground`, `Focus`, `Wake`, `Provenance`).
    pub fan_out: FanOutPackets,
    /// Optional observed inference latency in milliseconds.
    #[serde(default)]
    pub latency_ms: Option<f64>,
}

impl PerceptionDecision {
    /// Number of verified claims actually cleared into `fan_out.ground.raw_claims`.
    ///
    /// Always `0` unless both the mutation gate allowed claims AND `cascade_action`
    /// settled on [`CascadeAction::AcceptLocal`].
    pub fn mutated_belief_count(&self) -> usize {
        self.fan_out.ground.raw_claims.len()
    }
}

/// Pure zero-I/O Sans-I/O perception engine scoped to one tenant [`ScopeId`].
#[derive(Debug, Clone)]
pub struct PerceptionEngine {
    scope: ScopeId,
    config: PerceptionConfig,
    calibrator: PlattCalibrator,
    thresholds: ConformalThresholds,
    decisions: Vec<PerceptionDecision>,
    feedback_count: usize,
    last_updated_at: Option<Timestamp>,
}

impl PerceptionEngine {
    /// Creates a new [`PerceptionEngine`] with default verified `v0` parameters.
    pub fn new(scope: impl Into<ScopeId>) -> Self {
        Self {
            scope: scope.into(),
            config: PerceptionConfig::default(),
            calibrator: PlattCalibrator::default(),
            thresholds: ConformalThresholds::default(),
            decisions: Vec::new(),
            feedback_count: 0,
            last_updated_at: None,
        }
    }

    /// Creates a [`PerceptionEngine`] with validated custom [`PerceptionConfig`].
    ///
    /// # Errors
    /// Returns [`PerceiveError::InvalidConfig`] if `config` fails validation.
    pub fn with_config(
        scope: impl Into<ScopeId>,
        config: PerceptionConfig,
    ) -> Result<Self, PerceiveError> {
        config.validate()?;
        Ok(Self {
            scope: scope.into(),
            config,
            calibrator: PlattCalibrator::default(),
            thresholds: ConformalThresholds::default(),
            decisions: Vec::new(),
            feedback_count: 0,
            last_updated_at: None,
        })
    }

    /// Reconstructs a [`PerceptionEngine`] from a persisted [`PerceptionSnapshot`].
    ///
    /// # Errors
    /// Returns [`PerceiveError::InvalidConfig`] if snapshot config fails validation.
    pub fn from_snapshot(snapshot: PerceptionSnapshot) -> Result<Self, PerceiveError> {
        snapshot.config.validate()?;
        Ok(Self {
            scope: snapshot.scope,
            config: snapshot.config,
            calibrator: snapshot.calibrator,
            thresholds: snapshot.thresholds,
            decisions: snapshot.decisions,
            feedback_count: snapshot.feedback_count,
            last_updated_at: snapshot.last_updated_at,
        })
    }

    /// Exports a full serializable [`PerceptionSnapshot`] for persistence.
    pub fn export_snapshot(&self) -> PerceptionSnapshot {
        PerceptionSnapshot {
            schema_version: WIRE_SCHEMA_VERSION,
            scope: self.scope.clone(),
            config: self.config.clone(),
            calibrator: self.calibrator.clone(),
            thresholds: self.thresholds.clone(),
            decisions: self.decisions.clone(),
            feedback_count: self.feedback_count,
            last_updated_at: self.last_updated_at,
        }
    }

    /// Returns the engine's isolation [`ScopeId`].
    pub const fn scope(&self) -> &ScopeId {
        &self.scope
    }

    /// Borrows the active [`PerceptionConfig`].
    pub const fn config(&self) -> &PerceptionConfig {
        &self.config
    }

    /// Borrows the online [`PlattCalibrator`].
    pub const fn calibrator(&self) -> &PlattCalibrator {
        &self.calibrator
    }

    /// Borrows the active [`ConformalThresholds`].
    pub const fn thresholds(&self) -> &ConformalThresholds {
        &self.thresholds
    }

    /// Returns recorded [`PerceptionDecision`] history in chronological order.
    pub fn decisions(&self) -> &[PerceptionDecision] {
        &self.decisions
    }

    /// Number of labeled feedback updates applied via [`Self::record_outcome`].
    pub const fn feedback_count(&self) -> usize {
        self.feedback_count
    }

    /// **Sans-I/O Step 1 (`Prepare`):** Validates `envelope`, resolves deictic
    /// bindings, extracts additive deterministic anchors, merges active open
    /// proposals, and returns a self-contained [`LiftRequest`] carrying the exact
    /// JSON Schema and GBNF grammar.
    ///
    /// # Errors
    /// Returns [`PerceiveError::InvalidInput`] if `envelope` is malformed or
    /// belongs to another [`ScopeId`].
    pub fn prepare(
        &self,
        envelope: &PerceptionEnvelope,
        extra_open_proposals: &[OpenProposal],
    ) -> Result<LiftRequest, PerceiveError> {
        envelope.validate()?;
        if envelope.scope != self.scope {
            return Err(PerceiveError::InvalidInput(format!(
                "envelope scope '{}' does not match engine scope '{}'",
                envelope.scope, self.scope
            )));
        }

        let mut merged_proposals = envelope.open_proposals.clone();
        let mut seen_ids: BTreeSet<String> = merged_proposals
            .iter()
            .map(|p| p.proposal_id.as_str().to_owned())
            .collect();
        for extra in extra_open_proposals {
            if seen_ids.insert(extra.proposal_id.as_str().to_owned()) {
                merged_proposals.push(extra.clone());
            }
        }

        let bindings = resolve_deictic_bindings(envelope);
        let anchors = DeterministicKeyExtractor::extract(&envelope.text);
        let user_prompt = format_user_prompt(envelope, &merged_proposals, &anchors, &bindings);

        Ok(LiftRequest {
            envelope_id: envelope.id.clone(),
            scope: self.scope.clone(),
            system_prompt: PERCEPTION_SYSTEM_PROMPT.to_owned(),
            user_prompt,
            json_schema: export_json_schema(),
            gbnf_grammar: export_gbnf_grammar(),
            deictic_bindings: bindings,
            extracted_anchors: anchors,
            open_proposals: merged_proposals,
            schema_version: WIRE_SCHEMA_VERSION,
        })
    }

    /// **Sans-I/O Step 2 (`Verify & Finalize`):** Strictly validates
    /// `raw_model_output`, verifies verbatim UTF-8 byte spans, enforces the Track A
    /// mutation gate, calibrates confidence from `margin_signal`, applies the
    /// 3-way Bayes/conformal cascade, preserves Track B unconditionally, and
    /// emits typed 4-way fan-out packets.
    ///
    /// # Errors
    /// Returns [`PerceiveError::InvalidInput`] if `envelope` fails validation or
    /// belongs to a different [`ScopeId`].
    pub fn verify_and_finalize(
        &mut self,
        envelope: &PerceptionEnvelope,
        raw_model_output: &str,
        margin_signal: Option<TokenMarginSignal>,
    ) -> Result<PerceptionDecision, PerceiveError> {
        let output = RawModelOutput {
            raw_json: raw_model_output.to_owned(),
            tokens: Vec::new(),
            precomputed_signal: margin_signal,
            model_meta: ModelMeta::default(),
            latency_ms: None,
        };
        self.verify_and_finalize_with_output(envelope, &output, None)
    }

    /// Full verification path supporting raw token streams, model provenance
    /// metadata, and an optional [`EntailmentVerifier`] neural NLI check.
    ///
    /// # Errors
    /// Returns [`PerceiveError::InvalidInput`] on invalid or cross-scope
    /// envelopes, or [`PerceiveError::ModelFailure`] if `nli` errors.
    pub fn verify_and_finalize_with_output(
        &mut self,
        envelope: &PerceptionEnvelope,
        output: &RawModelOutput,
        nli: Option<&dyn EntailmentVerifier>,
    ) -> Result<PerceptionDecision, PerceiveError> {
        envelope.validate()?;
        if envelope.scope != self.scope {
            return Err(PerceiveError::InvalidInput(format!(
                "envelope scope '{}' does not match engine scope '{}'",
                envelope.scope, self.scope
            )));
        }

        let margin_signal = output
            .precomputed_signal
            .clone()
            .unwrap_or_else(|| extract_token_margin_signal(&output.raw_json, &output.tokens));
        let saturation_report = diagnose_sequence_saturation(&margin_signal);
        let raw_score = self.config.confidence_feature.extract_score(&margin_signal);
        let calibrated_confidence = self.calibrator.predict(raw_score);
        let decision_id =
            DecisionId::new(format!("dec:{}:{}", envelope.id, self.decisions.len() + 1));

        let decision = match parse_candidate_lift(&output.raw_json) {
            Err(parse_err) => self.finalize_parse_failure(
                envelope,
                output,
                decision_id,
                margin_signal,
                saturation_report,
                raw_score,
                &parse_err,
            ),
            Ok(lift) => self.finalize_valid_lift(
                envelope,
                output,
                decision_id,
                lift,
                margin_signal,
                saturation_report,
                raw_score,
                calibrated_confidence,
                nli,
            )?,
        };

        self.last_updated_at = Some(envelope.timestamp);
        self.decisions.push(decision.clone());
        if self.decisions.len() > self.config.max_decisions_in_snapshot {
            let drain_count = self.decisions.len() - self.config.max_decisions_in_snapshot;
            self.decisions.drain(0..drain_count);
        }

        Ok(decision)
    }

    #[expect(clippy::too_many_arguments)]
    fn finalize_parse_failure(
        &self,
        envelope: &PerceptionEnvelope,
        output: &RawModelOutput,
        decision_id: DecisionId,
        margin_signal: TokenMarginSignal,
        saturation_report: SequenceSaturationReport,
        raw_score: f64,
        parse_err: &PerceiveError,
    ) -> PerceptionDecision {
        let social_signal = build_social_signal(
            envelope,
            SocialTone::Neutral,
            format!("Schema validation failed ({parse_err}); raw message preserved safely."),
        );
        let gate_report = MutationGateReport {
            verdict: MutationGateVerdict::Suppressed {
                reasons: vec![GateRejectionReason::CascadeNotAccepted],
            },
            accepted_claims: Vec::new(),
            quarantined_claims: Vec::new(),
        };
        let cascade_action = CascadeAction::Escalate {
            reason: format!("strict schema parse error: {parse_err}"),
            calibrated_confidence: 0.0,
        };
        let ctx = FanOutContext {
            model_id: &output.model_meta.model_id,
            model_version: &output.model_meta.model_version,
            gbnf_constrained: output.model_meta.gbnf_constrained,
            calibrated_confidence: 0.0,
            margin_signal: &margin_signal,
        };
        let fan_out = build_fan_out(
            envelope,
            &social_signal,
            None,
            &gate_report,
            &cascade_action,
            &ctx,
        );

        PerceptionDecision {
            decision_id,
            envelope_id: envelope.id.clone(),
            scope: self.scope.clone(),
            timestamp: envelope.timestamp,
            schema_valid: false,
            parse_error: Some(parse_err.to_string()),
            raw_model_output: output.raw_json.clone(),
            candidate_lift: None,
            social_signal,
            margin_signal,
            saturation_report,
            raw_confidence_score: raw_score,
            calibrated_confidence: 0.0,
            cascade_action,
            gate_report,
            fan_out,
            latency_ms: output.latency_ms,
        }
    }

    #[expect(clippy::too_many_arguments)]
    fn finalize_valid_lift(
        &self,
        envelope: &PerceptionEnvelope,
        output: &RawModelOutput,
        decision_id: DecisionId,
        lift: CandidateLift,
        margin_signal: TokenMarginSignal,
        saturation_report: SequenceSaturationReport,
        raw_score: f64,
        calibrated_confidence: f64,
        nli: Option<&dyn EntailmentVerifier>,
    ) -> Result<PerceptionDecision, PerceiveError> {
        let social_signal = build_social_signal(
            envelope,
            lift.track_b.social_tone,
            lift.track_b.summary_notes.clone(),
        );

        let entailment_scores = if let Some(verifier) = nli {
            let premise = compose_premise_text(envelope);
            let mut scores = Vec::with_capacity(lift.track_a.claims.len());
            for claim in &lift.track_a.claims {
                let verdict = verifier.verify(&premise, claim)?;
                scores.push(Some(verdict.entailment_score()));
            }
            Some(scores)
        } else {
            None
        };

        let gate_report = evaluate_mutation_gate(
            envelope,
            &lift,
            &social_signal.deictic_bindings,
            &self.config.span_policy,
            &self.config.gate_policy,
            entailment_scores.as_deref(),
        );

        let is_mutating =
            lift.track_a.should_mutate_belief && lift.track_a.dialogue_act.permits_mutation();
        let has_span_failure = gate_report
            .quarantined_claims
            .iter()
            .any(|q| matches!(q.reason, GateRejectionReason::UnverifiedEvidenceSpan { .. }));

        let cascade_action = decide_cascade(
            calibrated_confidence,
            &margin_signal,
            is_mutating,
            has_span_failure,
            &self.thresholds,
            &self.config.cascade,
        );

        let ctx = FanOutContext {
            model_id: &output.model_meta.model_id,
            model_version: &output.model_meta.model_version,
            gbnf_constrained: output.model_meta.gbnf_constrained,
            calibrated_confidence,
            margin_signal: &margin_signal,
        };
        let fan_out = build_fan_out(
            envelope,
            &social_signal,
            Some(lift.track_a.dialogue_act),
            &gate_report,
            &cascade_action,
            &ctx,
        );

        Ok(PerceptionDecision {
            decision_id,
            envelope_id: envelope.id.clone(),
            scope: self.scope.clone(),
            timestamp: envelope.timestamp,
            schema_valid: true,
            parse_error: None,
            raw_model_output: output.raw_json.clone(),
            candidate_lift: Some(lift),
            social_signal,
            margin_signal,
            saturation_report,
            raw_confidence_score: raw_score,
            calibrated_confidence,
            cascade_action,
            gate_report,
            fan_out,
            latency_ms: output.latency_ms,
        })
    }

    /// Convenience helper running [`Self::prepare`] -> `model.lift` ->
    /// [`Self::verify_and_finalize_with_output`] in one step.
    ///
    /// Note: when merging `extra_open_proposals`, verification runs against a
    /// cloned envelope carrying the merged proposals so `Confirm` checks succeed.
    ///
    /// # Errors
    /// Propagates validation, model, or NLI verification errors.
    pub fn perceive_with(
        &mut self,
        envelope: &PerceptionEnvelope,
        extra_open_proposals: &[OpenProposal],
        model: &dyn PerceptionModel,
        nli: Option<&dyn EntailmentVerifier>,
    ) -> Result<PerceptionDecision, PerceiveError> {
        let req = self.prepare(envelope, extra_open_proposals)?;
        let raw_output = model.lift(&req)?;
        if extra_open_proposals.is_empty() {
            self.verify_and_finalize_with_output(envelope, &raw_output, nli)
        } else {
            let mut merged = envelope.clone();
            merged.open_proposals = req.open_proposals;
            self.verify_and_finalize_with_output(&merged, &raw_output, nli)
        }
    }

    /// Records downstream ground-truth outcome feedback (`was_correct`) for a
    /// past decision and updates the online [`PlattCalibrator`].
    ///
    /// # Errors
    /// Returns [`PerceiveError::InvalidInput`] if `decision_id` is not found in
    /// retained decision history.
    pub fn record_outcome(
        &mut self,
        decision_id: &DecisionId,
        was_correct: bool,
    ) -> Result<(), PerceiveError> {
        let score = self
            .decisions
            .iter()
            .find(|d| &d.decision_id == decision_id)
            .map(|d| d.raw_confidence_score)
            .ok_or_else(|| {
                PerceiveError::InvalidInput(format!("unknown decision_id '{decision_id}'"))
            })?;
        self.calibrator
            .observe(score, was_correct, self.config.learning_rate);
        self.feedback_count = self.feedback_count.saturating_add(1);
        Ok(())
    }

    /// Recomputes finite-sample split-conformal acceptance thresholds from a
    /// held-out calibration dataset `(calibrated_or_raw_score, is_correct)`.
    ///
    /// # Errors
    /// Returns [`PerceiveError::InvalidInput`] if `labeled_history` is empty.
    pub fn recalibrate_conformal(
        &mut self,
        labeled_history: &[(f64, bool)],
    ) -> Result<ConformalThresholds, PerceiveError> {
        if labeled_history.is_empty() {
            return Err(PerceiveError::InvalidInput(
                "labeled_history must be non-empty to fit split-conformal thresholds".to_owned(),
            ));
        }
        let (default_low, _) = self.config.cascade.costs.bayes_cutoffs();
        let next = ConformalThresholds::fit_split_conformal(
            labeled_history,
            self.config.target_risk_alpha,
            default_low,
        );
        self.thresholds = next.clone();
        Ok(next)
    }
}

fn compose_premise_text(envelope: &PerceptionEnvelope) -> String {
    let mut parts = Vec::with_capacity(1 + envelope.open_proposals.len());
    parts.push(envelope.text.clone());
    for prop in &envelope.open_proposals {
        parts.push(format!("Proposal ({}): {}", prop.proposer, prop.text));
    }
    parts.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::envelope::SenderIdentity;
    use crate::ports::DeterministicStubModel;

    #[test]
    fn sans_io_prepare_and_verify_handles_proposal_confirm_vs_ambient_backchannel() {
        let scope = ScopeId::new("workspace");
        let ts = Timestamp::from_ymd_hms(2026, 12, 6, 16, 0, 0);
        let sender = SenderIdentity::new("u-tariq", "Tariq");
        let mut engine = PerceptionEngine::new(scope.clone());
        let stub = DeterministicStubModel::new();

        // 1. Open proposal exists -> "sounds good" confirms and emits 1 grounded claim.
        let env_confirm = PerceptionEnvelope::new(
            "e-1",
            scope.clone(),
            "direct_message",
            sender.clone(),
            ts,
            "sounds good",
        )
        .with_open_proposal(OpenProposal::new("p-meet", "Maya", "Meet at 6?"));

        let dec1 = engine
            .perceive_with(&env_confirm, &[], &stub, None)
            .expect("confirm decision");
        assert!(dec1.schema_valid);
        assert_eq!(dec1.cascade_action, CascadeAction::AcceptLocal);
        assert_eq!(dec1.mutated_belief_count(), 1);
        assert_eq!(
            dec1.fan_out.ground.raw_claims[0].evidence_quote,
            "Meet at 6?"
        );

        // 2. Empty open_proposals -> "sounds good" stays ambient Backchannel (0 mutations).
        let env_ambient = PerceptionEnvelope::new(
            "e-2",
            scope,
            "group_chat",
            sender,
            ts.plus_mins(2),
            "sounds good",
        );
        let dec2 = engine
            .perceive_with(&env_ambient, &[], &stub, None)
            .expect("ambient backchannel decision");
        assert!(dec2.schema_valid);
        assert_eq!(dec2.mutated_belief_count(), 0);
        assert!(dec2.social_signal.raw_text_preserved);
        assert_eq!(dec2.social_signal.social_tone, SocialTone::Warm);
    }

    #[test]
    fn malformed_output_preserves_social_signal_and_escalates_safely() {
        let scope = ScopeId::new("workspace");
        let ts = Timestamp::from_ymd_hms(2026, 12, 6, 16, 5, 0);
        let env = PerceptionEnvelope::new(
            "e-bad",
            scope,
            "group_chat",
            SenderIdentity::new("u-maya", "Maya"),
            ts,
            "Can you verify OPS-42?",
        );
        let mut engine = PerceptionEngine::new("workspace");
        let dec = engine
            .verify_and_finalize(&env, "```json\n{not valid}\n```", None)
            .expect("graceful escalation");
        assert!(!dec.schema_valid);
        assert!(matches!(dec.cascade_action, CascadeAction::Escalate { .. }));
        assert_eq!(dec.mutated_belief_count(), 0);
        assert!(dec.social_signal.raw_text_preserved);
        assert_eq!(dec.social_signal.extracted_anchors.len(), 1);
        assert!(dec.fan_out.wake.requires_escalation);
    }
}
