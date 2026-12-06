//! Decision-token logprob signal extraction, GBNF syntax-saturation
//! diagnostics, online Platt calibration, split-conformal thresholds, and a
//! 3-way Bayes risk cascade (`AcceptLocal | Escalate | Abstain`).
//!
//! # Why sequence-mean logprobs fail under GBNF (`AUROC 0.391`)
//!
//! In constrained JSON decoding, forced punctuation (`{`, `}`, `:`, `"`, `[`,
//! `]`, `,`) and static schema keys (`"track_b"`, `"dialogue_act"`, `"claims"`)
//! carry near-`0.0` logprobs (`p ≈ 1.0`). Averaging across every output token
//! saturates sequence confidence near `1.0`, making errors indistinguishable
//! from correct predictions (`AUROC 0.391` on `LFM3-1.7B Q4_K_M`, `0.376` on
//! `Q8_0`).
//!
//! By isolating **semantic decision tokens** (`dialogue_act`, `modality`,
//! `polarity`, `should_mutate_belief`) and measuring their top-2 logprob margins
//! (`chosen_logprob - best_distinct_alternative`), discrimination jumps to
//! `AUROC 0.720–0.802`, allowing selective Risk-Coverage escalation to eliminate
//! remaining false-belief trap poisoning.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::envelope::PerceiveError;

const STATIC_KEY_NAMES: &[&str] = &[
    "track_b",
    "social_tone",
    "summary_notes",
    "track_a",
    "dialogue_act",
    "modality",
    "polarity",
    "should_mutate_belief",
    "claims",
    "entity",
    "attribute",
    "value",
    "evidence_quote",
    "temporal_expr",
];

const ALL_DECISION_FIELDS: &[&str] = &[
    "social_tone",
    "dialogue_act",
    "modality",
    "polarity",
    "should_mutate_belief",
];

const KEY_FIELDS_TRACK_A: &[&str] = &[
    "dialogue_act",
    "modality",
    "polarity",
    "should_mutate_belief",
];

/// Alternative candidate token logprob reported by an inference engine (`top_logprobs`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TopTokenLogprob {
    /// Decoded token string fragment.
    pub token: String,
    /// Natural-base log probability `ln p`.
    pub logprob: f64,
}

/// One generated output token together with optional `top_logprobs` competitors.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeneratedToken {
    /// Emitted token fragment.
    pub token: String,
    /// Natural-base log probability `ln p` of the emitted token.
    pub logprob: f64,
    /// Top-k competing tokens at this decoding position.
    #[serde(default)]
    pub top_logprobs: Vec<TopTokenLogprob>,
}

/// Aggregated token logprob and top-2 margin stats for one Track A/B enum/boolean field.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldTokenStat {
    /// Field name (e.g. `"dialogue_act"`, `"should_mutate_belief"`).
    pub field: String,
    /// Sum of logprobs across tokens spanning the field's value.
    pub field_logprob: f64,
    /// Exponentiated field probability `exp(field_logprob)` in `(0, 1]`.
    pub field_prob: f64,
    /// Minimum top-2 semantic margin (`chosen_lp - best_distinct_alt_lp`) across value tokens.
    pub min_margin: f64,
    /// Number of generated tokens overlapping the value span.
    pub token_count: usize,
}

/// Calibrated decision-token signals extracted from a constrained generation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenMarginSignal {
    /// Minimum probability among Track A decision fields (`dialogue_act`, `modality`, `polarity`, `should_mutate_belief`).
    pub key_field_min_prob: f64,
    /// Minimum semantic top-2 margin among Track A decision fields.
    pub key_field_min_margin: f64,
    /// Mean semantic top-2 margin across Track A decision fields.
    pub key_field_mean_margin: f64,
    /// Geometric mean probability across Track A decision fields.
    pub gate_geom_prob: f64,
    /// Joint probability product across Track A decision fields.
    pub gate_joint_prob: f64,
    /// Exponentiated probability of the `should_mutate_belief` token(s).
    pub mutation_gate_prob: f64,
    /// Top-2 logprob margin (`true` vs `false`) on `should_mutate_belief`.
    pub mutation_gate_margin: f64,
    /// Whole-sequence mean logprob (kept strictly for diagnostic comparison against saturation).
    pub seq_mean_logprob: f64,
    /// Whole-sequence exponentiated mean confidence (saturated near `1.0` under GBNF).
    pub seq_conf: f64,
    /// Fraction of output tokens made up of GBNF-forced JSON punctuation or static field keys.
    pub forced_syntax_token_fraction: f64,
    /// Per-field token probability and margin breakdown.
    #[serde(default)]
    pub field_stats: BTreeMap<String, FieldTokenStat>,
}

impl TokenMarginSignal {
    /// Constructs a concise [`TokenMarginSignal`] directly from pre-extracted
    /// decision-token metrics (useful when bridging from an external inference runner).
    pub fn from_decision_probs(
        key_field_min_prob: f64,
        gate_geom_prob: f64,
        mutation_gate_prob: f64,
        mutation_gate_margin: f64,
    ) -> Self {
        let kmp = key_field_min_prob.clamp(1e-6, 1.0);
        let ggp = gate_geom_prob.clamp(1e-6, 1.0);
        let mgp = mutation_gate_prob.clamp(1e-6, 1.0);
        let mgm = sanitize_finite(mutation_gate_margin, 0.0);
        Self {
            key_field_min_prob: kmp,
            key_field_min_margin: mgm.min(log_prob_to_approx_margin(kmp)),
            key_field_mean_margin: mgm,
            gate_geom_prob: ggp,
            gate_joint_prob: ggp.powi(4),
            mutation_gate_prob: mgp,
            mutation_gate_margin: mgm,
            seq_mean_logprob: -0.02,
            seq_conf: (-0.02_f64).exp(),
            forced_syntax_token_fraction: 0.70,
            field_stats: BTreeMap::new(),
        }
    }

    /// Sets sequence-level diagnostic telemetry (`seq_mean_logprob` and `forced_syntax_token_fraction`).
    #[must_use]
    pub fn with_sequence_diagnostics(
        mut self,
        seq_mean_logprob: f64,
        forced_syntax_token_fraction: f64,
    ) -> Self {
        let lp = sanitize_finite(seq_mean_logprob, -10.0).min(0.0);
        self.seq_mean_logprob = lp;
        self.seq_conf = lp.clamp(-50.0, 0.0).exp();
        self.forced_syntax_token_fraction = forced_syntax_token_fraction.clamp(0.0, 1.0);
        self
    }

    /// Combines semantic decision-token signals into a bounded `(0, 1)` confidence score.
    pub fn decision_composite_score(&self) -> f64 {
        let margin_prob = sigmoid(self.mutation_gate_margin * 0.45);
        (0.40 * margin_prob + 0.35 * self.gate_geom_prob + 0.25 * self.key_field_min_prob)
            .clamp(1e-6, 1.0 - 1e-6)
    }
}

/// Diagnostic comparison proving when sequence-mean logprobs have saturated under GBNF.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SequenceSaturationReport {
    /// Whole-sequence confidence `exp(mean_logprob)`.
    pub seq_conf: f64,
    /// Minimum Track A decision-token probability (`key_field_min_prob`).
    pub decision_prob: f64,
    /// Share of forced JSON punctuation + static key tokens in the generation.
    pub forced_syntax_fraction: f64,
    /// Overconfidence gap `seq_conf - decision_prob`.
    pub saturation_gap: f64,
    /// `true` when forced GBNF syntax tokens mask low-confidence semantic decisions.
    pub is_saturated: bool,
}

/// Evaluates whether sequence-mean confidence is inflated by forced GBNF syntax tokens.
pub fn diagnose_sequence_saturation(signal: &TokenMarginSignal) -> SequenceSaturationReport {
    let gap = signal.seq_conf - signal.key_field_min_prob;
    let is_saturated = (signal.forced_syntax_token_fraction >= 0.40 && gap >= 0.15)
        || (signal.seq_conf >= 0.85 && gap >= 0.25);
    SequenceSaturationReport {
        seq_conf: signal.seq_conf,
        decision_prob: signal.key_field_min_prob,
        forced_syntax_fraction: signal.forced_syntax_token_fraction,
        saturation_gap: gap,
        is_saturated,
    }
}

/// Extracts [`TokenMarginSignal`] from raw JSON text and per-token `top_logprobs`.
pub fn extract_token_margin_signal(raw_json: &str, tokens: &[GeneratedToken]) -> TokenMarginSignal {
    let valid_tokens: Vec<&GeneratedToken> =
        tokens.iter().filter(|t| !t.token.is_empty()).collect();
    if valid_tokens.is_empty() {
        return empty_margin_signal();
    }

    let (seq_mean_logprob, seq_conf, forced_syntax_token_fraction, offsets) =
        compute_sequence_stats(tokens, valid_tokens.len());
    let field_stats = collect_field_stats(raw_json, &offsets);
    aggregate_margin_signal(
        field_stats,
        seq_mean_logprob,
        seq_conf,
        forced_syntax_token_fraction,
    )
}

fn empty_margin_signal() -> TokenMarginSignal {
    TokenMarginSignal {
        key_field_min_prob: 0.0,
        key_field_min_margin: 0.0,
        key_field_mean_margin: 0.0,
        gate_geom_prob: 0.0,
        gate_joint_prob: 0.0,
        mutation_gate_prob: 0.0,
        mutation_gate_margin: 0.0,
        seq_mean_logprob: -10.0,
        seq_conf: 0.0,
        forced_syntax_token_fraction: 0.0,
        field_stats: BTreeMap::new(),
    }
}

fn compute_sequence_stats(
    tokens: &[GeneratedToken],
    valid_count: usize,
) -> (f64, f64, f64, Vec<(usize, usize, &GeneratedToken)>) {
    let mut total_lp = 0.0_f64;
    let mut forced_cnt = 0_usize;
    let mut offsets = Vec::with_capacity(tokens.len());
    let mut pos = 0_usize;

    for tok in tokens {
        let start = pos;
        let end = pos + tok.token.len();
        pos = end;
        offsets.push((start, end, tok));
        if tok.token.is_empty() {
            continue;
        }
        total_lp += sanitize_finite(tok.logprob, -10.0);
        if is_forced_syntax_token(&tok.token) {
            forced_cnt += 1;
        }
    }

    #[expect(clippy::cast_precision_loss)]
    let denom = valid_count as f64;
    let seq_mean_logprob = total_lp / denom;
    let seq_conf = seq_mean_logprob.clamp(-50.0, 0.0).exp();
    #[expect(clippy::cast_precision_loss)]
    let forced_syntax_token_fraction = forced_cnt as f64 / denom;
    (
        seq_mean_logprob,
        seq_conf,
        forced_syntax_token_fraction,
        offsets,
    )
}

fn collect_field_stats(
    raw_json: &str,
    offsets: &[(usize, usize, &GeneratedToken)],
) -> BTreeMap<String, FieldTokenStat> {
    let spans = find_decision_value_spans(raw_json);
    let mut field_stats = BTreeMap::new();

    for &field in ALL_DECISION_FIELDS {
        let Some(&(f_start, f_end)) = spans.get(field) else {
            continue;
        };
        let matched: Vec<&GeneratedToken> = offsets
            .iter()
            .filter(|&&(t_start, t_end, _)| t_end > f_start && t_start < f_end)
            .map(|&(_, _, tok)| tok)
            .collect();
        if matched.is_empty() {
            continue;
        }
        let field_logprob: f64 = matched
            .iter()
            .map(|t| sanitize_finite(t.logprob, -10.0))
            .sum();
        let field_prob = field_logprob.clamp(-50.0, 0.0).exp();
        let min_margin = matched
            .iter()
            .map(|t| compute_token_margin(t))
            .fold(f64::INFINITY, f64::min);
        field_stats.insert(
            field.to_owned(),
            FieldTokenStat {
                field: field.to_owned(),
                field_logprob,
                field_prob,
                min_margin,
                token_count: matched.len(),
            },
        );
    }
    field_stats
}

fn aggregate_margin_signal(
    field_stats: BTreeMap<String, FieldTokenStat>,
    seq_mean_logprob: f64,
    seq_conf: f64,
    forced_syntax_token_fraction: f64,
) -> TokenMarginSignal {
    let mut key_margins = Vec::new();
    let mut key_probs = Vec::new();
    let mut key_lps = Vec::new();
    for &field in KEY_FIELDS_TRACK_A {
        if let Some(stat) = field_stats.get(field) {
            key_margins.push(stat.min_margin);
            key_probs.push(stat.field_prob);
            key_lps.push(stat.field_logprob);
        }
    }

    let key_field_min_margin = key_margins.iter().copied().reduce(f64::min).unwrap_or(0.0);
    #[expect(clippy::cast_precision_loss)]
    let key_field_mean_margin = if key_margins.is_empty() {
        0.0
    } else {
        key_margins.iter().sum::<f64>() / key_margins.len() as f64
    };
    let key_field_min_prob = key_probs.iter().copied().reduce(f64::min).unwrap_or(0.0);
    let gate_joint_prob = if key_lps.is_empty() {
        0.0
    } else {
        key_lps.iter().sum::<f64>().clamp(-50.0, 0.0).exp()
    };
    #[expect(clippy::cast_precision_loss)]
    let gate_geom_prob = if key_lps.is_empty() {
        0.0
    } else {
        (key_lps.iter().sum::<f64>() / key_lps.len() as f64)
            .clamp(-50.0, 0.0)
            .exp()
    };

    let (mutation_gate_margin, mutation_gate_prob) = field_stats
        .get("should_mutate_belief")
        .map_or((0.0, 0.0), |s| (s.min_margin, s.field_prob));

    TokenMarginSignal {
        key_field_min_prob,
        key_field_min_margin,
        key_field_mean_margin,
        gate_geom_prob,
        gate_joint_prob,
        mutation_gate_prob,
        mutation_gate_margin,
        seq_mean_logprob,
        seq_conf,
        forced_syntax_token_fraction,
        field_stats,
    }
}

fn is_forced_syntax_token(token: &str) -> bool {
    let stripped = token.trim();
    if stripped.is_empty() {
        return true;
    }
    let only_json_punct = stripped
        .chars()
        .all(|c| matches!(c, '{' | '}' | '[' | ']' | ',' | ':' | '"' | '\'' | '_'));
    if only_json_punct {
        return true;
    }
    let parts: Vec<&str> = stripped
        .split(|c: char| {
            matches!(c, '{' | '}' | '[' | ']' | ',' | ':' | '"' | '\'') || c.is_whitespace()
        })
        .filter(|s| !s.is_empty())
        .collect();
    !parts.is_empty()
        && parts.iter().all(|part| {
            STATIC_KEY_NAMES.contains(part)
                || matches!(
                    *part,
                    "track"
                        | "social"
                        | "tone"
                        | "summary"
                        | "notes"
                        | "dialogue"
                        | "act"
                        | "should"
                        | "mutate"
                        | "belief"
                        | "evidence"
                        | "quote"
                        | "temporal"
                        | "expr"
                )
        })
}

fn compute_token_margin(tok: &GeneratedToken) -> f64 {
    let chosen_lp = sanitize_finite(tok.logprob, -10.0);
    let chosen_norm = tok.token.trim().to_ascii_lowercase();

    let distinct_best = tok
        .top_logprobs
        .iter()
        .filter(|alt| {
            alt.token != tok.token
                && (alt.token.trim().to_ascii_lowercase() != chosen_norm || chosen_norm.is_empty())
        })
        .map(|alt| sanitize_finite(alt.logprob, -15.0))
        .reduce(f64::max);

    if let Some(best) = distinct_best {
        return chosen_lp - best;
    }

    let any_worst = tok
        .top_logprobs
        .iter()
        .filter(|alt| alt.token != tok.token)
        .map(|alt| sanitize_finite(alt.logprob, -15.0))
        .reduce(f64::min);

    match any_worst {
        Some(lp) => chosen_lp - lp,
        None => 15.0,
    }
}

fn find_decision_value_spans(raw_json: &str) -> BTreeMap<&'static str, (usize, usize)> {
    let mut out = BTreeMap::new();
    for &field in &["social_tone", "dialogue_act", "modality", "polarity"] {
        if let Some(span) = find_json_string_field_span(raw_json, field) {
            out.insert(field, span);
        }
    }
    if let Some(span) = find_json_bool_field_span(raw_json, "should_mutate_belief") {
        out.insert("should_mutate_belief", span);
    }
    out
}

fn find_json_string_field_span(raw_json: &str, field: &str) -> Option<(usize, usize)> {
    let needle = format!("\"{field}\"");
    let key_idx = raw_json.find(&needle)?;
    let after_key = &raw_json[key_idx + needle.len()..];
    let colon_rel = after_key.find(':')?;
    let after_colon = &after_key[colon_rel + 1..];
    let open_quote_rel = after_colon.find('"')?;
    let val_start = key_idx + needle.len() + colon_rel + 1 + open_quote_rel + 1;
    let val_end_rel = raw_json[val_start..].find('"')?;
    Some((val_start, val_start + val_end_rel))
}

fn find_json_bool_field_span(raw_json: &str, field: &str) -> Option<(usize, usize)> {
    let needle = format!("\"{field}\"");
    let key_idx = raw_json.find(&needle)?;
    let after_key = &raw_json[key_idx + needle.len()..];
    let colon_rel = after_key.find(':')?;
    let after_colon = &after_key[colon_rel + 1..];
    let ws_len = after_colon.len() - after_colon.trim_start().len();
    let val_start = key_idx + needle.len() + colon_rel + 1 + ws_len;
    let rest = &raw_json[val_start..];
    if rest.starts_with("true") {
        Some((val_start, val_start + 4))
    } else if rest.starts_with("false") {
        Some((val_start, val_start + 5))
    } else {
        None
    }
}

/// Feature selector driving Platt calibration and Risk-Coverage escalation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[derive(Default)]
pub enum ConfidenceFeature {
    /// Balanced decision-token composite (`mutation_gate_margin`, `gate_geom_prob`, `key_field_min_prob`).
    #[default]
    DecisionComposite,
    /// Minimum Track A decision-field probability (`AUROC 0.720–0.738` in `v0`).
    KeyFieldMinProb,
    /// Geometric mean Track A decision-field probability (`AUROC 0.735–0.751` in `v0`).
    GateGeomProb,
    /// Logistic squash of `mutation_gate_margin` (`AUROC 0.797–0.802` non-poisoning in `v0`).
    MutationGateMargin,
    /// Logistic squash of `key_field_mean_margin`.
    KeyFieldMeanMargin,
    /// Whole-sequence confidence (`AUROC 0.376–0.391` in `v0`, diagnostic baseline only).
    SeqConfDiagnosticOnly,
}

impl ConfidenceFeature {
    /// Extracts a bounded `(0, 1)` feature scalar from `signal`.
    pub fn extract_score(self, signal: &TokenMarginSignal) -> f64 {
        match self {
            Self::DecisionComposite => signal.decision_composite_score(),
            Self::KeyFieldMinProb => signal.key_field_min_prob.clamp(1e-6, 1.0 - 1e-6),
            Self::GateGeomProb => signal.gate_geom_prob.clamp(1e-6, 1.0 - 1e-6),
            Self::MutationGateMargin => sigmoid(signal.mutation_gate_margin * 0.45),
            Self::KeyFieldMeanMargin => sigmoid(signal.key_field_mean_margin * 0.45),
            Self::SeqConfDiagnosticOnly => signal.seq_conf.clamp(1e-6, 1.0 - 1e-6),
        }
    }
}

/// Online Platt logistic calibrator `P(y = 1 | s) = sigmoid(slope * s + intercept)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlattCalibrator {
    /// Logistic slope applied to the raw confidence feature `s`.
    pub slope: f64,
    /// Logistic bias / intercept.
    pub intercept: f64,
    /// L2 regularization penalty on `(slope, intercept)`.
    pub l2_reg: f64,
    /// Number of online feedback updates applied.
    pub updates: usize,
}

impl Default for PlattCalibrator {
    fn default() -> Self {
        Self {
            slope: 5.0,
            intercept: -2.5,
            l2_reg: 1e-3,
            updates: 0,
        }
    }
}

impl PlattCalibrator {
    /// Creates a new [`PlattCalibrator`] with explicit parameters.
    ///
    /// # Errors
    /// Returns [`PerceiveError::InvalidConfig`] if `slope` or `intercept` is non-finite.
    pub fn new(slope: f64, intercept: f64, l2_reg: f64) -> Result<Self, PerceiveError> {
        if !slope.is_finite() || !intercept.is_finite() || !l2_reg.is_finite() || l2_reg < 0.0 {
            return Err(PerceiveError::InvalidConfig(
                "PlattCalibrator parameters must be finite with l2_reg >= 0".to_owned(),
            ));
        }
        Ok(Self {
            slope,
            intercept,
            l2_reg,
            updates: 0,
        })
    }

    /// Evaluates calibrated probability in `(1e-6, 1 - 1e-6)` for `raw_score`.
    pub fn predict(&self, raw_score: f64) -> f64 {
        let s = sanitize_finite(raw_score, 0.5);
        sigmoid(self.slope * s + self.intercept).clamp(1e-6, 1.0 - 1e-6)
    }

    /// Performs one online L2-regularized SGD step on binary log-loss.
    pub fn observe(&mut self, raw_score: f64, is_correct: bool, learning_rate: f64) {
        if !raw_score.is_finite() || !learning_rate.is_finite() || learning_rate <= 0.0 {
            return;
        }
        let target = if is_correct { 1.0 } else { 0.0 };
        let pred = self.predict(raw_score);
        let grad = pred - target;
        self.slope -= learning_rate * (grad * raw_score + self.l2_reg * self.slope);
        self.intercept -= learning_rate * (grad + self.l2_reg * self.intercept);
        self.updates = self.updates.saturating_add(1);
    }

    /// Fits Platt parameters over a batch of `(raw_score, is_correct)` observations.
    pub fn fit_batch(&mut self, samples: &[(f64, bool)], epochs: usize, learning_rate: f64) {
        for _ in 0..epochs {
            for &(score, ok) in samples {
                self.observe(score, ok, learning_rate);
            }
        }
    }
}

/// Split-conformal risk-control cutoffs `(tau_low, tau_high)` separating
/// `Abstain` (`< tau_low`), `Escalate` (`[tau_low, tau_high)`), and `AcceptLocal` (`>= tau_high`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConformalThresholds {
    /// Lower cutoff below which local perception abstains instead of guessing.
    pub tau_low: f64,
    /// Upper conformal cutoff above which local acceptance meets finite-sample risk `<= alpha`.
    pub tau_high: f64,
    /// Target miscoverage / false-acceptance risk level `alpha` in `(0, 1)`.
    pub target_risk_alpha: f64,
    /// Number of held-out calibration points used to estimate `tau_high`.
    pub calibration_n: usize,
}

impl Default for ConformalThresholds {
    fn default() -> Self {
        Self {
            tau_low: 0.375,
            tau_high: 0.85,
            target_risk_alpha: 0.10,
            calibration_n: 0,
        }
    }
}

impl ConformalThresholds {
    /// Computes finite-sample split-conformal acceptance threshold `tau_high`
    /// controlling false acceptance on incorrect predictions at risk level `target_risk_alpha`.
    ///
    /// Let `E` be the ascending scores `{s_1, ..., s_m}` of error samples (`!is_correct`).
    /// Selecting rank `k = ceil((m + 1) * (1 - alpha))` sets `tau_high = E[k - 1]`
    /// so future errors exceed `tau_high` with probability at most `alpha`.
    pub fn fit_split_conformal(
        scores_and_correct: &[(f64, bool)],
        target_risk_alpha: f64,
        default_tau_low: f64,
    ) -> Self {
        let alpha = target_risk_alpha.clamp(0.01, 0.50);
        let tau_low = default_tau_low.clamp(0.05, 0.70);
        let mut err_scores: Vec<f64> = scores_and_correct
            .iter()
            .filter(|&&(s, ok)| !ok && s.is_finite())
            .map(|&(s, _)| s.clamp(0.0, 1.0))
            .collect();
        err_scores.sort_by(f64::total_cmp);

        let tau_high = if err_scores.is_empty() {
            0.85_f64.max(tau_low)
        } else {
            let m = err_scores.len();
            #[expect(
                clippy::cast_precision_loss,
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss
            )]
            let rank = (((m + 1) as f64) * (1.0 - alpha)).ceil() as usize;
            let idx = rank.clamp(1, m) - 1;
            err_scores[idx].clamp(tau_low, 0.99)
        };

        Self {
            tau_low,
            tau_high,
            target_risk_alpha: alpha,
            calibration_n: scores_and_correct.len(),
        }
    }
}

/// Asymmetric error and escalation costs governing 3-way Bayes risk cutoffs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CascadeCosts {
    /// Penalty for falsely accepting a poisoned or wrong local mutation (`C_FA`, default `20.0`).
    pub false_accept: f64,
    /// Fixed cost of escalating one turn to a stronger frontier model (`C_ESC`, default `3.0`).
    pub escalate: f64,
    /// Fixed overhead cost when abstaining safely without mutating (`C_ABST`, default `0.0`).
    pub abstain: f64,
    /// Penalty for wrongly withholding a valid mutation (`C_FR`, default `8.0`).
    pub false_reject: f64,
}

impl Default for CascadeCosts {
    fn default() -> Self {
        Self {
            false_accept: 20.0,
            escalate: 3.0,
            abstain: 0.0,
            false_reject: 8.0,
        }
    }
}

impl CascadeCosts {
    /// Validates positivity and finiteness of cost parameters.
    ///
    /// # Errors
    /// Returns [`PerceiveError::InvalidConfig`] on invalid costs.
    pub fn validate(&self) -> Result<(), PerceiveError> {
        if !self.false_accept.is_finite()
            || !self.escalate.is_finite()
            || !self.abstain.is_finite()
            || !self.false_reject.is_finite()
            || self.false_accept <= 0.0
            || self.false_reject <= 0.0
            || self.escalate < 0.0
            || self.abstain < 0.0
        {
            return Err(PerceiveError::InvalidConfig(
                "CascadeCosts must have finite positive false_accept/false_reject and non-negative escalate/abstain"
                    .to_owned(),
            ));
        }
        Ok(())
    }

    /// Closed-form optimal 3-way Bayes cutoffs `(tau_low, tau_high)`:
    /// - `tau_low = (C_ESC - C_ABST) / C_FR` (defaults to `3 / 8 = 0.375`),
    /// - `tau_high = 1 - C_ESC / C_FA` (defaults to `1 - 3 / 20 = 0.85`).
    pub fn bayes_cutoffs(&self) -> (f64, f64) {
        let tau_low = ((self.escalate - self.abstain) / self.false_reject).clamp(0.0, 1.0);
        let tau_high = (1.0 - self.escalate / self.false_accept).clamp(0.0, 1.0);
        if tau_low >= tau_high {
            let binary =
                (self.false_accept / (self.false_accept + self.false_reject)).clamp(0.0, 1.0);
            (binary, binary)
        } else {
            (tau_low, tau_high)
        }
    }
}

/// Configuration for the 3-way confidence cascade.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CascadeConfig {
    /// Asymmetric cost matrix.
    pub costs: CascadeCosts,
    /// Minimum `mutation_gate_margin` required to accept a mutating claim locally (`default = 0.75`).
    pub min_mutation_margin: f64,
    /// Whether to take the stricter of Bayes `tau_high` and split-conformal `tau_high`.
    pub use_conformal_thresholds: bool,
}

impl Default for CascadeConfig {
    fn default() -> Self {
        Self {
            costs: CascadeCosts::default(),
            min_mutation_margin: 0.75,
            use_conformal_thresholds: true,
        }
    }
}

/// Output of the 3-way Bayes risk / conformal confidence cascade.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum CascadeAction {
    /// Local small-model parse passed all semantic, margin, and span checks.
    AcceptLocal,
    /// Borderline semantic margin or span mismatch — route to a stronger frontier model.
    Escalate {
        /// Human-readable diagnostic rationale.
        reason: String,
        /// Calibrated confidence score in `(0, 1)`.
        calibrated_confidence: f64,
    },
    /// Very low confidence — withhold belief mutation and preserve Track B / raw text safely.
    Abstain {
        /// Human-readable diagnostic rationale.
        reason: String,
        /// Calibrated confidence score in `(0, 1)`.
        calibrated_confidence: f64,
    },
}

/// Evaluates the 3-way Bayes risk cascade combining calibrated confidence,
/// decision-token mutation margin, and verbatim span integrity.
pub fn decide_cascade(
    calibrated_prob: f64,
    margin_signal: &TokenMarginSignal,
    is_mutating: bool,
    has_span_failure: bool,
    thresholds: &ConformalThresholds,
    config: &CascadeConfig,
) -> CascadeAction {
    let p = sanitize_finite(calibrated_prob, 0.0).clamp(0.0, 1.0);
    let (bayes_low, bayes_high) = config.costs.bayes_cutoffs();
    let tau_low = if config.use_conformal_thresholds && thresholds.calibration_n > 0 {
        bayes_low.min(thresholds.tau_low)
    } else {
        bayes_low
    };
    let tau_high = if config.use_conformal_thresholds && thresholds.calibration_n > 0 {
        bayes_high.max(thresholds.tau_high)
    } else {
        bayes_high
    };

    if has_span_failure {
        return if p < tau_low {
            CascadeAction::Abstain {
                reason: "evidence span verification failed at very low confidence".to_owned(),
                calibrated_confidence: p,
            }
        } else {
            CascadeAction::Escalate {
                reason: "fabricated or ungrounded evidence span requires stronger model".to_owned(),
                calibrated_confidence: p,
            }
        };
    }

    if is_mutating && margin_signal.mutation_gate_margin < config.min_mutation_margin {
        return CascadeAction::Escalate {
            reason: format!(
                "mutation_gate_margin {:.3} below safety floor {:.3}",
                margin_signal.mutation_gate_margin, config.min_mutation_margin
            ),
            calibrated_confidence: p,
        };
    }

    if p < tau_low {
        CascadeAction::Abstain {
            reason: format!("calibrated confidence {p:.3} below tau_low {tau_low:.3}"),
            calibrated_confidence: p,
        }
    } else if p < tau_high {
        CascadeAction::Escalate {
            reason: format!(
                "calibrated confidence {p:.3} in escalation band [{tau_low:.3}, {tau_high:.3})"
            ),
            calibrated_confidence: p,
        }
    } else {
        CascadeAction::AcceptLocal
    }
}

/// One bucket in a reliability diagram for Expected Calibration Error (`ECE`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReliabilityBin {
    /// Zero-based uniform bin index.
    pub bin_index: usize,
    /// Inclusive lower confidence bound (except bin `0`, which includes `0.0`).
    pub lower: f64,
    /// Inclusive upper confidence bound.
    pub upper: f64,
    /// Number of predictions falling in this bin.
    pub count: usize,
    /// Average predicted confidence in this bin.
    pub mean_confidence: f64,
    /// Observed empirical accuracy in this bin.
    pub empirical_accuracy: f64,
}

/// Summary calibration & discrimination metrics (`ECE`, `Brier`, `AUROC`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationMetrics {
    /// Expected Calibration Error across uniform bins.
    pub ece: f64,
    /// Mean squared probability error (Brier score).
    pub brier: f64,
    /// Exact Mann-Whitney U `AUROC` (if both positive and negative labels appear).
    pub auroc: Option<f64>,
    /// Total evaluated examples.
    pub sample_count: usize,
    /// Non-empty uniform reliability bins.
    pub bins: Vec<ReliabilityBin>,
}

/// Computes exact Area Under the ROC Curve (`AUROC`) using Mann-Whitney U with
/// average mid-ranks on tied scores.
///
/// Returns `None` if either positive or negative class has zero samples.
pub fn compute_auroc(scores: &[f64], labels: &[bool]) -> Option<f64> {
    if scores.len() != labels.len() || scores.is_empty() {
        return None;
    }
    let n_pos = labels.iter().filter(|&&y| y).count();
    let n_neg = labels.len() - n_pos;
    if n_pos == 0 || n_neg == 0 {
        return None;
    }

    let mut pairs: Vec<(f64, bool)> = scores
        .iter()
        .copied()
        .zip(labels.iter().copied())
        .map(|(s, y)| (sanitize_finite(s, 0.0), y))
        .collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut pos_rank_sum = 0.0_f64;
    let mut i = 0_usize;
    while i < pairs.len() {
        let mut j = i + 1;
        while j < pairs.len() && (pairs[j].0 - pairs[i].0).abs() <= 1e-12 {
            j += 1;
        }
        #[expect(clippy::cast_precision_loss)]
        let avg_rank = ((i + 1) + j) as f64 / 2.0;
        let pos_in_group = pairs[i..j].iter().filter(|p| p.1).count();
        #[expect(clippy::cast_precision_loss)]
        {
            pos_rank_sum += pos_in_group as f64 * avg_rank;
        }
        i = j;
    }

    #[expect(clippy::cast_precision_loss)]
    let n_pos_f = n_pos as f64;
    #[expect(clippy::cast_precision_loss)]
    let n_neg_f = n_neg as f64;
    let u = pos_rank_sum - (n_pos_f * (n_pos_f + 1.0)) / 2.0;
    Some((u / (n_pos_f * n_neg_f)).clamp(0.0, 1.0))
}

/// Computes uniform-bin Expected Calibration Error (`ECE`), Brier score, and `AUROC`.
pub fn compute_calibration_metrics(
    probs: &[f64],
    labels: &[bool],
    n_bins: usize,
) -> CalibrationMetrics {
    let n = probs.len().min(labels.len());
    let bins_count = n_bins.max(1);
    if n == 0 {
        return CalibrationMetrics {
            ece: 0.0,
            brier: 0.0,
            auroc: None,
            sample_count: 0,
            bins: Vec::new(),
        };
    }

    let mut brier_sum = 0.0_f64;
    for i in 0..n {
        let p = sanitize_finite(probs[i], 0.0).clamp(0.0, 1.0);
        let y = if labels[i] { 1.0 } else { 0.0 };
        brier_sum += (p - y) * (p - y);
    }
    #[expect(clippy::cast_precision_loss)]
    let n_f = n as f64;
    let brier = brier_sum / n_f;

    let mut ece = 0.0_f64;
    let mut bins = Vec::new();
    #[expect(clippy::cast_precision_loss)]
    let step = 1.0 / bins_count as f64;

    for b in 0..bins_count {
        #[expect(clippy::cast_precision_loss)]
        let lo = b as f64 * step;
        let hi = if b + 1 == bins_count { 1.0 } else { lo + step };
        let mut cnt = 0_usize;
        let mut p_sum = 0.0_f64;
        let mut y_sum = 0.0_f64;
        for i in 0..n {
            let p = sanitize_finite(probs[i], 0.0).clamp(0.0, 1.0);
            let in_bin = if b == 0 {
                p >= lo && p <= hi
            } else {
                p > lo && p <= hi
            };
            if in_bin {
                cnt += 1;
                p_sum += p;
                if labels[i] {
                    y_sum += 1.0;
                }
            }
        }
        if cnt == 0 {
            continue;
        }
        #[expect(clippy::cast_precision_loss)]
        let cnt_f = cnt as f64;
        let mean_conf = p_sum / cnt_f;
        let emp_acc = y_sum / cnt_f;
        ece += (cnt_f / n_f) * (emp_acc - mean_conf).abs();
        bins.push(ReliabilityBin {
            bin_index: b,
            lower: lo,
            upper: hi,
            count: cnt,
            mean_confidence: mean_conf,
            empirical_accuracy: emp_acc,
        });
    }

    CalibrationMetrics {
        ece,
        brier,
        auroc: compute_auroc(&probs[..n], &labels[..n]),
        sample_count: n,
        bins,
    }
}

/// One evaluation example scored for Risk-Coverage selective escalation sweeps.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RiskCoverageSample {
    /// Deterministic case identifier for stable tie-breaking.
    pub id: String,
    /// Confidence/margin score (lowest scores are escalated first).
    pub score: f64,
    /// Whether the local perception prediction was correct on the primary gate.
    pub is_correct: bool,
    /// Whether accepting locally would poison durable belief state.
    pub is_poisoned: bool,
}

/// Operating point along a Risk-Coverage selective escalation curve.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RiskCoveragePoint {
    /// Number of lowest-scoring messages escalated to the frontier model.
    pub k_escalated: usize,
    /// Fraction handled locally (`(n - k) / n`).
    pub coverage: f64,
    /// Fraction escalated (`k / n`).
    pub escalation_rate: f64,
    /// Score cutoff separating escalated from locally accepted items.
    pub threshold: f64,
    /// Fraction of locally accepted items that are incorrect (`1 - accepted_accuracy`).
    pub selective_risk: f64,
    /// Number of poisoning failures remaining among locally accepted items.
    pub remaining_poisoning_count: usize,
    /// Accuracy among locally accepted items.
    pub accepted_accuracy: f64,
}

/// Computes a full Risk-Coverage sweep (`k = 0..n`), escalating lowest `score` items first.
pub fn compute_risk_coverage_sweep(samples: &[RiskCoverageSample]) -> Vec<RiskCoveragePoint> {
    let n = samples.len();
    if n == 0 {
        return Vec::new();
    }

    let mut ordered: Vec<&RiskCoverageSample> = samples.iter().collect();
    ordered.sort_by(|a, b| {
        sanitize_finite(a.score, 0.0)
            .total_cmp(&sanitize_finite(b.score, 0.0))
            .then_with(|| a.id.cmp(&b.id))
    });

    let mut points = Vec::with_capacity(n);
    #[expect(clippy::cast_precision_loss)]
    let n_f = n as f64;

    for k in 0..n {
        let accepted = &ordered[k..];
        let acc_n = accepted.len();
        let rem_poison = accepted.iter().filter(|s| s.is_poisoned).count();
        let acc_ok = accepted.iter().filter(|s| s.is_correct).count();
        #[expect(clippy::cast_precision_loss)]
        let acc_n_f = acc_n as f64;
        #[expect(clippy::cast_precision_loss)]
        let accepted_accuracy = acc_ok as f64 / acc_n_f;
        let selective_risk = 1.0 - accepted_accuracy;
        let threshold = if k == 0 {
            sanitize_finite(accepted[0].score, 0.0)
        } else {
            f64::midpoint(
                sanitize_finite(ordered[k - 1].score, 0.0),
                sanitize_finite(accepted[0].score, 0.0),
            )
        };
        #[expect(clippy::cast_precision_loss)]
        let k_f = k as f64;
        points.push(RiskCoveragePoint {
            k_escalated: k,
            coverage: acc_n_f / n_f,
            escalation_rate: k_f / n_f,
            threshold,
            selective_risk,
            remaining_poisoning_count: rem_poison,
            accepted_accuracy,
        });
    }

    points
}

#[inline]
fn sanitize_finite(x: f64, fallback: f64) -> f64 {
    if x.is_finite() { x } else { fallback }
}

#[inline]
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        let z = (-x).exp();
        1.0 / (1.0 + z)
    } else {
        let z = x.exp();
        z / (1.0 + z)
    }
}

fn log_prob_to_approx_margin(prob: f64) -> f64 {
    let p = prob.clamp(1e-6, 1.0 - 1e-6);
    (p / (1.0 - p)).ln()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_tok(text: &str, lp: f64, alt: Option<(&str, f64)>) -> GeneratedToken {
        let top_logprobs = alt.map_or_else(Vec::new, |(a, alp)| {
            vec![
                TopTokenLogprob {
                    token: text.to_owned(),
                    logprob: lp,
                },
                TopTokenLogprob {
                    token: a.to_owned(),
                    logprob: alp,
                },
            ]
        });
        GeneratedToken {
            token: text.to_owned(),
            logprob: lp,
            top_logprobs,
        }
    }

    #[test]
    fn sequence_mean_saturates_under_forced_gbnf_punctuation_while_decision_tokens_reveal_uncertainty()
     {
        let raw_json = r#"{"track_b":{"social_tone":"sarcastic","summary_notes":"Banter"},"track_a":{"dialogue_act":"Joke","modality":"NonLiteral","polarity":"Neutral","should_mutate_belief":false,"claims":[]}}"#;
        let tokens = vec![
            make_tok("{", -0.0001, None),
            make_tok("\"track_b\"", -0.0002, None),
            make_tok(":{\"social_tone\":\"", -0.0002, None),
            make_tok("sarcastic", -0.15, Some(("joking", -1.95))),
            make_tok(
                "\",\"summary_notes\":\"Banter\"},\"track_a\":{\"dialogue_act\":\"",
                -0.0005,
                None,
            ),
            make_tok("Joke", -0.68, Some(("Backchannel", -0.76))),
            make_tok("\",\"modality\":\"", -0.0002, None),
            make_tok("NonLiteral", -0.35, Some(("Fact", -1.25))),
            make_tok("\",\"polarity\":\"", -0.0002, None),
            make_tok("Neutral", -0.18, Some(("Assert", -1.80))),
            make_tok("\",\"should_mutate_belief\":", -0.0002, None),
            make_tok("false", -0.62, Some(("true", -0.77))),
            make_tok(",\"claims\":[]}}", -0.0002, None),
        ];

        let signal = extract_token_margin_signal(raw_json, &tokens);
        assert!(signal.seq_conf > 0.85);
        assert!(signal.key_field_min_prob < 0.55);
        assert!((signal.mutation_gate_margin - 0.15).abs() < 1e-6);

        let report = diagnose_sequence_saturation(&signal);
        assert!(report.is_saturated);
        assert!(report.saturation_gap > 0.30);
    }

    #[test]
    fn auroc_ece_brier_and_split_conformal_work_deterministically() {
        let scores = vec![0.1, 0.2, 0.7, 0.9];
        let labels = vec![false, false, true, true];
        assert_eq!(compute_auroc(&scores, &labels), Some(1.0));

        let tied_scores = vec![0.5, 0.5, 0.5, 0.5];
        assert_eq!(compute_auroc(&tied_scores, &labels), Some(0.5));

        let cal = compute_calibration_metrics(&scores, &labels, 5);
        assert!(cal.brier < 0.05);
        assert!(cal.ece < 0.25);

        let mut platt = PlattCalibrator::default();
        let before = platt.predict(0.2);
        platt.fit_batch(
            &[(0.9, true), (0.85, true), (0.2, false), (0.15, false)],
            15,
            0.4,
        );
        assert!(platt.predict(0.9) > platt.predict(0.15));
        assert!(platt.predict(0.2) < before);

        let conformal = ConformalThresholds::fit_split_conformal(
            &[
                (0.18, false),
                (0.31, false),
                (0.64, false),
                (0.82, false),
                (0.91, true),
                (0.95, true),
            ],
            0.10,
            0.35,
        );
        assert!(conformal.tau_high >= 0.82);
        assert!(conformal.tau_low <= conformal.tau_high);
    }
}
