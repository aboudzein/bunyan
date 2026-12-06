//! **Calibrated 3-Way Bayes Risk Gate** (`Link | Defer | Spawn`) and online
//! **Expected Calibration Error (`ECE`)** adaptation.
//!
//! Under asymmetric error costs—where false-merging two distinct entities
//! (`C_FM`) is far costlier than splitting one entity across two provisional
//! slots (`C_FS`), and paying a human/orchestrator defer (`C_D`) sits in
//! between—a binary threshold wastes money on false merges. Minimizing expected
//! Bayes risk yields two closed-form thresholds:
//!
//! - `T_low = C_D / C_FS`
//! - `T_high = 1 - C_D / C_FM`
//!
//! When `p <= T_low` we `SpawnNew`; when `p >= T_high` we `Link`; and when
//! `T_low < p < T_high` we `Defer` instead of guessing. If deferral becomes too
//! expensive (`T_low >= T_high`), the policy collapses algebraically into the
//! exact 2-way cutoff `T* = C_FM / (C_FM + C_FS)`.

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::mention::{DecisionId, EntityId, MentionId, ScopeId, Timestamp};

/// Error returned when validating or parsing a [`CostProfile`].
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum CostProfileError {
    /// Preset name was unrecognized.
    #[error("unknown cost profile preset '{0}': expected critical, standard, or casual")]
    UnknownPreset(String),
    /// Cost components must be finite and strictly positive.
    #[error(
        "invalid cost profile '{name}': all costs (c_false_merge, c_false_split, c_defer) must be finite and > 0"
    )]
    NonPositiveCost {
        /// Profile name.
        name: String,
    },
}

/// Asymmetric error cost profile driving the 3-way Bayes risk gate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CostProfile {
    /// Human-readable preset or policy name (`"critical"`, `"standard"`, `"casual"`).
    pub name: String,
    /// Cost of a false merge (`C_FM`), polluting an existing entity cluster.
    pub c_false_merge: f64,
    /// Cost of a false split (`C_FS`), duplicating one entity across two clusters.
    pub c_false_split: f64,
    /// Cost of deferring an ambiguous mention (`C_D`) rather than guessing.
    pub c_defer: f64,
}

impl Default for CostProfile {
    fn default() -> Self {
        Self::standard()
    }
}

impl CostProfile {
    /// High-precision preset (`C_FM = 100`, `C_FS = 5`, `C_D = 2` -> `T_low = 0.40`, `T_high = 0.98`).
    pub fn critical() -> Self {
        Self {
            name: "critical".to_owned(),
            c_false_merge: 100.0,
            c_false_split: 5.0,
            c_defer: 2.0,
        }
    }

    /// Balanced operational preset (`C_FM = 20`, `C_FS = 6`, `C_D = 2` -> `T_low = 1/3`, `T_high = 0.90`).
    pub fn standard() -> Self {
        Self {
            name: "standard".to_owned(),
            c_false_merge: 20.0,
            c_false_split: 6.0,
            c_defer: 2.0,
        }
    }

    /// Permissive low-stakes preset (`C_FM = 8`, `C_FS = 4`, `C_D = 2` -> `T_low = 0.50`, `T_high = 0.75`).
    pub fn casual() -> Self {
        Self {
            name: "casual".to_owned(),
            c_false_merge: 8.0,
            c_false_split: 4.0,
            c_defer: 2.0,
        }
    }

    /// Resolves one of the built-in named presets (`"critical"`, `"standard"`, `"casual"`).
    ///
    /// # Errors
    ///
    /// Returns [`CostProfileError::UnknownPreset`] if `preset` does not match a known profile.
    pub fn from_preset(preset: &str) -> Result<Self, CostProfileError> {
        match preset.trim().to_ascii_lowercase().as_str() {
            "critical" => Ok(Self::critical()),
            "standard" => Ok(Self::standard()),
            "casual" => Ok(Self::casual()),
            _ => Err(CostProfileError::UnknownPreset(preset.to_owned())),
        }
    }

    /// Validates that every cost component is finite and strictly positive.
    ///
    /// # Errors
    ///
    /// Returns [`CostProfileError::NonPositiveCost`] on zero, negative, or non-finite values.
    pub fn validate(&self) -> Result<(), CostProfileError> {
        let valid = |x: f64| x.is_finite() && x > 0.0;
        if valid(self.c_false_merge) && valid(self.c_false_split) && valid(self.c_defer) {
            Ok(())
        } else {
            Err(CostProfileError::NonPositiveCost {
                name: self.name.clone(),
            })
        }
    }
}

/// Closed-form decision cutoffs derived from [`CostProfile`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GateThresholds {
    /// Lower cutoff (`C_D / C_FS`, or `T*` when collapsed).
    pub t_low: f64,
    /// Upper cutoff (`1 - C_D / C_FM`, or `T*` when collapsed).
    pub t_high: f64,
    /// Whether high defer cost collapsed the 3-way gate into a 2-way decision.
    pub two_way_collapsed: bool,
    /// Exact 2-way Bayes threshold `C_FM / (C_FM + C_FS)`.
    pub collapse_threshold: f64,
}

/// Computes exact Bayes risk thresholds [`GateThresholds`] from `profile`.
pub fn compute_thresholds(profile: &CostProfile) -> GateThresholds {
    let raw_low = (profile.c_defer / profile.c_false_split).clamp(0.0, 1.0);
    let raw_high = (1.0 - profile.c_defer / profile.c_false_merge).clamp(0.0, 1.0);
    let collapse =
        (profile.c_false_merge / (profile.c_false_merge + profile.c_false_split)).clamp(0.0, 1.0);

    if raw_low < raw_high {
        GateThresholds {
            t_low: raw_low,
            t_high: raw_high,
            two_way_collapsed: false,
            collapse_threshold: collapse,
        }
    } else {
        GateThresholds {
            t_low: collapse,
            t_high: collapse,
            two_way_collapsed: true,
            collapse_threshold: collapse,
        }
    }
}

/// Computes expected Bayes risk `(risk_link, risk_defer, risk_spawn)` at match
/// probability `p`.
pub fn expected_risks(p: f64, profile: &CostProfile) -> (f64, f64, f64) {
    let prob = p.clamp(0.0, 1.0);
    let risk_link = (1.0 - prob) * profile.c_false_merge;
    let risk_defer = profile.c_defer;
    let risk_spawn = prob * profile.c_false_split;
    (risk_link, risk_defer, risk_spawn)
}

/// Evaluates the 3-way (or collapsed 2-way) Bayes risk gate for candidate
/// `best_candidate` with calibrated probability `calibrated_p`.
pub fn evaluate_gate(
    calibrated_p: f64,
    best_candidate: Option<EntityId>,
    profile: &CostProfile,
) -> (GateDecision, GateThresholds) {
    let thresholds = compute_thresholds(profile);
    let Some(candidate) = best_candidate else {
        return (GateDecision::SpawnNew, thresholds);
    };

    let decision = if thresholds.two_way_collapsed {
        if calibrated_p >= thresholds.collapse_threshold {
            GateDecision::Link {
                target_entity: candidate,
            }
        } else {
            GateDecision::SpawnNew
        }
    } else if calibrated_p >= thresholds.t_high {
        GateDecision::Link {
            target_entity: candidate,
        }
    } else if calibrated_p <= thresholds.t_low {
        GateDecision::SpawnNew
    } else {
        GateDecision::Defer {
            candidate_entity: Some(candidate),
        }
    };

    (decision, thresholds)
}

/// Pipeline stage that issued a resolution decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResolutionStage {
    /// Resolved deterministically from [`ExternalKey`](crate::mention::ExternalKey) / `EntityType` with zero scorer calls.
    Stage0ExternalKey,
    /// Resolved by the dual-graph similarity + calibrated 3-way Bayes gate.
    Stage1BayesGate,
    /// Explicitly merged via caller/operator action.
    ManualMerge,
    /// Materialized via reversible correlation-clustering split.
    ManualSplit,
}

/// Outcome of the 3-way gate for one mention.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum GateDecision {
    /// Merge mention onto an existing canonical entity.
    Link {
        /// Target canonical entity ID.
        target_entity: EntityId,
    },
    /// Hold mention in a provisional entity rather than risking a false merge.
    Defer {
        /// Closest provisional candidate entity, if one passed blocking.
        candidate_entity: Option<EntityId>,
    },
    /// Materialize a brand-new canonical entity.
    SpawnNew,
}

/// Closed-loop adjudication attached to a [`DecisionReceipt`] via
/// `record_feedback`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FeedbackOutcome {
    /// Ground truth label: `true` if the mention truly belonged to the candidate
    /// entity, `false` if they are distinct entities.
    pub true_same_entity: bool,
    /// Optional human or automated reviewer note.
    pub note: Option<String>,
}

/// Immutable audit receipt emitted for every entity-resolution decision.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionReceipt {
    /// Unique decision identifier inside `scope`.
    pub id: DecisionId,
    /// Multi-tenant scope.
    pub scope: ScopeId,
    /// Resolved or deferred mention ID.
    pub mention_id: MentionId,
    /// Highest-scoring candidate entity considered, if any.
    pub candidate_entity: Option<EntityId>,
    /// Pipeline stage responsible for the decision.
    pub stage: ResolutionStage,
    /// Uncalibrated score prior to Platt calibration (`1.0` for Stage 0 match).
    pub raw_probability: f64,
    /// Calibrated probability evaluated against `thresholds`.
    pub calibrated_probability: f64,
    /// Final 3-way gate action.
    pub decision: GateDecision,
    /// Exact cutoffs active when the decision was taken.
    pub thresholds: GateThresholds,
    /// Cost profile active when the decision was taken.
    pub cost_profile: CostProfile,
    /// Whether `PairScorer` was invoked (always `false` on Stage 0 fast-path).
    pub scorer_invoked: bool,
    /// UTC timestamp when the decision was recorded.
    pub timestamp: Timestamp,
    /// Optional post-hoc ground truth label.
    pub feedback: Option<FeedbackOutcome>,
}

/// Uniform probability bucket used to track Expected Calibration Error (`ECE`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationBin {
    /// Lower probability bound (inclusive).
    pub lower: f64,
    /// Upper probability bound (exclusive except on the final bin).
    pub upper: f64,
    /// Number of feedback-verified decisions falling in this bin.
    pub count: u64,
    /// Sum of predicted probabilities in this bin.
    pub sum_pred: f64,
    /// Sum of binary empirical match outcomes (`1.0` or `0.0`) in this bin.
    pub sum_correct: f64,
}

impl CalibrationBin {
    /// Creates an empty bin covering `[lower, upper)`.
    pub const fn new(lower: f64, upper: f64) -> Self {
        Self {
            lower,
            upper,
            count: 0,
            sum_pred: 0.0,
            sum_correct: 0.0,
        }
    }
}

/// Online Platt scaling and ECE tracking state persisted per [`ScopeId`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationState {
    /// Raw (uncalibrated) 10-bin ECE buckets.
    pub bins_raw: Vec<CalibrationBin>,
    /// Calibrated 10-bin ECE buckets under current `(temperature, bias)`.
    pub bins_calibrated: Vec<CalibrationBin>,
    /// Platt temperature (`> 0.0`, initialized to `1.0`).
    pub temperature: f64,
    /// Platt additive logit bias (initialized to `0.0`).
    pub bias: f64,
    /// Step size for online calibration updates.
    pub learning_rate: f64,
    /// Total number of feedback labels observed.
    pub total_feedback: u64,
    /// Count of confirmed false-merge errors (`Link` when `true_same_entity = false`).
    pub false_merges: u64,
    /// Count of confirmed false-split errors (`SpawnNew`/`Defer` when `true_same_entity = true`).
    pub false_splits: u64,
    /// Recent `(raw_probability, true_same_entity)` labels retained so calibrated
    /// bins stay synchronized as `(temperature, bias)` evolves.
    #[serde(default)]
    pub observations: Vec<(f64, bool)>,
}

impl Default for CalibrationState {
    fn default() -> Self {
        Self {
            bins_raw: empty_ten_bins(),
            bins_calibrated: empty_ten_bins(),
            temperature: 1.0,
            bias: 0.0,
            learning_rate: 0.45,
            total_feedback: 0,
            false_merges: 0,
            false_splits: 0,
            observations: Vec::new(),
        }
    }
}

impl CalibrationState {
    /// Applies Platt logit calibration `sigmoid((logit(raw_p) + bias) / temperature)`.
    pub fn calibrate(&self, raw_p: f64) -> f64 {
        let p = raw_p.clamp(1e-6, 1.0 - 1e-6);
        let logit = (p / (1.0 - p)).ln();
        let temp = self.temperature.max(0.15);
        sigmoid((logit + self.bias) / temp)
    }

    /// Computes Expected Calibration Error (`ECE`) on uncalibrated raw probabilities.
    pub fn raw_ece(&self) -> f64 {
        compute_ece_from_bins(&self.bins_raw)
    }

    /// Computes Expected Calibration Error (`ECE`) after current Platt calibration.
    pub fn calibrated_ece(&self) -> f64 {
        compute_ece_from_bins(&self.bins_calibrated)
    }

    /// Records closed-loop feedback on `receipt`, updates Platt parameters and
    /// ECE bins, and gently tightens asymmetric error costs when missteps occur.
    pub fn update(
        &mut self,
        receipt: &DecisionReceipt,
        outcome: &FeedbackOutcome,
        cost_profile: &mut CostProfile,
    ) {
        self.total_feedback = self.total_feedback.saturating_add(1);
        match (&receipt.decision, outcome.true_same_entity) {
            (GateDecision::Link { .. }, false) => {
                self.false_merges = self.false_merges.saturating_add(1);
                cost_profile.c_false_merge = (cost_profile.c_false_merge * 1.15).min(500.0);
            }
            (GateDecision::SpawnNew | GateDecision::Defer { .. }, true) => {
                self.false_splits = self.false_splits.saturating_add(1);
                cost_profile.c_false_split = (cost_profile.c_false_split * 1.10).min(200.0);
            }
            _ => {}
        }

        // Skip deterministic Stage 0 fast-path records from scorer calibration drift
        // unless the scorer actually ran or feedback explicitly flags an anomaly.
        if receipt.scorer_invoked || !outcome.true_same_entity {
            if self.observations.len() >= 1024 {
                self.observations.remove(0);
            }
            self.observations.push((
                receipt.raw_probability.clamp(1e-4, 1.0 - 1e-4),
                outcome.true_same_entity,
            ));
            add_to_bin(
                &mut self.bins_raw,
                receipt.raw_probability,
                outcome.true_same_entity,
            );
            self.fit_platt_parameters();
            self.rebuild_calibrated_bins();
        }
    }

    fn fit_platt_parameters(&mut self) {
        if self.observations.is_empty() {
            return;
        }
        // Fit bias and temperature jointly on stored observations using bounded
        // gradient steps on binary cross-entropy + tiny L2 prior toward (T=1, b=0).
        let lr = self.learning_rate;
        #[expect(clippy::cast_precision_loss)]
        let n = self.observations.len() as f64;
        for _ in 0..24 {
            let mut grad_b = 0.0;
            let mut grad_log_t = 0.0;
            let temp = self.temperature.max(0.15);
            for &(raw_p, y_bool) in &self.observations {
                let y = if y_bool { 1.0 } else { 0.0 };
                let p = raw_p.clamp(1e-4, 1.0 - 1e-4);
                let logit = (p / (1.0 - p)).ln();
                let z = (logit + self.bias) / temp;
                let pred = sigmoid(z);
                let err = pred - y;
                grad_b += err / temp;
                grad_log_t += -err * z;
            }
            let reg_b = 0.01 * self.bias;
            let reg_t = 0.02 * temp.ln();
            self.bias = (self.bias - lr * (grad_b / n + reg_b)).clamp(-4.0, 4.0);
            let next_log_t = (temp.ln() - 0.35 * lr * (grad_log_t / n + reg_t)).clamp(-0.7, 1.8);
            self.temperature = next_log_t.exp().clamp(0.45, 6.0);
        }
    }

    fn rebuild_calibrated_bins(&mut self) {
        self.bins_calibrated = empty_ten_bins();
        for &(raw_p, y_bool) in &self.observations {
            let cal_p = self.calibrate(raw_p);
            add_to_bin(&mut self.bins_calibrated, cal_p, y_bool);
        }
    }
}

/// Summary snapshot of gate calibration and active thresholds for a scope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationReport {
    /// Total feedback events ingested in this scope.
    pub total_feedback: u64,
    /// Uncalibrated Expected Calibration Error.
    pub raw_ece: f64,
    /// Post-calibration Expected Calibration Error.
    pub calibrated_ece: f64,
    /// Active Platt temperature.
    pub temperature: f64,
    /// Active Platt logit bias.
    pub bias: f64,
    /// Active asymmetric cost profile.
    pub cost_profile: CostProfile,
    /// Active Bayes risk thresholds.
    pub thresholds: GateThresholds,
}

fn empty_ten_bins() -> Vec<CalibrationBin> {
    (0..10)
        .map(|i| {
            let lower = f64::from(i) * 0.1;
            let upper = f64::from(i + 1) * 0.1;
            CalibrationBin::new(lower, upper)
        })
        .collect()
}

fn add_to_bin(bins: &mut [CalibrationBin], prob: f64, outcome: bool) {
    let p = prob.clamp(0.0, 1.0);
    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let idx = ((p * 10.0).floor() as usize).min(bins.len().saturating_sub(1));
    if let Some(bin) = bins.get_mut(idx) {
        bin.count = bin.count.saturating_add(1);
        bin.sum_pred += p;
        bin.sum_correct += if outcome { 1.0 } else { 0.0 };
    }
}

fn compute_ece_from_bins(bins: &[CalibrationBin]) -> f64 {
    let total: u64 = bins.iter().map(|b| b.count).sum();
    if total == 0 {
        return 0.0;
    }
    #[expect(clippy::cast_precision_loss)]
    let n = total as f64;
    let mut ece = 0.0;
    for bin in bins {
        if bin.count == 0 {
            continue;
        }
        #[expect(clippy::cast_precision_loss)]
        let count_f = bin.count as f64;
        let avg_conf = bin.sum_pred / count_f;
        let avg_acc = bin.sum_correct / count_f;
        ece += (count_f / n) * (avg_acc - avg_conf).abs();
    }
    ece
}

fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let ez = z.exp();
        ez / (1.0 + ez)
    }
}
