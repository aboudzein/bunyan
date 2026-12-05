//! Online `NO_REPLY` feedback calibration with Beta-Bernoulli shrinkage,
//! asymmetric false-negative penalties, and a high-stakes safety floor.
//!
//! Static salience thresholds drift immediately in production: one scheduled
//! poller might cry wolf fifty times a day (`NO_REPLY`), while another low-volume
//! alert channel is genuinely actionable every time.
//!
//! `bunyan-wake` calibrates each `(ScopeId, SourceKey)` online from closed-loop
//! outcomes:
//!
//! 1. **Beta-Bernoulli Posterior Action Rate:**
//!    ```text
//!    p = (alpha_0 + acted) / (alpha_0 + beta_0 + acted + no_reply)
//!    ```
//!    Shrinkage priors `(alpha_0, beta_0)` anchor cold-start sources safely
//!    while bounding `p` strictly inside `(0, 1)`.
//! 2. **Asymmetric Loss Threshold Offset:** Under false-negative penalty
//!    `lambda_FN >> lambda_FP` (missing a real urgent event costs far more than
//!    one unwanted wake), each `AckNoReply` nudges the threshold upward by
//!    `step * lambda_FP`, while an `AckMissedUrgency` pulls it back downward
//!    `lambda_FN / lambda_FP` times faster (`step * lambda_FN`).
//! 3. **Minimum-Stakes Safety Floor:** Even if a noisy source accumulates many
//!    `NO_REPLY` outcomes, high-stakes events (`V >= safety_floor_stakes`)
//!    clamp `effective_p >= safety_floor_p` and `effective_threshold_offset <= 0`
//!    so an emergency cannot be silenced by prior false alarms.

use serde::{Deserialize, Serialize};

use crate::lease::WakeOutcome;
use crate::signal::{ScopeId, SourceKey, Timestamp};

/// Tuning parameters governing online Beta-Bernoulli & threshold calibration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationConfig {
    /// Default Beta prior successes `alpha_0` when no prior probability is supplied (`2.0`).
    pub default_alpha_0: f64,
    /// Default Beta prior non-actions `beta_0` when no prior probability is supplied (`2.0`).
    pub default_beta_0: f64,
    /// Pseudo-count strength used to convert classification prior `p_cls` into `(alpha_0, beta_0)` (`4.0`).
    pub prior_strength: f64,
    /// False-positive penalty multiplier applied on [`WakeOutcome::AckNoReply`] (`1.0`).
    pub lambda_fp: f64,
    /// False-negative penalty multiplier applied on [`WakeOutcome::AckMissedUrgency`] (`5.0`).
    pub lambda_fn: f64,
    /// Base gradient step applied to `threshold_offset` on each feedback outcome (`0.25`).
    pub step_size: f64,
    /// Lower bound preventing negative threshold offset from running away (`-4.0`).
    pub min_threshold_offset: f64,
    /// Upper bound preventing positive threshold offset from muting indefinitely (`4.0`).
    pub max_threshold_offset: f64,
    /// Stakes `V` at or above which the high-stakes safety floor triggers (`15.0`).
    pub safety_floor_stakes: f64,
    /// Minimum action likelihood enforced when `V >= safety_floor_stakes` (`0.50`).
    pub safety_floor_p: f64,
}

impl Default for CalibrationConfig {
    fn default() -> Self {
        Self {
            default_alpha_0: 2.0,
            default_beta_0: 2.0,
            prior_strength: 4.0,
            lambda_fp: 1.0,
            lambda_fn: 5.0,
            step_size: 0.25,
            min_threshold_offset: -4.0,
            max_threshold_offset: 4.0,
            safety_floor_stakes: 15.0,
            safety_floor_p: 0.50,
        }
    }
}

/// Persistent calibration record for a single `(ScopeId, SourceKey)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SourceStats {
    /// Owning multi-tenant scope.
    pub scope: ScopeId,
    /// Emitter source identifier.
    pub source: SourceKey,
    /// Beta prior pseudo-successes (`> 0`).
    pub alpha_0: f64,
    /// Beta prior pseudo-non-actions (`> 0`).
    pub beta_0: f64,
    /// Observed wakes that produced real action (`AckActed`).
    pub acted: u64,
    /// Observed wakes where the agent returned `NO_REPLY` (`AckNoReply`).
    pub no_reply: u64,
    /// Post-hoc reported false negatives (`AckMissedUrgency`).
    pub missed_urgency: u64,
    /// Asymmetric additive shift applied to `WakeCost` during `VoC` evaluation.
    pub threshold_offset: f64,
    /// Timestamp of the most recent update.
    pub last_updated_at: Option<Timestamp>,
}

impl SourceStats {
    /// Initializes a source with a balanced `Beta(2, 2)` prior (`p = 0.50`).
    pub fn new(scope: impl Into<ScopeId>, source: impl Into<SourceKey>) -> Self {
        Self {
            scope: scope.into(),
            source: source.into(),
            alpha_0: 2.0,
            beta_0: 2.0,
            acted: 0,
            no_reply: 0,
            missed_urgency: 0,
            threshold_offset: 0.0,
            last_updated_at: None,
        }
    }

    /// Anchors a brand-new source's `Beta(alpha_0, beta_0)` prior around `p_cls`
    /// with total pseudo-count `prior_strength`.
    ///
    /// Clamps `p_cls` into `[0.05, 0.95]` so both `alpha_0` and `beta_0` stay
    /// strictly positive.
    pub fn from_prior_prob(
        scope: impl Into<ScopeId>,
        source: impl Into<SourceKey>,
        p_cls: f64,
        prior_strength: f64,
    ) -> Self {
        let p = if p_cls.is_finite() {
            p_cls.clamp(0.05, 0.95)
        } else {
            0.50
        };
        let strength = if prior_strength.is_finite() {
            prior_strength.max(0.5)
        } else {
            4.0
        };
        Self {
            scope: scope.into(),
            source: source.into(),
            alpha_0: strength * p,
            beta_0: strength * (1.0 - p),
            acted: 0,
            no_reply: 0,
            missed_urgency: 0,
            threshold_offset: 0.0,
            last_updated_at: None,
        }
    }

    /// Posterior Beta-Bernoulli probability `E[p | data] = (alpha_0 + acted) / (alpha_0 + beta_0 + acted + no_reply)`.
    ///
    /// Strictly inside `(0.0, 1.0)` for all valid counts.
    pub fn posterior_p(&self) -> f64 {
        let a = self.alpha_0.max(1e-6);
        let b = self.beta_0.max(1e-6);
        #[allow(clippy::cast_precision_loss)]
        let acted = self.acted as f64;
        #[allow(clippy::cast_precision_loss)]
        let no_reply = self.no_reply as f64;
        (a + acted) / (a + b + acted + no_reply)
    }
}

/// Calibrated `VoC` parameters after optionally applying the high-stakes safety floor.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CalibratedParams {
    /// Unclamped Beta-Bernoulli posterior action probability.
    pub posterior_p: f64,
    /// Action probability passed into `VoC` math (lifted by safety floor if needed).
    pub effective_p: f64,
    /// Stored asymmetric threshold offset.
    pub raw_threshold_offset: f64,
    /// Offset actually added to `WakeCost` (capped at `<= 0.0` for high-stakes signals).
    pub effective_threshold_offset: f64,
    /// `true` when the minimum-stakes safety floor overrode historical `NO_REPLY` damping.
    pub safety_floor_applied: bool,
}

/// Computes effective calibrated parameters for `stats` given current signal stakes `V`.
pub fn effective_parameters(
    stats: &SourceStats,
    expected_stakes: f64,
    cfg: &CalibrationConfig,
) -> CalibratedParams {
    let raw_p = stats.posterior_p();
    let raw_offset = stats.threshold_offset;

    if expected_stakes >= cfg.safety_floor_stakes {
        let floor_p = cfg.safety_floor_p.clamp(0.05, 0.99);
        let eff_p = raw_p.max(floor_p);
        let eff_offset = raw_offset.min(0.0);
        let clamped = (eff_p > raw_p) || (eff_offset < raw_offset);
        CalibratedParams {
            posterior_p: raw_p,
            effective_p: eff_p,
            raw_threshold_offset: raw_offset,
            effective_threshold_offset: eff_offset,
            safety_floor_applied: clamped,
        }
    } else {
        CalibratedParams {
            posterior_p: raw_p,
            effective_p: raw_p,
            raw_threshold_offset: raw_offset,
            effective_threshold_offset: raw_offset,
            safety_floor_applied: false,
        }
    }
}

/// Applies one closed-loop [`WakeOutcome`] to `stats` using asymmetric FN/FP updates.
pub fn record_outcome(
    stats: &mut SourceStats,
    outcome: WakeOutcome,
    cfg: &CalibrationConfig,
    at: Timestamp,
) {
    match outcome {
        WakeOutcome::AckActed => {
            stats.acted = stats.acted.saturating_add(1);
        }
        WakeOutcome::AckNoReply => {
            stats.no_reply = stats.no_reply.saturating_add(1);
            let next = stats.threshold_offset + cfg.step_size * cfg.lambda_fp;
            stats.threshold_offset = next.clamp(cfg.min_threshold_offset, cfg.max_threshold_offset);
        }
        WakeOutcome::AckMissedUrgency => {
            stats.missed_urgency = stats.missed_urgency.saturating_add(1);
            let next = stats.threshold_offset - cfg.step_size * cfg.lambda_fn;
            stats.threshold_offset = next.clamp(cfg.min_threshold_offset, cfg.max_threshold_offset);
        }
    }
    stats.last_updated_at = Some(at);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn beta_posterior_and_asymmetric_update_match_worked_example() {
        let cfg = CalibrationConfig::default();
        let t = Timestamp::from_ymd_hms(2026, 12, 5, 16, 0, 0);
        let mut stats = SourceStats::new("demo", "timer:inbox-poller");
        assert!((stats.posterior_p() - 0.50).abs() < 1e-12);

        record_outcome(&mut stats, WakeOutcome::AckNoReply, &cfg, t);
        assert!((stats.posterior_p() - 0.40).abs() < 1e-12);
        assert!((stats.threshold_offset - 0.25).abs() < 1e-12);

        for i in 1..6 {
            record_outcome(&mut stats, WakeOutcome::AckNoReply, &cfg, t.plus_minutes(i));
        }
        assert!((stats.posterior_p() - 0.20).abs() < 1e-12);
        assert!((stats.threshold_offset - 1.50).abs() < 1e-12);

        for i in 6..8 {
            record_outcome(&mut stats, WakeOutcome::AckNoReply, &cfg, t.plus_minutes(i));
        }
        assert!((stats.posterior_p() - (2.0 / 12.0)).abs() < 1e-12);
        assert!((stats.threshold_offset - 2.00).abs() < 1e-12);

        record_outcome(
            &mut stats,
            WakeOutcome::AckMissedUrgency,
            &cfg,
            t.plus_hours(1),
        );
        assert!((stats.threshold_offset - 0.75).abs() < 1e-12);

        let safe = effective_parameters(&stats, 21.0, &cfg);
        assert!(safe.safety_floor_applied);
        assert!((safe.effective_p - 0.50).abs() < 1e-12);
        assert!(safe.effective_threshold_offset.abs() < 1e-12);
    }
}
