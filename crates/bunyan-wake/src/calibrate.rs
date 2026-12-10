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
//! 4. **Forgetting ([`ForgettingConfig`], opt-in):** plain Beta counts never
//!    decay, so a source that changed (a poller that now carries real alerts, a
//!    chat that went quiet) is judged by its whole past. With a half-life `h`,
//!    every update first discounts the counts and the threshold offset by
//!    `w = 2^(-dt / h)` (the closed-form half-life step for Beta beliefs of
//!    **Movellan et al. 2026**, BRAG), and reads apply the same discount up to
//!    the read time ([`effective_parameters_at`]).
//! 5. **Source-change detection (opt-in):** a two-sided Bernoulli
//!    likelihood-ratio CUSUM (**Page 1954**; change-aware retirement as in
//!    **Zhou et al. 2026**) tests each outcome against the source's predicted
//!    rate `p0` versus `p0 ± shift`. When either statistic crosses `h_cusum`,
//!    the source's weighted evidence is cut to `reset_keep` of itself and its
//!    threshold offset is cleared, so the new regime is learned in a few events
//!    instead of being outvoted by the old one.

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
    /// Half-life forgetting and change detection; `None` keeps the classic never-forgetting counts.
    #[serde(default)]
    pub forgetting: Option<ForgettingConfig>,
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
            forgetting: None,
        }
    }
}

impl CalibrationConfig {
    /// The defaults with forgetting and change detection on ([`ForgettingConfig::default`]).
    #[must_use]
    pub fn adaptive() -> Self {
        Self {
            forgetting: Some(ForgettingConfig::default()),
            ..Self::default()
        }
    }
}

/// Half-life forgetting and CUSUM source-change detection for [`SourceStats`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ForgettingConfig {
    /// Half-life of evidence in seconds (`604_800` = 7 days); `<= 0` disables decay.
    pub half_life_secs: f64,
    /// Rate shift the CUSUM looks for, in probability (`0.25`).
    pub cusum_shift: f64,
    /// CUSUM alarm level in nats (`4.0`); `<= 0` disables change detection.
    pub cusum_threshold: f64,
    /// Share of weighted evidence kept after a detected change (`0.1`).
    pub reset_keep: f64,
    /// Weighted outcomes a source needs before the CUSUM runs (`8.0`): a fresh
    /// source settling away from its prior is learning, not changing.
    #[serde(default = "default_min_evidence")]
    pub min_evidence: f64,
}

const fn default_min_evidence() -> f64 {
    8.0
}

impl Default for ForgettingConfig {
    fn default() -> Self {
        Self {
            half_life_secs: 7.0 * 86_400.0,
            cusum_shift: 0.25,
            cusum_threshold: 4.0,
            reset_keep: 0.1,
            min_evidence: default_min_evidence(),
        }
    }
}

impl ForgettingConfig {
    /// The discount `w = 2^(-dt / h)` for `dt` seconds of age (`1.0` when decay is off).
    #[must_use]
    pub fn discount(&self, dt_secs: f64) -> f64 {
        if !(self.half_life_secs.is_finite() && self.half_life_secs > 0.0) {
            return 1.0;
        }
        let dt = if dt_secs.is_finite() {
            dt_secs.max(0.0)
        } else {
            0.0
        };
        (-dt / self.half_life_secs).exp2()
    }
}

/// Forgetting and change-detection state of a source (all zero for a fresh one).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct DriftState {
    /// Whether the weighted counts were seeded from the raw counts yet.
    pub seeded: bool,
    /// Discounted `acted` evidence as of `last_updated_at`.
    pub weighted_acted: f64,
    /// Discounted `no_reply` evidence as of `last_updated_at`.
    pub weighted_no_reply: f64,
    /// Upward CUSUM statistic (nats): the source acts more often than predicted.
    pub cusum_up: f64,
    /// Downward CUSUM statistic (nats): the source acts less often than predicted.
    pub cusum_down: f64,
    /// Changes detected so far.
    pub change_points: u64,
    /// When the last change was detected.
    pub last_change_at: Option<Timestamp>,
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
    /// Forgetting and change-detection state (used only with [`ForgettingConfig`]).
    #[serde(default)]
    pub drift: DriftState,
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
            drift: DriftState::default(),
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
            drift: DriftState::default(),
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

    /// Posterior action rate at `now` under `forgetting`: the weighted counts as
    /// of the last update, discounted by the time since, over the same prior.
    pub fn posterior_p_at(&self, forgetting: &ForgettingConfig, now: Timestamp) -> f64 {
        let (wa, wn) = self.weighted_counts();
        let w = forgetting.discount(self.age_secs(now));
        let a = self.alpha_0.max(1e-6);
        let b = self.beta_0.max(1e-6);
        (a + w * wa) / (a + b + w * (wa + wn))
    }

    /// The weighted counts, seeded from the raw counts for records kept before forgetting.
    fn weighted_counts(&self) -> (f64, f64) {
        if self.drift.seeded {
            (self.drift.weighted_acted, self.drift.weighted_no_reply)
        } else {
            #[allow(clippy::cast_precision_loss)]
            (self.acted as f64, self.no_reply as f64)
        }
    }

    #[allow(clippy::cast_precision_loss)]
    fn age_secs(&self, now: Timestamp) -> f64 {
        self.last_updated_at
            .map_or(0.0, |last| now.elapsed_secs_since(last).max(0) as f64)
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

/// Computes effective calibrated parameters for `stats` given current signal stakes `V`,
/// as of the source's last update (no read-time forgetting).
pub fn effective_parameters(
    stats: &SourceStats,
    expected_stakes: f64,
    cfg: &CalibrationConfig,
) -> CalibratedParams {
    let at = stats
        .last_updated_at
        .unwrap_or(Timestamp::from_unix_secs(0));
    effective_parameters_at(stats, expected_stakes, cfg, at)
}

/// [`effective_parameters`] read at `now`: with [`ForgettingConfig`], the posterior
/// and the threshold offset are discounted by the time since the last update.
pub fn effective_parameters_at(
    stats: &SourceStats,
    expected_stakes: f64,
    cfg: &CalibrationConfig,
    now: Timestamp,
) -> CalibratedParams {
    let (raw_p, raw_offset) = match &cfg.forgetting {
        Some(f) if stats.last_updated_at.is_some() => (
            stats.posterior_p_at(f, now),
            stats.threshold_offset * f.discount(stats.age_secs(now)),
        ),
        Some(f) => (stats.posterior_p_at(f, now), stats.threshold_offset),
        None => (stats.posterior_p(), stats.threshold_offset),
    };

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
    if let Some(forgetting) = &cfg.forgetting {
        forget_and_watch(stats, outcome, forgetting, at);
    }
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

/// The forgetting half of [`record_outcome`]: discount the evidence and the offset
/// to `at`, run the CUSUM on this outcome against the predicted rate, reset on an
/// alarm, then add the outcome to the weighted counts.
#[allow(clippy::many_single_char_names)] // the math names: w, wa, wn, x, f
fn forget_and_watch(
    stats: &mut SourceStats,
    outcome: WakeOutcome,
    f: &ForgettingConfig,
    at: Timestamp,
) {
    let (mut wa, mut wn) = stats.weighted_counts();
    let w = f.discount(stats.age_secs(at));
    wa *= w;
    wn *= w;
    stats.threshold_offset *= w;

    let x = match outcome {
        WakeOutcome::AckActed => Some(true),
        WakeOutcome::AckNoReply => Some(false),
        WakeOutcome::AckMissedUrgency => None,
    };
    if let Some(acted) = x
        && f.cusum_threshold > 0.0
        && wa + wn >= f.min_evidence
    {
        let a = stats.alpha_0.max(1e-6);
        let b = stats.beta_0.max(1e-6);
        let p0 = ((a + wa) / (a + b + wa + wn)).clamp(0.01, 0.99);
        let shift = if f.cusum_shift.is_finite() {
            f.cusum_shift.clamp(0.01, 0.98)
        } else {
            0.25
        };
        let llr = |p1: f64| {
            if acted {
                (p1 / p0).ln()
            } else {
                ((1.0 - p1) / (1.0 - p0)).ln()
            }
        };
        // A side whose alternative leaves (0.01, 0.99) has nothing left to detect.
        let up = p0 + shift;
        stats.drift.cusum_up = if up < 0.99 {
            (stats.drift.cusum_up + llr(up)).max(0.0)
        } else {
            0.0
        };
        let down = p0 - shift;
        stats.drift.cusum_down = if down > 0.01 {
            (stats.drift.cusum_down + llr(down)).max(0.0)
        } else {
            0.0
        };
        if stats.drift.cusum_up > f.cusum_threshold || stats.drift.cusum_down > f.cusum_threshold {
            let keep = if f.reset_keep.is_finite() {
                f.reset_keep.clamp(0.0, 1.0)
            } else {
                0.1
            };
            wa *= keep;
            wn *= keep;
            stats.threshold_offset = 0.0;
            stats.drift.cusum_up = 0.0;
            stats.drift.cusum_down = 0.0;
            stats.drift.change_points = stats.drift.change_points.saturating_add(1);
            stats.drift.last_change_at = Some(at);
        }
    }
    match x {
        Some(true) => wa += 1.0,
        Some(false) => wn += 1.0,
        None => {}
    }
    stats.drift.seeded = true;
    stats.drift.weighted_acted = wa;
    stats.drift.weighted_no_reply = wn;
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

    #[test]
    fn half_life_halves_old_evidence() {
        let mut cfg = CalibrationConfig::adaptive();
        if let Some(f) = cfg.forgetting.as_mut() {
            f.half_life_secs = 3_600.0;
            f.cusum_threshold = 0.0;
        }
        let t = Timestamp::from_ymd_hms(2026, 12, 5, 0, 0, 0);
        let mut stats = SourceStats::new("demo", "timer:poller");
        for i in 0..8 {
            record_outcome(&mut stats, WakeOutcome::AckNoReply, &cfg, t);
            assert_eq!(stats.no_reply, i + 1);
        }
        // Beta(2,2) + 8 no-replies at one instant: p = 2 / 12.
        let now = effective_parameters_at(&stats, 1.0, &cfg, t);
        assert!((now.posterior_p - 2.0 / 12.0).abs() < 1e-12);
        // One half-life later the 8 count as 4: p = 2 / 8.
        let later = effective_parameters_at(&stats, 1.0, &cfg, t.plus_hours(1));
        assert!((later.posterior_p - 0.25).abs() < 1e-12);
        // The offset (8 * 0.25 = 2.0) halves too.
        assert!((later.effective_threshold_offset - 1.0).abs() < 1e-12);
        // Without forgetting nothing moves.
        let classic = CalibrationConfig::default();
        let frozen = effective_parameters_at(&stats, 1.0, &classic, t.plus_hours(10));
        assert!((frozen.posterior_p - 2.0 / 12.0).abs() < 1e-12);
    }

    #[test]
    fn cusum_detects_a_source_that_started_mattering() {
        let cfg = CalibrationConfig::adaptive();
        let t = Timestamp::from_ymd_hms(2026, 12, 5, 0, 0, 0);
        let mut stats = SourceStats::new("demo", "chat:family");
        for i in 0..40 {
            record_outcome(&mut stats, WakeOutcome::AckNoReply, &cfg, t.plus_minutes(i));
        }
        assert_eq!(stats.drift.change_points, 0);
        let before = effective_parameters_at(&stats, 1.0, &cfg, t.plus_minutes(40)).posterior_p;
        assert!(before < 0.1);
        let mut detected_after = None;
        for i in 0..10 {
            record_outcome(
                &mut stats,
                WakeOutcome::AckActed,
                &cfg,
                t.plus_minutes(41 + i),
            );
            if stats.drift.change_points > 0 && detected_after.is_none() {
                detected_after = Some(i + 1);
            }
        }
        let n = detected_after.expect("the change is detected");
        assert!(n <= 3, "detected after {n} acted outcomes");
        let after = effective_parameters_at(&stats, 1.0, &cfg, t.plus_minutes(51)).posterior_p;
        assert!(after > 0.6, "posterior after the change: {after}");
        assert!(stats.threshold_offset.abs() < 1.0);
    }

    #[test]
    fn steady_source_raises_no_false_alarm() {
        let cfg = CalibrationConfig::adaptive();
        let t = Timestamp::from_ymd_hms(2026, 12, 5, 0, 0, 0);
        let mut stats = SourceStats::new("demo", "kind:check");
        // A steady 25% action rate, deterministic pattern.
        for i in 0..400_i64 {
            let outcome = if i % 4 == 0 {
                WakeOutcome::AckActed
            } else {
                WakeOutcome::AckNoReply
            };
            record_outcome(&mut stats, outcome, &cfg, t.plus_minutes(i * 10));
        }
        assert_eq!(stats.drift.change_points, 0);
        let p = effective_parameters_at(&stats, 1.0, &cfg, t.plus_minutes(4_000)).posterior_p;
        assert!((p - 0.25).abs() < 0.05, "p = {p}");
    }

    #[test]
    fn old_records_seed_weighted_counts_from_raw_counts() {
        let cfg = CalibrationConfig::adaptive();
        let t = Timestamp::from_ymd_hms(2026, 12, 5, 0, 0, 0);
        let mut stats = SourceStats::new("demo", "legacy");
        stats.acted = 6;
        stats.no_reply = 2;
        stats.last_updated_at = Some(t);
        let p = effective_parameters_at(&stats, 1.0, &cfg, t).posterior_p;
        assert!((p - 8.0 / 12.0).abs() < 1e-12);
        let json = r#"{"scope":"demo","source":"legacy","alpha_0":2.0,"beta_0":2.0,"acted":6,"no_reply":2,"missed_urgency":0,"threshold_offset":0.0,"last_updated_at":null}"#;
        let parsed: SourceStats = serde_json::from_str(json).expect("old record parses");
        assert!(!parsed.drift.seeded);
    }
}
