//! Fitting the wake-cost constants from labelled decisions.
//!
//! [`crate::voc`] wakes when `benefit >= WakeCost + offset`, with
//! `WakeCost = base + (runtime terms) + quiet_hours_penalty`. The runtime terms
//! (bloat, congestion, warm cache) are measured; `base_cost` and
//! `quiet_hours_penalty` are guesses until outcomes say otherwise.
//!
//! A host running in **shadow mode** keeps, per would-be wake, the benefit the
//! engine computed, the measured part of the cost, and what the real agent did
//! with that wake (`acted`, or `NO_REPLY`). This module picks the constants
//! that minimise the asymmetric loss on those samples:
//!
//! ```text
//! loss(t) = λ_FP · #{wake, NO_REPLY} + λ_FN · #{no wake, acted}
//! wake_i(t) ⇔ margin_i ≥ t,   margin_i = benefit_i − measured_cost_i
//! ```
//!
//! `loss` only changes where `t` crosses a sample's margin, so one sort and a
//! sweep finds the exact minimiser in `O(n log n)`; ties go to the larger `t`
//! (fewer wakes). `base_cost` is fitted on daytime samples, then
//! `quiet_hours_penalty` on quiet-hours samples with that base held fixed.
//!
//! Every report carries two references: waking on everything (what the host
//! does today), and an equal-budget random gate that wakes as often as the fit
//! but at random (**Diei 2026**: a fixed gate can do no better than that). A
//! fit is only worth switching to if its precision clearly beats the random
//! gate's, which is the base rate.

use serde::{Deserialize, Serialize};

/// One labelled would-be wake.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FitSample {
    /// Expected benefit the engine computed (`p · DelayLoss`, or a bucket's potential).
    pub benefit: f64,
    /// The measured part of the cost: everything but `base_cost` and the quiet-hours penalty
    /// (bloat + congestion − warm cache), plus the source's threshold offset.
    pub measured_cost: f64,
    /// Whether it arrived in quiet hours.
    pub quiet: bool,
    /// Whether the real wake led to action (a reply, a tool call) rather than `NO_REPLY`.
    pub acted: bool,
}

/// Loss weights and bounds for [`fit_cost_constants`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FitConfig {
    /// Weight of a wake that ended `NO_REPLY` (`1.0`).
    pub lambda_fp: f64,
    /// Weight of a skipped wake that would have acted (`5.0`, as in calibration).
    pub lambda_fn: f64,
    /// Smallest `base_cost` returned (`0.1`).
    pub min_base_cost: f64,
    /// Largest `base_cost` returned (`50.0`).
    pub max_base_cost: f64,
    /// Largest `quiet_hours_penalty` returned (`100.0`).
    pub max_quiet_penalty: f64,
    /// Fewest samples a subset needs before its constant is fitted (`20`).
    pub min_samples: usize,
}

impl Default for FitConfig {
    fn default() -> Self {
        Self {
            lambda_fp: 1.0,
            lambda_fn: 5.0,
            min_base_cost: 0.1,
            max_base_cost: 50.0,
            max_quiet_penalty: 100.0,
            min_samples: 20,
        }
    }
}

/// Counts of a gate's verdicts against the labels.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Confusion {
    /// Woke, and the wake acted.
    pub true_wakes: u64,
    /// Woke, and the wake ended `NO_REPLY`.
    pub wasted_wakes: u64,
    /// Skipped a wake that would have acted.
    pub missed: u64,
    /// Skipped a wake that would have ended `NO_REPLY`.
    pub saved: u64,
}

impl Confusion {
    /// Samples counted.
    #[must_use]
    pub const fn total(&self) -> u64 {
        self.true_wakes + self.wasted_wakes + self.missed + self.saved
    }

    /// Wakes made.
    #[must_use]
    pub const fn wakes(&self) -> u64 {
        self.true_wakes + self.wasted_wakes
    }

    /// Share of wakes that acted (`None` without wakes).
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn precision(&self) -> Option<f64> {
        let w = self.wakes();
        (w > 0).then(|| self.true_wakes as f64 / w as f64)
    }

    /// Share of acting wakes kept (`None` without any).
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn recall(&self) -> Option<f64> {
        let a = self.true_wakes + self.missed;
        (a > 0).then(|| self.true_wakes as f64 / a as f64)
    }

    /// Share of samples woken (`None` without samples).
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn wake_rate(&self) -> Option<f64> {
        let n = self.total();
        (n > 0).then(|| self.wakes() as f64 / n as f64)
    }

    /// `λ_FP · wasted + λ_FN · missed`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn loss(&self, weight_wasted: f64, weight_missed: f64) -> f64 {
        weight_wasted * self.wasted_wakes as f64 + weight_missed * self.missed as f64
    }

    fn add(&mut self, woke: bool, acted: bool) {
        match (woke, acted) {
            (true, true) => self.true_wakes += 1,
            (true, false) => self.wasted_wakes += 1,
            (false, true) => self.missed += 1,
            (false, false) => self.saved += 1,
        }
    }

    fn merged(self, other: Self) -> Self {
        Self {
            true_wakes: self.true_wakes + other.true_wakes,
            wasted_wakes: self.wasted_wakes + other.wasted_wakes,
            missed: self.missed + other.missed,
            saved: self.saved + other.saved,
        }
    }
}

/// The equal-budget random gate: as many wakes as the fit, chosen at random.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RandomBaseline {
    /// Expected precision: the base rate of acting wakes.
    pub precision: f64,
    /// Expected recall: the share of samples woken.
    pub recall: f64,
    /// Expected loss at the fit's weights.
    pub expected_loss: f64,
}

/// What [`fit_cost_constants`] found.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FitReport {
    /// Fitted `base_cost` (`None`: too few daytime samples, keep the current one).
    pub base_cost: Option<f64>,
    /// Fitted `quiet_hours_penalty` (`None`: too few quiet-hours samples).
    pub quiet_hours_penalty: Option<f64>,
    /// The fitted gate on every sample (current constants where a fit was skipped).
    pub fitted: Confusion,
    /// Waking on everything, as a host without a gate does.
    pub wake_all: Confusion,
    /// The gate with the constants it ran with.
    pub current: Confusion,
    /// An equal-budget random gate.
    pub random: RandomBaseline,
    /// Loss of the fitted gate.
    pub fitted_loss: f64,
    /// Loss of the current constants.
    pub current_loss: f64,
}

/// Fits `base_cost` (daytime) then `quiet_hours_penalty` (quiet hours) to `samples`,
/// reporting the fitted gate next to the current constants, waking on everything,
/// and an equal-budget random gate.
#[must_use]
pub fn fit_cost_constants(
    samples: &[FitSample],
    current_base_cost: f64,
    current_quiet_penalty: f64,
    cfg: &FitConfig,
) -> FitReport {
    let day: Vec<(f64, bool)> = samples
        .iter()
        .filter(|s| !s.quiet)
        .map(|s| (s.benefit - s.measured_cost, s.acted))
        .collect();
    let base_cost = (day.len() >= cfg.min_samples).then(|| {
        best_threshold(&day, cfg.lambda_fp, cfg.lambda_fn)
            .clamp(cfg.min_base_cost, cfg.max_base_cost)
    });
    let base = base_cost.unwrap_or(current_base_cost);

    let quiet: Vec<(f64, bool)> = samples
        .iter()
        .filter(|s| s.quiet)
        .map(|s| (s.benefit - s.measured_cost - base, s.acted))
        .collect();
    let quiet_hours_penalty = (quiet.len() >= cfg.min_samples).then(|| {
        best_threshold(&quiet, cfg.lambda_fp, cfg.lambda_fn).clamp(0.0, cfg.max_quiet_penalty)
    });
    let penalty = quiet_hours_penalty.unwrap_or(current_quiet_penalty);

    let fitted = confusion(samples, base, penalty);
    let current = confusion(samples, current_base_cost, current_quiet_penalty);
    let wake_all = samples.iter().fold(Confusion::default(), |mut c, s| {
        c.add(true, s.acted);
        c
    });
    let random = random_baseline(&wake_all, fitted.wakes(), cfg);

    FitReport {
        base_cost,
        quiet_hours_penalty,
        fitted_loss: fitted.loss(cfg.lambda_fp, cfg.lambda_fn),
        current_loss: current.loss(cfg.lambda_fp, cfg.lambda_fn),
        fitted,
        wake_all,
        current,
        random,
    }
}

/// The gate's verdicts on `samples` with `base_cost` and `quiet_penalty`.
#[must_use]
pub fn confusion(samples: &[FitSample], base_cost: f64, quiet_penalty: f64) -> Confusion {
    let mut day = Confusion::default();
    let mut night = Confusion::default();
    for s in samples {
        let cost = s.measured_cost + base_cost + if s.quiet { quiet_penalty } else { 0.0 };
        let woke = s.benefit >= cost;
        if s.quiet {
            night.add(woke, s.acted);
        } else {
            day.add(woke, s.acted);
        }
    }
    day.merged(night)
}

/// The threshold `t` minimising `λ_FP · #{m ≥ t, ¬acted} + λ_FN · #{m < t, acted}`
/// over `(margin, acted)` pairs (`weight_wasted = λ_FP`, `weight_missed = λ_FN`); ties to the larger `t`. Returned halfway between
/// the last woken margin and the next one, so it generalises to unseen margins.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn best_threshold(margins: &[(f64, bool)], weight_wasted: f64, weight_missed: f64) -> f64 {
    let mut sorted: Vec<(f64, bool)> = margins
        .iter()
        .copied()
        .filter(|(m, _)| m.is_finite())
        .collect();
    if sorted.is_empty() {
        return 0.0;
    }
    sorted.sort_by(|a, b| b.0.total_cmp(&a.0));
    let acted_total = sorted.iter().filter(|(_, a)| *a).count() as f64;

    // t above every margin: nothing wakes, every acted sample is missed.
    let mut best_loss = weight_missed * acted_total;
    let mut best_t = sorted[0].0 + 1.0;
    let mut wasted = 0.0;
    let mut kept = 0.0;
    let mut i = 0;
    while i < sorted.len() {
        // Wake every sample with this margin at once (equal margins share a verdict).
        let m = sorted[i].0;
        while i < sorted.len() && sorted[i].0.total_cmp(&m).is_eq() {
            if sorted[i].1 {
                kept += 1.0;
            } else {
                wasted += 1.0;
            }
            i += 1;
        }
        let loss = weight_wasted * wasted + weight_missed * (acted_total - kept);
        if loss < best_loss - 1e-12 {
            best_loss = loss;
            best_t = match sorted.get(i) {
                Some((next, _)) => f64::midpoint(m, *next),
                None => m - 1.0,
            };
        }
    }
    best_t
}

#[allow(clippy::cast_precision_loss)]
fn random_baseline(all: &Confusion, wakes: u64, cfg: &FitConfig) -> RandomBaseline {
    let n = all.total() as f64;
    if n <= 0.0 {
        return RandomBaseline {
            precision: 0.0,
            recall: 0.0,
            expected_loss: 0.0,
        };
    }
    let acted = all.true_wakes as f64;
    let base_rate = acted / n;
    let share = wakes as f64 / n;
    let k = wakes as f64;
    RandomBaseline {
        precision: base_rate,
        recall: share,
        expected_loss: cfg.lambda_fp * k * (1.0 - base_rate)
            + cfg.lambda_fn * acted * (1.0 - share),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(benefit: f64, acted: bool) -> FitSample {
        FitSample {
            benefit,
            measured_cost: 0.0,
            quiet: false,
            acted,
        }
    }

    #[test]
    fn threshold_separates_a_clean_split() {
        let margins = [
            (9.0, true),
            (8.0, true),
            (7.0, true),
            (3.0, false),
            (2.0, false),
            (1.0, false),
        ];
        let t = best_threshold(&margins, 1.0, 5.0);
        assert!((t - 5.0).abs() < 1e-12, "t = {t}");
    }

    #[test]
    fn asymmetric_weights_keep_a_lone_acted_sample() {
        // One acted sample hides among three wasted ones at a low margin: with
        // λ_FN = 5 it is worth three wasted wakes to keep it.
        let margins = [
            (9.0, true),
            (2.0, false),
            (2.0, false),
            (2.0, true),
            (1.0, false),
        ];
        let t5 = best_threshold(&margins, 1.0, 5.0);
        assert!(t5 <= 2.0 && t5 > 1.0, "t = {t5}");
        let t1 = best_threshold(&margins, 1.0, 1.0);
        assert!(t1 > 2.0, "t = {t1}");
    }

    #[test]
    fn fit_beats_wake_all_and_random_on_separable_samples() {
        let mut samples = Vec::new();
        for i in 0..60 {
            let acted = i % 3 == 0;
            let benefit = if acted {
                6.0 + f64::from(i % 5)
            } else {
                1.0 + f64::from(i % 4) * 0.5
            };
            samples.push(sample(benefit, acted));
        }
        let report = fit_cost_constants(&samples, 2.0, 12.0, &FitConfig::default());
        let base = report.base_cost.expect("enough samples");
        assert!(base > 2.5 && base < 6.0, "base = {base}");
        assert_eq!(report.fitted.missed, 0);
        assert_eq!(report.fitted.wasted_wakes, 0);
        assert_eq!(report.wake_all.wakes(), 60);
        assert!(report.fitted_loss < report.current_loss);
        assert!(report.fitted.precision().expect("wakes") > report.random.precision);
        assert!(report.quiet_hours_penalty.is_none());
    }

    #[test]
    fn quiet_penalty_is_fitted_on_top_of_the_base() {
        let mut samples = Vec::new();
        for i in 0..40 {
            samples.push(sample(if i % 2 == 0 { 8.0 } else { 1.0 }, i % 2 == 0));
            samples.push(FitSample {
                benefit: if i % 4 == 0 { 20.0 } else { 8.0 },
                measured_cost: 0.0,
                quiet: true,
                acted: i % 4 == 0,
            });
        }
        let report = fit_cost_constants(&samples, 2.0, 12.0, &FitConfig::default());
        let base = report.base_cost.expect("day fit");
        let penalty = report.quiet_hours_penalty.expect("night fit");
        assert!(base + penalty > 8.0 && base + penalty <= 20.0);
        assert_eq!(report.fitted.wasted_wakes, 0);
        assert_eq!(report.fitted.missed, 0);
    }

    #[test]
    fn too_few_samples_keep_the_current_constants() {
        let samples = [sample(5.0, true), sample(1.0, false)];
        let report = fit_cost_constants(&samples, 2.0, 12.0, &FitConfig::default());
        assert!(report.base_cost.is_none());
        assert_eq!(report.fitted, report.current);
    }
}
