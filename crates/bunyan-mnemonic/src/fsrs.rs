//! Pure, stateless **FSRS-5** (Free Spaced Repetition Scheduler) DSR memory model.
//!
//! # Scientific Lineage
//!
//! This module implements **FSRS-5** (19 parameters, `w[0..=18]`), part of the
//! **DSR (Difficulty, Stability, Retrievability)** family of human memory models:
//!
//! - **DSR framework:** Piotr Woźniak (`SuperMemo`) decomposed memory into
//!   *Difficulty* (inherent complexity), *Stability* (time for recall probability
//!   to fall from `100%` to `90%`), and *Retrievability* (instantaneous recall
//!   probability).
//! - **FSRS optimization & stochastic shortest path formulation:** Jarrett Ye,
//!   Jingyong Su, and Yilong Cao, *"A Stochastic Shortest Path Algorithm for
//!   Optimizing Spaced Repetition Scheduling"*, **KDD 2022**.
//! - **Canonical FSRS-5 equations & default weights:** Open Spaced Repetition
//!   specification (`awesome-fsrs/wiki/The-Algorithm`, verified against
//!   `fsrs-rs` v1.4.2).
//!
//! # Why FSRS-5?
//!
//! Later revisions (FSRS-6 and FSRS-7) introduce trainable forgetting-curve
//! decay exponents and split short/long-term stabilities, which force iterative
//! root-finding to compute the next review interval. **FSRS-5** fixes the
//! power-law decay exponent at `DECAY = -0.5` while keeping FSRS-5's linear
//! difficulty damping, mean reversion toward `D_0(Easy)`, and same-day review
//! handling. That makes `next_interval` an exact closed-form inverse of
//! `retrievability`—ideal both for reading the math cleanly and for embedding in
//! deterministic schedulers without numerical solvers.
//!
//! # Zero I/O Guarantee
//!
//! Every function here is pure math over `f64`. It never reads clocks, touches
//! storage, or mutates external state.

use std::fmt;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Power-law forgetting curve exponent in FSRS-4.5 and FSRS-5 (`-0.5`).
///
/// Compared to an exponential curve, a power law (`-0.5`) decays more sharply
/// right after a review and flattens out into a heavier tail—matching empirical
/// human forgetting curves across millions of Anki review logs.
pub const DECAY: f64 = -0.5;

/// Normalization factor paired with [`DECAY`] (`19.0 / 81.0`).
///
/// Derived directly by solving `R(S, S) = (1 + FACTOR * 1)^(-0.5) = 0.9`:
///
/// ```text
/// FACTOR = 0.9^(1 / DECAY) - 1 = 0.9^(-2) - 1 = (100 / 81) - 1 = 19 / 81
/// ```
///
/// This locks **stability `S`** to an intuitive physical meaning: *`S` is the exact
/// number of days after a review when recall probability hits `90%`.*
pub const FACTOR: f64 = 19.0 / 81.0;

/// Lower bound for concept difficulty (`1.0`, easiest possible).
pub const MIN_DIFFICULTY: f64 = 1.0;

/// Upper bound for concept difficulty (`10.0`, hardest possible).
pub const MAX_DIFFICULTY: f64 = 10.0;

/// Lower bound for memory stability in days (`0.01` days ≈ 14.4 minutes).
pub const MIN_STABILITY: f64 = 0.01;

/// Upper bound for memory stability in days (`36_500.0` days ≈ 100 years).
pub const MAX_STABILITY: f64 = 36_500.0;

/// Default target probability of recall at the moment a review comes due (`0.90`).
pub const DEFAULT_DESIRED_RETENTION: f64 = 0.9;

/// Canonical FSRS-5 default parameter vector (`w[0..=18]`), trained on large-scale
/// human spaced-repetition logs by Open Spaced Repetition (`fsrs-rs` v1.4.2).
///
/// Parameter roles by index:
/// - `w[0..=3]`: Initial stability `S_0(G)` after first rating (`Again`, `Hard`, `Good`, `Easy`).
/// - `w[4..=7]`: Initial difficulty (`w[4]`, `w[5]`), difficulty step (`w[6]`), and mean-reversion weight (`w[7]`).
/// - `w[8..=10]`: Post-recall stability growth scale (`w[8]`), stability saturation (`w[9]`), and desirable-difficulty boost (`w[10]`).
/// - `w[11..=14]`: Post-lapse stability reset parameters after forgetting (`Rating::Again`).
/// - `w[15]`: Hard penalty multiplier (`< 1.0`).
/// - `w[16]`: Easy bonus multiplier (`> 1.0`).
/// - `w[17..=18]`: Same-day review stability adjustment (`elapsed_days < 1.0`).
pub const DEFAULT_WEIGHTS: [f64; 19] = [
    0.40255, 1.18385, 3.173, 15.69105, 7.1949, 0.5345, 1.4604, 0.0046, 1.54575, 0.1192, 1.01925,
    1.9395, 0.11, 0.29605, 2.2698, 0.2315, 2.9898, 0.51655, 0.6621,
];

/// Errors returned when validating inputs to the FSRS-5 scheduler.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum FsrsError {
    /// Elapsed days must be finite and non-negative (`elapsed_days >= 0.0`).
    #[error("elapsed_days must be finite and >= 0.0, got {0}")]
    InvalidElapsedDays(f64),

    /// Target retention probability must lie strictly inside `(0.0, 1.0)`.
    #[error("desired_retention must be finite and in (0.0, 1.0), got {0}")]
    InvalidDesiredRetention(f64),
}

/// Recall grade assigned during an active-recall review (`1..=4`).
///
/// The numeric values match FSRS's grade $G \in \{1, 2, 3, 4\}$.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum Rating {
    /// `G = 1` — Failed to recall the core mechanism or gave a broken explanation (lapse).
    Again = 1,
    /// `G = 2` — Recalled with high friction, hesitation, or partial missing nuance.
    Hard = 2,
    /// `G = 3` — Recalled clearly and accurately with normal effort.
    Good = 3,
    /// `G = 4` — Recalled effortlessly and immediately, including edge cases.
    Easy = 4,
}

impl Rating {
    /// Returns the canonical FSRS integer grade (`1..=4`).
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Returns the grade as an `f64` for arithmetic in FSRS update equations.
    pub const fn as_f64(self) -> f64 {
        match self {
            Self::Again => 1.0,
            Self::Hard => 2.0,
            Self::Good => 3.0,
            Self::Easy => 4.0,
        }
    }
}

impl fmt::Display for Rating {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Again => "Again",
            Self::Hard => "Hard",
            Self::Good => "Good",
            Self::Easy => "Easy",
        };
        f.write_str(label)
    }
}

/// Stored two-variable DSR memory state for one concept (`Difficulty` and `Stability`).
///
/// Notice that **Retrievability ($R$)** is *not* stored here: $R$ changes continuously
/// every second as time $t$ passes, so it is always computed on demand from
/// `(elapsed_days, stability)`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MemoryState {
    /// Inherent conceptual difficulty $D \in [1.0, 10.0]$.
    pub difficulty: f64,
    /// Memory stability $S$ in days (the interval at which $R = 0.90$).
    pub stability: f64,
}

/// Configuration for FSRS-5 scheduling: the 19 model weights and desired retention target.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Parameters {
    /// FSRS-5 weight vector (`w[0..=18]`).
    pub weights: [f64; 19],
    /// Target recall probability at review time (`0.90` by default).
    pub desired_retention: f64,
}

impl Default for Parameters {
    fn default() -> Self {
        Self {
            weights: DEFAULT_WEIGHTS,
            desired_retention: DEFAULT_DESIRED_RETENTION,
        }
    }
}

impl Parameters {
    /// Creates validated FSRS-5 parameters with custom weights and retention target.
    ///
    /// # Errors
    ///
    /// Returns [`FsrsError::InvalidDesiredRetention`] if `desired_retention` is not
    /// finite and strictly between `0.0` and `1.0`.
    pub fn new(weights: [f64; 19], desired_retention: f64) -> Result<Self, FsrsError> {
        if !desired_retention.is_finite() || desired_retention <= 0.0 || desired_retention >= 1.0 {
            return Err(FsrsError::InvalidDesiredRetention(desired_retention));
        }
        Ok(Self {
            weights,
            desired_retention,
        })
    }

    /// Returns default FSRS-5 weights tuned to a custom `desired_retention` in `(0.0, 1.0)`.
    ///
    /// # Errors
    ///
    /// Returns [`FsrsError::InvalidDesiredRetention`] if `desired_retention` is out of range.
    pub fn with_desired_retention(desired_retention: f64) -> Result<Self, FsrsError> {
        Self::new(DEFAULT_WEIGHTS, desired_retention)
    }
}

/// Result of applying one review to the FSRS-5 memory model.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ReviewOutcome {
    /// Updated `(difficulty, stability)` memory state after the review.
    pub state: MemoryState,
    /// Instantaneous recall probability immediately prior to this review (`1.0` when new).
    pub retrievability_before: f64,
    /// Days until recall probability decays to `desired_retention`.
    pub next_interval_days: f64,
    /// Ratio `state.stability / previous.stability` (`None` on the first review).
    pub stability_ratio: Option<f64>,
}

/// What-if preview of all four ratings (`Again`, `Hard`, `Good`, `Easy`) for UIs and learners.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RatingPreview {
    /// Outcome if rated [`Rating::Again`].
    pub again: ReviewOutcome,
    /// Outcome if rated [`Rating::Hard`].
    pub hard: ReviewOutcome,
    /// Outcome if rated [`Rating::Good`].
    pub good: ReviewOutcome,
    /// Outcome if rated [`Rating::Easy`].
    pub easy: ReviewOutcome,
}

/// Computes instantaneous **Retrievability ($R$)** after `elapsed_days` given `stability`.
///
/// # Intuition
///
/// Right after a successful recall (`t = 0`), recall probability is `1.0` (100%).
/// As days pass without review, probability slides down a fat-tailed power curve
/// whose timescale is set by `stability` ($S$). When `t == S`, recall probability
/// equals exactly `0.90`.
///
/// # Formula
///
/// ```text
/// R(t, S) = (1 + FACTOR * (t / S))^DECAY = (1 + (19 / 81) * (t / S))^(-0.5)
/// ```
///
/// # Why in Human Memory
///
/// Unlike an exponential curve that drops toward zero at a constant relative rate,
/// real human memories exhibit *Jost's law* / power-law forgetting: initial fade is
/// rapid, while memories that survive longer decay ever more slowly.
///
/// # Citation
///
/// Open Spaced Repetition, *FSRS-4.5 / FSRS-5 Power Forgetting Curve*;
/// Jarrett Ye et al., KDD 2022.
pub fn retrievability(elapsed_days: f64, stability: f64) -> f64 {
    if !elapsed_days.is_finite() || elapsed_days <= 0.0 {
        return 1.0;
    }
    if !stability.is_finite() || stability <= 0.0 {
        return 0.0;
    }
    (1.0 + FACTOR * (elapsed_days / stability)).powf(DECAY)
}

/// Inverts the power forgetting curve to find the next review interval in days.
///
/// # Intuition
///
/// Given a memory's current stability $S$ and the learner's target retention
/// floor $r$ (e.g. `0.90`), how many days can pass before $R(t, S)$ falls to $r$?
/// Raising `desired_retention` schedules reviews sooner; lowering it spaces them wider.
///
/// # Formula
///
/// ```text
/// I(r, S) = (S / FACTOR) * (r^(1 / DECAY) - 1) = (81 / 19) * S * (r^(-2) - 1)
/// ```
///
/// At `r = 0.90`, `(0.9^(-2) - 1) = 19 / 81`, so `I(0.90, S) = S` exactly.
///
/// # Why in Human Memory
///
/// Because FSRS separates the memory trace ($S$) from the scheduling policy ($r$),
/// changing `desired_retention` globally tunes review workload vs. retention without
/// invalidating any stored memory states.
///
/// # Citation
///
/// Open Spaced Repetition, *FSRS-4.5 / FSRS-5 Interval Formula*.
pub fn next_interval(stability: f64, desired_retention: f64) -> f64 {
    let s = stability.max(MIN_STABILITY);
    let r = desired_retention.clamp(1e-6, 1.0 - 1e-6);
    (s / FACTOR) * (r.powf(1.0 / DECAY) - 1.0)
}

/// Computes initial stability `S_0(G)` after a learner's very first encounter.
///
/// # Intuition
///
/// The first active-recall attempt already carries a strong signal: an idea grasped
/// effortlessly (`Easy`) starts with roughly two weeks of stability (`w[3] ≈ 15.69`
/// days), whereas one missed immediately (`Again`) needs reinforcement within half
/// a day (`w[0] ≈ 0.40` days).
///
/// # Formula
///
/// ```text
/// S_0(G) = w[G - 1]
/// ```
///
/// # Why in Human Memory
///
/// Prior background knowledge varies dramatically across concepts. Encoding the
/// initial rating directly into `S_0` avoids forcing obvious ideas through days of
/// trivial early repetitions.
///
/// # Citation
///
/// Open Spaced Repetition, *FSRS v4 / FSRS-5 Initial Stability*.
pub fn initial_stability(rating: Rating, weights: &[f64; 19]) -> f64 {
    let idx = usize::from(rating.as_u8() - 1);
    weights[idx].clamp(MIN_STABILITY, MAX_STABILITY)
}

/// Computes initial difficulty `D_0(G)` after a learner's very first encounter.
///
/// # Intuition
///
/// An initial lapse (`Again`) assigns difficulty `w[4]` (`≈ 7.19`), while
/// higher ratings drop difficulty exponentially—not linearly—so truly clear concepts
/// settle cleanly near the floor `1.0`.
///
/// # Formula
///
/// ```text
/// D_0(G) = clamp(w[4] - exp(w[5] * (G - 1)) + 1, 1.0, 10.0)
/// ```
///
/// Note that when `G = 1`, `exp(0) = 1`, so `D_0(Again) = w[4]` exactly.
///
/// # Why in Human Memory
///
/// FSRS-5 replaced FSRS-4's linear initial difficulty with an exponential mapping
/// after empirical fits on large review datasets showed diminishing difficulty drops
/// across `Hard -> Good -> Easy`.
///
/// # Citation
///
/// Open Spaced Repetition, *FSRS-5 Initial Difficulty* (`fsrs-rs` v1.4.2).
pub fn initial_difficulty(rating: Rating, weights: &[f64; 19]) -> f64 {
    let g = rating.as_f64();
    let d = weights[4] - (weights[5] * (g - 1.0)).exp() + 1.0;
    d.clamp(MIN_DIFFICULTY, MAX_DIFFICULTY)
}

/// Updates concept difficulty $D'$ after a subsequent review.
///
/// # Intuition
///
/// A rating of `Good` ($G = 3$) applies zero direct push ($\Delta D = 0$), `Again`
/// pushes difficulty up, and `Easy` pushes it down. Two guardrails keep difficulty
/// from getting trapped at `10.0` ("ease hell"):
/// 1. **Linear damping** scales upward/downward updates by `(10 - D) / 9`, shrinking
///    nudges as a concept nears `10.0`.
/// 2. **Mean reversion** gently pulls `D'` toward `D_0(Easy)` by fraction `w[7]`.
///
/// # Formula
///
/// ```text
/// delta_D = -w[6] * (G - 3)
/// D_damped = D + delta_D * ((10 - D) / 9)
/// D' = clamp(w[7] * D_0(4) + (1 - w[7]) * D_damped, 1.0, 10.0)
/// ```
///
/// # Why in Human Memory
///
/// Classical SM-2 punished every early slip permanently because its ease factor could
/// sink to `1.3` and never recover—trapping learners in "ease hell." Mean reversion
/// and linear damping allow a concept to become easy again once its underlying
/// intuition clicks.
///
/// # Citation
///
/// Open Spaced Repetition, *FSRS-5 Difficulty Update & Linear Damping* (`fsrs-rs` v1.4.2).
pub fn next_difficulty(difficulty: f64, rating: Rating, weights: &[f64; 19]) -> f64 {
    let g = rating.as_f64();
    let delta_d = -weights[6] * (g - 3.0);
    let damped = difficulty + delta_d * ((10.0 - difficulty) / 9.0);
    // FSRS-5 mean-reversion target is D_0(Easy) = w[4] - exp(3 * w[5]) + 1.
    let easy_target = weights[4] - (weights[5] * 3.0).exp() + 1.0;
    let reverted = weights[7] * easy_target + (1.0 - weights[7]) * damped;
    reverted.clamp(MIN_DIFFICULTY, MAX_DIFFICULTY)
}

/// Computes new stability $S'_r$ after a successful multi-day recall (`Hard`, `Good`, `Easy`).
///
/// # Intuition
///
/// Stability grows multiplicatively by a factor $S_{\text{inc}} \ge 1$. Four forces
/// govern how big that growth factor is:
/// - **Easier concepts grow faster:** $(11 - D)$ shrinks the multiplier for hard ideas.
/// - **Saturation:** $S^{-w_9}$ makes already-durable memories harder to boost by the
///   same relative multiple.
/// - **Desirable difficulty (spacing effect):** $e^{w_{10}(1 - R)} - 1$ rewards
///   recalling a concept *when it was close to fading* ($R$ low), and produces
///   almost zero growth if reviewed immediately at $R \approx 1$.
/// - **Grade modifiers:** `Hard` scales the gain by $w_{15} < 1$; `Easy` boosts it by $w_{16} > 1$.
///
/// # Formula
///
/// ```text
/// S'_r(D, S, R, G) = S * (1 + exp(w[8]) * (11 - D) * S^(-w[9])
///                           * (exp(w[10] * (1 - R)) - 1) * m_Hard * m_Easy)
/// ```
///
/// where `m_Hard = w[15]` if `G = 2` else `1`, and `m_Easy = w[16]` if `G = 4` else `1`.
///
/// # Why in Human Memory
///
/// This single equation formalizes **Bjork's desirable difficulty** and **Roediger
/// & Karpicke's testing effect**: effortless massed rereading ($R \approx 1$) yields
/// near-zero stability gain, whereas effortful retrieval right before forgetting ($R$
/// lower, still recalled) multiplies stability dramatically.
///
/// # Citation
///
/// Jarrett Ye et al., KDD 2022; Bjork & Bjork (2011); Open Spaced Repetition FSRS-4/5.
pub fn stability_after_recall(
    state: MemoryState,
    retrievability_before: f64,
    rating: Rating,
    weights: &[f64; 19],
) -> f64 {
    let hard_penalty = if rating == Rating::Hard {
        weights[15]
    } else {
        1.0
    };
    let easy_bonus = if rating == Rating::Easy {
        weights[16]
    } else {
        1.0
    };

    let growth = weights[8].exp()
        * (11.0 - state.difficulty)
        * state.stability.powf(-weights[9])
        * ((weights[10] * (1.0 - retrievability_before)).exp() - 1.0)
        * hard_penalty
        * easy_bonus;

    state.stability * (1.0 + growth)
}

/// Computes post-lapse stability $S'_f$ after forgetting (`Rating::Again`).
///
/// # Intuition
///
/// Forgetting a well-established concept does not wipe memory back to zero:
/// some residual trace survives (`(S + 1)^w_13 - 1`), discounted by concept
/// difficulty (`D^-w_12`), and partially cushioned if it was overdue (`e^(w_14 * (1 - R))`).
/// The result is strictly capped at `state.stability` so a lapse can never raise stability.
///
/// # Formula
///
/// ```text
/// S'_f(D, S, R) = min(S, w[11] * D^(-w[12]) * ((S + 1)^w[13] - 1) * exp(w[14] * (1 - R)))
/// ```
///
/// # Why in Human Memory
///
/// Ebbinghaus's *savings in relearning* showed that forgotten material is relearned
/// far faster than brand-new material. Resetting stability completely to `S_0(1)`
/// wastes prior consolidation; the post-lapse power law preserves partial credit
/// proportional to prior stability while still demanding prompt relearning.
///
/// # Citation
///
/// Open Spaced Repetition, *FSRS v4 / FSRS-5 Post-Lapse Stability* (`fsrs-rs` v1.4.2).
pub fn stability_after_lapse(
    state: MemoryState,
    retrievability_before: f64,
    weights: &[f64; 19],
) -> f64 {
    let candidate = weights[11]
        * state.difficulty.powf(-weights[12])
        * ((state.stability + 1.0).powf(weights[13]) - 1.0)
        * (weights[14] * (1.0 - retrievability_before)).exp();
    candidate.min(state.stability)
}

/// Computes short-term stability `S'_short` when a review occurs the same day (`elapsed_days < 1.0`).
///
/// # Intuition
///
/// Within the same day (`t < 1`), `R ≈ 1`, which would drive `exp(w[10] * (1 - R)) - 1 ≈ 0`
/// in the standard recall formula and freeze stability—or fail to penalize a same-day lapse.
/// FSRS-5 introduces a dedicated short-term multiplicative step parameterized by `w[17]`
/// and `w[18]`.
///
/// # Formula
///
/// ```text
/// S'_short(S, G) = S * exp(w[17] * (G - 3 + w[18]))
/// ```
///
/// # Why in Human Memory
///
/// Short-term cramming or rapid relearning steps within a single session behave
/// differently from multi-day sleep-consolidated spacing. Separating `elapsed_days < 1.0`
/// prevents same-day clicks from distorting long-term stability curves.
///
/// # Citation
///
/// Open Spaced Repetition, *FSRS-5 Short-Term Stability Formula* (`fsrs-rs` v1.4.2 & `py-fsrs`).
pub fn stability_same_day(stability: f64, rating: Rating, weights: &[f64; 19]) -> f64 {
    let g = rating.as_f64();
    stability * (weights[17] * (g - 3.0 + weights[18])).exp()
}

/// Advances a concept's DSR memory state by one graded active-recall review.
///
/// - When `previous` is `None`, initializes `(S_0(G), D_0(G))` with `retrievability_before = 1.0`.
/// - When `previous` is `Some(prev)` and `elapsed_days < 1.0`, applies FSRS-5's
///   same-day stability update alongside the damped difficulty update.
/// - When `previous` is `Some(prev)` and `elapsed_days >= 1.0`, applies
///   [`stability_after_lapse`] on [`Rating::Again`] or [`stability_after_recall`]
///   on `Hard` / `Good` / `Easy`.
///
/// # Errors
///
/// Returns [`FsrsError::InvalidElapsedDays`] if `elapsed_days` is negative or non-finite,
/// or [`FsrsError::InvalidDesiredRetention`] if `params.desired_retention` is outside `(0.0, 1.0)`.
pub fn review(
    previous: Option<MemoryState>,
    elapsed_days: f64,
    rating: Rating,
    params: &Parameters,
) -> Result<ReviewOutcome, FsrsError> {
    if !elapsed_days.is_finite() || elapsed_days < 0.0 {
        return Err(FsrsError::InvalidElapsedDays(elapsed_days));
    }
    if !params.desired_retention.is_finite()
        || params.desired_retention <= 0.0
        || params.desired_retention >= 1.0
    {
        return Err(FsrsError::InvalidDesiredRetention(params.desired_retention));
    }

    let (state, retrievability_before, stability_ratio) = match previous {
        None => {
            let s = initial_stability(rating, &params.weights);
            let d = initial_difficulty(rating, &params.weights);
            (
                MemoryState {
                    difficulty: d,
                    stability: s,
                },
                1.0,
                None,
            )
        }
        Some(prev) => {
            let r = retrievability(elapsed_days, prev.stability);
            let d = next_difficulty(prev.difficulty, rating, &params.weights);
            let raw_s = if elapsed_days < 1.0 {
                stability_same_day(prev.stability, rating, &params.weights)
            } else if rating == Rating::Again {
                stability_after_lapse(prev, r, &params.weights)
            } else {
                stability_after_recall(prev, r, rating, &params.weights)
            };
            let s = raw_s.clamp(MIN_STABILITY, MAX_STABILITY);
            let ratio = if prev.stability > 0.0 {
                Some(s / prev.stability)
            } else {
                None
            };
            (
                MemoryState {
                    difficulty: d,
                    stability: s,
                },
                r,
                ratio,
            )
        }
    };

    let next_interval_days = next_interval(state.stability, params.desired_retention);
    Ok(ReviewOutcome {
        state,
        retrievability_before,
        next_interval_days,
        stability_ratio,
    })
}

/// Computes the hypothetical outcome of all four ratings at the current `elapsed_days`.
///
/// # Errors
///
/// Propagates any validation error from [`review`].
pub fn preview_ratings(
    previous: Option<MemoryState>,
    elapsed_days: f64,
    params: &Parameters,
) -> Result<RatingPreview, FsrsError> {
    Ok(RatingPreview {
        again: review(previous, elapsed_days, Rating::Again, params)?,
        hard: review(previous, elapsed_days, Rating::Hard, params)?,
        good: review(previous, elapsed_days, Rating::Good, params)?,
        easy: review(previous, elapsed_days, Rating::Easy, params)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn factor_matches_definition() {
        let computed = 0.9_f64.powf(1.0 / DECAY) - 1.0;
        assert!((FACTOR - computed).abs() < 1e-12);
    }

    #[test]
    fn validates_bad_inputs() {
        let params = Parameters::default();
        assert_eq!(
            review(None, -0.1, Rating::Good, &params),
            Err(FsrsError::InvalidElapsedDays(-0.1))
        );
        assert!(matches!(
            review(None, f64::NAN, Rating::Good, &params),
            Err(FsrsError::InvalidElapsedDays(v)) if v.is_nan()
        ));
        assert_eq!(
            Parameters::with_desired_retention(1.0),
            Err(FsrsError::InvalidDesiredRetention(1.0))
        );
        assert_eq!(
            Parameters::with_desired_retention(0.0),
            Err(FsrsError::InvalidDesiredRetention(0.0))
        );
    }
}
