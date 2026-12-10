//! The **Ask** outcome: one question to a person instead of a guess.
//!
//! [`crate::voc`] answers *"is waking the reasoning agent worth it right now?"*.
//! It has no answer for the case in between: the signal looks like it needs
//! someone (`α` high), but the agent's record on this source is poor (`p` low),
//! so an autonomous wake is likely wasted *and* silence risks a miss. Asking the
//! person one short question costs their effort `κ` and nothing else.
//!
//! **Latif et al. (2026)**, *Great Listeners, Poor Decision-Makers*
//! (arXiv:2611.23847), give the closed form for that three-way choice, after
//! **Horvitz (1999)**'s act / ask / do-nothing framing:
//!
//! ```text
//! act          iff  p > 1 - κ / (G + C)        (C = cost of a wrong act)
//! ask (vs. silent)  iff  α > κ / (G + M)        (M = cost of a miss)
//! ties break toward silence: silent > ask > act
//! ```
//!
//! with `G` the gain of a right action and `α` the probability that the signal
//! is addressed to (needs) someone at all. Both cut-offs are constants of the
//! cost model, so the rule runs in nanoseconds and is fully auditable.
//!
//! In `bunyan-wake`, `p` is the calibrated per-source action rate
//! ([`crate::calibrate`]) and `α` is the mass the classifier puts on the
//! `ActionRequired` and `Critical` categories ([`addressed_probability`]).
//! [`AskConfig`] is off by default so existing callers keep the four classic
//! outcomes; the engine applies the rule only when it is enabled.

use serde::{Deserialize, Serialize};

use crate::signal::CategoryDistribution;

/// Cost constants for the act / ask / silent choice (all in the same units as `VoC` stakes).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AskConfig {
    /// Whether the engine may answer [`crate::WakeDecision::Ask`] at all (`false`).
    pub enabled: bool,
    /// `κ`: the person's effort of reading and answering one question (`1.0`).
    pub ask_effort: f64,
    /// `G`: the gain of a right action (`4.0`).
    pub act_gain: f64,
    /// `C`: the cost of a wrong autonomous action, i.e. a wasted wake (`2.0`).
    pub wrong_act_cost: f64,
    /// `M`: the cost of missing a signal that needed someone (`6.0`).
    pub miss_cost: f64,
    /// Stakes `V` below which a signal is never worth a question (`1.0`).
    pub min_stakes: f64,
}

impl Default for AskConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            ask_effort: 1.0,
            act_gain: 4.0,
            wrong_act_cost: 2.0,
            miss_cost: 6.0,
            min_stakes: 1.0,
        }
    }
}

impl AskConfig {
    /// The defaults with the Ask outcome switched on.
    #[must_use]
    pub fn enabled() -> Self {
        Self {
            enabled: true,
            ..Self::default()
        }
    }

    /// The two closed-form cut-offs implied by the cost constants.
    #[must_use]
    pub fn thresholds(&self) -> AskThresholds {
        ask_thresholds(
            self.ask_effort,
            self.act_gain,
            self.wrong_act_cost,
            self.miss_cost,
        )
    }
}

/// The closed-form cut-offs of the act / ask / silent rule.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AskThresholds {
    /// `1 - κ / (G + C)`: the action rate `p` must exceed it to act unasked.
    pub act_p: f64,
    /// `κ / (G + M)`: the addressed probability `α` must exceed it to ask.
    pub ask_alpha: f64,
}

/// Latif's closed form: `act_p = 1 - κ / (G + C)` and `ask_alpha = κ / (G + M)`,
/// both clamped into `[0, 1]`. Non-finite or non-positive denominators make the
/// matching action impossible (`act_p = 1`, `ask_alpha = 1`).
#[must_use]
pub fn ask_thresholds(
    ask_effort: f64,
    act_gain: f64,
    wrong_act_cost: f64,
    miss_cost: f64,
) -> AskThresholds {
    let kappa = finite_non_negative(ask_effort);
    let act_den = finite_non_negative(act_gain) + finite_non_negative(wrong_act_cost);
    let ask_den = finite_non_negative(act_gain) + finite_non_negative(miss_cost);
    let act_p = if act_den > 0.0 {
        (1.0 - kappa / act_den).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let ask_alpha = if ask_den > 0.0 {
        (kappa / ask_den).clamp(0.0, 1.0)
    } else {
        1.0
    };
    AskThresholds { act_p, ask_alpha }
}

/// The three-way verdict of the rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AskVerdict {
    /// Confident enough to act unasked.
    Act,
    /// Not confident enough to act, but worth one question.
    Ask,
    /// Neither: stay silent (the classic `VoC` path decides what silence means).
    Silent,
}

/// Applies the rule to action rate `p` and addressed probability `alpha`.
///
/// Both comparisons are strict, so a tie never escalates: equality with
/// `act_p` falls through to ask-or-silent, equality with `ask_alpha` is silent.
#[must_use]
pub fn act_or_ask(p: f64, alpha: f64, thresholds: AskThresholds) -> AskVerdict {
    let p = if p.is_finite() {
        p.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let alpha = if alpha.is_finite() {
        alpha.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if p > thresholds.act_p {
        AskVerdict::Act
    } else if alpha > thresholds.ask_alpha {
        AskVerdict::Ask
    } else {
        AskVerdict::Silent
    }
}

/// `α`: the classifier's mass on the categories that need someone
/// (`ActionRequired + Critical`), clamped into `[0, 1]`.
#[must_use]
pub fn addressed_probability(probs: &CategoryDistribution) -> f64 {
    let alpha = probs.action_required + probs.critical;
    if alpha.is_finite() {
        alpha.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn finite_non_negative(x: f64) -> f64 {
    if x.is_finite() { x.max(0.0) } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closed_form_matches_hand_worked_numbers() {
        let th = AskConfig::default().thresholds();
        // act_p = 1 - 1 / (4 + 2) = 5/6; ask_alpha = 1 / (4 + 6) = 0.1
        assert!((th.act_p - 5.0 / 6.0).abs() < 1e-12);
        assert!((th.ask_alpha - 0.1).abs() < 1e-12);
    }

    #[test]
    fn ties_break_toward_silence() {
        let th = AskThresholds {
            act_p: 0.8,
            ask_alpha: 0.2,
        };
        assert_eq!(act_or_ask(0.8, 0.9, th), AskVerdict::Ask);
        assert_eq!(act_or_ask(0.81, 0.0, th), AskVerdict::Act);
        assert_eq!(act_or_ask(0.5, 0.2, th), AskVerdict::Silent);
        assert_eq!(act_or_ask(0.5, 0.21, th), AskVerdict::Ask);
        assert_eq!(act_or_ask(f64::NAN, f64::NAN, th), AskVerdict::Silent);
    }

    #[test]
    fn costlier_questions_ask_less_and_costlier_misses_ask_more() {
        let cheap = ask_thresholds(0.5, 4.0, 2.0, 6.0);
        let dear = ask_thresholds(3.0, 4.0, 2.0, 6.0);
        assert!(dear.ask_alpha > cheap.ask_alpha);
        assert!(dear.act_p < cheap.act_p);
        let grave_miss = ask_thresholds(1.0, 4.0, 2.0, 40.0);
        assert!(grave_miss.ask_alpha < cheap.ask_alpha * 2.0);
        assert!(grave_miss.ask_alpha < ask_thresholds(1.0, 4.0, 2.0, 6.0).ask_alpha);
    }

    #[test]
    fn degenerate_costs_never_act_or_ask() {
        let th = ask_thresholds(1.0, 0.0, 0.0, 0.0);
        assert!((th.act_p - 1.0).abs() < f64::EPSILON);
        assert!((th.ask_alpha - 1.0).abs() < f64::EPSILON);
        assert_eq!(act_or_ask(1.0, 1.0, th), AskVerdict::Silent);
    }
}
