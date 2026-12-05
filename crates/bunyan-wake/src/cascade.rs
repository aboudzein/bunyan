//! 3-tier salience cascade separating zero-cost deterministic filters from
//! optional fast System-1 classifiers and expensive reasoning wakes.
//!
//! Biological brains do not fire the whole executive network on every sensory
//! twitch. **Menon & Uddin (2010)** identify the human **Salience Network**
//! (anterior insula + dorsal anterior cingulate cortex) as a fast switch that
//! filters irrelevant stimuli and gates when slower executive control engages.
//!
//! `bunyan-wake` mirrors that architecture across three tiers:
//!
//! - **Tier 0 ([`classify_tier0`]):** Pure deterministic metadata/header rules
//!   (`<= 1 ms`, zero model calls). Drops unchanged timer polls and bulk
//!   newsletters, routes unambiguous system alerts, revision invalidations,
//!   VIP messages, and direct messages directly into Value of Computation math,
//!   and flags only genuinely ambiguous items for Tier 1.
//! - **Tier 1 ([`SignalClassifier`]):** Optional fast System-1 port returning
//!   typed probabilistic estimates—a category [`CategoryDistribution`]
//!   (`Choice`), a continuous urgency [`Tier1Estimate::urgency_score`] (`Score`),
//!   and an action probability [`Tier1Estimate::action_needed_prob`] (`Noul`)—
//!   fitting constrained local classifiers or typed small-model pipelines without
//!   invoking the expensive full agent session.
//! - **Tier 2 (`WakeNow` lease):** Only signals crossing the calibrated Value of
//!   Computation gate wake the full reasoning session.

use serde::{Deserialize, Serialize};

use crate::signal::{
    CategoryDistribution, CategoryWeights, ChannelKind, ClassificationTier, Signal, SignalCategory,
    SignalClassification,
};

/// Tuning parameters for the Tier 0 / Tier 1 salience cascade.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CascadeConfig {
    /// Utility weights over the five [`SignalCategory`] levels.
    pub weights: CategoryWeights,
    /// Lookahead horizon (seconds) within which `valid_until` amplifies stakes
    /// (default `7200.0` = 2 hours).
    pub deadline_horizon_secs: f64,
    /// Maximum additive boost applied when a deadline is imminent (`1.0` -> up to `2.0x` multiplier).
    pub max_deadline_boost: f64,
    /// Minimum urgency decay timescale `tau` (seconds) at Tier 1 urgency `1.0` (default `900.0`).
    pub min_tau_secs: f64,
    /// Maximum urgency decay timescale `tau` (seconds) at Tier 1 urgency `0.0` (default `14_400.0`).
    pub max_tau_secs: f64,
}

impl Default for CascadeConfig {
    fn default() -> Self {
        Self {
            weights: CategoryWeights::default(),
            deadline_horizon_secs: 7_200.0,
            max_deadline_boost: 1.0,
            min_tau_secs: 900.0,
            max_tau_secs: 14_400.0,
        }
    }
}

/// Typed System-1 classification estimate returned by a Tier 1 [`SignalClassifier`].
///
/// The three fields correspond directly to typed probabilistic primitives:
/// - `choice`: probability distribution over the five urgency categories.
/// - `urgency_score`: bounded `[0, 1]` time-sensitivity score mapped to decay timescale `tau`.
/// - `action_needed_prob`: bounded `[0, 1]` belief that waking leads to useful action.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Tier1Estimate {
    /// Discrete probability distribution across signal categories (`Choice`).
    pub choice: CategoryDistribution,
    /// Continuous urgency score in `[0.0, 1.0]` (`Score`).
    pub urgency_score: f64,
    /// Probability in `[0.0, 1.0]` that waking leads to action (`Noul`).
    pub action_needed_prob: f64,
    /// Concise classification rationale for logs and audit inspection.
    pub rationale: String,
}

/// Hexagonal Tier 1 port for resolving ambiguous signals without waking the full agent.
///
/// Implementations may wrap a fast local constrained decoder (such as a typed
/// `Choice` + `Score` + `Noul` small classifier), a local heuristic table, or an
/// external microservice outside the pure core.
pub trait SignalClassifier {
    /// Classifies an ambiguous signal; returning `None` falls back to conservative FYI defaults.
    fn classify(&self, signal: &Signal) -> Option<Tier1Estimate>;
}

/// Zero-dependency [`SignalClassifier`] that never classifies ambiguous signals.
///
/// Signals that reach Tier 1 without a classifier fall back to low-stakes FYI.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopClassifier;

impl NoopClassifier {
    /// Creates a no-op Tier 1 classifier.
    pub const fn new() -> Self {
        Self
    }
}

impl SignalClassifier for NoopClassifier {
    fn classify(&self, _signal: &Signal) -> Option<Tier1Estimate> {
        None
    }
}

/// Deterministic keyword-based offline stub implementing [`SignalClassifier`]
/// for tests, local walkthroughs, and zero-network MCP environments.
#[derive(Debug, Default, Clone, Copy)]
pub struct DeterministicStubClassifier;

impl DeterministicStubClassifier {
    /// Creates a deterministic offline Tier 1 stub classifier.
    pub const fn new() -> Self {
        Self
    }
}

impl SignalClassifier for DeterministicStubClassifier {
    fn classify(&self, signal: &Signal) -> Option<Tier1Estimate> {
        let lower = signal.summary.to_ascii_lowercase();

        if contains_any(&lower, &["outage", "incident", "sev1", "service down"]) {
            return Some(Tier1Estimate {
                choice: CategoryDistribution {
                    noise: 0.0,
                    fyi: 0.0,
                    coordination: 0.0,
                    action_required: 0.20,
                    critical: 0.80,
                },
                urgency_score: 0.90,
                action_needed_prob: 0.95,
                rationale: "Tier 1 offline classifier matched incident keyword".to_owned(),
            });
        }

        if contains_any(
            &lower,
            &[
                "invoice",
                "billing",
                "overdue",
                "payment",
                "urgent",
                "security",
                "deadline",
                "suspension",
            ],
        ) {
            return Some(Tier1Estimate {
                choice: CategoryDistribution {
                    noise: 0.0,
                    fyi: 0.0,
                    coordination: 0.10,
                    action_required: 0.55,
                    critical: 0.35,
                },
                urgency_score: 0.75,
                action_needed_prob: 0.90,
                rationale: "Tier 1 offline classifier matched billing/security urgency".to_owned(),
            });
        }

        Some(Tier1Estimate {
            choice: CategoryDistribution {
                noise: 0.15,
                fyi: 0.65,
                coordination: 0.20,
                action_required: 0.0,
                critical: 0.0,
            },
            urgency_score: 0.25,
            action_needed_prob: 0.35,
            rationale: "Tier 1 offline classifier rated ambiguous item as low-urgency FYI"
                .to_owned(),
        })
    }
}

fn contains_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|needle| haystack.contains(needle))
}

/// Immediate outcome of deterministic Tier 0 filtering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Tier0Result {
    /// Signal was classified purely deterministically with zero model calls.
    Classified(SignalClassification),
    /// Signal remained genuinely ambiguous and should escalate to Tier 1.
    EscalateToTier1 {
        /// Reason Tier 0 could not resolve the signal alone.
        reason: String,
    },
}

/// Computes the hard-deadline multiplier in `[1.0, 1.0 + max_deadline_boost]`.
///
/// When `signal.context.valid_until` lies ahead within `cfg.deadline_horizon_secs`,
/// urgency ramps linearly from `1.0` (at horizon boundary) to `1.0 + max_deadline_boost`
/// (as remaining time approaches zero).
pub fn hard_deadline_multiplier(signal: &Signal, cfg: &CascadeConfig) -> f64 {
    let Some(deadline) = signal.context.valid_until else {
        return 1.0;
    };
    let remaining = deadline.elapsed_secs_since(signal.received_at);
    if remaining <= 0 || cfg.deadline_horizon_secs <= 0.0 {
        return 1.0;
    }
    #[allow(clippy::cast_precision_loss)]
    let ratio = (remaining as f64 / cfg.deadline_horizon_secs).clamp(0.0, 1.0);
    1.0 + cfg.max_deadline_boost.max(0.0) * (1.0 - ratio)
}

/// Converts a bounded Tier 1 `urgency_score` in `[0, 1]` into exponential decay
/// timescale `tau` (seconds):
///
/// `tau(u) = tau_max * (tau_min / tau_max)^u`
///
/// With default `tau_max = 14_400 s` (4h) and `tau_min = 900 s` (15m),
/// `tau(0.0) = 14_400`, `tau(0.5) = 3_600`, `tau(0.75) = 1_800`, and `tau(1.0) = 900`.
pub fn urgency_to_tau_secs(urgency_score: f64, cfg: &CascadeConfig) -> f64 {
    let u = if urgency_score.is_finite() {
        urgency_score.clamp(0.0, 1.0)
    } else {
        0.5
    };
    let min_tau = cfg.min_tau_secs.max(1.0);
    let max_tau = cfg.max_tau_secs.max(min_tau);
    max_tau * (min_tau / max_tau).powf(u)
}

fn tier0_item(
    probs: CategoryDistribution,
    weights: &CategoryWeights,
    dl_mult: f64,
    action_likelihood: f64,
    decay_tau_secs: f64,
    rationale: &str,
) -> Tier0Result {
    Tier0Result::Classified(SignalClassification {
        tier: ClassificationTier::Tier0Deterministic,
        category_probs: probs,
        expected_stakes: probs.expected_stakes(weights) * dl_mult,
        action_likelihood,
        decay_tau_secs,
        hard_deadline_multiplier: dl_mult,
        suppress_reason: None,
        rationale: rationale.to_owned(),
    })
}

fn tier0_suppressed(max_tau_secs: f64, suppress_reason: &str, rationale: &str) -> Tier0Result {
    Tier0Result::Classified(SignalClassification {
        tier: ClassificationTier::Tier0Deterministic,
        category_probs: CategoryDistribution::pure(SignalCategory::Noise),
        expected_stakes: 0.0,
        action_likelihood: 0.0,
        decay_tau_secs: max_tau_secs,
        hard_deadline_multiplier: 1.0,
        suppress_reason: Some(suppress_reason.to_owned()),
        rationale: rationale.to_owned(),
    })
}

fn tier0_dist(
    fyi: f64,
    coordination: f64,
    action_required: f64,
    critical: f64,
) -> CategoryDistribution {
    CategoryDistribution {
        noise: 0.0,
        fyi,
        coordination,
        action_required,
        critical,
    }
}

/// Executes **Tier 0** deterministic metadata/header classification (`< 1 ms`).
pub fn classify_tier0(signal: &Signal, cfg: &CascadeConfig) -> Tier0Result {
    let ctx = &signal.context;
    let dl_mult = hard_deadline_multiplier(signal, cfg);

    if signal.channel == ChannelKind::ScheduledTimer && ctx.state_unchanged {
        return tier0_suppressed(
            cfg.max_tau_secs,
            "unchanged timer poll",
            "Tier 0 suppressed ScheduledTimer with unchanged state",
        );
    }

    if (ctx.has_list_unsubscribe || ctx.is_bulk) && !ctx.is_vip_sender && !ctx.explicit_mention {
        return tier0_suppressed(
            cfg.max_tau_secs,
            "bulk/unsubscribe header",
            "Tier 0 suppressed non-VIP bulk/List-Unsubscribe message",
        );
    }

    if ctx.is_vip_sender
        && (signal.channel == ChannelKind::DirectMessage
            || ctx.explicit_mention
            || ctx.goal_rank == Some(1))
    {
        return tier0_item(
            tier0_dist(0.0, 0.0, 0.60, 0.40),
            &cfg.weights,
            dl_mult,
            0.85,
            1_800.0,
            "Tier 0 classified VIP direct/high-goal signal",
        );
    }

    let spec = match signal.channel {
        ChannelKind::SystemAlert => Some((
            CategoryDistribution::pure(SignalCategory::Critical),
            0.95,
            600.0,
            "Tier 0 promoted SystemAlert to Critical priority",
        )),
        ChannelKind::RevisionInvalidation => Some((
            tier0_dist(0.0, 0.0, 0.50, 0.50),
            0.85,
            1_800.0,
            "Tier 0 routed RevisionInvalidation for downstream repair",
        )),
        ChannelKind::DirectMessage => Some((
            tier0_dist(0.30, 0.55, 0.15, 0.0),
            0.55,
            1_800.0,
            "Tier 0 classified non-VIP direct message",
        )),
        ChannelKind::GroupMention if ctx.explicit_mention => Some((
            tier0_dist(0.20, 0.50, 0.30, 0.0),
            0.60,
            1_800.0,
            "Tier 0 classified explicit @mention in group room",
        )),
        ChannelKind::ScheduledTimer => Some((
            CategoryDistribution::pure(SignalCategory::ActionRequired),
            0.50,
            900.0,
            "Tier 0 classified changed ScheduledTimer tick (subject to NO_REPLY calibration)",
        )),
        ChannelKind::Email | ChannelKind::GroupMention => None,
    };

    match spec {
        Some((probs, p, tau, rationale)) => {
            tier0_item(probs, &cfg.weights, dl_mult, p, tau, rationale)
        }
        None => Tier0Result::EscalateToTier1 {
            reason: format!(
                "ambiguous {} without deterministic VIP/bulk metadata",
                signal.channel
            ),
        },
    }
}

/// Runs Tier 0 first, escalating ambiguous signals to the optional Tier 1 [`SignalClassifier`].
pub fn classify_signal<C: SignalClassifier + ?Sized>(
    signal: &Signal,
    classifier: &C,
    cfg: &CascadeConfig,
) -> SignalClassification {
    match classify_tier0(signal, cfg) {
        Tier0Result::Classified(c) => c,
        Tier0Result::EscalateToTier1 { reason } => {
            let dl_mult = hard_deadline_multiplier(signal, cfg);
            if let Some(est) = classifier.classify(signal) {
                let probs = est.choice.normalized();
                let stakes = probs.expected_stakes(&cfg.weights) * dl_mult;
                let tau = urgency_to_tau_secs(est.urgency_score, cfg);
                let p = if est.action_needed_prob.is_finite() {
                    est.action_needed_prob.clamp(0.05, 0.99)
                } else {
                    0.50
                };
                SignalClassification {
                    tier: ClassificationTier::Tier1Classifier,
                    category_probs: probs,
                    expected_stakes: stakes,
                    action_likelihood: p,
                    decay_tau_secs: tau,
                    hard_deadline_multiplier: dl_mult,
                    suppress_reason: None,
                    rationale: est.rationale,
                }
            } else {
                // Conservative low-urgency fallback when no Tier 1 classifier is configured.
                let probs = CategoryDistribution::pure(SignalCategory::Fyi);
                let stakes = probs.expected_stakes(&cfg.weights) * dl_mult;
                SignalClassification {
                    tier: ClassificationTier::Tier0Deterministic,
                    category_probs: probs,
                    expected_stakes: stakes,
                    action_likelihood: 0.30,
                    decay_tau_secs: cfg.max_tau_secs,
                    hard_deadline_multiplier: dl_mult,
                    suppress_reason: None,
                    rationale: format!("{reason}; no Tier 1 classifier installed (FYI fallback)"),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::signal::{KnownContext, Timestamp};

    #[test]
    fn tier0_vip_deadline_and_tier1_billing_exact_values() {
        let cfg = CascadeConfig::default();
        let t = Timestamp::from_ymd_hms(2026, 12, 5, 10, 15, 0);
        let vip = Signal::new(
            "demo",
            "s-vip",
            "agent:main",
            "vip:lead",
            ChannelKind::DirectMessage,
            t,
            "Need latest metrics before the 11:15 demo",
        )
        .with_context(
            KnownContext::default()
                .with_vip(true)
                .with_valid_until(t.plus_hours(1)),
        );
        let c_vip = classify_signal(&vip, &DeterministicStubClassifier::new(), &cfg);
        assert_eq!(c_vip.tier, ClassificationTier::Tier0Deterministic);
        assert!((c_vip.hard_deadline_multiplier - 1.5).abs() < 1e-12);
        assert!((c_vip.expected_stakes - 28.8).abs() < 1e-12);
        assert!((c_vip.action_likelihood - 0.85).abs() < 1e-12);

        let mail = Signal::new(
            "demo",
            "s-mail",
            "agent:main",
            "mail:billing@vendor.example",
            ChannelKind::Email,
            t,
            "Overdue invoice warning: payment required within 24h",
        );
        let c_mail = classify_signal(&mail, &DeterministicStubClassifier::new(), &cfg);
        assert_eq!(c_mail.tier, ClassificationTier::Tier1Classifier);
        assert!((c_mail.expected_stakes - 17.6).abs() < 1e-12);
        assert!((c_mail.decay_tau_secs - 1_800.0).abs() < 1e-9);
        assert!((c_mail.action_likelihood - 0.90).abs() < 1e-12);
    }
}
