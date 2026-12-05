//! Leaky Integrate-and-Fire (LIF) burst coalescing accumulator.
//!
//! Real-world collaborators rarely send one complete paragraph at once; they
//! send `"hey"`, `"quick question"`, `"about the API"`, and `"check line 42"`
//! across ninety seconds. Paying the full context-load wake cost on message #1
//! burns four wakes and replies prematurely to partial context.
//!
//! Drawing on **Lapicque (1907)** (*Leaky Integrate-and-Fire*) and
//! **Tabuada (2007)** / **Åström & Bernhardsson (2002)** (*Event-Triggered
//! Control*), each `(ScopeId, TargetId)` owns an accumulating membrane
//! potential `U(t)`:
//!
//! ```text
//! U(t_i) = U(t_{i-1}) * exp(-(t_i - t_{i-1}) / tau_leak) + p_i * DelayLoss_i
//! ```
//!
//! When `U(t_i) >= WakeCost + theta_eff`, the bucket **fires** once, pays
//! `WakeCost` once, and hands all accumulated signals to a single [`WakeLease`](crate::lease::WakeLease).
//! If no spike crosses threshold, `U(t)` decays naturally, while a hard
//! `max_wait_secs` ceiling flushes surviving non-noise bursts deterministically.

use serde::{Deserialize, Serialize};

use crate::signal::{ScopeId, SignalId, SourceKey, TargetId, Timestamp};

/// Configuration parameters for per-target [`PendingBucket`] coalescing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BucketConfig {
    /// Maximum wait time (seconds) before a non-deferred daytime burst flushes (`900` = 15 min).
    pub max_wait_secs: i64,
    /// Exponential potential leak constant (seconds) between arrivals (`1800.0` = 30 min).
    pub default_leak_tau_secs: f64,
}

impl Default for BucketConfig {
    fn default() -> Self {
        Self {
            max_wait_secs: 900,
            default_leak_tau_secs: 1_800.0,
        }
    }
}

/// Buffered per-`(scope, target)` burst or deferred-quiet-hours accumulator.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PendingBucket {
    /// Multi-tenant scope owning this bucket.
    pub scope: ScopeId,
    /// Target agent/room that will wake when the bucket fires or flushes.
    pub target: TargetId,
    /// Current integrated expected benefit `U(t)`.
    pub potential: f64,
    /// Timestamp when `potential` was last updated.
    pub last_updated_at: Timestamp,
    /// Timestamp when the first signal in this bucket arrived.
    pub opened_at: Timestamp,
    /// Hard flush deadline (either `opened_at + max_wait_secs` or quiet-hours wake timestamp).
    pub max_wait_at: Timestamp,
    /// Exponential leak timescale `tau_leak` (seconds).
    pub leak_tau_secs: f64,
    /// Ordered IDs of signals waiting inside this bucket.
    pub signal_ids: Vec<SignalId>,
    /// Distinct [`SourceKey`]s represented inside this bucket (for outcome credit assignment).
    pub source_keys: Vec<SourceKey>,
    /// Maximum expected stakes observed among signals inside this bucket.
    pub peak_stakes: f64,
    /// `true` when buffered specifically for post-quiet-hours delivery.
    pub is_deferred: bool,
}

impl PendingBucket {
    /// Returns the decayed potential at timestamp `at`, leaving `self` unmodified.
    pub fn decayed_potential_at(&self, at: Timestamp) -> f64 {
        let elapsed = at.elapsed_secs_since(self.last_updated_at).max(0);
        #[allow(clippy::cast_precision_loss)]
        let dt = elapsed as f64;
        decayed_potential(self.potential, dt, self.leak_tau_secs)
    }

    /// Returns `true` when `at >= max_wait_at`.
    pub fn is_due_at(&self, at: Timestamp) -> bool {
        at >= self.max_wait_at
    }
}

/// Applies exponential membrane leak `U * exp(-dt / tau_leak)`.
pub fn decayed_potential(potential: f64, elapsed_secs: f64, leak_tau_secs: f64) -> f64 {
    if !potential.is_finite() || potential <= 0.0 {
        return 0.0;
    }
    let dt = if elapsed_secs.is_finite() && elapsed_secs > 0.0 {
        elapsed_secs
    } else {
        return potential;
    };
    let tau = if leak_tau_secs.is_finite() && leak_tau_secs > 0.0 {
        leak_tau_secs
    } else {
        1.0
    };
    potential * (-dt / tau).exp()
}

/// Inputs bundled cleanly to integrate one incoming signal into a [`PendingBucket`].
#[derive(Debug, Clone)]
pub struct BucketContribution {
    /// Owning multi-tenant scope.
    pub scope: ScopeId,
    /// Target agent/room.
    pub target: TargetId,
    /// Incoming signal identifier.
    pub signal_id: SignalId,
    /// Signal emitter key.
    pub source: SourceKey,
    /// Expected benefit `p_eff * DelayLoss` contributed by this signal.
    pub benefit: f64,
    /// Expected stakes `V` of this signal.
    pub expected_stakes: f64,
    /// Signal decay timescale `tau` (used as bucket leak timescale if tighter).
    pub signal_tau_secs: f64,
    /// Arrival timestamp.
    pub received_at: Timestamp,
}

/// Result of testing an integrated bucket against the current firing threshold.
#[derive(Debug, Clone, PartialEq)]
pub enum BucketOutcome {
    /// Accumulated potential stayed below threshold; keep buffering.
    Accumulated(PendingBucket),
    /// Potential crossed threshold; consume the bucket and wake once.
    Fired(PendingBucket),
}

/// Integrates a daytime signal into `existing` (or opens a new [`PendingBucket`]),
/// applying exponential leak over the inter-arrival gap.
pub fn integrate_signal(
    existing: Option<PendingBucket>,
    input: BucketContribution,
    cfg: &BucketConfig,
) -> PendingBucket {
    let benefit = if input.benefit.is_finite() && input.benefit > 0.0 {
        input.benefit
    } else {
        0.0
    };
    let default_tau = cfg.default_leak_tau_secs.max(1.0);
    let sig_tau = if input.signal_tau_secs.is_finite() && input.signal_tau_secs > 0.0 {
        input.signal_tau_secs
    } else {
        default_tau
    };

    match existing {
        Some(mut b) => {
            let decayed = b.decayed_potential_at(input.received_at);
            b.potential = decayed + benefit;
            b.last_updated_at = input.received_at;
            b.leak_tau_secs = b.leak_tau_secs.min(sig_tau);
            if !b.signal_ids.contains(&input.signal_id) {
                b.signal_ids.push(input.signal_id);
            }
            if !b.source_keys.contains(&input.source) {
                b.source_keys.push(input.source);
            }
            if input.expected_stakes > b.peak_stakes {
                b.peak_stakes = input.expected_stakes;
            }
            b
        }
        None => PendingBucket {
            scope: input.scope,
            target: input.target,
            potential: benefit,
            last_updated_at: input.received_at,
            opened_at: input.received_at,
            max_wait_at: input.received_at.plus_secs(cfg.max_wait_secs.max(0)),
            leak_tau_secs: default_tau.min(sig_tau),
            signal_ids: vec![input.signal_id],
            source_keys: vec![input.source],
            peak_stakes: input.expected_stakes.max(0.0),
            is_deferred: false,
        },
    }
}

/// Buffers a signal into a quiet-hours deferred bucket scheduled for `wake_at`.
///
/// If an existing bucket is already present for `(scope, target)`, keeps the
/// earliest `max_wait_at` so deferred messages never wait beyond the nearest boundary.
pub fn defer_signal(
    existing: Option<PendingBucket>,
    input: BucketContribution,
    wake_at: Timestamp,
    cfg: &BucketConfig,
) -> PendingBucket {
    let prev_wait = existing.as_ref().map(|b| b.max_wait_at);
    let mut bucket = integrate_signal(existing, input, cfg);
    bucket.is_deferred = true;
    bucket.max_wait_at = prev_wait.map_or(wake_at, |prev| prev.min(wake_at));
    bucket
}

/// Evaluates whether an updated [`PendingBucket`] has crossed `effective_threshold`.
pub fn evaluate_threshold(bucket: PendingBucket, effective_threshold: f64) -> BucketOutcome {
    if bucket.potential >= effective_threshold {
        BucketOutcome::Fired(bucket)
    } else {
        BucketOutcome::Accumulated(bucket)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_message_burst_integrates_to_single_threshold_crossing() {
        let cfg = BucketConfig::default();
        let scope = ScopeId::new("demo");
        let target = TargetId::new("agent:main");
        let source = SourceKey::new("chat:colleague");
        let t0 = Timestamp::from_ymd_hms(2026, 12, 5, 12, 0, 0);
        let contrib = 0.55 * 5.0 * (1.0 - (-600.0_f64 / 1_800.0).exp());
        let threshold = 2.0 + 1.5 * 0.4 + 4.0 / 36.0;

        let mut bucket = None;
        for i in 0..3 {
            let updated = integrate_signal(
                bucket,
                BucketContribution {
                    scope: scope.clone(),
                    target: target.clone(),
                    signal_id: SignalId::new(format!("msg-{i}")),
                    source: source.clone(),
                    benefit: contrib,
                    expected_stakes: 5.0,
                    signal_tau_secs: 1_800.0,
                    received_at: t0.plus_secs(i * 30),
                },
                &cfg,
            );
            assert!(updated.potential < threshold);
            bucket = Some(updated);
        }

        let fourth = integrate_signal(
            bucket,
            BucketContribution {
                scope,
                target,
                signal_id: SignalId::new("msg-3"),
                source,
                benefit: contrib,
                expected_stakes: 5.0,
                signal_tau_secs: 1_800.0,
                received_at: t0.plus_secs(90),
            },
            &cfg,
        );
        assert!(fourth.potential >= threshold);
        assert!((fourth.potential - 3.041_696).abs() < 1e-4);
        assert_eq!(fourth.signal_ids.len(), 4);
    }
}
