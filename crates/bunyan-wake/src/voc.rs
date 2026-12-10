//! Value of Computation (`VoC`) and Cost-of-Delay decision gate.
//!
//! Instead of hardcoded if-else rules ("wake for email, sleep for timers"),
//! `bunyan-wake` asks a single decision-theoretic question grounded in
//! **Russell & Wefald (1989, 1991)** (*Principles of Metareasoning*) and
//! **Horvitz (1987, 1989)** (*Reasoning Under Varying and Uncertain Resource
//! Constraints*):
//!
//! > *Does waking the reasoning agent **right now** avoid enough expected delay
//! > loss to justify the current token, congestion, and quiet-hours disruption
//! > cost?*
//!
//! Specifically:
//!
//! - **Cost of Delay:** `DelayLoss(V, dt, tau) = V * (1 - exp(-dt / tau))`
//!   measures how much expected stake `V` is lost by deferring response by
//!   `dt` seconds given urgency decay timescale `tau`.
//! - **Wake Cost:**
//!
//!   ```text
//!   WakeCost = base + bloat_weight * (room_tokens / 100_000)
//!     + congestion_weight * (wakes_this_hour / cap)^2
//!     + quiet_hours_penalty - warm_cache_discount
//!   ```
//!
//!   captures marginal token cost, quadratic cognitive congestion, and human
//!   sleep disruption.
//! - **Net Value of Computation:** `NetValue = p * DelayLoss - WakeCost`.

use serde::{Deserialize, Serialize};

use crate::signal::Timestamp;

/// Tunable parameters governing [`delay_loss`], [`wake_cost`], and bucket thresholds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VocConfig {
    /// Fixed baseline cost of spinning up or prompting a reasoning wake (`2.0`).
    pub base_cost: f64,
    /// Marginal context-bloat penalty per 100,000 live room tokens (`1.5`).
    pub bloat_weight: f64,
    /// Quadratic congestion penalty weight at `wakes_this_hour == hourly_wake_cap` (`4.0`).
    pub congestion_weight: f64,
    /// Soft hourly wake budget before quadratic congestion spikes (`6`).
    pub hourly_wake_cap: u32,
    /// Disruption surcharge applied during quiet hours (`12.0`).
    pub quiet_hours_penalty: f64,
    /// Discount when the target session already has a warm prompt cache (`0.5`).
    pub warm_cache_discount: f64,
    /// Strict lower floor preventing zero or negative wake costs (`0.1`).
    pub min_wake_cost: f64,
    /// Coalesce evaluation delay `dt` in seconds used when comparing `WakeNow` vs. waiting (`600.0`).
    pub eval_delay_secs: f64,
    /// Default deferral window (seconds) when quiet hours lack an explicit remaining duration (`14_400`).
    pub default_defer_secs: i64,
    /// Minimum daytime expected benefit required before opening/feeding a coalesce bucket (`0.5`).
    pub min_coalesce_value: f64,
}

impl Default for VocConfig {
    fn default() -> Self {
        Self {
            base_cost: 2.0,
            bloat_weight: 1.5,
            congestion_weight: 4.0,
            hourly_wake_cap: 6,
            quiet_hours_penalty: 12.0,
            warm_cache_discount: 0.5,
            min_wake_cost: 0.1,
            eval_delay_secs: 600.0,
            default_defer_secs: 14_400,
            min_coalesce_value: 0.5,
        }
    }
}

/// Live runtime environment snapshot supplied at signal arrival time.
///
/// Keeping runtime telemetry as an explicit value object preserves zero-I/O
/// determinism inside the core engine.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct RuntimeState {
    /// Estimated token length currently resident in the target session/room.
    pub room_tokens: u64,
    /// Number of wakes already triggered for this target in the trailing hour.
    pub wakes_this_hour: u32,
    /// Whether the recipient is currently inside quiet hours (sleep / focus block).
    pub is_quiet_hours: bool,
    /// Optional remaining quiet-hours duration (seconds) until morning flush.
    pub quiet_hours_remaining_secs: Option<i64>,
    /// Whether the target session holds an active warm KV/prompt cache.
    pub warm_cache: bool,
}

impl RuntimeState {
    /// Sets the live room context token count.
    #[must_use]
    pub const fn with_room_tokens(mut self, tokens: u64) -> Self {
        self.room_tokens = tokens;
        self
    }

    /// Sets the count of wakes already fired in the trailing hour.
    #[must_use]
    pub const fn with_wakes_this_hour(mut self, wakes: u32) -> Self {
        self.wakes_this_hour = wakes;
        self
    }

    /// Enables quiet hours with an optional remaining duration in seconds.
    #[must_use]
    pub const fn with_quiet_hours(mut self, is_quiet: bool, remaining_secs: Option<i64>) -> Self {
        self.is_quiet_hours = is_quiet;
        self.quiet_hours_remaining_secs = remaining_secs;
        self
    }

    /// Sets whether the target session's KV cache is currently warm.
    #[must_use]
    pub const fn with_warm_cache(mut self, warm: bool) -> Self {
        self.warm_cache = warm;
        self
    }
}

/// Computes expected delay loss `V * (1 - exp(-dt / tau))`.
///
/// Monotonically non-decreasing in stakes `V` and delay `dt`, monotonically
/// decreasing in timescale `tau`, and bounded inside `[0.0, V]`.
pub fn delay_loss(expected_stakes: f64, delay_secs: f64, tau_secs: f64) -> f64 {
    let v = if expected_stakes.is_finite() && expected_stakes > 0.0 {
        expected_stakes
    } else {
        return 0.0;
    };
    let dt = if delay_secs.is_finite() && delay_secs > 0.0 {
        delay_secs
    } else {
        return 0.0;
    };
    let tau = if tau_secs.is_finite() && tau_secs > 0.0 {
        tau_secs
    } else {
        1.0
    };
    v * (1.0 - (-dt / tau).exp())
}

/// Computes instantaneous wake cost from runtime telemetry:
///
/// ```text
/// WakeCost = base + bloat_weight * (room_tokens / 100_000)
///   + congestion_weight * (wakes_this_hour / cap)^2
///   + quiet_hours_penalty - warm_cache_discount
/// ```
///
/// Clamped at `cfg.min_wake_cost`.
pub fn wake_cost(runtime: &RuntimeState, cfg: &VocConfig) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let bloat = cfg.bloat_weight * (runtime.room_tokens as f64 / 100_000.0);
    let cap = f64::from(cfg.hourly_wake_cap.max(1));
    let ratio = f64::from(runtime.wakes_this_hour) / cap;
    let congestion = cfg.congestion_weight * ratio * ratio;
    let quiet = if runtime.is_quiet_hours {
        cfg.quiet_hours_penalty
    } else {
        0.0
    };
    let warm = if runtime.warm_cache {
        cfg.warm_cache_discount
    } else {
        0.0
    };
    (cfg.base_cost + bloat + congestion + quiet - warm).max(cfg.min_wake_cost)
}

/// Computes Value of Computation `NetValue = p * DelayLoss(V, dt, tau) - WakeCost`.
pub fn net_value(
    action_prob: f64,
    expected_stakes: f64,
    delay_secs: f64,
    tau_secs: f64,
    cost: f64,
) -> f64 {
    let p = if action_prob.is_finite() {
        action_prob.clamp(0.0, 1.0)
    } else {
        0.0
    };
    p * delay_loss(expected_stakes, delay_secs, tau_secs) - cost
}

/// Final routing action selected by the salience cascade + `VoC` gate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "decision", rename_all = "snake_case")]
pub enum WakeDecision {
    /// Wake immediately (either single high-VoC spike or bucket threshold crossing).
    WakeNow {
        /// Net expected value (`expected_benefit - wake_cost`).
        net_value: f64,
        /// Integrated expected benefit across coalesced signals.
        expected_benefit: f64,
        /// Evaluated runtime cost of waking right now.
        wake_cost: f64,
        /// Number of signals consolidated into the emitted lease.
        coalesced_signals: usize,
    },
    /// Buffer inside the per-target integrate-and-fire bucket until threshold or ceiling.
    Coalesce {
        /// Remaining seconds until the bucket's max-wait ceiling expires.
        bucket_window_secs: i64,
        /// Total signals currently buffered in this bucket.
        buffered_signals: usize,
        /// Decayed cumulative potential `U(t)` after adding this signal.
        accumulated_benefit: f64,
        /// Effective firing threshold `(wake_cost + effective_threshold_offset)`.
        wake_threshold: f64,
    },
    /// Defer until quiet hours end (unless superseded earlier by higher-urgency signals).
    DeferUntil {
        /// Scheduled UTC timestamp when the deferred bucket becomes due.
        at: Timestamp,
        /// Net `VoC` evaluated right now (negative under quiet-hours penalty).
        net_value_now: f64,
        /// Wake cost right now including quiet-hours disruption surcharge.
        wake_cost_now: f64,
        /// Human-readable explanation.
        reason: String,
    },
    /// Ask a person one question instead of waking the agent or staying silent
    /// (only with [`crate::AskConfig::enabled`]; see [`crate::ask`]).
    ///
    /// No lease is minted: the host shows the question, and the answer comes
    /// back through [`crate::WakeEngine::commit_ask_answer`].
    Ask {
        /// Calibrated action rate `p` (at or below `act_threshold`).
        action_p: f64,
        /// Addressed probability `α` (above `ask_threshold`).
        addressed_p: f64,
        /// `1 - κ / (G + C)`.
        act_threshold: f64,
        /// `κ / (G + M)`.
        ask_threshold: f64,
        /// Expected benefit of waking now (`p * DelayLoss`).
        expected_benefit: f64,
        /// Evaluated runtime cost of waking right now.
        wake_cost: f64,
        /// Human-readable explanation.
        reason: String,
    },
    /// Suppress without waking or buffering.
    Drop {
        /// Explicit deterministic or VoC-floor reason for dropping.
        reason: String,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delay_loss_and_wake_cost_match_hand_worked_numbers() {
        let cfg = VocConfig::default();
        let daytime = RuntimeState::default()
            .with_room_tokens(40_000)
            .with_wakes_this_hour(1);
        let c_day = wake_cost(&daytime, &cfg);
        assert!((c_day - (2.0 + 0.60 + 4.0 / 36.0)).abs() < 1e-12);

        let dl = delay_loss(28.8, 600.0, 1_800.0);
        assert!((dl - 8.163_898_255).abs() < 1e-6);
        let nv = net_value(0.85, 28.8, 600.0, 1_800.0, c_day);
        assert!((nv - 4.228_202_4).abs() < 1e-5);

        let night = RuntimeState::default()
            .with_room_tokens(40_000)
            .with_quiet_hours(true, Some(16_200));
        let c_night = wake_cost(&night, &cfg);
        assert!((c_night - 14.60).abs() < 1e-12);
    }
}
