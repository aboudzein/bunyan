//! Durable leased at-least-once wake delivery and crash recovery.
//!
//! Firing an in-memory callback when a wake decision triggers loses work if the
//! downstream agent crashes before finishing or hangs mid-turn. Conversely,
//! re-running without an idempotency key duplicates outbound actions.
//!
//! `bunyan-wake` decouples **deciding to wake** from **running the agent turn**
//! via explicit [`WakeLease`] records:
//!
//! ```text
//! Pending  --(claim_lease)-->  Claimed  --(commit_outcome)-->  Completed
//!    ^                            |
//!    +-----(reclaim_expired)------+   (if now >= expires_at; attempt += 1)
//! ```
//!
//! Every lease carries a deterministic [`IdempotencyKey`] derived solely from
//! `(scope, target, sorted_signal_ids)` so crash recovery replays the exact same
//! delivery identity cleanly, while expired workers attempting late commits are
//! fenced with a store error.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::signal::{ScopeId, SignalId, SourceKey, TargetId, Timestamp};

macro_rules! lease_id_newtype {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
        pub struct $name(String);

        impl $name {
            /// Creates a new identifier.
            pub fn new(id: impl Into<String>) -> Self {
                Self(id.into())
            }

            /// Returns the underlying string slice.
            pub fn as_str(&self) -> &str {
                &self.0
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(&self.0)
            }
        }

        impl From<&str> for $name {
            fn from(value: &str) -> Self {
                Self::new(value)
            }
        }

        impl From<String> for $name {
            fn from(value: String) -> Self {
                Self::new(value)
            }
        }
    };
}

lease_id_newtype!(
    /// Unique identifier for a [`WakeLease`] within a [`ScopeId`].
    LeaseId
);

lease_id_newtype!(
    /// Deterministic key deduplicating replayed deliveries of the same signal batch.
    IdempotencyKey
);

/// Lifecycle state of a [`WakeLease`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LeaseStatus {
    /// Created by `WakeNow` or `poll_due`; ready for a worker to claim.
    Pending,
    /// Exclusively held by one worker until `expires_at`.
    Claimed,
    /// Finished with an explicit [`WakeOutcome`].
    Completed,
}

impl LeaseStatus {
    /// Stable lowercase representation for SQLite and JSON serialization.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Claimed => "claimed",
            Self::Completed => "completed",
        }
    }
}

impl fmt::Display for LeaseStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Error returned when parsing a [`LeaseStatus`] from text.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[error("unknown lease status '{0}': expected pending, claimed, or completed")]
pub struct LeaseStatusParseError(String);

impl FromStr for LeaseStatus {
    type Err = LeaseStatusParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "pending" => Ok(Self::Pending),
            "claimed" => Ok(Self::Claimed),
            "completed" => Ok(Self::Completed),
            _ => Err(LeaseStatusParseError(s.to_owned())),
        }
    }
}

/// Closed-loop outcome reported after executing a woken agent turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WakeOutcome {
    /// Waking produced meaningful action or user-visible work.
    AckActed,
    /// Agent inspected the wake and intentionally returned `NO_REPLY` (false alarm).
    AckNoReply,
    /// Post-hoc audit revealed a missed urgent event (false negative).
    AckMissedUrgency,
}

impl WakeOutcome {
    /// Stable lowercase identifier for SQLite storage and MCP schemas.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AckActed => "acted",
            Self::AckNoReply => "no_reply",
            Self::AckMissedUrgency => "missed_urgency",
        }
    }
}

impl fmt::Display for WakeOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Error returned when parsing a [`WakeOutcome`] from text.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[error("unknown wake outcome '{0}': expected acted, no_reply, or missed_urgency")]
pub struct WakeOutcomeParseError(String);

impl FromStr for WakeOutcome {
    type Err = WakeOutcomeParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "acted" | "ack_acted" => Ok(Self::AckActed),
            "no_reply" | "ack_no_reply" | "noreply" => Ok(Self::AckNoReply),
            "missed_urgency" | "ack_missed_urgency" => Ok(Self::AckMissedUrgency),
            _ => Err(WakeOutcomeParseError(s.to_owned())),
        }
    }
}

/// Durable lease granting exclusive execution rights over a single wake batch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WakeLease {
    /// Multi-tenant isolation scope.
    pub scope: ScopeId,
    /// Lease identifier unique within `scope`.
    pub lease_id: LeaseId,
    /// Deterministic idempotency token preserved across crash replays.
    pub idempotency_key: IdempotencyKey,
    /// Destination room or agent woken by this lease.
    pub target: TargetId,
    /// Distinct emitters represented in this lease (used for calibration feedback).
    pub source_keys: Vec<SourceKey>,
    /// Signal IDs consolidated into this wake batch.
    pub signal_ids: Vec<SignalId>,
    /// Timestamp when the lease was created.
    pub created_at: Timestamp,
    /// Timestamp of the latest active claim (cleared when reclaimed).
    pub claimed_at: Option<Timestamp>,
    /// Exclusive lease expiration timestamp (fences late stale workers).
    pub expires_at: Option<Timestamp>,
    /// Completion timestamp once [`WakeOutcome`] has been committed.
    pub completed_at: Option<Timestamp>,
    /// Reported closed-loop outcome once completed.
    pub outcome: Option<WakeOutcome>,
    /// Number of times this lease has been claimed (`1` on initial execution, `2+` after replay).
    pub attempt: u32,
    /// Current lifecycle state.
    pub status: LeaseStatus,
    /// Human-readable trigger explanation (immediate `VoC`, threshold fire, max-wait, or quiet-hours flush).
    pub reason: String,
}

impl WakeLease {
    /// Returns `true` when this lease is currently `Claimed` and `now >= expires_at`.
    pub fn is_expired_at(&self, now: Timestamp) -> bool {
        self.status == LeaseStatus::Claimed && self.expires_at.is_some_and(|exp| now >= exp)
    }
}

/// Derives a deterministic [`IdempotencyKey`] from `(scope, target, sorted signal_ids)`.
///
/// Uses a dependency-free 64-bit FNV-1a digest over length-delimited sorted
/// signal IDs so re-ordering or crash recovery yields an identical key.
pub fn derive_idempotency_key(
    scope: &ScopeId,
    target: &TargetId,
    signal_ids: &[SignalId],
) -> IdempotencyKey {
    let mut sorted: Vec<&str> = signal_ids.iter().map(SignalId::as_str).collect();
    sorted.sort_unstable();
    sorted.dedup();

    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let prime: u64 = 0x0100_0000_01b3;
    let mut feed = |bytes: &[u8]| {
        for &b in bytes {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(prime);
        }
        hash ^= 0xff;
        hash = hash.wrapping_mul(prime);
    };

    feed(scope.as_str().as_bytes());
    feed(target.as_str().as_bytes());
    for sig in &sorted {
        feed(sig.as_bytes());
    }

    IdempotencyKey::new(format!(
        "idem:{}:{}:{}:{hash:016x}",
        scope.as_str(),
        target.as_str(),
        sorted.len()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idempotency_key_is_order_independent_and_deterministic() {
        let scope = ScopeId::new("prod");
        let target = TargetId::new("agent:main");
        let k1 = derive_idempotency_key(
            &scope,
            &target,
            &[SignalId::new("b"), SignalId::new("a"), SignalId::new("b")],
        );
        let k2 = derive_idempotency_key(&scope, &target, &[SignalId::new("a"), SignalId::new("b")]);
        assert_eq!(k1, k2);
    }
}
