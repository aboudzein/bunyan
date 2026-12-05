//! Canonical signal types, multi-tenant scope isolation, channel kinds,
//! category stake distributions, and dependency-free UTC timestamps.
//!
//! Before an attention controller can weigh the cost of waking an agent against
//! the cost of waiting, every incoming stimulus must be anchored to:
//!
//! - **Who owns it ([`ScopeId`]) and who would wake ([`TargetId`]):**
//!   Multi-tenant isolation ensures separate workspaces, users, or agent
//!   pools never leak buckets, leases, or calibration statistics across
//!   boundaries.
//! - **Where it came from ([`SourceKey`] & [`ChannelKind`]):** Separating
//!   source identity from channel lets online calibration down-weight one
//!   noisy poller without muting real direct messages.
//! - **What is at stake ([`CategoryDistribution`] & [`CategoryWeights`]):**
//!   Instead of brittle 0–100 magic scores, stakes are the expected utility of
//!   acting over five explicit outcomes (`Noise`, `Fyi`, `Coordination`,
//!   `ActionRequired`, `Critical`), modulated by any hard deadline.

use std::fmt;
use std::str::FromStr;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Number of seconds in one canonical 24-hour day (`86_400`).
pub const SECONDS_PER_DAY: i64 = 86_400;

/// Number of seconds in one hour (`3_600`).
pub const SECONDS_PER_HOUR: i64 = 3_600;

/// Error returned when parsing a [`Timestamp`] from text.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[error(
    "invalid timestamp '{input}': expected RFC3339 UTC (YYYY-MM-DD or YYYY-MM-DDTHH:MM:SSZ) or signed Unix epoch seconds"
)]
pub struct TimestampParseError {
    /// Unparseable input string.
    pub input: String,
}

/// UTC timestamp stored as signed Unix epoch seconds.
///
/// Storing exact `i64` Unix seconds keeps exponential decay, bucket windowing,
/// lease TTLs, and SQLite serialization deterministic with zero external
/// datetime crate dependencies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Timestamp(i64);

impl Timestamp {
    /// Creates a timestamp from signed Unix epoch seconds.
    pub const fn from_unix_secs(secs: i64) -> Self {
        Self(secs)
    }

    /// Returns the signed Unix epoch seconds.
    pub const fn unix_secs(self) -> i64 {
        self.0
    }

    /// Returns the current wall-clock UTC timestamp.
    pub fn now() -> Self {
        let secs = match SystemTime::now().duration_since(UNIX_EPOCH) {
            Ok(d) => i64::try_from(d.as_secs()).unwrap_or(i64::MAX),
            Err(e) => -i64::try_from(e.duration().as_secs()).unwrap_or(i64::MAX),
        };
        Self(secs)
    }

    /// Constructs a UTC midnight (`00:00:00Z`) timestamp from a proleptic Gregorian date.
    ///
    /// Uses Howard Hinnant's `days_from_civil` algorithm with sensible clamping on
    /// month (`1..=12`) and day (`1..=31`).
    pub fn from_ymd(year: i32, month: u8, day: u8) -> Self {
        Self::from_ymd_hms(year, month, day, 0, 0, 0)
    }

    /// Constructs a UTC timestamp from proleptic Gregorian calendar components.
    ///
    /// Month (`1..=12`), day (`1..=31`), hour (`0..=23`), minute (`0..=59`), and
    /// second (`0..=59`) are clamped to valid bounds.
    pub fn from_ymd_hms(year: i32, month: u8, day: u8, hour: u8, minute: u8, second: u8) -> Self {
        let days = civil_days(year, month.clamp(1, 12), day.clamp(1, 31));
        let h = i64::from(hour.min(23));
        let min = i64::from(minute.min(59));
        let sec = i64::from(second.min(59));
        Self(days * SECONDS_PER_DAY + h * SECONDS_PER_HOUR + min * 60 + sec)
    }

    /// Advances (or rewinds) this timestamp by `secs` seconds using saturating arithmetic.
    #[must_use]
    pub const fn plus_secs(self, secs: i64) -> Self {
        Self(self.0.saturating_add(secs))
    }

    /// Advances (or rewinds) this timestamp by `minutes` minutes using saturating arithmetic.
    #[must_use]
    pub const fn plus_minutes(self, minutes: i64) -> Self {
        Self(self.0.saturating_add(minutes.saturating_mul(60)))
    }

    /// Advances (or rewinds) this timestamp by `hours` hours using saturating arithmetic.
    #[must_use]
    pub const fn plus_hours(self, hours: i64) -> Self {
        Self(
            self.0
                .saturating_add(hours.saturating_mul(SECONDS_PER_HOUR)),
        )
    }

    /// Advances (or rewinds) this timestamp by `days` 24-hour days using saturating arithmetic.
    #[must_use]
    pub const fn plus_days(self, days: i64) -> Self {
        Self(self.0.saturating_add(days.saturating_mul(SECONDS_PER_DAY)))
    }

    /// Returns signed seconds elapsed from `earlier` to `self` (`self - earlier`).
    pub const fn elapsed_secs_since(self, earlier: Self) -> i64 {
        self.0.saturating_sub(earlier.0)
    }

    /// Returns the UTC hour of day (`0..=23`) for this timestamp.
    pub const fn hour_of_day_utc(self) -> u8 {
        let secs = self.0.rem_euclid(SECONDS_PER_DAY);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            (secs / SECONDS_PER_HOUR) as u8
        }
    }
}

fn civil_days(year: i32, month: u8, day: u8) -> i64 {
    let m = i64::from(month);
    let d = i64::from(day);
    let y = i64::from(year) - i64::from(m <= 2);
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Parses a [`Timestamp`] from `YYYY-MM-DD`, `YYYY-MM-DDTHH:MM:SSZ` (with optional
/// fractional seconds), or signed Unix epoch seconds.
///
/// # Errors
///
/// Returns [`TimestampParseError`] if `raw` does not match a supported format or
/// contains out-of-range calendar components.
pub fn parse_timestamp(raw: &str) -> Result<Timestamp, TimestampParseError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(TimestampParseError {
            input: raw.to_owned(),
        });
    }

    if let Ok(secs) = trimmed.parse::<i64>() {
        return Ok(Timestamp::from_unix_secs(secs));
    }

    let (date_part, time_part) = if let Some((d, t)) = trimmed.split_once('T') {
        (d, Some(t))
    } else if let Some((d, t)) = trimmed.split_once(' ') {
        (d, Some(t))
    } else {
        (trimmed, None)
    };

    let (year, month, day) = parse_date_part(date_part, raw)?;
    let (hour, minute, second) = match time_part {
        None => (0, 0, 0),
        Some(t) => parse_time_part(t, raw)?,
    };

    if !(1..=12).contains(&month) || !(1..=days_in_month(year, month)).contains(&day) {
        return Err(TimestampParseError {
            input: raw.to_owned(),
        });
    }

    Ok(Timestamp::from_ymd_hms(
        year, month, day, hour, minute, second,
    ))
}

fn parse_date_part(date_part: &str, original: &str) -> Result<(i32, u8, u8), TimestampParseError> {
    let err = || TimestampParseError {
        input: original.to_owned(),
    };
    let mut parts = date_part.split('-');
    let y_str = parts.next().ok_or_else(err)?;
    let m_str = parts.next().ok_or_else(err)?;
    let d_str = parts.next().ok_or_else(err)?;
    if parts.next().is_some() || m_str.len() != 2 || d_str.len() != 2 {
        return Err(err());
    }
    let year: i32 = y_str.parse().map_err(|_| err())?;
    let month: u8 = m_str.parse().map_err(|_| err())?;
    let day: u8 = d_str.parse().map_err(|_| err())?;
    Ok((year, month, day))
}

fn parse_time_part(time_part: &str, original: &str) -> Result<(u8, u8, u8), TimestampParseError> {
    let err = || TimestampParseError {
        input: original.to_owned(),
    };
    let utc = time_part
        .strip_suffix('Z')
        .or_else(|| time_part.strip_suffix("+00:00"))
        .ok_or_else(err)?;
    let no_frac = utc.split('.').next().unwrap_or(utc);
    let mut parts = no_frac.split(':');
    let h_str = parts.next().ok_or_else(err)?;
    let min_str = parts.next().ok_or_else(err)?;
    let sec_str = parts.next().ok_or_else(err)?;
    if parts.next().is_some() || h_str.len() != 2 || min_str.len() != 2 || sec_str.len() != 2 {
        return Err(err());
    }
    let hour: u8 = h_str.parse().map_err(|_| err())?;
    let minute: u8 = min_str.parse().map_err(|_| err())?;
    let second: u8 = sec_str.parse().map_err(|_| err())?;
    if hour > 23 || minute > 59 || second > 59 {
        return Err(err());
    }
    Ok((hour, minute, second))
}

const fn is_leap_year(year: i32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

const fn days_in_month(year: i32, month: u8) -> u8 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

impl FromStr for Timestamp {
    type Err = TimestampParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        parse_timestamp(s)
    }
}

impl fmt::Display for Timestamp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Howard Hinnant's civil_from_days algorithm (inverse of civil_days).
        let days = self.0.div_euclid(SECONDS_PER_DAY);
        let secs_of_day = self.0.rem_euclid(SECONDS_PER_DAY);
        let shifted_days = days + 719_468;
        let era = if shifted_days >= 0 {
            shifted_days
        } else {
            shifted_days - 146_096
        } / 146_097;
        let doe = shifted_days - era * 146_097;
        let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
        let base_year = yoe + era * 400;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let month_prime = (5 * doy + 2) / 153;
        let day = doy - (153 * month_prime + 2) / 5 + 1;
        let month = month_prime + if month_prime < 10 { 3 } else { -9 };
        let year = base_year + i64::from(month <= 2);

        let hour = secs_of_day / SECONDS_PER_HOUR;
        let minute = (secs_of_day % SECONDS_PER_HOUR) / 60;
        let second = secs_of_day % 60;
        write!(
            f,
            "{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z"
        )
    }
}

macro_rules! string_id_newtype {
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

string_id_newtype!(
    /// Multi-tenant isolation key separating independent workspaces, environments, or users.
    ScopeId
);

string_id_newtype!(
    /// Destination room, session, or agent identifier that would be woken.
    TargetId
);

string_id_newtype!(
    /// Canonical emitter key used for online `NO_REPLY` Beta-Bernoulli calibration
    /// (for example, `"chat:vip-lead"` or `"timer:inbox-poller"`).
    SourceKey
);

string_id_newtype!(
    /// Unique identifier of an ingested signal within a [`ScopeId`].
    SignalId
);

/// Transport or origin channel over which an external stimulus arrived.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChannelKind {
    /// One-to-one direct message.
    DirectMessage,
    /// Message inside a multi-party group room (with or without `@mention`).
    GroupMention,
    /// Asynchronous email thread.
    Email,
    /// Infrastructure, CI, security, or monitoring outage alert.
    SystemAlert,
    /// Upstream truth invalidation emitted by a belief revision system (such as `bunyan-revision`).
    RevisionInvalidation,
    /// Periodic background polling heartbeat or scheduled timer tick.
    ScheduledTimer,
}

impl ChannelKind {
    /// Stable lowercase wire identifier for storage and JSON schemas.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DirectMessage => "direct_message",
            Self::GroupMention => "group_mention",
            Self::Email => "email",
            Self::SystemAlert => "system_alert",
            Self::RevisionInvalidation => "revision_invalidation",
            Self::ScheduledTimer => "scheduled_timer",
        }
    }
}

impl fmt::Display for ChannelKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Error returned when parsing a [`ChannelKind`] from text.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[error(
    "unknown channel kind '{0}': expected direct_message, group_mention, email, system_alert, revision_invalidation, or scheduled_timer"
)]
pub struct ChannelParseError(String);

impl FromStr for ChannelKind {
    type Err = ChannelParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "direct_message" | "dm" => Ok(Self::DirectMessage),
            "group_mention" | "mention" | "group" => Ok(Self::GroupMention),
            "email" | "mail" => Ok(Self::Email),
            "system_alert" | "alert" => Ok(Self::SystemAlert),
            "revision_invalidation" | "invalidation" | "tms" => Ok(Self::RevisionInvalidation),
            "scheduled_timer" | "timer" | "heartbeat" => Ok(Self::ScheduledTimer),
            _ => Err(ChannelParseError(s.to_owned())),
        }
    }
}

/// Ordered semantic urgency categories backing expected-stakes calculations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SignalCategory {
    /// Spam, unchanged polling, or marketing bulk traffic with zero stakes.
    Noise,
    /// Informational note worth summarizing later, not waking for immediately.
    Fyi,
    /// Peer coordination where batching a few messages produces better replies.
    Coordination,
    /// Requires concrete action on a bounded timescale.
    ActionRequired,
    /// Time-critical failure, security alert, or hard-deadline blocker.
    Critical,
}

/// Numeric utility weights assigned to each [`SignalCategory`].
///
/// The expected base stakes of a signal with category probabilities
/// `(q_0, ..., q_4)` is `V_base = sum_k q_k * weight_k`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CategoryWeights {
    /// Utility weight for [`SignalCategory::Noise`] (default `0.0`).
    pub noise: f64,
    /// Utility weight for [`SignalCategory::Fyi`] (default `1.5`).
    pub fyi: f64,
    /// Utility weight for [`SignalCategory::Coordination`] (default `5.0`).
    pub coordination: f64,
    /// Utility weight for [`SignalCategory::ActionRequired`] (default `12.0`).
    pub action_required: f64,
    /// Utility weight for [`SignalCategory::Critical`] (default `30.0`).
    pub critical: f64,
}

impl Default for CategoryWeights {
    fn default() -> Self {
        Self {
            noise: 0.0,
            fyi: 1.5,
            coordination: 5.0,
            action_required: 12.0,
            critical: 30.0,
        }
    }
}

/// Discrete probability distribution over the five [`SignalCategory`] levels.
///
/// Matches typed `Choice` outputs from small classifier models so ambiguity
/// stays explicit instead of collapsing into one opaque scalar too early.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CategoryDistribution {
    /// Probability mass on [`SignalCategory::Noise`].
    pub noise: f64,
    /// Probability mass on [`SignalCategory::Fyi`].
    pub fyi: f64,
    /// Probability mass on [`SignalCategory::Coordination`].
    pub coordination: f64,
    /// Probability mass on [`SignalCategory::ActionRequired`].
    pub action_required: f64,
    /// Probability mass on [`SignalCategory::Critical`].
    pub critical: f64,
}

impl CategoryDistribution {
    /// Constructs a distribution concentrated `1.0` on a single [`SignalCategory`].
    pub const fn pure(category: SignalCategory) -> Self {
        match category {
            SignalCategory::Noise => Self {
                noise: 1.0,
                fyi: 0.0,
                coordination: 0.0,
                action_required: 0.0,
                critical: 0.0,
            },
            SignalCategory::Fyi => Self {
                noise: 0.0,
                fyi: 1.0,
                coordination: 0.0,
                action_required: 0.0,
                critical: 0.0,
            },
            SignalCategory::Coordination => Self {
                noise: 0.0,
                fyi: 0.0,
                coordination: 1.0,
                action_required: 0.0,
                critical: 0.0,
            },
            SignalCategory::ActionRequired => Self {
                noise: 0.0,
                fyi: 0.0,
                coordination: 0.0,
                action_required: 1.0,
                critical: 0.0,
            },
            SignalCategory::Critical => Self {
                noise: 0.0,
                fyi: 0.0,
                coordination: 0.0,
                action_required: 0.0,
                critical: 1.0,
            },
        }
    }

    /// Clamps negative/non-finite masses to zero and normalizes the distribution
    /// to sum to `1.0` (falling back to pure [`SignalCategory::Fyi`] if empty).
    #[must_use]
    pub fn normalized(self) -> Self {
        let clamp = |x: f64| if x.is_finite() && x > 0.0 { x } else { 0.0 };
        let n = clamp(self.noise);
        let f = clamp(self.fyi);
        let c = clamp(self.coordination);
        let a = clamp(self.action_required);
        let cr = clamp(self.critical);
        let sum = n + f + c + a + cr;
        if sum <= f64::EPSILON {
            return Self::pure(SignalCategory::Fyi);
        }
        Self {
            noise: n / sum,
            fyi: f / sum,
            coordination: c / sum,
            action_required: a / sum,
            critical: cr / sum,
        }
    }

    /// Computes expected base stakes `V_base = sum_k q_k * w_k`.
    pub fn expected_stakes(self, weights: &CategoryWeights) -> f64 {
        let dist = self.normalized();
        dist.noise * weights.noise
            + dist.fyi * weights.fyi
            + dist.coordination * weights.coordination
            + dist.action_required * weights.action_required
            + dist.critical * weights.critical
    }
}

/// Deterministic structural metadata already known before running any model.
///
/// Tier 0 inspects only these cheap headers and database flags in microseconds.
#[expect(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct KnownContext {
    /// Sender appears in the VIP / high-priority contacts table.
    pub is_vip_sender: bool,
    /// Optional active-goal rank (`1` = top priority active commitment).
    pub goal_rank: Option<u8>,
    /// Hard external deadline (such as a scheduled meeting, demo, or cut-off).
    pub valid_until: Option<Timestamp>,
    /// Email or feed includes an automated `List-Unsubscribe` header.
    pub has_list_unsubscribe: bool,
    /// Precedence header or classifier marks this as bulk / automated mailing.
    pub is_bulk: bool,
    /// Timer poll compared hashes/revision IDs and saw zero state changes.
    pub state_unchanged: bool,
    /// Target agent or user was explicitly `@mentioned` in a room.
    pub explicit_mention: bool,
}

impl KnownContext {
    /// Marks the sender as VIP.
    #[must_use]
    pub const fn with_vip(mut self, is_vip: bool) -> Self {
        self.is_vip_sender = is_vip;
        self
    }

    /// Sets the active goal rank (`1` = highest priority).
    #[must_use]
    pub const fn with_goal_rank(mut self, rank: u8) -> Self {
        self.goal_rank = Some(rank);
        self
    }

    /// Attaches an external deadline timestamp.
    #[must_use]
    pub const fn with_valid_until(mut self, deadline: Timestamp) -> Self {
        self.valid_until = Some(deadline);
        self
    }

    /// Marks the message as carrying a `List-Unsubscribe` header.
    #[must_use]
    pub const fn with_list_unsubscribe(mut self, flag: bool) -> Self {
        self.has_list_unsubscribe = flag;
        self
    }

    /// Marks the message as bulk/automated distribution.
    #[must_use]
    pub const fn with_bulk(mut self, flag: bool) -> Self {
        self.is_bulk = flag;
        self
    }

    /// Marks a scheduled poll as having unchanged observed state.
    #[must_use]
    pub const fn with_state_unchanged(mut self, unchanged: bool) -> Self {
        self.state_unchanged = unchanged;
        self
    }

    /// Marks an explicit `@mention` targeting the agent.
    #[must_use]
    pub const fn with_explicit_mention(mut self, mentioned: bool) -> Self {
        self.explicit_mention = mentioned;
        self
    }
}

/// Incoming stimulus evaluated by the wake cascade.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Signal {
    /// Multi-tenant isolation scope.
    pub scope: ScopeId,
    /// Unique signal identifier within `scope`.
    pub id: SignalId,
    /// Target room or agent that would be woken.
    pub target: TargetId,
    /// Source key tracked by online calibration.
    pub source: SourceKey,
    /// Transport or event channel.
    pub channel: ChannelKind,
    /// UTC timestamp when the signal arrived.
    pub received_at: Timestamp,
    /// Short subject line, excerpt, or summary text inspected by Tier 1 if needed.
    pub summary: String,
    /// Cheap deterministic metadata already available at arrival.
    pub context: KnownContext,
}

impl Signal {
    /// Constructs a new [`Signal`] with default empty [`KnownContext`].
    pub fn new(
        scope: impl Into<ScopeId>,
        id: impl Into<SignalId>,
        target: impl Into<TargetId>,
        source: impl Into<SourceKey>,
        channel: ChannelKind,
        received_at: Timestamp,
        summary: impl Into<String>,
    ) -> Self {
        Self {
            scope: scope.into(),
            id: id.into(),
            target: target.into(),
            source: source.into(),
            channel,
            received_at,
            summary: summary.into(),
            context: KnownContext::default(),
        }
    }

    /// Replaces the deterministic [`KnownContext`] on this signal.
    #[must_use]
    pub fn with_context(mut self, context: KnownContext) -> Self {
        self.context = context;
        self
    }
}

/// Which cascade tier produced the [`SignalClassification`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClassificationTier {
    /// Handled strictly by deterministic rules and metadata (`< 1 ms`, zero models).
    Tier0Deterministic,
    /// Escalated to an optional fast System-1 [`SignalClassifier`](crate::cascade::SignalClassifier).
    Tier1Classifier,
}

/// Structured salience estimate produced by Tier 0 or Tier 1 before `VoC` gating.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SignalClassification {
    /// Cascade tier that resolved this signal.
    pub tier: ClassificationTier,
    /// Probability distribution across the five urgency categories.
    pub category_probs: CategoryDistribution,
    /// Expected stakes `V = V_base * hard_deadline_multiplier`.
    pub expected_stakes: f64,
    /// Prior probability `p_cls in (0, 1)` that waking produces meaningful action.
    pub action_likelihood: f64,
    /// Decay timescale `tau` (seconds) governing how fast waiting destroys value.
    pub decay_tau_secs: f64,
    /// Multiplicative urgency boost from `context.valid_until` (`>= 1.0`).
    pub hard_deadline_multiplier: f64,
    /// Present when Tier 0 suppresses the signal immediately without buffering.
    pub suppress_reason: Option<String>,
    /// Human-readable audit rationale.
    pub rationale: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestamp_roundtrips_civil_and_rfc3339() {
        let ts = Timestamp::from_ymd_hms(2026, 12, 5, 10, 15, 30);
        let text = ts.to_string();
        assert_eq!(text, "2026-12-05T10:15:30Z");
        assert_eq!(parse_timestamp(&text).expect("valid rfc3339"), ts);
        assert_eq!(ts.hour_of_day_utc(), 10);
        assert_eq!(
            parse_timestamp("2026-12-05").expect("date only"),
            Timestamp::from_ymd(2026, 12, 5)
        );
        assert!(parse_timestamp("2026-02-29").is_err());
    }

    #[test]
    fn distribution_normalizes_and_computes_expected_stakes() {
        let weights = CategoryWeights::default();
        let dist = CategoryDistribution {
            noise: 0.0,
            fyi: 0.0,
            coordination: 0.0,
            action_required: 0.60,
            critical: 0.40,
        };
        let expected = dist.expected_stakes(&weights);
        assert!((expected - 19.2).abs() < 1e-12);
    }
}
