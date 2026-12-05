//! Canonical claim-slot identity, multi-tenant scopes, cardinality semantics,
//! and dependency-free UTC timestamps.
//!
//! Before a belief revision engine can detect contradictions or supersede stale
//! facts, two incoming statements must agree on **what question they answer**.
//! If one component asserts `"latest_release = v0.9.0"` on `"repo:bunyan"` while
//! another asserts `"latest_release = v0.10.0"` on the same `(scope, entity,
//! attribute)` address, both claims target the same [`SlotKey`].
//!
//! # Key Ideas
//!
//! - **Multi-tenant isolation ([`ScopeId`]):** Every claim, conflict,
//!   dependency, and outbox invalidation event belongs to an explicit scope so
//!   independent workspaces, agents, or environments never bleed into one
//!   another.
//! - **Slot cardinality ([`Cardinality`]):**
//!   - [`Cardinality::Functional`] slots hold at most one uncontested active
//!     truth at any point in valid time (e.g., `latest_release`, `primary_region`).
//!     A conflicting concurrent claim either supersedes the incumbent or puts
//!     both into a [`Contested`](crate::claim::ClaimStatus::Contested) state.
//!   - [`Cardinality::SetValued`] slots permit many concurrent distinct active
//!     values (e.g., `supported_platforms`, `owners`, `tags`) unless explicitly
//!     retracted, expired, or individually superseded.
//! - **Dependency-free [`Timestamp`]:** UTC Unix epoch seconds (`i64`) with
//!   Howard Hinnant's civil-date conversions and a lightweight ISO-8601 / epoch
//!   parser, avoiding forced transitive datetime dependencies in core.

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
/// Storing signed `i64` epoch seconds keeps time comparisons exact, makes
/// serialization and SQLite storage trivial, and keeps bi-temporal math purely
/// arithmetic with zero external datetime crate coupling.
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
}

fn civil_days(year: i32, month: u8, day: u8) -> i64 {
    let m = i64::from(month);
    let d = i64::from(day);
    let y = i64::from(year) - i64::from(m <= 2);
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400; // [0, 399]
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1; // [0, 365]
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy; // [0, 146096]
    era * 146_097 + doe - 719_468
}

/// Parses a [`Timestamp`] from `YYYY-MM-DD`, `YYYY-MM-DDTHH:MM:SSZ` (with optional
/// fractional seconds), or signed Unix epoch seconds.
///
/// # Errors
///
/// Returns [`TimestampParseError`] if `raw` does not match any supported format or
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

            /// Returns the underlying identifier string slice.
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
    /// Multi-tenant isolation key separating independent workspaces, agents, or environments.
    ScopeId
);

string_id_newtype!(
    /// Canonical subject identifier inside a scope (for example, `"repo:bunyan"` or `"service:auth"`).
    EntityKey
);

string_id_newtype!(
    /// Canonical attribute/predicate name for an entity (for example, `"latest_release"`).
    AttributeKey
);

/// Multiplicity constraint governing how many uncontested active claims a slot can hold simultaneously.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Cardinality {
    /// At most one uncontested active value may hold during overlapping valid time.
    ///
    /// Examples: `latest_release`, `primary_region`, `owner`.
    Functional,
    /// Many distinct values may remain simultaneously active over overlapping valid time.
    ///
    /// Examples: `supported_targets`, `maintainers`, `tags`.
    SetValued,
}

impl fmt::Display for Cardinality {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Functional => f.write_str("functional"),
            Self::SetValued => f.write_str("set_valued"),
        }
    }
}

/// Error returned when parsing a [`Cardinality`] from text.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[error("invalid cardinality '{0}': expected 'functional' or 'set_valued'")]
pub struct CardinalityParseError(pub String);

impl FromStr for Cardinality {
    type Err = CardinalityParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "functional" => Ok(Self::Functional),
            "set_valued" | "set-valued" | "set" => Ok(Self::SetValued),
            other => Err(CardinalityParseError(other.to_owned())),
        }
    }
}

/// Canonical address of a mutable belief proposition: `(scope, entity, attribute)` plus [`Cardinality`].
///
/// Two claims compete for truth if and only if they share the same `(scope, entity, attribute)`
/// address and overlap in valid time.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SlotKey {
    /// Multi-tenant scope owning this slot.
    pub scope: ScopeId,
    /// Subject entity identifier.
    pub entity: EntityKey,
    /// Attribute/predicate name on the entity.
    pub attribute: AttributeKey,
    /// Functional (single-valued) vs. set-valued concurrency rule.
    pub cardinality: Cardinality,
}

impl SlotKey {
    /// Creates a [`Cardinality::Functional`] slot key.
    pub fn functional(
        scope: impl Into<ScopeId>,
        entity: impl Into<EntityKey>,
        attribute: impl Into<AttributeKey>,
    ) -> Self {
        Self {
            scope: scope.into(),
            entity: entity.into(),
            attribute: attribute.into(),
            cardinality: Cardinality::Functional,
        }
    }

    /// Creates a [`Cardinality::SetValued`] slot key.
    pub fn set_valued(
        scope: impl Into<ScopeId>,
        entity: impl Into<EntityKey>,
        attribute: impl Into<AttributeKey>,
    ) -> Self {
        Self {
            scope: scope.into(),
            entity: entity.into(),
            attribute: attribute.into(),
            cardinality: Cardinality::SetValued,
        }
    }

    /// Returns `true` when `self` and `other` address the same `(scope, entity, attribute)`
    /// regardless of cardinality.
    pub fn same_address(&self, other: &Self) -> bool {
        self.scope == other.scope
            && self.entity == other.entity
            && self.attribute == other.attribute
    }
}

impl fmt::Display for SlotKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}.{}", self.scope, self.entity, self.attribute)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestamp_roundtrips_civil_and_rfc3339() {
        let ts = Timestamp::from_ymd_hms(2026, 12, 5, 14, 30, 5);
        let text = ts.to_string();
        assert_eq!(text, "2026-12-05T14:30:05Z");
        assert_eq!(parse_timestamp(&text).expect("valid rfc3339"), ts);
        assert_eq!(
            parse_timestamp("2026-12-05").expect("date only"),
            Timestamp::from_ymd(2026, 12, 5)
        );
        assert_eq!(
            parse_timestamp(&ts.unix_secs().to_string()).expect("unix secs"),
            ts
        );
        assert!(parse_timestamp("2026-02-30").is_err());
        assert!(parse_timestamp("not-a-timestamp").is_err());
    }

    #[test]
    fn slot_address_equality_ignores_cardinality() {
        let a = SlotKey::functional("prod", "repo:bunyan", "latest_release");
        let b = SlotKey::set_valued("prod", "repo:bunyan", "latest_release");
        assert!(a.same_address(&b));
        assert_eq!(a.to_string(), "prod/repo:bunyan.latest_release");
    }
}
