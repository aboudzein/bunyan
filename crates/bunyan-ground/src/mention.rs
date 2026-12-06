//! Primitive types for scoped mentions, raw claims, external keys, polarity,
//! cardinality, and dependency-free UTC timestamps.
//!
//! Everything downstream in `bunyan-ground` starts from typed observations rather
//! than unanchored prose strings. A [`Mention`] captures *who or what* was
//! referred to along with optional deterministic [`ExternalKey`]s and typed
//! [`ContextEdge`] neighbors inside a [`ScopeId`], while a [`RawClaim`] carries
//! an uncanonicalized assertion, retraction, or speculation plus an optional
//! [`RawTemporalExpr`].

use std::fmt;
use std::str::FromStr;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Number of seconds in one canonical 24-hour UTC day (`86_400`).
pub const SECONDS_PER_DAY: i64 = 86_400;

/// Number of seconds in one canonical UTC hour (`3_600`).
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

/// Day of week in UTC, useful for deterministic relative-date resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Weekday {
    /// Monday (`0` days since Monday).
    Monday,
    /// Tuesday (`1` day since Monday).
    Tuesday,
    /// Wednesday (`2` days since Monday).
    Wednesday,
    /// Thursday (`3` days since Monday).
    Thursday,
    /// Friday (`4` days since Monday).
    Friday,
    /// Saturday (`5` days since Monday).
    Saturday,
    /// Sunday (`6` days since Monday).
    Sunday,
}

impl Weekday {
    /// Returns the zero-based offset from Monday (`Monday = 0 .. Sunday = 6`).
    pub const fn days_since_monday(self) -> u8 {
        match self {
            Self::Monday => 0,
            Self::Tuesday => 1,
            Self::Wednesday => 2,
            Self::Thursday => 3,
            Self::Friday => 4,
            Self::Saturday => 5,
            Self::Sunday => 6,
        }
    }

    /// Lowercase English name of the weekday.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Monday => "monday",
            Self::Tuesday => "tuesday",
            Self::Wednesday => "wednesday",
            Self::Thursday => "thursday",
            Self::Friday => "friday",
            Self::Saturday => "saturday",
            Self::Sunday => "sunday",
        }
    }
}

impl fmt::Display for Weekday {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Error returned when parsing a [`Weekday`] name.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[error("unknown weekday '{0}'")]
pub struct WeekdayParseError(pub String);

impl FromStr for Weekday {
    type Err = WeekdayParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let norm = s.trim().to_ascii_lowercase();
        let trimmed = norm.strip_suffix('s').unwrap_or(&norm);
        match trimmed {
            "mon" | "monday" => Ok(Self::Monday),
            "tue" | "tues" | "tuesday" => Ok(Self::Tuesday),
            "wed" | "wednesday" => Ok(Self::Wednesday),
            "thu" | "thur" | "thurs" | "thursday" => Ok(Self::Thursday),
            "fri" | "friday" => Ok(Self::Friday),
            "sat" | "saturday" => Ok(Self::Saturday),
            "sun" | "sunday" => Ok(Self::Sunday),
            _ => Err(WeekdayParseError(s.to_owned())),
        }
    }
}

/// Dependency-free UTC timestamp stored as signed Unix epoch seconds.
///
/// Uses Howard Hinnant's proleptic Gregorian calendar algorithms so all date,
/// weekday, and interval arithmetic stays deterministic and free of external
/// datetime crates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Timestamp(pub i64);

impl Timestamp {
    /// Creates a UTC timestamp from signed Unix epoch seconds.
    pub const fn from_secs(secs: i64) -> Self {
        Self(secs)
    }

    /// Returns signed Unix epoch seconds.
    pub const fn as_secs(self) -> i64 {
        self.0
    }

    /// Returns the current system wall-clock UTC timestamp.
    pub fn now() -> Self {
        let secs = match SystemTime::now().duration_since(UNIX_EPOCH) {
            Ok(d) => i64::try_from(d.as_secs()).unwrap_or(i64::MAX),
            Err(e) => -i64::try_from(e.duration().as_secs()).unwrap_or(i64::MAX),
        };
        Self(secs)
    }

    /// Constructs UTC midnight (`00:00:00Z`) for the given Gregorian date.
    pub fn from_ymd(year: i32, month: u8, day: u8) -> Self {
        Self::from_ymd_hms(year, month, day, 0, 0, 0)
    }

    /// Constructs a UTC timestamp from Gregorian calendar components.
    pub fn from_ymd_hms(year: i32, month: u8, day: u8, hour: u8, minute: u8, second: u8) -> Self {
        let days = civil_days(year, month.clamp(1, 12), day.clamp(1, 31));
        let h = i64::from(hour.min(23));
        let min = i64::from(minute.min(59));
        let sec = i64::from(second.min(59));
        Self(days * SECONDS_PER_DAY + h * SECONDS_PER_HOUR + min * 60 + sec)
    }

    /// Converts this UTC timestamp into `(year, month, day)`.
    pub fn to_ymd(self) -> (i32, u8, u8) {
        let (y, m, d, _, _, _) = self.to_ymd_hms();
        (y, m, d)
    }

    /// Converts this UTC timestamp into `(year, month, day, hour, minute, second)`.
    pub fn to_ymd_hms(self) -> (i32, u8, u8, u8, u8, u8) {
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

        (
            i32::try_from(year).unwrap_or(i32::MAX),
            u8::try_from(month).unwrap_or(1),
            u8::try_from(day).unwrap_or(1),
            u8::try_from(hour).unwrap_or(0),
            u8::try_from(minute).unwrap_or(0),
            u8::try_from(second).unwrap_or(0),
        )
    }

    /// Formats the UTC calendar date as `YYYY-MM-DD`.
    pub fn to_iso_date(self) -> String {
        let (year, month, day) = self.to_ymd();
        format!("{year:04}-{month:02}-{day:02}")
    }

    /// Formats this timestamp as canonical UTC RFC3339 (`YYYY-MM-DDTHH:MM:SSZ`).
    pub fn to_iso8601(self) -> String {
        format!("{self}")
    }

    /// Truncates this timestamp down to `00:00:00Z` on the same UTC date.
    #[must_use]
    pub const fn day_start(self) -> Self {
        Self(self.0.div_euclid(SECONDS_PER_DAY) * SECONDS_PER_DAY)
    }

    /// Returns the UTC [`Weekday`] of this timestamp (`1970-01-01` was Thursday).
    pub const fn weekday(self) -> Weekday {
        let days = self.0.div_euclid(SECONDS_PER_DAY);
        match days.rem_euclid(7) {
            0 => Weekday::Thursday,
            1 => Weekday::Friday,
            2 => Weekday::Saturday,
            3 => Weekday::Sunday,
            4 => Weekday::Monday,
            5 => Weekday::Tuesday,
            _ => Weekday::Wednesday,
        }
    }

    /// Shifts this timestamp by `secs` seconds using saturating arithmetic.
    #[must_use]
    pub const fn plus_secs(self, secs: i64) -> Self {
        Self(self.0.saturating_add(secs))
    }

    /// Shifts this timestamp by `hours` hours using saturating arithmetic.
    #[must_use]
    pub const fn plus_hours(self, hours: i64) -> Self {
        Self(
            self.0
                .saturating_add(hours.saturating_mul(SECONDS_PER_HOUR)),
        )
    }

    /// Shifts this timestamp by `days` 24-hour days using saturating arithmetic.
    #[must_use]
    pub const fn plus_days(self, days: i64) -> Self {
        Self(self.0.saturating_add(days.saturating_mul(SECONDS_PER_DAY)))
    }
}

const fn civil_days(year: i32, month: u8, day: u8) -> i64 {
    let m = month as i64;
    let d = day as i64;
    let y = (year as i64) - if m <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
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

/// Parses a [`Timestamp`] from `YYYY-MM-DD`, `YYYY-MM-DDTHH:MM:SSZ`, or
/// signed Unix epoch seconds.
///
/// # Errors
///
/// Returns [`TimestampParseError`] when `raw` does not match any supported format
/// or contains out-of-range calendar components.
pub fn parse_timestamp(raw: &str) -> Result<Timestamp, TimestampParseError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(TimestampParseError {
            input: raw.to_owned(),
        });
    }

    if let Ok(secs) = trimmed.parse::<i64>() {
        return Ok(Timestamp::from_secs(secs));
    }

    let (date_part, time_part) = if let Some((d, t)) = trimmed.split_once('T') {
        (d, Some(t))
    } else if let Some((d, t)) = trimmed.split_once('t') {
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
        .or_else(|| time_part.strip_suffix('z'))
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

impl FromStr for Timestamp {
    type Err = TimestampParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        parse_timestamp(s)
    }
}

impl fmt::Display for Timestamp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (year, month, day, hour, minute, second) = self.to_ymd_hms();
        write!(
            f,
            "{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z"
        )
    }
}

/// Half-open UTC validity interval `[start, end)`.
///
/// `end == None` represents an open-ended interval `[start, +infinity)`.
/// A finite interval is valid only when `start < end`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TimeInterval {
    /// Inclusive lower bound in UTC seconds.
    pub start: Timestamp,
    /// Exclusive upper bound in UTC seconds, or `None` if still active.
    pub end: Option<Timestamp>,
}

impl TimeInterval {
    /// Creates a bounded half-open interval `[start, end)`.
    pub const fn new(start: Timestamp, end: Timestamp) -> Self {
        Self {
            start,
            end: Some(end),
        }
    }

    /// Creates an open-ended interval `[start, +infinity)`.
    pub const fn open_from(start: Timestamp) -> Self {
        Self { start, end: None }
    }

    /// Returns `true` when `end` is either open (`None`) or strictly after `start`.
    pub const fn is_valid(self) -> bool {
        match self.end {
            None => true,
            Some(end) => self.start.0 < end.0,
        }
    }
}

/// Temporal expression attached to a [`RawClaim`] prior to UTC anchoring.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RawTemporalExpr {
    /// Relative or semi-structured phrase resolved deterministically against `observed_at`.
    Relative {
        /// Phrase such as `"yesterday"`, `"last Tuesday"`, `"two Mondays ago"`, or `"until 2026-12-10"`.
        text: String,
    },
    /// Already resolved explicit half-open interval `[start, end)`.
    Explicit {
        /// Exact UTC interval.
        interval: TimeInterval,
    },
    /// Explicit start and optional end expressions evaluated against `observed_at`.
    Range {
        /// Start temporal expression.
        start_expr: String,
        /// Optional exclusive end temporal expression.
        end_expr: Option<String>,
    },
}

impl RawTemporalExpr {
    /// Wraps a relative temporal phrase.
    pub fn relative(text: impl Into<String>) -> Self {
        Self::Relative { text: text.into() }
    }

    /// Wraps an already anchored [`TimeInterval`].
    pub const fn explicit(interval: TimeInterval) -> Self {
        Self::Explicit { interval }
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
                Self(value.to_owned())
            }
        }

        impl From<String> for $name {
            fn from(value: String) -> Self {
                Self(value)
            }
        }
    };
}

string_id_newtype!(
    /// Multi-tenant workspace, team, or agent scope key.
    ScopeId
);
string_id_newtype!(
    /// Canonical entity identifier inside a [`ScopeId`].
    EntityId
);
string_id_newtype!(
    /// Raw surface mention identifier inside a [`ScopeId`].
    MentionId
);
string_id_newtype!(
    /// Canonical `snake_case` predicate / attribute key for downstream claim slots.
    AttributeKey
);
string_id_newtype!(
    /// Identifier of a persisted entity-resolution [`DecisionReceipt`](crate::gate::DecisionReceipt).
    DecisionId
);
string_id_newtype!(
    /// Deterministic clustering event identifier.
    EventId
);

/// Deterministic external identifier attached to a [`Mention`] or canonical entity.
///
/// External keys power the **Stage 0 fast-path** in [`crate::external_key`]:
/// matching `(kind, value)` links immediately with zero scorer or LLM cost,
/// while differing values for an `exclusive` `kind` trigger a hard `Cannot-Link`
/// constraint (for instance, `"deploy_env" = "production"` vs `"deploy_env" = "demo"`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ExternalKey {
    /// Key namespace such as `"github_repo"`, `"deploy_env"`, `"k8s_uid"`, or `"email"`.
    pub kind: String,
    /// Identifier value inside `kind`, such as `"org/checkout-api"` or `"production"`.
    pub value: String,
    /// Whether one entity may hold at most one distinct value for `kind`.
    #[serde(default = "default_true")]
    pub exclusive: bool,
}

const fn default_true() -> bool {
    true
}

impl ExternalKey {
    /// Creates an exclusive external key (`kind` permits at most one value per entity).
    pub fn exclusive(kind: impl Into<String>, value: impl Into<String>) -> Self {
        Self {
            kind: kind.into(),
            value: value.into(),
            exclusive: true,
        }
    }

    /// Creates a non-exclusive external key (an entity may accumulate multiple values).
    pub fn non_exclusive(kind: impl Into<String>, value: impl Into<String>) -> Self {
        Self {
            kind: kind.into(),
            value: value.into(),
            exclusive: false,
        }
    }

    /// Canonical lowercase trimmed `kind`.
    pub fn normalized_kind(&self) -> String {
        self.kind.trim().to_ascii_lowercase()
    }

    /// Canonical lowercase trimmed `value`.
    pub fn normalized_value(&self) -> String {
        self.value.trim().to_ascii_lowercase()
    }

    /// Normalized `(kind, value)` comparison tuple.
    pub fn normalized_pair(&self) -> (String, String) {
        (self.normalized_kind(), self.normalized_value())
    }
}

/// Coarse entity kind used for type guards and domain/range compatibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[derive(Default)]
pub enum EntityType {
    /// Human developer, operator, or stakeholder.
    Person,
    /// Running software service, API, or microservice.
    Service,
    /// Source repository or package.
    Repository,
    /// Runtime environment (`production`, `staging`, `demo`).
    Environment,
    /// Team, organization, or vendor.
    Organization,
    /// Infrastructure cluster, database, or platform component.
    System,
    /// Design document, runbook, or ticket.
    Document,
    /// Build artifact, release tarball, or container image.
    Artifact,
    /// Abstract technical concept or standard.
    Concept,
    /// Unspecified type (compatible with every other [`EntityType`]).
    #[default]
    Unknown,
}

impl EntityType {
    /// Returns `true` when two types can refer to the same real-world entity.
    ///
    /// [`EntityType::Unknown`] is compatible with every type; distinct concrete
    /// types (such as [`EntityType::Person`] vs [`EntityType::Service`]) are
    /// incompatible and trigger a Stage 0 `Cannot-Link` guard.
    pub const fn is_compatible(self, other: Self) -> bool {
        matches!(self, Self::Unknown)
            || matches!(other, Self::Unknown)
            || (self as u8) == (other as u8)
    }

    /// Lowercase canonical label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Person => "person",
            Self::Service => "service",
            Self::Repository => "repository",
            Self::Environment => "environment",
            Self::Organization => "organization",
            Self::System => "system",
            Self::Document => "document",
            Self::Artifact => "artifact",
            Self::Concept => "concept",
            Self::Unknown => "unknown",
        }
    }
}

impl fmt::Display for EntityType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Error returned when parsing an [`EntityType`].
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[error("unknown entity type '{0}'")]
pub struct EntityTypeParseError(pub String);

impl FromStr for EntityType {
    type Err = EntityTypeParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "person" | "human" | "user" | "developer" => Ok(Self::Person),
            "service" | "api" | "svc" | "microservice" => Ok(Self::Service),
            "repository" | "repo" => Ok(Self::Repository),
            "environment" | "env" => Ok(Self::Environment),
            "organization" | "org" | "team" => Ok(Self::Organization),
            "system" | "infra" | "cluster" | "database" => Ok(Self::System),
            "document" | "doc" | "issue" | "ticket" => Ok(Self::Document),
            "artifact" | "release" | "package" | "image" => Ok(Self::Artifact),
            "concept" => Ok(Self::Concept),
            "unknown" | "" => Ok(Self::Unknown),
            _ => Err(EntityTypeParseError(s.to_owned())),
        }
    }
}

/// Epistemic stance of an extracted [`RawClaim`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[derive(Default)]
pub enum Polarity {
    /// Positive statement asserting that the attribute holds (`s = +1`).
    #[default]
    Assert,
    /// Negative/revocation statement retracting an earlier fact (`s = -1`).
    Retract,
    /// Hedged or hypothetical remark filtered out before belief emission (`s = 0`).
    Speculate,
}

impl Polarity {
    /// Canonical lowercase name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Assert => "assert",
            Self::Retract => "retract",
            Self::Speculate => "speculate",
        }
    }
}

impl fmt::Display for Polarity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Error returned when parsing [`Polarity`].
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[error("unknown polarity '{0}': expected assert, retract, or speculate")]
pub struct PolarityParseError(pub String);

impl FromStr for Polarity {
    type Err = PolarityParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "assert" | "affirm" | "positive" => Ok(Self::Assert),
            "retract" | "negate" | "negation" | "negative" => Ok(Self::Retract),
            "speculate" | "hedged" | "hypothetical" | "uncertain" => Ok(Self::Speculate),
            _ => Err(PolarityParseError(s.to_owned())),
        }
    }
}

/// Multiplicity constraint on a canonicalized attribute slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[derive(Default)]
pub enum Cardinality {
    /// Holds at most one uncontested active truth at a point in valid time.
    #[default]
    Functional,
    /// Allows multiple concurrent active values until explicitly retracted or expired.
    SetValued,
}

impl Cardinality {
    /// Canonical lowercase label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Functional => "functional",
            Self::SetValued => "set_valued",
        }
    }
}

impl fmt::Display for Cardinality {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Error returned when parsing [`Cardinality`].
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[error("unknown cardinality '{0}': expected functional or set_valued")]
pub struct CardinalityParseError(pub String);

impl FromStr for Cardinality {
    type Err = CardinalityParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "functional" => Ok(Self::Functional),
            "set_valued" | "set-valued" | "setvalued" => Ok(Self::SetValued),
            _ => Err(CardinalityParseError(s.to_owned())),
        }
    }
}

/// Co-occurrence or typed relational context edge attached to a [`Mention`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContextEdge {
    /// Relationship label such as `"owns"`, `"deploys_to"`, or `"collaborates_with"`.
    pub relation: String,
    /// Normalized neighbor node key inside the scope's Context/Relation Graph.
    pub neighbor: String,
    /// Non-negative edge weight (default `1.0`).
    #[serde(default = "default_weight")]
    pub weight: f64,
}

const fn default_weight() -> f64 {
    1.0
}

impl ContextEdge {
    /// Creates a unit-weight context edge to `neighbor`.
    pub fn new(relation: impl Into<String>, neighbor: impl Into<String>) -> Self {
        Self {
            relation: relation.into(),
            neighbor: neighbor.into(),
            weight: 1.0,
        }
    }

    /// Sets an explicit positive weight on this context edge.
    #[must_use]
    pub const fn with_weight(mut self, weight: f64) -> Self {
        self.weight = if weight.is_finite() && weight > 0.0 {
            weight
        } else {
            1.0
        };
        self
    }
}

/// Raw surface mention emitted by an upstream parser, LLM, or webhook.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Mention {
    /// Unique identifier within `scope`.
    pub id: MentionId,
    /// Multi-tenant isolation scope.
    pub scope: ScopeId,
    /// Surface string observed in text (e.g. `"Alex"`, `"Checkout API"`, `"the sandbox"`).
    pub surface: String,
    /// Optional entity kind.
    #[serde(default)]
    pub entity_type: EntityType,
    /// Deterministic external identifiers carried on the mention.
    #[serde(default)]
    pub external_keys: Vec<ExternalKey>,
    /// Context neighbors observed alongside this mention for graph tie-breaking.
    #[serde(default)]
    pub context_neighbors: Vec<ContextEdge>,
    /// Surrounding raw prose snippet used by lexical scoring and phrase splits.
    #[serde(default)]
    pub context_text: String,
    /// Observation UTC timestamp.
    pub observed_at: Timestamp,
    /// Provenance reference (ticket, message ID, commit SHA, or log span).
    #[serde(default)]
    pub source_ref: String,
}

impl Mention {
    /// Constructs a new [`Mention`] with sensible defaults.
    pub fn new(
        id: impl Into<MentionId>,
        scope: impl Into<ScopeId>,
        surface: impl Into<String>,
        entity_type: EntityType,
        observed_at: Timestamp,
    ) -> Self {
        Self {
            id: id.into(),
            scope: scope.into(),
            surface: surface.into(),
            entity_type,
            external_keys: Vec::new(),
            context_neighbors: Vec::new(),
            context_text: String::new(),
            observed_at,
            source_ref: String::new(),
        }
    }

    /// Attaches an [`ExternalKey`] for Stage 0 deterministic grounding.
    #[must_use]
    pub fn with_external_key(mut self, key: ExternalKey) -> Self {
        self.external_keys.push(key);
        self
    }

    /// Attaches a typed [`ContextEdge`] for Context/Relation Graph disambiguation.
    #[must_use]
    pub fn with_neighbor(
        mut self,
        relation: impl Into<String>,
        neighbor: impl Into<String>,
    ) -> Self {
        self.context_neighbors
            .push(ContextEdge::new(relation, neighbor));
        self
    }

    /// Sets surrounding prose context.
    #[must_use]
    pub fn with_context_text(mut self, text: impl Into<String>) -> Self {
        self.context_text = text.into();
        self
    }

    /// Sets provenance reference metadata.
    #[must_use]
    pub fn with_source_ref(mut self, source_ref: impl Into<String>) -> Self {
        self.source_ref = source_ref.into();
        self
    }
}

/// Uncanonicalized claim attached to a surface [`MentionId`] before EDC and
/// temporal grounding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RawClaim {
    /// Caller-assigned raw claim identifier.
    pub id: String,
    /// Multi-tenant isolation scope.
    pub scope: ScopeId,
    /// Subject mention whose cluster determines the grounded [`EntityId`].
    pub subject_mention_id: MentionId,
    /// Open-schema surface predicate (e.g. `"migrated off"`, `"runs on"`, `"maintains"`).
    pub raw_predicate: String,
    /// Optional context-aware predicate definition used by EDC Stage 2.
    #[serde(default)]
    pub predicate_definition: Option<String>,
    /// Claim value string (e.g. `"aws"`, `"v0.10.0"`, `"us-east-1"`).
    pub object_value: String,
    /// Optional object mention when the claim connects two grounded entities.
    #[serde(default)]
    pub object_mention_id: Option<MentionId>,
    /// Epistemic polarity (`Assert`, `Retract`, `Speculate`).
    #[serde(default)]
    pub polarity: Polarity,
    /// Optional unanchored temporal phrase or explicit interval.
    #[serde(default)]
    pub temporal: Option<RawTemporalExpr>,
    /// Epistemic authority label forwarded to `bunyan-revision` (e.g. `"observed"`).
    #[serde(default = "default_authority")]
    pub authority: String,
    /// Raw extraction confidence in `(0.0, 1.0]`.
    #[serde(default = "default_confidence")]
    pub confidence: f64,
    /// Observation UTC timestamp (also serves as relative-date anchor).
    pub observed_at: Timestamp,
    /// Provenance reference.
    #[serde(default)]
    pub source_ref: String,
}

fn default_authority() -> String {
    "reported".to_owned()
}

const fn default_confidence() -> f64 {
    0.85
}

impl RawClaim {
    /// Creates an assertive [`RawClaim`] about `subject_mention_id`.
    pub fn new(
        id: impl Into<String>,
        scope: impl Into<ScopeId>,
        subject_mention_id: impl Into<MentionId>,
        raw_predicate: impl Into<String>,
        object_value: impl Into<String>,
        observed_at: Timestamp,
    ) -> Self {
        Self {
            id: id.into(),
            scope: scope.into(),
            subject_mention_id: subject_mention_id.into(),
            raw_predicate: raw_predicate.into(),
            predicate_definition: None,
            object_value: object_value.into(),
            object_mention_id: None,
            polarity: Polarity::Assert,
            temporal: None,
            authority: default_authority(),
            confidence: default_confidence(),
            observed_at,
            source_ref: String::new(),
        }
    }

    /// Sets [`Polarity`].
    #[must_use]
    pub const fn with_polarity(mut self, polarity: Polarity) -> Self {
        self.polarity = polarity;
        self
    }

    /// Attaches a context-specific predicate definition for EDC Stage 2.
    #[must_use]
    pub fn with_definition(mut self, definition: impl Into<String>) -> Self {
        self.predicate_definition = Some(definition.into());
        self
    }

    /// Attaches an unanchored [`RawTemporalExpr`].
    #[must_use]
    pub fn with_temporal(mut self, temporal: RawTemporalExpr) -> Self {
        self.temporal = Some(temporal);
        self
    }

    /// Links an object mention so relational context edges populate automatically.
    #[must_use]
    pub fn with_object_mention(mut self, object_mention_id: impl Into<MentionId>) -> Self {
        self.object_mention_id = Some(object_mention_id.into());
        self
    }

    /// Sets epistemic authority label and extraction confidence.
    #[must_use]
    pub fn with_authority(mut self, authority: impl Into<String>, confidence: f64) -> Self {
        self.authority = authority.into();
        self.confidence = confidence.clamp(0.01, 1.0);
        self
    }

    /// Sets provenance reference.
    #[must_use]
    pub fn with_source_ref(mut self, source_ref: impl Into<String>) -> Self {
        self.source_ref = source_ref.into();
        self
    }
}
