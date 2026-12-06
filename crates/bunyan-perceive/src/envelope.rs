//! Conversation envelope types, dependency-free UTC timestamps,
//! deterministic deictic bindings, and additive-only structured anchor extraction.
//!
//! Before calling any local model, `bunyan-perceive` wraps the incoming message
//! in a [`PerceptionEnvelope`] carrying who spoke ([`SenderIdentity`]), to whom,
//! when ([`Timestamp`]), any `reply_to` parent, active [`OpenProposal`]s, and
//! [`RecentTurn`] history. From that envelope we deterministically:
//!
//! 1. Bind first- and second-person pronouns (`"I"`, `"me"`, `"you"`, `"أنا"`,
//!    `"أنت"`) to concrete identities and relative date cues (`"today"`,
//!    `"tomorrow"`, `"بكرة"`) to exact UTC calendar dates via
//!    [`resolve_deictic_bindings`].
//! 2. Extract structured anchors (emails, URLs, PR references, task keys, and
//!    ISO timestamps) via [`DeterministicKeyExtractor`] in strictly additive
//!    mode — human prose is never stripped or altered.

use std::collections::BTreeSet;
use std::fmt;
use std::str::FromStr;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Number of seconds in one canonical UTC minute (`60`).
pub const SECONDS_PER_MINUTE: i64 = 60;

/// Number of seconds in one canonical UTC hour (`3_600`).
pub const SECONDS_PER_HOUR: i64 = 3_600;

/// Number of seconds in one canonical 24-hour UTC day (`86_400`).
pub const SECONDS_PER_DAY: i64 = 86_400;

/// Error returned when parsing a [`Timestamp`] from text.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[error(
    "invalid timestamp '{input}': expected RFC3339 UTC (YYYY-MM-DD or YYYY-MM-DDTHH:MM:SSZ) or signed Unix epoch seconds"
)]
pub struct TimestampParseError {
    /// Unparseable input string.
    pub input: String,
}

/// Top-level error type for all `bunyan-perceive` operations.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum PerceiveError {
    /// Caller supplied an empty or malformed envelope, identifier, or argument.
    #[error("invalid perception input: {0}")]
    InvalidInput(String),
    /// Model output violated the strict wire schema or failed JSON parsing.
    #[error("schema parse failure: {0}")]
    SchemaParse(String),
    /// Invalid calibration, cascade, or policy configuration.
    #[error("invalid perception config: {0}")]
    InvalidConfig(String),
    /// Upstream `PerceptionModel` or `EntailmentVerifier` reported an error.
    #[error("model port failure: {0}")]
    ModelFailure(String),
    /// Storage backend error (in-memory or optional SQLite adapter).
    #[error("storage error: {0}")]
    Storage(String),
    /// Timestamp parsing error.
    #[error(transparent)]
    TimestampParse(#[from] TimestampParseError),
}

/// Dependency-free UTC timestamp stored as signed Unix epoch seconds.
///
/// Uses Howard Hinnant's proleptic Gregorian calendar arithmetic so all UTC
/// formatting, relative date binding, and snapshot persistence stay deterministic
/// without pulling in external datetime crates.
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

    /// Constructs UTC midnight (`00:00:00Z`) for a Gregorian calendar date.
    pub fn from_ymd(year: i32, month: u8, day: u8) -> Self {
        Self::from_ymd_hms(year, month, day, 0, 0, 0)
    }

    /// Constructs a UTC timestamp from Gregorian calendar components.
    pub fn from_ymd_hms(year: i32, month: u8, day: u8, hour: u8, minute: u8, second: u8) -> Self {
        let days = civil_days(year, month.clamp(1, 12), day.clamp(1, 31));
        let h = i64::from(hour.min(23));
        let min = i64::from(minute.min(59));
        let sec = i64::from(second.min(59));
        Self(days * SECONDS_PER_DAY + h * SECONDS_PER_HOUR + min * SECONDS_PER_MINUTE + sec)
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
        let minute = (secs_of_day % SECONDS_PER_HOUR) / SECONDS_PER_MINUTE;
        let second = secs_of_day % SECONDS_PER_MINUTE;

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

    /// Shifts this timestamp by `secs` seconds using saturating arithmetic.
    #[must_use]
    pub const fn plus_secs(self, secs: i64) -> Self {
        Self(self.0.saturating_add(secs))
    }

    /// Shifts this timestamp by `mins` minutes using saturating arithmetic.
    #[must_use]
    pub const fn plus_mins(self, mins: i64) -> Self {
        Self(
            self.0
                .saturating_add(mins.saturating_mul(SECONDS_PER_MINUTE)),
        )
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
/// Returns [`TimestampParseError`] if `raw` does not match a supported format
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
    if parts.next().is_some() || y_str.len() != 4 || m_str.len() != 2 || d_str.len() != 2 {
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
    /// Multi-tenant workspace, team, or agent isolation scope.
    ScopeId
);
string_id_newtype!(
    /// Unique identifier of an incoming perception envelope within a scope.
    EnvelopeId
);
string_id_newtype!(
    /// Identifier of a conversational turn inside an envelope context window.
    TurnId
);
string_id_newtype!(
    /// Identifier of an active open proposal eligible for short confirmation.
    ProposalId
);
string_id_newtype!(
    /// Identifier of a message sender or recipient participant.
    SenderId
);
string_id_newtype!(
    /// Identifier of a completed perception decision receipt.
    DecisionId
);
string_id_newtype!(
    /// Identifier of an accepted verified claim forwarded downstream.
    ClaimId
);

/// Deterministic external identifier matching `bunyan-ground`'s `ExternalKey` layout.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ExternalKey {
    /// Key namespace such as `"sender_id"`, `"email"`, `"url"`, `"pr_ref"`, or `"task_key"`.
    pub kind: String,
    /// Identifier value inside `kind`.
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

/// Participant metadata attached to an incoming turn or envelope.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SenderIdentity {
    /// Stable participant identifier.
    pub id: SenderId,
    /// Canonical display name used when resolving `"I"` / `"me"` / `"you"`.
    pub display_name: String,
    /// Optional chat/mail handle (e.g. `@maya` or `maya@example.com`).
    #[serde(default)]
    pub handle: Option<String>,
    /// Deterministic external identifiers attached to this participant.
    #[serde(default)]
    pub external_keys: Vec<ExternalKey>,
}

impl SenderIdentity {
    /// Creates a participant identity from `id` and `display_name`.
    pub fn new(id: impl Into<SenderId>, display_name: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            display_name: display_name.into(),
            handle: None,
            external_keys: Vec::new(),
        }
    }

    /// Attaches a participant handle.
    #[must_use]
    pub fn with_handle(mut self, handle: impl Into<String>) -> Self {
        self.handle = Some(handle.into());
        self
    }

    /// Appends an [`ExternalKey`] to this participant.
    #[must_use]
    pub fn with_external_key(mut self, key: ExternalKey) -> Self {
        self.external_keys.push(key);
        self
    }

    /// Returns the primary [`ExternalKey`] used for deterministic deictic binding.
    pub fn canonical_key(&self) -> ExternalKey {
        self.external_keys
            .first()
            .cloned()
            .unwrap_or_else(|| ExternalKey::exclusive("sender_id", self.id.as_str()))
    }
}

/// Prior conversational turn included for context and deictic resolution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecentTurn {
    /// Unique turn identifier.
    pub turn_id: TurnId,
    /// Speaker of the prior turn.
    pub sender: SenderIdentity,
    /// UTC timestamp of the prior turn.
    pub timestamp: Timestamp,
    /// Exact original text of the prior turn.
    pub text: String,
}

impl RecentTurn {
    /// Constructs a [`RecentTurn`].
    pub fn new(
        turn_id: impl Into<TurnId>,
        sender: SenderIdentity,
        timestamp: Timestamp,
        text: impl Into<String>,
    ) -> Self {
        Self {
            turn_id: turn_id.into(),
            sender,
            timestamp,
            text: text.into(),
        }
    }
}

/// Parent message being replied to directly.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplyContext {
    /// Turn identifier of the parent message.
    pub turn_id: TurnId,
    /// Sender name of the parent message.
    pub sender_name: String,
    /// Exact original text of the parent message.
    pub text: String,
}

impl ReplyContext {
    /// Constructs a [`ReplyContext`].
    pub fn new(
        turn_id: impl Into<TurnId>,
        sender_name: impl Into<String>,
        text: impl Into<String>,
    ) -> Self {
        Self {
            turn_id: turn_id.into(),
            sender_name: sender_name.into(),
            text: text.into(),
        }
    }
}

/// Explicit pending proposal eligible for short confirmation (`"sounds good"`, `"تمام"`).
///
/// Without at least one [`OpenProposal`], short acknowledgments MUST remain
/// non-mutating `Backchannel`s rather than hallucinating commitments.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenProposal {
    /// Proposal identifier.
    pub proposal_id: ProposalId,
    /// Name or identifier of the proposer.
    pub proposer: String,
    /// Exact proposal wording against which confirmation quotes are verified.
    pub text: String,
    /// Optional creation timestamp.
    #[serde(default)]
    pub created_at: Option<Timestamp>,
    /// Optional expiration timestamp.
    #[serde(default)]
    pub expires_at: Option<Timestamp>,
}

impl OpenProposal {
    /// Creates an active [`OpenProposal`].
    pub fn new(
        proposal_id: impl Into<ProposalId>,
        proposer: impl Into<String>,
        text: impl Into<String>,
    ) -> Self {
        Self {
            proposal_id: proposal_id.into(),
            proposer: proposer.into(),
            text: text.into(),
            created_at: None,
            expires_at: None,
        }
    }

    /// Sets the creation UTC timestamp.
    #[must_use]
    pub const fn with_created_at(mut self, ts: Timestamp) -> Self {
        self.created_at = Some(ts);
        self
    }

    /// Sets an optional expiration UTC timestamp.
    #[must_use]
    pub const fn with_expires_at(mut self, ts: Timestamp) -> Self {
        self.expires_at = Some(ts);
        self
    }
}

/// Complete sensory input wrapper around an incoming message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PerceptionEnvelope {
    /// Unique envelope identifier inside `scope`.
    pub id: EnvelopeId,
    /// Multi-tenant workspace/agent scope.
    pub scope: ScopeId,
    /// Transport channel label (e.g. `"direct_message"`, `"group_chat"`, `"email"`).
    pub channel: String,
    /// Participant who sent the incoming message.
    pub sender: SenderIdentity,
    /// Optional direct recipient used to resolve `"you"` / `"أنت"`.
    #[serde(default)]
    pub recipient: Option<SenderIdentity>,
    /// Exact UTC timestamp when the message was observed.
    pub timestamp: Timestamp,
    /// Raw incoming message text (always preserved verbatim).
    pub text: String,
    /// Optional direct parent turn being replied to.
    #[serde(default)]
    pub reply_to: Option<ReplyContext>,
    /// Active open proposals eligible for confirmation.
    #[serde(default)]
    pub open_proposals: Vec<OpenProposal>,
    /// Recent conversational context turns.
    #[serde(default)]
    pub recent_turns: Vec<RecentTurn>,
    /// Caller-supplied deterministic [`ExternalKey`]s.
    #[serde(default)]
    pub external_keys: Vec<ExternalKey>,
}

impl PerceptionEnvelope {
    /// Constructs a [`PerceptionEnvelope`] with default empty context collections.
    pub fn new(
        id: impl Into<EnvelopeId>,
        scope: impl Into<ScopeId>,
        channel: impl Into<String>,
        sender: SenderIdentity,
        timestamp: Timestamp,
        text: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            scope: scope.into(),
            channel: channel.into(),
            sender,
            recipient: None,
            timestamp,
            text: text.into(),
            reply_to: None,
            open_proposals: Vec::new(),
            recent_turns: Vec::new(),
            external_keys: Vec::new(),
        }
    }

    /// Sets the direct recipient identity for second-person deictic binding.
    #[must_use]
    pub fn with_recipient(mut self, recipient: SenderIdentity) -> Self {
        self.recipient = Some(recipient);
        self
    }

    /// Attaches a parent [`ReplyContext`].
    #[must_use]
    pub fn with_reply_to(mut self, reply_to: ReplyContext) -> Self {
        self.reply_to = Some(reply_to);
        self
    }

    /// Appends one active [`OpenProposal`].
    #[must_use]
    pub fn with_open_proposal(mut self, proposal: OpenProposal) -> Self {
        self.open_proposals.push(proposal);
        self
    }

    /// Replaces the open-proposal list.
    #[must_use]
    pub fn with_open_proposals(mut self, proposals: Vec<OpenProposal>) -> Self {
        self.open_proposals = proposals;
        self
    }

    /// Appends one [`RecentTurn`].
    #[must_use]
    pub fn with_recent_turn(mut self, turn: RecentTurn) -> Self {
        self.recent_turns.push(turn);
        self
    }

    /// Replaces the recent-turn window.
    #[must_use]
    pub fn with_recent_turns(mut self, turns: Vec<RecentTurn>) -> Self {
        self.recent_turns = turns;
        self
    }

    /// Appends a deterministic [`ExternalKey`].
    #[must_use]
    pub fn with_external_key(mut self, key: ExternalKey) -> Self {
        self.external_keys.push(key);
        self
    }

    /// Validates required non-empty identifiers and text fields.
    ///
    /// # Errors
    /// Returns [`PerceiveError::InvalidInput`] if any required field is blank.
    pub fn validate(&self) -> Result<(), PerceiveError> {
        if self.id.as_str().trim().is_empty() {
            return Err(PerceiveError::InvalidInput(
                "envelope id must be non-empty".to_owned(),
            ));
        }
        if self.scope.as_str().trim().is_empty() {
            return Err(PerceiveError::InvalidInput(
                "scope must be non-empty".to_owned(),
            ));
        }
        if self.sender.id.as_str().trim().is_empty() || self.sender.display_name.trim().is_empty() {
            return Err(PerceiveError::InvalidInput(
                "sender id and display_name must be non-empty".to_owned(),
            ));
        }
        if self.text.trim().is_empty() {
            return Err(PerceiveError::InvalidInput(
                "incoming message text must be non-empty".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Resolved binding for a pronoun (`"I"`, `"you"`, `"أنا"`, `"أنت"`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeicticTarget {
    /// Canonical surface marker class (`"I / me / أنا"` or `"you / أنت"`).
    pub surface: String,
    /// Resolved participant display name.
    pub canonical_name: String,
    /// Deterministic participant external key.
    pub external_key: ExternalKey,
}

/// Anchored UTC date derived from a relative English or Arabic temporal phrase.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TemporalAnchor {
    /// Matched relative phrase in the incoming text.
    pub surface: String,
    /// Resolved UTC calendar date (`YYYY-MM-DD`).
    pub resolved_utc_date: String,
    /// UTC timestamp aligned to `day_start` of the resolved date.
    pub timestamp: Timestamp,
}

/// Deterministic pronoun and temporal bindings derived from a [`PerceptionEnvelope`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeicticBindings {
    /// Binding for first-person references (`"I"`, `"me"`, `"أنا"` -> sender).
    pub first_person: DeicticTarget,
    /// Optional binding for second-person references (`"you"`, `"أنت"` -> recipient).
    #[serde(default)]
    pub second_person: Option<DeicticTarget>,
    /// Relative temporal phrases anchored deterministically to `envelope.timestamp`.
    #[serde(default)]
    pub temporal_anchors: Vec<TemporalAnchor>,
}

/// Deterministically binds first-person, second-person, and relative date cues
/// from `envelope` without invoking any model.
pub fn resolve_deictic_bindings(envelope: &PerceptionEnvelope) -> DeicticBindings {
    let first_person = DeicticTarget {
        surface: "I / me / أنا".to_owned(),
        canonical_name: envelope.sender.display_name.clone(),
        external_key: envelope.sender.canonical_key(),
    };
    let second_person = envelope.recipient.as_ref().map(|rec| DeicticTarget {
        surface: "you / أنت".to_owned(),
        canonical_name: rec.display_name.clone(),
        external_key: rec.canonical_key(),
    });

    let mut temporal_anchors = Vec::new();
    let base_day = envelope.timestamp.day_start();
    let lower = envelope.text.to_lowercase();
    let mut seen_labels: BTreeSet<(&str, i64)> = BTreeSet::new();

    let candidates: &[(&str, i64)] = &[
        ("yesterday", -1),
        ("today", 0),
        ("tomorrow", 1),
        ("أمس", -1),
        ("امس", -1),
        ("البارحة", -1),
        ("اليوم", 0),
        ("بكرة", 1),
        ("بكرا", 1),
        ("غدًا", 1),
        ("غدا", 1),
    ];

    for &(cue, offset_days) in candidates {
        let matched = if cue.is_ascii() {
            contains_ascii_word(&lower, cue)
        } else {
            contains_unicode_token(&envelope.text, cue)
        };
        if matched && seen_labels.insert((cue, offset_days)) {
            let resolved_ts = base_day.plus_days(offset_days);
            temporal_anchors.push(TemporalAnchor {
                surface: cue.to_owned(),
                resolved_utc_date: resolved_ts.to_iso_date(),
                timestamp: resolved_ts,
            });
        }
    }

    DeicticBindings {
        first_person,
        second_person,
        temporal_anchors,
    }
}

/// Returns `true` if `entity` is a bare unresolved pronoun or demonstrative.
pub fn is_unresolved_pronoun(entity: &str) -> bool {
    let norm = entity.trim().to_lowercase();
    matches!(
        norm.as_str(),
        "i" | "me"
            | "my"
            | "we"
            | "us"
            | "you"
            | "your"
            | "he"
            | "him"
            | "his"
            | "she"
            | "her"
            | "it"
            | "its"
            | "they"
            | "them"
            | "their"
            | "this"
            | "that"
            | "these"
            | "those"
            | "أنا"
            | "انا"
            | "نحن"
            | "أنت"
            | "انت"
            | "أنتي"
            | "هو"
            | "هي"
            | "هم"
            | "هن"
            | "إياه"
            | "اياه"
            | "هذا"
            | "هذه"
            | "ذلك"
    )
}

/// Deterministically resolves first- or second-person pronouns using `bindings`.
///
/// Returns `None` for non-pronouns or unresolved third-person pronouns (`"he"`, `"it"`, `"إياه"`).
pub fn resolve_pronoun_entity(entity: &str, bindings: &DeicticBindings) -> Option<String> {
    let norm = entity.trim().to_lowercase();
    match norm.as_str() {
        "i" | "me" | "أنا" | "انا" => Some(bindings.first_person.canonical_name.clone()),
        "you" | "أنت" | "انت" | "أنتي" => bindings
            .second_person
            .as_ref()
            .map(|t| t.canonical_name.clone()),
        _ => None,
    }
}

/// Category of deterministic structured anchor extracted from raw text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnchorKind {
    /// Electronic mail address (`user@example.com`).
    Email,
    /// HTTP/HTTPS URL (`https://status.example.com/inc/42`).
    Url,
    /// Pull request reference (`org/repo#123` or `PR #123`).
    PrReference,
    /// Issue or task tracking key (`OPS-42`, `PROJ-108`).
    TaskKey,
    /// Explicit ISO-8601 date or UTC timestamp (`2026-12-06` or `2026-12-06T09:00:00Z`).
    IsoTimestamp,
}

/// Deterministic structured anchor tagged with exact UTF-8 byte offsets.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtractedAnchor {
    /// Anchor category.
    pub kind: AnchorKind,
    /// Exact slice extracted from source text (`&text[start_byte..end_byte]`).
    pub text: String,
    /// Inclusive UTF-8 start byte offset.
    pub start_byte: usize,
    /// Exclusive UTF-8 end byte offset.
    pub end_byte: usize,
    /// Canonical [`ExternalKey`] corresponding to this anchor.
    pub external_key: ExternalKey,
}

/// Pure zero-I/O, zero-regex scanner extracting additive deterministic anchors.
///
/// Never drops, rewrites, or strips human prose; extracted [`ExtractedAnchor`]s
/// enrich downstream grounding and `Stage 0` external-key linking alongside
/// original message text.
#[derive(Debug, Clone, Copy, Default)]
pub struct DeterministicKeyExtractor;

impl DeterministicKeyExtractor {
    /// Extracts deterministic anchors (URLs, emails, PR refs, task keys, ISO
    /// dates/timestamps) from `text`, preserving exact non-overlapping UTF-8 byte spans.
    pub fn extract(text: &str) -> Vec<ExtractedAnchor> {
        let mut raw = Vec::new();
        scan_urls(text, &mut raw);
        scan_emails(text, &mut raw);
        scan_pr_refs(text, &mut raw);
        scan_task_keys(text, &mut raw);
        scan_iso_dates(text, &mut raw);

        // Sort longest-first on ties at start_byte, prioritizing richer anchors (URL > Email > others).
        raw.sort_by(|a, b| {
            a.start_byte
                .cmp(&b.start_byte)
                .then_with(|| (b.end_byte - b.start_byte).cmp(&(a.end_byte - a.start_byte)))
                .then_with(|| a.kind.cmp(&b.kind))
        });

        let mut accepted: Vec<ExtractedAnchor> = Vec::with_capacity(raw.len());
        let mut cursor = 0_usize;
        for cand in raw {
            if cand.start_byte >= cursor {
                cursor = cand.end_byte;
                accepted.push(cand);
            }
        }
        accepted
    }
}

fn contains_ascii_word(haystack_lower: &str, word: &str) -> bool {
    let bytes = haystack_lower.as_bytes();
    let mut start = 0_usize;
    while let Some(rel) = haystack_lower[start..].find(word) {
        let idx = start + rel;
        let end = idx + word.len();
        let left_ok = idx == 0 || !bytes[idx - 1].is_ascii_alphanumeric();
        let right_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = end;
    }
    false
}

fn contains_unicode_token(text: &str, token: &str) -> bool {
    text.split(|c: char| !c.is_alphanumeric())
        .any(|part| part == token)
}

fn scan_urls(text: &str, out: &mut Vec<ExtractedAnchor>) {
    for prefix in ["https://", "http://"] {
        let mut search_from = 0_usize;
        while let Some(rel) = text[search_from..].find(prefix) {
            let start = search_from + rel;
            let left_ok = start == 0
                || !text[..start]
                    .chars()
                    .next_back()
                    .is_some_and(char::is_alphanumeric);
            if !left_ok {
                search_from = start + prefix.len();
                continue;
            }
            let rest = &text[start..];
            let mut end_rel = rest.len();
            for (idx, ch) in rest.char_indices() {
                if ch.is_whitespace() || matches!(ch, '"' | '\'' | '<' | '>' | '[' | ']') {
                    end_rel = idx;
                    break;
                }
            }
            let mut slice = &rest[..end_rel];
            while let Some(last) = slice.chars().next_back() {
                if matches!(last, '.' | ',' | ';' | ':' | '!' | '?' | ')') {
                    slice = &slice[..slice.len() - last.len_utf8()];
                } else {
                    break;
                }
            }
            let end = start + slice.len();
            if slice.len() > prefix.len() {
                out.push(ExtractedAnchor {
                    kind: AnchorKind::Url,
                    text: slice.to_owned(),
                    start_byte: start,
                    end_byte: end,
                    external_key: ExternalKey::non_exclusive("url", slice),
                });
            }
            search_from = end.max(start + prefix.len());
        }
    }
}

fn scan_emails(text: &str, out: &mut Vec<ExtractedAnchor>) {
    let bytes = text.as_bytes();
    for (idx, ch) in text.char_indices() {
        if ch != '@' {
            continue;
        }
        let mut left = idx;
        while left > 0 && is_email_local_byte(bytes[left - 1]) {
            left -= 1;
        }
        let mut right = idx + 1;
        while right < bytes.len() && is_email_domain_byte(bytes[right]) {
            right += 1;
        }
        while right > idx + 1 && bytes[right - 1] == b'.' {
            right -= 1;
        }
        if left < idx && right > idx + 3 {
            let domain = &text[idx + 1..right];
            if domain.contains('.') && !domain.starts_with('.') {
                let matched = &text[left..right];
                out.push(ExtractedAnchor {
                    kind: AnchorKind::Email,
                    text: matched.to_owned(),
                    start_byte: left,
                    end_byte: right,
                    external_key: ExternalKey::exclusive("email", matched.to_lowercase()),
                });
            }
        }
    }
}

const fn is_email_local_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b'+')
}

const fn is_email_domain_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-')
}

fn scan_pr_refs(text: &str, out: &mut Vec<ExtractedAnchor>) {
    let bytes = text.as_bytes();
    for (idx, ch) in text.char_indices() {
        if ch != '#' {
            continue;
        }
        let num_start = idx + 1;
        let mut num_end = num_start;
        while num_end < bytes.len() && bytes[num_end].is_ascii_digit() {
            num_end += 1;
        }
        if num_end == num_start {
            continue;
        }
        // Check `org/repo#123` immediately before `#`.
        let mut left = idx;
        while left > 0
            && (bytes[left - 1].is_ascii_alphanumeric()
                || matches!(bytes[left - 1], b'/' | b'-' | b'_' | b'.'))
        {
            left -= 1;
        }
        let prefix = &text[left..idx];
        if let Some((owner, repo)) = prefix.split_once('/')
            && !owner.is_empty()
            && !repo.is_empty()
            && !repo.contains('/')
        {
            let matched = &text[left..num_end];
            out.push(ExtractedAnchor {
                kind: AnchorKind::PrReference,
                text: matched.to_owned(),
                start_byte: left,
                end_byte: num_end,
                external_key: ExternalKey::non_exclusive("pr_ref", matched.to_lowercase()),
            });
            continue;
        }
        // Check `PR #123` or `PR#123`.
        let before = text[..idx].trim_end_matches(' ');
        if before.len() >= 2 {
            let tail_start = before.len() - 2;
            if before.is_char_boundary(tail_start)
                && before[tail_start..].eq_ignore_ascii_case("pr")
                && (tail_start == 0 || !bytes[tail_start - 1].is_ascii_alphanumeric())
            {
                let matched = &text[tail_start..num_end];
                out.push(ExtractedAnchor {
                    kind: AnchorKind::PrReference,
                    text: matched.to_owned(),
                    start_byte: tail_start,
                    end_byte: num_end,
                    external_key: ExternalKey::non_exclusive(
                        "pr_ref",
                        format!("pr#{}", &text[num_start..num_end]),
                    ),
                });
            }
        }
    }
}

fn scan_task_keys(text: &str, out: &mut Vec<ExtractedAnchor>) {
    let bytes = text.as_bytes();
    let mut i = 0_usize;
    while i < bytes.len() {
        if bytes[i].is_ascii_uppercase() && (i == 0 || !bytes[i - 1].is_ascii_alphanumeric()) {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_uppercase() {
                i += 1;
            }
            let prefix_len = i - start;
            if (1..=6).contains(&prefix_len) && i < bytes.len() && bytes[i] == b'-' {
                let dash_idx = i;
                i += 1;
                let digits_start = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                let digits_len = i - digits_start;
                let right_ok = i == bytes.len() || !bytes[i].is_ascii_alphanumeric();
                if digits_len >= 1 && right_ok {
                    let matched = &text[start..i];
                    // Exclude ISO years like not matching because 4-digit year starts with digits, not uppercase.
                    let _ = dash_idx;
                    out.push(ExtractedAnchor {
                        kind: AnchorKind::TaskKey,
                        text: matched.to_owned(),
                        start_byte: start,
                        end_byte: i,
                        external_key: ExternalKey::non_exclusive("task_key", matched),
                    });
                }
            }
        } else {
            i += 1;
        }
    }
}

fn scan_iso_dates(text: &str, out: &mut Vec<ExtractedAnchor>) {
    let bytes = text.as_bytes();
    let mut i = 0_usize;
    while i + 10 <= bytes.len() {
        let boundary_left = i == 0 || !bytes[i - 1].is_ascii_digit();
        if boundary_left
            && bytes[i..i + 4].iter().all(u8::is_ascii_digit)
            && bytes[i + 4] == b'-'
            && bytes[i + 5..i + 7].iter().all(u8::is_ascii_digit)
            && bytes[i + 7] == b'-'
            && bytes[i + 8..i + 10].iter().all(u8::is_ascii_digit)
        {
            let mut end = i + 10;
            if end + 10 <= bytes.len()
                && matches!(bytes[end], b'T' | b't')
                && bytes[end + 1..end + 3].iter().all(u8::is_ascii_digit)
                && bytes[end + 3] == b':'
                && bytes[end + 4..end + 6].iter().all(u8::is_ascii_digit)
                && bytes[end + 6] == b':'
                && bytes[end + 7..end + 9].iter().all(u8::is_ascii_digit)
                && matches!(bytes[end + 9], b'Z' | b'z')
            {
                end += 10;
            }
            let boundary_right = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
            let candidate = &text[i..end];
            if boundary_right && parse_timestamp(candidate).is_ok() {
                out.push(ExtractedAnchor {
                    kind: AnchorKind::IsoTimestamp,
                    text: candidate.to_owned(),
                    start_byte: i,
                    end_byte: end,
                    external_key: ExternalKey::non_exclusive("iso_timestamp", candidate),
                });
                i = end;
                continue;
            }
        }
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestamp_roundtrips_and_relative_dates() {
        let ts = Timestamp::from_ymd_hms(2026, 12, 6, 14, 30, 0);
        assert_eq!(ts.to_iso8601(), "2026-12-06T14:30:00Z");
        assert_eq!(ts.to_iso_date(), "2026-12-06");
        assert_eq!(parse_timestamp("2026-12-06T14:30:00Z").unwrap(), ts);
        assert_eq!(
            parse_timestamp("2026-12-06").unwrap(),
            Timestamp::from_ymd(2026, 12, 6)
        );
        assert!(parse_timestamp("2026-02-29").is_err());
    }

    #[test]
    fn deictic_bindings_resolve_english_and_arabic_pronouns_and_dates() {
        let sender = SenderIdentity::new("u-maya", "Maya")
            .with_external_key(ExternalKey::exclusive("email", "maya@example.com"));
        let recipient = SenderIdentity::new("u-tariq", "Tariq");
        let ts = Timestamp::from_ymd_hms(2026, 12, 6, 10, 0, 0);
        let env = PerceptionEnvelope::new(
            "env-1",
            "workspace",
            "direct_message",
            sender,
            ts,
            "أنا رح أتابع الشحنة بكرة",
        )
        .with_recipient(recipient);

        let bindings = resolve_deictic_bindings(&env);
        assert_eq!(bindings.first_person.canonical_name, "Maya");
        assert_eq!(
            bindings.first_person.external_key,
            ExternalKey::exclusive("email", "maya@example.com")
        );
        assert_eq!(
            bindings
                .second_person
                .as_ref()
                .map(|t| t.canonical_name.as_str()),
            Some("Tariq")
        );
        assert_eq!(bindings.temporal_anchors.len(), 1);
        assert_eq!(bindings.temporal_anchors[0].surface, "بكرة");
        assert_eq!(bindings.temporal_anchors[0].resolved_utc_date, "2026-12-07");

        assert_eq!(
            resolve_pronoun_entity("I", &bindings).as_deref(),
            Some("Maya")
        );
        assert_eq!(
            resolve_pronoun_entity("أنا", &bindings).as_deref(),
            Some("Maya")
        );
        assert_eq!(
            resolve_pronoun_entity("you", &bindings).as_deref(),
            Some("Tariq")
        );
        assert!(is_unresolved_pronoun("it"));
        assert!(is_unresolved_pronoun("إياه"));
    }

    #[test]
    fn deterministic_key_extractor_is_additive_and_utf8_exact() {
        let text = "مراجعة OPS-42 على org/checkout-api#42 مع maya@example.com قبل 2026-12-08 عبر https://status.example.com/inc/42";
        let anchors = DeterministicKeyExtractor::extract(text);
        let kinds: Vec<AnchorKind> = anchors.iter().map(|a| a.kind).collect();
        assert_eq!(
            kinds,
            vec![
                AnchorKind::TaskKey,
                AnchorKind::PrReference,
                AnchorKind::Email,
                AnchorKind::IsoTimestamp,
                AnchorKind::Url,
            ]
        );
        for anchor in &anchors {
            assert_eq!(&text[anchor.start_byte..anchor.end_byte], anchor.text);
        }
    }
}
