//! Core context primitives, multi-tenant scope identifiers, epistemic state
//! tags, cache-layer assignments, lossless disk pointers, and UTC timestamps.
//!
//! Before an engine can compress, evict, or stratify an agent session, every
//! entry in the prompt window must carry four pieces of metadata:
//!
//! 1. **Who owns it ([`ScopeId`], [`SessionId`], [`ItemId`]):** Multi-tenant
//!    isolation guarantees workspace A's disk pointers and checkpoints never
//!    leak into workspace B.
//! 2. **How stable its prefix position is ([`CacheLayer`]):** Prompts are
//!    ordered `Frozen -> Warm -> Working -> WakePacket` so routine per-turn
//!    state rides at the prompt tail without invalidating cached prefixes.
//! 3. **Whether the world still agrees with it ([`EpistemicState`]):** Items
//!    linked to `Superseded`, `Retracted`, or `StaleDependent` claims have
//!    zero epistemic utility and are deterministically pruned rather than
//!    left behind as semantic distractors, whereas [`EpistemicState::Contested`]
//!    items stay surfaced until adjudicated.
//! 4. **Where its raw bytes live on disk ([`DiskPointer`]):** Nothing is
//!    destroyed during masking or eviction—compact stubs carry a deterministic
//!    SHA-256-verified pointer enabling lossless [`page_in`](crate::CompactEngine::page_in).

use std::fmt;
use std::str::FromStr;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Number of seconds in one canonical 24-hour day (`86_400`).
pub const SECONDS_PER_DAY: i64 = 86_400;

/// Number of seconds in one hour (`3_600`).
pub const SECONDS_PER_HOUR: i64 = 3_600;

/// Unique identifier for a context entry inside a [`ScopeId`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ItemId(String);

impl ItemId {
    /// Creates a new [`ItemId`].
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// Returns the underlying string slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ItemId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl AsRef<str> for ItemId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl From<&str> for ItemId {
    fn from(value: &str) -> Self {
        Self(value.to_owned())
    }
}

impl From<String> for ItemId {
    fn from(value: String) -> Self {
        Self(value)
    }
}

/// Multi-tenant workspace, project, or agent isolation key.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ScopeId(String);

impl ScopeId {
    /// Creates a new [`ScopeId`].
    pub fn new(scope: impl Into<String>) -> Self {
        Self(scope.into())
    }

    /// Returns the underlying string slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ScopeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl AsRef<str> for ScopeId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl From<&str> for ScopeId {
    fn from(value: &str) -> Self {
        Self(value.to_owned())
    }
}

impl From<String> for ScopeId {
    fn from(value: String) -> Self {
        Self(value)
    }
}

/// Conversation or execution session identifier inside a [`ScopeId`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SessionId(String);

impl SessionId {
    /// Creates a new [`SessionId`].
    pub fn new(session: impl Into<String>) -> Self {
        Self(session.into())
    }

    /// Returns the underlying string slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for SessionId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl AsRef<str> for SessionId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl From<&str> for SessionId {
    fn from(value: &str) -> Self {
        Self(value.to_owned())
    }
}

impl From<String> for SessionId {
    fn from(value: String) -> Self {
        Self(value)
    }
}

/// Task identifier used by information-bottleneck task-relevance scoring.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TaskId(String);

impl TaskId {
    /// Creates a new [`TaskId`].
    pub fn new(task: impl Into<String>) -> Self {
        Self(task.into())
    }

    /// Returns the underlying string slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for TaskId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl AsRef<str> for TaskId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl From<&str> for TaskId {
    fn from(value: &str) -> Self {
        Self(value.to_owned())
    }
}

impl From<String> for TaskId {
    fn from(value: String) -> Self {
        Self(value)
    }
}

/// Lightweight external reference to a belief claim (for example a `bunyan-revision` claim ID).
///
/// Storing plain claim references keeps `bunyan-compact` loosely coupled from
/// any belief-revision crate while letting external orchestrators translate
/// claim transitions into [`EpistemicState`] updates.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ClaimRef(String);

impl ClaimRef {
    /// Creates a new [`ClaimRef`].
    pub fn new(claim: impl Into<String>) -> Self {
        Self(claim.into())
    }

    /// Returns the underlying string slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ClaimRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl AsRef<str> for ClaimRef {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl From<&str> for ClaimRef {
    fn from(value: &str) -> Self {
        Self(value.to_owned())
    }
}

impl From<String> for ClaimRef {
    fn from(value: String) -> Self {
        Self(value)
    }
}

/// Unique identifier for a compiled [`Checkpoint`](crate::Checkpoint).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CheckpointId(String);

impl CheckpointId {
    /// Creates a new [`CheckpointId`].
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// Returns the underlying string slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for CheckpointId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl AsRef<str> for CheckpointId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl From<&str> for CheckpointId {
    fn from(value: &str) -> Self {
        Self(value.to_owned())
    }
}

impl From<String> for CheckpointId {
    fn from(value: String) -> Self {
        Self(value)
    }
}

/// Error returned when parsing a [`Timestamp`] from text.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[error(
    "invalid timestamp '{input}': expected RFC3339 UTC (YYYY-MM-DD or YYYY-MM-DDTHH:MM:SSZ) or signed Unix epoch seconds"
)]
pub struct TimestampParseError {
    /// Unparseable input string.
    pub input: String,
}

/// Dependency-free UTC timestamp stored as signed Unix epoch seconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Timestamp(i64);

impl Timestamp {
    /// Creates a timestamp from signed Unix epoch seconds.
    pub const fn from_unix_secs(secs: i64) -> Self {
        Self(secs)
    }

    /// Returns signed Unix epoch seconds.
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
    pub fn from_ymd(year: i32, month: u8, day: u8) -> Self {
        Self::from_ymd_hms(year, month, day, 0, 0, 0)
    }

    /// Constructs a UTC timestamp from proleptic Gregorian calendar components.
    pub fn from_ymd_hms(year: i32, month: u8, day: u8, hour: u8, minute: u8, second: u8) -> Self {
        let days = civil_days(year, month.clamp(1, 12), day.clamp(1, 31));
        let h = i64::from(hour.min(23));
        let min = i64::from(minute.min(59));
        let sec = i64::from(second.min(59));
        Self(days * SECONDS_PER_DAY + h * SECONDS_PER_HOUR + min * 60 + sec)
    }

    /// Adds signed seconds to this timestamp using saturating arithmetic.
    #[must_use]
    pub const fn plus_secs(self, secs: i64) -> Self {
        Self(self.0.saturating_add(secs))
    }

    /// Adds whole minutes to this timestamp using saturating arithmetic.
    #[must_use]
    pub const fn plus_minutes(self, minutes: i64) -> Self {
        self.plus_secs(minutes.saturating_mul(60))
    }

    /// Adds whole hours to this timestamp using saturating arithmetic.
    #[must_use]
    pub const fn plus_hours(self, hours: i64) -> Self {
        self.plus_secs(hours.saturating_mul(SECONDS_PER_HOUR))
    }

    /// Adds whole 24-hour days to this timestamp using saturating arithmetic.
    #[must_use]
    pub const fn plus_days(self, days: i64) -> Self {
        self.plus_secs(days.saturating_mul(SECONDS_PER_DAY))
    }

    /// Formats this timestamp as canonical UTC `YYYY-MM-DDTHH:MM:SSZ`.
    pub fn to_rfc3339(self) -> String {
        let days = self.0.div_euclid(SECONDS_PER_DAY);
        let rem = self.0.rem_euclid(SECONDS_PER_DAY);
        let (year, month, day) = civil_from_days(days);
        let hour = rem / SECONDS_PER_HOUR;
        let minute = (rem % SECONDS_PER_HOUR) / 60;
        let second = rem % 60;
        format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
    }
}

impl fmt::Display for Timestamp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_rfc3339())
    }
}

impl FromStr for Timestamp {
    type Err = TimestampParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        parse_timestamp(s)
    }
}

/// Parses an RFC3339 UTC timestamp (`YYYY-MM-DD`, `YYYY-MM-DDTHH:MM:SSZ`) or
/// signed Unix epoch seconds string into a [`Timestamp`].
///
/// # Errors
///
/// Returns [`TimestampParseError`] if `input` is empty or does not match a valid
/// RFC3339 UTC date/time or signed `i64` Unix seconds literal.
pub fn parse_timestamp(input: &str) -> Result<Timestamp, TimestampParseError> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Err(TimestampParseError {
            input: input.to_owned(),
        });
    }
    if let Ok(secs) = trimmed.parse::<i64>() {
        return Ok(Timestamp::from_unix_secs(secs));
    }

    let (date_part, time_part) = if let Some((d, t)) = trimmed.split_once(['T', 't', ' ']) {
        (d, Some(t))
    } else {
        (trimmed, None)
    };

    let mut date_fields = date_part.split('-');
    let (Some(y_str), Some(m_str), Some(d_str), None) = (
        date_fields.next(),
        date_fields.next(),
        date_fields.next(),
        date_fields.next(),
    ) else {
        return Err(TimestampParseError {
            input: input.to_owned(),
        });
    };

    let Ok(year) = y_str.parse::<i32>() else {
        return Err(TimestampParseError {
            input: input.to_owned(),
        });
    };
    let Ok(month) = m_str.parse::<u8>() else {
        return Err(TimestampParseError {
            input: input.to_owned(),
        });
    };
    let Ok(day) = d_str.parse::<u8>() else {
        return Err(TimestampParseError {
            input: input.to_owned(),
        });
    };
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return Err(TimestampParseError {
            input: input.to_owned(),
        });
    }

    let (hour, minute, second) = if let Some(raw_time) = time_part {
        let cleaned = raw_time.trim_end_matches(['Z', 'z']);
        let hms = cleaned.split('.').next().unwrap_or(cleaned);
        let mut parts = hms.split(':');
        let (Some(h_s), Some(min_s), s_opt, None) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            return Err(TimestampParseError {
                input: input.to_owned(),
            });
        };
        let Ok(h) = h_s.parse::<u8>() else {
            return Err(TimestampParseError {
                input: input.to_owned(),
            });
        };
        let Ok(min) = min_s.parse::<u8>() else {
            return Err(TimestampParseError {
                input: input.to_owned(),
            });
        };
        let sec = match s_opt {
            Some(sec_s) => sec_s.parse::<u8>().map_err(|_| TimestampParseError {
                input: input.to_owned(),
            })?,
            None => 0,
        };
        if h > 23 || min > 59 || sec > 59 {
            return Err(TimestampParseError {
                input: input.to_owned(),
            });
        }
        (h, min, sec)
    } else {
        (0, 0, 0)
    };

    Ok(Timestamp::from_ymd_hms(
        year, month, day, hour, minute, second,
    ))
}

/// Howard Hinnant's `days_from_civil` (days since `1970-01-01`).
const fn civil_days(year: i32, month: u8, day: u8) -> i64 {
    let m = month as i64;
    let y = year as i64 - if m <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + day as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Inverse of [`civil_days`].
const fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = mp + if mp < 10 { 3 } else { -9 };
    (y + if m <= 2 { 1 } else { 0 }, m, d)
}

/// Error returned when parsing an [`ItemKind`].
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[error("unknown item kind '{0}'")]
pub struct ItemKindParseError(pub String);

/// Structural role of an entry inside an agent's context window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ItemKind {
    /// Immutable system prompt instructions, safety boundaries, or schemas.
    SystemRule,
    /// Hard engineering or business invariants discovered during the session.
    Constraint,
    /// Explicit architectural or product decisions adopted by the session.
    Decision,
    /// Verified world facts or metrics produced by inspection.
    Fact,
    /// Current task checklist, active goal, or phase state.
    TaskState,
    /// User utterance.
    UserTurn,
    /// Assistant reasoning or response turn.
    AssistantTurn,
    /// Tool invocation arguments.
    ToolCall,
    /// Raw stdout, file read, test output, or log returned by a tool.
    ToolOutput,
    /// Compiled extractive or abstractive summary of older turns.
    Summary,
}

impl ItemKind {
    /// Returns `true` for durable architectural invariants (`SystemRule`,
    /// `Constraint`, `Decision`) that resist aggressive recency decay.
    pub const fn is_structural(self) -> bool {
        matches!(self, Self::SystemRule | Self::Constraint | Self::Decision)
    }

    /// Returns the canonical `snake_case` string tag.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SystemRule => "system_rule",
            Self::Constraint => "constraint",
            Self::Decision => "decision",
            Self::Fact => "fact",
            Self::TaskState => "task_state",
            Self::UserTurn => "user_turn",
            Self::AssistantTurn => "assistant_turn",
            Self::ToolCall => "tool_call",
            Self::ToolOutput => "tool_output",
            Self::Summary => "summary",
        }
    }
}

impl fmt::Display for ItemKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ItemKind {
    type Err = ItemKindParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "system_rule" | "systemrule" => Ok(Self::SystemRule),
            "constraint" => Ok(Self::Constraint),
            "decision" => Ok(Self::Decision),
            "fact" => Ok(Self::Fact),
            "task_state" | "taskstate" => Ok(Self::TaskState),
            "user_turn" | "userturn" => Ok(Self::UserTurn),
            "assistant_turn" | "assistantturn" => Ok(Self::AssistantTurn),
            "tool_call" | "toolcall" => Ok(Self::ToolCall),
            "tool_output" | "tooloutput" => Ok(Self::ToolOutput),
            "summary" => Ok(Self::Summary),
            _ => Err(ItemKindParseError(s.to_owned())),
        }
    }
}

/// Error returned when parsing a [`CacheLayer`].
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[error("unknown cache layer '{0}': expected frozen, warm, working, or wake_packet")]
pub struct CacheLayerParseError(pub String);

/// 4-layer prompt-prefix stability stratification ordered strictly from prefix
/// root to dynamic tail.
///
/// Ordering items strictly as `Frozen < Warm < Working < WakePacket` prevents
/// routine per-turn state updates (`WakePacket`) from mutating earlier byte
/// offsets and breaking provider KV/prefix caches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheLayer {
    /// Layer 0: immutable rules, tool schemas, and identity boundaries.
    Frozen,
    /// Layer 1: project constraints, active decisions, and verified facts.
    Warm,
    /// Layer 2: rolling append-only conversation turns, tool outputs, and masked stubs.
    Working,
    /// Layer 3: dynamic per-turn cue or wake packet positioned strictly at the tail.
    WakePacket,
}

impl CacheLayer {
    /// Returns the default layer assignment for a given [`ItemKind`].
    pub const fn default_for(kind: ItemKind) -> Self {
        match kind {
            ItemKind::SystemRule => Self::Frozen,
            ItemKind::Constraint | ItemKind::Decision | ItemKind::Fact => Self::Warm,
            ItemKind::TaskState
            | ItemKind::UserTurn
            | ItemKind::AssistantTurn
            | ItemKind::ToolCall
            | ItemKind::ToolOutput
            | ItemKind::Summary => Self::Working,
        }
    }

    /// Returns the canonical `snake_case` string tag.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Frozen => "frozen",
            Self::Warm => "warm",
            Self::Working => "working",
            Self::WakePacket => "wake_packet",
        }
    }
}

impl fmt::Display for CacheLayer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for CacheLayer {
    type Err = CacheLayerParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "frozen" => Ok(Self::Frozen),
            "warm" => Ok(Self::Warm),
            "working" => Ok(Self::Working),
            "wake_packet" | "wakepacket" => Ok(Self::WakePacket),
            _ => Err(CacheLayerParseError(s.to_owned())),
        }
    }
}

/// Epistemic validity status of a context item, bridging belief revision into
/// context compaction without tight crate coupling.
///
/// Semantically similar stale items (e.g., old architecture specs or benchmarks
/// invalidated after a provider reversal) poison reasoning if scored solely by
/// keyword or embedding similarity. `Superseded`, `Retracted`, and
/// `StaleDependent` therefore receive epistemic factor `0.0` and hard eviction,
/// while [`EpistemicState::Contested`] receives a `1.2x` priority boost so
/// unresolved contradictions stay visible until adjudicated.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum EpistemicState {
    /// Corroborated and currently active truth.
    Active,
    /// Part of an unresolved contradiction; never pruned silently.
    Contested,
    /// Replaced by a newer or higher-authority claim (`by`).
    Superseded {
        /// Identifier of the superseding claim or turn.
        by: String,
    },
    /// Explicitly withdrawn from the belief base.
    Retracted,
    /// Justified by a claim (`invalidated_claim`) that ceased to be active.
    StaleDependent {
        /// Identifier of the invalidated upstream premise.
        invalidated_claim: String,
    },
    /// Conversational or operational item not bound to a tracked belief slot.
    Unclassified,
}

impl EpistemicState {
    /// Returns `true` when this item carries an invalidated belief and must be
    /// pruned during Stage A (`Superseded`, `Retracted`, `StaleDependent`).
    pub const fn is_prunable(&self) -> bool {
        matches!(
            self,
            Self::Superseded { .. } | Self::Retracted | Self::StaleDependent { .. }
        )
    }

    /// Returns `true` when the item participates in an open contradiction.
    pub const fn is_contested(&self) -> bool {
        matches!(self, Self::Contested)
    }

    /// Returns the epistemic multiplier $E(x)$ used by information-bottleneck scoring:
    /// - `0.0` for `Superseded`, `Retracted`, and `StaleDependent`
    /// - `contested_boost` (default `1.2`) for `Contested`
    /// - `1.0` for `Active` and `Unclassified`
    pub const fn epistemic_factor(&self, contested_boost: f64) -> f64 {
        match self {
            Self::Superseded { .. } | Self::Retracted | Self::StaleDependent { .. } => 0.0,
            Self::Contested => contested_boost,
            Self::Active | Self::Unclassified => 1.0,
        }
    }

    /// Returns a compact lowercase tag suitable for audit logs and masked stubs.
    pub const fn kind_tag(&self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Contested => "contested",
            Self::Superseded { .. } => "superseded",
            Self::Retracted => "retracted",
            Self::StaleDependent { .. } => "stale_dependent",
            Self::Unclassified => "unclassified",
        }
    }
}

/// Lossless externalization pointer left in context whenever bulky tool outputs
/// or evicted items are paged out to persistent storage (`MemGPT` virtual context).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct DiskPointer {
    /// Deterministic pointer identifier (`ptr:<scope>:<session>:<item_id>`).
    pub pointer_id: String,
    /// Original context item identifier in the store.
    pub item_id: ItemId,
    /// Tenant scope owning the raw item.
    pub scope: ScopeId,
    /// Session owning the raw item.
    pub session_id: SessionId,
    /// Original unmasked token count before externalization.
    pub original_tokens: u32,
    /// Hex-encoded SHA-256 digest of the original raw UTF-8 content.
    pub content_sha256: String,
    /// Compact inline stub left inside the active prompt window.
    pub summary_stub: String,
    /// Token count of `summary_stub`.
    pub stub_tokens: u32,
}

impl DiskPointer {
    /// Builds the deterministic canonical pointer identifier for `(scope, session, item_id)`.
    pub fn deterministic_id(scope: &ScopeId, session: &SessionId, item_id: &ItemId) -> String {
        format!("ptr:{scope}:{session}:{item_id}")
    }
}

/// A single structured entry in a session's context stream.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextItem {
    /// Unique identifier within `scope`.
    pub id: ItemId,
    /// Multi-tenant workspace or agent scope.
    pub scope: ScopeId,
    /// Session identifier within `scope`.
    pub session_id: SessionId,
    /// Structural role of the item.
    pub kind: ItemKind,
    /// Prefix stability layer (`Frozen`, `Warm`, `Working`, or `WakePacket`).
    pub layer: CacheLayer,
    /// Text payload (kept raw in persistent storage even after masking).
    pub content: String,
    /// Pre-computed or estimated token length.
    pub tokens: u32,
    /// Zero-based or 1-based monotonic turn number when recorded.
    pub turn_index: u32,
    /// UTC timestamp when recorded.
    pub timestamp: Timestamp,
    /// Task identifiers supported or referenced by this item.
    pub linked_tasks: Vec<TaskId>,
    /// Upstream belief claim references justifying or tied to this item.
    pub linked_claims: Vec<ClaimRef>,
    /// Current epistemic validity state.
    pub epistemic: EpistemicState,
    /// Explicit pin override preventing eviction when budget permits.
    pub pinned: bool,
    /// Summarization ancestry generation (`0` = raw observation/turn, `>= 1` = compiled summary).
    pub summary_generation: u32,
    /// Present once a raw item has been masked or paged out to disk.
    pub disk_pointer: Option<DiskPointer>,
}

impl ContextItem {
    /// Constructs a new raw (`summary_generation = 0`, [`EpistemicState::Active`])
    /// context item with deterministic token estimation and default layer assignment.
    pub fn new(
        id: impl Into<ItemId>,
        scope: impl Into<ScopeId>,
        session_id: impl Into<SessionId>,
        kind: ItemKind,
        content: impl Into<String>,
        turn_index: u32,
        timestamp: Timestamp,
    ) -> Self {
        let content_str = content.into();
        let tokens = estimate_tokens(&content_str);
        Self {
            id: id.into(),
            scope: scope.into(),
            session_id: session_id.into(),
            kind,
            layer: CacheLayer::default_for(kind),
            content: content_str,
            tokens,
            turn_index,
            timestamp,
            linked_tasks: Vec::new(),
            linked_claims: Vec::new(),
            epistemic: EpistemicState::Active,
            pinned: false,
            summary_generation: 0,
            disk_pointer: None,
        }
    }

    /// Overrides the estimated token count (useful when host callers supply
    /// exact model-tokenizer counts).
    #[must_use]
    pub const fn with_tokens(mut self, tokens: u32) -> Self {
        self.tokens = tokens;
        self
    }

    /// Overrides the prompt-prefix [`CacheLayer`].
    #[must_use]
    pub const fn with_layer(mut self, layer: CacheLayer) -> Self {
        self.layer = layer;
        self
    }

    /// Attaches linked task identifiers for task-relevance scoring.
    #[must_use]
    pub fn with_linked_tasks(mut self, tasks: Vec<TaskId>) -> Self {
        self.linked_tasks = tasks;
        self
    }

    /// Attaches upstream belief claim references.
    #[must_use]
    pub fn with_linked_claims(mut self, claims: Vec<ClaimRef>) -> Self {
        self.linked_claims = claims;
        self
    }

    /// Sets the [`EpistemicState`].
    #[must_use]
    pub fn with_epistemic(mut self, epistemic: EpistemicState) -> Self {
        self.epistemic = epistemic;
        self
    }

    /// Marks the item explicitly pinned.
    #[must_use]
    pub const fn with_pinned(mut self, pinned: bool) -> Self {
        self.pinned = pinned;
        self
    }

    /// Sets the summarization generation depth (`0` for raw turns/observations).
    #[must_use]
    pub const fn with_summary_generation(mut self, generation: u32) -> Self {
        self.summary_generation = generation;
        self
    }

    /// Attaches a pre-computed [`DiskPointer`].
    #[must_use]
    pub fn with_disk_pointer(mut self, pointer: DiskPointer) -> Self {
        self.disk_pointer = Some(pointer);
        self
    }
}

/// Deterministic dependency-free token estimator using the standard ~4 chars/token
/// ceiling approximation (`0` for empty input).
pub fn estimate_tokens(text: &str) -> u32 {
    if text.is_empty() {
        return 0;
    }
    let chars = text.chars().count();
    u32::try_from(chars.div_ceil(4)).unwrap_or(u32::MAX)
}
