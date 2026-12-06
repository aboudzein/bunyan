//! **Deterministic UTC Temporal Grounding** and **Allen's Interval Algebra**.
//!
//! Natural-language facts arrive with relative phrases (`"yesterday"`,
//! `"today"`, `"tomorrow"`, `"3 days ago"`, `"last Tuesday"`,
//! `"two Mondays ago"`, `"until 2026-12-10"`, `"for 2 hours on 2026-12-02"`).
//! Rather than leaving relative text unanchored or letting an LLM hallucinate
//! calendar math, [`anchor_temporal`] deterministically converts every
//! [`RawTemporalExpr`] into an exact UTC half-open [`TimeInterval`]
//! `[start, end)`.
//!
//! [`allen_relation`] and [`overlaps`] then implement all **13 mutually
//! exclusive Allen (1983) interval relations** so downstream stores never treat
//! back-to-back windows (`Meets`: `[t0, t1)` followed by `[t1, t2)`) as a
//! contradiction.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::mention::{
    RawTemporalExpr, SECONDS_PER_DAY, TimeInterval, Timestamp, Weekday, parse_timestamp,
};

/// Errors raised when anchoring temporal expressions or classifying intervals.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum TemporalError {
    /// Expression could not be parsed by deterministic UTC rules.
    #[error("unrecognized temporal expression '{0}'")]
    UnrecognizedExpression(String),
    /// Half-open interval `[start, end)` had `end <= start`.
    #[error("invalid half-open interval [{start}, {end}): end must be strictly greater than start")]
    InvalidInterval {
        /// Interval start timestamp.
        start: Timestamp,
        /// Invalid non-greater interval end timestamp.
        end: Timestamp,
    },
}

/// All 13 mutually exclusive interval relations from James F. Allen (1983).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AllenRelation {
    /// `a.end < b.start`
    Before,
    /// `a.start > b.end`
    After,
    /// `a.end == b.start` (zero overlap!)
    Meets,
    /// `a.start == b.end` (zero overlap!)
    MetBy,
    /// `a.start < b.start < a.end < b.end`
    Overlaps,
    /// `b.start < a.start < b.end < a.end`
    OverlappedBy,
    /// `a.start == b.start && a.end < b.end`
    Starts,
    /// `a.start == b.start && a.end > b.end`
    StartedBy,
    /// `a.start > b.start && a.end < b.end`
    During,
    /// `a.start < b.start && a.end > b.end`
    Contains,
    /// `a.start > b.start && a.end == b.end`
    Finishes,
    /// `a.start < b.start && a.end == b.end`
    FinishedBy,
    /// `a.start == b.start && a.end == b.end`
    Equals,
}

impl AllenRelation {
    /// Returns all 13 Allen relations in canonical order.
    pub const fn all() -> [Self; 13] {
        [
            Self::Before,
            Self::After,
            Self::Meets,
            Self::MetBy,
            Self::Overlaps,
            Self::OverlappedBy,
            Self::Starts,
            Self::StartedBy,
            Self::During,
            Self::Contains,
            Self::Finishes,
            Self::FinishedBy,
            Self::Equals,
        ]
    }

    /// Returns the exact converse relation `r^-1` such that
    /// `allen_relation(b, a) == allen_relation(a, b).inverse()`.
    #[must_use]
    pub const fn inverse(self) -> Self {
        match self {
            Self::Before => Self::After,
            Self::After => Self::Before,
            Self::Meets => Self::MetBy,
            Self::MetBy => Self::Meets,
            Self::Overlaps => Self::OverlappedBy,
            Self::OverlappedBy => Self::Overlaps,
            Self::Starts => Self::StartedBy,
            Self::StartedBy => Self::Starts,
            Self::During => Self::Contains,
            Self::Contains => Self::During,
            Self::Finishes => Self::FinishedBy,
            Self::FinishedBy => Self::Finishes,
            Self::Equals => Self::Equals,
        }
    }

    /// Returns `true` for the 9 relations where `[a.start, a.end)` and
    /// `[b.start, b.end)` share at least one instant (all except `Before`,
    /// `After`, `Meets`, and `MetBy`).
    pub const fn is_overlapping(self) -> bool {
        !matches!(self, Self::Before | Self::After | Self::Meets | Self::MetBy)
    }

    /// Canonical lowercase label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Before => "before",
            Self::After => "after",
            Self::Meets => "meets",
            Self::MetBy => "met_by",
            Self::Overlaps => "overlaps",
            Self::OverlappedBy => "overlapped_by",
            Self::Starts => "starts",
            Self::StartedBy => "started_by",
            Self::During => "during",
            Self::Contains => "contains",
            Self::Finishes => "finishes",
            Self::FinishedBy => "finished_by",
            Self::Equals => "equals",
        }
    }
}

impl fmt::Display for AllenRelation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Deterministically resolves a [`RawTemporalExpr`] into a half-open UTC
/// [`TimeInterval`] anchored at `anchor`.
///
/// # Errors
///
/// Returns [`TemporalError::UnrecognizedExpression`] when the phrase does not
/// match supported deterministic rules, or [`TemporalError::InvalidInterval`]
/// when a finite end bound is not strictly greater than start.
pub fn anchor_temporal(
    expr: &RawTemporalExpr,
    anchor: Timestamp,
) -> Result<TimeInterval, TemporalError> {
    let interval = match expr {
        RawTemporalExpr::Explicit { interval } => *interval,
        RawTemporalExpr::Relative { text } => resolve_phrase(text, anchor)?,
        RawTemporalExpr::Range {
            start_expr,
            end_expr,
        } => {
            let start_iv = resolve_phrase(start_expr, anchor)?;
            let end_ts = match end_expr {
                None => None,
                Some(raw_end) => {
                    let end_iv = resolve_phrase(raw_end, anchor)?;
                    Some(end_iv.start)
                }
            };
            TimeInterval {
                start: start_iv.start,
                end: end_ts,
            }
        }
    };

    validate_interval(interval)?;
    Ok(interval)
}

/// Validates that a half-open interval is strictly non-empty (`end > start` if bounded).
///
/// # Errors
///
/// Returns [`TemporalError::InvalidInterval`] if `end <= Some(start)`.
pub fn validate_interval(iv: TimeInterval) -> Result<(), TemporalError> {
    if let Some(end) = iv.end
        && end.as_secs() <= iv.start.as_secs()
    {
        return Err(TemporalError::InvalidInterval {
            start: iv.start,
            end,
        });
    }
    Ok(())
}

/// Classifies two valid half-open UTC intervals `a` and `b` into one of Allen's
/// 13 mutually exclusive relations (`None` on `end` represents `+infinity`).
///
/// # Errors
///
/// Returns [`TemporalError::InvalidInterval`] if either interval is empty/inverted.
pub fn allen_relation(a: TimeInterval, b: TimeInterval) -> Result<AllenRelation, TemporalError> {
    validate_interval(a)?;
    validate_interval(b)?;

    let a_start = a.start.as_secs();
    let b_start = b.start.as_secs();
    let a_end = a.end.map_or(i64::MAX, Timestamp::as_secs);
    let b_end = b.end.map_or(i64::MAX, Timestamp::as_secs);

    let rel = if a_end < b_start {
        AllenRelation::Before
    } else if a_start > b_end {
        AllenRelation::After
    } else if a_end == b_start {
        AllenRelation::Meets
    } else if a_start == b_end {
        AllenRelation::MetBy
    } else if a_start == b_start && a_end == b_end {
        AllenRelation::Equals
    } else if a_start == b_start && a_end < b_end {
        AllenRelation::Starts
    } else if a_start == b_start && a_end > b_end {
        AllenRelation::StartedBy
    } else if a_start > b_start && a_end == b_end {
        AllenRelation::Finishes
    } else if a_start < b_start && a_end == b_end {
        AllenRelation::FinishedBy
    } else if a_start > b_start && a_end < b_end {
        AllenRelation::During
    } else if a_start < b_start && a_end > b_end {
        AllenRelation::Contains
    } else if a_start < b_start && a_end < b_end {
        AllenRelation::Overlaps
    } else {
        AllenRelation::OverlappedBy
    };

    Ok(rel)
}

/// Returns `true` iff two valid half-open intervals `[a.start, a.end)` and
/// `[b.start, b.end)` share at least one common instant (`a.start < b.end && b.start < a.end`).
pub fn overlaps(a: TimeInterval, b: TimeInterval) -> bool {
    if !a.is_valid() || !b.is_valid() {
        return false;
    }
    let a_end = a.end.map_or(i64::MAX, Timestamp::as_secs);
    let b_end = b.end.map_or(i64::MAX, Timestamp::as_secs);
    a.start.as_secs() < b_end && b.start.as_secs() < a_end
}

fn resolve_phrase(raw: &str, anchor: Timestamp) -> Result<TimeInterval, TemporalError> {
    let trimmed = raw.trim();
    let lower = trimmed.to_ascii_lowercase();
    let anchor_day = anchor.day_start();

    match lower.as_str() {
        "today" => return Ok(TimeInterval::new(anchor_day, anchor_day.plus_days(1))),
        "yesterday" => {
            let start = anchor_day.plus_days(-1);
            return Ok(TimeInterval::new(start, anchor_day));
        }
        "tomorrow" => {
            let start = anchor_day.plus_days(1);
            return Ok(TimeInterval::new(start, start.plus_days(1)));
        }
        _ => {}
    }

    if let Some(rest) = lower.strip_prefix("until ") {
        let end_ts = parse_anchor_or_date(rest.trim(), anchor)?;
        return Ok(TimeInterval::new(anchor, end_ts));
    }

    if let Some(rest) = lower
        .strip_prefix("since ")
        .or_else(|| lower.strip_prefix("from "))
    {
        let start_ts = parse_anchor_or_date(rest.trim(), anchor)?;
        return Ok(TimeInterval::open_from(start_ts));
    }

    if let Some(rest) = lower.strip_prefix("for ") {
        return parse_duration_phrase(rest.trim(), anchor);
    }

    if let Some(rest) = lower.strip_prefix("in ")
        && let Some(num_str) = rest
            .strip_suffix(" days")
            .or_else(|| rest.strip_suffix(" day"))
        && let Some(n) = parse_small_count(num_str.trim())
    {
        let start = anchor_day.plus_days(n);
        return Ok(TimeInterval::new(start, start.plus_days(1)));
    }

    if let Some(prefix) = lower.strip_suffix(" ago") {
        return parse_ago_phrase(prefix.trim(), anchor_day);
    }

    if let Some(wd_str) = lower.strip_prefix("last ")
        && let Ok(target_wd) = Weekday::from_str(wd_str.trim())
    {
        let start = previous_weekday_start(anchor_day, target_wd, 0);
        return Ok(TimeInterval::new(start, start.plus_days(1)));
    }

    // Bare ISO date `YYYY-MM-DD` yields 24h day window; bare full timestamp yields open interval.
    if trimmed.len() == 10
        && trimmed.chars().filter(|c| *c == '-').count() == 2
        && let Ok(day) = parse_timestamp(trimmed)
    {
        return Ok(TimeInterval::new(day, day.plus_days(1)));
    }

    if let Ok(ts) = parse_timestamp(trimmed) {
        return Ok(TimeInterval::open_from(ts));
    }

    Err(TemporalError::UnrecognizedExpression(raw.to_owned()))
}

fn parse_anchor_or_date(expr: &str, anchor: Timestamp) -> Result<Timestamp, TemporalError> {
    if let Ok(ts) = parse_timestamp(expr) {
        return Ok(ts);
    }
    let iv = resolve_phrase(expr, anchor)?;
    Ok(iv.start)
}

fn parse_duration_phrase(rest: &str, anchor: Timestamp) -> Result<TimeInterval, TemporalError> {
    let parts: Vec<&str> = rest.split_whitespace().collect();
    if parts.len() >= 2
        && let Some(hours) = parse_small_count(parts[0])
        && matches!(parts[1], "hour" | "hours" | "hr" | "hrs")
    {
        if parts.len() == 2 {
            return Ok(TimeInterval::new(anchor, anchor.plus_hours(hours)));
        }
        if parts.len() == 4 && parts[2] == "on" {
            let day = parse_timestamp(parts[3])
                .map_err(|_| TemporalError::UnrecognizedExpression(format!("for {rest}")))?;
            return Ok(TimeInterval::new(day, day.plus_hours(hours)));
        }
    }
    Err(TemporalError::UnrecognizedExpression(format!("for {rest}")))
}

fn parse_ago_phrase(prefix: &str, anchor_day: Timestamp) -> Result<TimeInterval, TemporalError> {
    let words: Vec<&str> = prefix.split_whitespace().collect();
    if words.len() == 2
        && let Some(n) = parse_small_count(words[0])
    {
        if matches!(words[1], "day" | "days") {
            let start = anchor_day.plus_days(-n);
            return Ok(TimeInterval::new(start, start.plus_days(1)));
        }
        if matches!(words[1], "week" | "weeks") {
            let start = anchor_day.plus_days(-7 * n);
            return Ok(TimeInterval::new(start, start.plus_days(1)));
        }
        if let Ok(target_wd) = Weekday::from_str(words[1]) {
            let extra_weeks = n.saturating_sub(1);
            let start = previous_weekday_start(anchor_day, target_wd, extra_weeks);
            return Ok(TimeInterval::new(start, start.plus_days(1)));
        }
    }
    Err(TemporalError::UnrecognizedExpression(format!(
        "{prefix} ago"
    )))
}

fn previous_weekday_start(anchor_day: Timestamp, target: Weekday, extra_weeks: i64) -> Timestamp {
    let anchor_dsm = i64::from(anchor_day.weekday().days_since_monday());
    let target_dsm = i64::from(target.days_since_monday());
    let mut delta = (anchor_dsm - target_dsm).rem_euclid(7);
    if delta == 0 {
        delta = 7;
    }
    let total_days = delta + 7 * extra_weeks.max(0);
    Timestamp::from_secs(anchor_day.as_secs() - total_days * SECONDS_PER_DAY)
}

fn parse_small_count(raw: &str) -> Option<i64> {
    if let Ok(n) = raw.parse::<i64>() {
        return (n >= 0).then_some(n);
    }
    match raw {
        "a" | "an" | "one" => Some(1),
        "two" => Some(2),
        "three" => Some(3),
        "four" => Some(4),
        "five" => Some(5),
        "six" => Some(6),
        "seven" => Some(7),
        "eight" => Some(8),
        "nine" => Some(9),
        "ten" => Some(10),
        "eleven" => Some(11),
        "twelve" => Some(12),
        "thirteen" => Some(13),
        "fourteen" => Some(14),
        _ => None,
    }
}
