//! Atomic concept primitives, Zettelkasten links, and minimal time/provenance types.
//!
//! Nothing in this module performs I/O or schedules reviews. It defines the
//! plain data structures shared by every other layer in `bunyan-mnemonic`:
//!
//! - [`ScopeId`] isolates independent learners, workspaces, or corpora inside
//!   one storage backend.
//! - [`Concept`] captures one atomic mental model—its intuition, formal anchor,
//!   failure boundary (`where_it_breaks`), and [`SourceRef`] provenance.
//! - [`ConceptLink`] and [`LinkKind`] express typed, directed relations between
//!   concepts so memory stays connected rather than degenerating into isolated
//!   flashcards.
//! - [`Timestamp`] represents UTC Unix epoch seconds with calendar helpers and
//!   no dependency on `chrono`, `time`, or `jiff`.

use std::fmt;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::fsrs::{MemoryState, Rating};

/// Number of seconds in one canonical 24-hour day (`86_400.0`).
///
/// FSRS intervals and decay curves are expressed in floating-point days so
/// same-day reviews (`< 1.0` day) and multi-year reviews share one continuous
/// time unit.
pub const SECONDS_PER_DAY: f64 = 86_400.0;

/// Multi-tenant isolation key separating independent learners or knowledge scopes.
///
/// Every concept, link, memory state, and review log carries a `ScopeId` so
/// storage implementations can host many learners or topics without cross-talk.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ScopeId(String);

impl ScopeId {
    /// Creates a new scope identifier.
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// Returns the underlying scope identifier slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ScopeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl From<&str> for ScopeId {
    fn from(value: &str) -> Self {
        Self::new(value)
    }
}

impl From<String> for ScopeId {
    fn from(value: String) -> Self {
        Self::new(value)
    }
}

/// Unique identifier for an atomic [`Concept`] within a [`ScopeId`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ConceptId(String);

impl ConceptId {
    /// Creates a new concept identifier.
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// Returns the underlying concept identifier slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ConceptId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl From<&str> for ConceptId {
    fn from(value: &str) -> Self {
        Self::new(value)
    }
}

impl From<String> for ConceptId {
    fn from(value: String) -> Self {
        Self::new(value)
    }
}

/// Opaque pointer to the source material from which a concept was distilled.
///
/// Keeping provenance opaque as a URI/locator plus an optional excerpt means
/// `bunyan-mnemonic` works equally well for textbooks, research papers, lecture
/// notes, or local markdown files without inventing file-system coupling.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceRef {
    /// Stable URI or human-readable locator (for example, `isbn:...#ch4` or `https://...`).
    pub uri: String,
    /// Optional verbatim quote or anchor passage supporting the concept.
    pub excerpt: Option<String>,
}

impl SourceRef {
    /// Creates a provenance reference without an excerpt.
    pub fn new(uri: impl Into<String>) -> Self {
        Self {
            uri: uri.into(),
            excerpt: None,
        }
    }

    /// Attaches a verbatim excerpt or page anchor to this source reference.
    #[must_use]
    pub fn with_excerpt(mut self, excerpt: impl Into<String>) -> Self {
        self.excerpt = Some(excerpt.into());
        self
    }
}

/// UTC timestamp stored as signed Unix epoch seconds.
///
/// # Design choice
///
/// A core research crate shouldn't force callers onto a specific datetime crate
/// (`chrono`, `time`, or `jiff`). Storing Unix epoch seconds as an `i64` makes
/// serialization trivial, keeps time deltas exact to the second, and turns
/// deterministic simulation (like the 30-day walkthrough) into simple arithmetic.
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
    /// Month (`1..=12`) and day (`1..=31`) are clamped to sensible minimum bounds
    /// using Howard Hinnant's `days_from_civil` algorithm so tests and examples can
    /// build readable dates without external dependencies.
    pub fn from_ymd(year: i32, month: u8, day: u8) -> Self {
        let m = i64::from(month.clamp(1, 12));
        let d = i64::from(day.clamp(1, 31));
        let y = i64::from(year) - i64::from(m <= 2);
        let era = if y >= 0 { y } else { y - 399 } / 400;
        let yoe = y - era * 400; // [0, 399]
        let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1; // [0, 365]
        let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy; // [0, 146096]
        let days = era * 146_097 + doe - 719_468;
        Self(days * 86_400)
    }

    /// Advances (or rewinds) this timestamp by a floating-point number of days.
    #[must_use]
    pub fn plus_days(self, days: f64) -> Self {
        if !days.is_finite() {
            return self;
        }
        #[expect(clippy::cast_possible_truncation)]
        let delta_secs = (days * SECONDS_PER_DAY).round() as i64;
        Self(self.0.saturating_add(delta_secs))
    }

    /// Returns the elapsed days between `earlier` and `self` (`(self - earlier) / 86_400.0`).
    ///
    /// Negative if `self` is earlier than `earlier`.
    pub fn days_since(self, earlier: Self) -> f64 {
        #[expect(clippy::cast_precision_loss)]
        let delta = (self.0 - earlier.0) as f64;
        delta / SECONDS_PER_DAY
    }
}

impl fmt::Display for Timestamp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Howard Hinnant's civil_from_days algorithm (inverse of days_from_civil).
        let days = self.0.div_euclid(86_400);
        let secs_of_day = self.0.rem_euclid(86_400);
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

        let hour = secs_of_day / 3600;
        let minute = (secs_of_day % 3600) / 60;
        let second = secs_of_day % 60;
        write!(
            f,
            "{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z"
        )
    }
}

/// An atomic, source-grounded unit of understanding to retain over time.
///
/// Unlike trivia flashcards that test isolated facts, a [`Concept`] explicitly
/// stores *why* an idea works (`intuition`), an optional crisp invariant or
/// equation (`formal_anchor`), and its failure boundary (`where_it_breaks`). That
/// structure enables elaborative interrogation instead of rote recall.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Concept {
    /// Unique identifier within `scope`.
    pub id: ConceptId,
    /// Multi-tenant owner/corpus scope.
    pub scope: ScopeId,
    /// Short human title for the idea.
    pub title: String,
    /// Core mental model: why the idea is true and how it works in plain words.
    pub intuition: String,
    /// Optional formal statement, invariant, equation, or type/protocol signature.
    pub formal_anchor: Option<String>,
    /// Optional edge cases, assumptions, or conditions under which the concept breaks down.
    pub where_it_breaks: Option<String>,
    /// Topic tags used to focus review sessions without rigid folder hierarchies.
    pub topics: Vec<String>,
    /// Opaque citations back to the primary reading or material.
    pub sources: Vec<SourceRef>,
    /// Creation time (UTC).
    pub created_at: Timestamp,
    /// Last modification time (UTC).
    pub updated_at: Timestamp,
}

impl Concept {
    /// Creates an atomic concept with its required intuition and creation timestamp.
    pub fn new(
        id: impl Into<ConceptId>,
        scope: impl Into<ScopeId>,
        title: impl Into<String>,
        intuition: impl Into<String>,
        created_at: Timestamp,
    ) -> Self {
        Self {
            id: id.into(),
            scope: scope.into(),
            title: title.into(),
            intuition: intuition.into(),
            formal_anchor: None,
            where_it_breaks: None,
            topics: Vec::new(),
            sources: Vec::new(),
            created_at,
            updated_at: created_at,
        }
    }

    /// Sets the formal invariant, equation, or precise technical anchor.
    #[must_use]
    pub fn with_formal_anchor(mut self, anchor: impl Into<String>) -> Self {
        self.formal_anchor = Some(anchor.into());
        self
    }

    /// Documents the boundary conditions or assumptions where this concept fails.
    #[must_use]
    pub fn with_where_it_breaks(mut self, failure_mode: impl Into<String>) -> Self {
        self.where_it_breaks = Some(failure_mode.into());
        self
    }

    /// Attaches topic tags for focused review queues.
    #[must_use]
    pub fn with_topics<I, S>(mut self, topics: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.topics = topics.into_iter().map(Into::into).collect();
        self
    }

    /// Appends a [`SourceRef`] provenance citation.
    #[must_use]
    pub fn with_source(mut self, source: SourceRef) -> Self {
        self.sources.push(source);
        self
    }
}

/// Directed semantic relationship between two concepts (`from --[kind]--> to`).
///
/// The edge direction matters most for [`LinkKind::Requires`]: `A --Requires--> B`
/// means understanding `A` depends on knowing `B` (so `B` is a prerequisite of `A`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum LinkKind {
    /// `from` conceptually depends on `to`; `to` is a prerequisite of `from`.
    Requires,
    /// `from` resolves or mitigates the failure mode described by `to`.
    Solves,
    /// `from` is usefully understood in explicit contrast with `to`.
    ContrastsWith,
    /// `from` is a sub-mechanism or special case inside `to`.
    PartOf,
    /// `from` generalizes or builds directly atop `to`.
    Extends,
}

impl fmt::Display for LinkKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Requires => "requires",
            Self::Solves => "solves",
            Self::ContrastsWith => "contrasts_with",
            Self::PartOf => "part_of",
            Self::Extends => "extends",
        };
        f.write_str(label)
    }
}

/// A typed, optionally annotated edge in a scope's Zettelkasten concept graph.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConceptLink {
    /// Multi-tenant scope owning both endpoints.
    pub scope: ScopeId,
    /// Origin concept ID.
    pub from: ConceptId,
    /// Target concept ID.
    pub to: ConceptId,
    /// Semantic relationship (`from --[kind]--> to`).
    pub kind: LinkKind,
    /// Optional human explanation of why the connection holds.
    pub rationale: Option<String>,
    /// Timestamp when the connection was recorded.
    pub created_at: Timestamp,
}

impl ConceptLink {
    /// Creates a typed link between two concepts in the same scope.
    pub fn new(
        scope: impl Into<ScopeId>,
        from: impl Into<ConceptId>,
        to: impl Into<ConceptId>,
        kind: LinkKind,
        created_at: Timestamp,
    ) -> Self {
        Self {
            scope: scope.into(),
            from: from.into(),
            to: to.into(),
            kind,
            rationale: None,
            created_at,
        }
    }

    /// Adds a brief note explaining *why* these two concepts are linked.
    #[must_use]
    pub fn with_rationale(mut self, rationale: impl Into<String>) -> Self {
        self.rationale = Some(rationale.into());
        self
    }
}

/// Immutable append-only audit entry for one completed active-recall review.
///
/// Storing the pre- and post-review FSRS [`MemoryState`] alongside the rating
/// and elapsed time makes memory trajectories auditable, replayable, and ready
/// for future parameter optimization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReviewRecord {
    /// Reviewed concept ID.
    pub concept_id: ConceptId,
    /// Multi-tenant scope.
    pub scope: ScopeId,
    /// UTC timestamp when the review took place.
    pub reviewed_at: Timestamp,
    /// Self- or evaluator-assigned recall grade.
    pub rating: Rating,
    /// Days elapsed since the previous review (`0.0` on initial review).
    pub elapsed_days: f64,
    /// Predicted probability of recall just before this review (`1.0` when new).
    pub retrievability_before: f64,
    /// FSRS memory state before this review (`None` on initial encounter).
    pub state_before: Option<MemoryState>,
    /// FSRS memory state after applying this review.
    pub state_after: MemoryState,
    /// Next review interval in days computed for `desired_retention`.
    pub scheduled_interval_days: f64,
    /// Optional elaborative prompt shown to the learner.
    pub prompt_used: Option<String>,
    /// Optional concise note summarizing the learner's answer.
    pub response_summary: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestamp_civil_dates_and_deltas() {
        let epoch = Timestamp::from_ymd(1970, 1, 1);
        assert_eq!(epoch.unix_secs(), 0);
        assert_eq!(epoch.to_string(), "1970-01-01T00:00:00Z");

        let leap = Timestamp::from_ymd(2024, 2, 29);
        assert_eq!(leap.to_string(), "2024-02-29T00:00:00Z");

        let d0 = Timestamp::from_ymd(2026, 12, 5);
        let d5 = d0.plus_days(5.5);
        assert!((d5.days_since(d0) - 5.5).abs() < 1e-9);
        assert_eq!(d5.to_string(), "2026-12-10T12:00:00Z");
    }
}
