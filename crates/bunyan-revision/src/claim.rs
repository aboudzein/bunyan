//! Bi-temporal claims, AGM epistemic entrenchment authority ranks, conflict
//! records, and Doyle TMS dependency links.
//!
//! # Bi-Temporal Representation (Snodgrass 1995 / 1999)
//!
//! Every [`Claim`] carries **two independent timelines**:
//!
//! - **Valid time (`[valid_from, valid_until)`):** When the asserted fact held
//!   in the external world (half-open interval: `valid_from <= t < valid_until`,
//!   or unbounded if `valid_until` is `None`).
//! - **Transaction time (`[recorded_at, superseded_at)`):** When this belief
//!   engine recorded the claim and when it ceased to be part of the latest
//!   accepted belief state.
//!
//! In addition, `Claim` stores `asserted_valid_until` — the original valid-time
//! end asserted when the claim first entered the system, before a later claim
//! closed `valid_until` upon supersession. Keeping both `asserted_valid_until`
//! and `valid_until` on the claim lets point-in-time bi-temporal queries reconstruct
//! past belief states (`t_x < superseded_at`) without duplicating rows or losing
//! audit fidelity.
//!
//! # Epistemic Entrenchment ([`Authority`])
//!
//! Following Gärdenfors & Makinson (1988), beliefs are ordered by **epistemic
//! entrenchment** ($\varphi \preceq \psi$): how reluctant the system is to give
//! up a claim when forced into contradiction. [`Authority`] encodes five crisp
//! levels (`Inferred < Reported < Observed < Authoritative < Axiomatic`) so an
//! unverified rumor cannot silently displace a cryptographically signed or
//! authoritative observation.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::slot::{ScopeId, SlotKey, Timestamp};

macro_rules! claim_id_newtype {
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

claim_id_newtype!(
    /// Unique identifier for a [`Claim`] inside a [`ScopeId`].
    ClaimId
);

claim_id_newtype!(
    /// Unique identifier for a [`ConflictRecord`] inside a [`ScopeId`].
    ConflictId
);

claim_id_newtype!(
    /// Unique identifier for a downstream artifact or action ([`Dependency`]) that relies on claims.
    DependentId
);

/// Opaque provenance locator pointing back to the evidence backing a [`Claim`].
///
/// Matches the provenance convention across Bunyan crates without coupling the
/// domain core to filesystems or external citation stores.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SourceRef {
    /// Stable URI, release tag, commit SHA, or human-readable locator.
    pub uri: String,
    /// Optional verbatim snippet or excerpt supporting the claim.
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

    /// Attaches an excerpt or anchor text to this provenance reference.
    #[must_use]
    pub fn with_excerpt(mut self, excerpt: impl Into<String>) -> Self {
        self.excerpt = Some(excerpt.into());
        self
    }
}

/// Epistemic entrenchment rank ($\varphi \preceq \psi$) governing which claim survives a conflict.
///
/// Ranked strictly from weakest (`Inferred`) to strongest (`Axiomatic`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Authority {
    /// Heuristic deduction or unverified guess (`rank = 10`).
    Inferred = 10,
    /// Second-hand report, mirror poll, or external webhook (`rank = 20`).
    Reported = 20,
    /// Direct measurement, test run, or primary API observation (`rank = 30`).
    Observed = 30,
    /// Signed release artifact, owner-verified state, or source of truth (`rank = 40`).
    Authoritative = 40,
    /// Immutable system invariant or bootstrap axiom (`rank = 50`).
    Axiomatic = 50,
}

impl Authority {
    /// Returns the numeric entrenchment rank used for ordering and persistence.
    pub const fn rank(self) -> u8 {
        self as u8
    }

    /// Reconstructs an [`Authority`] from its stored numeric rank.
    pub const fn from_rank(rank: u8) -> Option<Self> {
        match rank {
            10 => Some(Self::Inferred),
            20 => Some(Self::Reported),
            30 => Some(Self::Observed),
            40 => Some(Self::Authoritative),
            50 => Some(Self::Axiomatic),
            _ => None,
        }
    }
}

impl fmt::Display for Authority {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Self::Inferred => "inferred",
            Self::Reported => "reported",
            Self::Observed => "observed",
            Self::Authoritative => "authoritative",
            Self::Axiomatic => "axiomatic",
        };
        f.write_str(s)
    }
}

/// Error returned when parsing an [`Authority`] from text.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[error(
    "invalid authority '{0}': expected inferred, reported, observed, authoritative, or axiomatic"
)]
pub struct AuthorityParseError(pub String);

impl FromStr for Authority {
    type Err = AuthorityParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "inferred" => Ok(Self::Inferred),
            "reported" => Ok(Self::Reported),
            "observed" => Ok(Self::Observed),
            "authoritative" => Ok(Self::Authoritative),
            "axiomatic" => Ok(Self::Axiomatic),
            other => Err(AuthorityParseError(other.to_owned())),
        }
    }
}

/// Lifecycle state of a [`Claim`] in the non-destructive audit log.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ClaimStatus {
    /// Currently accepted as part of the belief state during its valid interval.
    Active,
    /// Replaced or corrected by another claim (which may be identified by `superseded_by`).
    Superseded,
    /// Explicitly withdrawn without necessarily asserting a replacement value.
    Retracted,
    /// Held in an unresolved [`ConflictRecord`] alongside rival claims on the same functional slot.
    Contested,
    /// Valid-time interval `[valid_from, valid_until)` elapsed as of an expiry sweep.
    Expired,
    /// Recorded for audit but never part of the belief state: a source the
    /// [`TrustTable`](crate::revise::TrustTable) does not let set a value (for
    /// example, an assistant restating its own guess). A held claim never
    /// supersedes, contests, reinforces or justifies anything; a trusted source
    /// restating the same value is what makes it a belief.
    Held,
}

impl fmt::Display for ClaimStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Self::Active => "active",
            Self::Superseded => "superseded",
            Self::Retracted => "retracted",
            Self::Contested => "contested",
            Self::Expired => "expired",
            Self::Held => "held",
        };
        f.write_str(s)
    }
}

/// Error returned when parsing a [`ClaimStatus`] from text.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[error("invalid claim status '{0}'")]
pub struct ClaimStatusParseError(pub String);

impl FromStr for ClaimStatus {
    type Err = ClaimStatusParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "active" => Ok(Self::Active),
            "superseded" => Ok(Self::Superseded),
            "retracted" => Ok(Self::Retracted),
            "contested" => Ok(Self::Contested),
            "expired" => Ok(Self::Expired),
            "held" => Ok(Self::Held),
            other => Err(ClaimStatusParseError(other.to_owned())),
        }
    }
}

/// A bi-temporal assertion binding a value to a canonical [`SlotKey`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Claim {
    /// Unique identifier within `slot.scope`.
    pub id: ClaimId,
    /// Canonical `(scope, entity, attribute)` slot and cardinality rule.
    pub slot: SlotKey,
    /// Asserted value for the slot.
    pub value: String,
    /// Inclusive start of valid time ($v_{\text{from}}$).
    pub valid_from: Timestamp,
    /// Exclusive end of valid time ($v_{\text{until}}$) after any later revision; `None` means open-ended.
    pub valid_until: Option<Timestamp>,
    /// Original exclusive valid-time end asserted when the claim entered the system.
    ///
    /// Preserved separately from `valid_until` so bi-temporal point-in-time queries
    /// at transaction times before `superseded_at` see the pre-revision interval.
    pub asserted_valid_until: Option<Timestamp>,
    /// Transaction time ($r_{\text{at}}$) when this claim was recorded by the system.
    pub recorded_at: Timestamp,
    /// Transaction time ($s_{\text{at}}$) when this claim left `Active` status.
    pub superseded_at: Option<Timestamp>,
    /// Replacement [`ClaimId`] that superseded or defeated this claim, if any.
    pub superseded_by: Option<ClaimId>,
    /// Epistemic entrenchment rank ($\varphi \preceq \psi$).
    pub authority: Authority,
    /// Degree of support in `[0.0, 1.0]`; independent corroborations combine via Noisy-OR.
    pub confidence: f64,
    /// Provenance citations supporting this claim.
    pub sources: Vec<SourceRef>,
    /// Current lifecycle status.
    pub status: ClaimStatus,
    /// Optional human-readable rationale or revision note.
    pub note: Option<String>,
}

impl Claim {
    /// Creates an active, open-ended [`Claim`] with default confidence `0.8`.
    pub fn new(
        id: impl Into<ClaimId>,
        slot: SlotKey,
        value: impl Into<String>,
        valid_from: Timestamp,
        recorded_at: Timestamp,
        authority: Authority,
    ) -> Self {
        Self {
            id: id.into(),
            slot,
            value: value.into(),
            valid_from,
            valid_until: None,
            asserted_valid_until: None,
            recorded_at,
            superseded_at: None,
            superseded_by: None,
            authority,
            confidence: 0.8,
            sources: Vec::new(),
            status: ClaimStatus::Active,
            note: None,
        }
    }

    /// Sets an explicit exclusive valid-time boundary on both `valid_until` and
    /// `asserted_valid_until`.
    #[must_use]
    pub fn with_valid_until(mut self, valid_until: Timestamp) -> Self {
        self.valid_until = Some(valid_until);
        self.asserted_valid_until = Some(valid_until);
        self
    }

    /// Sets the initial confidence value (clamped cleanly during revision/validation).
    #[must_use]
    pub fn with_confidence(mut self, confidence: f64) -> Self {
        self.confidence = confidence;
        self
    }

    /// Appends a [`SourceRef`] citation to this claim.
    #[must_use]
    pub fn with_source(mut self, source: SourceRef) -> Self {
        self.sources.push(source);
        self
    }

    /// Attaches a human-readable rationale or annotation.
    #[must_use]
    pub fn with_note(mut self, note: impl Into<String>) -> Self {
        self.note = Some(note.into());
        self
    }

    /// Returns `true` iff `valid_at` falls inside the half-open valid-time interval
    /// `[self.valid_from, self.valid_until)`.
    pub fn is_valid_at(&self, valid_at: Timestamp) -> bool {
        interval_contains(self.valid_from, self.valid_until, valid_at)
    }
}

/// Returns `true` iff half-open interval `[from, until)` contains `t` (`from <= t < until`).
pub fn interval_contains(from: Timestamp, until: Option<Timestamp>, t: Timestamp) -> bool {
    if let Some(end) = until
        && end <= from
    {
        return false;
    }
    t >= from && until.is_none_or(|end| t < end)
}

/// Returns `true` iff two half-open valid-time intervals `[a_from, a_until)` and
/// `[b_from, b_until)` share at least one instant.
pub fn valid_intervals_overlap(
    a_from: Timestamp,
    a_until: Option<Timestamp>,
    b_from: Timestamp,
    b_until: Option<Timestamp>,
) -> bool {
    if a_until.is_some_and(|end| end <= a_from) || b_until.is_some_and(|end| end <= b_from) {
        return false;
    }
    let a_before_b = a_until.is_some_and(|a_end| a_end <= b_from);
    let b_before_a = b_until.is_some_and(|b_end| b_end <= a_from);
    !a_before_b && !b_before_a
}

/// Lifecycle state of a [`ConflictRecord`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ConflictStatus {
    /// Contradiction remains unresolved; participating claims are [`ClaimStatus::Contested`].
    Open,
    /// Resolved by human/agent choice, retraction, or higher-authority supersession.
    Resolved,
}

impl fmt::Display for ConflictStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Open => f.write_str("open"),
            Self::Resolved => f.write_str("resolved"),
        }
    }
}

/// Error returned when parsing a [`ConflictStatus`] from text.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[error("invalid conflict status '{0}'")]
pub struct ConflictStatusParseError(pub String);

impl FromStr for ConflictStatus {
    type Err = ConflictStatusParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "open" => Ok(Self::Open),
            "resolved" => Ok(Self::Resolved),
            other => Err(ConflictStatusParseError(other.to_owned())),
        }
    }
}

/// Explicit record of two or more concurrent, incompatible claims on a [`Cardinality::Functional`](crate::slot::Cardinality::Functional) slot.
///
/// Rather than silently picking the last writer when authorities are incomparable,
/// `bunyan-revision` preserves every contender as [`ClaimStatus::Contested`] inside
/// a `ConflictRecord` until higher authority arrives or a resolver picks a winner.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConflictRecord {
    /// Unique conflict identifier inside `scope`.
    pub id: ConflictId,
    /// Multi-tenant isolation scope.
    pub scope: ScopeId,
    /// Contested functional slot.
    pub slot: SlotKey,
    /// All participating claim IDs (sorted deterministically).
    pub claim_ids: Vec<ClaimId>,
    /// Transaction time when the contradiction was first detected.
    pub opened_at: Timestamp,
    /// Whether the conflict is still open or has been resolved.
    pub status: ConflictStatus,
    /// Transaction time when the conflict closed, if resolved.
    pub resolved_at: Option<Timestamp>,
    /// Winning claim ID if resolved in favor of a survivor, or `None` if all contenders were retracted.
    pub winning_claim_id: Option<ClaimId>,
    /// Optional note documenting how the conflict was adjudicated.
    pub resolution_note: Option<String>,
}

/// Most support sets one [`Dependency`] may carry: `depends_on` plus up to seven
/// [`alternatives`](Dependency::alternatives).
pub const MAX_SUPPORT_SETS: usize = 8;

/// Justification link declaring that a downstream artifact, task, or derived belief
/// (`dependent_id`) assumes one or more claims (`depends_on`) remain [`ClaimStatus::Active`].
///
/// A dependent may hold several **support sets**, as in Doyle's original TMS: `depends_on`
/// is the first, [`alternatives`](Self::alternatives) the rest. Each set is a conjunction
/// (every claim in it must stay active); the dependent stays valid while **any** set does,
/// so losing one premise never invalidates a dependent another set still justifies.
///
/// Derived dependents can also chain onto upstream dependents via `depends_on_dependents`
/// so Doyle TMS cascading propagates invalidations cleanly across multi-hop DAGs and
/// terminates safely even if dependency links contain cycles.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Dependency {
    /// Multi-tenant scope owning both dependent and referenced claims.
    pub scope: ScopeId,
    /// Identifier of the downstream artifact, plan step, or derived conclusion.
    pub dependent_id: DependentId,
    /// Application-defined category (for example, `"artifact"`, `"task"`, `"derived_report"`).
    pub kind: String,
    /// Human-readable description of the dependent artifact or action.
    pub label: String,
    /// Direct claim IDs that justify this dependent (its first support set).
    pub depends_on: Vec<ClaimId>,
    /// Further support sets, each sufficient on its own (at most
    /// [`MAX_SUPPORT_SETS`]` - 1`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub alternatives: Vec<Vec<ClaimId>>,
    /// Optional upstream dependent IDs whose invalidation transitively invalidates this dependent.
    pub depends_on_dependents: Vec<DependentId>,
    /// Timestamp when the justification link was registered.
    pub registered_at: Timestamp,
}

impl Dependency {
    /// Creates a justification link declaring that `dependent_id` relies on `depends_on`.
    pub fn new(
        scope: impl Into<ScopeId>,
        dependent_id: impl Into<DependentId>,
        kind: impl Into<String>,
        label: impl Into<String>,
        depends_on: Vec<ClaimId>,
        registered_at: Timestamp,
    ) -> Self {
        Self {
            scope: scope.into(),
            dependent_id: dependent_id.into(),
            kind: kind.into(),
            label: label.into(),
            depends_on,
            alternatives: Vec::new(),
            depends_on_dependents: Vec::new(),
            registered_at,
        }
    }

    /// Adds another support set: the dependent stays valid while this set, or any
    /// other, remains wholly active. An empty set is ignored.
    #[must_use]
    pub fn or_supported_by<I, C>(mut self, set: I) -> Self
    where
        I: IntoIterator<Item = C>,
        C: Into<ClaimId>,
    {
        let set: Vec<ClaimId> = set.into_iter().map(Into::into).collect();
        if !set.is_empty() {
            self.alternatives.push(set);
        }
        self
    }

    /// Every support set, in order: `depends_on` first (unless it is empty while
    /// alternatives exist), then each alternative.
    pub fn support_sets(&self) -> Vec<&[ClaimId]> {
        let mut sets: Vec<&[ClaimId]> = Vec::with_capacity(1 + self.alternatives.len());
        if !self.depends_on.is_empty() || self.alternatives.is_empty() {
            sets.push(&self.depends_on);
        }
        sets.extend(self.alternatives.iter().map(Vec::as_slice));
        sets
    }

    /// Every claim ID named by any support set (may repeat).
    pub fn all_claim_ids(&self) -> impl Iterator<Item = &ClaimId> {
        self.depends_on
            .iter()
            .chain(self.alternatives.iter().flatten())
    }

    /// Whether some support set is still wholly active under `is_active`. A
    /// dependent with no direct claims (only upstream dependents) always has one.
    pub fn has_surviving_support(&self, is_active: impl Fn(&ClaimId) -> bool) -> bool {
        self.support_sets()
            .iter()
            .any(|set| set.iter().all(&is_active))
    }

    /// Declares upstream dependents whose invalidation transitively cascades to this dependent.
    #[must_use]
    pub fn with_upstream_dependents<I, D>(mut self, upstream: I) -> Self
    where
        I: IntoIterator<Item = D>,
        D: Into<DependentId>,
    {
        self.depends_on_dependents = upstream.into_iter().map(Into::into).collect();
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn valid_intervals_follow_half_open_semantics() {
        let t0 = Timestamp::from_ymd(2026, 12, 1);
        let t1 = Timestamp::from_ymd(2026, 12, 3);
        let t2 = Timestamp::from_ymd(2026, 12, 5);

        // Adjacent half-open intervals [t0, t1) and [t1, t2) do NOT overlap.
        assert!(!valid_intervals_overlap(t0, Some(t1), t1, Some(t2)));
        assert!(interval_contains(t0, Some(t1), t0));
        assert!(!interval_contains(t0, Some(t1), t1));

        // Overlapping [t0, None) and [t1, Some(t2)) overlap cleanly.
        assert!(valid_intervals_overlap(t0, None, t1, Some(t2)));

        // Empty interval [t0, t0) never overlaps or contains anything.
        assert!(!interval_contains(t0, Some(t0), t0));
        assert!(!valid_intervals_overlap(t0, Some(t0), t0, None));
    }

    #[test]
    fn authority_ordering_matches_epistemic_entrenchment() {
        assert!(Authority::Inferred < Authority::Reported);
        assert!(Authority::Reported < Authority::Observed);
        assert!(Authority::Observed < Authority::Authoritative);
        assert!(Authority::Authoritative < Authority::Axiomatic);
    }
}
