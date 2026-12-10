//! Pure, deterministic AGM belief revision and bi-temporal supersession policy.
//!
//! # Formal Foundations
//!
//! This module operationalizes the **AGM paradigm** (Alchourrón, Gärdenfors, &
//! Makinson 1985) and **Epistemic Entrenchment** (Gärdenfors & Makinson 1988),
//! adapted for finite, scoped engineering propositions with explicit bi-temporal
//! intervals:
//!
//! - **Expansion ($K + \varphi$):** When a slot has no overlapping conflicting
//!   claims (or when a `SetValued` slot receives a distinct value), the incoming
//!   claim joins the belief set without displacing anything.
//! - **Corroboration / Reinforcement:** When an incoming claim repeats the exact
//!   active value already held for an overlapping interval, history is preserved
//!   while confidence combines monotonically via Noisy-OR (`1 - (1 - c1) * (1 - c2)`)
//!   and provenance citations merge cleanly.
//! - **Contraction ($K \div \varphi$):** [`plan_retraction`] and
//!   [`plan_expirations`] remove a claim from active acceptance without deleting
//!   its audit row.
//! - **Revision via the Levi Identity ($K * \varphi = (K \div \neg \varphi) + \varphi$):**
//!   On a [`Cardinality::Functional`] slot, accepting an incompatible claim $\varphi$
//!   requires contracting any overlapping rival claims first:
//!   - **Stronger entrenchment ($\text{auth}(\varphi) > \max \text{auth}(\psi)$):**
//!     The incoming claim supersedes rivals and closes open conflicts.
//!   - **Weaker entrenchment ($\text{auth}(\varphi) < \text{auth}(\psi)$):**
//!     Following Hansson's *non-prioritized belief revision* (1999), an untrusted
//!     or lower-entrenchment report is rejected (`RejectedByEntrenchment`) rather
//!     than overwriting a higher-authority incumbent, while still preserving the
//!     rejected attempt in audit history.
//!   - **Equal authority + clear forward valid-time succession:** When prior open-ended
//!     claims end before or at the new fact's valid start (`valid_from` advances by
//!     at least `min_succession_gap_secs`), the newer observation supersedes the
//!     previous fact cleanly along valid time (`[v_from, incoming.valid_from)`).
//!   - **Concurrent incomparable contradiction:** When neither authority dominates
//!     nor clear valid-time succession separates them, both claims enter
//!     [`ClaimStatus::Contested`] inside an explicit [`ConflictRecord`] instead of
//!     silently picking the last writer.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::claim::{
    Authority, Claim, ClaimId, ClaimStatus, ConflictId, ConflictRecord, ConflictStatus, SourceRef,
    valid_intervals_overlap,
};
use crate::slot::{Cardinality, Timestamp};

/// Policy parameters governing equal-authority temporal succession on functional slots.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RevisionPolicy {
    /// Whether an equal-authority claim whose `valid_from` advances past an open-ended
    /// active claim supersedes it rather than opening a conflict.
    pub allow_equal_authority_succession: bool,
    /// Minimum forward valid-time gap (in seconds) required for equal-authority succession.
    pub min_succession_gap_secs: i64,
}

impl Default for RevisionPolicy {
    fn default() -> Self {
        Self {
            allow_equal_authority_succession: true,
            min_succession_gap_secs: 1,
        }
    }
}

/// Why a [`Claim`] transitioned out of [`ClaimStatus::Active`] (or lost an open conflict).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum TransitionReason {
    /// Replaced by a newer or higher-authority claim.
    Superseded,
    /// Explicitly retracted by caller or operator.
    Retracted,
    /// Put into an unresolved contradiction alongside a rival claim.
    Contested,
    /// Valid-time interval elapsed during an expiration sweep.
    Expired,
    /// Eliminated as a losing contender during conflict resolution or higher-authority override.
    ConflictLost,
}

impl fmt::Display for TransitionReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Self::Superseded => "superseded",
            Self::Retracted => "retracted",
            Self::Contested => "contested",
            Self::Expired => "expired",
            Self::ConflictLost => "conflict_lost",
        };
        f.write_str(s)
    }
}

/// Error returned when parsing a [`TransitionReason`] from text.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[error("invalid transition reason '{0}'")]
pub struct TransitionReasonParseError(pub String);

impl FromStr for TransitionReason {
    type Err = TransitionReasonParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "superseded" => Ok(Self::Superseded),
            "retracted" => Ok(Self::Retracted),
            "contested" => Ok(Self::Contested),
            "expired" => Ok(Self::Expired),
            "conflict_lost" => Ok(Self::ConflictLost),
            other => Err(TransitionReasonParseError(other.to_owned())),
        }
    }
}

/// Recorded state transition emitted by a revision operation and consumed by the TMS cascade.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClaimTransition {
    /// Claim whose status changed.
    pub claim_id: ClaimId,
    /// Previous status before this revision step.
    pub from_status: ClaimStatus,
    /// New status after this revision step.
    pub to_status: ClaimStatus,
    /// Semantic cause of the transition.
    pub reason: TransitionReason,
    /// Transaction timestamp when the transition occurred.
    pub at: Timestamp,
    /// Replacement claim ID if superseded or overridden, or `None` for retraction/expiry/contestation.
    pub superseded_by: Option<ClaimId>,
}

/// High-level result summarizing what an assertion, retraction, expiration, or
/// conflict resolution changed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RevisionOutcome {
    /// Incoming claim expanded the belief set without displacing existing claims.
    Expanded {
        /// Newly added claim ID.
        claim_id: ClaimId,
    },
    /// Incoming claim corroborated an already-active claim with the same value.
    Reinforced {
        /// Existing claim ID whose confidence and provenance were updated.
        claim_id: ClaimId,
        /// Incoming claim ID whose evidence was merged into `claim_id`.
        incoming_claim_id: ClaimId,
    },
    /// Incoming claim superseded one or more overlapping claims (and any open conflicts on them).
    Superseded {
        /// Newly accepted replacement claim ID.
        new_claim_id: ClaimId,
        /// Prior claim IDs transitioned to [`ClaimStatus::Superseded`].
        superseded_claim_ids: Vec<ClaimId>,
        /// Any open conflicts closed automatically by this supersession.
        resolved_conflict_ids: Vec<ConflictId>,
    },
    /// Concurrent contradictory claim caused or joined an open conflict.
    Contested {
        /// Incoming rival claim ID.
        incoming_claim_id: ClaimId,
        /// Conflict record holding all contenders.
        conflict_id: ConflictId,
        /// All claims participating in the conflict.
        contested_claim_ids: Vec<ClaimId>,
    },
    /// Incoming claim had strictly lower epistemic entrenchment than an active incumbent.
    RejectedByEntrenchment {
        /// Rejected incoming claim ID (preserved in audit history as `Superseded`).
        incoming_claim_id: ClaimId,
        /// Higher-entrenchment active claim that remained untouched.
        incumbent_claim_id: ClaimId,
    },
    /// An active or contested claim was explicitly retracted.
    Retracted {
        /// Retracted claim ID.
        claim_id: ClaimId,
    },
    /// One or more active claims passed their `valid_until` boundary.
    Expired {
        /// Expired claim IDs.
        expired_claim_ids: Vec<ClaimId>,
    },
    /// An open conflict was adjudicated in favor of one winning claim.
    ConflictResolved {
        /// Resolved conflict ID.
        conflict_id: ConflictId,
        /// Surviving claim restored to [`ClaimStatus::Active`].
        winning_claim_id: ClaimId,
        /// Losing contenders marked [`ClaimStatus::Superseded`].
        superseded_claim_ids: Vec<ClaimId>,
    },
    /// The claim was kept for audit as [`ClaimStatus::Held`] and changed no belief.
    Held {
        /// Held claim ID.
        claim_id: ClaimId,
    },
}

/// What a [`TrustTable`] lets one kind of source do.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "admission", content = "authority")]
pub enum Admission {
    /// The source may set values, entrenched at this [`Authority`].
    Set(Authority),
    /// The source's claims are recorded as [`ClaimStatus::Held`] and never set a value.
    Hold,
}

/// Which kinds of source may set a value, and how entrenched it is.
///
/// Following LEDGER's write rules (Islam et al. 2026): users, tools and code
/// outrank documents, and an assistant's own statements are **held**: kept with
/// their provenance, never promoted into the belief state on their own. A trusted
/// source restating the same value is what makes it a belief. Unknown kinds fall
/// back to `fallback` ([`Admission::Hold`] in [`TrustTable::standard`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrustTable {
    rules: BTreeMap<String, Admission>,
    fallback: Admission,
}

impl Default for TrustTable {
    fn default() -> Self {
        Self::standard()
    }
}

impl TrustTable {
    /// `system` → Authoritative, `tool` → Observed, `user` → Reported,
    /// `document` → Inferred, `assistant` → Hold, anything else → Hold.
    pub fn standard() -> Self {
        Self::empty(Admission::Hold)
            .with_rule("system", Admission::Set(Authority::Authoritative))
            .with_rule("tool", Admission::Set(Authority::Observed))
            .with_rule("user", Admission::Set(Authority::Reported))
            .with_rule("document", Admission::Set(Authority::Inferred))
            .with_rule("assistant", Admission::Hold)
    }

    /// A table with no rules, answering `fallback` for every kind.
    pub fn empty(fallback: Admission) -> Self {
        Self {
            rules: BTreeMap::new(),
            fallback,
        }
    }

    /// Sets (or replaces) the rule for `kind` (trimmed, lowercased).
    #[must_use]
    pub fn with_rule(mut self, kind: impl AsRef<str>, admission: Admission) -> Self {
        self.rules
            .insert(kind.as_ref().trim().to_ascii_lowercase(), admission);
        self
    }

    /// What a source of `kind` may do.
    pub fn admission(&self, kind: &str) -> Admission {
        self.rules
            .get(&kind.trim().to_ascii_lowercase())
            .copied()
            .unwrap_or(self.fallback)
    }

    /// Applies the rule for `kind` to `claim`: sets its authority, or marks it
    /// [`ClaimStatus::Held`].
    pub fn admit(&self, kind: &str, mut claim: Claim) -> Claim {
        match self.admission(kind) {
            Admission::Set(authority) => claim.authority = authority,
            Admission::Hold => claim.status = ClaimStatus::Held,
        }
        claim
    }
}

/// Pure, side-effect-free output produced by every revision planning function.
///
/// Separating pure plan computation from storage persistence makes revision
/// rules deterministic, trivially testable, and identical across storage backends.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RevisionPlan {
    /// Semantic outcome summary.
    pub outcome: RevisionOutcome,
    /// Optional brand-new claim to insert.
    pub new_claim: Option<Claim>,
    /// Existing claims whose status, confidence, provenance, or validity interval changed.
    pub updated_claims: Vec<Claim>,
    /// Conflict records opened, updated, or resolved by this operation.
    pub updated_conflicts: Vec<ConflictRecord>,
    /// Claim transitions that feed the Doyle TMS cascade.
    pub transitions: Vec<ClaimTransition>,
}

/// Combines two independent confidence values in `[0.0, 1.0]` using Noisy-OR
/// (`1 - (1 - c1) * (1 - c2)`).
///
/// Non-finite inputs are clamped conservatively to `0.0` before combination.
///
/// # Caveat
///
/// Noisy-OR assumes the two sources are conditionally independent. Repeatedly
/// reinforcing from echoed downstream copies of the same origin artificially
/// inflates confidence toward `1.0`.
pub fn combine_confidence(c1: f64, c2: f64) -> f64 {
    let a = clamp_confidence(c1);
    let b = clamp_confidence(c2);
    (1.0 - (1.0 - a) * (1.0 - b)).clamp(0.0, 1.0)
}

fn clamp_confidence(c: f64) -> f64 {
    if c.is_finite() {
        c.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Computes a pure [`RevisionPlan`] for asserting `incoming` against the existing
/// claims and open conflicts on its [`SlotKey`](crate::slot::SlotKey).
pub fn plan_revision(
    incoming: &Claim,
    slot_claims: &[Claim],
    open_slot_conflicts: &[ConflictRecord],
    policy: &RevisionPolicy,
) -> RevisionPlan {
    let mut normalized = incoming.clone();
    normalized.confidence = clamp_confidence(normalized.confidence);

    if normalized.status == ClaimStatus::Held {
        return RevisionPlan {
            outcome: RevisionOutcome::Held {
                claim_id: normalized.id.clone(),
            },
            new_claim: Some(normalized),
            updated_claims: Vec::new(),
            updated_conflicts: Vec::new(),
            transitions: Vec::new(),
        };
    }

    let overlapping: Vec<&Claim> = slot_claims
        .iter()
        .filter(|c| {
            matches!(c.status, ClaimStatus::Active | ClaimStatus::Contested)
                && valid_intervals_overlap(
                    c.valid_from,
                    c.valid_until,
                    normalized.valid_from,
                    normalized.valid_until,
                )
        })
        .collect();

    if overlapping.is_empty() {
        return RevisionPlan {
            outcome: RevisionOutcome::Expanded {
                claim_id: normalized.id.clone(),
            },
            new_claim: Some(normalized),
            updated_claims: Vec::new(),
            updated_conflicts: Vec::new(),
            transitions: Vec::new(),
        };
    }

    match normalized.slot.cardinality {
        Cardinality::SetValued => plan_set_valued(&normalized, &overlapping),
        Cardinality::Functional => plan_functional(
            &normalized,
            slot_claims,
            &overlapping,
            open_slot_conflicts,
            policy,
        ),
    }
}

fn plan_set_valued(incoming: &Claim, overlapping: &[&Claim]) -> RevisionPlan {
    if let Some(match_claim) = overlapping
        .iter()
        .find(|c| c.status == ClaimStatus::Active && c.value == incoming.value)
    {
        return reinforce_claim(match_claim, incoming);
    }

    RevisionPlan {
        outcome: RevisionOutcome::Expanded {
            claim_id: incoming.id.clone(),
        },
        new_claim: Some(incoming.clone()),
        updated_claims: Vec::new(),
        updated_conflicts: Vec::new(),
        transitions: Vec::new(),
    }
}

fn plan_functional(
    incoming: &Claim,
    slot_claims: &[Claim],
    overlapping: &[&Claim],
    open_slot_conflicts: &[ConflictRecord],
    policy: &RevisionPolicy,
) -> RevisionPlan {
    // 1. Corroboration / reinforcement when an uncontested active claim already agrees.
    if open_slot_conflicts.is_empty()
        && let Some(active_same) = overlapping
            .iter()
            .find(|c| c.status == ClaimStatus::Active && c.value == incoming.value)
    {
        return reinforce_claim(active_same, incoming);
    }

    let max_existing_authority = overlapping
        .iter()
        .map(|c| c.authority)
        .max()
        .expect("overlapping is non-empty");

    // 2. Strictly stronger authority supersedes all overlapping active/contested claims.
    if incoming.authority > max_existing_authority {
        return supersede_overlapping(incoming, overlapping, open_slot_conflicts);
    }

    // 3. Strictly weaker authority than any overlapping active incumbent is rejected
    //    under non-prioritized belief revision, while preserving an audit record.
    if let Some(incumbent) = overlapping
        .iter()
        .filter(|c| c.status == ClaimStatus::Active && incoming.authority < c.authority)
        .max_by_key(|c| (c.authority, &c.id))
    {
        let mut rejected = incoming.clone();
        rejected.status = ClaimStatus::Superseded;
        rejected.superseded_at = Some(incoming.recorded_at);
        rejected.superseded_by = Some(incumbent.id.clone());
        rejected.valid_until = Some(incoming.valid_from);

        return RevisionPlan {
            outcome: RevisionOutcome::RejectedByEntrenchment {
                incoming_claim_id: incoming.id.clone(),
                incumbent_claim_id: incumbent.id.clone(),
            },
            new_claim: Some(rejected),
            updated_claims: Vec::new(),
            updated_conflicts: Vec::new(),
            transitions: Vec::new(),
        };
    }

    // 4. Equal authority with no open conflict and clear forward valid-time succession.
    let can_succeed_by_time = open_slot_conflicts.is_empty()
        && policy.allow_equal_authority_succession
        && overlapping.iter().all(|c| {
            c.status == ClaimStatus::Active
                && c.authority == incoming.authority
                && c.valid_until.is_none()
                && incoming
                    .valid_from
                    .unix_secs()
                    .saturating_sub(c.valid_from.unix_secs())
                    >= policy.min_succession_gap_secs
        });

    if can_succeed_by_time {
        return supersede_overlapping(incoming, overlapping, open_slot_conflicts);
    }

    // 5. Concurrent contradiction or reinforcing rival in an already-open conflict:
    //    mark contenders Contested and open/update an explicit ConflictRecord.
    open_or_extend_conflict(incoming, slot_claims, overlapping, open_slot_conflicts)
}

fn reinforce_claim(existing: &Claim, incoming: &Claim) -> RevisionPlan {
    let mut updated = existing.clone();
    updated.confidence = combine_confidence(existing.confidence, incoming.confidence);
    if incoming.authority > existing.authority {
        updated.authority = incoming.authority;
    }
    merge_sources(&mut updated.sources, &incoming.sources);

    // Preserve unbounded intervals (`None`); otherwise extend to the later endpoint.
    match (updated.valid_until, incoming.valid_until) {
        (Some(cur_end), Some(inc_end)) if inc_end > cur_end => {
            updated.valid_until = Some(inc_end);
        }
        (Some(_), None) => {
            updated.valid_until = None;
        }
        _ => {}
    }
    match (updated.asserted_valid_until, incoming.asserted_valid_until) {
        (Some(cur_end), Some(inc_end)) if inc_end > cur_end => {
            updated.asserted_valid_until = Some(inc_end);
        }
        (Some(_), None) => {
            updated.asserted_valid_until = None;
        }
        _ => {}
    }

    if let Some(inc_note) = &incoming.note {
        updated.note = Some(match &updated.note {
            Some(prev) if !prev.contains(inc_note) => format!("{prev}; {inc_note}"),
            Some(prev) => prev.clone(),
            None => inc_note.clone(),
        });
    }

    RevisionPlan {
        outcome: RevisionOutcome::Reinforced {
            claim_id: updated.id.clone(),
            incoming_claim_id: incoming.id.clone(),
        },
        new_claim: None,
        updated_claims: vec![updated],
        updated_conflicts: Vec::new(),
        transitions: Vec::new(),
    }
}

fn merge_sources(target: &mut Vec<SourceRef>, extra: &[SourceRef]) {
    for src in extra {
        if !target.contains(src) {
            target.push(src.clone());
        }
    }
}

fn supersede_overlapping(
    incoming: &Claim,
    overlapping: &[&Claim],
    open_slot_conflicts: &[ConflictRecord],
) -> RevisionPlan {
    let mut updated_claims = Vec::with_capacity(overlapping.len());
    let mut transitions = Vec::with_capacity(overlapping.len());
    let mut superseded_ids = Vec::with_capacity(overlapping.len());

    for old in overlapping {
        let mut updated = (*old).clone();
        let prev_status = updated.status;
        updated.status = ClaimStatus::Superseded;
        updated.superseded_at = Some(incoming.recorded_at);
        updated.superseded_by = Some(incoming.id.clone());
        // Historical succession closes valid_until at incoming.valid_from; retroactive
        // correction collapses post-revision valid extent to empty [valid_from, valid_from).
        updated.valid_until = if incoming.valid_from > updated.valid_from {
            Some(incoming.valid_from)
        } else {
            Some(updated.valid_from)
        };

        let reason = if prev_status == ClaimStatus::Contested {
            TransitionReason::ConflictLost
        } else {
            TransitionReason::Superseded
        };

        transitions.push(ClaimTransition {
            claim_id: updated.id.clone(),
            from_status: prev_status,
            to_status: ClaimStatus::Superseded,
            reason,
            at: incoming.recorded_at,
            superseded_by: Some(incoming.id.clone()),
        });
        superseded_ids.push(updated.id.clone());
        updated_claims.push(updated);
    }

    let superseded_set: BTreeSet<ClaimId> = superseded_ids.iter().cloned().collect();
    let mut updated_conflicts = Vec::new();
    let mut resolved_conflict_ids = Vec::new();

    for conflict in open_slot_conflicts {
        if conflict
            .claim_ids
            .iter()
            .any(|id| superseded_set.contains(id))
        {
            let mut resolved = conflict.clone();
            resolved.status = ConflictStatus::Resolved;
            resolved.resolved_at = Some(incoming.recorded_at);
            resolved.winning_claim_id = Some(incoming.id.clone());
            resolved.resolution_note = Some("Superseded by higher-authority claim".to_owned());
            resolved_conflict_ids.push(resolved.id.clone());
            updated_conflicts.push(resolved);
        }
    }

    superseded_ids.sort();
    resolved_conflict_ids.sort();

    RevisionPlan {
        outcome: RevisionOutcome::Superseded {
            new_claim_id: incoming.id.clone(),
            superseded_claim_ids: superseded_ids,
            resolved_conflict_ids,
        },
        new_claim: Some(incoming.clone()),
        updated_claims,
        updated_conflicts,
        transitions,
    }
}

fn open_or_extend_conflict(
    incoming: &Claim,
    slot_claims: &[Claim],
    overlapping: &[&Claim],
    open_slot_conflicts: &[ConflictRecord],
) -> RevisionPlan {
    let mut contested_incoming = incoming.clone();
    contested_incoming.status = ClaimStatus::Contested;

    let mut updated_claims = Vec::new();
    let mut transitions = Vec::new();
    let mut participant_ids: BTreeSet<ClaimId> = BTreeSet::new();
    participant_ids.insert(contested_incoming.id.clone());

    for old in overlapping {
        participant_ids.insert(old.id.clone());
        if old.status == ClaimStatus::Active {
            let mut updated = (*old).clone();
            updated.status = ClaimStatus::Contested;
            updated.superseded_at = Some(incoming.recorded_at);
            transitions.push(ClaimTransition {
                claim_id: updated.id.clone(),
                from_status: ClaimStatus::Active,
                to_status: ClaimStatus::Contested,
                reason: TransitionReason::Contested,
                at: incoming.recorded_at,
                superseded_by: None,
            });
            updated_claims.push(updated);
        }
    }

    // If an open conflict already exists on this slot, merge participants into it.
    let conflict = if let Some(existing) = open_slot_conflicts.first() {
        let mut merged = existing.clone();
        for id in &existing.claim_ids {
            participant_ids.insert(id.clone());
        }
        // Also ensure any existing contested claims on the slot stay linked.
        for c in slot_claims {
            if c.status == ClaimStatus::Contested && participant_ids.contains(&c.id) {
                participant_ids.insert(c.id.clone());
            }
        }
        merged.claim_ids = participant_ids.into_iter().collect();
        merged
    } else {
        let all_ids: Vec<ClaimId> = participant_ids.into_iter().collect();
        let pair = match (all_ids.first(), all_ids.get(1)) {
            (Some(a), Some(b)) => format!("{a}:{b}"),
            (Some(a), None) => a.to_string(),
            _ => incoming.id.to_string(),
        };
        let conflict_id = ConflictId::new(format!(
            "conflict:{}:{}:{pair}",
            incoming.slot.entity, incoming.slot.attribute
        ));
        ConflictRecord {
            id: conflict_id,
            scope: incoming.slot.scope.clone(),
            slot: incoming.slot.clone(),
            claim_ids: all_ids,
            opened_at: incoming.recorded_at,
            status: ConflictStatus::Open,
            resolved_at: None,
            winning_claim_id: None,
            resolution_note: None,
        }
    };

    RevisionPlan {
        outcome: RevisionOutcome::Contested {
            incoming_claim_id: contested_incoming.id.clone(),
            conflict_id: conflict.id.clone(),
            contested_claim_ids: conflict.claim_ids.clone(),
        },
        new_claim: Some(contested_incoming),
        updated_claims,
        updated_conflicts: vec![conflict],
        transitions,
    }
}

/// Plans an explicit contraction (retraction) of an `Active` or `Contested` claim.
///
/// Retracting one side of a 2-way open conflict automatically resolves the
/// conflict and restores the surviving claim to [`ClaimStatus::Active`].
///
/// # Errors
///
/// Returns an error string if the target claim is already `Superseded`,
/// `Retracted`, or `Expired`.
pub fn plan_retraction(
    claim: &Claim,
    slot_claims: &[Claim],
    open_slot_conflicts: &[ConflictRecord],
    retracted_at: Timestamp,
    note: Option<String>,
) -> Result<RevisionPlan, String> {
    if !matches!(claim.status, ClaimStatus::Active | ClaimStatus::Contested) {
        return Err(format!(
            "cannot retract claim '{}' because its status is '{}'",
            claim.id, claim.status
        ));
    }

    let prev_status = claim.status;
    let mut retracted = claim.clone();
    retracted.status = ClaimStatus::Retracted;
    retracted.superseded_at = Some(retracted_at);
    retracted.superseded_by = None;
    retracted.valid_until = Some(retracted.valid_from);
    if let Some(n) = note {
        retracted.note = Some(n);
    }

    let mut updated_claims = vec![retracted];
    let mut updated_conflicts = Vec::new();
    let transitions = vec![ClaimTransition {
        claim_id: claim.id.clone(),
        from_status: prev_status,
        to_status: ClaimStatus::Retracted,
        reason: TransitionReason::Retracted,
        at: retracted_at,
        superseded_by: None,
    }];

    for conflict in open_slot_conflicts {
        if conflict.claim_ids.contains(&claim.id) {
            let mut updated_conflict = conflict.clone();
            let remaining: Vec<ClaimId> = conflict
                .claim_ids
                .iter()
                .filter(|id| *id != &claim.id)
                .filter(|id| {
                    slot_claims
                        .iter()
                        .find(|c| &c.id == *id)
                        .is_some_and(|c| c.status == ClaimStatus::Contested)
                })
                .cloned()
                .collect();

            if remaining.len() == 1 {
                let survivor_id = remaining[0].clone();
                if let Some(survivor) = slot_claims.iter().find(|c| c.id == survivor_id) {
                    let mut restored = survivor.clone();
                    restored.status = ClaimStatus::Active;
                    restored.superseded_at = None;
                    updated_claims.push(restored);
                }
                updated_conflict.status = ConflictStatus::Resolved;
                updated_conflict.resolved_at = Some(retracted_at);
                updated_conflict.winning_claim_id = Some(survivor_id);
                updated_conflict.resolution_note =
                    Some(format!("Resolved after retraction of '{}'", claim.id));
            } else if remaining.is_empty() {
                updated_conflict.status = ConflictStatus::Resolved;
                updated_conflict.resolved_at = Some(retracted_at);
                updated_conflict.winning_claim_id = None;
                updated_conflict.resolution_note =
                    Some("All contending claims were retracted".to_owned());
            } else {
                updated_conflict.claim_ids = remaining;
            }
            updated_conflicts.push(updated_conflict);
        }
    }

    Ok(RevisionPlan {
        outcome: RevisionOutcome::Retracted {
            claim_id: claim.id.clone(),
        },
        new_claim: None,
        updated_claims,
        updated_conflicts,
        transitions,
    })
}

/// Scans `claims` for active beliefs whose `valid_until <= as_of` and plans
/// [`ClaimStatus::Expired`] transitions while keeping `valid_until` intact for
/// historical valid-time replay.
pub fn plan_expirations(claims: &[Claim], as_of: Timestamp) -> RevisionPlan {
    let mut updated_claims = Vec::new();
    let mut transitions = Vec::new();
    let mut expired_claim_ids = Vec::new();

    for claim in claims {
        if claim.status == ClaimStatus::Active && claim.valid_until.is_some_and(|end| as_of >= end)
        {
            let mut expired = claim.clone();
            expired.status = ClaimStatus::Expired;
            expired.superseded_at = Some(as_of);

            transitions.push(ClaimTransition {
                claim_id: expired.id.clone(),
                from_status: ClaimStatus::Active,
                to_status: ClaimStatus::Expired,
                reason: TransitionReason::Expired,
                at: as_of,
                superseded_by: None,
            });
            expired_claim_ids.push(expired.id.clone());
            updated_claims.push(expired);
        }
    }

    expired_claim_ids.sort();

    RevisionPlan {
        outcome: RevisionOutcome::Expired { expired_claim_ids },
        new_claim: None,
        updated_claims,
        updated_conflicts: Vec::new(),
        transitions,
    }
}

/// Adjudicates an open [`ConflictRecord`] in favor of `winning_claim_id`,
/// restoring the winner to [`ClaimStatus::Active`] and superseding losing
/// contenders.
///
/// # Errors
///
/// Returns an error string if the conflict is not `Open`, if `winning_claim_id`
/// does not belong to `conflict.claim_ids`, or if the winner claim is missing.
pub fn plan_conflict_resolution(
    conflict: &ConflictRecord,
    slot_claims: &[Claim],
    winning_claim_id: &ClaimId,
    resolved_at: Timestamp,
    note: Option<String>,
) -> Result<RevisionPlan, String> {
    if conflict.status != ConflictStatus::Open {
        return Err(format!("conflict '{}' is already resolved", conflict.id));
    }
    if !conflict.claim_ids.contains(winning_claim_id) {
        return Err(format!(
            "claim '{}' is not a contender in conflict '{}'",
            winning_claim_id, conflict.id
        ));
    }

    let winner_src = slot_claims
        .iter()
        .find(|c| &c.id == winning_claim_id)
        .ok_or_else(|| format!("winning claim '{winning_claim_id}' not found"))?;

    let mut winner = winner_src.clone();
    winner.status = ClaimStatus::Active;
    winner.superseded_at = None;
    winner.superseded_by = None;

    let mut updated_claims = vec![winner.clone()];
    let mut transitions = Vec::new();
    let mut superseded_claim_ids = Vec::new();

    for contender_id in &conflict.claim_ids {
        if contender_id == winning_claim_id {
            continue;
        }
        if let Some(loser_src) = slot_claims.iter().find(|c| &c.id == contender_id)
            && matches!(
                loser_src.status,
                ClaimStatus::Active | ClaimStatus::Contested
            )
        {
            let prev_status = loser_src.status;
            let mut loser = loser_src.clone();
            loser.status = ClaimStatus::Superseded;
            loser.superseded_at = Some(resolved_at);
            loser.superseded_by = Some(winning_claim_id.clone());
            loser.valid_until = if winner.valid_from > loser.valid_from {
                Some(winner.valid_from)
            } else {
                Some(loser.valid_from)
            };

            transitions.push(ClaimTransition {
                claim_id: loser.id.clone(),
                from_status: prev_status,
                to_status: ClaimStatus::Superseded,
                reason: TransitionReason::ConflictLost,
                at: resolved_at,
                superseded_by: Some(winning_claim_id.clone()),
            });
            superseded_claim_ids.push(loser.id.clone());
            updated_claims.push(loser);
        }
    }

    superseded_claim_ids.sort();

    let mut resolved_conflict = conflict.clone();
    resolved_conflict.status = ConflictStatus::Resolved;
    resolved_conflict.resolved_at = Some(resolved_at);
    resolved_conflict.winning_claim_id = Some(winning_claim_id.clone());
    resolved_conflict.resolution_note = note;

    Ok(RevisionPlan {
        outcome: RevisionOutcome::ConflictResolved {
            conflict_id: resolved_conflict.id.clone(),
            winning_claim_id: winning_claim_id.clone(),
            superseded_claim_ids,
        },
        new_claim: None,
        updated_claims,
        updated_conflicts: vec![resolved_conflict],
        transitions,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::claim::Authority;
    use crate::slot::{ScopeId, SlotKey};

    #[test]
    fn noisy_or_is_bounded_and_commutative() {
        let c1 = combine_confidence(0.6, 0.7);
        let c2 = combine_confidence(0.7, 0.6);
        assert!((c1 - 0.88).abs() < 1e-12);
        assert!((c1 - c2).abs() < 1e-12);
        assert!((combine_confidence(f64::NAN, 0.5) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn retroactive_higher_authority_collapses_loser_valid_extent() {
        let scope = ScopeId::new("ci");
        let slot = SlotKey::functional(scope, "service:api", "owner");
        let t0 = Timestamp::from_ymd(2026, 12, 1);

        let old = Claim::new(
            "c1",
            slot.clone(),
            "team-alpha",
            t0,
            t0,
            Authority::Reported,
        );
        let correction = Claim::new(
            "c2",
            slot,
            "team-beta",
            t0,
            t0.plus_hours(2),
            Authority::Authoritative,
        );

        let plan = plan_revision(&correction, &[old], &[], &RevisionPolicy::default());
        assert!(matches!(plan.outcome, RevisionOutcome::Superseded { .. }));
        assert_eq!(plan.updated_claims[0].valid_until, Some(t0));
        assert_eq!(plan.updated_claims[0].asserted_valid_until, None);
    }
}
