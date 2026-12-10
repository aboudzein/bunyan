//! Bi-temporal point-in-time queries over claims, conflicts, and dependencies.
//!
//! # Three Temporal Lenses (Snodgrass 1995 / 1999)
//!
//! Storing both **valid time** (`[valid_from, valid_until)`) and **transaction
//! time** (`[recorded_at, superseded_at)`) lets callers ask three genuinely
//! different questions:
//!
//! 1. [`active_beliefs`] — *What do we currently believe holds at `now`?*
//!    Only [`ClaimStatus::Active`] claims covering `now`.
//! 2. [`as_of_valid_time`] — *Knowing everything we know now, what held in the
//!    world at `valid_at`?* Includes superseded and expired claims over the
//!    historical valid interval they actually covered, while excluding retracted
//!    or currently contested claims.
//! 3. [`as_of_bitemporal`] — *What did this system believe at transaction time
//!    `recorded_at` about world time `valid_at`?* Replays the exact epistemic
//!    snapshot before later discoveries, retroactive corrections, or retractions
//!    arrived.
//!
//! ## Two-Rectangle Replay Rule
//!
//! For any claim whose `recorded_at <= t_x`:
//!
//! - If `superseded_at` is `None` or `t_x < superseded_at`, the system at `t_x`
//!   had not yet revised the claim, so its valid interval was still
//!   `[valid_from, asserted_valid_until)`.
//! - Once `t_x >= superseded_at`, the revision had occurred: retracted claims
//!   leave acceptance, while superseded/expired claims keep their closed
//!   post-revision interval `[valid_from, valid_until)` (empty if retroactively
//!   corrected with `valid_until == valid_from`).

use crate::claim::{Claim, ClaimId, ClaimStatus, ConflictRecord, Dependency, interval_contains};
use crate::slot::Timestamp;
use crate::tms::{StaleDependent, find_stale_dependents};

/// Returns all currently [`ClaimStatus::Active`] claims whose valid interval covers `now`.
pub fn active_beliefs(claims: &[Claim], now: Timestamp) -> Vec<Claim> {
    let mut out: Vec<Claim> = claims
        .iter()
        .filter(|c| c.status == ClaimStatus::Active && c.is_valid_at(now))
        .cloned()
        .collect();
    sort_claims_deterministically(&mut out);
    out
}

/// Answers *"given our latest knowledge, what held in the world at `valid_at`?"*
///
/// Includes [`ClaimStatus::Active`], [`ClaimStatus::Superseded`], and
/// [`ClaimStatus::Expired`] claims whose valid interval `[valid_from, valid_until)`
/// contains `valid_at`. Excludes [`ClaimStatus::Retracted`] (never valid once
/// withdrawn) and currently [`ClaimStatus::Contested`] claims (inspect those via
/// [`open_conflicts`]).
pub fn as_of_valid_time(
    claims: &[Claim],
    conflicts: &[ConflictRecord],
    valid_at: Timestamp,
) -> Vec<Claim> {
    let open_contested_ids: Vec<&ClaimId> = conflicts
        .iter()
        .filter(|conf| conf.status == crate::claim::ConflictStatus::Open)
        .flat_map(|conf| conf.claim_ids.iter())
        .collect();

    let mut out: Vec<Claim> = claims
        .iter()
        .filter(|c| {
            matches!(
                c.status,
                ClaimStatus::Active | ClaimStatus::Superseded | ClaimStatus::Expired
            ) && !open_contested_ids.contains(&&c.id)
                && c.is_valid_at(valid_at)
        })
        .cloned()
        .collect();
    sort_claims_deterministically(&mut out);
    out
}

/// Answers *"what did the system believe at transaction time `recorded_at` about
/// world time `valid_at`?"*
///
/// Implements the exact Snodgrass bi-temporal 2-rectangle predicate without row
/// duplication by inspecting `asserted_valid_until` prior to `superseded_at` and
/// `valid_until` from `superseded_at` onward.
pub fn as_of_bitemporal(
    claims: &[Claim],
    conflicts: &[ConflictRecord],
    valid_at: Timestamp,
    recorded_at: Timestamp,
) -> Vec<Claim> {
    let mut out: Vec<Claim> = claims
        .iter()
        .filter(|c| claim_believed_bitemporal(c, conflicts, valid_at, recorded_at))
        .cloned()
        .collect();
    sort_claims_deterministically(&mut out);
    out
}

fn claim_believed_bitemporal(
    claim: &Claim,
    conflicts: &[ConflictRecord],
    valid_at: Timestamp,
    recorded_at: Timestamp,
) -> bool {
    if claim.recorded_at > recorded_at || claim.status == ClaimStatus::Held {
        return false;
    }

    // If the claim sat inside an open conflict at `recorded_at`, it was contested
    // rather than an accepted belief at that moment.
    let was_in_open_conflict_at_tx = conflicts.iter().any(|conf| {
        conf.claim_ids.contains(&claim.id)
            && conf.opened_at <= recorded_at
            && conf.resolved_at.is_none_or(|res| recorded_at < res)
    });
    if was_in_open_conflict_at_tx {
        return false;
    }

    let was_revised_by_tx = claim.superseded_at.is_some_and(|s| s <= recorded_at);
    if was_revised_by_tx {
        if claim.status == ClaimStatus::Retracted {
            return false;
        }
        return interval_contains(claim.valid_from, claim.valid_until, valid_at);
    }

    interval_contains(claim.valid_from, claim.asserted_valid_until, valid_at)
}

/// Returns all unresolved [`ConflictRecord`]s sorted deterministically by
/// `(opened_at, id)`.
pub fn open_conflicts(conflicts: &[ConflictRecord]) -> Vec<ConflictRecord> {
    let mut out: Vec<ConflictRecord> = conflicts
        .iter()
        .filter(|c| c.status == crate::claim::ConflictStatus::Open)
        .cloned()
        .collect();
    out.sort_by(|a, b| a.opened_at.cmp(&b.opened_at).then_with(|| a.id.cmp(&b.id)));
    out
}

/// Returns all dependents currently justified by non-active claims (directly or
/// transitively).
pub fn stale_dependents(claims: &[Claim], dependencies: &[Dependency]) -> Vec<StaleDependent> {
    find_stale_dependents(claims, dependencies)
}

fn sort_claims_deterministically(claims: &mut [Claim]) {
    claims.sort_by(|a, b| {
        a.slot
            .entity
            .cmp(&b.slot.entity)
            .then_with(|| a.slot.attribute.cmp(&b.slot.attribute))
            .then_with(|| a.valid_from.cmp(&b.valid_from))
            .then_with(|| a.id.cmp(&b.id))
    });
}
