//! Pure Doyle Truth Maintenance System (TMS, 1979) justification graph and
//! transactional-outbox-ready invalidation cascade.
//!
//! # Why Belief Revision Without Dependency Tracking Leaks Silent Bugs
//!
//! Updating `"latest_release"` from `v0.9.0` to `v0.10.0` in a fact store only
//! fixes *half* the problem. Any downstream plan step, cached report, or pending
//! upload that was justified by `latest_release = v0.9.0` now stands on a false
//! premise. Without explicit **justification links**, those artifacts silently
//! stay live while their world has moved underneath them.
//!
//! Following Jon Doyle's **Truth Maintenance System (JTMS, 1979)**, each
//! downstream artifact registers a [`Dependency`] naming the [`ClaimId`]s (and
//! optionally upstream [`DependentId`]s) that justify it. Whenever a revision
//! moves a claim out of [`ClaimStatus::Active`] (via supersession, retraction,
//! contestation, expiry, or conflict loss), [`cascade_invalidations`] performs a
//! **cycle-safe breadth-first propagation** and returns deterministic,
//! idempotent [`InvalidationEvent`] records ready to commit in the same ACID
//! transaction as a domain Outbox table.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use serde::{Deserialize, Serialize};

use crate::claim::{Claim, ClaimId, ClaimStatus, Dependency, DependentId};
use crate::revise::{ClaimTransition, TransitionReason};
use crate::slot::{ScopeId, Timestamp};

/// Outbox-ready domain event emitted when a justification claim (or upstream
/// dependent) loses [`ClaimStatus::Active`].
///
/// Every event carries a deterministic [`event_id`](Self::event_id) so storage
/// backends and downstream relays can deduplicate retries cleanly (`INSERT OR IGNORE`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InvalidationEvent {
    /// Deterministic idempotency key derived from `(scope, dependent, claim, reason, at, superseded_by)`.
    pub event_id: String,
    /// Multi-tenant scope owning both the claim and dependent.
    pub scope: ScopeId,
    /// Invalidated downstream dependent identifier.
    pub dependent_id: DependentId,
    /// Category of the invalidated dependent (for example, `"artifact"`, `"task"`).
    pub dependent_kind: String,
    /// Human-readable description of the dependent.
    pub dependent_label: String,
    /// Root claim ID whose transition triggered this cascade.
    pub invalidated_claim_id: ClaimId,
    /// Why the root claim left `Active` status.
    pub reason: TransitionReason,
    /// Replacement claim ID if one superseded the root claim, or `None`.
    pub superseded_by: Option<ClaimId>,
    /// Transaction timestamp when the invalidation occurred.
    pub occurred_at: Timestamp,
    /// Minimum hop distance from the invalidated claim (`0` = direct dependency).
    pub propagation_depth: usize,
    /// Immediate upstream dependent if `propagation_depth > 0`, else `None`.
    pub via_dependent: Option<DependentId>,
}

/// Explains why a [`StaleDependent`] is currently invalid according to live claim statuses.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StaleReason {
    /// Non-active root claim causing staleness.
    pub claim_id: ClaimId,
    /// Current lifecycle status of `claim_id`.
    pub claim_status: ClaimStatus,
    /// Replacement claim ID if `claim_id` was superseded.
    pub superseded_by: Option<ClaimId>,
    /// Minimum hop distance from `claim_id` (`0` = direct dependency).
    pub propagation_depth: usize,
    /// Immediate upstream dependent if reached transitively.
    pub via_dependent: Option<DependentId>,
}

/// A downstream dependent that currently relies on one or more non-active claims
/// (directly or via another dependent).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StaleDependent {
    /// Dependent identifier.
    pub dependent_id: DependentId,
    /// Application category of the dependent.
    pub kind: String,
    /// Human-readable label.
    pub label: String,
    /// All root non-active claims making this dependent stale, sorted deterministically.
    pub reasons: Vec<StaleReason>,
}

/// Builds a stable, deterministic idempotency key for an [`InvalidationEvent`].
pub fn deterministic_event_id(
    scope: &ScopeId,
    dependent_id: &DependentId,
    invalidated_claim_id: &ClaimId,
    reason: TransitionReason,
    occurred_at: Timestamp,
    superseded_by: Option<&ClaimId>,
) -> String {
    let rep = superseded_by.map_or("none", ClaimId::as_str);
    format!(
        "inv:{}:{}:{}:{}:{}:{}",
        scope.as_str(),
        dependent_id.as_str(),
        invalidated_claim_id.as_str(),
        reason,
        occurred_at.unix_secs(),
        rep
    )
}

/// Propagates `transitions` across `dependencies`, returning deterministic,
/// deduplicated [`InvalidationEvent`]s even in the presence of dependency cycles.
///
/// Only transitions whose `from_status == ClaimStatus::Active` or whose `reason`
/// resolves a contested claim away (`ConflictLost` / `Retracted`) emit invalidations.
///
/// Without claim statuses at hand, every claim not leaving `Active` in `transitions`
/// counts as active when weighing a dependent's other support sets; use
/// [`cascade_invalidations_with`] to pass the store's real statuses.
pub fn cascade_invalidations(
    transitions: &[ClaimTransition],
    dependencies: &[Dependency],
) -> Vec<InvalidationEvent> {
    let left: BTreeSet<&ClaimId> = transitions
        .iter()
        .filter(|tr| tr.to_status != ClaimStatus::Active)
        .map(|tr| &tr.claim_id)
        .collect();
    cascade_invalidations_with(transitions, dependencies, |id| !left.contains(id))
}

/// [`cascade_invalidations`] with the claims' statuses after `transitions` applied:
/// `is_active` answers whether a claim is [`ClaimStatus::Active`] now. A dependent one
/// of whose [support sets](Dependency::support_sets) is still wholly active is not
/// invalidated (and nothing downstream of it is either).
pub fn cascade_invalidations_with(
    transitions: &[ClaimTransition],
    dependencies: &[Dependency],
    is_active: impl Fn(&ClaimId) -> bool,
) -> Vec<InvalidationEvent> {
    let (by_claim, by_upstream) = index_dependencies(dependencies);
    let mut seen_event_ids: BTreeSet<String> = BTreeSet::new();
    let mut events = Vec::new();

    for tr in transitions {
        if tr.to_status == ClaimStatus::Active {
            continue;
        }
        // Only invalidate when a claim leaves Active OR loses an open conflict / gets retracted.
        let triggers_cascade = tr.from_status == ClaimStatus::Active
            || matches!(
                tr.reason,
                TransitionReason::ConflictLost | TransitionReason::Retracted
            );
        if !triggers_cascade {
            continue;
        }

        let mut visited: BTreeSet<DependentId> = BTreeSet::new();
        let mut queue: VecDeque<(&Dependency, usize, Option<DependentId>)> = VecDeque::new();

        if let Some(direct_deps) = by_claim.get(&tr.claim_id) {
            for dep in direct_deps {
                if dep.has_surviving_support(&is_active) {
                    continue;
                }
                if visited.insert(dep.dependent_id.clone()) {
                    queue.push_back((dep, 0, None));
                }
            }
        }

        while let Some((dep, depth, via)) = queue.pop_front() {
            let event_id = deterministic_event_id(
                &dep.scope,
                &dep.dependent_id,
                &tr.claim_id,
                tr.reason,
                tr.at,
                tr.superseded_by.as_ref(),
            );
            if seen_event_ids.insert(event_id.clone()) {
                events.push(InvalidationEvent {
                    event_id,
                    scope: dep.scope.clone(),
                    dependent_id: dep.dependent_id.clone(),
                    dependent_kind: dep.kind.clone(),
                    dependent_label: dep.label.clone(),
                    invalidated_claim_id: tr.claim_id.clone(),
                    reason: tr.reason,
                    superseded_by: tr.superseded_by.clone(),
                    occurred_at: tr.at,
                    propagation_depth: depth,
                    via_dependent: via,
                });
            }

            if let Some(downstream) = by_upstream.get(&dep.dependent_id) {
                for next in downstream {
                    if visited.insert(next.dependent_id.clone()) {
                        queue.push_back((next, depth + 1, Some(dep.dependent_id.clone())));
                    }
                }
            }
        }
    }

    events.sort_by(|a, b| {
        a.occurred_at
            .cmp(&b.occurred_at)
            .then_with(|| a.propagation_depth.cmp(&b.propagation_depth))
            .then_with(|| a.dependent_id.cmp(&b.dependent_id))
            .then_with(|| a.invalidated_claim_id.cmp(&b.invalidated_claim_id))
            .then_with(|| a.event_id.cmp(&b.event_id))
    });
    events
}

/// Evaluates current claim statuses against all registered [`Dependency`] links
/// inside one scope, returning every dependent none of whose support sets is still
/// wholly active (directly, or through a stale upstream dependent), sorted
/// deterministically.
pub fn find_stale_dependents(claims: &[Claim], dependencies: &[Dependency]) -> Vec<StaleDependent> {
    let claim_map: BTreeMap<&ClaimId, &Claim> = claims.iter().map(|c| (&c.id, c)).collect();
    // A claim this scope does not know is not evidence against a support set.
    let is_active = |id: &ClaimId| {
        claim_map
            .get(id)
            .is_none_or(|c| c.status == ClaimStatus::Active)
    };
    let (by_claim, by_upstream) = index_dependencies(dependencies);
    let mut stale_by_dep: BTreeMap<DependentId, StaleDependent> = BTreeMap::new();

    for claim in claims {
        if claim.status == ClaimStatus::Active {
            continue;
        }
        let mut visited: BTreeSet<DependentId> = BTreeSet::new();
        let mut queue: VecDeque<(&Dependency, usize, Option<DependentId>)> = VecDeque::new();

        if let Some(direct) = by_claim.get(&claim.id) {
            for dep in direct {
                if dep.has_surviving_support(is_active) {
                    continue;
                }
                if visited.insert(dep.dependent_id.clone()) {
                    queue.push_back((dep, 0, None));
                }
            }
        }

        while let Some((dep, depth, via)) = queue.pop_front() {
            let entry = stale_by_dep
                .entry(dep.dependent_id.clone())
                .or_insert_with(|| StaleDependent {
                    dependent_id: dep.dependent_id.clone(),
                    kind: dep.kind.clone(),
                    label: dep.label.clone(),
                    reasons: Vec::new(),
                });
            let c_live = claim_map.get(&claim.id).copied().unwrap_or(claim);
            entry.reasons.push(StaleReason {
                claim_id: c_live.id.clone(),
                claim_status: c_live.status,
                superseded_by: c_live.superseded_by.clone(),
                propagation_depth: depth,
                via_dependent: via,
            });

            if let Some(downstream) = by_upstream.get(&dep.dependent_id) {
                for next in downstream {
                    if visited.insert(next.dependent_id.clone()) {
                        queue.push_back((next, depth + 1, Some(dep.dependent_id.clone())));
                    }
                }
            }
        }
    }

    let mut out: Vec<StaleDependent> = stale_by_dep.into_values().collect();
    for item in &mut out {
        item.reasons.sort_by(|a, b| {
            a.propagation_depth
                .cmp(&b.propagation_depth)
                .then_with(|| a.claim_id.cmp(&b.claim_id))
        });
    }
    out
}

/// Returns `true` if `depends_on_dependents` edges contain any directed cycle.
pub fn has_dependency_cycle(dependencies: &[Dependency]) -> bool {
    let mut adj: BTreeMap<&DependentId, Vec<&DependentId>> = BTreeMap::new();
    for dep in dependencies {
        let entry = adj.entry(&dep.dependent_id).or_default();
        for up in &dep.depends_on_dependents {
            entry.push(up);
        }
    }

    // 0 = unvisited, 1 = visiting (on active stack), 2 = finished
    let mut color: BTreeMap<&DependentId, u8> = BTreeMap::new();
    for node in adj.keys().copied() {
        if color.get(node).copied().unwrap_or(0) == 0 && dfs_cycle(node, &adj, &mut color) {
            return true;
        }
    }
    false
}

fn dfs_cycle<'a>(
    node: &'a DependentId,
    adj: &BTreeMap<&'a DependentId, Vec<&'a DependentId>>,
    color: &mut BTreeMap<&'a DependentId, u8>,
) -> bool {
    color.insert(node, 1);
    if let Some(neighbors) = adj.get(node) {
        for next in neighbors {
            let state = color.get(next).copied().unwrap_or(0);
            if state == 1 || (state == 0 && dfs_cycle(next, adj, color)) {
                return true;
            }
        }
    }
    color.insert(node, 2);
    false
}

type DepIndex<'a> = (
    BTreeMap<ClaimId, Vec<&'a Dependency>>,
    BTreeMap<DependentId, Vec<&'a Dependency>>,
);

fn index_dependencies(dependencies: &[Dependency]) -> DepIndex<'_> {
    let mut by_claim: BTreeMap<ClaimId, Vec<&Dependency>> = BTreeMap::new();
    let mut by_upstream: BTreeMap<DependentId, Vec<&Dependency>> = BTreeMap::new();

    for dep in dependencies {
        for cid in dep.all_claim_ids() {
            by_claim.entry(cid.clone()).or_default().push(dep);
        }
        for up in &dep.depends_on_dependents {
            by_upstream.entry(up.clone()).or_default().push(dep);
        }
    }

    for list in by_claim.values_mut() {
        list.sort_by(|a, b| a.dependent_id.cmp(&b.dependent_id));
        list.dedup_by(|a, b| a.dependent_id == b.dependent_id);
    }
    for list in by_upstream.values_mut() {
        list.sort_by(|a, b| a.dependent_id.cmp(&b.dependent_id));
        list.dedup_by(|a, b| a.dependent_id == b.dependent_id);
    }

    (by_claim, by_upstream)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cyclic_dependencies_terminate_and_emit_each_dependent_once() {
        let scope = ScopeId::new("ci");
        let t0 = Timestamp::from_ymd(2026, 12, 1);

        let dep_a = Dependency::new(
            scope.clone(),
            "dep-a",
            "artifact",
            "Artifact A",
            vec![ClaimId::new("c1")],
            t0,
        )
        .with_upstream_dependents(["dep-b"]);
        let dep_b = Dependency::new(scope, "dep-b", "task", "Task B", vec![], t0)
            .with_upstream_dependents(["dep-a"]);

        let deps = vec![dep_a, dep_b];
        assert!(has_dependency_cycle(&deps));

        let transitions = vec![ClaimTransition {
            claim_id: ClaimId::new("c1"),
            from_status: ClaimStatus::Active,
            to_status: ClaimStatus::Superseded,
            reason: TransitionReason::Superseded,
            at: t0.plus_days(1),
            superseded_by: Some(ClaimId::new("c2")),
        }];

        let events = cascade_invalidations(&transitions, &deps);
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].dependent_id, DependentId::new("dep-a"));
        assert_eq!(events[0].propagation_depth, 0);
        assert_eq!(events[1].dependent_id, DependentId::new("dep-b"));
        assert_eq!(events[1].propagation_depth, 1);
        assert_eq!(events[1].via_dependent, Some(DependentId::new("dep-a")));
    }

    fn superseded(id: &str, at: Timestamp) -> ClaimTransition {
        ClaimTransition {
            claim_id: ClaimId::new(id),
            from_status: ClaimStatus::Active,
            to_status: ClaimStatus::Superseded,
            reason: TransitionReason::Superseded,
            at,
            superseded_by: None,
        }
    }

    #[test]
    fn a_dependent_stays_valid_while_any_support_set_survives() {
        let scope = ScopeId::new("ci");
        let t0 = Timestamp::from_ymd(2026, 12, 1);
        let ask = Dependency::new(
            scope,
            "ask-1",
            "ask",
            "Merge either PR",
            vec![ClaimId::new("pr-1-open")],
            t0,
        )
        .or_supported_by(["pr-2-open"]);
        let deps = vec![ask];

        // Losing the first set alone leaves the second: nothing is invalidated.
        let first = vec![superseded("pr-1-open", t0.plus_days(1))];
        assert_eq!(cascade_invalidations(&first, &deps), Vec::new());

        // Once the second goes too (the first already gone), the dependent falls.
        let second = vec![superseded("pr-2-open", t0.plus_days(2))];
        let events = cascade_invalidations_with(&second, &deps, |_| false);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].invalidated_claim_id, ClaimId::new("pr-2-open"));
    }

    #[test]
    fn stale_dependents_need_every_support_set_broken() {
        let scope = ScopeId::new("ci");
        let slot = crate::slot::SlotKey::functional(scope.clone(), "pr:1", "state");
        let t0 = Timestamp::from_ymd(2026, 12, 1);
        let mut gone = Claim::new(
            "a",
            slot.clone(),
            "open",
            t0,
            t0,
            crate::claim::Authority::Inferred,
        );
        gone.status = ClaimStatus::Superseded;
        let alive = Claim::new("b", slot, "open", t0, t0, crate::claim::Authority::Inferred);
        let dep = Dependency::new(
            scope.clone(),
            "d",
            "ask",
            "Ask",
            vec![ClaimId::new("a")],
            t0,
        )
        .or_supported_by(["b"]);
        assert_eq!(
            find_stale_dependents(&[gone.clone(), alive.clone()], std::slice::from_ref(&dep)),
            Vec::new()
        );

        let mut alive_gone = alive;
        alive_gone.status = ClaimStatus::Retracted;
        let stale = find_stale_dependents(&[gone, alive_gone], &[dep]);
        assert_eq!(stale.len(), 1);
        assert_eq!(stale[0].reasons.len(), 2);
    }
}
