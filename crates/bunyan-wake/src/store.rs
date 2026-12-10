//! Hexagonal persistence boundary ([`WakeStore`]) and deterministic
//! [`InMemoryWakeStore`].
//!
//! `bunyan-wake` keeps salience classification, Value of Computation math,
//! Integrate-and-Fire buckets, calibration, and lease state machines strictly
//! independent of storage. Both the pure `BTreeMap`-backed [`InMemoryWakeStore`]
//! and the optional `sqlite` adapter satisfy identical multi-tenant invariants.

use std::collections::BTreeMap;

use thiserror::Error;

use crate::bucket::PendingBucket;
use crate::calibrate::SourceStats;
use crate::lease::{LeaseId, LeaseStatus, WakeLease, WakeOutcome};
use crate::signal::{ScopeId, Signal, SignalId, SourceKey, TargetId, Timestamp};

/// Errors returned by [`WakeStore`] implementations.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum StoreError {
    /// A signal with `(scope, signal_id)` has already been ingested.
    #[error("duplicate signal '{signal_id}' in scope '{scope}'")]
    DuplicateSignal {
        /// Multi-tenant scope searched.
        scope: ScopeId,
        /// Duplicate signal identifier.
        signal_id: SignalId,
    },

    /// Referenced lease does not exist inside `scope`.
    #[error("lease '{lease_id}' not found in scope '{scope}'")]
    LeaseNotFound {
        /// Multi-tenant scope searched.
        scope: ScopeId,
        /// Missing lease identifier.
        lease_id: LeaseId,
    },

    /// Attempted to claim a lease that is not currently `Pending`.
    #[error("lease '{lease_id}' in scope '{scope}' is {status}, not pending")]
    LeaseNotClaimable {
        /// Multi-tenant scope.
        scope: ScopeId,
        /// Target lease identifier.
        lease_id: LeaseId,
        /// Current lifecycle state preventing claim.
        status: LeaseStatus,
    },

    /// Attempted to commit an outcome for a lease that is not currently `Claimed`.
    #[error("lease '{lease_id}' in scope '{scope}' is {status}, not claimed")]
    LeaseNotClaimed {
        /// Multi-tenant scope.
        scope: ScopeId,
        /// Target lease identifier.
        lease_id: LeaseId,
        /// Current lifecycle state preventing commit.
        status: LeaseStatus,
    },

    /// A worker attempted to commit after its exclusive lease TTL already expired.
    #[error(
        "lease '{lease_id}' in scope '{scope}' expired at {expired_at} before commit at {attempted_at}"
    )]
    LeaseExpired {
        /// Multi-tenant scope.
        scope: ScopeId,
        /// Expired lease identifier.
        lease_id: LeaseId,
        /// Lease TTL expiration timestamp.
        expired_at: Timestamp,
        /// Timestamp when the stale commit was attempted.
        attempted_at: Timestamp,
    },

    /// Attempted to store records across mismatched [`ScopeId`] boundaries.
    #[error("cross-scope reference rejected (expected '{expected}', found '{actual}')")]
    CrossScopeReference {
        /// Owning scope.
        expected: ScopeId,
        /// Conflicting scope.
        actual: ScopeId,
    },

    /// Backend-specific persistence error.
    #[error("storage backend error: {0}")]
    Backend(String),
}

/// Hexagonal storage port for multi-tenant signals, integrate-and-fire buckets,
/// durable wake leases, and online `NO_REPLY` calibration statistics.
pub trait WakeStore {
    /// Allocates and persists the next 1-based monotonic sequence number inside `scope`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] if sequence persistence fails.
    fn next_lease_sequence(&mut self, scope: &ScopeId) -> Result<u64, StoreError>;

    /// Records a newly arrived [`Signal`], rejecting duplicate `(scope, id)` entries.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::DuplicateSignal`] if `(signal.scope, signal.id)` already exists.
    fn record_signal(&mut self, signal: Signal) -> Result<(), StoreError>;

    /// Fetches a single [`Signal`] by `(scope, id)`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] if the backend fails.
    fn get_signal(&self, scope: &ScopeId, id: &SignalId) -> Result<Option<Signal>, StoreError>;

    /// Lists all [`Signal`] records belonging to `scope`, ordered deterministically.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] if the backend fails.
    fn list_signals(&self, scope: &ScopeId) -> Result<Vec<Signal>, StoreError>;

    /// Reads the pending coalescing or deferred [`PendingBucket`] for `(scope, target)`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] if the backend fails.
    fn get_bucket(
        &self,
        scope: &ScopeId,
        target: &TargetId,
    ) -> Result<Option<PendingBucket>, StoreError>;

    /// Inserts or updates the [`PendingBucket`] for `(bucket.scope, bucket.target)`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] if persistence fails.
    fn upsert_bucket(&mut self, bucket: PendingBucket) -> Result<(), StoreError>;

    /// Removes the [`PendingBucket`] for `(scope, target)` if present.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] if persistence fails.
    fn delete_bucket(&mut self, scope: &ScopeId, target: &TargetId) -> Result<(), StoreError>;

    /// Lists all active [`PendingBucket`]s inside `scope`, ordered deterministically.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] if the backend fails.
    fn list_buckets(&self, scope: &ScopeId) -> Result<Vec<PendingBucket>, StoreError>;

    /// Persists a newly minted [`WakeLease`].
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] if persistence fails.
    fn insert_lease(&mut self, lease: WakeLease) -> Result<(), StoreError>;

    /// Fetches a single [`WakeLease`] by `(scope, lease_id)`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] if the backend fails.
    fn get_lease(
        &self,
        scope: &ScopeId,
        lease_id: &LeaseId,
    ) -> Result<Option<WakeLease>, StoreError>;

    /// Lists all [`WakeLease`] records inside `scope`, ordered deterministically.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] if the backend fails.
    fn list_leases(&self, scope: &ScopeId) -> Result<Vec<WakeLease>, StoreError>;

    /// Transitions a `Pending` lease to `Claimed`, incrementing `attempt` and
    /// setting `expires_at = claimed_at + ttl_secs`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::LeaseNotFound`] or [`StoreError::LeaseNotClaimable`]
    /// if the lease is absent or already claimed/completed.
    fn claim_lease(
        &mut self,
        scope: &ScopeId,
        lease_id: &LeaseId,
        claimed_at: Timestamp,
        ttl_secs: i64,
    ) -> Result<WakeLease, StoreError>;

    /// Transitions a `Claimed`, non-expired lease to `Completed` with `outcome`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::LeaseNotFound`], [`StoreError::LeaseNotClaimed`], or
    /// [`StoreError::LeaseExpired`] if the TTL expired before `completed_at`.
    fn complete_lease(
        &mut self,
        scope: &ScopeId,
        lease_id: &LeaseId,
        outcome: WakeOutcome,
        completed_at: Timestamp,
    ) -> Result<WakeLease, StoreError>;

    /// Reverts all `Claimed` leases in `scope` whose `expires_at <= now` back to
    /// `Pending` so another worker can replay them safely using the preserved
    /// `idempotency_key`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] if persistence fails.
    fn reclaim_expired_leases(
        &mut self,
        scope: &ScopeId,
        now: Timestamp,
    ) -> Result<Vec<WakeLease>, StoreError>;

    /// Fetches online calibration [`SourceStats`] for `(scope, source)`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] if the backend fails.
    fn get_source_stats(
        &self,
        scope: &ScopeId,
        source: &SourceKey,
    ) -> Result<Option<SourceStats>, StoreError>;

    /// Inserts or replaces [`SourceStats`] for `(stats.scope, stats.source)`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] if persistence fails.
    fn upsert_source_stats(&mut self, stats: SourceStats) -> Result<(), StoreError>;

    /// Lists all [`SourceStats`] inside `scope`, ordered deterministically.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] if the backend fails.
    fn list_source_stats(&self, scope: &ScopeId) -> Result<Vec<SourceStats>, StoreError>;
}

/// Deterministic, scope-isolated in-memory implementation of [`WakeStore`]
/// backed by ordered [`BTreeMap`] collections.
#[derive(Debug, Default, Clone)]
pub struct InMemoryWakeStore {
    sequences: BTreeMap<ScopeId, u64>,
    signals: BTreeMap<(ScopeId, SignalId), Signal>,
    buckets: BTreeMap<(ScopeId, TargetId), PendingBucket>,
    leases: BTreeMap<(ScopeId, LeaseId), WakeLease>,
    sources: BTreeMap<(ScopeId, SourceKey), SourceStats>,
}

impl InMemoryWakeStore {
    /// Creates an empty in-memory wake store.
    pub fn new() -> Self {
        Self::default()
    }

    /// The state worth keeping across restarts: sequences, open buckets, leases
    /// not yet completed, and every source's calibration. Signals and completed
    /// leases are left out (they only deduplicate and audit).
    pub fn snapshot(&self) -> WakeStoreSnapshot {
        WakeStoreSnapshot {
            sequences: self
                .sequences
                .iter()
                .map(|(scope, seq)| (scope.clone(), *seq))
                .collect(),
            buckets: self.buckets.values().cloned().collect(),
            leases: self
                .leases
                .values()
                .filter(|lease| lease.status != LeaseStatus::Completed)
                .cloned()
                .collect(),
            sources: self.sources.values().cloned().collect(),
        }
    }

    /// A store holding `snapshot`'s state.
    pub fn restore(snapshot: WakeStoreSnapshot) -> Self {
        let mut store = Self::new();
        for (scope, seq) in snapshot.sequences {
            store.sequences.insert(scope, seq);
        }
        for bucket in snapshot.buckets {
            store
                .buckets
                .insert((bucket.scope.clone(), bucket.target.clone()), bucket);
        }
        for lease in snapshot.leases {
            store
                .leases
                .insert((lease.scope.clone(), lease.lease_id.clone()), lease);
        }
        for stats in snapshot.sources {
            store
                .sources
                .insert((stats.scope.clone(), stats.source.clone()), stats);
        }
        store
    }

    /// Forgets signals received before `before` and leases completed before it,
    /// so a long-running host keeps a bounded store.
    pub fn prune(&mut self, before: Timestamp) {
        self.signals
            .retain(|_, signal| signal.received_at >= before);
        self.leases.retain(|_, lease| {
            lease.status != LeaseStatus::Completed
                || lease.completed_at.is_none_or(|at| at >= before)
        });
    }
}

/// Serializable state of an [`InMemoryWakeStore`] ([`InMemoryWakeStore::snapshot`]).
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct WakeStoreSnapshot {
    /// Lease sequence per scope.
    pub sequences: Vec<(ScopeId, u64)>,
    /// Open coalescing and quiet-hours buckets.
    pub buckets: Vec<PendingBucket>,
    /// Leases not yet completed.
    pub leases: Vec<WakeLease>,
    /// Per-source calibration.
    pub sources: Vec<SourceStats>,
}

impl WakeStore for InMemoryWakeStore {
    fn next_lease_sequence(&mut self, scope: &ScopeId) -> Result<u64, StoreError> {
        let entry = self.sequences.entry(scope.clone()).or_insert(0);
        *entry = entry.saturating_add(1);
        Ok(*entry)
    }

    fn record_signal(&mut self, signal: Signal) -> Result<(), StoreError> {
        let key = (signal.scope.clone(), signal.id.clone());
        if self.signals.contains_key(&key) {
            return Err(StoreError::DuplicateSignal {
                scope: signal.scope,
                signal_id: signal.id,
            });
        }
        self.signals.insert(key, signal);
        Ok(())
    }

    fn get_signal(&self, scope: &ScopeId, id: &SignalId) -> Result<Option<Signal>, StoreError> {
        Ok(self.signals.get(&(scope.clone(), id.clone())).cloned())
    }

    fn list_signals(&self, scope: &ScopeId) -> Result<Vec<Signal>, StoreError> {
        Ok(self
            .signals
            .iter()
            .filter(|((s, _), _)| s == scope)
            .map(|(_, sig)| sig.clone())
            .collect())
    }

    fn get_bucket(
        &self,
        scope: &ScopeId,
        target: &TargetId,
    ) -> Result<Option<PendingBucket>, StoreError> {
        Ok(self.buckets.get(&(scope.clone(), target.clone())).cloned())
    }

    fn upsert_bucket(&mut self, bucket: PendingBucket) -> Result<(), StoreError> {
        let key = (bucket.scope.clone(), bucket.target.clone());
        self.buckets.insert(key, bucket);
        Ok(())
    }

    fn delete_bucket(&mut self, scope: &ScopeId, target: &TargetId) -> Result<(), StoreError> {
        self.buckets.remove(&(scope.clone(), target.clone()));
        Ok(())
    }

    fn list_buckets(&self, scope: &ScopeId) -> Result<Vec<PendingBucket>, StoreError> {
        Ok(self
            .buckets
            .iter()
            .filter(|((s, _), _)| s == scope)
            .map(|(_, b)| b.clone())
            .collect())
    }

    fn insert_lease(&mut self, lease: WakeLease) -> Result<(), StoreError> {
        let key = (lease.scope.clone(), lease.lease_id.clone());
        self.leases.insert(key, lease);
        Ok(())
    }

    fn get_lease(
        &self,
        scope: &ScopeId,
        lease_id: &LeaseId,
    ) -> Result<Option<WakeLease>, StoreError> {
        Ok(self.leases.get(&(scope.clone(), lease_id.clone())).cloned())
    }

    fn list_leases(&self, scope: &ScopeId) -> Result<Vec<WakeLease>, StoreError> {
        let mut items: Vec<WakeLease> = self
            .leases
            .iter()
            .filter(|((s, _), _)| s == scope)
            .map(|(_, lease)| lease.clone())
            .collect();
        items.sort_by(|a, b| {
            a.created_at
                .cmp(&b.created_at)
                .then_with(|| a.lease_id.cmp(&b.lease_id))
        });
        Ok(items)
    }

    fn claim_lease(
        &mut self,
        scope: &ScopeId,
        lease_id: &LeaseId,
        claimed_at: Timestamp,
        ttl_secs: i64,
    ) -> Result<WakeLease, StoreError> {
        let key = (scope.clone(), lease_id.clone());
        let lease = self
            .leases
            .get_mut(&key)
            .ok_or_else(|| StoreError::LeaseNotFound {
                scope: scope.clone(),
                lease_id: lease_id.clone(),
            })?;

        if lease.status != LeaseStatus::Pending {
            return Err(StoreError::LeaseNotClaimable {
                scope: scope.clone(),
                lease_id: lease_id.clone(),
                status: lease.status,
            });
        }

        lease.status = LeaseStatus::Claimed;
        lease.attempt = lease.attempt.saturating_add(1);
        lease.claimed_at = Some(claimed_at);
        lease.expires_at = Some(claimed_at.plus_secs(ttl_secs.max(1)));
        Ok(lease.clone())
    }

    fn complete_lease(
        &mut self,
        scope: &ScopeId,
        lease_id: &LeaseId,
        outcome: WakeOutcome,
        completed_at: Timestamp,
    ) -> Result<WakeLease, StoreError> {
        let key = (scope.clone(), lease_id.clone());
        let lease = self
            .leases
            .get_mut(&key)
            .ok_or_else(|| StoreError::LeaseNotFound {
                scope: scope.clone(),
                lease_id: lease_id.clone(),
            })?;

        if lease.status != LeaseStatus::Claimed {
            return Err(StoreError::LeaseNotClaimed {
                scope: scope.clone(),
                lease_id: lease_id.clone(),
                status: lease.status,
            });
        }

        if let Some(exp) = lease.expires_at
            && completed_at >= exp
        {
            return Err(StoreError::LeaseExpired {
                scope: scope.clone(),
                lease_id: lease_id.clone(),
                expired_at: exp,
                attempted_at: completed_at,
            });
        }

        lease.status = LeaseStatus::Completed;
        lease.completed_at = Some(completed_at);
        lease.expires_at = None;
        lease.outcome = Some(outcome);
        Ok(lease.clone())
    }

    fn reclaim_expired_leases(
        &mut self,
        scope: &ScopeId,
        now: Timestamp,
    ) -> Result<Vec<WakeLease>, StoreError> {
        let mut reclaimed = Vec::new();
        for ((s, _), lease) in &mut self.leases {
            if s == scope && lease.is_expired_at(now) {
                lease.status = LeaseStatus::Pending;
                lease.claimed_at = None;
                lease.expires_at = None;
                reclaimed.push(lease.clone());
            }
        }
        reclaimed.sort_by(|a, b| {
            a.created_at
                .cmp(&b.created_at)
                .then_with(|| a.lease_id.cmp(&b.lease_id))
        });
        Ok(reclaimed)
    }

    fn get_source_stats(
        &self,
        scope: &ScopeId,
        source: &SourceKey,
    ) -> Result<Option<SourceStats>, StoreError> {
        Ok(self.sources.get(&(scope.clone(), source.clone())).cloned())
    }

    fn upsert_source_stats(&mut self, stats: SourceStats) -> Result<(), StoreError> {
        let key = (stats.scope.clone(), stats.source.clone());
        self.sources.insert(key, stats);
        Ok(())
    }

    fn list_source_stats(&self, scope: &ScopeId) -> Result<Vec<SourceStats>, StoreError> {
        Ok(self
            .sources
            .iter()
            .filter(|((s, _), _)| s == scope)
            .map(|(_, st)| st.clone())
            .collect())
    }
}
