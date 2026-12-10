//! End-to-end [`WakeEngine`] façade wiring the 3-tier salience cascade, `VoC`
//! decision math, Leaky Integrate-and-Fire coalescing, online `NO_REPLY`
//! calibration, and durable wake leases.

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::ask::{AskConfig, AskVerdict, act_or_ask, addressed_probability};
use crate::bucket::{
    BucketConfig, BucketContribution, BucketOutcome, PendingBucket, defer_signal,
    evaluate_threshold, integrate_signal,
};
use crate::calibrate::{CalibrationConfig, SourceStats, effective_parameters_at, record_outcome};
use crate::cascade::{CascadeConfig, NoopClassifier, SignalClassifier, classify_signal};
use crate::lease::{LeaseId, LeaseStatus, WakeLease, WakeOutcome, derive_idempotency_key};
use crate::signal::{
    ScopeId, Signal, SignalClassification, SignalId, SourceKey, TargetId, Timestamp,
};
use crate::store::{StoreError, WakeStore};
use crate::voc::{RuntimeState, VocConfig, WakeDecision, delay_loss, wake_cost};

/// Top-level configuration bundling cascade, `VoC`, bucket, calibration, and lease defaults.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WakeConfig {
    /// Tier 0 / Tier 1 salience cascade tuning.
    pub cascade: CascadeConfig,
    /// Value of Computation and `WakeCost` weights.
    pub voc: VocConfig,
    /// Integrate-and-Fire coalescing bucket tuning.
    pub bucket: BucketConfig,
    /// Online Beta-Bernoulli & asymmetric threshold calibration tuning.
    pub calibration: CalibrationConfig,
    /// Default exclusive lease TTL in seconds (`300` = 5 minutes).
    pub default_lease_ttl_secs: i64,
    /// The act / ask / silent rule ([`crate::ask`]); off by default.
    #[serde(default)]
    pub ask: AskConfig,
}

impl Default for WakeConfig {
    fn default() -> Self {
        Self {
            cascade: CascadeConfig::default(),
            voc: VocConfig::default(),
            bucket: BucketConfig::default(),
            calibration: CalibrationConfig::default(),
            default_lease_ttl_secs: 300,
            ask: AskConfig::default(),
        }
    }
}

/// Errors returned by [`WakeEngine`].
#[derive(Debug, Error)]
pub enum WakeError {
    /// Underlying [`WakeStore`] error.
    #[error(transparent)]
    Store(#[from] StoreError),
}

/// Structured audit receipt returned by [`WakeEngine::ingest_signal`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IngestReceipt {
    /// Ingested signal identifier.
    pub signal_id: SignalId,
    /// Tier 0 or Tier 1 classification estimate.
    pub classification: SignalClassification,
    /// Calibrated action probability used in `VoC` (with safety floor applied if active).
    pub effective_p: f64,
    /// Effective additive threshold shift added to `WakeCost`.
    pub threshold_offset: f64,
    /// `true` when the minimum-stakes safety floor prevented damping a high-stakes event.
    pub safety_floor_applied: bool,
    /// Addressed probability `α` (`ActionRequired + Critical` mass) used by the Ask rule.
    #[serde(default)]
    pub addressed_p: f64,
    /// Final attention decision (`WakeNow`, `Ask`, `Coalesce`, `DeferUntil`, or `Drop`).
    pub decision: WakeDecision,
    /// Minted durable [`WakeLease`] when `decision` is [`WakeDecision::WakeNow`].
    pub lease: Option<WakeLease>,
}

/// Receipt returned after committing a completed lease outcome.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CommitReceipt {
    /// Updated completed lease record.
    pub lease: WakeLease,
    /// Updated calibration statistics for every distinct source represented in the lease.
    pub updated_sources: Vec<SourceStats>,
}

/// Cohesive facade coordinating salience classification, `VoC` gating, burst
/// coalescing, online feedback calibration, and durable leases.
#[derive(Debug)]
pub struct WakeEngine<S, C = NoopClassifier> {
    store: S,
    classifier: C,
    config: WakeConfig,
}

impl<S: WakeStore> WakeEngine<S, NoopClassifier> {
    /// Creates an engine using `store`, [`NoopClassifier`], and default configuration.
    pub fn new(store: S) -> Self {
        Self {
            store,
            classifier: NoopClassifier::new(),
            config: WakeConfig::default(),
        }
    }
}

impl<S: WakeStore, C: SignalClassifier> WakeEngine<S, C> {
    /// Creates an engine with an explicit Tier 1 [`SignalClassifier`] and default config.
    pub fn with_classifier(store: S, classifier: C) -> Self {
        Self {
            store,
            classifier,
            config: WakeConfig::default(),
        }
    }

    /// Creates an engine with an explicit Tier 1 [`SignalClassifier`] and custom [`WakeConfig`].
    pub const fn with_config(store: S, classifier: C, config: WakeConfig) -> Self {
        Self {
            store,
            classifier,
            config,
        }
    }

    /// Returns a shared reference to the underlying [`WakeStore`].
    pub const fn store(&self) -> &S {
        &self.store
    }

    /// Returns a mutable reference to the underlying [`WakeStore`].
    pub const fn store_mut(&mut self) -> &mut S {
        &mut self.store
    }

    /// Returns the engine configuration.
    pub const fn config(&self) -> &WakeConfig {
        &self.config
    }

    /// Evaluates one incoming [`Signal`] under current [`RuntimeState`] telemetry.
    ///
    /// # Errors
    ///
    /// Returns [`WakeError::Store`] if signal deduplication (`DuplicateSignal`)
    /// or storage persistence fails.
    pub fn ingest_signal(
        &mut self,
        signal: Signal,
        runtime: &RuntimeState,
    ) -> Result<IngestReceipt, WakeError> {
        self.store.record_signal(signal.clone())?;

        let classification = classify_signal(&signal, &self.classifier, &self.config.cascade);
        if let Some(reason) = &classification.suppress_reason {
            return Ok(IngestReceipt {
                signal_id: signal.id,
                decision: WakeDecision::Drop {
                    reason: reason.clone(),
                },
                effective_p: 0.0,
                threshold_offset: 0.0,
                safety_floor_applied: false,
                addressed_p: addressed_probability(&classification.category_probs),
                classification,
                lease: None,
            });
        }

        let stats = self.load_or_init_source_stats(
            &signal.scope,
            &signal.source,
            classification.action_likelihood,
        )?;
        let cal = effective_parameters_at(
            &stats,
            classification.expected_stakes,
            &self.config.calibration,
            signal.received_at,
        );
        let single_benefit = cal.effective_p
            * delay_loss(
                classification.expected_stakes,
                self.config.voc.eval_delay_secs,
                classification.decay_tau_secs,
            );
        let cost = wake_cost(runtime, &self.config.voc);
        let effective_threshold =
            (cost + cal.effective_threshold_offset).max(self.config.voc.min_wake_cost);

        let addressed_p = addressed_probability(&classification.category_probs);
        let (decision, lease) = if let Some(ask) = self.ask_instead(
            &classification,
            runtime,
            cal.effective_p,
            addressed_p,
            cal.safety_floor_applied,
            single_benefit,
            cost,
            effective_threshold,
        ) {
            (ask, None)
        } else {
            self.route_signal(
                &signal,
                &classification,
                runtime,
                single_benefit,
                cost,
                effective_threshold,
            )?
        };

        Ok(IngestReceipt {
            signal_id: signal.id,
            classification,
            effective_p: cal.effective_p,
            threshold_offset: cal.effective_threshold_offset,
            safety_floor_applied: cal.safety_floor_applied,
            addressed_p,
            decision,
            lease,
        })
    }

    /// Polls any expired coalescing or quiet-hours buckets due at `now` inside `scope`,
    /// minting durable [`WakeLease`] entries for buckets that remain above noise floor.
    ///
    /// # Errors
    ///
    /// Returns [`WakeError::Store`] if bucket lookup, deletion, or lease insertion fails.
    pub fn poll_due(
        &mut self,
        scope: &ScopeId,
        now: Timestamp,
    ) -> Result<Vec<WakeLease>, WakeError> {
        let buckets = self.store.list_buckets(scope)?;
        let mut minted = Vec::new();
        for bucket in buckets {
            if !bucket.is_due_at(now) {
                continue;
            }
            self.store.delete_bucket(scope, &bucket.target)?;
            let decayed = bucket.decayed_potential_at(now);
            if !bucket.is_deferred && decayed < self.config.voc.min_coalesce_value {
                continue;
            }
            let reason = if bucket.is_deferred {
                "quiet-hours deferral window elapsed".to_owned()
            } else {
                "coalescing bucket max-wait ceiling elapsed".to_owned()
            };
            let lease = self.mint_lease(
                scope,
                &bucket.target,
                bucket.source_keys,
                bucket.signal_ids,
                now,
                reason,
            )?;
            minted.push(lease);
        }
        Ok(minted)
    }

    /// Claims exclusive ownership of a `Pending` [`WakeLease`] for a worker.
    ///
    /// # Errors
    ///
    /// Returns [`WakeError::Store`] if the lease is missing or not `Pending`.
    pub fn claim_lease(
        &mut self,
        scope: &ScopeId,
        lease_id: &LeaseId,
        claimed_at: Timestamp,
        ttl_secs: Option<i64>,
    ) -> Result<WakeLease, WakeError> {
        let ttl = ttl_secs
            .unwrap_or(self.config.default_lease_ttl_secs)
            .max(1);
        Ok(self.store.claim_lease(scope, lease_id, claimed_at, ttl)?)
    }

    /// Commits the closed-loop [`WakeOutcome`] for an actively claimed, unexpired lease,
    /// updating every represented [`SourceKey`]'s calibration stats.
    ///
    /// # Errors
    ///
    /// Returns [`WakeError::Store`] if the lease is not claimed, has already expired
    /// (`LeaseExpired`), or storage fails.
    pub fn commit_outcome(
        &mut self,
        scope: &ScopeId,
        lease_id: &LeaseId,
        outcome: WakeOutcome,
        completed_at: Timestamp,
    ) -> Result<CommitReceipt, WakeError> {
        let lease = self
            .store
            .complete_lease(scope, lease_id, outcome, completed_at)?;

        let mut updated_sources = Vec::with_capacity(lease.source_keys.len());
        for src in &lease.source_keys {
            let mut stats = self
                .store
                .get_source_stats(scope, src)?
                .unwrap_or_else(|| SourceStats::new(scope.clone(), src.clone()));
            record_outcome(&mut stats, outcome, &self.config.calibration, completed_at);
            self.store.upsert_source_stats(stats.clone())?;
            updated_sources.push(stats);
        }

        Ok(CommitReceipt {
            lease,
            updated_sources,
        })
    }

    /// Reclaims any expired `Claimed` leases inside `scope`, returning them to `Pending`
    /// for safe idempotent replay.
    ///
    /// # Errors
    ///
    /// Returns [`WakeError::Store`] if the backend fails.
    pub fn reclaim_expired(
        &mut self,
        scope: &ScopeId,
        now: Timestamp,
    ) -> Result<Vec<WakeLease>, WakeError> {
        Ok(self.store.reclaim_expired_leases(scope, now)?)
    }

    /// Records a post-hoc false-negative ([`WakeOutcome::AckMissedUrgency`]) directly
    /// against `source`, pulling its threshold down `lambda_FN / lambda_FP` times faster.
    ///
    /// # Errors
    ///
    /// Returns [`WakeError::Store`] if persistence fails.
    pub fn record_missed_urgency(
        &mut self,
        scope: &ScopeId,
        source: &SourceKey,
        at: Timestamp,
    ) -> Result<SourceStats, WakeError> {
        let mut stats = self
            .store
            .get_source_stats(scope, source)?
            .unwrap_or_else(|| SourceStats::new(scope.clone(), source.clone()));
        record_outcome(
            &mut stats,
            WakeOutcome::AckMissedUrgency,
            &self.config.calibration,
            at,
        );
        self.store.upsert_source_stats(stats.clone())?;
        Ok(stats)
    }

    /// Records an `outcome` observed for `source` outside a lease: a host running
    /// the engine in shadow mode learns from every real wake, including those
    /// the engine itself would not have made.
    ///
    /// # Errors
    ///
    /// Returns [`WakeError::Store`] if persistence fails.
    pub fn record_observed_outcome(
        &mut self,
        scope: &ScopeId,
        source: &SourceKey,
        outcome: WakeOutcome,
        at: Timestamp,
    ) -> Result<SourceStats, WakeError> {
        let mut stats = self
            .store
            .get_source_stats(scope, source)?
            .unwrap_or_else(|| SourceStats::new(scope.clone(), source.clone()));
        record_outcome(&mut stats, outcome, &self.config.calibration, at);
        self.store.upsert_source_stats(stats.clone())?;
        Ok(stats)
    }

    /// Feeds a person's answer to a [`WakeDecision::Ask`] back into `source`'s
    /// calibration: `wanted == true` (they wanted the agent to look) counts as
    /// [`WakeOutcome::AckActed`], `false` as [`WakeOutcome::AckNoReply`].
    ///
    /// # Errors
    ///
    /// Returns [`WakeError::Store`] if persistence fails.
    pub fn commit_ask_answer(
        &mut self,
        scope: &ScopeId,
        source: &SourceKey,
        wanted: bool,
        at: Timestamp,
    ) -> Result<SourceStats, WakeError> {
        let outcome = if wanted {
            WakeOutcome::AckActed
        } else {
            WakeOutcome::AckNoReply
        };
        self.record_observed_outcome(scope, source, outcome, at)
    }

    /// Fetches calibration statistics for a single `(scope, source)`.
    ///
    /// # Errors
    ///
    /// Returns [`WakeError::Store`] if the backend fails.
    pub fn source_stats(
        &self,
        scope: &ScopeId,
        source: &SourceKey,
    ) -> Result<Option<SourceStats>, WakeError> {
        Ok(self.store.get_source_stats(scope, source)?)
    }

    /// Lists all calibrated sources in `scope`.
    ///
    /// # Errors
    ///
    /// Returns [`WakeError::Store`] if the backend fails.
    pub fn list_source_stats(&self, scope: &ScopeId) -> Result<Vec<SourceStats>, WakeError> {
        Ok(self.store.list_source_stats(scope)?)
    }

    /// Lists all leases inside `scope`.
    ///
    /// # Errors
    ///
    /// Returns [`WakeError::Store`] if the backend fails.
    pub fn list_leases(&self, scope: &ScopeId) -> Result<Vec<WakeLease>, WakeError> {
        Ok(self.store.list_leases(scope)?)
    }

    /// Lists all pending coalesce or quiet-hours buckets inside `scope`.
    ///
    /// # Errors
    ///
    /// Returns [`WakeError::Store`] if the backend fails.
    pub fn list_pending_buckets(&self, scope: &ScopeId) -> Result<Vec<PendingBucket>, WakeError> {
        Ok(self.store.list_buckets(scope)?)
    }

    fn load_or_init_source_stats(
        &mut self,
        scope: &ScopeId,
        source: &SourceKey,
        p_cls: f64,
    ) -> Result<SourceStats, WakeError> {
        if let Some(existing) = self.store.get_source_stats(scope, source)? {
            return Ok(existing);
        }
        let fresh = SourceStats::from_prior_prob(
            scope.clone(),
            source.clone(),
            p_cls,
            self.config.calibration.prior_strength,
        );
        self.store.upsert_source_stats(fresh.clone())?;
        Ok(fresh)
    }

    /// The Ask rule ([`crate::ask`]), when enabled: ask instead of waking a
    /// low-confidence high-`VoC` signal, or instead of silently buffering one
    /// that looks addressed. Never under the safety floor (those always wake),
    /// never in quiet hours (deferral is kinder), never below `min_stakes`.
    #[allow(clippy::too_many_arguments)]
    fn ask_instead(
        &self,
        classification: &SignalClassification,
        runtime: &RuntimeState,
        action_p: f64,
        addressed_p: f64,
        safety_floor_applied: bool,
        single_benefit: f64,
        cost: f64,
        effective_threshold: f64,
    ) -> Option<WakeDecision> {
        let cfg = &self.config.ask;
        if !cfg.enabled
            || safety_floor_applied
            || runtime.is_quiet_hours
            || classification.expected_stakes < cfg.min_stakes
        {
            return None;
        }
        let th = cfg.thresholds();
        if act_or_ask(action_p, addressed_p, th) != AskVerdict::Ask {
            return None;
        }
        let would_wake = single_benefit >= effective_threshold;
        let reason = if would_wake {
            format!(
                "worth waking (benefit {single_benefit:.3} >= {effective_threshold:.3}) but action rate {action_p:.3} <= {:.3}: ask instead of guessing",
                th.act_p
            )
        } else {
            format!(
                "below the wake threshold but addressed ({addressed_p:.3} > {:.3}): ask instead of staying silent",
                th.ask_alpha
            )
        };
        Some(WakeDecision::Ask {
            action_p,
            addressed_p,
            act_threshold: th.act_p,
            ask_threshold: th.ask_alpha,
            expected_benefit: single_benefit,
            wake_cost: cost,
            reason,
        })
    }

    fn route_signal(
        &mut self,
        signal: &Signal,
        classification: &SignalClassification,
        runtime: &RuntimeState,
        single_benefit: f64,
        cost: f64,
        effective_threshold: f64,
    ) -> Result<(WakeDecision, Option<WakeLease>), WakeError> {
        if single_benefit >= effective_threshold {
            return self.wake_immediately(signal, classification, single_benefit, cost);
        }

        let contribution = BucketContribution {
            scope: signal.scope.clone(),
            target: signal.target.clone(),
            signal_id: signal.id.clone(),
            source: signal.source.clone(),
            benefit: single_benefit,
            expected_stakes: classification.expected_stakes,
            signal_tau_secs: classification.decay_tau_secs,
            received_at: signal.received_at,
        };

        if runtime.is_quiet_hours {
            let defer_secs = runtime
                .quiet_hours_remaining_secs
                .unwrap_or(self.config.voc.default_defer_secs)
                .max(60);
            let wake_at = signal.received_at.plus_secs(defer_secs);
            let existing = self.store.get_bucket(&signal.scope, &signal.target)?;
            let bucket = defer_signal(existing, contribution, wake_at, &self.config.bucket);
            let scheduled = bucket.max_wait_at;
            self.store.upsert_bucket(bucket)?;
            return Ok((
                WakeDecision::DeferUntil {
                    at: scheduled,
                    net_value_now: single_benefit - cost,
                    wake_cost_now: cost,
                    reason: "quiet-hours surcharge exceeds expected delay loss".to_owned(),
                },
                None,
            ));
        }

        if single_benefit < self.config.voc.min_coalesce_value {
            return Ok((
                WakeDecision::Drop {
                    reason: format!(
                        "expected benefit {single_benefit:.3} below coalesce floor {:.3}",
                        self.config.voc.min_coalesce_value
                    ),
                },
                None,
            ));
        }

        self.coalesce_or_fire(signal, contribution, cost, effective_threshold)
    }

    fn wake_immediately(
        &mut self,
        signal: &Signal,
        classification: &SignalClassification,
        single_benefit: f64,
        cost: f64,
    ) -> Result<(WakeDecision, Option<WakeLease>), WakeError> {
        let existing = self.store.get_bucket(&signal.scope, &signal.target)?;
        let (signals, sources, total_benefit) = match existing {
            Some(b) => {
                self.store.delete_bucket(&signal.scope, &signal.target)?;
                let carried = b.decayed_potential_at(signal.received_at);
                let mut sigs = b.signal_ids;
                sigs.push(signal.id.clone());
                let mut srcs = b.source_keys;
                if !srcs.contains(&signal.source) {
                    srcs.push(signal.source.clone());
                }
                (sigs, srcs, carried + single_benefit)
            }
            None => (
                vec![signal.id.clone()],
                vec![signal.source.clone()],
                single_benefit,
            ),
        };
        let count = signals.len();
        let lease = self.mint_lease(
            &signal.scope,
            &signal.target,
            sources,
            signals,
            signal.received_at,
            classification.rationale.clone(),
        )?;
        Ok((
            WakeDecision::WakeNow {
                net_value: total_benefit - cost,
                expected_benefit: total_benefit,
                wake_cost: cost,
                coalesced_signals: count,
            },
            Some(lease),
        ))
    }

    fn coalesce_or_fire(
        &mut self,
        signal: &Signal,
        contribution: BucketContribution,
        cost: f64,
        effective_threshold: f64,
    ) -> Result<(WakeDecision, Option<WakeLease>), WakeError> {
        let existing = self.store.get_bucket(&signal.scope, &signal.target)?;
        let updated = integrate_signal(existing, contribution, &self.config.bucket);
        match evaluate_threshold(updated, effective_threshold) {
            BucketOutcome::Fired(fired) => {
                self.store.delete_bucket(&signal.scope, &signal.target)?;
                let count = fired.signal_ids.len();
                let total_benefit = fired.potential;
                let lease = self.mint_lease(
                    &signal.scope,
                    &signal.target,
                    fired.source_keys,
                    fired.signal_ids,
                    signal.received_at,
                    "integrate-and-fire bucket crossed VoC threshold".to_owned(),
                )?;
                Ok((
                    WakeDecision::WakeNow {
                        net_value: total_benefit - cost,
                        expected_benefit: total_benefit,
                        wake_cost: cost,
                        coalesced_signals: count,
                    },
                    Some(lease),
                ))
            }
            BucketOutcome::Accumulated(acc) => {
                let window = acc
                    .max_wait_at
                    .elapsed_secs_since(signal.received_at)
                    .max(0);
                let buffered = acc.signal_ids.len();
                let potential = acc.potential;
                self.store.upsert_bucket(acc)?;
                Ok((
                    WakeDecision::Coalesce {
                        bucket_window_secs: window,
                        buffered_signals: buffered,
                        accumulated_benefit: potential,
                        wake_threshold: effective_threshold,
                    },
                    None,
                ))
            }
        }
    }

    fn mint_lease(
        &mut self,
        scope: &ScopeId,
        target: &TargetId,
        source_keys: Vec<SourceKey>,
        signal_ids: Vec<SignalId>,
        created_at: Timestamp,
        reason: String,
    ) -> Result<WakeLease, WakeError> {
        let seq = self.store.next_lease_sequence(scope)?;
        let lease_id = LeaseId::new(format!("lease-{seq:04}"));
        let idempotency_key = derive_idempotency_key(scope, target, &signal_ids);
        let lease = WakeLease {
            scope: scope.clone(),
            lease_id,
            idempotency_key,
            target: target.clone(),
            source_keys,
            signal_ids,
            created_at,
            claimed_at: None,
            expires_at: None,
            completed_at: None,
            outcome: None,
            attempt: 0,
            status: LeaseStatus::Pending,
            reason,
        };
        self.store.insert_lease(lease.clone())?;
        Ok(lease)
    }
}
