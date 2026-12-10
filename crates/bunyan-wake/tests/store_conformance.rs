//! Behavioral and multi-tenant conformance suite executed against BOTH
//! [`InMemoryWakeStore`] and (under `--features sqlite`) [`SqliteWakeStore`].

use bunyan_wake::{
    ChannelKind, DeterministicStubClassifier, InMemoryWakeStore, KnownContext, LeaseStatus,
    RuntimeState, ScopeId, Signal, SignalId, SourceKey, StoreError, TargetId, Timestamp,
    WakeDecision, WakeEngine, WakeError, WakeOutcome, WakeStore,
};

#[expect(clippy::too_many_lines)]
fn run_full_conformance_suite<S: WakeStore>(store: S) {
    let scope_a = ScopeId::new("tenant-alpha");
    let scope_b = ScopeId::new("tenant-beta");
    let target = TargetId::new("agent:main");
    let src_vip = SourceKey::new("vip:lead");
    let src_friend = SourceKey::new("chat:colleague");
    let src_timer = SourceKey::new("timer:inbox-poller");

    let t0 = Timestamp::from_ymd_hms(2026, 12, 5, 10, 15, 0);
    let daytime = RuntimeState::default()
        .with_room_tokens(40_000)
        .with_wakes_this_hour(1);

    let mut engine = WakeEngine::with_classifier(store, DeterministicStubClassifier::new());

    // 1. Multi-tenant isolation + DuplicateSignal rejection within same scope.
    let sig_a = Signal::new(
        scope_a.clone(),
        "sig-1",
        target.clone(),
        src_vip.clone(),
        ChannelKind::DirectMessage,
        t0,
        "Pre-demo check",
    )
    .with_context(
        KnownContext::default()
            .with_vip(true)
            .with_valid_until(t0.plus_hours(1)),
    );
    let sig_b = Signal::new(
        scope_b.clone(),
        "sig-1",
        target.clone(),
        src_vip.clone(),
        ChannelKind::DirectMessage,
        t0,
        "Tenant beta quiet message",
    );

    let r_a = engine
        .ingest_signal(sig_a.clone(), &daytime)
        .expect("ingest alpha");
    assert!(matches!(r_a.decision, WakeDecision::WakeNow { .. }));
    let lease_a = r_a.lease.expect("lease_a");

    // Duplicate (scope_a, sig-1) fails cleanly while identical ID in scope_b succeeds.
    let dup = engine.ingest_signal(sig_a, &daytime);
    assert!(matches!(
        dup,
        Err(WakeError::Store(StoreError::DuplicateSignal { .. }))
    ));
    let r_b = engine
        .ingest_signal(
            sig_b,
            &RuntimeState::default()
                .with_room_tokens(40_000)
                .with_quiet_hours(true, Some(3_600)),
        )
        .expect("ingest beta");
    assert!(matches!(r_b.decision, WakeDecision::DeferUntil { .. }));
    assert_eq!(engine.list_leases(&scope_b).expect("list b"), vec![]);

    // 2. Lease mutual exclusion, TTL expiration fencing, and crash recovery.
    let claimed_a = engine
        .claim_lease(&scope_a, &lease_a.lease_id, t0.plus_secs(1), Some(60))
        .expect("claim alpha");
    assert_eq!(claimed_a.status, LeaseStatus::Claimed);
    assert_eq!(claimed_a.attempt, 1);

    // Second concurrent claim must fail with LeaseNotClaimable.
    let double_claim = engine.claim_lease(&scope_a, &lease_a.lease_id, t0.plus_secs(5), Some(60));
    assert!(matches!(
        double_claim,
        Err(WakeError::Store(StoreError::LeaseNotClaimable { .. }))
    ));

    // Late commit after TTL expiry fails with LeaseExpired.
    let late = engine.commit_outcome(
        &scope_a,
        &lease_a.lease_id,
        WakeOutcome::AckActed,
        t0.plus_secs(61),
    );
    assert!(matches!(
        late,
        Err(WakeError::Store(StoreError::LeaseExpired { .. }))
    ));

    // Reclaim expired leases in scope_a only -> preserves idempotency_key.
    let reclaimed = engine
        .reclaim_expired(&scope_a, t0.plus_secs(65))
        .expect("reclaim");
    assert_eq!(reclaimed.len(), 1);
    assert_eq!(reclaimed[0].status, LeaseStatus::Pending);
    assert_eq!(reclaimed[0].idempotency_key, lease_a.idempotency_key);

    let replay_claim = engine
        .claim_lease(&scope_a, &lease_a.lease_id, t0.plus_secs(70), Some(120))
        .expect("re-claim");
    assert_eq!(replay_claim.attempt, 2);
    assert_eq!(replay_claim.idempotency_key, lease_a.idempotency_key);

    let committed = engine
        .commit_outcome(
            &scope_a,
            &lease_a.lease_id,
            WakeOutcome::AckActed,
            t0.plus_secs(80),
        )
        .expect("commit after replay");
    assert_eq!(committed.lease.status, LeaseStatus::Completed);
    assert_eq!(committed.updated_sources[0].acted, 1);

    // 3. Burst coalescing + poll_due max_wait flush.
    let burst_t = t0.plus_hours(1);
    let b1 = engine
        .ingest_signal(
            Signal::new(
                scope_a.clone(),
                "chat-1",
                target.clone(),
                src_friend.clone(),
                ChannelKind::DirectMessage,
                burst_t,
                "hey",
            ),
            &daytime,
        )
        .expect("chat-1");
    assert!(matches!(b1.decision, WakeDecision::Coalesce { .. }));
    let b2 = engine
        .ingest_signal(
            Signal::new(
                scope_a.clone(),
                "chat-2",
                target.clone(),
                src_friend.clone(),
                ChannelKind::DirectMessage,
                burst_t.plus_secs(20),
                "look at PR #42",
            ),
            &daytime,
        )
        .expect("chat-2");
    assert!(matches!(
        b2.decision,
        WakeDecision::Coalesce {
            buffered_signals: 2,
            ..
        }
    ));

    // Too early -> poll_due emits nothing.
    assert_eq!(
        engine
            .poll_due(&scope_a, burst_t.plus_secs(300))
            .expect("poll early"),
        vec![]
    );

    // At +900s (15m max_wait) -> flushes 1 lease covering both messages.
    let flushed = engine
        .poll_due(&scope_a, burst_t.plus_secs(900))
        .expect("poll due");
    assert_eq!(flushed.len(), 1);
    assert_eq!(
        flushed[0].signal_ids,
        vec![SignalId::new("chat-1"), SignalId::new("chat-2")]
    );
    assert_eq!(
        engine
            .list_pending_buckets(&scope_a)
            .expect("buckets cleared"),
        vec![]
    );

    // 4. ScheduledTimer NO_REPLY calibration persists in scope_a without affecting scope_b.
    let timer_r = engine
        .ingest_signal(
            Signal::new(
                scope_a.clone(),
                "timer-1",
                target,
                src_timer.clone(),
                ChannelKind::ScheduledTimer,
                t0.plus_hours(3),
                "State delta detected",
            ),
            &daytime,
        )
        .expect("timer");
    let timer_lease = timer_r.lease.expect("timer lease");
    engine
        .claim_lease(&scope_a, &timer_lease.lease_id, t0.plus_hours(3), None)
        .expect("claim timer");
    engine
        .commit_outcome(
            &scope_a,
            &timer_lease.lease_id,
            WakeOutcome::AckNoReply,
            t0.plus_hours(3).plus_secs(5),
        )
        .expect("commit no_reply");

    let stats_a = engine
        .source_stats(&scope_a, &src_timer)
        .expect("stats a")
        .expect("present");
    assert_eq!(stats_a.no_reply, 1);
    assert!(
        engine
            .source_stats(&scope_b, &src_timer)
            .expect("stats b")
            .is_none()
    );

    // Confirm scope_b still has its deferred quiet-hours bucket intact.
    assert_eq!(
        engine
            .list_pending_buckets(&scope_b)
            .expect("beta bucket")
            .len(),
        1
    );
}

#[test]
fn in_memory_wake_store_conformance() {
    run_full_conformance_suite(InMemoryWakeStore::new());
}

#[cfg(feature = "sqlite")]
#[test]
fn sqlite_in_memory_wake_store_conformance() {
    let store = bunyan_wake::SqliteWakeStore::open_in_memory().expect("open in memory");
    assert_eq!(store.schema_version().expect("schema"), 2);
    run_full_conformance_suite(store);
}

#[cfg(feature = "sqlite")]
#[test]
fn sqlite_persistent_wake_store_survives_reopen() {
    use std::time::{SystemTime, UNIX_EPOCH};

    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("bunyan-wake-conformance-{nonce}"));
    let db_path = dir.join("wake.db");

    let scope = ScopeId::new("persist-ops");
    let target = TargetId::new("agent:main");
    let t0 = Timestamp::from_ymd_hms(2026, 12, 5, 10, 15, 0);

    let lease_id = {
        let store = bunyan_wake::SqliteWakeStore::open(&db_path).expect("open db");
        let mut engine = WakeEngine::with_classifier(store, DeterministicStubClassifier::new());
        let receipt = engine
            .ingest_signal(
                Signal::new(
                    scope.clone(),
                    "sig-persist-1",
                    target,
                    "mail:billing@vendor.example",
                    ChannelKind::Email,
                    t0,
                    "Overdue invoice warning",
                ),
                &RuntimeState::default().with_room_tokens(40_000),
            )
            .expect("ingest");
        let lease = receipt.lease.expect("lease");
        engine
            .claim_lease(&scope, &lease.lease_id, t0.plus_secs(1), Some(30))
            .expect("claim");
        lease.lease_id
    };

    // Reopen fresh from disk -> expired claim can be reclaimed and completed cleanly.
    {
        let store = bunyan_wake::SqliteWakeStore::open(&db_path).expect("reopen db");
        let mut engine = WakeEngine::with_classifier(store, DeterministicStubClassifier::new());
        let reclaimed = engine
            .reclaim_expired(&scope, t0.plus_secs(35))
            .expect("reclaim");
        assert_eq!(reclaimed.len(), 1);
        assert_eq!(reclaimed[0].lease_id, lease_id);

        let replay_claim = engine
            .claim_lease(&scope, &lease_id, t0.plus_secs(40), Some(120))
            .expect("reclaim claim");
        assert_eq!(replay_claim.attempt, 2);

        let committed = engine
            .commit_outcome(&scope, &lease_id, WakeOutcome::AckActed, t0.plus_secs(55))
            .expect("commit");
        assert_eq!(committed.updated_sources[0].acted, 1);
    }

    let _ = std::fs::remove_dir_all(&dir);
}
