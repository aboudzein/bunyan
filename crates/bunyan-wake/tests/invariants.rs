//! Mathematical & systems invariants for `bunyan-wake`, plus exact unit
//! assertions matching every worked example in the `/bunyan/wake/` article.

use bunyan_wake::{
    BucketConfig, BucketContribution, CalibrationConfig, CascadeConfig, ChannelKind,
    ClassificationTier, DeterministicStubClassifier, InMemoryWakeStore, KnownContext, LeaseStatus,
    RuntimeState, ScopeId, Signal, SignalId, SourceKey, SourceStats, StoreError, TargetId,
    Timestamp, VocConfig, WakeDecision, WakeEngine, WakeError, WakeOutcome, WakeStore,
    classify_signal, delay_loss, derive_idempotency_key, effective_parameters, integrate_signal,
    net_value, record_outcome, wake_cost,
};

#[test]
fn voc_delay_loss_and_wake_cost_monotonicity_invariants() {
    let voc = VocConfig::default();

    // DelayLoss increases with V and dt, decreases with tau, and stays in [0, V].
    for (v, dt, tau) in [
        (5.0, 600.0, 1800.0),
        (19.2, 600.0, 1800.0),
        (30.0, 900.0, 600.0),
    ] {
        let base = delay_loss(v, dt, tau);
        assert!(base >= 0.0 && base <= v);
        assert!(delay_loss(v + 5.0, dt, tau) > base);
        assert!(delay_loss(v, dt + 120.0, tau) > base);
        assert!(delay_loss(v, dt, tau + 600.0) < base);
    }

    // WakeCost increases with room_tokens, wakes_this_hour, quiet_hours, and decreases with warm_cache.
    let base_rt = RuntimeState::default()
        .with_room_tokens(20_000)
        .with_wakes_this_hour(1);
    let c0 = wake_cost(&base_rt, &voc);
    assert!(c0 >= voc.min_wake_cost);
    assert!(wake_cost(&base_rt.clone().with_room_tokens(80_000), &voc) > c0);
    assert!(wake_cost(&base_rt.clone().with_wakes_this_hour(3), &voc) > c0);
    assert!(wake_cost(&base_rt.clone().with_quiet_hours(true, Some(3600)), &voc) > c0);
    assert!(wake_cost(&base_rt.clone().with_warm_cache(true), &voc) < c0);

    // Quadratic growth in congestion: going 2->4 wakes adds strictly more than 0->2 wakes.
    let c_w0 = wake_cost(&RuntimeState::default(), &voc);
    let c_w2 = wake_cost(&RuntimeState::default().with_wakes_this_hour(2), &voc);
    let c_w4 = wake_cost(&RuntimeState::default().with_wakes_this_hour(4), &voc);
    assert!((c_w4 - c_w2) > (c_w2 - c_w0));

    // NetValue monotonicity in p, V, dt, and inverse monotonicity in tau & WakeCost.
    let nv = net_value(0.60, 20.0, 600.0, 1_800.0, 2.5);
    assert!(net_value(0.80, 20.0, 600.0, 1_800.0, 2.5) > nv);
    assert!(net_value(0.60, 25.0, 600.0, 1_800.0, 2.5) > nv);
    assert!(net_value(0.60, 20.0, 900.0, 1_800.0, 2.5) > nv);
    assert!(net_value(0.60, 20.0, 600.0, 3_600.0, 2.5) < nv);
    assert!(net_value(0.60, 20.0, 600.0, 1_800.0, 4.0) < nv);
}

#[test]
fn beta_bernoulli_bounds_and_asymmetric_calibration_invariants() {
    let cfg = CalibrationConfig::default();
    let t = Timestamp::from_ymd_hms(2026, 12, 5, 12, 0, 0);

    // Extreme counts stay strictly inside (0.0, 1.0).
    let mut s_high = SourceStats::new("inv", "src-high");
    for i in 0..5_000 {
        record_outcome(&mut s_high, WakeOutcome::AckActed, &cfg, t.plus_secs(i));
    }
    assert!(s_high.posterior_p() > 0.999 && s_high.posterior_p() < 1.0);

    let mut s_low = SourceStats::new("inv", "src-low");
    for i in 0..5_000 {
        record_outcome(&mut s_low, WakeOutcome::AckNoReply, &cfg, t.plus_secs(i));
    }
    assert!(s_low.posterior_p() > 0.0 && s_low.posterior_p() < 0.001);

    // Exact lambda_FN / lambda_FP update asymmetry (5.0x on default config).
    let mut s_asym = SourceStats::new("inv", "src-asym");
    record_outcome(&mut s_asym, WakeOutcome::AckNoReply, &cfg, t);
    let after_fp = s_asym.threshold_offset;
    record_outcome(
        &mut s_asym,
        WakeOutcome::AckMissedUrgency,
        &cfg,
        t.plus_secs(1),
    );
    let delta_fn = after_fp - s_asym.threshold_offset;
    assert!(((delta_fn / after_fp) - (cfg.lambda_fn / cfg.lambda_fp)).abs() < 1e-12);
}

#[test]
fn article_example_1_salience_cascade_tier0_and_tier1() {
    let cfg = CascadeConfig::default();
    let clf = DeterministicStubClassifier::new();
    let t = Timestamp::from_ymd_hms(2026, 12, 5, 10, 15, 0);

    // 1) Unchanged timer poll -> Tier 0 Drop
    let unchanged = Signal::new(
        "ex1",
        "timer-unchanged",
        "agent:main",
        "timer:inbox-poller",
        ChannelKind::ScheduledTimer,
        t,
        "Zero delta",
    )
    .with_context(KnownContext::default().with_state_unchanged(true));
    let c_unchanged = classify_signal(&unchanged, &clf, &cfg);
    assert_eq!(c_unchanged.tier, ClassificationTier::Tier0Deterministic);
    assert_eq!(
        c_unchanged.suppress_reason.as_deref(),
        Some("unchanged timer poll")
    );

    // 2) Bulk newsletter -> Tier 0 Drop
    let bulk = Signal::new(
        "ex1",
        "newsletter-1",
        "agent:main",
        "mail:digest@newsletter.example",
        ChannelKind::Email,
        t,
        "Weekly industry roundup",
    )
    .with_context(KnownContext::default().with_list_unsubscribe(true));
    let c_bulk = classify_signal(&bulk, &clf, &cfg);
    assert_eq!(c_bulk.tier, ClassificationTier::Tier0Deterministic);
    assert_eq!(
        c_bulk.suppress_reason.as_deref(),
        Some("bulk/unsubscribe header")
    );

    // 3) VIP pre-demo DM (60 min deadline) -> Tier 0: V = 19.2 * 1.50 = 28.8
    let vip = Signal::new(
        "ex1",
        "vip-demo",
        "agent:main",
        "vip:lead",
        ChannelKind::DirectMessage,
        t,
        "Check metrics before 11:15 demo",
    )
    .with_context(
        KnownContext::default()
            .with_vip(true)
            .with_valid_until(t.plus_hours(1)),
    );
    let c_vip = classify_signal(&vip, &clf, &cfg);
    assert_eq!(c_vip.tier, ClassificationTier::Tier0Deterministic);
    assert!((c_vip.hard_deadline_multiplier - 1.50).abs() < 1e-12);
    assert!((c_vip.expected_stakes - 28.8).abs() < 1e-12);
    assert!((c_vip.action_likelihood - 0.85).abs() < 1e-12);

    // 4) Ambiguous billing email -> Tier 1 escalation: V = 17.6, tau = 1800s, p = 0.90
    let billing = Signal::new(
        "ex1",
        "mail-billing",
        "agent:main",
        "mail:billing@vendor.example",
        ChannelKind::Email,
        t,
        "Overdue invoice warning: payment due before account freeze",
    );
    let c_billing = classify_signal(&billing, &clf, &cfg);
    assert_eq!(c_billing.tier, ClassificationTier::Tier1Classifier);
    assert!((c_billing.expected_stakes - 17.6).abs() < 1e-12);
    assert!((c_billing.decay_tau_secs - 1_800.0).abs() < 1e-9);
    assert!((c_billing.action_likelihood - 0.90).abs() < 1e-12);
}

#[test]
fn article_example_2_voc_daytime_vip_vs_night_defer_and_system_alert() {
    let mut engine =
        WakeEngine::with_classifier(InMemoryWakeStore::new(), DeterministicStubClassifier::new());

    // Daytime 10:15 AM VIP pre-demo DM (tokens=40_000, wakes=1):
    // V=28.8, p=0.85, tau=1800, DelayLoss=8.1639, WakeCost=2.7111, NetValue=+4.2282 -> WakeNow
    let t_day = Timestamp::from_ymd_hms(2026, 12, 5, 10, 15, 0);
    let day_rt = RuntimeState::default()
        .with_room_tokens(40_000)
        .with_wakes_this_hour(1);
    let vip_day = Signal::new(
        "ex2-day",
        "vip-1015",
        "agent:main",
        "vip:lead",
        ChannelKind::DirectMessage,
        t_day,
        "Latest p99 numbers before 11:15 demo?",
    )
    .with_context(
        KnownContext::default()
            .with_vip(true)
            .with_valid_until(t_day.plus_hours(1)),
    );
    let r_day = engine.ingest_signal(vip_day, &day_rt).expect("day vip");
    match r_day.decision {
        WakeDecision::WakeNow {
            net_value: nv,
            expected_benefit: eb,
            wake_cost: wc,
            coalesced_signals,
        } => {
            assert_eq!(coalesced_signals, 1);
            assert!((wc - 2.711_111).abs() < 1e-4);
            assert!((eb - 6.939_313).abs() < 1e-4);
            assert!((nv - 4.228_202).abs() < 1e-4);
        }
        other => panic!("expected WakeNow, got {other:?}"),
    }

    // Nighttime 02:30 AM non-deadline VIP DM (tokens=40_000, wakes=0, quiet=true until 07:00 = 16_200s):
    // V=19.2, p=0.85, tau=1800, WakeCost=14.60, NetValue=-9.9738 -> DeferUntil(07:00)
    let t_night = Timestamp::from_ymd_hms(2026, 12, 5, 2, 30, 0);
    let night_rt = RuntimeState::default()
        .with_room_tokens(40_000)
        .with_wakes_this_hour(0)
        .with_quiet_hours(true, Some(16_200));
    let vip_night = Signal::new(
        "ex2-night",
        "vip-0230",
        "agent:main",
        "vip:lead",
        ChannelKind::DirectMessage,
        t_night,
        "Please summarize yesterday's metrics for morning review",
    )
    .with_context(KnownContext::default().with_vip(true));
    let r_night = engine
        .ingest_signal(vip_night, &night_rt)
        .expect("night vip");
    match r_night.decision {
        WakeDecision::DeferUntil {
            at,
            net_value_now,
            wake_cost_now,
            ..
        } => {
            assert_eq!(at, Timestamp::from_ymd_hms(2026, 12, 5, 7, 0, 0));
            assert!((wake_cost_now - 14.60).abs() < 1e-6);
            assert!((net_value_now - (-9.973_791)).abs() < 1e-4);
        }
        other => panic!("expected DeferUntil, got {other:?}"),
    }

    // Nighttime 02:30 AM SystemAlert breaks straight through quiet hours:
    // V=30.0, p=0.95, tau=600, DelayLoss=18.9636, WakeCost=14.60, NetValue=+3.4154 -> WakeNow
    let alert_night = Signal::new(
        "ex2-alert",
        "alert-0230",
        "agent:main",
        "alert:pager",
        ChannelKind::SystemAlert,
        t_night,
        "Production gateway 5xx rate above 20%",
    );
    let r_alert = engine
        .ingest_signal(alert_night, &night_rt)
        .expect("night alert");
    match r_alert.decision {
        WakeDecision::WakeNow {
            net_value: nv,
            wake_cost: wc,
            ..
        } => {
            assert!((wc - 14.60).abs() < 1e-6);
            assert!((nv - 3.415_436).abs() < 1e-4);
        }
        other => panic!("expected WakeNow for critical night alert, got {other:?}"),
    }
}

#[test]
fn article_example_3_four_message_friend_burst_coalesces_into_one_wake() {
    let mut engine = WakeEngine::new(InMemoryWakeStore::new());
    let scope = ScopeId::new("ex3");
    let target = TargetId::new("agent:main");
    let source = SourceKey::new("chat:colleague");
    let t0 = Timestamp::from_ymd_hms(2026, 12, 5, 12, 0, 0);
    let daytime = RuntimeState::default()
        .with_room_tokens(40_000)
        .with_wakes_this_hour(1);

    let msgs = [
        ("m1", 0, "hey"),
        ("m2", 30, "quick thought on caching"),
        ("m3", 60, "saw a race in the worker pool"),
        ("m4", 90, "can we review before deploy?"),
    ];
    let expected_u = [0.779_539, 1.546_193, 2.300_176, 3.041_696];

    for (idx, (id, offset_s, body)) in msgs.iter().enumerate() {
        let receipt = engine
            .ingest_signal(
                Signal::new(
                    scope.clone(),
                    *id,
                    target.clone(),
                    source.clone(),
                    ChannelKind::DirectMessage,
                    t0.plus_secs(*offset_s),
                    *body,
                ),
                &daytime,
            )
            .expect("burst signal");

        if idx < 3 {
            match receipt.decision {
                WakeDecision::Coalesce {
                    buffered_signals,
                    accumulated_benefit,
                    wake_threshold,
                    ..
                } => {
                    assert_eq!(buffered_signals, idx + 1);
                    assert!((accumulated_benefit - expected_u[idx]).abs() < 1e-4);
                    assert!((wake_threshold - 2.711_111).abs() < 1e-4);
                    assert!(receipt.lease.is_none());
                }
                other => panic!("message {idx} expected Coalesce, got {other:?}"),
            }
        } else {
            match receipt.decision {
                WakeDecision::WakeNow {
                    expected_benefit,
                    wake_cost: wc,
                    coalesced_signals,
                    net_value: nv,
                } => {
                    assert_eq!(coalesced_signals, 4);
                    assert!((expected_benefit - expected_u[3]).abs() < 1e-4);
                    assert!((wc - 2.711_111).abs() < 1e-4);
                    assert!((nv - (3.041_696 - 2.711_111)).abs() < 1e-4);
                    let lease = receipt.lease.expect("single consolidated lease");
                    assert_eq!(lease.signal_ids.len(), 4);
                }
                other => panic!("message 4 expected WakeNow, got {other:?}"),
            }
        }
    }

    // Verify raw integrate_signal matches bucket decay invariant directly too.
    let single = integrate_signal(
        None,
        BucketContribution {
            scope,
            target,
            signal_id: SignalId::new("raw-1"),
            source,
            benefit: 0.779_539,
            expected_stakes: 5.0,
            signal_tau_secs: 1_800.0,
            received_at: t0,
        },
        &BucketConfig::default(),
    );
    assert!((single.potential - 0.779_539).abs() < 1e-5);
}

#[test]
fn article_example_4_online_noreply_calibration_and_safety_floor() {
    let mut engine = WakeEngine::new(InMemoryWakeStore::new());
    let scope = ScopeId::new("ex4");
    let target = TargetId::new("agent:main");
    let timer_source = SourceKey::new("timer:inbox-poller");
    let daytime = RuntimeState::default()
        .with_room_tokens(40_000)
        .with_wakes_this_hour(1);
    let t0 = Timestamp::from_ymd_hms(2026, 12, 5, 16, 0, 0);

    // Poll 1 wakes immediately at prior p = 0.50 (2.9195 >= 2.7111).
    let r1 = engine
        .ingest_signal(
            Signal::new(
                scope.clone(),
                "poll-1",
                target.clone(),
                timer_source.clone(),
                ChannelKind::ScheduledTimer,
                t0,
                "Queue depth changed slightly",
            ),
            &daytime,
        )
        .expect("poll 1");
    assert!((r1.effective_p - 0.50).abs() < 1e-12);
    let l1 = r1.lease.expect("poll 1 wakes initially");
    engine
        .claim_lease(&scope, &l1.lease_id, t0.plus_secs(1), None)
        .expect("claim 1");
    let c1 = engine
        .commit_outcome(
            &scope,
            &l1.lease_id,
            WakeOutcome::AckNoReply,
            t0.plus_secs(5),
        )
        .expect("commit 1");
    assert!((c1.updated_sources[0].posterior_p() - 0.40).abs() < 1e-12);
    assert!((c1.updated_sources[0].threshold_offset - 0.25).abs() < 1e-12);

    // Poll 2 at p = 0.40, offset = +0.25 no longer wakes immediately!
    let r2 = engine
        .ingest_signal(
            Signal::new(
                scope.clone(),
                "poll-2",
                target.clone(),
                timer_source.clone(),
                ChannelKind::ScheduledTimer,
                t0.plus_minutes(30),
                "Queue depth changed slightly again",
            ),
            &daytime,
        )
        .expect("poll 2");
    assert!(matches!(r2.decision, WakeDecision::Coalesce { .. }));
    assert!((r2.effective_p - 0.40).abs() < 1e-12);

    // Drive 7 more NO_REPLY outcomes to hit no_reply = 8 (p = 2/12 = 0.1667, theta = +2.00).
    let mut stats = engine
        .source_stats(&scope, &timer_source)
        .expect("get stats")
        .expect("present");
    let cal_cfg = CalibrationConfig::default();
    for step in 1..=7 {
        record_outcome(
            &mut stats,
            WakeOutcome::AckNoReply,
            &cal_cfg,
            t0.plus_minutes(30 + step),
        );
        if step == 5 {
            assert!((stats.posterior_p() - 0.20).abs() < 1e-12);
        }
    }
    assert!((stats.posterior_p() - (2.0 / 12.0)).abs() < 1e-12);
    assert!((stats.threshold_offset - 2.00).abs() < 1e-12);
    engine
        .store_mut()
        .upsert_source_stats(stats)
        .expect("save stats");

    // Missed urgency slashes theta from +2.00 down to +0.75 (5x faster than a single NO_REPLY).
    let after_fn = engine
        .record_missed_urgency(&scope, &timer_source, t0.plus_hours(2))
        .expect("record missed urgency");
    assert!((after_fn.threshold_offset - 0.75).abs() < 1e-12);

    // Safety floor protects high-stakes RevisionInvalidation (V = 21.0 >= 15.0) from prior damping.
    let crit = engine
        .ingest_signal(
            Signal::new(
                scope,
                "rev-inv-1",
                target,
                timer_source,
                ChannelKind::RevisionInvalidation,
                t0.plus_hours(3),
                "Upstream deployment slot superseded",
            ),
            &daytime,
        )
        .expect("rev inv");
    assert!(crit.safety_floor_applied);
    assert!((crit.effective_p - 0.50).abs() < 1e-12);
    assert!(crit.threshold_offset.abs() < 1e-12);
    let safe_check = effective_parameters(&after_fn, 21.0, &cal_cfg);
    assert!(safe_check.safety_floor_applied);
}

#[test]
fn article_example_5_durable_lease_lifecycle_and_crash_replay() {
    let mut engine = WakeEngine::new(InMemoryWakeStore::new());
    let scope = ScopeId::new("ex5");
    let t0 = Timestamp::from_ymd_hms(2026, 12, 5, 21, 0, 0);

    let r = engine
        .ingest_signal(
            Signal::new(
                scope.clone(),
                "crit-alert-1",
                "agent:main",
                "alert:pager",
                ChannelKind::SystemAlert,
                t0,
                "Primary database failover detected",
            ),
            &RuntimeState::default().with_room_tokens(40_000),
        )
        .expect("ingest alert");
    let lease = r.lease.expect("lease");
    let expected_key = derive_idempotency_key(
        &scope,
        &TargetId::new("agent:main"),
        &[SignalId::new("crit-alert-1")],
    );
    assert_eq!(lease.idempotency_key, expected_key);
    assert_eq!(lease.status, LeaseStatus::Pending);

    // Worker A claims with 300s TTL (expires at 21:05:00) and then hangs/crashes.
    let a = engine
        .claim_lease(&scope, &lease.lease_id, t0, Some(300))
        .expect("worker A claim");
    assert_eq!(a.attempt, 1);
    assert_eq!(a.expires_at, Some(t0.plus_secs(300)));

    // Stale Worker A wakes up at 21:06:00 and tries to commit -> fenced with LeaseExpired!
    let stale_err = engine.commit_outcome(
        &scope,
        &lease.lease_id,
        WakeOutcome::AckActed,
        t0.plus_secs(360),
    );
    assert!(matches!(
        stale_err,
        Err(WakeError::Store(StoreError::LeaseExpired { .. }))
    ));

    // Supervisor runs reclaim_expired -> returns lease to Pending with idempotency_key intact.
    let reclaimed = engine
        .reclaim_expired(&scope, t0.plus_secs(360))
        .expect("reclaim");
    assert_eq!(reclaimed.len(), 1);
    assert_eq!(reclaimed[0].status, LeaseStatus::Pending);
    assert_eq!(reclaimed[0].idempotency_key, expected_key);

    // Worker B claims and commits within TTL -> attempt = 2, identical idempotency_key.
    let b = engine
        .claim_lease(&scope, &lease.lease_id, t0.plus_secs(365), Some(300))
        .expect("worker B claim");
    assert_eq!(b.attempt, 2);
    assert_eq!(b.idempotency_key, expected_key);

    let done = engine
        .commit_outcome(
            &scope,
            &lease.lease_id,
            WakeOutcome::AckActed,
            t0.plus_secs(380),
        )
        .expect("worker B commit");
    assert_eq!(done.lease.status, LeaseStatus::Completed);
    assert_eq!(done.lease.outcome, Some(WakeOutcome::AckActed));
}
