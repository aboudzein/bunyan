//! Domain-neutral 24-hour attention simulation demonstrating every layer of
//! `bunyan-wake` end to end:
//!
//! 1. 02:30 AM quiet-hours VIP DM -> `DeferUntil(07:00)` + 07:00 `poll_due` flush
//! 2. 09:00 AM newsletter with `List-Unsubscribe` -> Tier 0 `Drop`
//! 3. 10:15 AM VIP pre-demo DM (60m deadline) -> immediate `WakeNow`
//! 4. 12:00 PM 4-message colleague burst -> 3 `Coalesce` + 4th fires 1 `WakeNow`
//! 5. 15:00 PM unknown billing urgency email -> Tier 1 escalation -> `WakeNow`
//! 6. 16:00–20:00 PM timer polls -> unchanged `Drop` + `NO_REPLY` online calibration
//!    + `AckMissedUrgency` fast recovery + high-stakes safety floor
//! 7. 21:00 PM critical alert -> Worker A crash -> TTL expiry -> Worker B replay

use bunyan_wake::{
    ChannelKind, DeterministicStubClassifier, InMemoryWakeStore, KnownContext, RuntimeState,
    ScopeId, Signal, SourceKey, TargetId, Timestamp, WakeDecision, WakeEngine, WakeOutcome,
};

fn daytime_runtime() -> RuntimeState {
    RuntimeState::default()
        .with_room_tokens(40_000)
        .with_wakes_this_hour(1)
}

fn step_night_and_morning(
    engine: &mut WakeEngine<InMemoryWakeStore, DeterministicStubClassifier>,
    scope: &ScopeId,
    target: &TargetId,
) {
    let t_night = Timestamp::from_ymd_hms(2026, 12, 5, 2, 30, 0);
    let night_rt = RuntimeState::default()
        .with_room_tokens(40_000)
        .with_quiet_hours(true, Some(16_200));

    let night_vip = Signal::new(
        scope.clone(),
        "sig-0230-vip",
        target.clone(),
        "vip:lead",
        ChannelKind::DirectMessage,
        t_night,
        "Morning architecture review agenda",
    )
    .with_context(KnownContext::default().with_vip(true));

    let r_night = engine
        .ingest_signal(night_vip, &night_rt)
        .expect("ingest night vip");
    println!("[02:30] VIP DM (quiet hours) -> {:?}", r_night.decision);

    let t_morning = Timestamp::from_ymd_hms(2026, 12, 5, 7, 0, 0);
    let morning_leases = engine.poll_due(scope, t_morning).expect("poll 07:00");
    println!(
        "[07:00] poll_due flushed {} deferred lease(s): {} (signals={})",
        morning_leases.len(),
        morning_leases[0].lease_id,
        morning_leases[0].signal_ids.len()
    );
    let claimed = engine
        .claim_lease(scope, &morning_leases[0].lease_id, t_morning, None)
        .expect("claim morning");
    engine
        .commit_outcome(
            scope,
            &claimed.lease_id,
            WakeOutcome::AckActed,
            t_morning.plus_secs(20),
        )
        .expect("commit morning");

    let t_news = Timestamp::from_ymd_hms(2026, 12, 5, 9, 0, 0);
    let newsletter = Signal::new(
        scope.clone(),
        "sig-0900-news",
        target.clone(),
        "mail:digest@newsletter.example",
        ChannelKind::Email,
        t_news,
        "Weekly ecosystem digest #148",
    )
    .with_context(KnownContext::default().with_list_unsubscribe(true));
    let r_news = engine
        .ingest_signal(newsletter, &daytime_runtime())
        .expect("ingest newsletter");
    println!("[09:00] Bulk newsletter -> {:?}", r_news.decision);
}

fn step_vip_deadline_and_burst(
    engine: &mut WakeEngine<InMemoryWakeStore, DeterministicStubClassifier>,
    scope: &ScopeId,
    target: &TargetId,
) {
    let rt = daytime_runtime();
    let t_demo = Timestamp::from_ymd_hms(2026, 12, 5, 10, 15, 0);
    let vip_demo = Signal::new(
        scope.clone(),
        "sig-1015-vip",
        target.clone(),
        "vip:lead",
        ChannelKind::DirectMessage,
        t_demo,
        "Need p99 benchmark numbers before 11:15 client demo",
    )
    .with_context(
        KnownContext::default()
            .with_vip(true)
            .with_valid_until(t_demo.plus_hours(1)),
    );
    let r_demo = engine.ingest_signal(vip_demo, &rt).expect("ingest 10:15");
    println!(
        "[10:15] VIP pre-demo DM (V={:.2}, calibrated p={:.2}) -> {:?}",
        r_demo.classification.expected_stakes, r_demo.effective_p, r_demo.decision
    );
    let l_demo = r_demo.lease.expect("demo lease");
    engine
        .claim_lease(scope, &l_demo.lease_id, t_demo.plus_secs(1), None)
        .expect("claim demo");
    engine
        .commit_outcome(
            scope,
            &l_demo.lease_id,
            WakeOutcome::AckActed,
            t_demo.plus_secs(30),
        )
        .expect("commit demo");

    let t_burst = Timestamp::from_ymd_hms(2026, 12, 5, 12, 0, 0);
    let burst = [
        ("sig-1200-1", 0, "hey"),
        ("sig-1200-2", 30, "quick thought on worker queue"),
        ("sig-1200-3", 60, "saw latency spike on staging"),
        ("sig-1200-4", 90, "can we inspect before the 13:00 sync?"),
    ];
    for (id, dt_s, body) in burst {
        let ts = t_burst.plus_secs(dt_s);
        let r = engine
            .ingest_signal(
                Signal::new(
                    scope.clone(),
                    id,
                    target.clone(),
                    "chat:colleague",
                    ChannelKind::DirectMessage,
                    ts,
                    body,
                ),
                &rt,
            )
            .expect("burst");
        match &r.decision {
            WakeDecision::Coalesce {
                buffered_signals,
                accumulated_benefit,
                wake_threshold,
                ..
            } => println!(
                "[{ts}] Colleague fragment '{id}' -> Coalesce (n={buffered_signals}, U={accumulated_benefit:.4} < {wake_threshold:.4})"
            ),
            WakeDecision::WakeNow {
                coalesced_signals,
                expected_benefit,
                wake_cost,
                ..
            } => {
                let lease = r.lease.as_ref().expect("burst lease");
                println!(
                    "[{ts}] Colleague fragment '{id}' -> WakeNow! Fired 1 lease ({}) for {coalesced_signals} signals (U={expected_benefit:.4} >= {wake_cost:.4})",
                    lease.lease_id
                );
            }
            other => println!("[{ts}] Unexpected decision: {other:?}"),
        }
    }
}

fn step_tier1_billing(
    engine: &mut WakeEngine<InMemoryWakeStore, DeterministicStubClassifier>,
    scope: &ScopeId,
    target: &TargetId,
) {
    let t_mail = Timestamp::from_ymd_hms(2026, 12, 5, 15, 0, 0);
    let mail = Signal::new(
        scope.clone(),
        "sig-1500-billing",
        target.clone(),
        "mail:billing@vendor.example",
        ChannelKind::Email,
        t_mail,
        "Overdue invoice warning: immediate payment needed to avoid service hold",
    );
    let r_mail = engine
        .ingest_signal(mail, &daytime_runtime())
        .expect("tier1 mail");
    println!(
        "[15:00] Unknown billing email (tier={:?}, V={:.2}, tau={:.0}s) -> {:?}",
        r_mail.classification.tier,
        r_mail.classification.expected_stakes,
        r_mail.classification.decay_tau_secs,
        r_mail.decision
    );
}

fn step_calibration_loop(
    engine: &mut WakeEngine<InMemoryWakeStore, DeterministicStubClassifier>,
    scope: &ScopeId,
    target: &TargetId,
) {
    let rt = daytime_runtime();
    let t_timer = Timestamp::from_ymd_hms(2026, 12, 5, 16, 0, 0);
    let unchanged = Signal::new(
        scope.clone(),
        "sig-1600-poll0",
        target.clone(),
        "timer:inbox-poller",
        ChannelKind::ScheduledTimer,
        t_timer,
        "Polled inbox hash: unchanged",
    )
    .with_context(KnownContext::default().with_state_unchanged(true));
    let r_unchanged = engine.ingest_signal(unchanged, &rt).expect("unchanged");
    println!("[16:00] Unchanged timer poll -> {:?}", r_unchanged.decision);

    let poll_1 = Signal::new(
        scope.clone(),
        "sig-1605-poll1",
        target.clone(),
        "timer:inbox-poller",
        ChannelKind::ScheduledTimer,
        t_timer.plus_minutes(5),
        "Queue count changed from 2 to 3",
    );
    let r_p1 = engine.ingest_signal(poll_1, &rt).expect("poll 1");
    println!(
        "[16:05] Changed timer poll #1 (p={:.2}) -> {:?}",
        r_p1.effective_p, r_p1.decision
    );
    if let Some(l) = r_p1.lease {
        engine
            .claim_lease(scope, &l.lease_id, t_timer.plus_minutes(5), None)
            .expect("claim poll 1");
        let com = engine
            .commit_outcome(
                scope,
                &l.lease_id,
                WakeOutcome::AckNoReply,
                t_timer.plus_minutes(6),
            )
            .expect("commit no_reply");
        println!(
            "[16:06] Agent returned NO_REPLY -> calibrated p={:.4}, theta_offset=+{:.2}",
            com.updated_sources[0].posterior_p(),
            com.updated_sources[0].threshold_offset
        );
    }

    let timer_src = SourceKey::new("timer:inbox-poller");
    let poll_2 = Signal::new(
        scope.clone(),
        "sig-1635-poll2",
        target.clone(),
        timer_src.clone(),
        ChannelKind::ScheduledTimer,
        t_timer.plus_minutes(35),
        "Queue count changed from 3 to 4",
    );
    let r_p2 = engine.ingest_signal(poll_2, &rt).expect("poll 2");
    println!(
        "[16:35] Changed timer poll #2 (p={:.4}, offset=+{:.2}) -> {:?}",
        r_p2.effective_p, r_p2.threshold_offset, r_p2.decision
    );

    let due_timers = engine
        .poll_due(scope, t_timer.plus_minutes(50))
        .expect("flush timer bucket");
    if let Some(tl) = due_timers.first() {
        engine
            .claim_lease(scope, &tl.lease_id, t_timer.plus_minutes(50), None)
            .expect("claim flushed timer");
        let after_2 = engine
            .commit_outcome(
                scope,
                &tl.lease_id,
                WakeOutcome::AckNoReply,
                t_timer.plus_minutes(51),
            )
            .expect("commit flushed no_reply");
        println!(
            "[16:50] Max-wait flushed {} -> another NO_REPLY dropped p={:.4}, theta_offset=+{:.2}",
            tl.lease_id,
            after_2.updated_sources[0].posterior_p(),
            after_2.updated_sources[0].threshold_offset
        );
    }

    let after_missed = engine
        .record_missed_urgency(scope, &timer_src, t_timer.plus_hours(2))
        .expect("missed urgency");
    println!(
        "[18:00] Reported AckMissedUrgency -> asymmetric recovery pulled theta_offset to {:.2}",
        after_missed.threshold_offset
    );
}

fn step_crash_recovery(
    engine: &mut WakeEngine<InMemoryWakeStore, DeterministicStubClassifier>,
    scope: &ScopeId,
    target: &TargetId,
) {
    let t_crash = Timestamp::from_ymd_hms(2026, 12, 5, 21, 0, 0);
    let crit = Signal::new(
        scope.clone(),
        "sig-2100-alert",
        target.clone(),
        "alert:pager",
        ChannelKind::SystemAlert,
        t_crash,
        "Primary gateway failover triggered",
    );
    let r_crit = engine
        .ingest_signal(crit, &daytime_runtime())
        .expect("ingest critical");
    let lease = r_crit.lease.expect("critical lease");

    let w_a = engine
        .claim_lease(scope, &lease.lease_id, t_crash, Some(300))
        .expect("worker A claim");
    println!(
        "[21:00] Worker A claimed {} (attempt={}, idempotency_key={}, expires_at={})",
        w_a.lease_id,
        w_a.attempt,
        w_a.idempotency_key,
        w_a.expires_at.expect("ttl")
    );

    let late = engine.commit_outcome(
        scope,
        &lease.lease_id,
        WakeOutcome::AckActed,
        t_crash.plus_secs(360),
    );
    println!(
        "[21:06] Late commit from stalled Worker A -> Err({:?})",
        late.unwrap_err()
    );

    let reclaimed = engine
        .reclaim_expired(scope, t_crash.plus_secs(360))
        .expect("reclaim");
    let w_b = engine
        .claim_lease(
            scope,
            &reclaimed[0].lease_id,
            t_crash.plus_secs(365),
            Some(300),
        )
        .expect("worker B claim");
    let done = engine
        .commit_outcome(
            scope,
            &w_b.lease_id,
            WakeOutcome::AckActed,
            t_crash.plus_secs(380),
        )
        .expect("worker B commit");
    println!(
        "[21:06] Worker B reclaimed & completed {} (attempt={}, same_idempotency_key={}, outcome={:?})",
        done.lease.lease_id,
        done.lease.attempt,
        done.lease.idempotency_key == w_a.idempotency_key,
        done.lease.outcome.expect("outcome")
    );
}

fn main() {
    println!("========================================================================");
    println!("  bunyan-wake :: 24-Hour Salience Cascade & Value-of-Computation Tour");
    println!("========================================================================\n");

    let scope = ScopeId::new("ops-day");
    let target = TargetId::new("agent:main");
    let mut engine =
        WakeEngine::with_classifier(InMemoryWakeStore::new(), DeterministicStubClassifier::new());

    step_night_and_morning(&mut engine, &scope, &target);
    println!();
    step_vip_deadline_and_burst(&mut engine, &scope, &target);
    println!();
    step_tier1_billing(&mut engine, &scope, &target);
    step_calibration_loop(&mut engine, &scope, &target);
    println!();
    step_crash_recovery(&mut engine, &scope, &target);
}
