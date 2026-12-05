//! Formal mathematical invariants, AGM/entrenchment rules, bi-temporal slice
//! consistency, Doyle TMS cascade properties, and verified worked examples from
//! the companion article for `bunyan-revision`.

use std::collections::BTreeSet;

use bunyan_revision::{
    Authority, Claim, ClaimId, Dependency, DependentId, InMemoryRevisionStore, RevisionEngine,
    RevisionError, RevisionOutcome, RevisionPolicy, RevisionStore, ScopeId, SlotKey, SourceRef,
    Timestamp, TransitionReason, combine_confidence, has_dependency_cycle, parse_timestamp,
};

fn assert_approx(a: f64, b: f64, eps: f64) {
    assert!((a - b).abs() <= eps, "expected {a} ~= {b} within {eps}");
}

#[test]
fn functional_slot_never_exceeds_one_active_claim_and_preserves_audit_history() {
    let scope = ScopeId::new("inv-functional");
    let slot = SlotKey::functional(scope.clone(), "service:api", "primary_region");
    let t0 = Timestamp::from_ymd(2026, 12, 1);

    let mut engine = RevisionEngine::with_defaults(InMemoryRevisionStore::new());
    let mut prev_total_claims = 0usize;

    let steps = [
        ("c1", "eu-west-1", 0, Authority::Reported, 0.7),
        ("c2", "eu-west-1", 1, Authority::Observed, 0.8), // Reinforces c1
        ("c3", "us-east-1", 2, Authority::Observed, 0.9), // Supersedes c1
        ("c4", "ap-south-1", 2, Authority::Observed, 0.85), // Same valid_from & authority -> Contested!
        ("c5", "us-east-1", 3, Authority::Authoritative, 0.99), // Resolves conflict + supersedes c3/c4
        ("c6", "bogus-region", 4, Authority::Inferred, 0.95),   // RejectedByEntrenchment
    ];

    for (id, val, day, auth, conf) in steps {
        let valid_from = t0.plus_days(day);
        let recorded_at = t0.plus_days(day).plus_hours(1);
        engine
            .assert_claim(
                Claim::new(id, slot.clone(), val, valid_from, recorded_at, auth)
                    .with_confidence(conf),
            )
            .expect("assert step");

        // Invariant 1: Non-destructive audit trail (claim count never shrinks).
        let all_claims = engine.store().list_claims(&scope).expect("list all claims");
        assert!(all_claims.len() >= prev_total_claims);
        prev_total_claims = all_claims.len();

        // Invariant 2: At any instant in valid time, a Functional slot has at most 1 Active claim.
        for probe_day in 0..=6 {
            let active = engine
                .active_beliefs(&scope, t0.plus_days(probe_day))
                .expect("active query");
            assert!(
                active.len() <= 1,
                "functional slot held {} active claims on day {probe_day}: {active:?}",
                active.len()
            );
        }
    }

    // Verify final active value is us-east-1 (from c5), not bogus-region (from c6).
    let live = engine
        .active_beliefs(&scope, t0.plus_days(5))
        .expect("final live");
    assert_eq!(live.len(), 1);
    assert_eq!(live[0].id, ClaimId::new("c5"));
    assert_eq!(live[0].value, "us-east-1");
}

#[test]
fn set_valued_slot_allows_concurrent_distinct_values_and_reinforces_duplicates() {
    let scope = ScopeId::new("set-slot");
    let slot = SlotKey::set_valued(scope.clone(), "repo:bunyan", "supported_targets");
    let t0 = Timestamp::from_ymd(2026, 12, 1);

    let mut engine = RevisionEngine::with_defaults(InMemoryRevisionStore::new());

    let r1 = engine
        .assert_claim(
            Claim::new(
                "t-linux",
                slot.clone(),
                "x86_64-unknown-linux-gnu",
                t0,
                t0,
                Authority::Observed,
            )
            .with_confidence(0.75)
            .with_source(SourceRef::new("ci://linux-job-1")),
        )
        .expect("linux target");
    assert!(matches!(r1.outcome, RevisionOutcome::Expanded { .. }));

    let r2 = engine
        .assert_claim(
            Claim::new(
                "t-macos",
                slot.clone(),
                "aarch64-apple-darwin",
                t0,
                t0,
                Authority::Observed,
            )
            .with_confidence(0.85),
        )
        .expect("macos target");
    assert!(matches!(r2.outcome, RevisionOutcome::Expanded { .. }));

    // Corroborate linux target from second independent build.
    let r3 = engine
        .assert_claim(
            Claim::new(
                "t-linux-2",
                slot,
                "x86_64-unknown-linux-gnu",
                t0.plus_days(1),
                t0.plus_days(1),
                Authority::Authoritative,
            )
            .with_confidence(0.80)
            .with_source(SourceRef::new("ci://linux-release-check")),
        )
        .expect("reinforce linux");
    assert!(matches!(
        r3.outcome,
        RevisionOutcome::Reinforced {
            ref claim_id,
            ..
        } if claim_id == &ClaimId::new("t-linux")
    ));

    let active = engine
        .active_beliefs(&scope, t0.plus_days(2))
        .expect("active");
    assert_eq!(active.len(), 2);
    let linux = active
        .iter()
        .find(|c| c.id == ClaimId::new("t-linux"))
        .expect("linux active");
    assert_approx(linux.confidence, combine_confidence(0.75, 0.80), 1e-12);
    assert_eq!(linux.authority, Authority::Authoritative);
    assert_eq!(linux.sources.len(), 2);
}

#[test]
fn noisy_or_corroboration_is_monotonic_commutative_and_bounded() {
    for (a, b) in [(0.0, 0.5), (0.6, 0.7), (0.8, 0.9), (1.0, 0.4), (0.99, 0.99)] {
        let ab = combine_confidence(a, b);
        let ba = combine_confidence(b, a);
        assert_approx(ab, ba, 1e-12);
        assert!((0.0..=1.0).contains(&ab));
        assert!(ab >= a && ab >= b);
    }
}

#[expect(clippy::too_many_lines)]
#[test]
fn bitemporal_replay_distinguishes_historical_succession_retroactive_correction_retraction_and_expiry()
 {
    let scope = ScopeId::new("bitemporal");
    let t1 = Timestamp::from_ymd(2026, 12, 1); // Mon
    let t2 = Timestamp::from_ymd(2026, 12, 2); // Tue
    let t3 = Timestamp::from_ymd(2026, 12, 3); // Wed
    let t4 = Timestamp::from_ymd(2026, 12, 4); // Thu
    let t5 = Timestamp::from_ymd(2026, 12, 5); // Fri

    let mut engine = RevisionEngine::with_defaults(InMemoryRevisionStore::new());

    // 1. Historical succession on release slot: v0.9 valid [t1, t3), superseded at t3 by v0.10.
    let rel_slot = SlotKey::functional(scope.clone(), "repo:bunyan", "latest_release");
    engine
        .assert_claim(Claim::new(
            "rel-09",
            rel_slot.clone(),
            "v0.9.0",
            t1,
            t1,
            Authority::Observed,
        ))
        .expect("rel-09");
    engine
        .assert_claim(Claim::new(
            "rel-10",
            rel_slot,
            "v0.10.0",
            t3,
            t3,
            Authority::Observed,
        ))
        .expect("rel-10");

    // 2. Retroactive correction on owner slot: recorded on t1 ("alice"), corrected on t4 for valid_from t1 ("bob").
    let owner_slot = SlotKey::functional(scope.clone(), "service:auth", "oncall");
    engine
        .assert_claim(Claim::new(
            "oncall-1",
            owner_slot.clone(),
            "alice",
            t1,
            t1,
            Authority::Reported,
        ))
        .expect("oncall-1");
    engine
        .assert_claim(Claim::new(
            "oncall-2",
            owner_slot,
            "bob",
            t1,
            t4,
            Authority::Authoritative,
        ))
        .expect("oncall-2");

    // 3. Finite-valid-until claim that expires at t4, and retracted claim.
    let lease_slot = SlotKey::functional(scope.clone(), "node:edge-1", "lease_holder");
    engine
        .assert_claim(
            Claim::new(
                "lease-1",
                lease_slot,
                "worker-a",
                t1,
                t1,
                Authority::Observed,
            )
            .with_valid_until(t4),
        )
        .expect("lease-1");
    engine.expire_as_of(&scope, t4).expect("expire sweep");

    let flag_slot = SlotKey::functional(scope.clone(), "flag:canary", "enabled");
    engine
        .assert_claim(Claim::new(
            "flag-1",
            flag_slot,
            "true",
            t1,
            t1,
            Authority::Reported,
        ))
        .expect("flag-1");
    engine
        .retract_claim(
            &scope,
            &ClaimId::new("flag-1"),
            t3,
            Some("false alarm".to_owned()),
        )
        .expect("retract");

    // Replay on Tuesday (valid_at = t2, recorded_at = t2):
    // System still believed: rel=v0.9.0, oncall=alice, lease=worker-a, flag=true.
    let tue_beliefs = engine
        .as_of_bitemporal(&scope, t2, t2)
        .expect("tue bitemporal");
    let tue_vals: Vec<(&str, &str)> = tue_beliefs
        .iter()
        .map(|c| (c.slot.attribute.as_str(), c.value.as_str()))
        .collect();
    assert_eq!(
        tue_vals,
        vec![
            ("enabled", "true"),
            ("lease_holder", "worker-a"),
            ("latest_release", "v0.9.0"),
            ("oncall", "alice"),
        ]
    );

    // Query world at t2 with latest transaction knowledge (t5):
    // - latest_release at t2 WAS v0.9.0
    // - lease_holder at t2 WAS worker-a (even though it later expired at t4)
    // - oncall at t2 was retroactively corrected to bob (alice collapsed to empty!)
    // - enabled flag was retracted so it never appears
    let latest_at_t2 = engine.as_of_valid_time(&scope, t2).expect("valid_time t2");
    let bitemp_at_t5 = engine
        .as_of_bitemporal(&scope, t2, t5)
        .expect("bitemporal t5");
    assert_eq!(latest_at_t2, bitemp_at_t5);

    let corrected_vals: Vec<(&str, &str)> = latest_at_t2
        .iter()
        .map(|c| (c.slot.attribute.as_str(), c.value.as_str()))
        .collect();
    assert_eq!(
        corrected_vals,
        vec![
            ("lease_holder", "worker-a"),
            ("latest_release", "v0.9.0"),
            ("oncall", "bob"),
        ]
    );
}

#[expect(clippy::too_many_lines)]
#[test]
fn tms_cascade_handles_multi_hop_dags_cycles_and_idempotent_outbox_receipts() {
    let scope = ScopeId::new("tms");
    let slot = SlotKey::functional(scope.clone(), "cluster:prod", "db_endpoint");
    let t0 = Timestamp::from_ymd(2026, 12, 1);

    let mut engine = RevisionEngine::with_defaults(InMemoryRevisionStore::new());
    engine
        .assert_claim(Claim::new(
            "db-v1",
            slot.clone(),
            "pg-primary-a.internal",
            t0,
            t0,
            Authority::Observed,
        ))
        .expect("db-v1");

    // Multi-hop graph WITH an intentional cycle (B <-> C) and a self-reference on D:
    // db-v1 -> DepA -> DepB -> DepC -> DepB (cycle)
    engine
        .register_dependency(Dependency::new(
            scope.clone(),
            "DepA",
            "pool",
            "Connection Pool Config",
            vec![ClaimId::new("db-v1")],
            t0,
        ))
        .expect("DepA");
    engine
        .register_dependency(
            Dependency::new(
                scope.clone(),
                "DepB",
                "service",
                "API Read Replica Router",
                vec![],
                t0,
            )
            .with_upstream_dependents(["DepA", "DepC"]),
        )
        .expect("DepB");
    engine
        .register_dependency(
            Dependency::new(
                scope.clone(),
                "DepC",
                "report",
                "Health Dashboard Cache",
                vec![],
                t0,
            )
            .with_upstream_dependents(["DepB"]),
        )
        .expect("DepC");

    assert!(has_dependency_cycle(
        &engine.store().list_dependencies(&scope).expect("deps")
    ));

    // Supersede db-v1 -> must terminate, emit each dependent once with exact depth & via_dependent.
    let receipt = engine
        .assert_claim(Claim::new(
            "db-v2",
            slot,
            "pg-primary-b.internal",
            t0.plus_hours(4),
            t0.plus_hours(4),
            Authority::Observed,
        ))
        .expect("db-v2");

    assert_eq!(receipt.invalidation_events.len(), 3);
    assert_eq!(
        receipt.invalidation_events[0].dependent_id,
        DependentId::new("DepA")
    );
    assert_eq!(receipt.invalidation_events[0].propagation_depth, 0);
    assert_eq!(receipt.invalidation_events[0].via_dependent, None);
    assert_eq!(
        receipt.invalidation_events[0].superseded_by,
        Some(ClaimId::new("db-v2"))
    );

    assert_eq!(
        receipt.invalidation_events[1].dependent_id,
        DependentId::new("DepB")
    );
    assert_eq!(receipt.invalidation_events[1].propagation_depth, 1);
    assert_eq!(
        receipt.invalidation_events[1].via_dependent,
        Some(DependentId::new("DepA"))
    );

    assert_eq!(
        receipt.invalidation_events[2].dependent_id,
        DependentId::new("DepC")
    );
    assert_eq!(receipt.invalidation_events[2].propagation_depth, 2);
    assert_eq!(
        receipt.invalidation_events[2].via_dependent,
        Some(DependentId::new("DepB"))
    );

    // Re-appending the exact same outbox events must insert 0 duplicates.
    let inserted_again = engine
        .store_mut()
        .append_invalidation_events(&receipt.invalidation_events)
        .expect("idempotent append");
    assert_eq!(inserted_again, 0);
    assert_eq!(
        engine
            .invalidation_events(&scope)
            .expect("list events")
            .len(),
        3
    );

    // Stale dependents query matches the 3 affected dependents.
    let stale = engine.stale_dependents(&scope).expect("stale");
    assert_eq!(stale.len(), 3);
}

#[test]
fn conflict_creation_retraction_auto_resolution_and_adjudication() {
    let scope = ScopeId::new("conflicts");
    let slot = SlotKey::functional(scope.clone(), "repo:bunyan", "latest_release");
    let t0 = Timestamp::from_ymd(2026, 12, 1);

    let mut engine = RevisionEngine::new(
        InMemoryRevisionStore::new(),
        RevisionPolicy {
            allow_equal_authority_succession: true,
            min_succession_gap_secs: 60,
        },
    );

    // Two concurrent Observed claims within 30s (< min_succession_gap_secs) -> Contested!
    engine
        .assert_claim(Claim::new(
            "c-a",
            slot.clone(),
            "v0.9.0",
            t0,
            t0,
            Authority::Observed,
        ))
        .expect("c-a");
    let r2 = engine
        .assert_claim(Claim::new(
            "c-b",
            slot.clone(),
            "v0.9.1",
            t0.plus_secs(30),
            t0.plus_secs(30),
            Authority::Observed,
        ))
        .expect("c-b");

    let conflict_id = match &r2.outcome {
        RevisionOutcome::Contested { conflict_id, .. } => conflict_id.clone(),
        other => panic!("expected Contested outcome, got {other:?}"),
    };
    assert_eq!(engine.open_conflicts(&scope).expect("open").len(), 1);
    assert_eq!(
        engine
            .active_beliefs(&scope, t0.plus_hours(1))
            .expect("active"),
        []
    );

    // Register a dependent on c-a while contested, then resolve in favor of c-b.
    engine
        .register_dependency(Dependency::new(
            scope.clone(),
            "StageUpload(v0.9.0)",
            "artifact",
            "Upload v0.9.0",
            vec![ClaimId::new("c-a")],
            t0.plus_secs(40),
        ))
        .expect("dep");

    let resolved = engine
        .resolve_conflict(
            &scope,
            &conflict_id,
            &ClaimId::new("c-b"),
            t0.plus_secs(120),
            Some("Verified tag checksum points to v0.9.1".to_owned()),
        )
        .expect("resolve");
    assert!(matches!(
        resolved.outcome,
        RevisionOutcome::ConflictResolved { .. }
    ));
    assert_eq!(resolved.invalidation_events.len(), 1);
    assert_eq!(
        resolved.invalidation_events[0].reason,
        TransitionReason::ConflictLost
    );
    assert_eq!(
        resolved.invalidation_events[0].superseded_by,
        Some(ClaimId::new("c-b"))
    );

    let active = engine
        .active_beliefs(&scope, t0.plus_hours(1))
        .expect("active");
    assert_eq!(active.len(), 1);
    assert_eq!(active[0].id, ClaimId::new("c-b"));

    // Cardinality mismatch & duplicate claim IDs must fail cleanly.
    let dup = engine.assert_claim(Claim::new(
        "c-b",
        slot.clone(),
        "v0.9.1",
        t0,
        t0,
        Authority::Observed,
    ));
    assert!(matches!(dup, Err(RevisionError::DuplicateClaimId { .. })));

    let wrong_card = engine.assert_claim(Claim::new(
        "c-wrong-card",
        SlotKey::set_valued(scope, "repo:bunyan", "latest_release"),
        "v0.9.2",
        t0,
        t0,
        Authority::Observed,
    ));
    assert!(matches!(
        wrong_card,
        Err(RevisionError::CardinalityMismatch { .. })
    ));
}

#[expect(clippy::too_many_lines)]
#[test]
fn article_worked_examples_match_exact_outputs() {
    // 1. Worked Example — Functional Slot Revision & Noisy-OR Corroboration:
    //    - t0 = 2026-12-01T09:00:00Z: c1 ("v0.9.0", Observed, conf=0.70)
    //    - t1 = 2026-12-01T10:00:00Z: c2 ("v0.9.0", Observed, conf=0.60) -> Reinforced conf = 0.88
    //    - t2 = 2026-12-02T12:00:00Z: c3 ("v0.9.1-rc1", Inferred, conf=0.95) -> RejectedByEntrenchment
    //    - t3 = 2026-12-03T15:00:00Z: c4 ("v0.10.0", Authoritative, conf=0.99) -> Supersedes c1
    let scope = ScopeId::new("article-ex");
    let slot = SlotKey::functional(scope.clone(), "repo:bunyan", "latest_release");
    let t0 = parse_timestamp("2026-12-01T09:00:00Z").expect("t0");
    let t1 = parse_timestamp("2026-12-01T10:00:00Z").expect("t1");
    let t2 = parse_timestamp("2026-12-02T12:00:00Z").expect("t2");
    let t3 = parse_timestamp("2026-12-03T15:00:00Z").expect("t3");

    let mut engine = RevisionEngine::with_defaults(InMemoryRevisionStore::new());
    engine
        .assert_claim(
            Claim::new("c1", slot.clone(), "v0.9.0", t0, t0, Authority::Observed)
                .with_confidence(0.70),
        )
        .expect("c1");

    engine
        .register_dependency(Dependency::new(
            scope.clone(),
            "PendingUpload(v0.9.0)",
            "artifact",
            "Upload v0.9.0 crate archive",
            vec![ClaimId::new("c1")],
            t0,
        ))
        .expect("dep1");
    engine
        .register_dependency(
            Dependency::new(
                scope.clone(),
                "ReleaseNotes(v0.9.0)",
                "doc",
                "Publish v0.9.0 release announcement",
                vec![],
                t0,
            )
            .with_upstream_dependents(["PendingUpload(v0.9.0)"]),
        )
        .expect("dep2");

    let r2 = engine
        .assert_claim(
            Claim::new("c2", slot.clone(), "v0.9.0", t1, t1, Authority::Observed)
                .with_confidence(0.60),
        )
        .expect("c2");
    assert!(matches!(r2.outcome, RevisionOutcome::Reinforced { .. }));
    let c1_after_reinforce = engine
        .store()
        .get_claim(&scope, &ClaimId::new("c1"))
        .expect("get")
        .expect("exists");
    assert_approx(c1_after_reinforce.confidence, 0.88, 1e-12);

    let r3 = engine
        .assert_claim(
            Claim::new(
                "c3",
                slot.clone(),
                "v0.9.1-rc1",
                t2,
                t2,
                Authority::Inferred,
            )
            .with_confidence(0.95),
        )
        .expect("c3");
    assert_eq!(
        r3.outcome,
        RevisionOutcome::RejectedByEntrenchment {
            incoming_claim_id: ClaimId::new("c3"),
            incumbent_claim_id: ClaimId::new("c1"),
        }
    );
    assert_eq!(r3.invalidation_events, []);

    let r4 = engine
        .assert_claim(
            Claim::new("c4", slot, "v0.10.0", t3, t3, Authority::Authoritative)
                .with_confidence(0.99),
        )
        .expect("c4");
    assert!(matches!(r4.outcome, RevisionOutcome::Superseded { .. }));
    assert_eq!(r4.invalidation_events.len(), 2);
    assert_eq!(
        r4.invalidation_events[0].dependent_id,
        DependentId::new("PendingUpload(v0.9.0)")
    );
    assert_eq!(r4.invalidation_events[0].propagation_depth, 0);
    assert_eq!(
        r4.invalidation_events[1].dependent_id,
        DependentId::new("ReleaseNotes(v0.9.0)")
    );
    assert_eq!(r4.invalidation_events[1].propagation_depth, 1);

    // Bi-temporal worked example verification:
    // - valid_at = 2026-12-02T00:00:00Z, recorded_at = 2026-12-02T00:00:00Z -> v0.9.0 (conf=0.88)
    // - valid_at = 2026-12-04T00:00:00Z, recorded_at = 2026-12-04T00:00:00Z -> v0.10.0 (conf=0.99)
    // - valid_at = 2026-12-03T15:00:00Z (exact boundary) -> v0.10.0 (half-open [t0, t3) excludes t3 for c1!)
    let dec2 = parse_timestamp("2026-12-02T00:00:00Z").expect("dec2");
    let dec4 = parse_timestamp("2026-12-04T00:00:00Z").expect("dec4");
    let dec2_snap = engine
        .as_of_bitemporal(&scope, dec2, dec2)
        .expect("dec2 snap");
    assert_eq!(dec2_snap.len(), 1);
    assert_eq!(dec2_snap[0].value, "v0.9.0");
    assert_approx(dec2_snap[0].confidence, 0.88, 1e-12);

    let boundary_snap = engine
        .as_of_valid_time(&scope, t3)
        .expect("exact t3 boundary");
    assert_eq!(boundary_snap.len(), 1);
    assert_eq!(boundary_snap[0].value, "v0.10.0");

    let dec4_snap = engine
        .as_of_bitemporal(&scope, dec4, dec4)
        .expect("dec4 snap");
    assert_eq!(dec4_snap.len(), 1);
    assert_eq!(dec4_snap[0].value, "v0.10.0");

    // 2. Worked Example — Open Conflict & Resolution:
    //    Two concurrent Observed claims at exact same valid_from 2026-12-05T10:00:00Z -> Contested
    let c_slot = SlotKey::functional(scope.clone(), "cluster:eu", "leader");
    let t5 = parse_timestamp("2026-12-05T10:00:00Z").expect("t5");
    engine
        .assert_claim(Claim::new(
            "lead-a",
            c_slot.clone(),
            "node-1",
            t5,
            t5,
            Authority::Observed,
        ))
        .expect("lead-a");
    let contested = engine
        .assert_claim(Claim::new(
            "lead-b",
            c_slot,
            "node-2",
            t5,
            t5.plus_secs(10),
            Authority::Observed,
        ))
        .expect("lead-b");

    let cid = match contested.outcome {
        RevisionOutcome::Contested {
            conflict_id,
            contested_claim_ids,
            ..
        } => {
            let unique: BTreeSet<_> = contested_claim_ids.into_iter().collect();
            assert_eq!(unique.len(), 2);
            conflict_id
        }
        other => panic!("expected Contested, got {other:?}"),
    };
    assert_eq!(engine.open_conflicts(&scope).expect("conflicts").len(), 1);

    engine
        .resolve_conflict(
            &scope,
            &cid,
            &ClaimId::new("lead-b"),
            t5.plus_secs(120),
            Some("Quorum lease epoch verified".to_owned()),
        )
        .expect("resolve");
    assert_eq!(engine.open_conflicts(&scope).expect("conflicts").len(), 0);
}
