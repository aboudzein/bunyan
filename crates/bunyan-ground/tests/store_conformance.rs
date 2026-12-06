//! Conformance parity suite verifying identical behavior across
//! [`InMemoryGroundStore`] and (under `--features sqlite`) `SqliteGroundStore`.

use bunyan_ground::{
    ClaimAction, CostProfile, EntityType, ExternalKey, FeedbackOutcome, GateDecision, GroundEngine,
    GroundStore, InMemoryGroundStore, IngestBatch, Mention, MentionId, Polarity, RawClaim,
    RawTemporalExpr, ScopeId, Timestamp,
};

#[expect(clippy::too_many_lines)]
fn run_store_conformance<S: GroundStore>(store: S) {
    let scope_a = ScopeId::new("tenant-alpha");
    let scope_b = ScopeId::new("tenant-beta");
    let t0 = Timestamp::from_ymd_hms(2026, 12, 4, 10, 0, 0);

    let mut engine = GroundEngine::with_defaults(store);

    // 1. Stage 0 ExternalKey fast-path + Cannot-Link isolation.
    let m1 = Mention::new(
        "m1",
        scope_a.clone(),
        "checkout-prod",
        EntityType::Service,
        t0,
    )
    .with_external_key(ExternalKey::exclusive("deploy_env", "production"))
    .with_neighbor("owns", "repo:checkout-api");
    let m2 = Mention::new(
        "m2",
        scope_a.clone(),
        "checkout-demo",
        EntityType::Service,
        t0,
    )
    .with_external_key(ExternalKey::exclusive("deploy_env", "demo"));
    let m3 = Mention::new("m3", scope_a.clone(), "Alex", EntityType::Person, t0)
        .with_neighbor("owns", "repo:checkout-api");
    let m4 = Mention::new("m4", scope_a.clone(), "Alex", EntityType::Person, t0);

    let c1 = RawClaim::new("c1", scope_a.clone(), "m1", "migrated off", "aws", t0)
        .with_polarity(Polarity::Retract)
        .with_temporal(RawTemporalExpr::relative("yesterday"));
    let c2 = RawClaim::new("c2", scope_a.clone(), "m1", "runs on", "gcp", t0)
        .with_temporal(RawTemporalExpr::relative("until 2026-12-10"));
    let c3 = RawClaim::new("c3", scope_a.clone(), "m1", "status", "testing", t0)
        .with_polarity(Polarity::Speculate);

    let rec_a = engine
        .ingest(
            IngestBatch::new(scope_a.clone(), vec![m1, m2, m3, m4], vec![c1, c2, c3])
                .with_cost_profile(CostProfile::standard()),
        )
        .expect("ingest a");

    assert_eq!(rec_a.grounded_claims.len(), 2);
    assert_eq!(rec_a.filtered_speculations.len(), 1);
    assert_eq!(rec_a.grounded_claims[0].action, ClaimAction::Retract);
    assert_eq!(
        rec_a.grounded_claims[0].slot.attribute.as_str(),
        "cloud_provider"
    );
    assert_eq!(
        rec_a.grounded_claims[0].valid_from,
        Timestamp::from_ymd(2026, 12, 3)
    );
    assert_eq!(
        rec_a.grounded_claims[1].valid_until,
        Some(Timestamp::from_ymd(2026, 12, 10))
    );
    assert!(matches!(
        rec_a.decisions[1].decision,
        GateDecision::SpawnNew
    ));
    assert!(matches!(
        rec_a.decisions[3].decision,
        GateDecision::Defer { .. }
    ));

    // 2. Scope isolation: tenant-beta remains cleanly independent.
    let mb = Mention::new(
        "m1",
        scope_b.clone(),
        "checkout-prod",
        EntityType::Service,
        t0,
    );
    engine
        .ingest(IngestBatch::new(scope_b.clone(), vec![mb], vec![]))
        .expect("ingest b");
    assert_eq!(engine.inspect(&scope_b).expect("insp b").entities.len(), 1);

    // 3. Feedback on deferred decision resolves into merge + updates calibration.
    let defer_id = rec_a.decisions[3].id.clone();
    let fb = engine
        .record_feedback(
            &scope_a,
            &defer_id,
            FeedbackOutcome {
                true_same_entity: true,
                note: Some("confirmed".to_owned()),
            },
            t0.plus_hours(1),
        )
        .expect("feedback");
    assert!(fb.resolved_merge.is_some());

    // 4. Reversible merge -> split cycle persists walls cleanly.
    let insp = engine.inspect(&scope_a).expect("insp a");
    let ent_prod = engine
        .lookup(&scope_a, "checkout-prod")
        .expect("prod")
        .entities[0]
        .id
        .clone();
    let ent_alex = engine.lookup(&scope_a, "Alex").expect("alex").entities[0]
        .id
        .clone();
    assert_ne!(ent_prod, ent_alex);

    let extra = Mention::new(
        "m5",
        scope_a.clone(),
        "staging",
        EntityType::Service,
        t0.plus_hours(2),
    );
    engine
        .ingest(IngestBatch::new(scope_a.clone(), vec![extra], vec![]))
        .expect("extra");
    let ent_extra = engine.lookup(&scope_a, "staging").expect("extra").entities[0]
        .id
        .clone();
    engine
        .merge(
            &scope_a,
            &ent_extra,
            &ent_prod,
            "test merge",
            t0.plus_hours(3),
        )
        .expect("merge extra");

    let split = engine
        .split_by_mentions(
            &scope_a,
            &ent_prod,
            &[MentionId::new("m5")],
            "revert",
            t0.plus_hours(4),
        )
        .expect("split");
    assert_eq!(split.moved_mentions, vec![MentionId::new("m5")]);
    assert!(
        engine
            .inspect(&scope_a)
            .expect("insp final")
            .entity_cannot_link_count
            > insp.entity_cannot_link_count
    );
}

#[test]
fn in_memory_store_conformance() {
    run_store_conformance(InMemoryGroundStore::new());
}

#[cfg(feature = "sqlite")]
#[test]
fn sqlite_store_conformance_and_disk_reopen_parity() {
    run_store_conformance(
        bunyan_ground::SqliteGroundStore::open_in_memory().expect("sqlite in-memory"),
    );

    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("bunyan-ground-sqlite-{nonce}"));
    let db_path = dir.join("ground.db");
    let scope = ScopeId::new("reopen");
    let t = Timestamp::from_ymd(2026, 12, 4);

    {
        let store = bunyan_ground::SqliteGroundStore::open(&db_path).expect("open");
        assert_eq!(store.schema_version().expect("version"), 1);
        let mut engine = GroundEngine::with_defaults(store);
        let m1 = Mention::new("m1", scope.clone(), "Edge API", EntityType::Service, t)
            .with_external_key(ExternalKey::exclusive("service_id", "edge-1"));
        let c1 = RawClaim::new("c1", scope.clone(), "m1", "runs on", "gcp", t);
        engine
            .ingest(IngestBatch::new(scope.clone(), vec![m1], vec![c1]))
            .expect("persist");
    }

    {
        let store = bunyan_ground::SqliteGroundStore::open(&db_path).expect("reopen");
        let engine = GroundEngine::with_defaults(store);
        let res = engine
            .lookup(&scope, "edge-1")
            .expect("lookup after reopen");
        assert_eq!(res.entities.len(), 1);
        assert_eq!(res.claims.len(), 1);
        assert_eq!(res.claims[0].value, "gcp");
    }

    let _ = std::fs::remove_dir_all(&dir);
}
