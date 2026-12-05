//! Behavioral and multi-tenant conformance suite running against BOTH
//! [`InMemoryRevisionStore`] and (under `--features sqlite`) [`SqliteRevisionStore`].

use bunyan_revision::{
    Authority, Claim, ClaimId, ClaimStatus, Dependency, DependentId, InMemoryRevisionStore,
    RevisionEngine, RevisionOutcome, RevisionStore, ScopeId, SlotKey, SourceRef, StoreError,
    Timestamp,
};

#[expect(clippy::too_many_lines)]
fn run_full_conformance_suite<S: RevisionStore>(store: S) {
    let scope_a = ScopeId::new("tenant-alpha");
    let scope_b = ScopeId::new("tenant-beta");
    let t0 = Timestamp::from_ymd(2026, 12, 1);
    let t1 = t0.plus_days(1);
    let t2 = t0.plus_days(2);
    let t3 = t0.plus_days(3);

    let mut engine = RevisionEngine::with_defaults(store);

    let slot_a = SlotKey::functional(scope_a.clone(), "repo:bunyan", "latest_release");
    let slot_b = SlotKey::functional(scope_b.clone(), "repo:bunyan", "latest_release");

    // 1. Multi-tenant isolation: identical claim IDs & slot names in two scopes stay disjoint.
    engine
        .assert_claim(
            Claim::new(
                "c-init",
                slot_a.clone(),
                "v0.8.0",
                t0,
                t0,
                Authority::Observed,
            )
            .with_confidence(0.70)
            .with_source(SourceRef::new("git://tag/v0.8.0").with_excerpt("Initial tag")),
        )
        .expect("assert scope_a");
    engine
        .assert_claim(Claim::new(
            "c-init",
            slot_b.clone(),
            "v2.0.0",
            t0,
            t0,
            Authority::Observed,
        ))
        .expect("assert scope_b");

    // Cross-scope dependency lookup fails cleanly because c-only-a does not exist in scope_b.
    engine
        .assert_claim(Claim::new(
            "c-only-a",
            SlotKey::set_valued(scope_a.clone(), "repo:bunyan", "tags"),
            "rust",
            t0,
            t0,
            Authority::Observed,
        ))
        .expect("c-only-a");
    let cross = engine.register_dependency(Dependency::new(
        scope_b.clone(),
        "dep-cross",
        "artifact",
        "Should fail cross-scope",
        vec![ClaimId::new("c-only-a")],
        t0,
    ));
    assert!(matches!(
        cross,
        Err(bunyan_revision::RevisionError::Store(
            StoreError::ClaimNotFound { .. }
        ))
    ));

    // 2. Register multi-hop dependency chain in scope_a:
    //    c-init -> PendingUpload -> ReleaseDocs
    engine
        .register_dependency(Dependency::new(
            scope_a.clone(),
            "PendingUpload",
            "artifact",
            "Pending tarball upload",
            vec![ClaimId::new("c-init")],
            t0,
        ))
        .expect("dep1");
    engine
        .register_dependency(
            Dependency::new(
                scope_a.clone(),
                "ReleaseDocs",
                "doc",
                "Release docs draft",
                vec![],
                t0,
            )
            .with_upstream_dependents(["PendingUpload"]),
        )
        .expect("dep2");

    // 3. Supersede c-init in scope_a -> scope_b remains untouched; scope_a emits 2 events.
    let sup = engine
        .assert_claim(Claim::new(
            "c-next",
            slot_a.clone(),
            "v0.9.0",
            t1,
            t1,
            Authority::Observed,
        ))
        .expect("supersede");
    assert!(matches!(sup.outcome, RevisionOutcome::Superseded { .. }));
    assert_eq!(sup.invalidation_events.len(), 2);

    let b_active = engine.active_beliefs(&scope_b, t2).expect("b active");
    assert_eq!(b_active.len(), 1);
    assert_eq!(b_active[0].value, "v2.0.0");
    assert_eq!(engine.invalidation_events(&scope_b).expect("b events"), []);

    // 4. Open conflict and resolve in scope_a.
    let conf_slot = SlotKey::functional(scope_a.clone(), "deploy:prod", "active_sha");
    engine
        .assert_claim(Claim::new(
            "sha-1",
            conf_slot.clone(),
            "abc111",
            t2,
            t2,
            Authority::Observed,
        ))
        .expect("sha-1");
    let conflict_res = engine
        .assert_claim(Claim::new(
            "sha-2",
            conf_slot,
            "def222",
            t2,
            t2,
            Authority::Observed,
        ))
        .expect("sha-2 conflict");
    let conflict_id = match conflict_res.outcome {
        RevisionOutcome::Contested { conflict_id, .. } => conflict_id,
        other => panic!("expected Contested, got {other:?}"),
    };
    assert_eq!(engine.open_conflicts(&scope_a).expect("open").len(), 1);

    engine
        .resolve_conflict(
            &scope_a,
            &conflict_id,
            &ClaimId::new("sha-2"),
            t3,
            Some("Verified deployed digest".to_owned()),
        )
        .expect("resolve conflict");
    assert_eq!(engine.open_conflicts(&scope_a).expect("open").len(), 0);
    let sha1 = engine
        .store()
        .get_claim(&scope_a, &ClaimId::new("sha-1"))
        .expect("get sha1")
        .expect("exists");
    assert_eq!(sha1.status, ClaimStatus::Superseded);
    assert_eq!(sha1.superseded_by, Some(ClaimId::new("sha-2")));

    // 5. Bi-temporal replay + stale dependents match across stores.
    let past = engine
        .as_of_bitemporal(&scope_a, t0, t0)
        .expect("t0 bitemporal");
    assert_eq!(past.len(), 2); // c-init + c-only-a
    let stale = engine.stale_dependents(&scope_a).expect("stale");
    let stale_ids: Vec<&DependentId> = stale.iter().map(|s| &s.dependent_id).collect();
    assert_eq!(
        stale_ids,
        vec![
            &DependentId::new("PendingUpload"),
            &DependentId::new("ReleaseDocs"),
        ]
    );
}

#[test]
fn in_memory_store_passes_conformance() {
    run_full_conformance_suite(InMemoryRevisionStore::new());
}

#[cfg(feature = "sqlite")]
#[test]
fn sqlite_in_memory_and_file_backed_stores_pass_conformance_and_reopen() {
    use bunyan_revision::SqliteRevisionStore;
    use std::time::{SystemTime, UNIX_EPOCH};

    let mem_sql = SqliteRevisionStore::open_in_memory().expect("open sqlite in-memory");
    assert_eq!(mem_sql.schema_version().expect("schema version"), 1);
    run_full_conformance_suite(mem_sql);

    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("time")
        .as_nanos();
    let db_path = std::env::temp_dir().join(format!("bunyan_rev_conf_{nonce}.db"));

    {
        let file_sql = SqliteRevisionStore::open(&db_path).expect("open sqlite file");
        run_full_conformance_suite(file_sql);
    }

    // Reopen existing file and verify persisted state survived restart.
    let reopened = SqliteRevisionStore::open(&db_path).expect("reopen sqlite file");
    let engine = RevisionEngine::with_defaults(reopened);
    let scope_a = ScopeId::new("tenant-alpha");
    let t3 = Timestamp::from_ymd(2026, 12, 1).plus_days(3);
    let active = engine.active_beliefs(&scope_a, t3).expect("active");
    assert!(active.iter().any(|c| c.value == "v0.9.0"));
    assert!(active.iter().any(|c| c.value == "def222"));
    assert_eq!(
        engine.invalidation_events(&scope_a).expect("events").len(),
        2
    );

    let _ = std::fs::remove_file(&db_path);
    let _ = std::fs::remove_file(format!("{}-wal", db_path.display()));
    let _ = std::fs::remove_file(format!("{}-shm", db_path.display()));
}
