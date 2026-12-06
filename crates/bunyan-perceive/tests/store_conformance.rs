//! Storage port conformance tests for [`InMemoryPerceptionStore`] and (under
//! `--features sqlite`) [`SqlitePerceptionStore`].

use bunyan_perceive::{
    DeterministicStubModel, InMemoryPerceptionStore, OpenProposal, PerceptionEngine,
    PerceptionEnvelope, PerceptionStore, ScopeId, SenderIdentity, Timestamp,
};

fn seed_scope(scope_name: &str, proposal_text: &str) -> PerceptionEngine {
    let scope = ScopeId::new(scope_name);
    let ts = Timestamp::from_ymd_hms(2026, 12, 6, 10, 0, 0);
    let mut engine = PerceptionEngine::new(scope.clone());
    let stub = DeterministicStubModel::new();
    let env = PerceptionEnvelope::new(
        "env-1",
        scope,
        "direct_message",
        SenderIdentity::new("u-tariq", "Tariq"),
        ts,
        "sounds good",
    )
    .with_open_proposal(OpenProposal::new("p-1", "Maya", proposal_text));

    let decision = engine.perceive_with(&env, &[], &stub, None).unwrap();
    engine.record_outcome(&decision.decision_id, true).unwrap();
    engine
}

fn verify_store_conformance(store: &mut impl PerceptionStore) {
    let eng_a = seed_scope("scope-alpha", "Meet at 6?");
    let eng_b = seed_scope("scope-beta", "Ship Northstar Textiles lot 42");

    store.save_snapshot(&eng_a.export_snapshot()).unwrap();
    store.save_snapshot(&eng_b.export_snapshot()).unwrap();

    assert_eq!(
        store.list_scopes().unwrap(),
        vec![ScopeId::new("scope-alpha"), ScopeId::new("scope-beta")]
    );

    let loaded_a = store
        .load_snapshot(&ScopeId::new("scope-alpha"))
        .unwrap()
        .expect("scope-alpha present");
    let restored_a = PerceptionEngine::from_snapshot(loaded_a).unwrap();
    assert_eq!(restored_a.decisions().len(), 1);
    assert_eq!(restored_a.feedback_count(), 1);
    assert_eq!(
        restored_a.decisions()[0].fan_out.ground.raw_claims[0].evidence_quote,
        "Meet at 6?"
    );

    let loaded_b = store
        .load_snapshot(&ScopeId::new("scope-beta"))
        .unwrap()
        .expect("scope-beta present");
    let restored_b = PerceptionEngine::from_snapshot(loaded_b).unwrap();
    assert_eq!(
        restored_b.decisions()[0].fan_out.ground.raw_claims[0].evidence_quote,
        "Ship Northstar Textiles lot 42"
    );

    store.delete_scope(&ScopeId::new("scope-alpha")).unwrap();
    assert!(
        store
            .load_snapshot(&ScopeId::new("scope-alpha"))
            .unwrap()
            .is_none()
    );
    assert_eq!(
        store.list_scopes().unwrap(),
        vec![ScopeId::new("scope-beta")]
    );
}

#[test]
fn in_memory_store_conformance() {
    let mut store = InMemoryPerceptionStore::new();
    verify_store_conformance(&mut store);
}

#[cfg(feature = "sqlite")]
#[test]
fn sqlite_store_conformance_and_persistence() {
    use bunyan_perceive::SqlitePerceptionStore;
    use std::time::{SystemTime, UNIX_EPOCH};

    let mut mem_sql = SqlitePerceptionStore::open_in_memory().unwrap();
    assert_eq!(mem_sql.schema_version().unwrap(), 1);
    verify_store_conformance(&mut mem_sql);

    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("bunyan-perceive-store-{nonce}"));
    let db_path = dir.join("perceive.db");

    {
        let mut disk = SqlitePerceptionStore::open(&db_path).unwrap();
        let eng = seed_scope("disk-scope", "Confirm Cedar Warehouse schedule");
        disk.save_snapshot(&eng.export_snapshot()).unwrap();
    }

    let reopened = SqlitePerceptionStore::open(&db_path).unwrap();
    let snap = reopened
        .load_snapshot(&ScopeId::new("disk-scope"))
        .unwrap()
        .expect("disk-scope persisted");
    let restored = PerceptionEngine::from_snapshot(snap).unwrap();
    assert_eq!(restored.decisions().len(), 1);
    assert_eq!(restored.feedback_count(), 1);
    assert_eq!(
        restored.decisions()[0].fan_out.ground.raw_claims[0].evidence_quote,
        "Confirm Cedar Warehouse schedule"
    );

    let _ = std::fs::remove_dir_all(dir);
}
