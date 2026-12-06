//! Storage port conformance tests for [`InMemoryFocusStore`] and (under
//! `--features sqlite`) [`SqliteFocusStore`].

use bunyan_focus::{
    FocusEngine, FocusFrame, FocusStatus, FocusStep, FocusStore, FrameId, InMemoryFocusStore,
    ScopeId, StepId, StepStatus, Timestamp, TurnRecord,
};

fn seed_scope(scope_name: &str, title: &str) -> FocusEngine {
    let scope = ScopeId::new(scope_name);
    let t0 = Timestamp::from_ymd_hms(2026, 12, 6, 10, 0, 0);
    let mut engine = FocusEngine::new(scope.clone());
    engine
        .create_frame(
            FocusFrame::new("f-1", scope.clone(), title, t0).with_pinned(true),
            true,
        )
        .unwrap();
    engine
        .add_step(
            FocusStep::new("s-1", "f-1", "Execute primary step", t0).with_status(StepStatus::Doing),
        )
        .unwrap();
    engine
        .route_turn(TurnRecord::new(
            "t-1",
            scope,
            format!("{title} initial confirmation note"),
            t0.plus_mins(2),
        ))
        .unwrap();
    engine
}

fn verify_store_conformance(store: &mut impl FocusStore) {
    let eng_a = seed_scope("scope-alpha", "Release v2");
    let eng_b = seed_scope("scope-beta", "Hotfix Latency Bug");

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
    let restored_a = FocusEngine::from_snapshot(loaded_a).unwrap();
    assert_eq!(restored_a.active_frame().unwrap().title, "Release v2");
    assert_eq!(restored_a.ready_steps(), vec![StepId::new("s-1")]);

    let loaded_b = store
        .load_snapshot(&ScopeId::new("scope-beta"))
        .unwrap()
        .expect("scope-beta present");
    let restored_b = FocusEngine::from_snapshot(loaded_b).unwrap();
    assert_eq!(restored_b.active_frame().unwrap().id, FrameId::new("f-1"));
    assert_eq!(
        restored_b.active_frame().unwrap().status,
        FocusStatus::Active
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
    let mut store = InMemoryFocusStore::new();
    verify_store_conformance(&mut store);
}

#[cfg(feature = "sqlite")]
#[test]
fn sqlite_store_conformance_and_persistence() {
    use bunyan_focus::SqliteFocusStore;
    use std::time::{SystemTime, UNIX_EPOCH};

    let mut mem_sql = SqliteFocusStore::open_in_memory().unwrap();
    assert_eq!(mem_sql.schema_version().unwrap(), 1);
    verify_store_conformance(&mut mem_sql);

    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("bunyan-focus-store-{nonce}"));
    let db_path = dir.join("focus.db");

    {
        let mut disk = SqliteFocusStore::open(&db_path).unwrap();
        let eng = seed_scope("disk-scope", "Research Paper Draft");
        disk.save_snapshot(&eng.export_snapshot()).unwrap();
    }

    let reopened = SqliteFocusStore::open(&db_path).unwrap();
    let snap = reopened
        .load_snapshot(&ScopeId::new("disk-scope"))
        .unwrap()
        .expect("disk-scope persisted");
    let restored = FocusEngine::from_snapshot(snap).unwrap();
    assert_eq!(
        restored.active_frame().unwrap().title,
        "Research Paper Draft"
    );

    let _ = std::fs::remove_dir_all(dir);
}
