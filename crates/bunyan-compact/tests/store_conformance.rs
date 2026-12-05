//! Shared behavioral and multi-tenant conformance suite running against BOTH
//! [`InMemoryCompactStore`] and (under `--features sqlite`) [`SqliteCompactStore`].

use bunyan_compact::{
    CacheLayer, CompactEngine, CompactRequest, CompactStore, ContextItem, EpistemicState,
    InMemoryCompactStore, ItemId, ItemKind, ScopeId, SessionId, StoreError, TaskId, Timestamp,
};

fn build_sample_item(
    scope: &ScopeId,
    session: &SessionId,
    id: &str,
    kind: ItemKind,
    content: &str,
    tokens: u32,
    turn: u32,
) -> ContextItem {
    ContextItem::new(
        id,
        scope.clone(),
        session.clone(),
        kind,
        content,
        turn,
        Timestamp::from_ymd(2026, 12, 5),
    )
    .with_tokens(tokens)
}

#[expect(clippy::too_many_lines)]
fn run_conformance_suite<S: CompactStore>(store: S) {
    let scope_a = ScopeId::new("tenant-alpha");
    let scope_b = ScopeId::new("tenant-beta");
    let session = SessionId::new("sess-1");
    let t0 = Timestamp::from_ymd(2026, 12, 5);

    let mut engine = CompactEngine::with_defaults(store);

    // 1. Multi-tenant scope isolation: identical item IDs in different scopes never collide.
    engine
        .append_item(build_sample_item(
            &scope_a,
            &session,
            "rule-1",
            ItemKind::SystemRule,
            "Scope A immutable security boundary.",
            40,
            0,
        ))
        .expect("append scope_a rule");
    engine
        .append_item(build_sample_item(
            &scope_b,
            &session,
            "rule-1",
            ItemKind::SystemRule,
            "Scope B immutable boundary.",
            35,
            0,
        ))
        .expect("append scope_b rule");

    // Duplicate item inside the same scope fails cleanly with DuplicateItem.
    let dup = engine.append_item(build_sample_item(
        &scope_a,
        &session,
        "rule-1",
        ItemKind::SystemRule,
        "Duplicate",
        10,
        0,
    ));
    assert!(matches!(
        dup,
        Err(bunyan_compact::CompactError::Store(
            StoreError::DuplicateItem { .. }
        ))
    ));

    // Append active decision, superseded decision, contested belief, bulky tool output, and recent turn.
    engine
        .append_item(
            build_sample_item(
                &scope_a,
                &session,
                "dec-alpha",
                ItemKind::Decision,
                "Route workload through Provider-Alpha.",
                60,
                2,
            )
            .with_linked_tasks(vec![TaskId::new("migration")]),
        )
        .expect("append dec-alpha");

    engine
        .append_item(
            build_sample_item(
                &scope_a,
                &session,
                "log-alpha-bench",
                ItemKind::ToolOutput,
                "Detailed Provider-Alpha benchmark trace...",
                4_200,
                4,
            )
            .with_linked_tasks(vec![TaskId::new("migration")]),
        )
        .expect("append log-alpha-bench");

    engine
        .append_item(
            build_sample_item(
                &scope_a,
                &session,
                "fact-region",
                ItemKind::Fact,
                "Contested failover region: eu-west vs eu-central.",
                50,
                8,
            )
            .with_epistemic(EpistemicState::Contested),
        )
        .expect("append fact-region");

    engine
        .append_item(
            build_sample_item(
                &scope_a,
                &session,
                "turn-19",
                ItemKind::UserTurn,
                "Proceed with cutover validation.",
                45,
                19,
            )
            .with_linked_tasks(vec![TaskId::new("migration")]),
        )
        .expect("append turn-19");

    // Transition dec-alpha to Superseded via mark_epistemic.
    let updated = engine
        .mark_epistemic(
            &scope_a,
            &ItemId::new("dec-alpha"),
            EpistemicState::Superseded {
                by: "dec-beta".to_owned(),
            },
        )
        .expect("mark superseded");
    assert!(matches!(
        updated.epistemic,
        EpistemicState::Superseded { .. }
    ));

    // Cross-scope mark_epistemic fails cleanly (dec-alpha does not exist in scope_b).
    let cross_mark = engine.mark_epistemic(
        &scope_b,
        &ItemId::new("dec-alpha"),
        EpistemicState::Retracted,
    );
    assert!(matches!(
        cross_mark,
        Err(bunyan_compact::CompactError::Store(
            StoreError::ItemNotFound { .. }
        ))
    ));

    // Run end-to-end compaction in scope_a with a WakePacket cue.
    let wake_item = ContextItem::new(
        "wake-cue",
        scope_a.clone(),
        session.clone(),
        ItemKind::TaskState,
        "Next step: benchmark Provider-Beta latency.",
        20,
        t0,
    )
    .with_layer(CacheLayer::WakePacket)
    .with_tokens(20);

    let receipt = engine
        .compact(CompactRequest {
            scope: scope_a.clone(),
            session_id: session.clone(),
            current_turn: 20,
            timestamp: t0,
            target_token_budget: 600,
            last_k_turns: 2,
            active_tasks: vec![TaskId::new("migration")],
            wake_items: vec![wake_item],
            checkpoint_id: None,
            remaining_turns: 8,
            avg_new_tokens_per_turn: 800,
            idle_secs: 60,
        })
        .expect("compact scope_a");

    assert_eq!(receipt.epistemically_pruned_count, 1);
    assert_eq!(receipt.masked_count, 1);
    assert_eq!(receipt.checkpoint.generation, 1);
    assert_eq!(receipt.checkpoint.open_conflicts.len(), 1);
    assert_eq!(receipt.checkpoint.system_rules.len(), 1);
    assert_eq!(receipt.checkpoint.wake_packet.len(), 1);

    // Checkpoints remain strictly isolated per scope.
    let beta_latest = engine
        .store()
        .latest_checkpoint(&scope_b, &session)
        .expect("latest scope_b");
    assert!(beta_latest.is_none());

    let alpha_latest = engine
        .store()
        .latest_checkpoint(&scope_a, &session)
        .expect("latest scope_a")
        .expect("scope_a checkpoint persisted");
    assert_eq!(alpha_latest.id, receipt.checkpoint.id);

    // Lossless page_in works in scope_a and verifies SHA-256 integrity.
    let log_ptr = receipt
        .evicted_pointers
        .iter()
        .find(|p| p.item_id == ItemId::new("log-alpha-bench"))
        .expect("disk pointer for masked log");
    let paged = engine
        .page_in(&scope_a, &log_ptr.pointer_id)
        .expect("page_in log-alpha-bench");
    assert!(paged.integrity_verified);
    assert_eq!(
        paged.item.content,
        "Detailed Provider-Alpha benchmark trace..."
    );
    assert_eq!(paged.item.tokens, 4_200);

    // Cross-scope page_in fails cleanly even with the exact pointer_id from scope_a.
    let cross_page = engine.page_in(&scope_b, &log_ptr.pointer_id);
    assert!(matches!(
        cross_page,
        Err(bunyan_compact::CompactError::Store(
            StoreError::PointerNotFound { .. }
        ))
    ));
}

#[test]
fn in_memory_store_conformance() {
    run_conformance_suite(InMemoryCompactStore::new());
}

#[cfg(feature = "sqlite")]
#[test]
fn sqlite_in_memory_store_conformance() {
    let store = bunyan_compact::SqliteCompactStore::open_in_memory().expect("open sqlite memory");
    assert_eq!(store.schema_version().expect("schema version"), 1);
    run_conformance_suite(store);
}

#[cfg(feature = "sqlite")]
#[test]
fn sqlite_file_persistence_survives_reopen() {
    use std::time::{SystemTime, UNIX_EPOCH};

    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let db_path = std::env::temp_dir().join(format!("bunyan_compact_conformance_{nonce}.db"));
    let scope = ScopeId::new("persist-ws");
    let session = SessionId::new("sess-persist");
    let ts = Timestamp::from_ymd(2026, 12, 5);

    let pointer_id: String;
    {
        let store = bunyan_compact::SqliteCompactStore::open(&db_path).expect("open sqlite file");
        let mut engine = CompactEngine::with_defaults(store);
        engine
            .append_item(
                ContextItem::new(
                    "raw-trace",
                    scope.clone(),
                    session.clone(),
                    ItemKind::ToolOutput,
                    "Full stack trace preserved on disk across reopen.",
                    2,
                    ts,
                )
                .with_tokens(2_500),
            )
            .expect("append raw-trace");

        let receipt = engine
            .compact(CompactRequest {
                scope: scope.clone(),
                session_id: session.clone(),
                current_turn: 20,
                timestamp: ts,
                target_token_budget: 500,
                last_k_turns: 2,
                active_tasks: Vec::new(),
                wake_items: Vec::new(),
                checkpoint_id: None,
                remaining_turns: 6,
                avg_new_tokens_per_turn: 500,
                idle_secs: 30,
            })
            .expect("compact");
        pointer_id = receipt.evicted_pointers[0].pointer_id.clone();
    }

    // Reopen fresh from disk and confirm checkpoint + SHA-256 page_in intact.
    {
        let store = bunyan_compact::SqliteCompactStore::open(&db_path).expect("reopen sqlite");
        let engine = CompactEngine::with_defaults(store);
        let latest = engine
            .store()
            .latest_checkpoint(&scope, &session)
            .expect("query latest")
            .expect("checkpoint exists after reopen");
        assert_eq!(latest.generation, 1);

        let paged = engine
            .page_in(&scope, &pointer_id)
            .expect("page_in after reopen");
        assert!(paged.integrity_verified);
        assert_eq!(
            paged.item.content,
            "Full stack trace preserved on disk across reopen."
        );
    }

    let _ = std::fs::remove_file(&db_path);
}
