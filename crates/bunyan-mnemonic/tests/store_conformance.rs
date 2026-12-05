//! Shared behavioral and multi-tenant conformance tests for [`MnemonicStore`].
//!
//! Every storage backend (`InMemoryStore` and, under `--features sqlite`,
//! `SqliteStore`) is exercised by the exact same suite to guarantee 100% parity.

use bunyan_mnemonic::fsrs::Rating;
use bunyan_mnemonic::queue::{ConceptHealth, ConceptState, QueuePolicy};
use bunyan_mnemonic::{
    Concept, ConceptId, ConceptLink, InMemoryStore, LinkKind, MnemonicEngine, MnemonicError,
    MnemonicStore, ScopeId, SourceRef, StoreError, Timestamp,
};

#[cfg(feature = "sqlite")]
use bunyan_mnemonic::SqliteStore;

fn assert_concept_crud_and_upsert_preserves_dependents<S: MnemonicStore>(store: S) {
    let scope = ScopeId::new("conformance");
    let t0 = Timestamp::from_ymd(2026, 12, 1);
    let t1 = t0.plus_days(2.5);

    let mut engine = MnemonicEngine::with_defaults(store);

    let prereq = Concept::new(
        "dual-write",
        scope.clone(),
        "Dual-Write Problem",
        "Writing separately to two stores cannot be atomic without coordination.",
        t0,
    )
    .with_formal_anchor("P(db commit) && !P(broker publish) => silent divergence")
    .with_where_it_breaks("Process crash or network split between the two writes.")
    .with_topics(["distributed", "storage"])
    .with_source(
        SourceRef::new("ddia://ch11#dual-writes")
            .with_excerpt("Without atomic commitment, partial failures corrupt derived state."),
    );

    let dependent = Concept::new(
        "outbox",
        scope.clone(),
        "Transactional Outbox",
        "Persist state and event row inside one local ACID transaction.",
        t0,
    )
    .with_source(SourceRef::new("notes://outbox"));

    engine.capture_concept(dependent).expect("capture outbox");
    engine
        .capture_concept(prereq.clone())
        .expect("capture dual-write");
    engine
        .link_concepts(
            ConceptLink::new(scope.clone(), "outbox", "dual-write", LinkKind::Solves, t0)
                .with_rationale("Local transaction avoids split writes."),
        )
        .expect("link concepts");

    engine
        .record_review(
            &scope,
            &ConceptId::new("dual-write"),
            Rating::Good,
            t0,
            Some("Why do dual writes fail?".to_owned()),
            Some("Crash between DB and broker".to_owned()),
        )
        .expect("initial review");

    // Re-upserting `dual-write` must update metadata WITHOUT cascading deletes
    // onto its link, ConceptState, or ReviewRecord history.
    let mut updated = prereq;
    "Dual-Write Atomicity Problem".clone_into(&mut updated.title);
    "Independent writes to DB and broker cannot fail atomically."
        .clone_into(&mut updated.intuition);
    updated.topics = vec!["distributed".to_owned(), "transactions".to_owned()];
    updated.updated_at = t1;
    engine
        .capture_concept(updated.clone())
        .expect("upsert concept");

    let fetched = engine
        .store()
        .get_concept(&scope, &ConceptId::new("dual-write"))
        .expect("get_concept")
        .expect("concept present");
    assert_eq!(fetched, updated);

    let listed = engine.store().list_concepts(&scope).expect("list_concepts");
    let listed_ids: Vec<&str> = listed.iter().map(|c| c.id.as_str()).collect();
    assert_eq!(listed_ids, vec!["dual-write", "outbox"]);

    let links = engine.store().list_links(&scope).expect("list_links");
    assert_eq!(links.len(), 1);
    assert_eq!(links[0].kind, LinkKind::Solves);

    let state = engine
        .store()
        .get_state(&scope, &ConceptId::new("dual-write"))
        .expect("get_state")
        .expect("state preserved");
    assert_eq!(state.review_count, 1);

    let reviews = engine
        .store()
        .list_reviews(&scope, &ConceptId::new("dual-write"))
        .expect("list_reviews");
    assert_eq!(reviews.len(), 1);
}

fn assert_links_upsert_rationale_and_reject_missing_endpoints<S: MnemonicStore>(mut store: S) {
    let scope = ScopeId::new("links");
    let t0 = Timestamp::from_ymd(2026, 12, 1);
    let t1 = t0.plus_days(1.0);

    for id in ["alpha", "beta", "gamma"] {
        store
            .upsert_concept(Concept::new(id, scope.clone(), id, "Intuition", t0))
            .expect("upsert");
    }

    let all_kinds = [
        LinkKind::Requires,
        LinkKind::Solves,
        LinkKind::ContrastsWith,
        LinkKind::PartOf,
        LinkKind::Extends,
    ];
    for kind in all_kinds {
        store
            .add_link(
                ConceptLink::new(scope.clone(), "alpha", "beta", kind, t0)
                    .with_rationale("initial rationale"),
            )
            .expect("add link");
    }
    assert_eq!(store.list_links(&scope).expect("list").len(), 5);

    // Updating the same `(from, to, kind)` edge must update rationale in-place, not duplicate.
    store
        .add_link(
            ConceptLink::new(scope.clone(), "alpha", "beta", LinkKind::Requires, t1)
                .with_rationale("updated rationale"),
        )
        .expect("upsert link rationale");

    let links = store.list_links(&scope).expect("list after update");
    assert_eq!(links.len(), 5);
    let updated_requires = links
        .iter()
        .find(|l| l.kind == LinkKind::Requires)
        .expect("requires edge exists");
    assert_eq!(
        updated_requires.rationale.as_deref(),
        Some("updated rationale")
    );
    assert_eq!(updated_requires.created_at, t1);

    // Missing `from` endpoint rejected.
    let missing_from = store.add_link(ConceptLink::new(
        scope.clone(),
        "missing-from",
        "beta",
        LinkKind::Requires,
        t0,
    ));
    assert!(matches!(
        missing_from,
        Err(StoreError::ConceptNotFound { ref concept_id, .. }) if concept_id.as_str() == "missing-from"
    ));

    // Missing `to` endpoint rejected.
    let missing_to = store.add_link(ConceptLink::new(
        scope,
        "alpha",
        "missing-to",
        LinkKind::Extends,
        t0,
    ));
    assert!(matches!(
        missing_to,
        Err(StoreError::ConceptNotFound { ref concept_id, .. }) if concept_id.as_str() == "missing-to"
    ));
}

fn assert_multi_tenant_scope_isolation<S: MnemonicStore>(store: S) {
    let scope_a = ScopeId::new("tenant-alpha");
    let scope_b = ScopeId::new("tenant-beta");
    let t0 = Timestamp::from_ymd(2026, 12, 2);

    let mut engine = MnemonicEngine::with_defaults(store);

    for scope in [&scope_a, &scope_b] {
        engine
            .capture_concept(Concept::new(
                "shared-slug",
                scope.clone(),
                format!("Shared in {scope}"),
                "Each scope owns its own concept and FSRS trace.",
                t0,
            ))
            .expect("capture shared slug");
    }
    engine
        .capture_concept(Concept::new(
            "beta-only",
            scope_b.clone(),
            "Beta Only",
            "Only exists in tenant-beta.",
            t0,
        ))
        .expect("capture beta-only");

    engine
        .link_concepts(ConceptLink::new(
            scope_b.clone(),
            "shared-slug",
            "beta-only",
            LinkKind::Requires,
            t0,
        ))
        .expect("intra-scope link in beta");

    // Cross-scope link from `tenant-alpha` targeting `beta-only` must be rejected.
    let cross = engine.link_concepts(ConceptLink::new(
        scope_a.clone(),
        "shared-slug",
        "beta-only",
        LinkKind::Requires,
        t0,
    ));
    assert!(matches!(
        cross,
        Err(MnemonicError::Store(StoreError::ConceptNotFound { .. }))
    ));

    // Grade differently in each tenant scope.
    engine
        .record_review(
            &scope_a,
            &ConceptId::new("shared-slug"),
            Rating::Easy,
            t0,
            None,
            None,
        )
        .expect("alpha review");
    engine
        .record_review(
            &scope_b,
            &ConceptId::new("shared-slug"),
            Rating::Again,
            t0,
            None,
            None,
        )
        .expect("beta review");

    assert_eq!(engine.store().list_concepts(&scope_a).unwrap().len(), 1);
    assert_eq!(engine.store().list_concepts(&scope_b).unwrap().len(), 2);
    assert_eq!(engine.store().list_links(&scope_a).unwrap().len(), 0);
    assert_eq!(engine.store().list_links(&scope_b).unwrap().len(), 1);
    assert!(
        engine
            .store()
            .get_concept(&scope_a, &ConceptId::new("beta-only"))
            .unwrap()
            .is_none()
    );

    let state_a = engine
        .store()
        .get_state(&scope_a, &ConceptId::new("shared-slug"))
        .unwrap()
        .unwrap();
    let state_b = engine
        .store()
        .get_state(&scope_b, &ConceptId::new("shared-slug"))
        .unwrap()
        .unwrap();
    assert!(state_a.memory.unwrap().stability > state_b.memory.unwrap().stability);
    assert_eq!(engine.store().list_states(&scope_a).unwrap().len(), 1);
    assert_eq!(engine.store().list_states(&scope_b).unwrap().len(), 2);
    assert_eq!(
        engine
            .store()
            .list_reviews(&scope_a, &ConceptId::new("shared-slug"))
            .unwrap()
            .len(),
        1
    );
}

fn assert_state_and_review_history_roundtrip<S: MnemonicStore>(store: S) {
    let scope = ScopeId::new("roundtrip");
    let t0 = Timestamp::from_unix_secs(1_796_100_123);
    let t1 = t0.plus_days(3.25);
    let t2 = t1.plus_days(9.75);
    let id = ConceptId::new("cas");

    let mut engine = MnemonicEngine::with_defaults(store);
    engine
        .capture_concept(Concept::new(
            id.clone(),
            scope.clone(),
            "Compare-and-Swap",
            "Atomically updates a word iff its current value matches the expected witness.",
            t0,
        ))
        .expect("capture");

    let unreviewed = engine
        .store()
        .get_state(&scope, &id)
        .expect("get unreviewed")
        .expect("unreviewed state exists");
    assert_eq!(
        unreviewed,
        ConceptState::new_unreviewed(scope.clone(), id.clone())
    );

    let r1 = engine
        .record_review(
            &scope,
            &id,
            Rating::Good,
            t0,
            Some("Why does CAS need ABA mitigation?".to_owned()),
            Some("Tag versions or epoch reclamation.".to_owned()),
        )
        .expect("review 1");
    let r2 = engine
        .record_review(&scope, &id, Rating::Hard, t1, None, None)
        .expect("review 2");
    let r3 = engine
        .record_review(
            &scope,
            &id,
            Rating::Again,
            t2,
            None,
            Some("Forgot edge case".to_owned()),
        )
        .expect("review 3 (lapse)");

    let final_state = engine.store().get_state(&scope, &id).unwrap().unwrap();
    assert_eq!(final_state.review_count, 3);
    assert_eq!(final_state.lapse_count, 1);
    assert_eq!(final_state.last_reviewed_at, Some(t2));
    assert_eq!(
        final_state.next_due_at,
        Some(t2.plus_days(r3.next_interval_days))
    );
    assert!((final_state.memory.unwrap().stability - r3.state.stability).abs() < 1e-12);
    assert!((final_state.memory.unwrap().difficulty - r3.state.difficulty).abs() < 1e-12);

    let history = engine.store().list_reviews(&scope, &id).unwrap();
    assert_eq!(history.len(), 3);
    assert_eq!(history[0].rating, Rating::Good);
    assert!(history[0].state_before.is_none());
    assert_eq!(
        history[0].prompt_used.as_deref(),
        Some("Why does CAS need ABA mitigation?")
    );
    assert_eq!(history[1].rating, Rating::Hard);
    assert_eq!(history[1].state_before, Some(r1.state));
    assert!((history[1].elapsed_days - 3.25).abs() < 1e-9);
    assert_eq!(history[2].rating, Rating::Again);
    assert_eq!(history[2].state_before, Some(r2.state));
    assert_eq!(
        history[2].response_summary.as_deref(),
        Some("Forgot edge case")
    );
}

#[derive(Debug, PartialEq)]
struct TrajectorySnapshot {
    queue_day0: Vec<(String, ConceptHealth, bool)>,
    queue_day5: Vec<(String, ConceptHealth, bool)>,
    outbox_retrievability: Option<f64>,
    outbox_stability: Option<f64>,
    outbox_difficulty: Option<f64>,
    review_count: usize,
}

fn seed_parity_graph<S: MnemonicStore>(
    engine: &mut MnemonicEngine<S>,
    scope: &ScopeId,
    t0: Timestamp,
) {
    engine
        .capture_concept(Concept::new(
            "dual-write",
            scope.clone(),
            "Dual-Write Problem",
            "Two independent writes cannot fail atomically.",
            t0,
        ))
        .unwrap();
    engine
        .capture_concept(Concept::new(
            "outbox",
            scope.clone(),
            "Transactional Outbox",
            "Store state and outgoing event in one ACID transaction.",
            t0,
        ))
        .unwrap();
    engine
        .capture_concept(Concept::new(
            "idempotency",
            scope.clone(),
            "Idempotent Consumer",
            "Deduplicate delivered events inside the consumer transaction.",
            t0,
        ))
        .unwrap();
    engine
        .link_concepts(ConceptLink::new(
            scope.clone(),
            "outbox",
            "dual-write",
            LinkKind::Requires,
            t0,
        ))
        .unwrap();
    engine
        .link_concepts(ConceptLink::new(
            scope.clone(),
            "outbox",
            "idempotency",
            LinkKind::Requires,
            t0,
        ))
        .unwrap();
}

fn run_engine_trajectory<S: MnemonicStore>(store: S) -> TrajectorySnapshot {
    let scope = ScopeId::new("parity");
    let t0 = Timestamp::from_ymd(2026, 12, 1);
    let policy = QueuePolicy::default();

    let mut engine = MnemonicEngine::with_defaults(store);
    seed_parity_graph(&mut engine, &scope, t0);

    let queue_day0 = engine
        .due_queue(&scope, t0, &policy)
        .unwrap()
        .into_iter()
        .map(|i| {
            (
                i.concept_id.as_str().to_owned(),
                i.health,
                i.prerequisites_ready,
            )
        })
        .collect();

    engine
        .record_review(
            &scope,
            &ConceptId::new("dual-write"),
            Rating::Good,
            t0,
            None,
            None,
        )
        .unwrap();
    engine
        .record_review(
            &scope,
            &ConceptId::new("idempotency"),
            Rating::Hard,
            t0,
            None,
            None,
        )
        .unwrap();
    engine
        .record_review(
            &scope,
            &ConceptId::new("outbox"),
            Rating::Good,
            t0.plus_days(1.0),
            None,
            None,
        )
        .unwrap();
    engine
        .record_review(
            &scope,
            &ConceptId::new("idempotency"),
            Rating::Good,
            t0.plus_days(2.0),
            None,
            None,
        )
        .unwrap();

    let day5 = t0.plus_days(5.0);
    let queue_day5 = engine
        .due_queue(&scope, day5, &policy)
        .unwrap()
        .into_iter()
        .map(|i| {
            (
                i.concept_id.as_str().to_owned(),
                i.health,
                i.prerequisites_ready,
            )
        })
        .collect();

    let snap = engine
        .concept_snapshot(&scope, &ConceptId::new("outbox"), day5, &policy)
        .unwrap();
    let review_count = engine
        .store()
        .list_reviews(&scope, &ConceptId::new("idempotency"))
        .unwrap()
        .len();

    TrajectorySnapshot {
        queue_day0,
        queue_day5,
        outbox_retrievability: snap.retrievability,
        outbox_stability: snap.state.memory.map(|m| m.stability),
        outbox_difficulty: snap.state.memory.map(|m| m.difficulty),
        review_count,
    }
}

#[test]
fn in_memory_crud_and_upsert_preserves_dependents() {
    assert_concept_crud_and_upsert_preserves_dependents(InMemoryStore::new());
}

#[test]
fn in_memory_links_upsert_and_validation() {
    assert_links_upsert_rationale_and_reject_missing_endpoints(InMemoryStore::new());
}

#[test]
fn in_memory_scope_isolation() {
    assert_multi_tenant_scope_isolation(InMemoryStore::new());
}

#[test]
fn in_memory_state_and_review_roundtrip() {
    assert_state_and_review_history_roundtrip(InMemoryStore::new());
}

#[test]
fn in_memory_engine_trajectory() {
    let snap = run_engine_trajectory(InMemoryStore::new());
    assert_eq!(snap.review_count, 2);
}

#[cfg(feature = "sqlite")]
#[test]
fn sqlite_crud_and_upsert_preserves_dependents() {
    let store = SqliteStore::open_in_memory().expect("open in-memory sqlite");
    assert_concept_crud_and_upsert_preserves_dependents(store);
}

#[cfg(feature = "sqlite")]
#[test]
fn sqlite_links_upsert_and_validation() {
    let store = SqliteStore::open_in_memory().expect("open in-memory sqlite");
    assert_links_upsert_rationale_and_reject_missing_endpoints(store);
}

#[cfg(feature = "sqlite")]
#[test]
fn sqlite_scope_isolation() {
    let store = SqliteStore::open_in_memory().expect("open in-memory sqlite");
    assert_multi_tenant_scope_isolation(store);
}

#[cfg(feature = "sqlite")]
#[test]
fn sqlite_state_and_review_roundtrip() {
    let store = SqliteStore::open_in_memory().expect("open in-memory sqlite");
    assert_state_and_review_history_roundtrip(store);
}

#[cfg(feature = "sqlite")]
#[test]
fn sqlite_and_in_memory_engine_parity() {
    let mem = run_engine_trajectory(InMemoryStore::new());
    let sql = run_engine_trajectory(SqliteStore::open_in_memory().expect("open in-memory sqlite"));
    assert_eq!(mem, sql);
}

#[cfg(feature = "sqlite")]
struct TempDbGuard {
    dir: std::path::PathBuf,
    db_path: std::path::PathBuf,
}

#[cfg(feature = "sqlite")]
impl TempDbGuard {
    fn new(label: &str) -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let pid = std::process::id();
        let dir = std::env::temp_dir().join(format!("bunyan-mnemonic-{label}-{pid}-{nanos}"));
        let db_path = dir.join("nested").join("mnemonic.db");
        Self { dir, db_path }
    }
}

#[cfg(feature = "sqlite")]
impl Drop for TempDbGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

#[cfg(feature = "sqlite")]
#[test]
fn sqlite_file_persistence_wal_fk_and_reopen() {
    let guard = TempDbGuard::new("conformance");
    let scope = ScopeId::new("persisted");
    let t0 = Timestamp::from_ymd(2026, 12, 1);

    {
        let store = SqliteStore::open(&guard.db_path).expect("open file db");
        assert_eq!(store.schema_version().expect("version"), 1);
        assert_eq!(store.journal_mode().expect("journal"), "wal");
        assert!(store.foreign_keys_enabled().expect("fk enabled"));

        let mut engine = MnemonicEngine::with_defaults(store);
        engine
            .capture_concept(Concept::new(
                "wal",
                scope.clone(),
                "Write-Ahead Logging",
                "Append mutations sequentially before mutating in-place B-tree pages.",
                t0,
            ))
            .expect("capture wal");
        engine
            .capture_concept(Concept::new(
                "checkpoint",
                scope.clone(),
                "WAL Checkpoint",
                "Flush committed WAL frames back into the main database file and truncate log.",
                t0,
            ))
            .expect("capture checkpoint");
        engine
            .link_concepts(ConceptLink::new(
                scope.clone(),
                "checkpoint",
                "wal",
                LinkKind::Requires,
                t0,
            ))
            .expect("link");
        engine
            .record_review(
                &scope,
                &ConceptId::new("wal"),
                Rating::Good,
                t0,
                Some("Why does WAL avoid random page writes on commit?".to_owned()),
                Some("Sequential append + fsync suffices for durability.".to_owned()),
            )
            .expect("review 1");
        engine
            .record_review(
                &scope,
                &ConceptId::new("wal"),
                Rating::Easy,
                t0.plus_days(4.0),
                None,
                None,
            )
            .expect("review 2");
    }

    // Reopen same database file: migrations must be idempotent and all records intact.
    let reopened = SqliteStore::open(&guard.db_path).expect("reopen file db");
    assert_eq!(reopened.schema_version().expect("version"), 1);
    assert_eq!(reopened.journal_mode().expect("journal"), "wal");
    assert!(reopened.foreign_keys_enabled().expect("fk enabled"));

    assert_eq!(reopened.list_concepts(&scope).unwrap().len(), 2);
    assert_eq!(reopened.list_links(&scope).unwrap().len(), 1);
    let state = reopened
        .get_state(&scope, &ConceptId::new("wal"))
        .unwrap()
        .expect("state persisted");
    assert_eq!(state.review_count, 2);
    assert_eq!(
        reopened
            .list_reviews(&scope, &ConceptId::new("wal"))
            .unwrap()
            .len(),
        2
    );
}
