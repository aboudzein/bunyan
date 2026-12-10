//! Several support sets per dependent (Doyle's original TMS), held claims and the
//! trust table (LEDGER's write rules), and store snapshots.

use bunyan_revision::{
    Admission, Authority, Claim, ClaimId, ClaimStatus, Dependency, InMemoryRevisionStore,
    MAX_SUPPORT_SETS, RevisionEngine, RevisionError, RevisionOutcome, RevisionStore, ScopeId,
    SlotKey, Timestamp, TrustTable,
};

fn day(n: i64) -> Timestamp {
    Timestamp::from_ymd(2026, 12, 1).plus_days(n)
}

fn state(scope: &ScopeId, entity: &str) -> SlotKey {
    SlotKey::functional(scope.clone(), entity, "state")
}

fn assert_state(
    engine: &mut RevisionEngine<InMemoryRevisionStore>,
    scope: &ScopeId,
    id: &str,
    entity: &str,
    value: &str,
    at: i64,
    authority: Authority,
) -> bunyan_revision::RevisionReceipt {
    engine
        .assert_claim(Claim::new(
            id,
            state(scope, entity),
            value,
            day(at),
            day(at),
            authority,
        ))
        .expect("assert")
}

#[test]
fn an_ask_waiting_on_either_of_two_prs_falls_only_when_both_merge() {
    let scope = ScopeId::new("hut");
    let mut engine = RevisionEngine::with_defaults(InMemoryRevisionStore::new());
    assert_state(
        &mut engine,
        &scope,
        "pr1-open",
        "pr:1",
        "open",
        0,
        Authority::Inferred,
    );
    assert_state(
        &mut engine,
        &scope,
        "pr2-open",
        "pr:2",
        "open",
        0,
        Authority::Inferred,
    );
    engine
        .register_dependency(
            Dependency::new(
                scope.clone(),
                "ask:7",
                "ask",
                "Merge one of the two fixes",
                vec![ClaimId::new("pr1-open")],
                day(0),
            )
            .or_supported_by(["pr2-open"]),
        )
        .expect("register");

    let first = assert_state(
        &mut engine,
        &scope,
        "pr1-merged",
        "pr:1",
        "merged",
        1,
        Authority::Observed,
    );
    assert!(matches!(first.outcome, RevisionOutcome::Superseded { .. }));
    assert!(
        first.invalidation_events.is_empty(),
        "the second PR still justifies the ask"
    );
    assert_eq!(engine.stale_dependents(&scope).expect("stale"), Vec::new());

    let second = assert_state(
        &mut engine,
        &scope,
        "pr2-merged",
        "pr:2",
        "merged",
        2,
        Authority::Observed,
    );
    assert_eq!(second.invalidation_events.len(), 1);
    assert_eq!(second.invalidation_events[0].dependent_id.as_str(), "ask:7");
    assert_eq!(
        second.invalidation_events[0].invalidated_claim_id.as_str(),
        "pr2-open"
    );
    let stale = engine.stale_dependents(&scope).expect("stale");
    assert_eq!(stale.len(), 1);
    assert_eq!(stale[0].reasons.len(), 2);
}

#[test]
fn support_sets_are_bounded_and_never_empty() {
    let scope = ScopeId::new("hut");
    let mut engine = RevisionEngine::with_defaults(InMemoryRevisionStore::new());
    for i in 0..=MAX_SUPPORT_SETS {
        assert_state(
            &mut engine,
            &scope,
            &format!("c{i}"),
            &format!("e{i}"),
            "open",
            0,
            Authority::Inferred,
        );
    }
    let mut too_many = Dependency::new(
        scope.clone(),
        "d",
        "ask",
        "Ask",
        vec![ClaimId::new("c0")],
        day(0),
    );
    for i in 1..=MAX_SUPPORT_SETS {
        too_many = too_many.or_supported_by([format!("c{i}")]);
    }
    assert!(matches!(
        engine.register_dependency(too_many),
        Err(RevisionError::InvalidInput(_))
    ));

    let mut empty = Dependency::new(
        scope.clone(),
        "d",
        "ask",
        "Ask",
        vec![ClaimId::new("c0")],
        day(0),
    );
    empty.alternatives.push(Vec::new());
    assert!(matches!(
        engine.register_dependency(empty),
        Err(RevisionError::InvalidInput(_))
    ));

    let missing = Dependency::new(scope, "d", "ask", "Ask", vec![ClaimId::new("c0")], day(0))
        .or_supported_by(["nope"]);
    assert!(engine.register_dependency(missing).is_err());
}

#[test]
fn held_claims_never_set_supersede_or_invalidate() {
    let scope = ScopeId::new("hut");
    let trust = TrustTable::standard();
    let mut engine = RevisionEngine::with_defaults(InMemoryRevisionStore::new());
    assert_state(
        &mut engine,
        &scope,
        "pr1-open",
        "pr:1",
        "open",
        0,
        Authority::Observed,
    );
    engine
        .register_dependency(Dependency::new(
            scope.clone(),
            "ask:1",
            "ask",
            "Merge it",
            vec![ClaimId::new("pr1-open")],
            day(0),
        ))
        .expect("register");

    // The assistant says it merged: held, nothing moves.
    let said = trust.admit(
        "assistant",
        Claim::new(
            "said-merged",
            state(&scope, "pr:1"),
            "merged",
            day(1),
            day(1),
            Authority::Axiomatic,
        ),
    );
    assert_eq!(said.status, ClaimStatus::Held);
    let receipt = engine.assert_claim(said).expect("held");
    assert!(matches!(receipt.outcome, RevisionOutcome::Held { .. }));
    assert_eq!(receipt.invalidation_events, Vec::new());
    let active = engine.active_beliefs(&scope, day(2)).expect("active");
    assert_eq!(active.len(), 1);
    assert_eq!(active[0].value, "open");
    assert!(
        engine
            .as_of_bitemporal(&scope, day(1), day(3))
            .expect("lens")
            .iter()
            .all(|c| c.id.as_str() != "said-merged")
    );
    assert!(
        engine
            .as_of_valid_time(&scope, day(1))
            .expect("lens")
            .iter()
            .all(|c| c.id.as_str() != "said-merged")
    );

    // A tool reports the merge: it supersedes and the ask falls.
    let seen = trust.admit(
        "tool",
        Claim::new(
            "seen-merged",
            state(&scope, "pr:1"),
            "merged",
            day(2),
            day(2),
            Authority::Inferred,
        ),
    );
    assert_eq!(seen.authority, Authority::Observed);
    let receipt = engine.assert_claim(seen).expect("observed");
    assert!(matches!(
        receipt.outcome,
        RevisionOutcome::Superseded { .. }
    ));
    assert_eq!(receipt.invalidation_events.len(), 1);
    // The held claim stays as it was, for audit.
    let held = engine
        .store()
        .get_claim(&scope, &ClaimId::new("said-merged"))
        .expect("get")
        .expect("kept");
    assert_eq!(held.status, ClaimStatus::Held);
}

#[test]
fn trust_table_rules_and_fallback() {
    let trust = TrustTable::standard();
    assert_eq!(
        trust.admission("System"),
        Admission::Set(Authority::Authoritative)
    );
    assert_eq!(
        trust.admission(" user "),
        Admission::Set(Authority::Reported)
    );
    assert_eq!(trust.admission("assistant"), Admission::Hold);
    assert_eq!(trust.admission("rumour"), Admission::Hold);
    let open =
        TrustTable::empty(Admission::Set(Authority::Inferred)).with_rule("bot", Admission::Hold);
    assert_eq!(
        open.admission("rumour"),
        Admission::Set(Authority::Inferred)
    );
    assert_eq!(open.admission("BOT"), Admission::Hold);
}

#[test]
fn the_store_round_trips_through_json() {
    let scope = ScopeId::new("hut");
    let mut engine = RevisionEngine::with_defaults(InMemoryRevisionStore::new());
    assert_state(
        &mut engine,
        &scope,
        "a",
        "pr:1",
        "open",
        0,
        Authority::Inferred,
    );
    engine
        .register_dependency(
            Dependency::new(
                scope.clone(),
                "ask:1",
                "ask",
                "Ask",
                vec![ClaimId::new("a")],
                day(0),
            )
            .or_supported_by(["a"]),
        )
        .expect("register");
    assert_state(
        &mut engine,
        &scope,
        "b",
        "pr:1",
        "merged",
        1,
        Authority::Observed,
    );

    let json = serde_json::to_string(engine.store()).expect("serialize");
    let back: InMemoryRevisionStore = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(back.snapshot(), engine.store().snapshot());
    assert_eq!(
        back.list_dependencies(&scope).expect("deps")[0]
            .alternatives
            .len(),
        1
    );
    assert_eq!(
        back.list_invalidation_events(&scope).expect("events").len(),
        1
    );
    let again = InMemoryRevisionStore::from_snapshot(back.snapshot());
    assert_eq!(again.list_claims(&scope).expect("claims").len(), 2);
}

#[cfg(feature = "sqlite")]
#[test]
fn sqlite_keeps_alternative_support_sets() {
    let scope = ScopeId::new("hut");
    let mut engine = RevisionEngine::with_defaults(
        bunyan_revision::SqliteRevisionStore::open_in_memory().expect("open"),
    );
    for (id, entity) in [("a", "pr:1"), ("b", "pr:2")] {
        engine
            .assert_claim(Claim::new(
                id,
                state(&scope, entity),
                "open",
                day(0),
                day(0),
                Authority::Inferred,
            ))
            .expect("assert");
    }
    engine
        .register_dependency(
            Dependency::new(
                scope.clone(),
                "ask:1",
                "ask",
                "Ask",
                vec![ClaimId::new("a")],
                day(0),
            )
            .or_supported_by(["b"]),
        )
        .expect("register");
    let deps = engine.store().list_dependencies(&scope).expect("deps");
    assert_eq!(deps[0].alternatives, vec![vec![ClaimId::new("b")]]);
    let receipt = engine
        .assert_claim(Claim::new(
            "a2",
            state(&scope, "pr:1"),
            "merged",
            day(1),
            day(1),
            Authority::Observed,
        ))
        .expect("merge");
    assert_eq!(receipt.invalidation_events, Vec::new());
}
