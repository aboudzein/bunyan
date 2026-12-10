//! The in-memory store serializes whole and grounds the same way after a reload.

use bunyan_ground::{
    EntityType, ExternalKey, GateDecision, GroundEngine, GroundStore, InMemoryGroundStore,
    IngestBatch, Mention, ResolutionStage, ScopeId, Timestamp,
};

#[test]
fn a_reloaded_store_links_the_same_external_key_to_the_same_entity() {
    let scope = ScopeId::new("hut");
    let t0 = Timestamp::from_ymd_hms(2026, 12, 10, 9, 0, 0);
    let mut engine = GroundEngine::with_defaults(InMemoryGroundStore::new());
    engine
        .ingest(IngestBatch::new(
            scope.clone(),
            vec![
                Mention::new("m1", scope.clone(), "PR 42", EntityType::Unknown, t0)
                    .with_external_key(ExternalKey::exclusive("pr", "acme/app#42")),
            ],
            vec![],
        ))
        .expect("first");
    let entities = engine.store().list_entities(&scope).expect("entities");
    assert_eq!(entities.len(), 1);
    let entity = entities[0].id.clone();

    let json = serde_json::to_string(engine.store()).expect("serialize");
    let store: InMemoryGroundStore = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(
        store.list_entities(&scope).expect("entities").len(),
        engine
            .store()
            .list_entities(&scope)
            .expect("entities")
            .len()
    );

    let mut reloaded = GroundEngine::with_defaults(store);
    let again = reloaded
        .ingest(IngestBatch::new(
            scope.clone(),
            vec![
                Mention::new(
                    "m2",
                    scope.clone(),
                    "#42",
                    EntityType::Unknown,
                    t0.plus_days(1),
                )
                .with_external_key(ExternalKey::exclusive("pr", "ACME/app#42")),
            ],
            vec![],
        ))
        .expect("again");
    assert_eq!(again.decisions[0].stage, ResolutionStage::Stage0ExternalKey);
    assert_eq!(
        again.decisions[0].decision,
        GateDecision::Link {
            target_entity: entity
        }
    );
}
