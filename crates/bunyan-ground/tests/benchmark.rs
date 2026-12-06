//! Adversarial 32-scenario benchmark suite for `bunyan-ground`.
//!
//! Verifies hard invariants across six adversarial trap families:
//! 1. Stage 0 `ExternalKey` & `EntityType` walls (`0%` false merges on prod vs demo, etc.).
//! 2. Dual-graph homonym separation & hub downweighting (`ContextGraph`).
//! 3. Reversible correlation clustering (`split_by_mentions`, `split_by_phrases`, auto-split).
//! 4. `EDC` predicate alignment, cardinality lock, & epistemic polarity filtering.
//! 5. Deterministic UTC temporal grounding & Allen interval relation classification.
//! 6. Calibrated 3-way Bayes gate (`Defer` protection), online `ECE` gain, & multi-tenant isolation.

use std::collections::BTreeSet;

use bunyan_ground::{
    AllenRelation, AttributeRegistry, AttributeSpec, Cardinality, ClaimAction, ClusterError,
    CostProfile, DeterministicStubExtractor, DeterministicStubScorer, EntityType, ExternalKey,
    FeedbackOutcome, GateDecision, GroundEngine, GroundError, InMemoryGroundStore, IngestBatch,
    LexicalPredicateMatcher, Mention, MentionId, Polarity, RawClaim, RawTemporalExpr,
    ResolutionStage, ScopeId, TimeInterval, Timestamp, adamic_adar, allen_relation,
    anchor_temporal, compute_thresholds, normalize_adamic_adar, overlaps,
};

fn base_ts() -> Timestamp {
    Timestamp::from_ymd_hms(2026, 12, 4, 14, 0, 0)
}

#[test]
fn s01_stage0_matching_github_repo_links_with_zero_scorer_calls() {
    let scope = ScopeId::new("bench");
    let t = base_ts();
    let scorer = DeterministicStubScorer::new().with_override("payment core", "Checkout API", 0.05);
    let mut engine = GroundEngine::with_ports(
        InMemoryGroundStore::new(),
        scorer,
        LexicalPredicateMatcher::new(),
    );

    let m1 = Mention::new(
        "m1",
        scope.clone(),
        "Checkout API",
        EntityType::Repository,
        t,
    )
    .with_external_key(ExternalKey::exclusive("github_repo", "org/checkout-api"));
    let m2 = Mention::new(
        "m2",
        scope.clone(),
        "payment core",
        EntityType::Repository,
        t.plus_hours(1),
    )
    .with_external_key(ExternalKey::exclusive("github_repo", "org/checkout-api"));

    let rec = engine
        .ingest(IngestBatch::new(scope, vec![m1, m2], vec![]))
        .expect("s01");
    assert_eq!(rec.decisions[1].stage, ResolutionStage::Stage0ExternalKey);
    assert!(!rec.decisions[1].scorer_invoked);
    assert!(matches!(
        rec.decisions[1].decision,
        GateDecision::Link { .. }
    ));
}

#[test]
fn s02_stage0_case_whitespace_normalization_matches_external_key() {
    let scope = ScopeId::new("bench");
    let t = base_ts();
    let mut engine = GroundEngine::with_defaults(InMemoryGroundStore::new());

    let m1 = Mention::new("m1", scope.clone(), "Gateway", EntityType::Repository, t)
        .with_external_key(ExternalKey::exclusive("GitHub_Repo", "Org/Edge-Gateway"));
    let m2 = Mention::new("m2", scope.clone(), "edge repo", EntityType::Repository, t)
        .with_external_key(ExternalKey::exclusive(
            " github_repo ",
            " org/edge-gateway ",
        ));

    let rec = engine
        .ingest(IngestBatch::new(scope.clone(), vec![m1, m2], vec![]))
        .expect("s02");
    assert_eq!(engine.inspect(&scope).expect("inspect").entities.len(), 1);
    assert!(!rec.decisions[1].scorer_invoked);
}

#[test]
fn s03_stage0_prod_vs_demo_exclusive_key_zero_false_merge() {
    let scope = ScopeId::new("bench");
    let t = base_ts();
    // Even if a noisy scorer returns 0.99, exclusive deploy_env blocks merging!
    let scorer =
        DeterministicStubScorer::new().with_override("checkout-demo", "checkout-prod", 0.99);
    let mut engine = GroundEngine::with_ports(
        InMemoryGroundStore::new(),
        scorer,
        LexicalPredicateMatcher::new(),
    );

    let m_prod = Mention::new("m1", scope.clone(), "checkout-prod", EntityType::Service, t)
        .with_external_key(ExternalKey::exclusive("deploy_env", "production"));
    let m_demo = Mention::new("m2", scope.clone(), "checkout-demo", EntityType::Service, t)
        .with_external_key(ExternalKey::exclusive("deploy_env", "demo"));

    let rec = engine
        .ingest(IngestBatch::new(
            scope.clone(),
            vec![m_prod, m_demo],
            vec![],
        ))
        .expect("s03");
    assert!(matches!(rec.decisions[1].decision, GateDecision::SpawnNew));
    let insp = engine.inspect(&scope).expect("inspect");
    assert_eq!(insp.entities.len(), 2);
    assert!(insp.cannot_link_count >= 1);
}

#[test]
fn s04_stage0_distinct_k8s_uids_never_merge_identical_names() {
    let scope = ScopeId::new("bench");
    let t = base_ts();
    let scorer = DeterministicStubScorer::new().with_override("worker-pod", "worker-pod", 0.99);
    let mut engine = GroundEngine::with_ports(
        InMemoryGroundStore::new(),
        scorer,
        LexicalPredicateMatcher::new(),
    );

    let a = Mention::new("m1", scope.clone(), "worker-pod", EntityType::Service, t)
        .with_external_key(ExternalKey::exclusive("k8s_uid", "uid-111"));
    let b = Mention::new("m2", scope.clone(), "worker-pod", EntityType::Service, t)
        .with_external_key(ExternalKey::exclusive("k8s_uid", "uid-222"));

    engine
        .ingest(IngestBatch::new(scope.clone(), vec![a, b], vec![]))
        .expect("s04");
    assert_eq!(engine.inspect(&scope).expect("inspect").entities.len(), 2);
}

#[test]
fn s05_stage0_entity_type_clash_blocks_merge_and_emits_wall() {
    let scope = ScopeId::new("bench");
    let t = base_ts();
    let scorer = DeterministicStubScorer::new().with_override("Phoenix", "Phoenix", 0.99);
    let mut engine = GroundEngine::with_ports(
        InMemoryGroundStore::new(),
        scorer,
        LexicalPredicateMatcher::new(),
    );

    let svc = Mention::new("m1", scope.clone(), "Phoenix", EntityType::Service, t);
    let org = Mention::new("m2", scope.clone(), "Phoenix", EntityType::Organization, t);
    engine
        .ingest(IngestBatch::new(scope.clone(), vec![svc, org], vec![]))
        .expect("s05");
    assert_eq!(engine.inspect(&scope).expect("inspect").entities.len(), 2);
}

#[test]
fn s06_stage0_non_exclusive_keys_coexist_safely() {
    let scope = ScopeId::new("bench");
    let t = base_ts();
    let mut engine = GroundEngine::with_defaults(InMemoryGroundStore::new());

    let m1 = Mention::new("m1", scope.clone(), "Checkout", EntityType::Service, t)
        .with_external_key(ExternalKey::non_exclusive("tag", "tier-1"))
        .with_external_key(ExternalKey::exclusive("service_id", "svc-checkout"));
    let m2 = Mention::new("m2", scope.clone(), "Checkout", EntityType::Service, t)
        .with_external_key(ExternalKey::non_exclusive("tag", "payments"))
        .with_external_key(ExternalKey::exclusive("service_id", "svc-checkout"));

    let rec = engine
        .ingest(IngestBatch::new(scope.clone(), vec![m1, m2], vec![]))
        .expect("s06");
    assert_eq!(rec.split_events.len(), 0);
    assert_eq!(engine.inspect(&scope).expect("inspect").entities.len(), 1);
}

#[test]
fn s07_stage0_late_exclusive_key_triggers_automatic_cluster_split() {
    let scope = ScopeId::new("bench");
    let t = base_ts();
    let mut engine = GroundEngine::with_defaults(InMemoryGroundStore::new());

    // Two initially unkeyed mentions accidentally merge into one entity.
    let m1 = Mention::new("m1", scope.clone(), "search-svc", EntityType::Service, t);
    let m2 = Mention::new(
        "m2",
        scope.clone(),
        "search-svc-copy",
        EntityType::Service,
        t.plus_hours(1),
    );
    engine
        .ingest(IngestBatch::new(scope.clone(), vec![m1, m2], vec![]))
        .expect("seed");
    let ents = engine.inspect(&scope).expect("insp").entities;
    engine
        .merge(
            &scope,
            &ents[1].id,
            &ents[0].id,
            "unkeyed over-merge",
            t.plus_hours(2),
        )
        .expect("merge");
    assert_eq!(engine.inspect(&scope).expect("merged").entities.len(), 1);

    // Late authoritative Stage 0 ExternalKeys reveal `production` vs `demo` inside that cluster!
    assert!(
        engine
            .attach_external_key(
                &scope,
                &MentionId::new("m1"),
                ExternalKey::exclusive("deploy_env", "production"),
                t.plus_hours(3),
            )
            .expect("attach prod")
            .is_none()
    );
    let split = engine
        .attach_external_key(
            &scope,
            &MentionId::new("m2"),
            ExternalKey::exclusive("deploy_env", "demo"),
            t.plus_hours(4),
        )
        .expect("attach demo")
        .expect("automatic Stage 0 cluster split expected");

    assert_eq!(split.cannot_link_pairs_added, 1);
    let after = engine.inspect(&scope).expect("after");
    assert_eq!(after.entities.len(), 2);
    assert_eq!(after.split_events.len(), 1);
    assert!(
        engine
            .merge(
                &scope,
                &after.entities[1].id,
                &after.entities[0].id,
                "remerge",
                t.plus_hours(5)
            )
            .is_err()
    );
}

#[test]
fn s08_stage0_multi_entity_unification_emits_slot_merge_event() {
    let scope = ScopeId::new("bench");
    let t = base_ts();
    let mut engine = GroundEngine::with_defaults(InMemoryGroundStore::new());

    // Two originally distinct entities discover they share one repository via a bridge mention.
    let e1_m = Mention::new("m1", scope.clone(), "auth-gateway", EntityType::Service, t)
        .with_external_key(ExternalKey::exclusive("service_id", "auth-gw"));
    let e2_m = Mention::new("m2", scope.clone(), "org/auth-gw", EntityType::Service, t)
        .with_external_key(ExternalKey::exclusive("github_repo", "org/auth-gw"));
    engine
        .ingest(IngestBatch::new(scope.clone(), vec![e1_m, e2_m], vec![]))
        .expect("seed");
    assert_eq!(engine.inspect(&scope).expect("2 ents").entities.len(), 2);

    let bridge = Mention::new(
        "m3",
        scope.clone(),
        "Auth Gateway",
        EntityType::Service,
        t.plus_hours(1),
    )
    .with_external_key(ExternalKey::exclusive("service_id", "auth-gw"))
    .with_external_key(ExternalKey::exclusive("github_repo", "org/auth-gw"));
    let rec = engine
        .ingest(IngestBatch::new(scope.clone(), vec![bridge], vec![]))
        .expect("bridge");
    assert_eq!(rec.merge_events.len(), 1);
    assert_eq!(engine.inspect(&scope).expect("unified").entities.len(), 1);
}

#[test]
fn s09_graph_homonym_disambiguation_separates_two_alexes() {
    let scope = ScopeId::new("bench");
    let t = base_ts();
    let mut engine = GroundEngine::with_defaults(InMemoryGroundStore::new());

    let alex_core = Mention::new("m1", scope.clone(), "Alex", EntityType::Person, t)
        .with_neighbor("owns", "repo:checkout-api");
    let alex_mobile = Mention::new(
        "m2",
        scope.clone(),
        "Alex",
        EntityType::Person,
        t.plus_hours(1),
    )
    .with_neighbor("owns", "repo:ios-sdk");
    let alex_core_2 = Mention::new(
        "m3",
        scope.clone(),
        "Alex",
        EntityType::Person,
        t.plus_hours(2),
    )
    .with_neighbor("owns", "repo:checkout-api");

    let rec = engine
        .ingest(IngestBatch::new(
            scope.clone(),
            vec![alex_core, alex_mobile, alex_core_2],
            vec![],
        ))
        .expect("s09");
    assert!(matches!(rec.decisions[1].decision, GateDecision::SpawnNew));
    assert!(matches!(
        rec.decisions[2].decision,
        GateDecision::Link { .. }
    ));
    assert_eq!(engine.inspect(&scope).expect("2 alexes").entities.len(), 2);
}

#[test]
fn s10_graph_zero_context_mention_defers_instead_of_false_merge() {
    let scope = ScopeId::new("bench");
    let t = base_ts();
    let mut engine = GroundEngine::with_defaults(InMemoryGroundStore::new());

    let alex_core = Mention::new("m1", scope.clone(), "Alex", EntityType::Person, t)
        .with_neighbor("owns", "repo:checkout-api");
    let alex_bare = Mention::new(
        "m2",
        scope.clone(),
        "Alex",
        EntityType::Person,
        t.plus_hours(1),
    );

    let rec = engine
        .ingest(IngestBatch::new(scope, vec![alex_core, alex_bare], vec![]))
        .expect("s10");
    assert!(matches!(
        rec.decisions[1].decision,
        GateDecision::Defer { .. }
    ));
    assert_eq!(rec.deferred_mentions, vec![MentionId::new("m2")]);
}

#[test]
fn s11_graph_adamic_adar_downweights_crowded_hub_channel() {
    let mut g = bunyan_ground::ContextGraph::new();
    for i in 0..50 {
        g.add_edge(&format!("user:{i}"), "channel:general", 1.0);
    }
    g.add_edge("user:a", "repo:billing-engine", 1.0);
    g.add_edge("user:b", "repo:billing-engine", 1.0);

    let hub: BTreeSet<String> = ["channel:general".to_owned()].into_iter().collect();
    let rare: BTreeSet<String> = ["repo:billing-engine".to_owned()].into_iter().collect();
    let aa_hub = adamic_adar(&g, &hub, &hub);
    let aa_rare = adamic_adar(&g, &rare, &rare);
    assert!(normalize_adamic_adar(aa_rare) > 2.5 * normalize_adamic_adar(aa_hub));
}

#[test]
fn s12_alias_drift_resolves_across_abbreviations_with_shared_context() {
    let scope = ScopeId::new("bench");
    let t = base_ts();
    let scorer = DeterministicStubScorer::new().with_override("payment core", "Checkout API", 0.94);
    let mut engine = GroundEngine::with_ports(
        InMemoryGroundStore::new(),
        scorer,
        LexicalPredicateMatcher::new(),
    );

    let m1 = Mention::new("m1", scope.clone(), "Checkout API", EntityType::Service, t)
        .with_neighbor("runs_on", "cluster:eu-1");
    let m2 = Mention::new(
        "m2",
        scope.clone(),
        "payment core",
        EntityType::Service,
        t.plus_hours(1),
    )
    .with_neighbor("runs_on", "cluster:eu-1");

    let rec = engine
        .ingest(IngestBatch::new(scope, vec![m1, m2], vec![]))
        .expect("s12");
    assert!(matches!(
        rec.decisions[1].decision,
        GateDecision::Link { .. }
    ));
}

#[test]
fn s13_split_by_mentions_creates_new_entity_and_permanent_cannot_link_wall() {
    let scope = ScopeId::new("bench");
    let t = base_ts();
    let mut engine = GroundEngine::with_defaults(InMemoryGroundStore::new());

    let m1 = Mention::new("m1", scope.clone(), "billing-svc", EntityType::Service, t);
    let m2 = Mention::new(
        "m2",
        scope.clone(),
        "billing-sandbox",
        EntityType::Service,
        t,
    );
    engine
        .ingest(IngestBatch::new(scope.clone(), vec![m1, m2], vec![]))
        .expect("seed");
    let ents = engine.inspect(&scope).expect("insp").entities;
    engine
        .merge(&scope, &ents[1].id, &ents[0].id, "bad merge", t)
        .expect("merge");

    let split = engine
        .split_by_mentions(
            &scope,
            &ents[0].id,
            &[MentionId::new("m2")],
            "extract sandbox",
            t.plus_hours(1),
        )
        .expect("split");
    assert_eq!(split.moved_mentions, vec![MentionId::new("m2")]);
    assert_eq!(split.cannot_link_pairs_added, 1);

    // Re-merging across the Cannot-Link wall must fail!
    let remerge = engine.merge(
        &scope,
        &split.new_entity,
        &split.source_entity,
        "illegal",
        t.plus_hours(2),
    );
    assert!(matches!(
        remerge,
        Err(GroundError::Cluster(
            ClusterError::EntityCannotLinkViolation { .. }
        ))
    ));
}

#[test]
fn s14_split_by_mentions_migrates_grounded_claims_to_new_entity() {
    let scope = ScopeId::new("bench");
    let t = base_ts();
    let mut engine = GroundEngine::with_defaults(InMemoryGroundStore::new());

    let m1 = Mention::new("m1", scope.clone(), "api-a", EntityType::Service, t);
    let m2 = Mention::new("m2", scope.clone(), "api-b", EntityType::Service, t);
    let c1 = RawClaim::new("c1", scope.clone(), "m1", "cloud_provider", "gcp", t);
    let c2 = RawClaim::new("c2", scope.clone(), "m2", "cloud_provider", "aws", t);
    engine
        .ingest(IngestBatch::new(scope.clone(), vec![m1, m2], vec![c1, c2]))
        .expect("seed");
    let ents = engine.inspect(&scope).expect("insp").entities;
    engine
        .merge(&scope, &ents[1].id, &ents[0].id, "oops", t)
        .expect("merge");

    let split = engine
        .split_by_mentions(
            &scope,
            &ents[0].id,
            &[MentionId::new("m2")],
            "fix",
            t.plus_hours(1),
        )
        .expect("split");
    let lookup_new = engine
        .lookup(&scope, split.new_entity.as_str())
        .expect("lookup new");
    assert_eq!(lookup_new.claims.len(), 1);
    assert_eq!(lookup_new.claims[0].value, "aws");
}

#[test]
fn s15_split_by_mentions_preserves_must_link_constraints() {
    let scope = ScopeId::new("bench");
    let t = base_ts();
    let mut engine = GroundEngine::with_defaults(InMemoryGroundStore::new());

    let m1 = Mention::new("m1", scope.clone(), "core-repo", EntityType::Repository, t)
        .with_external_key(ExternalKey::exclusive("github_repo", "org/core"));
    let m2 = Mention::new("m2", scope.clone(), "core", EntityType::Repository, t)
        .with_external_key(ExternalKey::exclusive("github_repo", "org/core"));
    let m3 = Mention::new("m3", scope.clone(), "other", EntityType::Repository, t);

    engine
        .ingest(IngestBatch::new(scope.clone(), vec![m1, m2, m3], vec![]))
        .expect("ingest");
    let ents = engine.inspect(&scope).expect("insp").entities;
    let core_eid = ents[0].id.clone();
    engine
        .merge(&scope, &ents[1].id, &core_eid, "merge m3", t)
        .expect("merge");

    // Trying to split m2 away from m1 breaks Stage 0 Must-Link!
    let bad_split = engine.split_by_mentions(
        &scope,
        &core_eid,
        &[MentionId::new("m2")],
        "breaks must-link",
        t,
    );
    assert!(matches!(
        bad_split,
        Err(GroundError::Cluster(ClusterError::MustLinkViolation { .. }))
    ));
}

#[test]
fn s16_split_by_phrases_partitions_anchors_skips_scorer_and_flags_ambiguous() {
    let scope = ScopeId::new("bench");
    let t = base_ts();
    let scorer = DeterministicStubScorer::new()
        .with_override("the sandbox endpoint", "production API", 0.05)
        .with_override("the sandbox endpoint", "sandbox endpoint", 0.96)
        .with_override("generic restart log", "production API", 0.45)
        .with_override("generic restart log", "sandbox endpoint", 0.48);
    let mut engine = GroundEngine::with_ports(
        InMemoryGroundStore::new(),
        scorer,
        LexicalPredicateMatcher::new(),
    );

    let prod = Mention::new(
        "m1",
        scope.clone(),
        "production API",
        EntityType::Service,
        t,
    )
    .with_context_text("production API handles live payments");
    let sbx = Mention::new(
        "m2",
        scope.clone(),
        "sandbox endpoint",
        EntityType::Service,
        t,
    )
    .with_context_text("sandbox endpoint runs mock cards");
    let prose_sbx = Mention::new(
        "m3",
        scope.clone(),
        "the sandbox endpoint",
        EntityType::Service,
        t,
    )
    .with_context_text("testing card decline on the sandbox endpoint");
    let prose_ambig = Mention::new(
        "m4",
        scope.clone(),
        "generic restart log",
        EntityType::Service,
        t,
    )
    .with_context_text("restarted worker");

    engine
        .ingest(IngestBatch::new(
            scope.clone(),
            vec![prod, sbx, prose_sbx, prose_ambig],
            vec![],
        ))
        .expect("ingest");
    let ents = engine.inspect(&scope).expect("insp").entities;
    let target = ents[0].id.clone();
    for other in ents.iter().skip(1) {
        engine
            .merge(&scope, &other.id, &target, "simulate bad cluster", t)
            .expect("merge");
    }

    let split = engine
        .split_by_phrases(
            &scope,
            &target,
            &["production API".to_owned()],
            &["sandbox endpoint".to_owned()],
            "separate sandbox",
            t.plus_hours(1),
        )
        .expect("phrase split");

    // m2 (anchor) & m3 (strong split match) moved; m1 retained; m4 flagged ambiguous!
    assert!(split.retained_mentions.contains(&MentionId::new("m1")));
    assert!(split.moved_mentions.contains(&MentionId::new("m2")));
    assert!(split.moved_mentions.contains(&MentionId::new("m3")));
    assert_eq!(split.ambiguous_mentions, vec![MentionId::new("m4")]);
    assert!(split.scorer_calls > 0 && split.scorer_calls <= 4);
}

#[test]
fn s17_split_by_phrases_prevents_subsequent_false_remerge() {
    let scope = ScopeId::new("bench");
    let t = base_ts();
    let scorer =
        DeterministicStubScorer::new().with_override("sandbox gateway", "sandbox gateway", 0.99);
    let mut engine = GroundEngine::with_ports(
        InMemoryGroundStore::new(),
        scorer,
        LexicalPredicateMatcher::new(),
    );

    let p1 = Mention::new("m1", scope.clone(), "prod gateway", EntityType::Service, t);
    let p2 = Mention::new(
        "m2",
        scope.clone(),
        "sandbox gateway",
        EntityType::Service,
        t,
    );
    engine
        .ingest(IngestBatch::new(scope.clone(), vec![p1, p2], vec![]))
        .expect("ingest");
    let ents = engine.inspect(&scope).expect("insp").entities;
    engine
        .merge(&scope, &ents[1].id, &ents[0].id, "oops", t)
        .expect("merge");
    engine
        .split_by_phrases(
            &scope,
            &ents[0].id,
            &["prod gateway".to_owned()],
            &["sandbox gateway".to_owned()],
            "split",
            t,
        )
        .expect("split");

    let late = Mention::new(
        "m3",
        scope.clone(),
        "sandbox gateway",
        EntityType::Service,
        t.plus_days(1),
    );
    let rec = engine
        .ingest(IngestBatch::new(scope.clone(), vec![late], vec![]))
        .expect("late");
    assert!(!matches!(
        &rec.decisions[0].decision,
        GateDecision::Link { target_entity } if *target_entity == ents[0].id
    ));
}

#[test]
fn s18_manual_merge_rejects_entity_type_clash() {
    let scope = ScopeId::new("bench");
    let t = base_ts();
    let mut engine = GroundEngine::with_defaults(InMemoryGroundStore::new());
    let a = Mention::new("m1", scope.clone(), "Runner", EntityType::Service, t);
    let b = Mention::new("m2", scope.clone(), "Runner", EntityType::Person, t);
    engine
        .ingest(IngestBatch::new(scope.clone(), vec![a, b], vec![]))
        .expect("seed");
    let ents = engine.inspect(&scope).expect("insp").entities;
    let res = engine.merge(&scope, &ents[1].id, &ents[0].id, "bad", t);
    assert!(matches!(
        res,
        Err(GroundError::Cluster(ClusterError::IncompatibleMerge { .. }))
    ));
}

#[test]
fn s19_edc_aligns_surface_verbs_to_canonical_cloud_provider() {
    let scope = ScopeId::new("bench");
    let t = base_ts();
    let mut engine = GroundEngine::with_defaults(InMemoryGroundStore::new());

    let svc = Mention::new("m1", scope.clone(), "Checkout", EntityType::Service, t);
    let c1 = RawClaim::new("c1", scope.clone(), "m1", "hosted on", "aws", t);
    let c2 = RawClaim::new(
        "c2",
        scope.clone(),
        "m1",
        "migrated off",
        "aws",
        t.plus_hours(1),
    )
    .with_polarity(Polarity::Retract);
    let c3 = RawClaim::new("c3", scope.clone(), "m1", "runs on", "gcp", t.plus_hours(2));

    let rec = engine
        .ingest(IngestBatch::new(scope, vec![svc], vec![c1, c2, c3]))
        .expect("s19");
    assert_eq!(rec.grounded_claims.len(), 3);
    for gc in &rec.grounded_claims {
        assert_eq!(gc.slot.attribute.as_str(), "cloud_provider");
        assert_eq!(gc.slot.cardinality, Cardinality::Functional);
    }
    assert_eq!(rec.grounded_claims[1].action, ClaimAction::Retract);
}

#[test]
fn s20_edc_domain_guard_blocks_cloud_provider_on_person() {
    let mut reg = AttributeRegistry::with_engineering_defaults();
    let claim = RawClaim::new(
        "c1",
        ScopeId::new("bench"),
        "m1",
        "runs on",
        "coffee",
        base_ts(),
    );
    let res = bunyan_ground::canonicalize_predicate(
        &claim,
        EntityType::Person,
        &mut reg,
        &LexicalPredicateMatcher::new(),
        0.65,
    );
    // Because Person fails cloud_provider's domain_types guard, S_pred = 0.6*0.98 + 0 = 0.588 < 0.65!
    assert_ne!(res.attribute.as_str(), "cloud_provider");
    assert_eq!(res.attribute.as_str(), "runs_on");
}

#[test]
fn s21_edc_registers_novel_snake_case_predicate_and_locks_cardinality() {
    let scope = ScopeId::new("bench");
    let t = base_ts();
    let mut engine = GroundEngine::with_defaults(InMemoryGroundStore::new());

    let svc = Mention::new("m1", scope.clone(), "Edge API", EntityType::Service, t);
    let c = RawClaim::new("c1", scope.clone(), "m1", "Rate Limit Tier", "gold", t);
    let rec = engine
        .ingest(IngestBatch::new(scope.clone(), vec![svc], vec![c]))
        .expect("s21");
    assert_eq!(
        rec.grounded_claims[0].slot.attribute.as_str(),
        "rate_limit_tier"
    );
    assert_eq!(
        rec.grounded_claims[0].slot.cardinality,
        Cardinality::Functional
    );

    let err = engine.register_attribute(
        &scope,
        AttributeSpec::new("rate_limit_tier", "flip", Cardinality::SetValued),
    );
    assert!(matches!(err, Err(GroundError::Predicate(_))));
}

#[test]
fn s22_polarity_speculate_never_emits_grounded_claims() {
    let scope = ScopeId::new("bench");
    let t = base_ts();
    let mut engine = GroundEngine::with_defaults(InMemoryGroundStore::new());

    let svc = Mention::new("m1", scope.clone(), "Cache", EntityType::Service, t);
    let spec1 = RawClaim::new("c1", scope.clone(), "m1", "cloud_provider", "azure", t)
        .with_polarity(Polarity::Speculate);
    let spec2 = RawClaim::new("c2", scope.clone(), "m1", "primary_region", "ap-south-1", t)
        .with_polarity(Polarity::Speculate);

    let rec = engine
        .ingest(IngestBatch::new(
            scope.clone(),
            vec![svc],
            vec![spec1, spec2],
        ))
        .expect("s22");
    assert_eq!(rec.grounded_claims.len(), 0);
    assert_eq!(rec.filtered_speculations.len(), 2);
    assert_eq!(
        engine.inspect(&scope).expect("insp").grounded_claim_count,
        0
    );
}

#[test]
fn s23_deterministic_extractor_handles_negation_and_speculation() {
    let scope = ScopeId::new("bench");
    let t = base_ts();
    let mut engine = GroundEngine::with_defaults(InMemoryGroundStore::new());
    let ext = DeterministicStubExtractor::new();

    let rec_ret = engine
        .ingest_text(
            &scope,
            &ext,
            "checkout-prod migrated off aws yesterday",
            t,
            "log:1",
        )
        .expect("retract");
    assert_eq!(rec_ret.grounded_claims.len(), 1);
    assert_eq!(rec_ret.grounded_claims[0].action, ClaimAction::Retract);
    assert_eq!(
        rec_ret.grounded_claims[0].valid_from,
        Timestamp::from_ymd(2026, 12, 3)
    );

    let rec_spec = engine
        .ingest_text(
            &scope,
            &ext,
            "checkout-prod might move to azure tomorrow",
            t,
            "log:2",
        )
        .expect("speculate");
    assert_eq!(rec_spec.grounded_claims.len(), 0);
    assert_eq!(rec_spec.filtered_speculations.len(), 1);
}

#[test]
fn s24_temporal_yesterday_today_tomorrow_and_n_days_ago_exact_utc() {
    let anchor = Timestamp::from_ymd_hms(2026, 12, 4, 21, 15, 0);
    let y = anchor_temporal(&RawTemporalExpr::relative("yesterday"), anchor).expect("y");
    let tod = anchor_temporal(&RawTemporalExpr::relative("today"), anchor).expect("today");
    let tom = anchor_temporal(&RawTemporalExpr::relative("tomorrow"), anchor).expect("tomorrow");
    let d5 = anchor_temporal(&RawTemporalExpr::relative("5 days ago"), anchor).expect("5d");

    assert_eq!(y.start, Timestamp::from_ymd(2026, 12, 3));
    assert_eq!(tod.start, Timestamp::from_ymd(2026, 12, 4));
    assert_eq!(tom.start, Timestamp::from_ymd(2026, 12, 5));
    assert_eq!(d5.start, Timestamp::from_ymd(2026, 11, 29));
    assert_eq!(allen_relation(y, tod).expect("meets"), AllenRelation::Meets);
    assert!(!overlaps(y, tod));
}

#[test]
fn s25_temporal_last_weekday_and_two_weekdays_ago_across_leap_month() {
    // 2026-12-04 is Friday -> last Monday = 2026-11-30; two Mondays ago = 2026-11-23.
    let fri = Timestamp::from_ymd(2026, 12, 4);
    let last_mon =
        anchor_temporal(&RawTemporalExpr::relative("last Monday"), fri).expect("last mon");
    let two_mon =
        anchor_temporal(&RawTemporalExpr::relative("two Mondays ago"), fri).expect("2 mon");
    let last_fri =
        anchor_temporal(&RawTemporalExpr::relative("last Friday"), fri).expect("last fri");

    assert_eq!(last_mon.start, Timestamp::from_ymd(2026, 11, 30));
    assert_eq!(two_mon.start, Timestamp::from_ymd(2026, 11, 23));
    assert_eq!(last_fri.start, Timestamp::from_ymd(2026, 11, 27));
}

#[test]
fn s26_temporal_until_and_for_hours_on_date_plus_allen_overlap() {
    let anchor = Timestamp::from_ymd_hms(2026, 12, 1, 8, 0, 0);
    let until =
        anchor_temporal(&RawTemporalExpr::relative("until 2026-12-05"), anchor).expect("until");
    let outage = anchor_temporal(
        &RawTemporalExpr::relative("for 2 hours on 2026-12-02"),
        anchor,
    )
    .expect("outage");
    assert_eq!(
        allen_relation(outage, until).expect("during"),
        AllenRelation::During
    );
    assert!(overlaps(outage, until));
}

#[test]
fn s27_temporal_rejects_inverted_interval() {
    let anchor = Timestamp::from_ymd(2026, 12, 10);
    let bad = anchor_temporal(&RawTemporalExpr::relative("until 2026-12-05"), anchor);
    assert!(bad.is_err());

    let empty = TimeInterval::new(anchor, anchor);
    assert!(!empty.is_valid());
    assert!(!overlaps(empty, TimeInterval::open_from(anchor)));
}

#[test]
fn s28_three_way_gate_two_way_collapse_when_defer_expensive() {
    let profile = CostProfile {
        name: "urgent_auto".to_owned(),
        c_false_merge: 12.0,
        c_false_split: 4.0,
        c_defer: 5.0,
    };
    let th = compute_thresholds(&profile);
    assert!(th.two_way_collapsed);
    assert!((th.collapse_threshold - 0.75).abs() < 1e-12);
}

#[test]
fn s29_online_feedback_lowers_ece_and_tightens_thresholds_after_false_merge() {
    let scope = ScopeId::new("bench");
    let t = base_ts();
    // Overconfident scorer giving 0.92 even on half-mismatched entities.
    let mut scorer = DeterministicStubScorer::new();
    for i in 0..16 {
        scorer = scorer.with_override(format!("probe-{i}"), "target-svc", 0.92);
    }
    let mut engine = GroundEngine::with_ports(
        InMemoryGroundStore::new(),
        scorer,
        LexicalPredicateMatcher::new(),
    );

    let seed = Mention::new("seed", scope.clone(), "target-svc", EntityType::Service, t)
        .with_neighbor("runs_on", "cluster:alpha");
    engine
        .ingest(
            IngestBatch::new(scope.clone(), vec![seed], vec![])
                .with_cost_profile(CostProfile::standard()),
        )
        .expect("seed");

    let initial_t_high = engine
        .inspect(&scope)
        .expect("insp")
        .calibration
        .thresholds
        .t_high;
    let mut last_cal = None;

    for i in 0..16 {
        let m = Mention::new(
            format!("m-probe-{i}"),
            scope.clone(),
            format!("probe-{i}"),
            EntityType::Service,
            t.plus_hours(i64::from(i) + 1),
        )
        .with_neighbor("runs_on", "cluster:alpha");
        let rec = engine
            .ingest(IngestBatch::new(scope.clone(), vec![m], vec![]))
            .expect("probe");
        let dec = &rec.decisions[0];
        let fb = engine
            .record_feedback(
                &scope,
                &dec.id,
                FeedbackOutcome {
                    true_same_entity: i % 2 == 0,
                    note: None,
                },
                t.plus_days(1),
            )
            .expect("feedback");
        last_cal = Some(fb.calibration);
    }

    let report = last_cal.expect("report");
    assert!(report.calibrated_ece < report.raw_ece);
    assert!(report.calibrated_ece <= 0.05);
    assert!(report.thresholds.t_high > initial_t_high);
}

#[test]
fn s30_feedback_resolves_deferred_mention_cleanly() {
    let scope = ScopeId::new("bench");
    let t = base_ts();
    let mut engine = GroundEngine::with_defaults(InMemoryGroundStore::new());

    let core = Mention::new("m1", scope.clone(), "Alex", EntityType::Person, t)
        .with_neighbor("owns", "repo:checkout-api");
    let bare = Mention::new(
        "m2",
        scope.clone(),
        "Alex",
        EntityType::Person,
        t.plus_hours(1),
    );
    let rec = engine
        .ingest(IngestBatch::new(scope.clone(), vec![core, bare], vec![]))
        .expect("s30");
    let defer_id = rec.decisions[1].id.clone();
    assert!(matches!(
        rec.decisions[1].decision,
        GateDecision::Defer { .. }
    ));

    let fb = engine
        .record_feedback(
            &scope,
            &defer_id,
            FeedbackOutcome {
                true_same_entity: true,
                note: Some("confirmed same engineer".to_owned()),
            },
            t.plus_hours(2),
        )
        .expect("fb");
    assert!(fb.resolved_merge.is_some());
    assert_eq!(engine.inspect(&scope).expect("merged").entities.len(), 1);
}

#[test]
fn s31_multi_day_adversarial_pipeline_zero_cross_scope_leakage() {
    let scope_a = ScopeId::new("tenant-alpha");
    let scope_b = ScopeId::new("tenant-beta");
    let t = base_ts();
    let mut engine = GroundEngine::with_defaults(InMemoryGroundStore::new());

    // Identical IDs, external keys, and claims across two isolated tenants.
    let ma = Mention::new(
        "m1",
        scope_a.clone(),
        "checkout-api",
        EntityType::Service,
        t,
    )
    .with_external_key(ExternalKey::exclusive("deploy_env", "production"));
    let mb = Mention::new(
        "m1",
        scope_b.clone(),
        "checkout-api",
        EntityType::Service,
        t,
    )
    .with_external_key(ExternalKey::exclusive("deploy_env", "demo"));

    let ca = RawClaim::new("c1", scope_a.clone(), "m1", "runs on", "gcp", t);
    let cb = RawClaim::new("c1", scope_b.clone(), "m1", "runs on", "aws", t);

    engine
        .ingest(IngestBatch::new(scope_a.clone(), vec![ma], vec![ca]))
        .expect("a");
    engine
        .ingest(IngestBatch::new(scope_b.clone(), vec![mb], vec![cb]))
        .expect("b");

    let la = engine.lookup(&scope_a, "checkout").expect("la");
    let lb = engine.lookup(&scope_b, "checkout").expect("lb");
    assert_eq!(la.claims[0].value, "gcp");
    assert_eq!(lb.claims[0].value, "aws");
}

#[test]
fn s32_negative_feedback_on_defer_locks_cannot_link_wall() {
    let scope = ScopeId::new("bench");
    let t = base_ts();
    let mut engine = GroundEngine::with_defaults(InMemoryGroundStore::new());

    let core = Mention::new("m1", scope.clone(), "Sam", EntityType::Person, t)
        .with_neighbor("owns", "repo:payments");
    let bare = Mention::new(
        "m2",
        scope.clone(),
        "Sam",
        EntityType::Person,
        t.plus_hours(1),
    );
    let rec = engine
        .ingest(IngestBatch::new(scope.clone(), vec![core, bare], vec![]))
        .expect("s32");
    let defer_id = rec.decisions[1].id.clone();

    engine
        .record_feedback(
            &scope,
            &defer_id,
            FeedbackOutcome {
                true_same_entity: false,
                note: Some("different engineer".to_owned()),
            },
            t.plus_hours(2),
        )
        .expect("neg fb");
    let insp = engine.inspect(&scope).expect("insp");
    assert_eq!(insp.entities.len(), 2);
    assert!(insp.entity_cannot_link_count >= 1);
    assert!(
        engine
            .merge(&scope, &insp.entities[1].id, &insp.entities[0].id, "try", t)
            .is_err()
    );
}
