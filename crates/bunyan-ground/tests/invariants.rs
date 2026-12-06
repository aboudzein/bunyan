//! Mathematical invariants and algebraic identities for `bunyan-ground`.

use std::collections::{BTreeMap, BTreeSet};

use bunyan_ground::{
    AliasEdge, AllenRelation, AttributeRegistry, AttributeSpec, CalibrationState, Cardinality,
    ClaimAction, CostProfile, EdgeSource, EntityId, EntityType, ExternalKey, GroundEngine,
    GroundError, InMemoryGroundStore, IngestBatch, LexicalPredicateMatcher, Mention, MentionId,
    Polarity, PredicateError, RawClaim, RawTemporalExpr, ScopeId, TimeInterval, Timestamp, Weekday,
    adamic_adar, allen_relation, anchor_temporal, blend_score, canonicalize_predicate,
    compute_thresholds, disagreement_cost, expected_risks, neighborhood_jaccard,
    normalize_adamic_adar, overlaps, parse_timestamp,
};

#[test]
fn bayes_thresholds_and_two_way_collapse_match_closed_form() {
    let critical = CostProfile::critical();
    let th_crit = compute_thresholds(&critical);
    assert!(!th_crit.two_way_collapsed);
    assert!((th_crit.t_low - 0.40).abs() < 1e-12);
    assert!((th_crit.t_high - 0.98).abs() < 1e-12);

    let standard = CostProfile::standard();
    let th_std = compute_thresholds(&standard);
    assert!(!th_std.two_way_collapsed);
    assert!((th_std.t_low - (2.0 / 6.0)).abs() < 1e-12);
    assert!((th_std.t_high - 0.90).abs() < 1e-12);

    let casual = CostProfile::casual();
    let th_cas = compute_thresholds(&casual);
    assert!(!th_cas.two_way_collapsed);
    assert!((th_cas.t_low - 0.50).abs() < 1e-12);
    assert!((th_cas.t_high - 0.75).abs() < 1e-12);

    // At T_low, Risk(Spawn) == Risk(Defer); at T_high, Risk(Link) == Risk(Defer).
    let (_, r_def, r_sp) = expected_risks(th_std.t_low, &standard);
    assert!((r_sp - r_def).abs() < 1e-12);
    let (r_lnk, r_def2, _) = expected_risks(th_std.t_high, &standard);
    assert!((r_lnk - r_def2).abs() < 1e-12);

    // When deferring is too expensive (C_D >= C_FM*C_FS/(C_FM+C_FS)), collapse to T*.
    let expensive_defer = CostProfile {
        name: "no_defer".to_owned(),
        c_false_merge: 20.0,
        c_false_split: 5.0,
        c_defer: 10.0,
    };
    let th_col = compute_thresholds(&expensive_defer);
    assert!(th_col.two_way_collapsed);
    assert!((th_col.collapse_threshold - 0.80).abs() < 1e-12);
    assert!((th_col.t_low - 0.80).abs() < 1e-12);
    assert!((th_col.t_high - 0.80).abs() < 1e-12);
}

#[test]
fn graph_jaccard_and_natural_log_adamic_adar_downweight_hubs() {
    let mut g = bunyan_ground::ContextGraph::new();
    // Rare shared neighbor `repo:checkout-api` has degree 2.
    g.add_edge("entity:alex-core", "repo:checkout-api", 1.0);
    g.add_edge("mention:alex", "repo:checkout-api", 1.0);
    // High-degree noisy channel `#general` has degree 20.
    for i in 0..20 {
        g.add_edge(&format!("user:{i}"), "channel:general", 1.0);
    }

    let set_rare_a: BTreeSet<String> = ["repo:checkout-api".to_owned()].into_iter().collect();
    let set_rare_b: BTreeSet<String> = ["repo:checkout-api".to_owned(), "svc:billing".to_owned()]
        .into_iter()
        .collect();
    let jacc = neighborhood_jaccard(&set_rare_a, &set_rare_b);
    assert!((jacc - 0.5).abs() < 1e-12);

    let aa_rare = adamic_adar(&g, &set_rare_a, &set_rare_b);
    let expected_rare = 1.0 / 2.0_f64.ln();
    assert!((aa_rare - expected_rare).abs() < 1e-12);

    let hub_only: BTreeSet<String> = ["channel:general".to_owned()].into_iter().collect();
    let aa_hub = adamic_adar(&g, &hub_only, &hub_only);
    let expected_hub = 1.0 / 20.0_f64.ln();
    assert!((aa_hub - expected_hub).abs() < 1e-12);
    assert!(aa_rare > aa_hub * 4.0);
    assert!(normalize_adamic_adar(aa_rare) > normalize_adamic_adar(aa_hub));

    let blended = blend_score(0.80, 0.40, 0.55);
    assert!((blended - 0.62).abs() < 1e-12);
}

#[test]
fn correlation_clustering_disagreement_cost_is_exact() {
    let m1 = MentionId::new("m1");
    let m2 = MentionId::new("m2");
    let m3 = MentionId::new("m3");
    let e1 = EntityId::new("e1");
    let e2 = EntityId::new("e2");

    let edges = vec![
        AliasEdge::new(m1.clone(), m2.clone(), 4.5, EdgeSource::BayesGate),
        AliasEdge::new(m2.clone(), m3.clone(), -3.0, EdgeSource::SplitPartition),
        AliasEdge::new(m1.clone(), m3.clone(), 1.2, EdgeSource::BayesGate),
    ];

    // Put {m1, m2} in e1 and {m3} in e2: cuts (m1, m3) with w=+1.2, joins (m1, m2), avoids (-3.0).
    let mut assign = BTreeMap::new();
    assign.insert(m1, e1.clone());
    assign.insert(m2, e1.clone());
    assign.insert(m3.clone(), e2);
    assert!((disagreement_cost(&edges, &assign) - 1.2).abs() < 1e-12);

    // Putting all three in e1 cuts nothing positive, pays |-3.0| = 3.0.
    assign.insert(m3, e1);
    assert!((disagreement_cost(&edges, &assign) - 3.0).abs() < 1e-12);
}

#[test]
fn edc_cardinality_lock_and_polarity_gate() {
    let scope = ScopeId::new("ops");
    let now = Timestamp::from_ymd(2026, 12, 4);
    let mut reg = AttributeRegistry::with_engineering_defaults();

    // Attempting to flip `cloud_provider` from Functional to SetValued must fail.
    let err = reg
        .register(AttributeSpec::new(
            "cloud_provider",
            "conflicting cardinality",
            Cardinality::SetValued,
        ))
        .expect_err("cardinality lock must reject mismatch");
    assert!(matches!(err, PredicateError::CardinalityConflict { .. }));

    let claim = RawClaim::new("c1", scope, "m1", "migrated off", "aws", now)
        .with_polarity(Polarity::Retract)
        .with_definition("stopped running on cloud provider");
    let res = canonicalize_predicate(
        &claim,
        EntityType::Service,
        &mut reg,
        &LexicalPredicateMatcher::new(),
        0.65,
    );
    assert_eq!(res.attribute.as_str(), "cloud_provider");
    assert_eq!(res.cardinality, Cardinality::Functional);
    assert_eq!(
        bunyan_ground::evaluate_polarity(Polarity::Assert),
        Some(ClaimAction::Assert)
    );
    assert_eq!(
        bunyan_ground::evaluate_polarity(Polarity::Retract),
        Some(ClaimAction::Retract)
    );
    assert_eq!(bunyan_ground::evaluate_polarity(Polarity::Speculate), None);
}

#[test]
fn utc_civil_date_relative_phrases_and_all_13_allen_relations() {
    // 2026-12-04 is a Friday.
    let fri = parse_timestamp("2026-12-04T15:30:00Z").expect("valid friday");
    assert_eq!(fri.weekday(), Weekday::Friday);
    assert_eq!(fri.to_iso_date(), "2026-12-04");

    let yest = anchor_temporal(&RawTemporalExpr::relative("yesterday"), fri).expect("yesterday");
    assert_eq!(yest.start, Timestamp::from_ymd(2026, 12, 3));
    assert_eq!(yest.end, Some(Timestamp::from_ymd(2026, 12, 4)));

    let today = anchor_temporal(&RawTemporalExpr::relative("today"), fri).expect("today");
    assert_eq!(today.start, Timestamp::from_ymd(2026, 12, 4));
    assert_eq!(today.end, Some(Timestamp::from_ymd(2026, 12, 5)));

    let last_tue =
        anchor_temporal(&RawTemporalExpr::relative("last Tuesday"), fri).expect("last tue");
    assert_eq!(last_tue.start, Timestamp::from_ymd(2026, 12, 1));

    let two_tues_ago =
        anchor_temporal(&RawTemporalExpr::relative("two Tuesdays ago"), fri).expect("2 tues ago");
    assert_eq!(two_tues_ago.start, Timestamp::from_ymd(2026, 11, 24));

    let until_dec10 =
        anchor_temporal(&RawTemporalExpr::relative("until 2026-12-10"), fri).expect("until");
    assert_eq!(until_dec10.start, fri);
    assert_eq!(until_dec10.end, Some(Timestamp::from_ymd(2026, 12, 10)));

    // Verify all 13 Allen relations and inverse symmetry + non-overlap of Meets.
    let t = |h: i64| Timestamp::from_ymd_hms(2026, 12, 1, 0, 0, 0).plus_hours(h);
    let iv = |s: i64, e: i64| TimeInterval::new(t(s), t(e));

    let pairs = [
        (iv(0, 2), iv(4, 6), AllenRelation::Before, false),
        (iv(4, 6), iv(0, 2), AllenRelation::After, false),
        (iv(0, 4), iv(4, 8), AllenRelation::Meets, false),
        (iv(4, 8), iv(0, 4), AllenRelation::MetBy, false),
        (iv(0, 5), iv(3, 8), AllenRelation::Overlaps, true),
        (iv(3, 8), iv(0, 5), AllenRelation::OverlappedBy, true),
        (iv(0, 4), iv(0, 8), AllenRelation::Starts, true),
        (iv(0, 8), iv(0, 4), AllenRelation::StartedBy, true),
        (iv(2, 5), iv(0, 8), AllenRelation::During, true),
        (iv(0, 8), iv(2, 5), AllenRelation::Contains, true),
        (iv(4, 8), iv(0, 8), AllenRelation::Finishes, true),
        (iv(0, 8), iv(4, 8), AllenRelation::FinishedBy, true),
        (iv(0, 8), iv(0, 8), AllenRelation::Equals, true),
    ];

    let mut seen = BTreeSet::new();
    for (a, b, expected, exp_overlap) in pairs {
        let r = allen_relation(a, b).expect("valid allen pair");
        assert_eq!(r, expected);
        assert_eq!(r.is_overlapping(), exp_overlap);
        assert_eq!(overlaps(a, b), exp_overlap);
        let conv = allen_relation(b, a).expect("converse");
        assert_eq!(conv, r.inverse());
        seen.insert(r);
    }
    assert_eq!(seen.len(), 13);
}

#[test]
fn calibration_ece_and_multi_tenant_isolation() {
    let mut cal = CalibrationState::default();
    let mut profile = CostProfile::standard();
    let scope_a = ScopeId::new("tenant-a");
    let scope_b = ScopeId::new("tenant-b");
    let now = Timestamp::from_ymd(2026, 12, 4);

    let mut engine = GroundEngine::with_defaults(InMemoryGroundStore::new());
    let m_a = Mention::new(
        "m1",
        scope_a.clone(),
        "checkout-api",
        EntityType::Service,
        now,
    )
    .with_external_key(ExternalKey::exclusive("github_repo", "org/checkout"));
    let m_b = Mention::new(
        "m1",
        scope_b.clone(),
        "checkout-api",
        EntityType::Service,
        now,
    )
    .with_external_key(ExternalKey::exclusive("github_repo", "org/checkout-b"));

    let ra = engine
        .ingest(IngestBatch::new(scope_a.clone(), vec![m_a], vec![]))
        .expect("scope a");
    let rb = engine
        .ingest(IngestBatch::new(scope_b.clone(), vec![m_b], vec![]))
        .expect("scope b");
    assert_ne!(
        engine.lookup(&scope_a, "checkout").expect("la").entities[0].external_keys,
        engine.lookup(&scope_b, "checkout").expect("lb").entities[0].external_keys
    );
    assert_eq!(ra.decisions.len(), 1);
    assert_eq!(rb.decisions.len(), 1);

    // Confirm duplicate mention rejects within scope_a cleanly.
    let dup = engine.ingest(IngestBatch::new(
        scope_a.clone(),
        vec![Mention::new(
            "m1",
            scope_a.clone(),
            "dup",
            EntityType::Service,
            now,
        )],
        vec![],
    ));
    assert!(matches!(dup, Err(GroundError::Store(_))));

    // Overconfident raw scorer (`0.90` on 50% matches) improves after Platt updates.
    for i in 0..20 {
        let receipt = bunyan_ground::DecisionReceipt {
            id: bunyan_ground::DecisionId::new(format!("d-{i}")),
            scope: scope_a.clone(),
            mention_id: MentionId::new(format!("m-{i}")),
            candidate_entity: Some(EntityId::new("e-1")),
            stage: bunyan_ground::ResolutionStage::Stage1BayesGate,
            raw_probability: 0.90,
            calibrated_probability: 0.90,
            decision: bunyan_ground::GateDecision::Link {
                target_entity: EntityId::new("e-1"),
            },
            thresholds: compute_thresholds(&profile),
            cost_profile: profile.clone(),
            scorer_invoked: true,
            timestamp: now,
            feedback: None,
        };
        let outcome = bunyan_ground::FeedbackOutcome {
            true_same_entity: i % 2 == 0,
            note: None,
        };
        cal.update(&receipt, &outcome, &mut profile);
    }
    assert!(cal.calibrated_ece() < cal.raw_ece());
    assert!(cal.calibrated_ece() <= 0.05);
}
