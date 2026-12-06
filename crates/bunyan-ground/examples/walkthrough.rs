//! Runnable 6-day open-source release-ops grounding walkthrough demonstrating:
//! 1. Stage 0 `ExternalKey` fast-path (`scorer_invoked = false`),
//! 2. `ContextGraph` tie-breaking between homonymous engineers + `Defer` on zero context,
//! 3. Stage 0 exclusive `ExternalKey` `Cannot-Link` preventing `prod` vs `demo` false merge,
//! 4. `EDC` predicate canonicalization, `Polarity::Retract` / `Polarity::Speculate` gating, and UTC/Allen temporal grounding,
//! 5. Retroactive `split_by_phrases()` with `ambiguous_mentions` and `SlotSplitEvent`,
//! 6. Closed-loop `record_feedback()` resolving deferred mentions and updating `ECE` calibration.

use bunyan_ground::{
    AllenRelation, CostProfile, DeterministicStubScorer, EntityType, ExternalKey, FeedbackOutcome,
    GateDecision, GroundEngine, InMemoryGroundStore, IngestBatch, LexicalPredicateMatcher, Mention,
    Polarity, RawClaim, RawTemporalExpr, ScopeId, TimeInterval, Timestamp, allen_relation,
};

#[expect(clippy::too_many_lines)]
fn main() {
    let scope = ScopeId::new("release-ops");
    let day1 = Timestamp::from_ymd_hms(2026, 12, 1, 9, 0, 0);
    let day2 = day1.plus_days(1);
    let day3 = day1.plus_days(2);
    let day4 = day1.plus_days(3);
    let day5 = day1.plus_days(4);
    let day6 = day1.plus_days(5);

    let scorer = DeterministicStubScorer::new()
        .with_override("the sandbox endpoint", "production api", 0.08)
        .with_override("the sandbox endpoint", "sandbox endpoint", 0.96);

    let mut engine = GroundEngine::with_ports(
        InMemoryGroundStore::new(),
        scorer,
        LexicalPredicateMatcher::new(),
    );

    println!("=== Day 1: Stage 0 ExternalKey Fast-Path ===");
    let r_seed = Mention::new(
        "m-repo-1",
        scope.clone(),
        "Checkout API",
        EntityType::Repository,
        day1,
    )
    .with_external_key(ExternalKey::exclusive("github_repo", "org/checkout-api"))
    .with_context_text("Primary production API repository");

    let r_alias = Mention::new(
        "m-repo-2",
        scope.clone(),
        "payment core repo",
        EntityType::Repository,
        day1.plus_hours(2),
    )
    .with_external_key(ExternalKey::exclusive("github_repo", "org/checkout-api"));

    let rec1 = engine
        .ingest(
            IngestBatch::new(scope.clone(), vec![r_seed, r_alias], vec![])
                .with_cost_profile(CostProfile::standard()),
        )
        .expect("day 1 ingest");
    println!(
        "m-repo-2 decision: {:?}, stage: {:?}, scorer_invoked: {}",
        rec1.decisions[1].decision, rec1.decisions[1].stage, rec1.decisions[1].scorer_invoked
    );

    println!("\n=== Day 2: ContextGraph Homonym Disambiguation & Zero-Context Defer ===");
    let alex_core = Mention::new("m-alex-1", scope.clone(), "Alex", EntityType::Person, day2)
        .with_neighbor("owns", "repo:checkout-api")
        .with_context_text("Alex merged PR on checkout-api");
    let alex_mobile = Mention::new(
        "m-alex-2",
        scope.clone(),
        "Alex",
        EntityType::Person,
        day2.plus_hours(1),
    )
    .with_neighbor("owns", "repo:ios-sdk")
    .with_context_text("Alex shipped ios-sdk build");
    let alex_core_2 = Mention::new(
        "m-alex-3",
        scope.clone(),
        "Alex",
        EntityType::Person,
        day2.plus_hours(2),
    )
    .with_neighbor("owns", "repo:checkout-api");
    let alex_bare = Mention::new(
        "m-alex-4",
        scope.clone(),
        "Alex",
        EntityType::Person,
        day2.plus_hours(3),
    );

    let rec2 = engine
        .ingest(IngestBatch::new(
            scope.clone(),
            vec![alex_core, alex_mobile, alex_core_2, alex_bare],
            vec![],
        ))
        .expect("day 2 ingest");
    for d in &rec2.decisions {
        println!(
            "  {} -> {:?} (raw_p={:.3}, cal_p={:.3})",
            d.mention_id, d.decision, d.raw_probability, d.calibrated_probability
        );
    }

    println!("\n=== Day 3: Stage 0 Exclusive ExternalKey Guard (prod vs demo) ===");
    let svc_prod = Mention::new(
        "m-svc-prod",
        scope.clone(),
        "checkout-prod",
        EntityType::Service,
        day3,
    )
    .with_external_key(ExternalKey::exclusive("deploy_env", "production"))
    .with_context_text("production API handling live traffic");
    let svc_demo = Mention::new(
        "m-svc-demo",
        scope.clone(),
        "checkout-demo",
        EntityType::Service,
        day3.plus_hours(1),
    )
    .with_external_key(ExternalKey::exclusive("deploy_env", "demo"))
    .with_context_text("demo deployment");
    let rec3 = engine
        .ingest(IngestBatch::new(
            scope.clone(),
            vec![svc_prod, svc_demo],
            vec![],
        ))
        .expect("day 3 ingest");
    println!(
        "  checkout-demo decision: {:?} (distinct entity = {})",
        rec3.decisions[1].decision,
        matches!(rec3.decisions[1].decision, GateDecision::SpawnNew)
    );

    println!("\n=== Day 4: EDC Canonicalization, Polarity Gate, & UTC / Allen Grounding ===");
    let c_retract = RawClaim::new(
        "c-off-aws",
        scope.clone(),
        "m-svc-prod",
        "migrated off",
        "aws",
        day4,
    )
    .with_polarity(Polarity::Retract)
    .with_temporal(RawTemporalExpr::relative("yesterday"))
    .with_definition("service stopped using primary cloud infrastructure provider");

    let c_assert = RawClaim::new(
        "c-on-gcp",
        scope.clone(),
        "m-svc-prod",
        "runs on",
        "gcp",
        day4,
    )
    .with_polarity(Polarity::Assert)
    .with_temporal(RawTemporalExpr::relative("today"));

    let c_speculate = RawClaim::new(
        "c-maybe-eu",
        scope.clone(),
        "m-svc-prod",
        "primary_region",
        "eu-central-1",
        day4,
    )
    .with_polarity(Polarity::Speculate);

    let rec4 = engine
        .ingest(IngestBatch::new(
            scope.clone(),
            vec![],
            vec![c_retract, c_assert, c_speculate],
        ))
        .expect("day 4 ingest");
    println!(
        "  grounded claims: {}, filtered speculations: {}",
        rec4.grounded_claims.len(),
        rec4.filtered_speculations.len()
    );
    let iv_retract = TimeInterval {
        start: rec4.grounded_claims[0].valid_from,
        end: rec4.grounded_claims[0].valid_until,
    };
    let iv_assert = TimeInterval {
        start: rec4.grounded_claims[1].valid_from,
        end: rec4.grounded_claims[1].valid_until,
    };
    let rel = allen_relation(iv_retract, iv_assert).expect("allen");
    println!(
        "  AWS window [{}, {:?}) vs GCP window [{}, {:?}) -> Allen::{rel} (overlaps={})",
        iv_retract.start.to_iso_date(),
        iv_retract.end.map(Timestamp::to_iso_date),
        iv_assert.start.to_iso_date(),
        iv_assert.end.map(Timestamp::to_iso_date),
        rel != AllenRelation::Before && rel.is_overlapping()
    );

    println!("\n=== Day 5: Retroactive Phrase Split on Polluted Cluster ===");
    let polluted_prod = Mention::new(
        "m-pol-prod",
        scope.clone(),
        "Gateway Alpha",
        EntityType::Service,
        day5,
    )
    .with_external_key(ExternalKey::exclusive("service_tier", "alpha"))
    .with_context_text("production API handling live billing");
    engine
        .ingest(IngestBatch::new(scope.clone(), vec![polluted_prod], vec![]))
        .expect("seed polluted");

    let lookup_alpha = engine
        .lookup(&scope, "Gateway Alpha")
        .expect("lookup alpha");
    let alpha_eid = lookup_alpha.entities[0].id.clone();

    let polluted_sandbox = Mention::new(
        "m-pol-sbx",
        scope.clone(),
        "sandbox endpoint",
        EntityType::Service,
        day5.plus_hours(1),
    )
    .with_context_text("the sandbox endpoint used for integration tests");
    let middle_prose = Mention::new(
        "m-pol-mid",
        scope.clone(),
        "the service",
        EntityType::Service,
        day5.plus_hours(2),
    )
    .with_context_text("restarted worker thread on Tuesday");
    engine
        .ingest(IngestBatch::new(
            scope.clone(),
            vec![polluted_sandbox, middle_prose],
            vec![],
        ))
        .expect("add fragments");

    // Force-merge fragments briefly to simulate an upstream over-eager merge before phrase split.
    let sbx_eid = engine
        .lookup(&scope, "sandbox endpoint")
        .expect("lookup sbx")
        .entities[0]
        .id
        .clone();
    let mid_eid = engine
        .lookup(&scope, "the service")
        .expect("lookup mid")
        .entities[0]
        .id
        .clone();
    engine
        .merge(
            &scope,
            &sbx_eid,
            &alpha_eid,
            "simulated legacy false merge",
            day5.plus_hours(3),
        )
        .expect("merge sbx");
    engine
        .merge(
            &scope,
            &mid_eid,
            &alpha_eid,
            "simulated legacy false merge",
            day5.plus_hours(3),
        )
        .expect("merge mid");

    let split_ev = engine
        .split_by_phrases(
            &scope,
            &alpha_eid,
            &["production API".to_owned()],
            &["sandbox endpoint".to_owned()],
            "separate sandbox environment from production API",
            day5.plus_hours(4),
        )
        .expect("phrase split");
    println!(
        "  SlotSplitEvent -> source: {}, new: {}, retained: {:?}, moved: {:?}, ambiguous: {:?}, CL walls: {}, scorer_calls: {}",
        split_ev.source_entity,
        split_ev.new_entity,
        split_ev.retained_mentions,
        split_ev.moved_mentions,
        split_ev.ambiguous_mentions,
        split_ev.cannot_link_pairs_added,
        split_ev.scorer_calls
    );

    println!("\n=== Day 6: Closed-Loop Feedback & ECE Calibration ===");
    let defer_dec = rec2
        .decisions
        .iter()
        .find(|d| d.mention_id.as_str() == "m-alex-4")
        .expect("deferred decision");
    let fb = engine
        .record_feedback(
            &scope,
            &defer_dec.id,
            FeedbackOutcome {
                true_same_entity: true,
                note: Some("confirmed bare 'Alex' meant Alex-core".to_owned()),
            },
            day6,
        )
        .expect("feedback");
    println!(
        "  feedback resolved_merge={:?}, calibrated_ece={:.4}, thresholds=({:.3}, {:.3})",
        fb.resolved_merge.as_ref().map(|m| &m.surviving_entity),
        fb.calibration.calibrated_ece,
        fb.calibration.thresholds.t_low,
        fb.calibration.thresholds.t_high
    );
}
