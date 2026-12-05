//! Mathematical invariant tests and end-to-end integration tests for `bunyan-mnemonic`.

use std::collections::HashMap;

use bunyan_mnemonic::fsrs::{
    self, DEFAULT_WEIGHTS, FACTOR, MAX_DIFFICULTY, MAX_STABILITY, MIN_DIFFICULTY, MIN_STABILITY,
    MemoryState, Parameters, Rating,
};
use bunyan_mnemonic::graph::ConceptGraph;
use bunyan_mnemonic::queue::{self, ConceptHealth, ConceptState, QueuePolicy};
use bunyan_mnemonic::{
    Concept, ConceptDistiller, ConceptId, ConceptLink, DeterministicPromptEngine, DistillRequest,
    InMemoryStore, LinkKind, MnemonicEngine, MnemonicError, MnemonicStore, PromptStyle,
    RecallEvaluator, ScopeId, SourceRef, StoreError, Timestamp,
};

fn approx_eq(a: f64, b: f64, eps: f64) -> bool {
    (a - b).abs() <= eps
}

#[test]
fn fsrs_retrievability_boundary_and_monotonicity() {
    for s in [0.5, 1.0, 5.0, 15.0, 120.0, 1_000.0] {
        // R(0, S) == 1.0
        assert!(approx_eq(fsrs::retrievability(0.0, s), 1.0, 1e-12));

        // R(S, S) == 0.9 by definition of Stability
        let at_s = fsrs::retrievability(s, s);
        assert!(
            approx_eq(at_s, 0.9, 1e-9),
            "expected R({s}, {s}) ~= 0.9, got {at_s}"
        );

        // Strictly decreasing in elapsed time t
        let mut prev = fsrs::retrievability(0.0, s);
        for step in 1..=20 {
            let t = f64::from(step) * (s / 5.0);
            let curr = fsrs::retrievability(t, s);
            assert!(
                curr < prev && curr > 0.0,
                "expected monotonic decay for s={s} at t={t}: prev={prev}, curr={curr}"
            );
            prev = curr;
        }
    }

    // Strictly increasing in stability S for fixed t > 0
    for t in [1.0, 5.0, 30.0] {
        assert!(fsrs::retrievability(t, 2.0) < fsrs::retrievability(t, 10.0));
        assert!(fsrs::retrievability(t, 10.0) < fsrs::retrievability(t, 50.0));
    }
}

#[test]
fn fsrs_interval_is_exact_inverse_of_retrievability() {
    for s in [0.5, 3.2, 12.0, 90.0] {
        for r_target in [0.70, 0.80, 0.85, 0.90, 0.95] {
            let interval = fsrs::next_interval(s, r_target);
            let recovered_r = fsrs::retrievability(interval, s);
            assert!(
                approx_eq(recovered_r, r_target, 1e-9),
                "s={s}, r_target={r_target}, interval={interval}, recovered={recovered_r}"
            );
        }
        // At r = 0.90, interval == stability
        assert!(approx_eq(fsrs::next_interval(s, 0.90), s, 1e-9));
    }
}

#[test]
fn fsrs_matches_canonical_fsrs5_reference_vectors() {
    // Reference values verified directly against open-spaced-repetition/fsrs-rs v1.4.2.
    let mut diffs = Vec::new();
    for rating in [Rating::Again, Rating::Hard, Rating::Good, Rating::Easy] {
        diffs.push(fsrs::next_difficulty(5.0, rating, &DEFAULT_WEIGHTS));
    }
    let expected_diffs = [6.607_035, 5.799_433_7, 4.991_832_7, 4.184_231_8];
    for (got, exp) in diffs.iter().zip(expected_diffs.iter()) {
        assert!(
            approx_eq(*got, *exp, 1e-5),
            "difficulty mismatch: got {got}, expected {exp}"
        );
    }

    // Post-recall stability reference checks from fsrs-rs v1.4.2 model.rs unit test:
    // stability = 5.0, difficulty = [1.0, 2.0, 3.0, 4.0], retention = [0.9, 0.8, 0.7, 0.6]
    let cases = [
        (2.0, 0.8, Rating::Hard, 14.121_894),
        (3.0, 0.7, Rating::Good, 60.404_41),
        (4.0, 0.6, Rating::Easy, 208.975_97),
    ];
    for (d, r, rating, expected_s) in cases {
        let got = fsrs::stability_after_recall(
            MemoryState {
                difficulty: d,
                stability: 5.0,
            },
            r,
            rating,
            &DEFAULT_WEIGHTS,
        );
        assert!(
            approx_eq(got, expected_s, 1e-4),
            "post-recall stability mismatch for {rating}: got {got}, expected {expected_s}"
        );
    }

    // Post-lapse stability reference checks from fsrs-rs v1.4.2 model.rs unit test:
    let lapse_cases = [
        (1.0, 0.9, 1.702_850_2),
        (2.0, 0.8, 1.979_881_8),
        (3.0, 0.7, 2.375_994_2),
        (4.0, 0.6, 2.888_539_3),
    ];
    for (d, r, expected_s) in lapse_cases {
        let got = fsrs::stability_after_lapse(
            MemoryState {
                difficulty: d,
                stability: 5.0,
            },
            r,
            &DEFAULT_WEIGHTS,
        );
        assert!(
            approx_eq(got, expected_s, 1e-5),
            "post-lapse stability mismatch: got {got}, expected {expected_s}"
        );
    }

    // Same-day stability reference checks from fsrs-rs v1.4.2:
    let same_day_expected = [
        (Rating::Again, 2.505_142_7),
        (Rating::Hard, 4.199_207),
        (Rating::Good, 7.038_856),
        (Rating::Easy, 11.798_775),
    ];
    for (rating, expected_s) in same_day_expected {
        let got = fsrs::stability_same_day(5.0, rating, &DEFAULT_WEIGHTS);
        assert!(
            approx_eq(got, expected_s, 1e-4),
            "same-day stability mismatch for {rating}: got {got}, expected {expected_s}"
        );
    }
}

#[test]
fn fsrs_rating_ordering_and_desirable_difficulty() {
    let params = Parameters::default();

    // 1. Initial encounter ordering
    let init = fsrs::preview_ratings(None, 0.0, &params).expect("initial preview");
    assert!(init.again.state.stability < init.hard.state.stability);
    assert!(init.hard.state.stability < init.good.state.stability);
    assert!(init.good.state.stability < init.easy.state.stability);

    assert!(init.again.state.difficulty >= init.hard.state.difficulty);
    assert!(init.hard.state.difficulty >= init.good.state.difficulty);
    assert!(init.good.state.difficulty >= init.easy.state.difficulty);

    // 2. Subsequent multi-day review ordering
    let prev = MemoryState {
        difficulty: 5.0,
        stability: 10.0,
    };
    let next = fsrs::preview_ratings(Some(prev), 10.0, &params).expect("multi-day preview");
    assert!(next.again.state.stability < next.hard.state.stability);
    assert!(next.hard.state.stability < next.good.state.stability);
    assert!(next.good.state.stability < next.easy.state.stability);

    // 3. Same-day ordering
    let same_day = fsrs::preview_ratings(Some(prev), 0.25, &params).expect("same-day preview");
    assert!(same_day.again.state.stability < same_day.hard.state.stability);
    assert!(same_day.hard.state.stability < same_day.good.state.stability);
    assert!(same_day.good.state.stability < same_day.easy.state.stability);

    // 4. Desirable difficulty: successful recall at lower R boosts S more than at higher R
    let early_recall = fsrs::review(Some(prev), 2.0, Rating::Good, &params).expect("early");
    let near_due_recall = fsrs::review(Some(prev), 10.0, Rating::Good, &params).expect("near due");
    let overdue_recall = fsrs::review(Some(prev), 22.0, Rating::Good, &params).expect("overdue");
    assert!(early_recall.retrievability_before > near_due_recall.retrievability_before);
    assert!(near_due_recall.retrievability_before > overdue_recall.retrievability_before);
    assert!(early_recall.state.stability < near_due_recall.state.stability);
    assert!(near_due_recall.state.stability < overdue_recall.state.stability);

    // 5. Stability saturation: higher existing S grows by a smaller relative ratio
    let low_s = MemoryState {
        difficulty: 5.0,
        stability: 3.0,
    };
    let high_s = MemoryState {
        difficulty: 5.0,
        stability: 60.0,
    };
    let low_out = fsrs::review(Some(low_s), 3.0, Rating::Good, &params).expect("low S");
    let high_out = fsrs::review(Some(high_s), 60.0, Rating::Good, &params).expect("high S");
    assert!(low_out.stability_ratio.unwrap() > high_out.stability_ratio.unwrap());

    // 6. Lapse strictly shrinks or caps stability <= prior S
    for s in [0.5, 5.0, 50.0, 500.0] {
        for elapsed in [1.0, s, s * 4.0] {
            let lapse = fsrs::review(
                Some(MemoryState {
                    difficulty: 4.5,
                    stability: s,
                }),
                elapsed,
                Rating::Again,
                &params,
            )
            .expect("lapse");
            assert!(
                lapse.state.stability <= s,
                "lapse raised stability from {s} to {}",
                lapse.state.stability
            );
        }
    }
}

#[test]
fn fsrs_long_trajectory_stays_bounded_and_finite() {
    let params = Parameters::default();
    let mut state: Option<MemoryState> = None;

    for step in 0..60 {
        let rating = match step % 7 {
            5 => Rating::Again,
            6 => Rating::Hard,
            _ => Rating::Good,
        };
        let elapsed = state.map_or(0.0, |m| fsrs::next_interval(m.stability, 0.90));
        let out = fsrs::review(state, elapsed, rating, &params).expect("review step");
        assert!(out.state.stability.is_finite());
        assert!(out.state.difficulty.is_finite());
        assert!(out.state.stability >= MIN_STABILITY && out.state.stability <= MAX_STABILITY);
        assert!(out.state.difficulty >= MIN_DIFFICULTY && out.state.difficulty <= MAX_DIFFICULTY);
        assert!(out.next_interval_days.is_finite() && out.next_interval_days > 0.0);
        state = Some(out.state);
    }
}

#[test]
fn concept_graph_is_cycle_safe_and_checks_readiness() {
    let t0 = Timestamp::from_ymd(2026, 12, 1);
    let scope = ScopeId::new("test");
    let concepts = vec![
        Concept::new("a", scope.clone(), "A", "Idea A", t0),
        Concept::new("b", scope.clone(), "B", "Idea B", t0),
        Concept::new("c", scope.clone(), "C", "Idea C", t0),
        Concept::new("d", scope.clone(), "D", "Idea D", t0),
    ];
    // Cycle among A -> B -> C -> A, plus D -> B (contrasts)
    let links = vec![
        ConceptLink::new(scope.clone(), "a", "b", LinkKind::Requires, t0),
        ConceptLink::new(scope.clone(), "b", "c", LinkKind::Requires, t0),
        ConceptLink::new(scope.clone(), "c", "a", LinkKind::Requires, t0),
        ConceptLink::new(scope, "d", "b", LinkKind::ContrastsWith, t0),
    ];

    let graph = ConceptGraph::new(&concepts, &links);
    assert!(graph.has_prerequisite_cycle());

    let prereqs_of_a = graph.all_prerequisites(&ConceptId::new("a"));
    let ids: Vec<&str> = prereqs_of_a.iter().map(|c| c.id.as_str()).collect();
    assert_eq!(ids, vec!["b", "c"]);

    let hood = graph
        .local_neighborhood(&ConceptId::new("b"), 2)
        .expect("neighborhood exists");
    assert_eq!(hood.center.id, ConceptId::new("b"));
    assert_eq!(hood.related.len(), 3);
    assert_eq!(hood.links.len(), 4);

    let readiness = graph.prerequisite_readiness(
        &ConceptId::new("a"),
        |id| match id.as_str() {
            "b" => Some(0.92),
            "c" => Some(0.60),
            _ => None,
        },
        0.75,
    );
    assert!(!readiness.is_ready);
    assert_eq!(readiness.total, 2);
    assert_eq!(readiness.ready, 1);
    assert_eq!(readiness.unready[0].concept_id, ConceptId::new("c"));
}

#[test]
fn queue_ranks_closest_to_forgetting_and_defers_unready_dependents() {
    let t0 = Timestamp::from_ymd(2026, 12, 1);
    let scope = ScopeId::new("learner");

    let prereq = Concept::new("prereq", scope.clone(), "Prerequisite", "Base idea", t0);
    let dependent = Concept::new("dependent", scope.clone(), "Dependent", "Upper idea", t0)
        .with_topics(["distributed"]);
    let focused_due = Concept::new("focused", scope.clone(), "Focused", "Mid idea", t0)
        .with_topics(["distributed"]);

    let concepts = vec![prereq, dependent, focused_due];
    let links = vec![ConceptLink::new(
        scope.clone(),
        "dependent",
        "prereq",
        LinkKind::Requires,
        t0,
    )];
    let graph = ConceptGraph::new(&concepts, &links);

    // At day 10:
    // - prereq has stability 2.5 => R(10, 2.5) ~ 0.718 < 0.75 (unready and deeply due!)
    // - focused has stability 8.0 => R(10, 8) ~ 0.878 (due, topic match, no unready prereq)
    // - dependent has stability 9.0 => R(10, 9) ~ 0.890 (due, topic match, but prereq unready)
    let mut states = HashMap::new();
    states.insert(
        ConceptId::new("prereq"),
        ConceptState {
            concept_id: ConceptId::new("prereq"),
            scope: scope.clone(),
            memory: Some(MemoryState {
                difficulty: 5.0,
                stability: 2.5,
            }),
            last_reviewed_at: Some(t0),
            next_due_at: Some(t0.plus_days(2.5)),
            review_count: 1,
            lapse_count: 0,
        },
    );
    states.insert(
        ConceptId::new("dependent"),
        ConceptState {
            concept_id: ConceptId::new("dependent"),
            scope: scope.clone(),
            memory: Some(MemoryState {
                difficulty: 5.0,
                stability: 9.0,
            }),
            last_reviewed_at: Some(t0),
            next_due_at: Some(t0.plus_days(9.0)),
            review_count: 1,
            lapse_count: 0,
        },
    );
    states.insert(
        ConceptId::new("focused"),
        ConceptState {
            concept_id: ConceptId::new("focused"),
            scope: scope.clone(),
            memory: Some(MemoryState {
                difficulty: 5.0,
                stability: 8.0,
            }),
            last_reviewed_at: Some(t0),
            next_due_at: Some(t0.plus_days(8.0)),
            review_count: 1,
            lapse_count: 0,
        },
    );

    let now = t0.plus_days(10.0);
    let policy = QueuePolicy {
        topic_focus: Some("distributed".to_owned()),
        ..QueuePolicy::default()
    };

    let queue = queue::build_queue(&concepts, &states, &graph, now, &policy);
    let order: Vec<&str> = queue.iter().map(|i| i.concept_id.as_str()).collect();
    assert_eq!(order, vec!["prereq", "focused", "dependent"]);
    assert_eq!(queue[2].health, ConceptHealth::Due);
    assert!(!queue[2].prerequisites_ready);
    assert_eq!(
        queue[2].unready_prerequisites,
        vec![ConceptId::new("prereq")]
    );

    // Health band check: R just above 0.90 is Fading; high R is Solid
    assert_eq!(
        queue::classify_health(Some(0.92), &QueuePolicy::default()),
        ConceptHealth::Fading
    );
    assert_eq!(
        queue::classify_health(Some(0.97), &QueuePolicy::default()),
        ConceptHealth::Solid
    );
}

#[test]
fn engine_enforces_scope_isolation_and_self_link_guards() {
    let t0 = Timestamp::from_ymd(2026, 12, 1);
    let scope_a = ScopeId::new("scope-a");
    let scope_b = ScopeId::new("scope-b");

    let mut engine = MnemonicEngine::with_defaults(InMemoryStore::new());
    engine
        .capture_concept(
            Concept::new(
                "dual-write",
                scope_a.clone(),
                "Dual-Write Problem",
                "Writing to a database and a message broker separately fails atomicity when one succeeds and the other crashes.",
                t0,
            )
            .with_where_it_breaks("Partial crashes silently diverge storage unless both writes share one atomic boundary.")
            .with_source(SourceRef::new("ddia://ch11")),
        )
        .expect("capture concept a");

    engine
        .capture_concept(Concept::new(
            "outbox",
            scope_b,
            "Transactional Outbox",
            "Store domain state and event rows in one local database transaction.",
            t0,
        ))
        .expect("capture concept b");

    // Cross-scope link is rejected because `outbox` does not exist in `scope_a`
    let cross = engine.link_concepts(ConceptLink::new(
        scope_a.clone(),
        "dual-write",
        "outbox",
        LinkKind::Solves,
        t0,
    ));
    assert!(matches!(
        cross,
        Err(MnemonicError::Store(StoreError::ConceptNotFound { .. }))
    ));

    // Self-link is rejected
    let self_link = engine.link_concepts(ConceptLink::new(
        scope_a,
        "dual-write",
        "dual-write",
        LinkKind::Extends,
        t0,
    ));
    assert!(matches!(self_link, Err(MnemonicError::SelfLink(_))));
}

#[test]
fn engine_handles_prompts_distillation_and_monotonic_time() {
    let t0 = Timestamp::from_ymd(2026, 12, 1);
    let scope_a = ScopeId::new("scope-a");

    let mut engine = MnemonicEngine::with_defaults(InMemoryStore::new());
    engine
        .capture_concept(
            Concept::new(
                "dual-write",
                scope_a.clone(),
                "Dual-Write Problem",
                "Writing to a database and a message broker separately fails atomicity when one succeeds and the other crashes.",
                t0,
            )
            .with_where_it_breaks("Partial crashes silently diverge storage unless both writes share one atomic boundary.")
            .with_source(SourceRef::new("ddia://ch11")),
        )
        .expect("capture concept a");

    // Prompt + DeterministicPromptEngine roundtrip
    let prompter = DeterministicPromptEngine;
    let prompt = engine
        .prompt_for_concept(
            &scope_a,
            &ConceptId::new("dual-write"),
            &prompter,
            Some(PromptStyle::WhereItBreaks),
        )
        .expect("prompt builds");
    assert_eq!(prompt.style, PromptStyle::WhereItBreaks);

    let concept_a = engine
        .store()
        .get_concept(&scope_a, &ConceptId::new("dual-write"))
        .expect("read")
        .expect("exists");
    let eval = prompter
        .evaluate_response(
            &concept_a,
            &prompt,
            "Writing separately to database and message broker fails atomicity under partial crashes unless they share one atomic boundary.",
        )
        .expect("evaluation works");
    assert!(eval.suggested_rating >= Rating::Good);

    // Record review then reject backwards timestamp
    engine
        .record_review(
            &scope_a,
            &ConceptId::new("dual-write"),
            eval.suggested_rating,
            t0.plus_days(2.0),
            Some(prompt.question),
            None,
        )
        .expect("review succeeds");

    let backwards = engine.record_review(
        &scope_a,
        &ConceptId::new("dual-write"),
        Rating::Good,
        t0.plus_days(1.0),
        None,
        None,
    );
    assert!(matches!(
        backwards,
        Err(MnemonicError::TimeWentBackwards { .. })
    ));

    // ConceptDistiller port smoke test
    let distilled = prompter
        .distill(&DistillRequest {
            source_title: "Idempotent Consumer".to_owned(),
            raw_text: "A consumer records processed message IDs inside the same local transaction as its state update. It breaks without unique stable message IDs."
                .to_owned(),
            source: SourceRef::new("notes://idempotency"),
            topic_hints: vec!["messaging".to_owned()],
        })
        .expect("distill succeeds");
    assert_eq!(distilled.len(), 1);
    assert!(distilled[0].where_it_breaks.is_some());
}

fn assert_curve_interval_and_initial(w: &[f64; 19]) {
    // 1. Power Forgetting Curve R(t, S) & FACTOR = 19/81
    assert!(approx_eq(FACTOR, 0.234_568, 1e-6));
    assert!(approx_eq(fsrs::retrievability(10.0, 10.0), 0.900_000, 1e-6));
    assert!(approx_eq(1.0 + FACTOR * 2.0, 1.469_136, 1e-6));
    assert!(approx_eq(fsrs::retrievability(20.0, 10.0), 0.825_029, 1e-6));
    assert!(approx_eq(1.0 + FACTOR * 4.0, 1.938_272, 1e-6));
    assert!(approx_eq(fsrs::retrievability(40.0, 10.0), 0.718_278, 1e-6));
    assert!(approx_eq(0.9_f64.powi(4), 0.656_100, 1e-6));

    // 2. Next Interval I(r, S)
    let i_85 = fsrs::next_interval(10.0, 0.85);
    assert!(approx_eq(i_85, 16.374_067, 1e-6));
    assert!(approx_eq(fsrs::retrievability(i_85, 10.0), 0.850_000, 1e-6));
    let i_95 = fsrs::next_interval(10.0, 0.95);
    assert!(approx_eq(i_95, 4.605_628, 1e-6));
    assert!(approx_eq(i_85 / i_95, 3.555_2, 1e-4));

    // 3. Initial Stability & Difficulty S_0(G), D_0(G)
    assert!(approx_eq(
        fsrs::initial_stability(Rating::Again, w),
        0.402_55,
        1e-5
    ));
    assert!(approx_eq(
        fsrs::initial_difficulty(Rating::Again, w),
        7.194_90,
        1e-5
    ));
    assert!(approx_eq(
        fsrs::initial_stability(Rating::Good, w),
        3.173_00,
        1e-5
    ));
    assert!(approx_eq(
        fsrs::initial_difficulty(Rating::Good, w),
        5.282_434,
        1e-6
    ));
    assert!(approx_eq(
        fsrs::initial_stability(Rating::Easy, w),
        15.691_05,
        1e-5
    ));
    assert!(approx_eq(
        fsrs::initial_difficulty(Rating::Easy, w),
        3.224_502,
        1e-6
    ));
}

#[test]
fn article_worked_examples_and_practice_match_fsrs() {
    let w = &DEFAULT_WEIGHTS;
    assert_curve_interval_and_initial(w);

    // 4. Stability After Recall S'_r & Desirable Difficulty (D = 5.0, S = 10.0)
    let base = MemoryState {
        difficulty: 5.0,
        stability: 10.0,
    };
    let r_early = fsrs::retrievability(1.0, 10.0);
    assert!(approx_eq(r_early, 0.988_474, 1e-6));
    assert!(approx_eq(
        fsrs::stability_after_recall(base, r_early, Rating::Good, w),
        12.527_990,
        1e-6
    ));
    assert!(approx_eq(
        fsrs::stability_after_recall(base, 0.90, Rating::Good, w),
        32.954_264,
        1e-6
    ));
    let r_overdue = fsrs::retrievability(25.0, 10.0);
    assert!(approx_eq(r_overdue, 0.793_946, 1e-6));
    assert!(approx_eq(
        fsrs::stability_after_recall(base, r_overdue, Rating::Good, w),
        59.995_056,
        1e-6
    ));
    assert!(approx_eq(
        fsrs::stability_after_recall(base, 0.90, Rating::Hard, w),
        15.313_912,
        1e-6
    ));
    assert!(approx_eq(
        fsrs::stability_after_recall(base, 0.90, Rating::Easy, w),
        78.628_658,
        1e-6
    ));

    // 5. Lapse Stability S'_f & Difficulty Mean Reversion D'
    let lapse_state = MemoryState {
        difficulty: 6.0,
        stability: 20.0,
    };
    let r_lapse = fsrs::retrievability(25.0, 20.0);
    assert!(approx_eq(r_lapse, 0.879_358, 1e-6));
    let s_lapse = fsrs::stability_after_lapse(lapse_state, r_lapse, w);
    assert!(approx_eq(s_lapse, 3.063_558, 1e-6));
    assert!(approx_eq(s_lapse / w[0], 7.610_38, 1e-4));
    assert!(approx_eq(
        fsrs::next_difficulty(6.0, Rating::Again, w),
        7.279_395,
        1e-6
    ));
    assert!(approx_eq(
        fsrs::next_difficulty(9.0, Rating::Again, w),
        9.296_473,
        1e-6
    ));
    assert!(approx_eq(
        fsrs::next_difficulty(9.0, Rating::Easy, w),
        8.811_912,
        1e-6
    ));
}
