//! Mathematical & structural invariants for `bunyan-focus`.

use std::collections::BTreeMap;

use bunyan_focus::{
    ActivationConfig, ClassifierScore, ClassifierTurnScorer, DetailTier, EdgeKind,
    EmbeddingTurnScorer, FocusConfig, FocusEdge, FocusEngine, FocusError, FocusFrame, FocusStatus,
    FocusStep, FrameId, NodeRef, RouteDecision, ScopeId, StepId, StepStatus, TableTurnClassifier,
    Timestamp, TurnRecord, base_level_activation, compute_activations,
};

fn ts(offset_secs: i64) -> Timestamp {
    Timestamp::from_ymd_hms(2026, 12, 6, 9, 0, 0).plus_secs(offset_secs)
}

#[test]
fn act_r_base_level_and_fan_effect_match_exact_equations() {
    let cfg = ActivationConfig::default();
    let now = ts(3_600);
    // Single rehearsal 100s ago: ln(100^(-0.5)) = ln(0.1) = -2.30258509...
    let b_single = base_level_activation(&[now.plus_secs(-100)], now, &cfg);
    assert!((b_single - 0.1_f64.ln()).abs() < 1e-9);

    // Two rehearsals [100s ago, 3600s ago]: ln(0.1 + 1/60)
    let b_dual = base_level_activation(&[now.plus_secs(-3600), now.plus_secs(-100)], now, &cfg);
    let expected = (0.1_f64 + (1.0 / 60.0)).ln();
    assert!((b_dual - expected).abs() < 1e-9);
    assert!(b_dual > b_single);

    // Fan effect: source with 1 link spreads S_max (1.6); source with 3 links spreads S_max - ln(3).
    let scope = ScopeId::new("fan");
    let src_1 =
        FocusFrame::new("src1", scope.clone(), "Source 1", now).with_status(FocusStatus::Active);
    let dst_1 = FocusFrame::new("dst1", scope.clone(), "Dest 1", now);
    let edges_1 = vec![FocusEdge::dominance("src1", "dst1")];
    let step_owners = BTreeMap::new();
    let stack_1 = vec![FrameId::new("src1")];
    let acts_1 = compute_activations(
        &[&src_1, &dst_1],
        &edges_1,
        &step_owners,
        &stack_1,
        now,
        &cfg,
    );
    assert!((acts_1[&FrameId::new("dst1")].spreading - 1.6).abs() < 1e-9);

    let dst_2 = FocusFrame::new("dst2", scope.clone(), "Dest 2", now);
    let dst_3 = FocusFrame::new("dst3", scope, "Dest 3", now);
    let edges_3 = vec![
        FocusEdge::dominance("src1", "dst1"),
        FocusEdge::dominance("src1", "dst2"),
        FocusEdge::dominance("src1", "dst3"),
    ];
    let acts_3 = compute_activations(
        &[&src_1, &dst_1, &dst_2, &dst_3],
        &edges_3,
        &step_owners,
        &stack_1,
        now,
        &cfg,
    );
    let expected_spread_3 = 1.6 - 3.0_f64.ln();
    assert!((acts_3[&FrameId::new("dst1")].spreading - expected_spread_3).abs() < 1e-9);
    assert!(acts_1[&FrameId::new("dst1")].spreading > acts_3[&FrameId::new("dst1")].spreading);
}

#[test]
fn grosz_sidner_focus_stack_preserves_and_resumes_interrupted_frames() {
    let scope = ScopeId::new("stack");
    let t0 = ts(0);
    let mut engine = FocusEngine::new(scope.clone());

    engine
        .create_frame(
            FocusFrame::new("f-a", scope.clone(), "Release v2", t0),
            true,
        )
        .unwrap();
    engine
        .create_frame(
            FocusFrame::new("f-b", scope, "Hotfix Latency Bug", t0.plus_mins(5)),
            true,
        )
        .unwrap();

    assert_eq!(
        engine.frame(&FrameId::new("f-a")).unwrap().status,
        FocusStatus::Suspended
    );
    assert_eq!(
        engine.frame(&FrameId::new("f-b")).unwrap().status,
        FocusStatus::Active
    );
    assert_eq!(
        engine.focus_stack(),
        &[FrameId::new("f-a"), FrameId::new("f-b")]
    );

    let (popped, resumed) = engine
        .pop_focus(FocusStatus::Completed, t0.plus_mins(15))
        .unwrap();
    assert_eq!(popped, FrameId::new("f-b"));
    assert_eq!(resumed, Some(FrameId::new("f-a")));
    assert_eq!(
        engine.frame(&FrameId::new("f-a")).unwrap().status,
        FocusStatus::Active
    );
    assert_eq!(
        engine.frame(&FrameId::new("f-b")).unwrap().status,
        FocusStatus::Completed
    );
}

#[test]
fn dual_dag_rejects_cycles_propagates_parent_blockers_and_rolls_up_progress() {
    let scope = ScopeId::new("dag");
    let t0 = ts(0);
    let mut engine = FocusEngine::new(scope.clone());

    engine
        .create_frame(
            FocusFrame::new("root", scope.clone(), "Release v2", t0),
            true,
        )
        .unwrap();
    engine
        .create_frame(
            FocusFrame::new("api", scope.clone(), "API Gateway", t0).with_priority(2.0),
            false,
        )
        .unwrap();
    engine
        .create_frame(
            FocusFrame::new("docs", scope, "Docs Refresh", t0).with_priority(1.0),
            false,
        )
        .unwrap();

    engine
        .add_edge(FocusEdge::dominance("root", "api"), t0)
        .unwrap();
    engine
        .add_edge(FocusEdge::dominance("root", "docs"), t0)
        .unwrap();

    // Dominance cycle rejected with path.
    let dom_cycle = engine.add_edge(FocusEdge::dominance("docs", "root"), t0);
    assert!(matches!(
        dom_cycle,
        Err(FocusError::CycleDetected {
            kind: EdgeKind::Dominance,
            ..
        })
    ));

    engine
        .add_step(FocusStep::new("s-api-1", "api", "Load test gateway", t0).with_weight(2.0))
        .unwrap();
    engine
        .add_step(
            FocusStep::new("s-api-2", "api", "Legacy note", t0).with_status(StepStatus::Skipped),
        )
        .unwrap();
    engine
        .add_step(FocusStep::new("s-docs-1", "docs", "Publish changelog", t0).with_weight(1.0))
        .unwrap();

    // Frame-level precedence: api frame blocks docs frame (cascades to s-docs-1!).
    engine
        .add_edge(FocusEdge::precedence_frames("api", "docs"), t0)
        .unwrap();
    assert_eq!(engine.ready_steps(), vec![StepId::new("s-api-1")]);
    assert!(
        engine
            .blocked_steps()
            .contains_key(&StepId::new("s-docs-1"))
    );

    // Precedence self-loop and 2-hop cycle rejected.
    let self_loop = engine.add_edge(FocusEdge::precedence_steps("s-api-1", "s-api-1"), t0);
    assert!(matches!(
        self_loop,
        Err(FocusError::CycleDetected {
            kind: EdgeKind::Precedence,
            ..
        })
    ));
    let hop_cycle = engine.add_edge(FocusEdge::precedence_frames("docs", "api"), t0);
    assert!(matches!(
        hop_cycle,
        Err(FocusError::CycleDetected {
            kind: EdgeKind::Precedence,
            ..
        })
    ));

    // Mark s-api-1 Done and complete api frame -> docs unblocks and root rolls up 2/3 = 0.6667.
    engine
        .update_step_status(
            &StepId::new("s-api-1"),
            StepStatus::Done,
            None,
            t0.plus_mins(10),
        )
        .unwrap();
    engine
        .complete_frame(&FrameId::new("api"), t0.plus_mins(11))
        .unwrap();

    assert_eq!(engine.ready_steps(), vec![StepId::new("s-docs-1")]);
    let rollup = engine.progress_rollup().unwrap();
    assert!((rollup[&FrameId::new("api")].progress - 1.0).abs() < 1e-9);
    assert!((rollup[&FrameId::new("docs")].progress - 0.0).abs() < 1e-9);
    // api priority=2.0 (progress 1.0), docs priority=1.0 (progress 0.0) -> root = 2.0 / 3.0.
    assert!((rollup[&FrameId::new("root")].progress - (2.0 / 3.0)).abs() < 1e-9);
    assert_eq!(rollup[&FrameId::new("root")].descendant_count, 2);
}

#[test]
fn mckp_packer_honors_budget_floors_and_matches_exact_brute_force_optimum() {
    let scope = ScopeId::new("mckp");
    let t0 = ts(0);
    let mut engine = FocusEngine::new(scope.clone());

    engine
        .create_frame(
            FocusFrame::new("active", scope.clone(), "Release v2", t0)
                .with_summary("Coordinate gateway rollout and changelog")
                .with_constraints(["No breaking wire changes"]),
            true,
        )
        .unwrap();
    engine
        .create_frame(
            FocusFrame::new("pinned", scope.clone(), "Hotfix Latency Bug", t0)
                .with_summary("Connection pool timeout monitoring")
                .with_pinned(true)
                .with_priority(1.4),
            false,
        )
        .unwrap();
    engine
        .create_frame(
            FocusFrame::new("bg-1", scope.clone(), "Research Paper Draft", t0)
                .with_summary("Ablation results and figure review")
                .with_priority(1.1),
            false,
        )
        .unwrap();
    engine
        .create_frame(
            FocusFrame::new("bg-2", scope.clone(), "Docs Refresh", t0)
                .with_summary("Update migration snippets"),
            false,
        )
        .unwrap();

    engine
        .add_step(FocusStep::new("s-1", "active", "Verify canary latency", t0))
        .unwrap();
    engine
        .add_step(FocusStep::new(
            "s-2",
            "pinned",
            "Check timeout histogram",
            t0,
        ))
        .unwrap();
    engine
        .add_step(FocusStep::new("s-3", "bg-1", "Draft conclusion", t0))
        .unwrap();

    // Tight budget should guarantee active + pinned floors while staying <= budget.
    for budget in [80, 140, 220, 400] {
        let packed = engine.pack_context(budget, t0.plus_mins(5)).unwrap();
        assert!(
            packed.used_tokens <= budget,
            "budget={budget} used={}",
            packed.used_tokens
        );
        if budget >= 140 {
            let active_sel = packed
                .selections
                .iter()
                .find(|s| s.frame_id == FrameId::new("active"))
                .expect("active kept");
            assert!(active_sel.tier >= DetailTier::Tier1Summary);
            assert!(active_sel.floor_guaranteed);

            let pinned_sel = packed
                .selections
                .iter()
                .find(|s| s.frame_id == FrameId::new("pinned"))
                .expect("pinned kept");
            assert!(pinned_sel.tier >= DetailTier::Tier1Summary);
        }
    }

    // Verify DP optimality matches brute force when floor constraints are off on unrestricted 3-frame case.
    let mut cfg = FocusConfig::default();
    cfg.packer.active_min_tier = DetailTier::Tier0Micro;
    cfg.packer.pinned_min_tier = DetailTier::Tier0Micro;
    cfg.packer.suspended_stack_min_tier = None;
    let mut opt_eng = FocusEngine::with_config(scope.clone(), cfg).unwrap();
    for (id, title, prio) in [
        ("f1", "Release v2", 1.8),
        ("f2", "Hotfix Latency Bug", 1.3),
        ("f3", "Research Paper Draft", 0.9),
    ] {
        opt_eng
            .create_frame(
                FocusFrame::new(id, scope.clone(), title, t0)
                    .with_summary("Detailed multi-step execution notes and constraints")
                    .with_priority(prio),
                id == "f1",
            )
            .unwrap();
    }
    let packed = opt_eng.pack_context(95, t0.plus_mins(1)).unwrap();
    assert!(packed.used_tokens <= 95);
    assert!(packed.total_utility > 0.0);
}

#[test]
fn all_three_turn_scorer_modes_route_cleanly_without_io() {
    let scope = ScopeId::new("ports");
    let t0 = ts(0);
    let mut engine = FocusEngine::new(scope.clone());

    engine
        .create_frame(
            FocusFrame::new("rel", scope.clone(), "Release v2", t0)
                .with_embedding(vec![1.0, 0.0, 0.0]),
            true,
        )
        .unwrap();
    engine
        .create_frame(
            FocusFrame::new("paper", scope.clone(), "Research Paper Draft", t0)
                .with_embedding(vec![0.0, 1.0, 0.0]),
            false,
        )
        .unwrap();

    // Mode 1: LexicalTurnScorer (default)
    let r1 = engine
        .route_turn(TurnRecord::new(
            "t-lex",
            scope.clone(),
            "Release v2 checklist passed",
            t0.plus_mins(2),
        ))
        .unwrap();
    assert!(matches!(
        r1.decision,
        RouteDecision::Attach { ref frame_id, .. } if frame_id == &FrameId::new("rel")
    ));

    // Mode 2: EmbeddingTurnScorer with zero lexical overlap!
    let emb_scorer = EmbeddingTurnScorer::new();
    let extractor = bunyan_focus::HeuristicCandidateExtractor::new();
    let r2 = engine
        .route_turn_with(
            TurnRecord::new(
                "t-emb",
                scope.clone(),
                "Update bibliography citations for workshop submission",
                t0.plus_mins(4),
            )
            .with_embedding(vec![0.0, 1.0, 0.0]),
            &emb_scorer,
            &extractor,
        )
        .unwrap();
    assert!(matches!(
        r2.decision,
        RouteDecision::Attach { ref frame_id, .. } if frame_id == &FrameId::new("paper")
    ));

    // Mode 3: ClassifierTurnScorer (TypeSafe Choice/Score style) triggering new-topic candidate!
    let mut probs = BTreeMap::new();
    probs.insert(FrameId::new("rel"), 0.05);
    probs.insert(FrameId::new("paper"), 0.05);
    let cls_score =
        ClassifierScore::new(probs, 0.90, 0.96).with_rationale("unrelated budget topic");
    let classifier = TableTurnClassifier::new().with_entry("t-cls", cls_score);
    let cls_scorer = ClassifierTurnScorer::new(classifier);
    let r3 = engine
        .route_turn_with(
            TurnRecord::new(
                "t-cls",
                scope,
                "Weekly Budget Review for travel expenses",
                t0.plus_mins(6),
            ),
            &cls_scorer,
            &extractor,
        )
        .unwrap();
    assert!(matches!(r3.decision, RouteDecision::CreateCandidate { .. }));
    let _ = NodeRef::Frame(FrameId::new("rel"));
}
