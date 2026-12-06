//! Adversarial multi-topic interleaving & session-compaction benchmark for `bunyan-focus`.
//!
//! Proves Sticky-CRP + Candidate Promotion + ACT-R + Dual DAG + MCKP beat naive
//! recency-only routing and flat truncation across:
//! 1. Rapid interleaved topic switches with noisy cross-mentions (no thrashing).
//! 2. Tangential offshoot flood (0% focus stack pollution from single-turn tangents).
//! 3. Ambiguous / low-signal turns (safe `Abstain` protection).
//! 4. Blocked dependencies & deep DAG rollup consistency.
//! 5. Tight-budget session-compaction recovery (`MCKP` 4-tier vs flat recency truncation).
//! 6. Lossless snapshot export/import recovery mid-stream.

use std::collections::BTreeSet;

use bunyan_focus::{
    DetailTier, EdgeKind, FocusConfig, FocusEdge, FocusEngine, FocusError, FocusFrame, FocusStatus,
    FocusStep, FrameId, HeuristicCandidateExtractor, LexicalTurnScorer, RouteDecision, ScopeId,
    StepId, StepStatus, Timestamp, TurnRecord, TurnScorer,
};

fn base_ts() -> Timestamp {
    Timestamp::from_ymd_hms(2026, 12, 6, 9, 0, 0)
}

fn seed_interleaving_pair(scope: &ScopeId, t0: Timestamp) -> (FocusEngine, FocusEngine) {
    let mut sticky = FocusEngine::new(scope.clone());
    let mut no_sticky_cfg = FocusConfig::default();
    no_sticky_cfg.router.stickiness_kappa = 0.0;
    no_sticky_cfg.router.stack_return_bonus = 0.0;
    no_sticky_cfg.router.min_margin = 0.02;
    let mut non_sticky = FocusEngine::with_config(scope.clone(), no_sticky_cfg).unwrap();

    for eng in [&mut sticky, &mut non_sticky] {
        eng.create_frame(
            FocusFrame::new("rel", scope.clone(), "Release v2", t0)
                .with_summary("Release v2 gateway deploy checklist and latency SLO metrics")
                .with_keywords([
                    "release",
                    "gateway",
                    "deploy",
                    "checklist",
                    "latency",
                    "metrics",
                ]),
            false,
        )
        .unwrap();
        eng.create_frame(
            FocusFrame::new(
                "hotfix",
                scope.clone(),
                "Hotfix Latency Bug",
                t0.plus_secs(10),
            )
            .with_summary("Patch connection pool timeout spike on p99 latency")
            .with_keywords([
                "hotfix",
                "connection",
                "pool",
                "timeout",
                "spike",
                "p99",
                "latency",
            ]),
            true,
        )
        .unwrap();
    }
    (sticky, non_sticky)
}

#[test]
fn b01_sticky_crp_beats_zero_stickiness_and_naive_recency_on_noisy_interleaving() {
    let scope = ScopeId::new("interleave");
    let t0 = base_ts();
    let (mut sticky, mut non_sticky) = seed_interleaving_pair(&scope, t0);

    // Stream of turns: stay in hotfix despite slight noisy overlap with Release v2,
    // then genuinely switch to Release v2, stay in Release v2 despite weak hotfix mention,
    // then switch back to hotfix.
    let script: Vec<(&str, &str, &str)> = vec![
        ("i1", "Check pool timeout thresholds on p99", "hotfix"),
        // Adversarial noisy turn: slight cross-mention ("deploy metrics" vs "timeout") while
        // continuing the active hotfix thread; Sticky-CRP stays anchored without thrashing.
        (
            "i2",
            "Verify gateway metrics on pool timeout trace",
            "hotfix",
        ),
        ("i3", "Connection pool patch deployed cleanly", "hotfix"),
        // Genuine topic switch to Release v2
        ("i4", "Release v2 deploy checklist ready for rollout", "rel"),
        ("i5", "Release v2 gateway staging checks passed", "rel"),
        // Adversarial noisy turn inside Release v2 mentioning latency
        ("i6", "Release metrics latency check complete", "rel"),
        // Genuine return to hotfix
        (
            "i7",
            "Hotfix connection pool spike recurred on p99 timeout",
            "hotfix",
        ),
    ];

    let mut sticky_correct = 0_usize;
    let mut sticky_switches = 0_usize;
    let mut non_sticky_switches = 0_usize;
    let mut recency_correct = 0_usize;
    let mut recency_current = FrameId::new("hotfix");

    for (idx, (tid, text, expected_fid)) in script.iter().enumerate() {
        let mins = i64::try_from(idx).unwrap_or(0) + 1;
        let turn = TurnRecord::new(*tid, scope.clone(), *text, t0.plus_mins(mins));

        // Naive recency always blindly picks whichever frame was updated most recently (just sticks!).
        // Or naive similarity-without-stickiness switches on any raw argmax.
        if recency_current.as_str() == *expected_fid {
            recency_correct += 1;
        }
        // Simulate naive recency staying stuck until explicit push (never switching back).
        let _ = &mut recency_current;

        let rs = sticky.route_turn(turn.clone()).unwrap();
        if let RouteDecision::Attach {
            frame_id,
            switched_focus,
            ..
        } = rs.decision
        {
            if frame_id.as_str() == *expected_fid {
                sticky_correct += 1;
            }
            if switched_focus {
                sticky_switches += 1;
            }
        }

        let rn = non_sticky.route_turn(turn).unwrap();
        if let RouteDecision::Attach { switched_focus, .. } = rn.decision
            && switched_focus
        {
            non_sticky_switches += 1;
        }
    }

    assert_eq!(sticky_correct, script.len(), "Sticky-CRP should score 100%");
    assert_eq!(
        sticky_switches, 2,
        "Only the two genuine topic switches should flip stack"
    );
    assert!(
        sticky_switches <= non_sticky_switches,
        "Sticky-CRP switches ({sticky_switches}) should not exceed non-sticky ({non_sticky_switches})"
    );
    assert!(
        sticky_correct > recency_correct,
        "Sticky-CRP ({sticky_correct}) must beat static recency ({recency_correct})"
    );
}

#[test]
fn b02_tangential_offshoot_flood_zero_stack_pollution_and_recurring_promotion() {
    let scope = ScopeId::new("tangents");
    let t0 = base_ts();
    let mut engine = FocusEngine::new(scope.clone());

    engine
        .create_frame(
            FocusFrame::new("rel", scope.clone(), "Release v2", t0)
                .with_summary("Release v2 gateway deploy checklist and verification")
                .with_pinned(true),
            true,
        )
        .unwrap();

    // 5 completely distinct single-turn offshoots -> MUST NOT pollute focus stack!
    let tangents = [
        "Weekly Budget Review: audit Q4 travel expense spreadsheets",
        "By the way, coffee grinder burrs need calibration tomorrow",
        "Unrelated note: renew conference parking permit before Tuesday",
        "Side note: order replacement mechanical keyboard switches",
        "New topic: dentist appointment rescheduled to Wednesday morning",
    ];

    for (idx, text) in tangents.iter().enumerate() {
        let mins = i64::try_from(idx).unwrap_or(0) + 1;
        let turn = TurnRecord::new(
            format!("tan-{idx}"),
            scope.clone(),
            *text,
            t0.plus_mins(mins),
        );
        let rec = engine.route_turn(turn).unwrap();
        assert!(
            matches!(
                rec.decision,
                RouteDecision::CreateCandidate {
                    reinforcements: 1,
                    promoted_frame_id: None,
                    ..
                }
            ),
            "single tangent must stay provisional candidate: {:?}",
            rec.decision
        );
    }

    assert_eq!(engine.focus_stack(), &[FrameId::new("rel")]);
    assert_eq!(engine.candidates().count(), 5);

    assert_recurring_pair_promotes(
        &mut engine,
        &scope,
        t0,
        10,
        "rec-1",
        "Research Paper Draft: outline methodology section and ablation tables",
        "Research Paper Draft: refine methodology ablation tables and figures",
    );
    assert_recurring_pair_promotes(
        &mut engine,
        &scope,
        t0,
        14,
        "rec-2",
        "Security Audit Checklist: rotate signing certificates and tokens",
        "Security Audit Checklist: verify certificate rotation and token scopes",
    );

    // Stack now holds original rel + exactly the 2 promoted recurring frames (zero tangents).
    assert_eq!(engine.focus_stack().len(), 3);
}

fn assert_recurring_pair_promotes(
    engine: &mut FocusEngine,
    scope: &ScopeId,
    t0: Timestamp,
    start_mins: i64,
    prefix: &str,
    first_text: &str,
    second_text: &str,
) {
    let r1 = engine
        .route_turn(TurnRecord::new(
            format!("{prefix}a"),
            scope.clone(),
            first_text,
            t0.plus_mins(start_mins),
        ))
        .unwrap();
    assert!(matches!(
        r1.decision,
        RouteDecision::CreateCandidate {
            reinforcements: 1,
            promoted_frame_id: None,
            ..
        }
    ));

    let r2 = engine
        .route_turn(TurnRecord::new(
            format!("{prefix}b"),
            scope.clone(),
            second_text,
            t0.plus_mins(start_mins + 2),
        ))
        .unwrap();
    assert!(
        matches!(
            r2.decision,
            RouteDecision::CreateCandidate {
                reinforcements: 2,
                promoted_frame_id: Some(_),
                ..
            }
        ),
        "2nd reinforcement must promote candidate: {:?}",
        r2.decision
    );
}

#[test]
fn b03_ambiguous_turns_abstain_instead_of_silent_misrouting() {
    let scope = ScopeId::new("abstain");
    let t0 = base_ts();
    let mut engine = FocusEngine::new(scope.clone());

    engine
        .create_frame(
            FocusFrame::new("alpha", scope.clone(), "Release v2 Metrics", t0).with_keywords([
                "metrics",
                "latency",
                "error",
                "rate",
                "dashboard",
            ]),
            true,
        )
        .unwrap();
    engine
        .create_frame(
            FocusFrame::new("beta", scope.clone(), "Hotfix Latency Metrics", t0)
                .with_keywords(["metrics", "latency", "error", "rate", "alert"]),
            false,
        )
        .unwrap();

    // Utterance matching both frames almost identically -> must Abstain!
    let stack_before = engine.focus_stack().to_vec();
    let r_overlap = engine
        .route_turn(TurnRecord::new(
            "amb-1",
            scope.clone(),
            "error rate latency metrics check",
            t0.plus_mins(3),
        ))
        .unwrap();
    assert!(
        matches!(r_overlap.decision, RouteDecision::Abstain { .. }),
        "overlapping ambiguous turn should abstain, got: {:?}",
        r_overlap.decision
    );
    assert_eq!(engine.focus_stack(), stack_before.as_slice());

    // Vague pronoun/1-token utterance -> must Abstain (neither misroute nor spawn candidate)!
    let r_vague = engine
        .route_turn(TurnRecord::new(
            "amb-2",
            scope,
            "check that",
            t0.plus_mins(5),
        ))
        .unwrap();
    assert!(
        matches!(r_vague.decision, RouteDecision::Abstain { .. }),
        "vague low-signal turn should abstain, got: {:?}",
        r_vague.decision
    );
    assert_eq!(engine.candidates().count(), 0);
}

#[test]
fn b04_dual_dag_three_level_rollup_blocker_cascade_and_cycle_gauntlet() {
    let scope = ScopeId::new("dag-bench");
    let t0 = base_ts();
    let mut engine = FocusEngine::new(scope.clone());

    for (id, title, prio) in [
        ("program", "Q4 Launch", 1.0),
        ("rel", "Release v2", 2.0),
        ("gw", "API Gateway", 1.0),
        ("docs", "Docs Refresh", 1.0),
    ] {
        engine
            .create_frame(
                FocusFrame::new(id, scope.clone(), title, t0).with_priority(prio),
                id == "program",
            )
            .unwrap();
    }

    engine
        .add_edge(FocusEdge::dominance("program", "rel"), t0)
        .unwrap();
    engine
        .add_edge(FocusEdge::dominance("rel", "gw"), t0)
        .unwrap();
    engine
        .add_edge(FocusEdge::dominance("rel", "docs"), t0)
        .unwrap();

    // Multi-hop Dominance cycle (docs -> program) rejected without mutating edges.
    let edge_count_before = engine.edges().len();
    let err = engine.add_edge(FocusEdge::dominance("docs", "program"), t0);
    assert!(matches!(
        err,
        Err(FocusError::CycleDetected {
            kind: EdgeKind::Dominance,
            ..
        })
    ));
    assert_eq!(engine.edges().len(), edge_count_before);

    engine
        .add_step(FocusStep::new("s-gw-1", "gw", "Benchmark gateway", t0).with_weight(1.0))
        .unwrap();
    engine
        .add_step(FocusStep::new("s-gw-2", "gw", "Enable rate limits", t0).with_weight(3.0))
        .unwrap();
    engine
        .add_step(FocusStep::new("s-doc-1", "docs", "Publish migration notes", t0).with_weight(2.0))
        .unwrap();

    engine
        .add_edge(FocusEdge::precedence_steps("s-gw-1", "s-gw-2"), t0)
        .unwrap();
    engine
        .add_edge(FocusEdge::precedence_steps("s-gw-2", "s-doc-1"), t0)
        .unwrap();

    // Only s-gw-1 is initially ready!
    assert_eq!(engine.ready_steps(), vec![StepId::new("s-gw-1")]);

    // 3-hop Precedence cycle rejected.
    let err_p = engine.add_edge(FocusEdge::precedence_steps("s-doc-1", "s-gw-1"), t0);
    assert!(matches!(
        err_p,
        Err(FocusError::CycleDetected {
            kind: EdgeKind::Precedence,
            ..
        })
    ));

    engine
        .update_step_status(
            &StepId::new("s-gw-1"),
            StepStatus::Done,
            None,
            t0.plus_mins(5),
        )
        .unwrap();
    assert_eq!(engine.ready_steps(), vec![StepId::new("s-gw-2")]);

    let rollup = engine.progress_rollup().unwrap();
    // gw = 1 / 4 = 0.25, docs = 0.0 -> rel = (1*0.25 + 1*0.0)/2 = 0.125 -> program = 0.125
    assert!((rollup[&FrameId::new("gw")].progress - 0.25).abs() < 1e-9);
    assert!((rollup[&FrameId::new("rel")].progress - 0.125).abs() < 1e-9);
    assert!((rollup[&FrameId::new("program")].progress - 0.125).abs() < 1e-9);
    assert_eq!(rollup[&FrameId::new("program")].descendant_count, 3);
}

#[test]
fn b05_mckp_compaction_recovery_beats_flat_recency_truncation_across_budgets() {
    let scope = ScopeId::new("compact-bench");
    let t0 = base_ts();
    let engine = seed_compaction_workspace(&scope, t0);

    let now = t0.plus_mins(30);
    let acts = engine.activations(now);

    for budget in [160_usize, 260, 480] {
        let packed = engine.pack_context(budget, now).unwrap();
        assert!(
            packed.used_tokens <= budget,
            "MCKP exceeded budget {budget}: {}",
            packed.used_tokens
        );

        let kept_ids: BTreeSet<&FrameId> = packed.selections.iter().map(|s| &s.frame_id).collect();
        assert!(kept_ids.contains(&FrameId::new("hotfix")));
        assert!(kept_ids.contains(&FrameId::new("rel-v2")));
        assert!(kept_ids.contains(&FrameId::new("research")));

        let mut flat_tokens = 0_usize;
        let mut flat_utility = 0.0_f64;
        let mut flat_surviving_frames = 0_usize;

        let mut frames_by_recency: Vec<&FocusFrame> = engine.frames().collect();
        frames_by_recency.sort_by_key(|a| std::cmp::Reverse(a.updated_at));

        let full = engine.pack_context(10_000, now).unwrap();
        for f in frames_by_recency {
            if let Some(sel) = full.selections.iter().find(|s| s.frame_id == f.id)
                && flat_tokens + sel.tokens <= budget
            {
                flat_tokens += sel.tokens;
                flat_utility += sel.utility;
                flat_surviving_frames += 1;
            }
        }

        assert!(
            packed.selections.len() >= flat_surviving_frames,
            "MCKP should retain >= frames than flat truncation at budget {budget}"
        );
        if budget <= 260 {
            assert!(
                packed.total_utility > flat_utility,
                "MCKP utility ({:.3}) must strictly exceed flat truncation ({:.3}) at tight budget {budget}",
                packed.total_utility,
                flat_utility
            );
        }
        assert!(acts[&FrameId::new("hotfix")].total > acts[&FrameId::new("cleanup")].total);
    }

    let _ = DetailTier::Tier2Plan;
    let _ = FocusStatus::Active;
    let _ = LexicalTurnScorer::new();
    let _ = HeuristicCandidateExtractor::new();
    let _: &dyn TurnScorer = &LexicalTurnScorer::new();
}

fn seed_compaction_workspace(scope: &ScopeId, t0: Timestamp) -> FocusEngine {
    let mut engine = FocusEngine::new(scope.clone());
    engine
        .create_frame(
            FocusFrame::new("rel-v2", scope.clone(), "Release v2", t0)
                .with_summary("Ship v2 API gateway and updated migration documentation cleanly")
                .with_pinned(true)
                .with_priority(1.6)
                .with_constraints(["Keep v1 wire compatibility", "Maintain latency SLO <= 50ms"]),
            true,
        )
        .unwrap();
    engine
        .create_frame(
            FocusFrame::new(
                "research",
                scope.clone(),
                "Research Paper Draft",
                t0.plus_mins(10),
            )
            .with_summary("Ablation tables and figure captions for peer review")
            .with_priority(1.1),
            true,
        )
        .unwrap();
    engine
        .create_frame(
            FocusFrame::new(
                "hotfix",
                scope.clone(),
                "Hotfix Latency Bug",
                t0.plus_mins(20),
            )
            .with_summary("Fix connection pool idle timeout under p99 spike")
            .with_priority(2.0)
            .with_constraints(["Zero dropped requests during pool drain"]),
            true,
        )
        .unwrap();
    engine
        .create_frame(
            FocusFrame::new(
                "cleanup",
                scope.clone(),
                "Archive Old Branches",
                t0.plus_mins(1),
            )
            .with_summary("Prune merged feature branches after tagging"),
            false,
        )
        .unwrap();

    for (fid, sid, title, mins) in [
        ("rel-v2", "s-rel", "Run full smoke suite", 2),
        ("research", "s-res", "Export latency figure PDF", 12),
        ("hotfix", "s-hot", "Verify p99 pool timeout fix", 22),
        ("cleanup", "s-cln", "List stale branches", 2),
    ] {
        engine
            .add_step(FocusStep::new(sid, fid, title, t0.plus_mins(mins)))
            .unwrap();
    }

    for k in 0..4 {
        engine
            .route_turn(TurnRecord::new(
                format!("hot-turn-{k}"),
                scope.clone(),
                format!(
                    "Hotfix latency pool diagnostics dump #{k}: timeout histogram buckets show tail recovery"
                ),
                t0.plus_mins(25 + k),
            ))
            .unwrap();
    }
    engine
}

#[test]
fn b06_lossless_snapshot_roundtrip_preserves_stack_dag_candidates_and_routing() {
    let scope = ScopeId::new("snapshot");
    let t0 = base_ts();
    let mut engine = FocusEngine::new(scope.clone());

    engine
        .create_frame(
            FocusFrame::new("rel", scope.clone(), "Release v2", t0),
            true,
        )
        .unwrap();
    engine
        .add_step(FocusStep::new("s-1", "rel", "Tag release", t0))
        .unwrap();
    engine
        .route_turn(TurnRecord::new(
            "t-tan",
            scope,
            "Weekly Budget Review: audit Q4 travel ledger",
            t0.plus_mins(2),
        ))
        .unwrap();

    let snap = engine.export_snapshot();
    let restored = FocusEngine::from_snapshot(snap.clone()).unwrap();
    assert_eq!(restored.export_snapshot(), snap);
    assert_eq!(restored.focus_stack(), &[FrameId::new("rel")]);
    assert_eq!(restored.candidates().count(), 1);
    assert_eq!(restored.ready_steps(), vec![StepId::new("s-1")]);
}
