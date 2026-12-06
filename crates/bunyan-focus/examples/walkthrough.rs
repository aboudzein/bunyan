//! Multi-topic interleaving, DAG unblocking, ACT-R salience, and MCKP packing walkthrough.
//!
//! Run with:
//! `cargo run -p bunyan-focus --example walkthrough`

use bunyan_focus::{
    FocusEdge, FocusEngine, FocusFrame, FocusStatus, FocusStep, FrameId, RouteDecision, ScopeId,
    StepStatus, Timestamp, TurnRecord,
};

fn seed_release_dag(
    engine: &mut FocusEngine,
    scope: &ScopeId,
    t0: Timestamp,
) -> Result<(), Box<dyn std::error::Error>> {
    engine.create_frame(
        FocusFrame::new("rel-v2", scope.clone(), "Release v2", t0)
            .with_summary("Ship v2 API gateway and updated public documentation")
            .with_pinned(true)
            .with_constraints([
                "Zero breaking API payload changes",
                "Pass latency SLO <= 50ms",
            ]),
        true,
    )?;
    engine.create_frame(
        FocusFrame::new("api-gw", scope.clone(), "API Gateway", t0)
            .with_summary("Load-test rate limiter and benchmark throughput")
            .with_priority(1.5),
        false,
    )?;
    engine.create_frame(
        FocusFrame::new("docs-ref", scope.clone(), "Docs Refresh", t0)
            .with_summary("Publish v2 migration guide and API changelog")
            .with_priority(1.0),
        false,
    )?;

    engine.add_edge(FocusEdge::dominance("rel-v2", "api-gw"), t0)?;
    engine.add_edge(FocusEdge::dominance("rel-v2", "docs-ref"), t0)?;

    engine
        .add_step(FocusStep::new("s-bench", "api-gw", "Run load benchmark", t0).with_weight(2.0))?;
    engine.add_step(
        FocusStep::new("s-docs", "docs-ref", "Publish API changelog", t0).with_weight(1.0),
    )?;
    engine
        .add_step(FocusStep::new("s-tag", "rel-v2", "Tag v2.0.0 release", t0).with_weight(1.0))?;

    engine.add_edge(FocusEdge::precedence_steps("s-bench", "s-docs"), t0)?;
    engine.add_edge(FocusEdge::precedence_steps("s-docs", "s-tag"), t0)?;
    Ok(())
}

fn run_routing_sequence(
    engine: &mut FocusEngine,
    scope: &ScopeId,
    t0: Timestamp,
) -> Result<(), Box<dyn std::error::Error>> {
    let r_hot = engine.route_turn(TurnRecord::new(
        "t-1",
        scope.clone(),
        "Confirmed p99 latency spike happens when idle connection pool resets under load",
        t0.plus_mins(6),
    ))?;
    println!("[09:06] Hotfix turn -> {:?}", r_hot.decision);

    let r_tan = engine.route_turn(TurnRecord::new(
        "t-2",
        scope.clone(),
        "Weekly Budget Review: check Q4 travel receipts before Friday",
        t0.plus_mins(10),
    ))?;
    println!(
        "[09:10] Tangent -> {:?}, stack unchanged: {:?}",
        r_tan.decision,
        engine.focus_stack()
    );

    let r_p1 = engine.route_turn(TurnRecord::new(
        "t-3",
        scope.clone(),
        "Research Paper Draft: outline methodology section and dataset table",
        t0.plus_mins(14),
    ))?;
    let r_p2 = engine.route_turn(TurnRecord::new(
        "t-4",
        scope.clone(),
        "Research Paper Draft: expand methodology ablations and figure captions",
        t0.plus_mins(18),
    ))?;
    println!("[09:14] Research turn 1 -> {:?}", r_p1.decision);
    println!("[09:18] Research turn 2 -> {:?}", r_p2.decision);

    engine.resume_frame(&FrameId::new("hotfix"), t0.plus_mins(19))?;
    let r_amb = engine.route_turn(TurnRecord::new(
        "t-5",
        scope.clone(),
        "check that",
        t0.plus_mins(20),
    ))?;
    assert!(matches!(r_amb.decision, RouteDecision::Abstain { .. }));
    println!("[09:20] Ambiguous turn -> {:?}", r_amb.decision);
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let scope = ScopeId::new("engineering-day");
    let t0 = Timestamp::from_ymd_hms(2026, 12, 6, 9, 0, 0);
    let mut engine = FocusEngine::new(scope.clone());

    println!("=== bunyan-focus walkthrough ===");
    seed_release_dag(&mut engine, &scope, t0)?;
    println!(
        "[09:00] Initial stack: {:?}, ready_steps: {:?}",
        engine.focus_stack(),
        engine.ready_steps()
    );

    let t_hot = t0.plus_mins(5);
    engine.create_frame(
        FocusFrame::new("hotfix", scope.clone(), "Hotfix Latency Bug", t_hot)
            .with_summary("Diagnose and patch connection-pool timeout spike")
            .with_priority(2.0)
            .with_keywords(["hotfix", "latency", "connection", "pool", "p99", "timeout"]),
        true,
    )?;
    engine.add_step(
        FocusStep::new("s-patch", "hotfix", "Patch pool idle timeout", t_hot)
            .with_status(StepStatus::Doing),
    )?;

    run_routing_sequence(&mut engine, &scope, t0)?;

    engine.update_step_status(
        &"s-patch".into(),
        StepStatus::Done,
        Some("Deployed pool fix; p99 back to 24ms".to_owned()),
        t0.plus_mins(24),
    )?;
    let (popped, resumed) = engine.pop_focus(FocusStatus::Completed, t0.plus_mins(25))?;
    println!("[09:25] Popped {popped} -> auto-resumed {resumed:?}");

    engine.update_step_status(&"s-bench".into(), StepStatus::Done, None, t0.plus_mins(30))?;
    let rollup = engine.progress_rollup()?;
    println!(
        "[09:30] After benchmark: ready_steps={:?}, Release v2 progress={:.1}%",
        engine.ready_steps(),
        rollup[&FrameId::new("rel-v2")].progress * 100.0
    );

    let now = t0.plus_mins(32);
    println!("\n--- ACT-R Activations ---");
    for (fid, bd) in &engine.activations(now) {
        println!(
            "  {fid:<20} B_i={:>6.3}  spread={:>5.3}  A_i={:>6.3}  norm={:.3}",
            bd.base_level, bd.spreading, bd.total, bd.normalized
        );
    }

    let packed = engine.pack_context(260, now)?;
    println!(
        "\n--- MCKP Packed Context ({}/{} tokens, utility={:.3}) ---",
        packed.used_tokens, packed.budget_tokens, packed.total_utility
    );
    for sel in &packed.selections {
        println!(
            "  [{:?}] {} ({} tokens, floor={})",
            sel.tier, sel.frame_id, sel.tokens, sel.floor_guaranteed
        );
    }
    println!("\nRendered Prompt:\n{}", packed.rendered_prompt);
    Ok(())
}
