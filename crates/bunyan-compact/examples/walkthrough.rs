//! Runnable 40-turn engineering simulation demonstrating how `bunyan-compact`
//! compacts a bloated ~120,000-token session across a mid-session provider
//! reversal (`Provider-Alpha` -> `Provider-Beta`) down to ~4,000 crisp tokens
//! with zero superseded distractors and lossless `page_in` recovery.
//!
//! Run with:
//! `cargo run -p bunyan-compact --example walkthrough`

use bunyan_compact::{
    CacheLayer, ClaimRef, CompactEngine, CompactRequest, ContextItem, EpistemicState,
    InMemoryCompactStore, ItemId, ItemKind, ScopeId, SessionId, StratifiedPrompt, TaskId,
    Timestamp, TriggerCheckRequest, cached_prefix_tokens,
};

#[expect(clippy::too_many_lines)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let scope = ScopeId::new("gateway-ops");
    let session = SessionId::new("migration-run-40");
    let ts = Timestamp::from_ymd_hms(2026, 12, 5, 9, 0, 0);
    let task_beta = TaskId::new("migrate-provider-beta");

    let mut engine = CompactEngine::with_defaults(InMemoryCompactStore::new());

    println!("========================================================================");
    println!("  bunyan-compact :: 40-Turn Provider-Reversal Compaction Walkthrough");
    println!("========================================================================\n");

    // 1. Layer 0 (Frozen) — immutable rules (1,000 tokens)
    engine.append_item(
        ContextItem::new(
            "sys-security",
            scope.clone(),
            session.clone(),
            ItemKind::SystemRule,
            "Never echo API credentials or secret tokens inside generated configs.",
            0,
            ts,
        )
        .with_tokens(450),
    )?;
    engine.append_item(
        ContextItem::new(
            "sys-schema",
            scope.clone(),
            session.clone(),
            ItemKind::SystemRule,
            "All gateway routing manifests must validate against v3 JSON Schema.",
            0,
            ts,
        )
        .with_tokens(550),
    )?;

    // 2. Layer 1 (Warm) — durable project constraints (500 tokens)
    engine.append_item(
        ContextItem::new(
            "con-p99",
            scope.clone(),
            session.clone(),
            ItemKind::Constraint,
            "Gateway tail latency p99 must remain under 180 ms under peak load.",
            1,
            ts,
        )
        .with_tokens(180)
        .with_linked_tasks(vec![task_beta.clone()]),
    )?;
    engine.append_item(
        ContextItem::new(
            "con-rollback",
            scope.clone(),
            session.clone(),
            ItemKind::Constraint,
            "Blue-green cutover must support instant rollback within 60 seconds.",
            1,
            ts,
        )
        .with_tokens(160)
        .with_linked_tasks(vec![task_beta.clone()]),
    )?;
    engine.append_item(
        ContextItem::new(
            "con-audit",
            scope.clone(),
            session.clone(),
            ItemKind::Constraint,
            "Retain SHA-256 disk pointers for every masked benchmark log.",
            2,
            ts,
        )
        .with_tokens(160)
        .with_linked_tasks(vec![task_beta.clone()]),
    )?;

    // 3. Turn 3-7: Early Provider-Alpha selection + 5,000-token benchmark log + IAM script plan
    engine.append_item(
        ContextItem::new(
            "dec-alpha",
            scope.clone(),
            session.clone(),
            ItemKind::Decision,
            "Primary inference backend set to Provider-Alpha v2 SDK.",
            3,
            ts,
        )
        .with_tokens(150)
        .with_linked_claims(vec![ClaimRef::new("claim:provider")])
        .with_linked_tasks(vec![task_beta.clone()]),
    )?;
    engine.append_item(
        ContextItem::new(
            "obs-alpha-bench",
            scope.clone(),
            session.clone(),
            ItemKind::ToolOutput,
            "Provider-Alpha 32-worker load test: p50=74ms p99=240ms throughput=810 req/s (FAILS 180ms SLA).",
            5,
            ts,
        )
        .with_tokens(5_000)
        .with_linked_claims(vec![ClaimRef::new("claim:provider")])
        .with_linked_tasks(vec![task_beta.clone()]),
    )?;
    engine.append_item(
        ContextItem::new(
            "plan-alpha-iam",
            scope.clone(),
            session.clone(),
            ItemKind::TaskState,
            "Draft Provider-Alpha regional credential rotation cron job.",
            7,
            ts,
        )
        .with_tokens(120)
        .with_linked_claims(vec![ClaimRef::new("claim:provider")]),
    )?;

    // 4. Turns 8-21: 15 verbose build/profiler ToolOutputs (107,000 tokens) + dialogue (1,800 tokens)
    for idx in 0..15_u32 {
        let log_tokens = if idx < 10 { 7_500 } else { 6_400 };
        engine.append_item(
            ContextItem::new(
                format!("obs-trace-{idx:02}"),
                scope.clone(),
                session.clone(),
                ItemKind::ToolOutput,
                format!("Cargo build / flamegraph dump #{idx}: 1400 lines of profiler samples..."),
                8 + idx,
                ts,
            )
            .with_tokens(log_tokens),
        )?;
    }
    for idx in 0..6_u32 {
        engine.append_item(
            ContextItem::new(
                format!("turn-mid-{idx:02}"),
                scope.clone(),
                session.clone(),
                if idx % 2 == 0 {
                    ItemKind::UserTurn
                } else {
                    ItemKind::AssistantTurn
                },
                format!("Mid-session engineering investigation step #{idx}."),
                10 + idx * 2,
                ts,
            )
            .with_tokens(300),
        )?;
    }

    // 5. Turn 22: Major Provider Reversal! Provider-Alpha fails SLA -> switch to Provider-Beta.
    engine.mark_epistemic(
        &scope,
        &ItemId::new("dec-alpha"),
        EpistemicState::Superseded {
            by: "dec-beta".to_owned(),
        },
    )?;
    engine.mark_epistemic(
        &scope,
        &ItemId::new("plan-alpha-iam"),
        EpistemicState::Retracted,
    )?;
    engine.mark_epistemic(
        &scope,
        &ItemId::new("obs-alpha-bench"),
        EpistemicState::StaleDependent {
            invalidated_claim: "claim:provider".to_owned(),
        },
    )?;

    engine.append_item(
        ContextItem::new(
            "dec-beta",
            scope.clone(),
            session.clone(),
            ItemKind::Decision,
            "Reversal: migrate primary inference routing to Provider-Beta REST v3.",
            22,
            ts,
        )
        .with_tokens(180)
        .with_linked_tasks(vec![task_beta.clone()]),
    )?;

    // 6. Turns 26-35: Provider-Beta smoke output + open Contested failover region + dialogue
    engine.append_item(
        ContextItem::new(
            "obs-beta-smoke",
            scope.clone(),
            session.clone(),
            ItemKind::ToolOutput,
            "Provider-Beta staging smoke test passed: p99=112ms across 2,000 requests.",
            26,
            ts,
        )
        .with_tokens(1_800)
        .with_linked_tasks(vec![task_beta.clone()]),
    )?;
    engine.append_item(
        ContextItem::new(
            "fact-region-conflict",
            scope.clone(),
            session.clone(),
            ItemKind::Fact,
            "CONTESTED failover region: eu-west-1 (ops manifest) vs eu-central-1 (failover drill).",
            28,
            ts,
        )
        .with_tokens(120)
        .with_epistemic(EpistemicState::Contested)
        .with_linked_tasks(vec![task_beta.clone()]),
    )?;
    engine.append_item(
        ContextItem::new(
            "turn-32-note",
            scope.clone(),
            session.clone(),
            ItemKind::AssistantTurn,
            "Updated staging adapter to emit OpenTelemetry spans for Provider-Beta.",
            32,
            ts,
        )
        .with_tokens(1_130)
        .with_linked_tasks(vec![task_beta.clone()]),
    )?;

    // 7. Turns 37-40: Last-4 recent raw turns (1,200 tokens total)
    for (idx, text) in [
        "Verify circuit-breaker backoff bounds on Provider-Beta 429 responses.",
        "Confirmed exponential jitter capped at 8s with 3 retries.",
        "Check whether failover region conflict blocks production cutover.",
        "Keep both region options visible until ops confirms canary target.",
    ]
    .iter()
    .enumerate()
    {
        let turn_num = 37 + u32::try_from(idx)?;
        engine.append_item(
            ContextItem::new(
                format!("turn-{turn_num}"),
                scope.clone(),
                session.clone(),
                if idx % 2 == 0 {
                    ItemKind::UserTurn
                } else {
                    ItemKind::AssistantTurn
                },
                *text,
                turn_num,
                ts,
            )
            .with_tokens(300)
            .with_linked_tasks(vec![task_beta.clone()]),
        )?;
    }

    // Check pre-compaction trigger over 120,000 tokens
    let trigger = engine.evaluate_trigger(&TriggerCheckRequest {
        scope: scope.clone(),
        session_id: session.clone(),
        current_turn: 40,
        projected_compact_tokens: 4_000,
        remaining_turns: 10,
        avg_new_tokens_per_turn: 1_000,
        wake_packet_tokens: 80,
        idle_secs: 60,
    })?;

    println!("[Turn 40 Trigger Evaluation]");
    println!("  Action          : {:?}", trigger.action);
    println!("  Cache warm?     : {}", trigger.cache_warm);
    println!("  Break-even K*   : {:.2} turns", trigger.break_even_turns);
    println!("  Epistemic dirty : {} tok", trigger.epistemic_dirty_tokens);
    println!("  Maskable logs    : {} tok\n", trigger.maskable_tokens);

    // Compact with hard budget = 3,920 + 80-token WakePacket -> ~4,000 tokens total!
    let wake_cue = ContextItem::new(
        "wake-40",
        scope.clone(),
        session.clone(),
        ItemKind::TaskState,
        "Next step: run 5% Provider-Beta canary once failover region conflict is resolved.",
        40,
        ts,
    )
    .with_layer(CacheLayer::WakePacket)
    .with_tokens(80);

    let receipt = engine.compact(CompactRequest {
        scope: scope.clone(),
        session_id: session,
        current_turn: 40,
        timestamp: ts,
        target_token_budget: 3_920,
        last_k_turns: 4,
        active_tasks: vec![task_beta],
        wake_items: vec![wake_cue],
        checkpoint_id: None,
        remaining_turns: 10,
        avg_new_tokens_per_turn: 1_000,
        idle_secs: 60,
    })?;

    println!("[Compaction Receipt]");
    println!("  Tokens before        : {:>7}", receipt.tokens_before);
    println!("  Tokens after         : {:>7}", receipt.tokens_after);
    println!(
        "  Reduction ratio      : {:>6.2}%",
        (f64::from(receipt.tokens_before - receipt.tokens_after)
            / f64::from(receipt.tokens_before))
            * 100.0
    );
    println!(
        "  Epistemically pruned : {} items ({} tok — 0 stale distractors remain)",
        receipt.epistemically_pruned_count, receipt.tokens_saved_by_epistemic_pruning
    );
    println!(
        "  Observation masked   : {} items ({} tok reclaimed)",
        receipt.masked_count, receipt.tokens_saved_by_masking
    );
    println!(
        "  Knapsack evicted     : {} items",
        receipt.knapsack_evicted_count
    );
    println!(
        "  Open Contested kept  : {} item(s)",
        receipt.checkpoint.open_conflicts.len()
    );
    println!(
        "  Disk pointers saved  : {}\n",
        receipt.evicted_pointers.len()
    );

    // Verify Layer 0..2 byte-stability when mutating only WakePacket on Turn 41
    let mut turn_41_items: Vec<ContextItem> = receipt
        .checkpoint
        .system_rules
        .iter()
        .chain(receipt.checkpoint.active_constraints.iter())
        .chain(receipt.checkpoint.open_conflicts.iter())
        .chain(receipt.checkpoint.active_tasks.iter())
        .chain(receipt.checkpoint.recent_turns.iter())
        .cloned()
        .collect();
    turn_41_items.push(
        ContextItem::new(
            "wake-41",
            scope.clone(),
            receipt.checkpoint.session_id.clone(),
            ItemKind::TaskState,
            "Next step: canary promoted to 25% traffic on Provider-Beta.",
            41,
            ts,
        )
        .with_layer(CacheLayer::WakePacket)
        .with_tokens(80),
    );
    let fp_40 = &receipt.checkpoint.prefix_fingerprint;
    let fp_41 = StratifiedPrompt::from_items(&turn_41_items).fingerprint();
    let hit_tokens = cached_prefix_tokens(fp_40, &fp_41);
    println!("[4-Layer KV-Cache Stability Check (Turn 40 -> Turn 41)]");
    println!(
        "  Layer 0..2 hash equal? : {}",
        fp_40.frozen_warm_working_hash == fp_41.frozen_warm_working_hash
    );
    println!(
        "  Prefix cache hit       : {hit_tokens} / {} tok\n",
        fp_41.total_tokens
    );

    // Print KV-Cache 10-turn Cost Comparison Table
    let cost = &receipt.cache_cost_comparison;
    println!("[10-Turn Projected KV-Cache Cost Table (d=1,000 tok/turn, idle=60s)]");
    println!("  Strategy               | Cached Read | Written Tok |   Total USD");
    println!("  -----------------------+-------------+-------------+------------");
    println!(
        "  BrokenPrefix           | {:>11} | {:>11} | ${:>9.5}",
        cost.broken_prefix.cached_read_tokens,
        cost.broken_prefix.written_tokens,
        cost.broken_prefix.total_cost_usd
    );
    println!(
        "  StratifiedWarm (--res) | {:>11} | {:>11} | ${:>9.5}",
        cost.stratified_warm.cached_read_tokens,
        cost.stratified_warm.written_tokens,
        cost.stratified_warm.total_cost_usd
    );
    println!(
        "  ColdReset (checkpoint) | {:>11} | {:>11} | ${:>9.5}",
        cost.cold_reset.cached_read_tokens,
        cost.cold_reset.written_tokens,
        cost.cold_reset.total_cost_usd
    );
    println!(
        "  Cold-Reset savings     : ${:.5} vs. StratifiedWarm (${:.5} vs. BrokenPrefix)\n",
        cost.reset_saves_vs_warm_usd, cost.reset_saves_vs_broken_usd
    );

    // Live MemGPT page_in recovery of the 5,000-token stale benchmark
    let bench_ptr = receipt
        .evicted_pointers
        .iter()
        .find(|p| p.item_id == ItemId::new("obs-alpha-bench"))
        .expect("disk pointer for obs-alpha-bench");
    let paged = engine.page_in(&scope, &bench_ptr.pointer_id)?;
    println!("[Live MemGPT page_in Recovery]");
    println!("  Pointer ID         : {}", paged.pointer.pointer_id);
    println!("  SHA-256 verified?  : {}", paged.integrity_verified);
    println!("  Restored tokens    : {}", paged.item.tokens);
    println!("  Restored payload   : \"{}\"", paged.item.content);

    Ok(())
}
