//! Formal mathematical, systems, and article-verified invariant suite for
//! `bunyan-compact`.
//!
//! Every numeric worked example and self-practice check published in
//! `site/src/content/modules/compact.mdx` is pinned by an exact assertion here.

use bunyan_compact::{
    CacheLayer, CachePricing, CheckpointError, CompactEngine, CompactRequest,
    CompileCheckpointInput, ContextItem, DeterministicExtractiveSummarizer, EpistemicState,
    InMemoryCompactStore, ItemId, ItemKind, MaskPolicy, ScopeId, ScoringConfig,
    SessionCacheMetrics, SessionId, StratifiedPrompt, TaskId, Timestamp, TriggerAction,
    TriggerConfig, break_even_turns, cached_prefix_tokens, compare_cache_strategies,
    compile_checkpoint_with_summarizer, evaluate_trigger, longest_common_prefix_tokens,
    run_stage_a, score_item, select_under_budget, sha256_hex,
};

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{label}: expected {expected}, got {actual} (diff {diff} > tol {tol})"
    );
}

#[test]
fn sha256_matches_nist_abc_vector() {
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
}

#[test]
fn stage_a_masking_preserves_token_conservation_and_is_idempotent() {
    let scope = ScopeId::new("inv-mask");
    let session = SessionId::new("s1");
    let ts = Timestamp::from_ymd(2026, 12, 5);

    let items = vec![
        ContextItem::new(
            "sys",
            scope.clone(),
            session.clone(),
            ItemKind::SystemRule,
            "Rule",
            0,
            ts,
        )
        .with_tokens(500),
        ContextItem::new(
            "old-log",
            scope.clone(),
            session.clone(),
            ItemKind::ToolOutput,
            "Giant cargo test output...",
            3,
            ts,
        )
        .with_tokens(4_500),
        ContextItem::new(
            "recent-log",
            scope.clone(),
            session.clone(),
            ItemKind::ToolOutput,
            "Recent stderr...",
            18,
            ts,
        )
        .with_tokens(1_200),
    ];

    let policy = MaskPolicy::default();
    let pass1 = run_stage_a(&items, 20, &policy);
    assert_eq!(
        pass1.tokens_after
            + pass1.tokens_saved_by_masking
            + pass1.tokens_saved_by_epistemic_pruning,
        pass1.tokens_before
    );
    assert_eq!(pass1.masked_records.len(), 1);
    assert_eq!(pass1.masked_records[0].item_id, ItemId::new("old-log"));

    // Running Stage A again over the surviving masked items is idempotent.
    let pass2 = run_stage_a(&pass1.surviving, 20, &policy);
    assert_eq!(pass2.masked_records.len(), 0);
    assert_eq!(pass2.tokens_after, pass1.tokens_after);
}

#[test]
fn epistemic_pruning_eliminates_all_invalidated_items_while_keeping_contested() {
    let scope = ScopeId::new("inv-epistemic");
    let session = SessionId::new("s1");
    let ts = Timestamp::from_ymd(2026, 12, 5);

    let items = vec![
        ContextItem::new(
            "sup",
            scope.clone(),
            session.clone(),
            ItemKind::Decision,
            "Old decision",
            20,
            ts,
        )
        .with_tokens(300)
        .with_epistemic(EpistemicState::Superseded {
            by: "new-dec".to_owned(),
        })
        .with_pinned(true),
        ContextItem::new(
            "ret",
            scope.clone(),
            session.clone(),
            ItemKind::Fact,
            "Withdrawn claim",
            21,
            ts,
        )
        .with_tokens(200)
        .with_epistemic(EpistemicState::Retracted),
        ContextItem::new(
            "stale",
            scope.clone(),
            session.clone(),
            ItemKind::ToolOutput,
            "Old benchmark",
            22,
            ts,
        )
        .with_tokens(1_500)
        .with_epistemic(EpistemicState::StaleDependent {
            invalidated_claim: "old-dec".to_owned(),
        }),
        ContextItem::new(
            "contested",
            scope.clone(),
            session.clone(),
            ItemKind::Fact,
            "Region A vs Region B conflict",
            5,
            ts,
        )
        .with_tokens(100)
        .with_epistemic(EpistemicState::Contested),
    ];

    let stage_a = run_stage_a(&items, 22, &MaskPolicy::default());
    assert_eq!(stage_a.pruned_epistemic.len(), 3);
    assert_eq!(stage_a.surviving.len(), 1);
    assert_eq!(stage_a.surviving[0].id, ItemId::new("contested"));

    // Even if Stage A epistemic pruning is disabled, Stage B assigns 0.0 and never pins or selects them.
    let selection = select_under_budget(&items, 22, &[], 5_000, 4, &ScoringConfig::default());
    assert_eq!(selection.selected.len(), 1);
    assert_eq!(selection.selected[0].id, ItemId::new("contested"));
    assert_eq!(selection.evicted.len(), 3);
}

#[test]
fn knapsack_strictly_obeys_hard_budget_even_with_oversized_pins() {
    let scope = ScopeId::new("inv-budget");
    let session = SessionId::new("s1");
    let ts = Timestamp::from_ymd(2026, 12, 5);

    let items = vec![
        ContextItem::new(
            "rule",
            scope.clone(),
            session.clone(),
            ItemKind::SystemRule,
            "Rule",
            0,
            ts,
        )
        .with_tokens(400),
        ContextItem::new(
            "contested",
            scope.clone(),
            session.clone(),
            ItemKind::Fact,
            "Conflict",
            5,
            ts,
        )
        .with_tokens(300)
        .with_epistemic(EpistemicState::Contested),
        ContextItem::new(
            "recent",
            scope.clone(),
            session.clone(),
            ItemKind::UserTurn,
            "Turn 10",
            10,
            ts,
        )
        .with_tokens(250),
    ];

    let tight = select_under_budget(&items, 10, &[], 500, 1, &ScoringConfig::default());
    assert!(tight.selected_tokens <= 500);
    assert!(tight.budget_exhausted_by_pins);
    assert_eq!(tight.dropped_pinned.len(), 2);
    // SystemRule has highest pin priority and survives at 400 tokens.
    assert_eq!(tight.selected.len(), 1);
    assert_eq!(tight.selected[0].id, ItemId::new("rule"));
}

#[test]
fn four_layer_prefix_hash_stays_byte_stable_when_only_wake_packet_changes() {
    let scope = ScopeId::new("inv-cache");
    let session = SessionId::new("s1");
    let ts = Timestamp::from_ymd(2026, 12, 5);

    let base_items = |wake_text: &str| {
        vec![
            ContextItem::new(
                "l0",
                scope.clone(),
                session.clone(),
                ItemKind::SystemRule,
                "Immutable rules",
                0,
                ts,
            )
            .with_tokens(500),
            ContextItem::new(
                "l1",
                scope.clone(),
                session.clone(),
                ItemKind::Constraint,
                "Project constraint",
                1,
                ts,
            )
            .with_tokens(300),
            ContextItem::new(
                "l2",
                scope.clone(),
                session.clone(),
                ItemKind::UserTurn,
                "Turn 5 message",
                5,
                ts,
            )
            .with_tokens(200),
            ContextItem::new(
                "l3",
                scope.clone(),
                session.clone(),
                ItemKind::TaskState,
                wake_text,
                6,
                ts,
            )
            .with_layer(CacheLayer::WakePacket)
            .with_tokens(80),
        ]
    };

    let p1 = StratifiedPrompt::from_items(&base_items("Wake packet turn 6"));
    let p2 = StratifiedPrompt::from_items(&base_items("Wake packet turn 7 (mutated!)"));

    let f1 = p1.fingerprint();
    let f2 = p2.fingerprint();

    assert_eq!(f1.frozen_hash, f2.frozen_hash);
    assert_eq!(f1.frozen_warm_hash, f2.frozen_warm_hash);
    assert_eq!(f1.frozen_warm_working_hash, f2.frozen_warm_working_hash);
    assert_ne!(f1.full_hash, f2.full_hash);
    assert_eq!(cached_prefix_tokens(&f1, &f2), 1_000);

    // Appending a new turn to Working preserves longest_common_prefix_tokens across Layers 0..2.
    let mut items_appended = base_items("Wake packet turn 6");
    items_appended.push(
        ContextItem::new(
            "l2-next",
            scope.clone(),
            session.clone(),
            ItemKind::AssistantTurn,
            "Turn 7 reply",
            7,
            ts,
        )
        .with_tokens(150),
    );
    let p_append = StratifiedPrompt::from_items(&items_appended);
    assert_eq!(longest_common_prefix_tokens(&p1, &p_append), 1_000);

    // Mutating Frozen busts cache completely to 0 tokens.
    let mut broken = base_items("Wake packet turn 6");
    broken[0].content = "Injected timestamp breaks Layer 0!".to_owned();
    let f_broken = StratifiedPrompt::from_items(&broken).fingerprint();
    assert_ne!(f1.frozen_hash, f_broken.frozen_hash);
    assert_eq!(cached_prefix_tokens(&f1, &f_broken), 0);
}

#[test]
fn cache_token_accounting_identity_holds_across_all_strategies() {
    let pricing = CachePricing::default();
    for (t_curr, t_cmp, k, d, w, idle) in [
        (120_000, 4_000, 10, 1_000, 200, 60_u64),
        (40_000, 12_000, 1, 500, 100, 60_u64),
        (40_000, 12_000, 3, 0, 0, 360_u64),
        (60_000, 6_000, 0, 1_000, 200, 60_u64),
    ] {
        let cmp = compare_cache_strategies(t_curr, t_cmp, k, d, w, idle, &pricing);
        let k64 = u64::from(k);
        let sum_j = k64 * (k64 + 1) / 2;
        let expected_curr_total = k64 * (u64::from(t_curr) + u64::from(w)) + sum_j * u64::from(d);
        let expected_cmp_total = k64 * (u64::from(t_cmp) + u64::from(w)) + sum_j * u64::from(d);

        assert_eq!(
            cmp.broken_prefix.cached_read_tokens + cmp.broken_prefix.written_tokens,
            expected_curr_total
        );
        assert_eq!(
            cmp.stratified_warm.cached_read_tokens + cmp.stratified_warm.written_tokens,
            expected_curr_total
        );
        assert_eq!(
            cmp.cold_reset.cached_read_tokens + cmp.cold_reset.written_tokens,
            expected_cmp_total
        );
    }
}

// =========================================================================
// Exact Verification of ALL Worked Examples & Practice Checks in compact.mdx
// =========================================================================

#[expect(clippy::too_many_lines)]
#[test]
fn article_example_1_observation_masking_yield() {
    let scope = ScopeId::new("ex1");
    let session = SessionId::new("s1");
    let ts = Timestamp::from_ymd(2026, 12, 5);

    let items = vec![
        ContextItem::new(
            "sys",
            scope.clone(),
            session.clone(),
            ItemKind::SystemRule,
            "System",
            0,
            ts,
        )
        .with_tokens(600),
        ContextItem::new(
            "con",
            scope.clone(),
            session.clone(),
            ItemKind::Constraint,
            "Constraint",
            1,
            ts,
        )
        .with_tokens(200),
        ContextItem::new(
            "log-t2",
            scope.clone(),
            session.clone(),
            ItemKind::ToolOutput,
            "Log t2",
            2,
            ts,
        )
        .with_tokens(4_200),
        ContextItem::new(
            "log-t5",
            scope.clone(),
            session.clone(),
            ItemKind::ToolOutput,
            "Log t5",
            5,
            ts,
        )
        .with_tokens(3_800),
        ContextItem::new(
            "log-t8",
            scope.clone(),
            session.clone(),
            ItemKind::ToolOutput,
            "Log t8",
            8,
            ts,
        )
        .with_tokens(7_200),
        ContextItem::new(
            "ast-t11",
            scope.clone(),
            session.clone(),
            ItemKind::AssistantTurn,
            "Reason",
            11,
            ts,
        )
        .with_tokens(1_200),
        ContextItem::new(
            "log-t16",
            scope.clone(),
            session.clone(),
            ItemKind::ToolOutput,
            "Log t16",
            16,
            ts,
        )
        .with_tokens(2_800),
        ContextItem::new(
            "usr-t19",
            scope.clone(),
            session.clone(),
            ItemKind::UserTurn,
            "Turn 19",
            19,
            ts,
        )
        .with_tokens(4_000),
    ];

    let policy = MaskPolicy {
        observation_window_turns: 10,
        min_mask_tokens: 200,
        fixed_stub_tokens: Some(88),
        prune_epistemic: true,
    };
    let out = run_stage_a(&items, 20, &policy);
    assert_eq!(out.tokens_before, 24_000);
    assert_eq!(out.masked_records.len(), 3);
    assert_eq!(out.tokens_saved_by_masking, 14_936);
    assert_eq!(out.tokens_after, 9_064);
    assert_close(
        out.mask_yield_ratio,
        14_936.0 / 24_000.0,
        1e-6,
        "yield W=10",
    );

    // Practice check: widening window W=12 protects log-t8 (8 >= 20 - 12), leaving only 2 masked logs.
    let wider = MaskPolicy {
        observation_window_turns: 12,
        ..policy
    };
    let out_w12 = run_stage_a(&items, 20, &wider);
    assert_eq!(out_w12.masked_records.len(), 2);
    assert_eq!(out_w12.tokens_saved_by_masking, 7_824);
    assert_eq!(out_w12.tokens_after, 16_176);
    assert_close(
        out_w12.mask_yield_ratio,
        7_824.0 / 24_000.0,
        1e-6,
        "yield W=12",
    );
}

#[test]
fn article_example_2_epistemic_vs_semantic_and_keep_score() {
    let scope = ScopeId::new("ex2");
    let session = SessionId::new("s1");
    let ts = Timestamp::from_ymd(2026, 12, 5);
    let active = vec![TaskId::new("migrate-beta")];
    let cfg = ScoringConfig::default();

    // Item A: Turn 1 invariant constraint (40 tok)
    let item_a = ContextItem::new(
        "item-a",
        scope.clone(),
        session.clone(),
        ItemKind::Constraint,
        "Never leak credentials in checkpoints.",
        1,
        ts,
    )
    .with_tokens(40)
    .with_linked_tasks(active.clone());
    let sa = score_item(&item_a, 25, &active, 4, &cfg);
    assert_close(sa.recency_decay, 0.75, 1e-9, "Item A structural floor");
    assert_close(sa.raw_value, 1.875, 1e-9, "Item A raw value");
    assert_close(sa.utility_per_token, 0.046_875, 1e-9, "Item A density");

    // Item B: Turn 25 noisy active ToolOutput (2,000 tok)
    let item_b = ContextItem::new(
        "item-b",
        scope.clone(),
        session.clone(),
        ItemKind::ToolOutput,
        "Verbose trace log...",
        25,
        ts,
    )
    .with_tokens(2_000)
    .with_linked_tasks(active.clone());
    let sb = score_item(&item_b, 25, &active, 4, &cfg);
    assert_close(sb.raw_value, 0.500, 1e-9, "Item B raw value");
    assert_close(sb.utility_per_token, 0.000_25, 1e-9, "Item B density");
    assert_close(
        sa.utility_per_token / sb.utility_per_token,
        187.5,
        1e-9,
        "187.5x density dominance",
    );

    // Item C: Turn 24 Superseded decision (120 tok)
    let item_c = ContextItem::new(
        "item-c",
        scope.clone(),
        session.clone(),
        ItemKind::Decision,
        "Route via Provider-Alpha.",
        24,
        ts,
    )
    .with_tokens(120)
    .with_linked_tasks(active.clone())
    .with_epistemic(EpistemicState::Superseded {
        by: "dec-beta".to_owned(),
    });
    let sc = score_item(&item_c, 25, &active, 4, &cfg);
    assert_close(sc.epistemic_factor, 0.0, 1e-9, "Item C E");
    assert_close(sc.raw_value, 0.0, 1e-9, "Item C V");
    assert!(!sc.is_pinned);

    // Item D: Turn 13 Contested decision (60 tok)
    let item_d = ContextItem::new(
        "item-d",
        scope.clone(),
        session.clone(),
        ItemKind::Decision,
        "Contested failover region: eu-west vs eu-central.",
        13,
        ts,
    )
    .with_tokens(60)
    .with_linked_tasks(active.clone())
    .with_epistemic(EpistemicState::Contested);
    let sd = score_item(&item_d, 25, &active, 4, &cfg);
    assert_close(sd.epistemic_factor, 1.2, 1e-9, "Item D E");
    assert_close(sd.recency_decay, 0.75, 1e-9, "Item D contested floor");
    assert_close(sd.raw_value, 1.98, 1e-9, "Item D V");
    assert_close(sd.utility_per_token, 0.033, 1e-9, "Item D density");
    assert!(sd.is_pinned);

    // Practice check: Turn 13 unlinked UserTurn (120 tok) has no structural floor -> decay = 0.50.
    let practice_turn = ContextItem::new(
        "user-13",
        scope,
        session,
        ItemKind::UserTurn,
        "Can we double-check dashboard colors later?",
        13,
        ts,
    )
    .with_tokens(120);
    let sp = score_item(&practice_turn, 25, &active, 4, &cfg);
    assert_close(sp.task_relevance, 0.40, 1e-9, "Practice unlinked R");
    assert_close(sp.recency_decay, 0.50, 1e-9, "Practice D");
    assert_close(sp.raw_value, 0.24, 1e-9, "Practice V");
    assert_close(sp.utility_per_token, 0.0020, 1e-9, "Practice density");
}

#[test]
fn article_example_3_ib_knapsack_and_modified_greedy() {
    let scope = ScopeId::new("ex3");
    let session = SessionId::new("s1");
    let ts = Timestamp::from_ymd(2026, 12, 5);
    let active = vec![TaskId::new("ship")];
    let cfg = ScoringConfig::default();

    // Part A: 100 total budget, 10 pinned -> 90 remaining across {k1(30), k2(25), k3(45)}.
    let items_a = vec![
        ContextItem::new(
            "pin",
            scope.clone(),
            session.clone(),
            ItemKind::SystemRule,
            "Pin",
            0,
            ts,
        )
        .with_tokens(10),
        ContextItem::new(
            "k1",
            scope.clone(),
            session.clone(),
            ItemKind::Constraint,
            "C",
            25,
            ts,
        )
        .with_tokens(30)
        .with_linked_tasks(active.clone()),
        ContextItem::new(
            "k2",
            scope.clone(),
            session.clone(),
            ItemKind::Fact,
            "F",
            25,
            ts,
        )
        .with_tokens(25)
        .with_linked_tasks(active.clone()),
        ContextItem::new(
            "k3",
            scope.clone(),
            session.clone(),
            ItemKind::UserTurn,
            "U",
            24,
            ts,
        )
        .with_tokens(45)
        .with_linked_tasks(active.clone()),
    ];
    let sel_a = select_under_budget(&items_a, 25, &active, 100, 0, &cfg);
    assert_eq!(sel_a.selected_tokens, 65); // 10 + 30 + 25
    let ids_a: Vec<&str> = sel_a.selected.iter().map(|i| i.id.as_str()).collect();
    assert_eq!(ids_a, vec!["pin", "k1", "k2"]);

    // Part B (Practice / Modified Greedy Trap): remaining budget = 90.
    // `tiny` (2 tok) has V = 0.05, rho = 0.025.
    // `anchor` (90 tok) has V = 2.00, rho = 0.02222...
    // Modified Greedy discards `tiny` and picks `anchor` (40x more utility!).
    let items_b = vec![
        ContextItem::new(
            "tiny",
            scope.clone(),
            session.clone(),
            ItemKind::ToolOutput,
            "Tiny",
            1,
            ts,
        )
        .with_tokens(2),
        ContextItem::new(
            "anchor",
            scope,
            session,
            ItemKind::TaskState,
            "Anchor",
            25,
            ts,
        )
        .with_tokens(90)
        .with_linked_tasks(active.clone()),
    ];
    let st = score_item(&items_b[0], 25, &active, 0, &cfg);
    let sa = score_item(&items_b[1], 25, &active, 0, &cfg);
    assert_close(st.raw_value, 0.05, 1e-9, "tiny V");
    assert_close(st.utility_per_token, 0.025, 1e-9, "tiny rho");
    assert_close(sa.raw_value, 2.00, 1e-9, "anchor V");
    assert!(st.utility_per_token > sa.utility_per_token);

    let sel_b = select_under_budget(&items_b, 25, &active, 90, 0, &cfg);
    assert_eq!(sel_b.selected.len(), 1);
    assert_eq!(sel_b.selected[0].id, ItemId::new("anchor"));
    assert_eq!(sel_b.selected_tokens, 90);
}

#[expect(clippy::too_many_lines)]
#[test]
fn article_example_4_kv_cache_breakeven_and_strategies() {
    let pricing = CachePricing::default();
    let tcfg = TriggerConfig::default();

    // Case A: 120k -> 4k => K* = 11.5 * 4000 / 116000 = 0.39655...
    let k_star_a = break_even_turns(120_000, 4_000, &pricing);
    assert_close(k_star_a, 46_000.0 / 116_000.0, 1e-6, "Case A K*");

    // Case B: 40k -> 12k => K* = 11.5 * 12000 / 28000 = 4.92857...
    let k_star_b = break_even_turns(40_000, 12_000, &pricing);
    assert_close(k_star_b, 138_000.0 / 28_000.0, 1e-6, "Case B K*");

    // Case B, K=3 warm (idle 60s < 300s): ResumeWarm ($0.0360) beats ColdReset ($0.0522).
    let ev_b3_warm = evaluate_trigger(
        &SessionCacheMetrics {
            current_tokens: 40_000,
            projected_compact_tokens: 12_000,
            remaining_turns: 3,
            avg_new_tokens_per_turn: 0,
            wake_packet_tokens: 0,
            idle_secs: 60,
            maskable_tokens: 0,
            epistemic_dirty_tokens: 0,
        },
        &pricing,
        &tcfg,
    );
    assert_eq!(ev_b3_warm.action, TriggerAction::ResumeWarm);
    assert_close(
        ev_b3_warm.cost_comparison.stratified_warm.total_cost_usd,
        0.0360,
        1e-9,
        "B3 warm",
    );
    assert_close(
        ev_b3_warm.cost_comparison.cold_reset.total_cost_usd,
        0.0522,
        1e-9,
        "B3 reset",
    );

    // Case B, K=8 warm: ColdReset ($0.0702) beats StratifiedWarm ($0.0960).
    let ev_b8_warm = evaluate_trigger(
        &SessionCacheMetrics {
            current_tokens: 40_000,
            projected_compact_tokens: 12_000,
            remaining_turns: 8,
            avg_new_tokens_per_turn: 0,
            wake_packet_tokens: 0,
            idle_secs: 60,
            maskable_tokens: 0,
            epistemic_dirty_tokens: 0,
        },
        &pricing,
        &tcfg,
    );
    assert_eq!(ev_b8_warm.action, TriggerAction::ColdResetCheckpoint);
    assert_close(
        ev_b8_warm.cost_comparison.stratified_warm.total_cost_usd,
        0.0960,
        1e-9,
        "B8 warm",
    );
    assert_close(
        ev_b8_warm.cost_comparison.cold_reset.total_cost_usd,
        0.0702,
        1e-9,
        "B8 reset",
    );

    // Practice check: Case B with K=3 AFTER TTL expiration (idle = 360s >= 300s)!
    // Cold resume pays $0.1740 vs ColdReset $0.0522 => saves $0.1218 (70.0%)!
    let ev_b3_cold = evaluate_trigger(
        &SessionCacheMetrics {
            current_tokens: 40_000,
            projected_compact_tokens: 12_000,
            remaining_turns: 3,
            avg_new_tokens_per_turn: 0,
            wake_packet_tokens: 0,
            idle_secs: 360,
            maskable_tokens: 0,
            epistemic_dirty_tokens: 0,
        },
        &pricing,
        &tcfg,
    );
    assert_eq!(ev_b3_cold.action, TriggerAction::ColdResetCheckpoint);
    assert!(!ev_b3_cold.cache_warm);
    assert_close(
        ev_b3_cold.cost_comparison.stratified_warm.total_cost_usd,
        0.1740,
        1e-9,
        "B3 cold",
    );
    assert_close(
        ev_b3_cold.cost_comparison.cold_reset.total_cost_usd,
        0.0522,
        1e-9,
        "B3 cold reset",
    );
    assert_close(
        ev_b3_cold.cost_comparison.reset_saves_vs_warm_usd,
        0.1218,
        1e-9,
        "B3 cold saves",
    );

    // Case C: 10-turn 3-strategy table (60k -> 6k, d = 1000, w = 200, warm).
    let cmp_c = compare_cache_strategies(60_000, 6_000, 10, 1_000, 200, 60, &pricing);
    assert_close(
        cmp_c.broken_prefix.total_cost_usd,
        2.46375,
        1e-9,
        "Case C broken",
    );
    assert_close(
        cmp_c.stratified_warm.total_cost_usd,
        0.23850,
        1e-9,
        "Case C warm",
    );
    assert_close(
        cmp_c.cold_reset.total_cost_usd,
        0.09720,
        1e-9,
        "Case C reset",
    );
}

#[test]
fn article_example_5_anti_drift_generation_bound() {
    // 5-round geometric decay example from article: 0.85^5 = 0.4437053125 (~44.4%).
    let retention_after_5 = 0.85_f64.powi(5);
    assert_close(retention_after_5, 0.443_705_312_5, 1e-9, "0.85^5");

    let scope = ScopeId::new("ex5");
    let session = SessionId::new("s1");
    let ts = Timestamp::from_ymd(2026, 12, 5);

    let prior_summary = ContextItem::new(
        "sum-1",
        scope.clone(),
        session.clone(),
        ItemKind::Summary,
        "Previous round prose digest.",
        10,
        ts,
    )
    .with_summary_generation(1);

    let err = compile_checkpoint_with_summarizer(
        CompileCheckpointInput {
            id: "ckpt-drift".into(),
            scope: scope.clone(),
            session_id: session.clone(),
            created_at: ts,
            at_turn: 20,
            generation: 2,
            selected: &[],
            evicted_pointers: Vec::new(),
            wake_packet: Vec::new(),
        },
        &[prior_summary],
        &DeterministicExtractiveSummarizer,
        200,
        &[],
    )
    .expect_err("must reject generation >= 1 summary");

    assert!(matches!(
        err,
        CheckpointError::RecursiveSummaryDrift { generation: 1, .. }
    ));

    // Meanwhile summarizing raw (generation == 0) items through CompactEngine succeeds with generation == 1.
    let mut engine = CompactEngine::with_defaults(InMemoryCompactStore::new());
    engine
        .append_item(
            ContextItem::new(
                "raw-note",
                scope.clone(),
                session.clone(),
                ItemKind::UserTurn,
                "Verify failover DNS TTL is below 30 seconds.",
                2,
                ts,
            )
            .with_tokens(500),
        )
        .expect("append raw-note");

    let receipt = engine
        .compact_with_summarizer(
            CompactRequest {
                scope,
                session_id: session,
                current_turn: 20,
                timestamp: ts,
                target_token_budget: 50, // force raw-note eviction so summarizer processes it
                last_k_turns: 1,
                active_tasks: Vec::new(),
                wake_items: Vec::new(),
                checkpoint_id: None,
                remaining_turns: 6,
                avg_new_tokens_per_turn: 500,
                idle_secs: 60,
            },
            &DeterministicExtractiveSummarizer,
            100,
        )
        .expect("compact raw item with extractive summarizer");

    let summary = receipt
        .checkpoint
        .optional_summary
        .expect("extractive summary attached");
    assert_eq!(summary.generation, 1);
    assert_eq!(summary.source_item_ids, vec![ItemId::new("raw-note")]);
}
