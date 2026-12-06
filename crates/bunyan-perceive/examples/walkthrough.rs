//! Runnable 6-turn bilingual perception walkthrough for `bunyan-perceive`.
//!
//! Run with:
//! `cargo run -p bunyan-perceive --example walkthrough`

use bunyan_perceive::{
    DeterministicStubModel, GeneratedToken, OpenProposal, PerceptionEngine, PerceptionEnvelope,
    ScopeId, SenderIdentity, Timestamp, TokenMarginSignal, TopTokenLogprob,
    diagnose_sequence_saturation, export_gbnf_grammar, extract_token_margin_signal,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let scope = ScopeId::new("engineering-ops");
    let t0 = Timestamp::from_ymd_hms(2026, 12, 6, 9, 0, 0);
    let mut engine = PerceptionEngine::new(scope.clone());
    let stub = DeterministicStubModel::new();

    let maya = SenderIdentity::new("u-maya", "Maya").with_external_key(
        bunyan_perceive::ExternalKey::exclusive("email", "maya@example.com"),
    );

    let gbnf = export_gbnf_grammar();
    println!("=== bunyan-perceive walkthrough ===");
    println!(
        "Exported byte-locked GBNF grammar ({} lines, {} bytes)\n",
        gbnf.lines().count(),
        gbnf.len()
    );

    run_turns_1_to_3(&mut engine, &scope, t0, &maya, stub)?;
    run_turns_4_to_6(&mut engine, &scope, t0, &maya)?;
    Ok(())
}

fn run_turns_1_to_3(
    engine: &mut PerceptionEngine,
    scope: &ScopeId,
    t0: Timestamp,
    maya: &SenderIdentity,
    stub: DeterministicStubModel,
) -> Result<(), Box<dyn std::error::Error>> {
    let tariq = SenderIdentity::new("u-tariq", "Tariq");
    let omar = SenderIdentity::new("u-omar", "Omar");

    // 1. Open proposal + short confirmation -> Confirmed (1 grounded claim).
    let env1 = PerceptionEnvelope::new(
        "t-1",
        scope.clone(),
        "direct_message",
        tariq.clone(),
        t0,
        "sounds good",
    )
    .with_recipient(maya.clone())
    .with_open_proposal(OpenProposal::new("p-meet", "Maya", "Meet at 6?"));

    let d1 = engine.perceive_with(&env1, &[], &stub, None)?;
    println!(
        "[1] 'sounds good' WITH open proposal -> cascade={:?} mutated={} quote={:?} span={:?}",
        d1.cascade_action,
        d1.mutated_belief_count(),
        d1.fan_out.ground.raw_claims[0].evidence_quote,
        d1.fan_out.ground.raw_claims[0].evidence_span
    );

    // 2. Same text WITHOUT open proposal -> Backchannel (0 mutations, Track B preserved).
    let env2 = PerceptionEnvelope::new(
        "t-2",
        scope.clone(),
        "group_chat",
        omar,
        t0.plus_mins(3),
        "sounds good",
    );
    let d2 = engine.perceive_with(&env2, &[], &stub, None)?;
    println!(
        "[2] 'sounds good' NO proposal       -> cascade={:?} mutated={} tone={} raw_preserved={}",
        d2.cascade_action,
        d2.mutated_belief_count(),
        d2.social_signal.social_tone,
        d2.social_signal.raw_text_preserved
    );

    // 3. Sarcastic banter where a compact 1.7B model leaks a claim despite should_mutate_belief=false.
    let env3 = PerceptionEnvelope::new(
        "t-3",
        scope.clone(),
        "group_chat",
        tariq,
        t0.plus_mins(7),
        "Oh sure, freight is 3 weeks late — let's buy a private jet for the cartons",
    );
    let leaked_json = r#"{
        "track_b": {
            "social_tone": "sarcastic",
            "summary_notes": "Sarcastic exaggeration about 3-week shipping delay."
        },
        "track_a": {
            "dialogue_act": "Joke",
            "modality": "NonLiteral",
            "polarity": "Neutral",
            "should_mutate_belief": false,
            "claims": [{
                "entity": "Harbor Logistics",
                "attribute": "transport_mode",
                "value": "private jet",
                "polarity": "Assert",
                "evidence_quote": "buy a private jet"
            }]
        }
    }"#;
    let d3 = engine.verify_and_finalize(
        &env3,
        leaked_json,
        Some(TokenMarginSignal::from_decision_probs(
            0.92, 0.94, 0.95, 7.1,
        )),
    )?;
    println!(
        "[3] Sarcasm + leaked claim          -> mutated={} quarantined={} tone={} note={:?}",
        d3.mutated_belief_count(),
        d3.gate_report.quarantined_claims.len(),
        d3.social_signal.social_tone,
        d3.social_signal.summary_notes
    );
    Ok(())
}

fn run_turns_4_to_6(
    engine: &mut PerceptionEngine,
    scope: &ScopeId,
    t0: Timestamp,
    maya: &SenderIdentity,
) -> Result<(), Box<dyn std::error::Error>> {
    let rami = SenderIdentity::new("u-rami", "Rami");

    // 4. Levantine Arabic + deixis + additive anchors + normalized Arabic UTF-8 span.
    let env4 = PerceptionEnvelope::new(
        "t-4",
        scope.clone(),
        "direct_message",
        rami,
        t0.plus_mins(12),
        "أنا رح أتابع الشَّحنة OPS-42 بكرة عبر https://status.example.com/inc/42",
    )
    .with_recipient(maya.clone());

    let ar_json = r#"{
        "track_b": {
            "social_tone": "professional",
            "summary_notes": "Rami committed to tracking shipment tomorrow."
        },
        "track_a": {
            "dialogue_act": "Commit",
            "modality": "Fact",
            "polarity": "Assert",
            "should_mutate_belief": true,
            "claims": [{
                "entity": "أنا",
                "attribute": "shipment_followup",
                "value": "OPS-42",
                "polarity": "Assert",
                "evidence_quote": "اتابع الشحنه OPS-42",
                "temporal_expr": "بكرة"
            }]
        }
    }"#;
    let d4 = engine.verify_and_finalize(
        &env4,
        ar_json,
        Some(TokenMarginSignal::from_decision_probs(
            0.93, 0.95, 0.96, 8.2,
        )),
    )?;
    println!(
        "[4] Levantine AR + deixis + anchors -> resolved_entity={:?} anchors={} span={:?} mode={:?}",
        d4.fan_out.ground.raw_claims[0].entity,
        d4.social_signal.extracted_anchors.len(),
        d4.fan_out.ground.raw_claims[0].evidence_span,
        d4.fan_out.ground.raw_claims[0].span_mode
    );

    run_turns_5_and_6(engine, scope, t0)
}

fn run_turns_5_and_6(
    engine: &mut PerceptionEngine,
    scope: &ScopeId,
    t0: Timestamp,
) -> Result<(), Box<dyn std::error::Error>> {
    // 5. GBNF sequence-mean saturation diagnostic: seq_conf high (~0.87) while gate margin is razor-thin (0.12).
    let env5 = PerceptionEnvelope::new(
        "t-5",
        scope.clone(),
        "group_chat",
        SenderIdentity::new("u-nadia", "Nadia"),
        t0.plus_mins(18),
        "مش غلط إننا غيّرنا مسار الشحن للرصيف الشمالي",
    );
    let raw5 = r#"{"track_b":{"social_tone":"professional","summary_notes":"Double negation litotes approving route change."},"track_a":{"dialogue_act":"Inform","modality":"Fact","polarity":"Assert","should_mutate_belief":true,"claims":[{"entity":"Cedar Warehouse","attribute":"shipping_route","value":"northern dock","polarity":"Assert","evidence_quote":"غيّرنا مسار الشحن للرصيف الشمالي"}]}}"#;
    let tokens5 = vec![
        GeneratedToken { token: r#"{"track_b":{"social_tone":"#.into(), logprob: -0.0002, top_logprobs: vec![] },
        GeneratedToken { token: r#""professional","summary_notes":"Double negation litotes approving route change."},"track_a":{"dialogue_act":"#.into(), logprob: -0.0004, top_logprobs: vec![] },
        GeneratedToken {
            token: r#""Inform""#.into(),
            logprob: -0.62,
            top_logprobs: vec![
                TopTokenLogprob { token: r#""Inform""#.into(), logprob: -0.62 },
                TopTokenLogprob { token: r#""Speculate""#.into(), logprob: -0.78 },
            ],
        },
        GeneratedToken { token: r#","modality":"#.into(), logprob: -0.0002, top_logprobs: vec![] },
        GeneratedToken {
            token: r#""Fact""#.into(),
            logprob: -0.25,
            top_logprobs: vec![
                TopTokenLogprob { token: r#""Fact""#.into(), logprob: -0.25 },
                TopTokenLogprob { token: r#""Uncertain""#.into(), logprob: -1.40 },
            ],
        },
        GeneratedToken { token: r#","polarity":"#.into(), logprob: -0.0002, top_logprobs: vec![] },
        GeneratedToken {
            token: r#""Assert""#.into(),
            logprob: -0.45,
            top_logprobs: vec![
                TopTokenLogprob { token: r#""Assert""#.into(), logprob: -0.45 },
                TopTokenLogprob { token: r#""Retract""#.into(), logprob: -1.05 },
            ],
        },
        GeneratedToken { token: r#","should_mutate_belief":"#.into(), logprob: -0.0002, top_logprobs: vec![] },
        GeneratedToken {
            token: "true".into(),
            logprob: -0.63,
            top_logprobs: vec![
                TopTokenLogprob { token: "true".into(), logprob: -0.63 },
                TopTokenLogprob { token: "false".into(), logprob: -0.75 },
            ],
        },
        GeneratedToken { token: r#","claims":[{"entity":"Cedar Warehouse","attribute":"shipping_route","value":"northern dock","polarity":"Assert","evidence_quote":"غيّرنا مسار الشحن للرصيف الشمالي"}]}}"#.into(), logprob: -0.0003, top_logprobs: vec![] },
    ];
    let sig5 = extract_token_margin_signal(raw5, &tokens5);
    let sat5 = diagnose_sequence_saturation(&sig5);
    let d5 = engine.verify_and_finalize(&env5, raw5, Some(sig5))?;
    println!(
        "[5] GBNF saturation guard           -> seq_conf={:.3} min_prob={:.3} margin={:.3} saturated={} cascade={:?} wake_esc={}",
        sat5.seq_conf,
        sat5.decision_prob,
        d5.margin_signal.mutation_gate_margin,
        sat5.is_saturated,
        d5.cascade_action,
        d5.fan_out.wake.requires_escalation
    );

    // 6. Fabricated quote paraphrase caught deterministically -> zero poisoned claims.
    let env6 = PerceptionEnvelope::new(
        "t-6",
        scope.clone(),
        "group_chat",
        SenderIdentity::new("u-huda", "Huda"),
        t0.plus_mins(22),
        "Harbor Logistics confirmed dock 3 availability for Tuesday.",
    );
    let fab_json = r#"{
        "track_b": { "social_tone": "professional", "summary_notes": "Harbor quote fabricated." },
        "track_a": {
            "dialogue_act": "Inform",
            "modality": "Fact",
            "polarity": "Assert",
            "should_mutate_belief": true,
            "claims": [{
                "entity": "Harbor Logistics",
                "attribute": "dock_status",
                "value": "ready",
                "polarity": "Assert",
                "evidence_quote": "completely rewritten non-verbatim paraphrase"
            }]
        }
    }"#;
    let d6 = engine.verify_and_finalize(
        &env6,
        fab_json,
        Some(TokenMarginSignal::from_decision_probs(
            0.91, 0.93, 0.94, 5.2,
        )),
    )?;
    println!(
        "[6] Fabricated quote catch          -> mutated={} quarantined={} cascade={:?}",
        d6.mutated_belief_count(),
        d6.gate_report.quarantined_claims.len(),
        d6.cascade_action
    );

    Ok(())
}
