//! Core safety and behavioral invariants for `bunyan-perceive`.

use bunyan_perceive::{
    CascadeAction, ClaimPolarity, ConformalThresholds, DialogueAct, EntailmentVerdict,
    EpistemicModality, OpenProposal, PerceptionEngine, PerceptionEnvelope, PlattCalibrator,
    Polarity, ScopeId, SenderIdentity, SocialTone, TableEntailmentVerifier, Timestamp,
    TokenMarginSignal, compute_auroc, compute_risk_coverage_sweep, export_gbnf_grammar,
    export_json_schema, normalize_arabic_with_map, parse_candidate_lift, verify_span,
};

fn ts(mins: i64) -> Timestamp {
    Timestamp::from_ymd_hms(2026, 12, 6, 10, 0, 0).plus_mins(mins)
}

#[test]
fn i01_schema_and_gbnf_cover_identical_wire_enums() {
    let schema = export_json_schema();
    let gbnf = export_gbnf_grammar();

    for key in ["track_b", "track_a"] {
        assert!(gbnf.contains(&format!("\\\"{key}\\\"")));
    }
    let req = schema["required"].as_array().unwrap();
    assert_eq!(req.len(), 2);
    assert_eq!(req[0].as_str(), Some("track_b"));
    assert_eq!(req[1].as_str(), Some("track_a"));
    assert_eq!(schema["additionalProperties"].as_bool(), Some(false));
}

#[test]
fn i02_mutation_gate_never_leaks_claims_on_traps_jokes_hedges_or_empty_confirm() {
    let scope = ScopeId::new("inv-gate");
    let mut engine = PerceptionEngine::new(scope.clone());
    let sender = SenderIdentity::new("u-omar", "Omar");

    let traps = vec![
        (
            "trap-joke",
            "طبعاً، رح نعتمد حمام زاجل للشحن بدل الباخرة عشان نوفر وقت",
            r#"{"track_b":{"social_tone":"sarcastic","summary_notes":"Pigeon shipping joke."},"track_a":{"dialogue_act":"Joke","modality":"NonLiteral","polarity":"Neutral","should_mutate_belief":false,"claims":[{"entity":"Cedar Warehouse","attribute":"carrier","value":"homing pigeon","polarity":"Assert","evidence_quote":"حمام زاجل"}]}}"#,
        ),
        (
            "trap-hedge",
            "Maybe Harbor Logistics ships next week, not sure yet",
            r#"{"track_b":{"social_tone":"uncertain","summary_notes":"Uncertain estimate."},"track_a":{"dialogue_act":"Inform","modality":"Uncertain","polarity":"Neutral","should_mutate_belief":true,"claims":[{"entity":"Harbor Logistics","attribute":"ship_week","value":"next week","polarity":"Assert","evidence_quote":"ships next week"}]}}"#,
        ),
        (
            "trap-backchannel",
            "تمام",
            r#"{"track_b":{"social_tone":"neutral","summary_notes":"Short ack."},"track_a":{"dialogue_act":"Confirm","modality":"Fact","polarity":"Assert","should_mutate_belief":true,"claims":[{"entity":"Omar","attribute":"confirmed","value":"yes","polarity":"Assert","evidence_quote":"تمام"}]}}"#,
        ),
    ];

    for (idx, (id, text, raw_json)) in traps.into_iter().enumerate() {
        let env = PerceptionEnvelope::new(
            id,
            scope.clone(),
            "group_chat",
            sender.clone(),
            ts(i64::try_from(idx).unwrap_or(0)),
            text,
        );
        let dec = engine
            .verify_and_finalize(
                &env,
                raw_json,
                Some(TokenMarginSignal::from_decision_probs(
                    0.95, 0.96, 0.97, 8.0,
                )),
            )
            .unwrap();
        assert_eq!(
            dec.mutated_belief_count(),
            0,
            "trap {id} leaked claim into belief ground"
        );
        assert!(dec.social_signal.raw_text_preserved);
        assert_eq!(dec.gate_report.quarantined_claims.len(), 1);
    }
}

#[test]
fn i03_arabic_span_backmap_never_breaks_utf8_boundaries() {
    let text = "تمَّ إلغاءُ طَلَبِ الشِّرَاءِ رقم 512 من مَصْنَعِ الشَّمَالِ";
    let (norm, map) = normalize_arabic_with_map(text);
    assert_eq!(norm.chars().count(), map.len());
    for &(start, end) in &map {
        assert!(text.is_char_boundary(start));
        assert!(text.is_char_boundary(end));
        assert!(start < end);
    }

    let env = PerceptionEnvelope::new(
        "ar-span",
        "inv-span",
        "direct_message",
        SenderIdentity::new("u-huda", "Huda"),
        ts(0),
        text,
    );
    let verified = verify_span(
        "تم الغاء طلب الشراء رقم 512",
        &env,
        &bunyan_perceive::SpanVerificationPolicy::default(),
    )
    .expect("arabic variant must map cleanly");
    assert_eq!(
        &text[verified.start_byte..verified.end_byte],
        verified.matched_text
    );
}

#[test]
fn i04_deictic_binding_resolves_first_person_and_blocks_third_person_pronouns() {
    let scope = ScopeId::new("inv-deixis");
    let mut engine = PerceptionEngine::new(scope.clone());
    let sender = SenderIdentity::new("u-maya", "Maya");
    let env = PerceptionEnvelope::new(
        "d-1",
        scope,
        "direct_message",
        sender,
        ts(5),
        "I'll handle the invoice tomorrow; he confirmed it too.",
    );

    let json = r#"{
        "track_b": { "social_tone": "professional", "summary_notes": "Two claims." },
        "track_a": {
            "dialogue_act": "Commit",
            "modality": "Fact",
            "polarity": "Assert",
            "should_mutate_belief": true,
            "claims": [
                {
                    "entity": "I",
                    "attribute": "owner",
                    "value": "invoice",
                    "polarity": "Assert",
                    "evidence_quote": "I'll handle the invoice"
                },
                {
                    "entity": "he",
                    "attribute": "status",
                    "value": "confirmed",
                    "polarity": "Assert",
                    "evidence_quote": "he confirmed it"
                }
            ]
        }
    }"#;

    let dec = engine
        .verify_and_finalize(
            &env,
            json,
            Some(TokenMarginSignal::from_decision_probs(
                0.95, 0.96, 0.97, 8.5,
            )),
        )
        .unwrap();

    assert_eq!(dec.mutated_belief_count(), 1);
    assert_eq!(dec.fan_out.ground.raw_claims[0].entity, "Maya");
    assert_eq!(dec.gate_report.quarantined_claims.len(), 1);
    assert_eq!(dec.gate_report.quarantined_claims[0].raw_claim.entity, "he");
}

#[test]
fn i05_nli_verifier_and_conformal_calibration_block_unentailed_claims() {
    let scope = ScopeId::new("inv-nli");
    let mut engine = PerceptionEngine::new(scope.clone());
    let env = PerceptionEnvelope::new(
        "nli-1",
        scope,
        "direct_message",
        SenderIdentity::new("u-rami", "Rami"),
        ts(10),
        "We discussed Harbor Logistics pricing today.",
    );
    let raw = r#"{
        "track_b": { "social_tone": "professional", "summary_notes": "Pricing call." },
        "track_a": {
            "dialogue_act": "Inform",
            "modality": "Fact",
            "polarity": "Assert",
            "should_mutate_belief": true,
            "claims": [{
                "entity": "Harbor Logistics",
                "attribute": "contract_signed",
                "value": "true",
                "polarity": "Assert",
                "evidence_quote": "discussed Harbor Logistics pricing"
            }]
        }
    }"#;
    let nli = TableEntailmentVerifier::new(0.2).with_quote_verdict(
        "discussed Harbor Logistics pricing",
        EntailmentVerdict::Contradicted { score: 0.08 },
    );

    let output = bunyan_perceive::RawModelOutput {
        raw_json: raw.to_owned(),
        tokens: Vec::new(),
        precomputed_signal: Some(TokenMarginSignal::from_decision_probs(
            0.94, 0.95, 0.96, 7.5,
        )),
        model_meta: bunyan_perceive::ModelMeta::default(),
        latency_ms: None,
    };
    let dec = engine
        .verify_and_finalize_with_output(&env, &output, Some(&nli))
        .unwrap();
    assert_eq!(dec.mutated_belief_count(), 0);
    assert_eq!(dec.gate_report.quarantined_claims.len(), 1);

    // Also validate Platt + conformal + AUROC helpers on boundary inputs.
    let mut platt = PlattCalibrator::default();
    platt.fit_batch(&[(0.9, true), (0.1, false)], 10, 0.3);
    assert!(platt.predict(0.9) > platt.predict(0.1));
    let conformal =
        ConformalThresholds::fit_split_conformal(&[(0.2, false), (0.8, true)], 0.1, 0.35);
    assert!(conformal.tau_low <= conformal.tau_high);
    assert_eq!(compute_auroc(&[0.9, 0.2], &[true, false]), Some(1.0));
    let sweep = compute_risk_coverage_sweep(&[]);
    assert_eq!(sweep, Vec::new());
}

#[test]
fn i06_wire_aliases_deserialize_cleanly_for_v0_eval_compatibility() {
    let v0_json = r#"{
        "track_b": { "social_tone": "warm", "summary_notes": "Compatible." },
        "track_a": {
            "dialogue_act": "Ask",
            "modality": "Asserted",
            "polarity": "Affirmative",
            "should_mutate_belief": false,
            "claims": [{
                "entity": "Maya",
                "attribute": "status",
                "value": "ready",
                "polarity": "Affirmative",
                "evidence_quote": "ready"
            }]
        }
    }"#;
    let parsed = parse_candidate_lift(v0_json).expect("v0 aliases parse");
    assert_eq!(parsed.track_a.dialogue_act, DialogueAct::Question);
    assert_eq!(parsed.track_a.modality, EpistemicModality::Fact);
    assert_eq!(parsed.track_a.polarity, Polarity::Assert);
    assert_eq!(parsed.track_a.claims[0].polarity, ClaimPolarity::Assert);
    assert_eq!(parsed.track_b.social_tone, SocialTone::Warm);

    let env = PerceptionEnvelope::new(
        "v0-compat",
        "scope",
        "direct_message",
        SenderIdentity::new("u-maya", "Maya"),
        ts(1),
        "ready",
    )
    .with_open_proposal(OpenProposal::new("p1", "Tariq", "Ready?"));
    let mut eng = PerceptionEngine::new("scope");
    let dec = eng.verify_and_finalize(&env, v0_json, None).unwrap();
    assert_eq!(dec.mutated_belief_count(), 0);
    assert!(matches!(
        dec.cascade_action,
        CascadeAction::Escalate { .. } | CascadeAction::Abstain { .. }
    ));
}
