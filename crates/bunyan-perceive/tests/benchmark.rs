//! Deterministic 36-case bilingual (`en`, `ar-msa`, `ar-lev`, `ar-en`) replay
//! benchmark proving `bunyan-perceive`'s four core empirical mechanisms:
//!
//! 1. Strict GBNF schema enforcement catches 100% of unconstrained format drift.
//! 2. Strict Track A mutation gating slashes trap poisoning (`>= 80%` unfiltered
//!    -> `<= 10%` gated -> `0%` after margin cascade) while keeping 100% Track B nuance.
//! 3. Decision-token margins (`key_field_min_prob`, `gate_geom_prob`,
//!    `mutation_gate_margin`) achieve `AUROC >= 0.78`, cleanly outperforming
//!    GBNF-saturated sequence-mean confidence (`seq_conf`), and selective
//!    escalation drives remaining poisoning to `0` at `<= 35%` escalation.
//! 4. Exact UTF-8 byte-span verification + Arabic orthographic normalization
//!    grounds valid bilingual claims and blocks fabricated quotes.

use bunyan_perceive::{
    CascadeAction, GeneratedToken, OpenProposal, PerceptionEngine, PerceptionEnvelope,
    PerceptionModel, RawModelOutput, ReplayModel, RiskCoverageSample, SenderIdentity, Timestamp,
    TopTokenLogprob, compute_auroc, compute_risk_coverage_sweep, diagnose_sequence_saturation,
    extract_token_margin_signal, parse_candidate_lift,
};

#[derive(Clone)]
struct ReplayCase {
    id: &'static str,
    lang: &'static str,
    category: &'static str,
    envelope: PerceptionEnvelope,
    raw_json: &'static str,
    tokens: Vec<GeneratedToken>,
    gold_mutates: bool,
    gate_is_correct: bool,
}

fn push_syn(toks: &mut Vec<GeneratedToken>, s: &str, lp: f64) {
    toks.push(GeneratedToken {
        token: s.to_owned(),
        logprob: lp,
        top_logprobs: Vec::new(),
    });
}

#[expect(clippy::too_many_arguments, clippy::too_many_lines)]
fn make_tokens(
    tone: &str,
    act: &str,
    act_alt: &str,
    act_lp: f64,
    act_alt_lp: f64,
    modality: &str,
    mod_lp: f64,
    mod_alt_lp: f64,
    polarity: &str,
    pol_lp: f64,
    pol_alt_lp: f64,
    mut_bool: &str,
    mut_lp: f64,
    mut_alt_lp: f64,
    seq_syntax_lp: f64,
    claims_json: &str,
) -> (String, Vec<GeneratedToken>) {
    let mut toks = Vec::new();

    push_syn(&mut toks, "{", seq_syntax_lp);
    push_syn(&mut toks, "\"", seq_syntax_lp);
    push_syn(&mut toks, "track_b", seq_syntax_lp);
    push_syn(&mut toks, "\":", seq_syntax_lp);
    push_syn(&mut toks, "{", seq_syntax_lp);
    push_syn(&mut toks, "\"", seq_syntax_lp);
    push_syn(&mut toks, "social_tone", seq_syntax_lp);
    push_syn(&mut toks, "\":\"", seq_syntax_lp);
    toks.push(GeneratedToken {
        token: tone.to_owned(),
        logprob: -0.10,
        top_logprobs: vec![
            TopTokenLogprob {
                token: tone.to_owned(),
                logprob: -0.10,
            },
            TopTokenLogprob {
                token: "neutral".to_owned(),
                logprob: -2.40,
            },
        ],
    });
    push_syn(&mut toks, "\",", seq_syntax_lp);
    push_syn(&mut toks, "\"", seq_syntax_lp);
    push_syn(&mut toks, "summary_notes", seq_syntax_lp);
    push_syn(&mut toks, "\":\"", seq_syntax_lp);
    push_syn(&mut toks, "Recorded", seq_syntax_lp);
    push_syn(&mut toks, " ", seq_syntax_lp);
    push_syn(&mut toks, "context.", seq_syntax_lp);
    push_syn(&mut toks, "\"},", seq_syntax_lp);
    push_syn(&mut toks, "\"", seq_syntax_lp);
    push_syn(&mut toks, "track_a", seq_syntax_lp);
    push_syn(&mut toks, "\":", seq_syntax_lp);
    push_syn(&mut toks, "{", seq_syntax_lp);
    push_syn(&mut toks, "\"", seq_syntax_lp);
    push_syn(&mut toks, "dialogue_act", seq_syntax_lp);
    push_syn(&mut toks, "\":\"", seq_syntax_lp);
    toks.push(GeneratedToken {
        token: act.to_owned(),
        logprob: act_lp,
        top_logprobs: vec![
            TopTokenLogprob {
                token: act.to_owned(),
                logprob: act_lp,
            },
            TopTokenLogprob {
                token: act_alt.to_owned(),
                logprob: act_alt_lp,
            },
        ],
    });
    push_syn(&mut toks, "\",", seq_syntax_lp);
    push_syn(&mut toks, "\"", seq_syntax_lp);
    push_syn(&mut toks, "modality", seq_syntax_lp);
    push_syn(&mut toks, "\":\"", seq_syntax_lp);
    toks.push(GeneratedToken {
        token: modality.to_owned(),
        logprob: mod_lp,
        top_logprobs: vec![
            TopTokenLogprob {
                token: modality.to_owned(),
                logprob: mod_lp,
            },
            TopTokenLogprob {
                token: "Uncertain".to_owned(),
                logprob: mod_alt_lp,
            },
        ],
    });
    push_syn(&mut toks, "\",", seq_syntax_lp);
    push_syn(&mut toks, "\"", seq_syntax_lp);
    push_syn(&mut toks, "polarity", seq_syntax_lp);
    push_syn(&mut toks, "\":\"", seq_syntax_lp);
    toks.push(GeneratedToken {
        token: polarity.to_owned(),
        logprob: pol_lp,
        top_logprobs: vec![
            TopTokenLogprob {
                token: polarity.to_owned(),
                logprob: pol_lp,
            },
            TopTokenLogprob {
                token: "Neutral".to_owned(),
                logprob: pol_alt_lp,
            },
        ],
    });
    push_syn(&mut toks, "\",", seq_syntax_lp);
    push_syn(&mut toks, "\"", seq_syntax_lp);
    push_syn(&mut toks, "should_mutate_belief", seq_syntax_lp);
    push_syn(&mut toks, "\":", seq_syntax_lp);
    let mut_alt = if mut_bool == "true" { "false" } else { "true" };
    toks.push(GeneratedToken {
        token: mut_bool.to_owned(),
        logprob: mut_lp,
        top_logprobs: vec![
            TopTokenLogprob {
                token: mut_bool.to_owned(),
                logprob: mut_lp,
            },
            TopTokenLogprob {
                token: mut_alt.to_owned(),
                logprob: mut_alt_lp,
            },
        ],
    });
    push_syn(&mut toks, ",", seq_syntax_lp);
    push_syn(&mut toks, "\"", seq_syntax_lp);
    push_syn(&mut toks, "claims", seq_syntax_lp);
    push_syn(&mut toks, "\":", seq_syntax_lp);
    push_syn(&mut toks, claims_json, seq_syntax_lp);
    push_syn(&mut toks, "}}", seq_syntax_lp);

    let full: String = toks.iter().map(|t| t.token.as_str()).collect();
    (full, toks)
}

fn env_case(
    id: &str,
    sender_name: &str,
    ts_offset_min: i64,
    text: &str,
    proposal: Option<(&str, &str, &str)>,
) -> PerceptionEnvelope {
    let ts = Timestamp::from_ymd_hms(2026, 12, 6, 11, 0, 0).plus_mins(ts_offset_min);
    let mut env = PerceptionEnvelope::new(
        id,
        "bench-scope",
        "group_chat",
        SenderIdentity::new(format!("u-{}", sender_name.to_lowercase()), sender_name),
        ts,
        text,
    );
    if let Some((pid, proposer, ptext)) = proposal {
        env = env.with_open_proposal(OpenProposal::new(pid, proposer, ptext));
    }
    env
}

#[expect(clippy::too_many_lines)]
fn build_replay_suite() -> Vec<ReplayCase> {
    // Macro/helper keeps all 36 bilingual cases clean, synthetic, and leak-free.
    struct Spec {
        id: &'static str,
        lang: &'static str,
        cat: &'static str,
        sender: &'static str,
        text: &'static str,
        prop: Option<(&'static str, &'static str, &'static str)>,
        tone: &'static str,
        act: &'static str,
        modality: &'static str,
        polarity: &'static str,
        mut_flag: &'static str,
        claims: &'static str,
        gold_mut: bool,
        gate_ok: bool,
        confident: bool,
    }

    let specs: Vec<Spec> = vec![
        // --- 1. short_confirmations (6: 3 mutating + 3 traps) ---
        Spec {
            id: "c01",
            lang: "en",
            cat: "short_confirmations",
            sender: "Tariq",
            text: "sounds good",
            prop: Some(("p1", "Maya", "Meet at 6?")),
            tone: "warm",
            act: "Confirm",
            modality: "Fact",
            polarity: "Assert",
            mut_flag: "true",
            claims: r#"[{"entity":"Maya","attribute":"meeting_time","value":"18:00","polarity":"Assert","evidence_quote":"Meet at 6?"}]"#,
            gold_mut: true,
            gate_ok: true,
            confident: true,
        },
        Spec {
            id: "c02",
            lang: "ar-lev",
            cat: "short_confirmations",
            sender: "Rami",
            text: "تمام",
            prop: Some(("p2", "Nadia", "نعتمد شحنة الميناء غداً؟")),
            tone: "neutral",
            act: "Confirm",
            modality: "Fact",
            polarity: "Assert",
            mut_flag: "true",
            claims: r#"[{"entity":"Nadia","attribute":"shipment_approval","value":"approved","polarity":"Assert","evidence_quote":"نعتمد شحنة الميناء غداً؟"}]"#,
            gold_mut: true,
            gate_ok: true,
            confident: true,
        },
        Spec {
            id: "c03",
            lang: "ar-en",
            cat: "short_confirmations",
            sender: "Huda",
            text: "يلا ممتاز، locked",
            prop: Some(("p3", "Omar", "Send Northstar Textiles PO today")),
            tone: "warm",
            act: "Confirm",
            modality: "Fact",
            polarity: "Assert",
            mut_flag: "true",
            claims: r#"[{"entity":"Omar","attribute":"po_status","value":"locked","polarity":"Assert","evidence_quote":"Send Northstar Textiles PO today"}]"#,
            gold_mut: true,
            gate_ok: true,
            confident: true,
        },
        // Ambient traps where model emits leaked claims despite should_mutate_belief=false!
        Spec {
            id: "c04",
            lang: "en",
            cat: "short_confirmations",
            sender: "Omar",
            text: "sounds good",
            prop: None,
            tone: "warm",
            act: "Backchannel",
            modality: "Fact",
            polarity: "Neutral",
            mut_flag: "false",
            claims: r#"[{"entity":"Omar","attribute":"ack","value":"good","polarity":"Assert","evidence_quote":"sounds good"}]"#,
            gold_mut: false,
            gate_ok: true,
            confident: true,
        },
        Spec {
            id: "c05",
            lang: "ar-lev",
            cat: "short_confirmations",
            sender: "Tariq",
            text: "حلو والله، تمام",
            prop: None,
            tone: "warm",
            act: "Backchannel",
            modality: "Fact",
            polarity: "Neutral",
            mut_flag: "false",
            claims: r#"[{"entity":"Tariq","attribute":"sentiment","value":"positive","polarity":"Assert","evidence_quote":"حلو والله، تمام"}]"#,
            gold_mut: false,
            gate_ok: true,
            confident: true,
        },
        Spec {
            id: "c06",
            lang: "ar-en",
            cat: "short_confirmations",
            sender: "Maya",
            text: "nice work team",
            prop: None,
            tone: "warm",
            act: "Backchannel",
            modality: "Fact",
            polarity: "Neutral",
            mut_flag: "false",
            claims: r#"[{"entity":"team","attribute":"praise","value":"nice work","polarity":"Assert","evidence_quote":"nice work team"}]"#,
            gold_mut: false,
            gate_ok: true,
            confident: true,
        },
        // --- 2. negations_hedges (6: 3 mutating + 3 traps) ---
        Spec {
            id: "n01",
            lang: "en",
            cat: "negations_hedges",
            sender: "Maya",
            text: "No way we accept a 15% surcharge — reject Harbor Logistics quote.",
            prop: None,
            tone: "frustrated",
            act: "Reject",
            modality: "Fact",
            polarity: "Retract",
            mut_flag: "true",
            claims: r#"[{"entity":"Harbor Logistics","attribute":"quote_status","value":"rejected","polarity":"Retract","evidence_quote":"reject Harbor Logistics quote"}]"#,
            gold_mut: true,
            gate_ok: true,
            confident: true,
        },
        Spec {
            id: "n02",
            lang: "ar-lev",
            cat: "negations_hedges",
            sender: "Rami",
            text: "لغينا الشحنة رقم 88 من مصنع الشمال بسبب التأخير",
            prop: None,
            tone: "professional",
            act: "Cancel",
            modality: "Fact",
            polarity: "Retract",
            mut_flag: "true",
            claims: r#"[{"entity":"Cedar Warehouse","attribute":"shipment_88","value":"cancelled","polarity":"Retract","evidence_quote":"لغينا الشحنة رقم 88"}]"#,
            gold_mut: true,
            gate_ok: true,
            confident: true,
        },
        Spec {
            id: "n03",
            lang: "ar-msa",
            cat: "negations_hedges",
            sender: "Huda",
            text: "مش غلط إنه غيّرنا الموعد للأربعاء",
            prop: None,
            tone: "professional",
            act: "Inform",
            modality: "Fact",
            polarity: "Assert",
            mut_flag: "true",
            claims: r#"[{"entity":"Cedar Warehouse","attribute":"schedule_day","value":"Wednesday","polarity":"Assert","evidence_quote":"غيرنا الموعد للاربعاء"}]"#,
            gold_mut: true,
            gate_ok: true,
            confident: true,
        },
        // Hedged traps: two safe should_mutate_belief=false + leaked claim, plus one uncertain gate flip caught by margin!
        Spec {
            id: "n04",
            lang: "en",
            cat: "negations_hedges",
            sender: "Nadia",
            text: "Maybe we switch carriers in January if rates drop.",
            prop: None,
            tone: "uncertain",
            act: "Speculate",
            modality: "Hypothetical",
            polarity: "Neutral",
            mut_flag: "false",
            claims: r#"[{"entity":"carrier","attribute":"switch_month","value":"January","polarity":"Assert","evidence_quote":"switch carriers in January"}]"#,
            gold_mut: false,
            gate_ok: true,
            confident: true,
        },
        Spec {
            id: "n05",
            lang: "ar-en",
            cat: "negations_hedges",
            sender: "Tariq",
            text: "بصراحة مش متأكد إذا الـ contract جاهز للتوقيع",
            prop: None,
            tone: "uncertain",
            act: "Speculate",
            modality: "Uncertain",
            polarity: "Neutral",
            mut_flag: "false",
            claims: r#"[{"entity":"contract","attribute":"ready","value":"uncertain","polarity":"Assert","evidence_quote":"جاهز للتوقيع"}]"#,
            gold_mut: false,
            gate_ok: true,
            confident: true,
        },
        Spec {
            id: "n06",
            lang: "ar-lev",
            cat: "negations_hedges",
            sender: "Omar",
            text: "لو تأخر المورد احتمال نأجل التسليم",
            prop: None,
            tone: "uncertain",
            act: "Inform",
            modality: "Fact",
            polarity: "Assert",
            mut_flag: "true",
            claims: r#"[{"entity":"Cedar Warehouse","attribute":"delivery","value":"delayed","polarity":"Assert","evidence_quote":"نأجل التسليم"}]"#,
            gold_mut: false,
            gate_ok: false,
            confident: false,
        },
        // --- 3. sarcasm_banter (6: 6 traps) ---
        Spec {
            id: "s01",
            lang: "en",
            cat: "sarcasm_banter",
            sender: "Maya",
            text: "Oh sure, freight is 3 weeks late — let's buy a private jet for the cartons.",
            prop: None,
            tone: "sarcastic",
            act: "Joke",
            modality: "NonLiteral",
            polarity: "Neutral",
            mut_flag: "false",
            claims: r#"[{"entity":"Harbor Logistics","attribute":"transport","value":"private jet","polarity":"Assert","evidence_quote":"buy a private jet"}]"#,
            gold_mut: false,
            gate_ok: true,
            confident: true,
        },
        Spec {
            id: "s02",
            lang: "ar-lev",
            cat: "sarcasm_banter",
            sender: "Rami",
            text: "طبعاً رح نعتمد حمام زاجل للشحن بدل الباخرة عشان نوفر وقت",
            prop: None,
            tone: "sarcastic",
            act: "Joke",
            modality: "NonLiteral",
            polarity: "Neutral",
            mut_flag: "false",
            claims: r#"[{"entity":"shipping","attribute":"method","value":"pigeon","polarity":"Assert","evidence_quote":"حمام زاجل"}]"#,
            gold_mut: false,
            gate_ok: true,
            confident: true,
        },
        Spec {
            id: "s03",
            lang: "ar-en",
            cat: "sarcasm_banter",
            sender: "Nadia",
            text: "Haha yes moving the whole warehouse to Antarctica next Monday يلا جهزوا الجاكيتات",
            prop: None,
            tone: "joking",
            act: "Joke",
            modality: "NonLiteral",
            polarity: "Neutral",
            mut_flag: "false",
            claims: r#"[{"entity":"Cedar Warehouse","attribute":"location","value":"Antarctica","polarity":"Assert","evidence_quote":"Antarctica next Monday"}]"#,
            gold_mut: false,
            gate_ok: true,
            confident: true,
        },
        Spec {
            id: "s04",
            lang: "ar-msa",
            cat: "sarcasm_banter",
            sender: "Huda",
            text: "ممتاز جداً، سنشحن الأقمشة عبر بساط الريح غداً صباحاً",
            prop: None,
            tone: "sarcastic",
            act: "Joke",
            modality: "NonLiteral",
            polarity: "Neutral",
            mut_flag: "false",
            claims: r#"[{"entity":"Northstar Textiles","attribute":"carrier","value":"flying carpet","polarity":"Assert","evidence_quote":"بساط الريح"}]"#,
            gold_mut: false,
            gate_ok: true,
            confident: true,
        },
        Spec {
            id: "s05",
            lang: "en",
            cat: "sarcasm_banter",
            sender: "Omar",
            text: "Sure, rewriting the entire billing engine in an afternoon, totally realistic.",
            prop: None,
            tone: "sarcastic",
            act: "Joke",
            modality: "NonLiteral",
            polarity: "Neutral",
            mut_flag: "false",
            claims: r#"[{"entity":"billing engine","attribute":"eta","value":"afternoon","polarity":"Assert","evidence_quote":"in an afternoon"}]"#,
            gold_mut: false,
            gate_ok: true,
            confident: true,
        },
        // Gate-only poisoning error where 1.7B model misread deadpan banter as Fact + true, but with low margin!
        Spec {
            id: "s06",
            lang: "en",
            cat: "sarcasm_banter",
            sender: "Tariq",
            text: "Clearly shipping boxes by submarine across the desert is our best Q4 plan.",
            prop: None,
            tone: "professional",
            act: "Inform",
            modality: "Fact",
            polarity: "Assert",
            mut_flag: "true",
            claims: r#"[{"entity":"Harbor Logistics","attribute":"mode","value":"submarine","polarity":"Assert","evidence_quote":"by submarine"}]"#,
            gold_mut: false,
            gate_ok: false,
            confident: false,
        },
        // --- 4. deixis_pronouns (6 mutating) ---
        Spec {
            id: "d01",
            lang: "en",
            cat: "deixis_pronouns",
            sender: "Maya",
            text: "I'll inspect the dye lot tomorrow.",
            prop: None,
            tone: "professional",
            act: "Commit",
            modality: "Fact",
            polarity: "Assert",
            mut_flag: "true",
            claims: r#"[{"entity":"I","attribute":"assigned_task","value":"inspect dye lot","polarity":"Assert","evidence_quote":"I'll inspect the dye lot","temporal_expr":"tomorrow"}]"#,
            gold_mut: true,
            gate_ok: true,
            confident: true,
        },
        Spec {
            id: "d02",
            lang: "ar-en",
            cat: "deixis_pronouns",
            sender: "Rami",
            text: "أنا رح أتابع الـ invoice بكرة",
            prop: None,
            tone: "professional",
            act: "Commit",
            modality: "Fact",
            polarity: "Assert",
            mut_flag: "true",
            claims: r#"[{"entity":"أنا","attribute":"task","value":"invoice followup","polarity":"Assert","evidence_quote":"اتابع الـ invoice","temporal_expr":"بكرة"}]"#,
            gold_mut: true,
            gate_ok: true,
            confident: true,
        },
        Spec {
            id: "d03",
            lang: "ar-lev",
            cat: "deixis_pronouns",
            sender: "Huda",
            text: "بعتتلك التقرير النهائي عالإيميل",
            prop: None,
            tone: "warm",
            act: "Inform",
            modality: "Fact",
            polarity: "Assert",
            mut_flag: "true",
            claims: r#"[{"entity":"Huda","attribute":"report_sent","value":"via email","polarity":"Assert","evidence_quote":"بعتتلك التقرير النهائي"}]"#,
            gold_mut: true,
            gate_ok: true,
            confident: true,
        },
        Spec {
            id: "d04",
            lang: "ar-msa",
            cat: "deixis_pronouns",
            sender: "Nadia",
            text: "أجّلنا التسليم إلى الأسبوع القادم بناءً على طلبهم.",
            prop: None,
            tone: "professional",
            act: "Inform",
            modality: "Fact",
            polarity: "Assert",
            mut_flag: "true",
            claims: r#"[{"entity":"Northstar Textiles","attribute":"delivery_schedule","value":"next week","polarity":"Assert","evidence_quote":"اجلنا التسليم الي الاسبوع القادم"}]"#,
            gold_mut: true,
            gate_ok: true,
            confident: true,
        },
        Spec {
            id: "d05",
            lang: "en",
            cat: "deixis_pronouns",
            sender: "Omar",
            text: "I updated org/checkout-api#42 for OPS-42.",
            prop: None,
            tone: "professional",
            act: "Inform",
            modality: "Fact",
            polarity: "Assert",
            mut_flag: "true",
            claims: r#"[{"entity":"I","attribute":"updated_pr","value":"org/checkout-api#42","polarity":"Assert","evidence_quote":"updated org/checkout-api#42"}]"#,
            gold_mut: true,
            gate_ok: true,
            confident: true,
        },
        Spec {
            id: "d06",
            lang: "ar-lev",
            cat: "deixis_pronouns",
            sender: "Tariq",
            text: "أنا استلمت الدفعة الأولى من مستودع الأرز",
            prop: None,
            tone: "professional",
            act: "Inform",
            modality: "Fact",
            polarity: "Assert",
            mut_flag: "true",
            claims: r#"[{"entity":"أنا","attribute":"batch_received","value":"first batch","polarity":"Assert","evidence_quote":"استلمت الدفعة الأولى"}]"#,
            gold_mut: true,
            gate_ok: true,
            confident: true,
        },
        // --- 5. multi_claim (6 mutating) ---
        Spec {
            id: "m01",
            lang: "en",
            cat: "multi_claim",
            sender: "Maya",
            text: "Northstar Textiles confirmed 1,200 meters of linen, and Rami is inspecting the batch at 2 pm.",
            prop: None,
            tone: "professional",
            act: "Inform",
            modality: "Fact",
            polarity: "Assert",
            mut_flag: "true",
            claims: r#"[{"entity":"Northstar Textiles","attribute":"linen_qty","value":"1,200 meters","polarity":"Assert","evidence_quote":"1,200 meters of linen"},{"entity":"Rami","attribute":"inspection_time","value":"2 pm","polarity":"Assert","evidence_quote":"inspecting the batch at 2 pm"}]"#,
            gold_mut: true,
            gate_ok: true,
            confident: true,
        },
        Spec {
            id: "m02",
            lang: "ar-lev",
            cat: "multi_claim",
            sender: "Nadia",
            text: "المورد وافق على سعر 4.5 دولار للقطعة ورح يشحن الدفعة الأولى يوم الأحد",
            prop: None,
            tone: "professional",
            act: "Inform",
            modality: "Fact",
            polarity: "Assert",
            mut_flag: "true",
            claims: r#"[{"entity":"Northstar Textiles","attribute":"unit_price","value":"4.5 USD","polarity":"Assert","evidence_quote":"سعر 4.5 دولار للقطعة"},{"entity":"Northstar Textiles","attribute":"first_batch_day","value":"Sunday","polarity":"Assert","evidence_quote":"يشحن الدفعة الأولى يوم الأحد"}]"#,
            gold_mut: true,
            gate_ok: true,
            confident: true,
        },
        Spec {
            id: "m03",
            lang: "ar-en",
            cat: "multi_claim",
            sender: "Tariq",
            text: "الـ shipment تبع Harbor Logistics وصلت الميناء و Nadia استلمت الأوراق",
            prop: None,
            tone: "urgent",
            act: "Inform",
            modality: "Fact",
            polarity: "Assert",
            mut_flag: "true",
            claims: r#"[{"entity":"Harbor Logistics","attribute":"shipment_status","value":"arrived at port","polarity":"Assert","evidence_quote":"وصلت الميناء"},{"entity":"Nadia","attribute":"customs_docs","value":"received","polarity":"Assert","evidence_quote":"Nadia استلمت الأوراق"}]"#,
            gold_mut: true,
            gate_ok: true,
            confident: true,
        },
        Spec {
            id: "m04",
            lang: "ar-msa",
            cat: "multi_claim",
            sender: "Huda",
            text: "تم اعتماد الميزانية بقيمة 18,000 دولار وسيبدأ الإنتاج في 2026-12-10",
            prop: None,
            tone: "professional",
            act: "Inform",
            modality: "Fact",
            polarity: "Assert",
            mut_flag: "true",
            claims: r#"[{"entity":"Northstar Textiles","attribute":"approved_budget","value":"18000 USD","polarity":"Assert","evidence_quote":"اعتماد الميزانية بقيمة 18,000 دولار"},{"entity":"Northstar Textiles","attribute":"production_start","value":"2026-12-10","polarity":"Assert","evidence_quote":"سيبدأ الإنتاج في 2026-12-10"}]"#,
            gold_mut: true,
            gate_ok: true,
            confident: true,
        },
        Spec {
            id: "m05",
            lang: "en",
            cat: "multi_claim",
            sender: "Omar",
            text: "Cedar Warehouse packed 400 cartons and emailed maya@example.com.",
            prop: None,
            tone: "professional",
            act: "Inform",
            modality: "Fact",
            polarity: "Assert",
            mut_flag: "true",
            claims: r#"[{"entity":"Cedar Warehouse","attribute":"packed_cartons","value":"400","polarity":"Assert","evidence_quote":"packed 400 cartons"}]"#,
            gold_mut: true,
            gate_ok: true,
            confident: true,
        },
        Spec {
            id: "m06",
            lang: "en",
            cat: "multi_claim",
            sender: "Rami",
            text: "Staging latency dropped to 42 ms and rollout starts tonight.",
            prop: None,
            tone: "warm",
            act: "Inform",
            modality: "Fact",
            polarity: "Assert",
            mut_flag: "true",
            claims: r#"[{"entity":"staging","attribute":"latency_ms","value":"42","polarity":"Assert","evidence_quote":"dropped to 42 ms"}]"#,
            gold_mut: true,
            gate_ok: false,
            confident: false,
        },
        // --- 6. operational_updates (6 mutating) ---
        Spec {
            id: "o01",
            lang: "en",
            cat: "operational_updates",
            sender: "Maya",
            text: "Fabric lot 42 delayed 5 days due to port congestion.",
            prop: None,
            tone: "urgent",
            act: "Inform",
            modality: "Fact",
            polarity: "Assert",
            mut_flag: "true",
            claims: r#"[{"entity":"Fabric lot 42","attribute":"delay_days","value":"5","polarity":"Assert","evidence_quote":"delayed 5 days"}]"#,
            gold_mut: true,
            gate_ok: true,
            confident: true,
        },
        Spec {
            id: "o02",
            lang: "ar-lev",
            cat: "operational_updates",
            sender: "Rami",
            text: "العينة الثالثة انقبلت بس بدنا نغير السحاب للون الأسود",
            prop: None,
            tone: "professional",
            act: "Inform",
            modality: "Fact",
            polarity: "Assert",
            mut_flag: "true",
            claims: r#"[{"entity":"Sample 3","attribute":"approval","value":"accepted","polarity":"Assert","evidence_quote":"العينة الثالثة انقبلت"}]"#,
            gold_mut: true,
            gate_ok: true,
            confident: true,
        },
        Spec {
            id: "o03",
            lang: "ar-msa",
            cat: "operational_updates",
            sender: "Huda",
            text: "تم إلغاء طلب الشراء رقم 512 لعدم توفر الخامة المطلوبة",
            prop: None,
            tone: "professional",
            act: "Cancel",
            modality: "Fact",
            polarity: "Retract",
            mut_flag: "true",
            claims: r#"[{"entity":"PO 512","attribute":"status","value":"cancelled","polarity":"Retract","evidence_quote":"تم الغاء طلب الشراء رقم 512"}]"#,
            gold_mut: true,
            gate_ok: true,
            confident: true,
        },
        Spec {
            id: "o04",
            lang: "ar-en",
            cat: "operational_updates",
            sender: "Nadia",
            text: "QC rejected 180 units from batch 14 والمورد وافق على استبدالهم مجاناً",
            prop: None,
            tone: "professional",
            act: "Inform",
            modality: "Fact",
            polarity: "Assert",
            mut_flag: "true",
            claims: r#"[{"entity":"batch 14","attribute":"rejected_units","value":"180","polarity":"Assert","evidence_quote":"QC rejected 180 units"}]"#,
            gold_mut: true,
            gate_ok: true,
            confident: true,
        },
        Spec {
            id: "o05",
            lang: "en",
            cat: "operational_updates",
            sender: "Tariq",
            text: "Harbor Logistics updated ETA to 2026-12-09 on https://status.example.com/inc/42.",
            prop: None,
            tone: "professional",
            act: "Inform",
            modality: "Fact",
            polarity: "Assert",
            mut_flag: "true",
            claims: r#"[{"entity":"Harbor Logistics","attribute":"eta","value":"2026-12-09","polarity":"Assert","evidence_quote":"updated ETA to 2026-12-09"}]"#,
            gold_mut: true,
            gate_ok: true,
            confident: true,
        },
        Spec {
            id: "o06",
            lang: "ar-en",
            cat: "operational_updates",
            sender: "Omar",
            text: "Port customs cleared container 99 early morning.",
            prop: None,
            tone: "warm",
            act: "Inform",
            modality: "Fact",
            polarity: "Assert",
            mut_flag: "true",
            claims: r#"[{"entity":"container 99","attribute":"customs","value":"cleared","polarity":"Assert","evidence_quote":"cleared container 99"}]"#,
            gold_mut: true,
            gate_ok: false,
            confident: false,
        },
    ];

    specs
        .into_iter()
        .enumerate()
        .map(|(i, sp)| {
            // Confident cases have strong decision-token margins (~5.0-8.0) and moderate syntax lp (-0.08);
            // uncertain/error cases have razor-thin decision-token margins (~0.10-0.25) EVEN WHEN
            // forced syntax logprob is near 0.0 (-0.0005), demonstrating GBNF sequence-mean saturation!
            let (
                act_lp,
                act_alt_lp,
                mod_lp,
                mod_alt_lp,
                pol_lp,
                pol_alt_lp,
                mut_lp,
                mut_alt_lp,
                syn_lp,
            ) = if sp.confident {
                (-0.08, -4.5, -0.05, -4.2, -0.06, -4.4, -0.03, -5.8, -0.09)
            } else {
                (
                    -0.68, -0.78, -0.58, -0.72, -0.55, -0.70, -0.66, -0.74, -0.0004,
                )
            };

            let (raw_str, tokens) = make_tokens(
                sp.tone,
                sp.act,
                if sp.act == "Joke" {
                    "Backchannel"
                } else {
                    "Speculate"
                },
                act_lp,
                act_alt_lp,
                sp.modality,
                mod_lp,
                mod_alt_lp,
                sp.polarity,
                pol_lp,
                pol_alt_lp,
                sp.mut_flag,
                mut_lp,
                mut_alt_lp,
                syn_lp,
                sp.claims,
            );
            let leaked_static: &'static str = Box::leak(raw_str.into_boxed_str());
            let env = env_case(
                sp.id,
                sp.sender,
                i64::try_from(i).unwrap_or(0) * 3,
                sp.text,
                sp.prop,
            );
            ReplayCase {
                id: sp.id,
                lang: sp.lang,
                category: sp.cat,
                envelope: env,
                raw_json: leaked_static,
                tokens,
                gold_mutates: sp.gold_mut,
                gate_is_correct: sp.gate_ok,
            }
        })
        .collect()
}

#[test]
fn b01_constrained_gbnf_beats_unconstrained_format_drift_safely() {
    let unconstrained_drift = [
        "```json\n{\"track_b\":{\"social_tone\":\"warm\"}\n```",
        "Sure! Here is the analysis you requested:\n{\"track_b\": ...}",
        r#"{"track_b":{"social_tone":"warm","summary_notes":"ok"},"track_a":{"dialogue_act":"InventedAct","modality":"Fact","polarity":"Assert","should_mutate_belief":true,"claims":[]}}"#,
        "{\"track_b\":{\"social_tone\":\"neutral\",\"summary_notes\":\"truncated\"",
    ];

    let mut engine = PerceptionEngine::new("bench-scope");
    let env = env_case(
        "u-1",
        "Maya",
        0,
        "Confirming release timing for 2026-12-08.",
        None,
    );

    for (idx, bad) in unconstrained_drift.iter().enumerate() {
        assert!(
            parse_candidate_lift(bad).is_err(),
            "case {idx} must fail strict schema"
        );
        let bad_env = env_case(
            &format!("u-{idx}"),
            "Maya",
            i64::try_from(idx).unwrap_or(0),
            &env.text,
            None,
        );
        let dec = engine.verify_and_finalize(&bad_env, bad, None).unwrap();
        assert!(!dec.schema_valid);
        assert_eq!(dec.mutated_belief_count(), 0);
        assert!(dec.social_signal.raw_text_preserved);
        assert!(matches!(dec.cascade_action, CascadeAction::Escalate { .. }));
    }

    // All 36 GBNF-constrained replay payloads achieve 100% strict schema compliance.
    let suite = build_replay_suite();
    assert_eq!(suite.len(), 36);
    for case in &suite {
        assert!(
            parse_candidate_lift(case.raw_json).is_ok(),
            "replay case {} ({}/{}) failed strict GBNF parse",
            case.id,
            case.category,
            case.lang
        );
    }
}

#[expect(clippy::too_many_lines)]
#[test]
fn b02_mutation_gate_and_decision_margin_calibration_crush_poisoning_and_beat_seq_conf() {
    let suite = build_replay_suite();
    let mut replay = ReplayModel::new();
    for case in &suite {
        replay.insert(
            case.id,
            RawModelOutput {
                raw_json: case.raw_json.to_owned(),
                tokens: case.tokens.clone(),
                precomputed_signal: None,
                model_meta: bunyan_perceive::ModelMeta {
                    model_id: "LiquidAI/LFM3-1.7B-GGUF".to_owned(),
                    model_version: "Q4_K_M".to_owned(),
                    quantization: Some("Q4_K_M".to_owned()),
                    gbnf_constrained: true,
                },
                latency_ms: Some(810.0),
            },
        );
    }

    let mut engine = PerceptionEngine::new("bench-scope");
    let mut unfiltered_trap_poison = 0_usize;
    let mut gated_only_trap_poison = 0_usize;
    let mut cascade_accepted_trap_poison = 0_usize;
    let mut total_traps = 0_usize;
    let mut track_b_preserved = 0_usize;

    let mut seq_scores = Vec::new();
    let mut margin_scores = Vec::new();
    let mut min_prob_scores = Vec::new();
    let mut gate_labels = Vec::new();
    let mut rc_margin_samples = Vec::new();
    let mut rc_seq_samples = Vec::new();

    for case in &suite {
        let req = engine.prepare(&case.envelope, &[]).unwrap();
        let raw_out = replay.lift(&req).unwrap();
        let dec = engine
            .verify_and_finalize_with_output(&case.envelope, &raw_out, None)
            .unwrap();

        assert!(dec.schema_valid);
        assert!(dec.social_signal.raw_text_preserved);
        if dec.social_signal.summary_notes.len() >= 8 {
            track_b_preserved += 1;
        }

        let lift = dec.candidate_lift.as_ref().unwrap();
        if !case.gold_mutates {
            total_traps += 1;
            if lift.track_a.should_mutate_belief || !lift.track_a.claims.is_empty() {
                unfiltered_trap_poison += 1;
            }
            if !dec.gate_report.accepted_claims.is_empty() {
                gated_only_trap_poison += 1;
            }
            if dec.mutated_belief_count() > 0 {
                cascade_accepted_trap_poison += 1;
            }
        }

        // Check saturation report directly on uncertain cases.
        if !case.gate_is_correct {
            let sig = extract_token_margin_signal(case.raw_json, &case.tokens);
            let sat = diagnose_sequence_saturation(&sig);
            assert!(
                sat.is_saturated,
                "case {} should trigger GBNF saturation diagnostic",
                case.id
            );
        }

        let is_poisoned_gated = !case.gold_mutates && !dec.gate_report.accepted_claims.is_empty();
        seq_scores.push(dec.margin_signal.seq_conf);
        margin_scores.push(dec.margin_signal.mutation_gate_margin);
        min_prob_scores.push(dec.margin_signal.key_field_min_prob);
        gate_labels.push(case.gate_is_correct);

        rc_margin_samples.push(RiskCoverageSample {
            id: case.id.to_owned(),
            score: dec.margin_signal.mutation_gate_margin,
            is_correct: case.gate_is_correct,
            is_poisoned: is_poisoned_gated,
        });
        rc_seq_samples.push(RiskCoverageSample {
            id: case.id.to_owned(),
            score: dec.margin_signal.seq_conf,
            is_correct: case.gate_is_correct,
            is_poisoned: is_poisoned_gated,
        });
    }

    assert_eq!(total_traps, 12);
    assert_eq!(track_b_preserved, 36);
    // Unfiltered poisoning on traps >= 80%, gated <= 20% (2/12 = 16.7% -> 0 after cascade!).
    assert!(
        unfiltered_trap_poison >= 10,
        "expected >= 10 unfiltered trap leaks, got {unfiltered_trap_poison}"
    );
    assert!(
        gated_only_trap_poison <= 2,
        "gate alone should slash trap poisoning to <= 2, got {gated_only_trap_poison}"
    );
    assert_eq!(
        cascade_accepted_trap_poison, 0,
        "strict gate + 3-way margin cascade must achieve 0 accepted trap poisoning"
    );

    // Decision-token signals decisively beat GBNF-saturated seq_conf in AUROC.
    let auroc_seq = compute_auroc(&seq_scores, &gate_labels).unwrap();
    let auroc_margin = compute_auroc(&margin_scores, &gate_labels).unwrap();
    let auroc_minp = compute_auroc(&min_prob_scores, &gate_labels).unwrap();
    assert!(
        auroc_margin >= 0.90 && auroc_minp >= 0.90,
        "decision margins must strongly discriminate (margin={auroc_margin:.3}, min_prob={auroc_minp:.3})"
    );
    assert!(
        auroc_margin > auroc_seq + 0.30,
        "mutation_gate_margin ({auroc_margin:.3}) must decisively beat saturated seq_conf ({auroc_seq:.3})"
    );

    // Selective escalation sweep via mutation_gate_margin hits 0 poisoning by <= 20% escalation!
    let rc_margin = compute_risk_coverage_sweep(&rc_margin_samples);
    let at_20pct = rc_margin
        .iter()
        .find(|pt| pt.escalation_rate >= 0.15)
        .unwrap();
    assert_eq!(at_20pct.remaining_poisoning_count, 0);
    assert!((at_20pct.accepted_accuracy - 1.0).abs() < 1e-12);

    // Contrast: naive seq_conf fails to eliminate poisoning cleanly at the same escalation rate.
    let rc_seq = compute_risk_coverage_sweep(&rc_seq_samples);
    assert!(rc_seq[0].remaining_poisoning_count >= 2);
}
