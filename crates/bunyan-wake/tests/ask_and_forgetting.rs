//! The 2026 upgrades end to end through [`WakeEngine`]: the Ask outcome
//! (Latif et al. 2026) and forgetting with change detection (Movellan et al.
//! 2026; Zhou et al. 2026).

use bunyan_wake::{
    AskConfig, CalibrationConfig, CategoryDistribution, ChannelKind, InMemoryWakeStore,
    RuntimeState, ScopeId, Signal, SignalClassifier, SourceKey, Tier1Estimate, Timestamp,
    WakeConfig, WakeDecision, WakeEngine, WakeStore,
};

/// A Tier 1 classifier returning one fixed estimate.
#[derive(Debug, Clone)]
struct Fixed {
    action_p: f64,
    action_required: f64,
}

impl SignalClassifier for Fixed {
    fn classify(&self, _signal: &Signal) -> Option<Tier1Estimate> {
        let rest = (1.0 - self.action_required).max(0.0);
        Some(Tier1Estimate {
            choice: CategoryDistribution {
                noise: rest / 2.0,
                fyi: rest / 2.0,
                coordination: 0.0,
                action_required: self.action_required,
                critical: 0.0,
            },
            urgency_score: 0.8,
            action_needed_prob: self.action_p,
            rationale: "fixed".to_owned(),
        })
    }
}

fn email(id: &str, at: Timestamp) -> Signal {
    Signal::new(
        "ask",
        id,
        "agent:main",
        "mail:client",
        ChannelKind::Email,
        at,
        "Can you send the signed quote by 17:00?",
    )
}

fn engine_with(ask: AskConfig, classifier: Fixed) -> WakeEngine<InMemoryWakeStore, Fixed> {
    let config = WakeConfig {
        ask,
        calibration: CalibrationConfig::adaptive(),
        ..WakeConfig::default()
    };
    WakeEngine::with_config(InMemoryWakeStore::new(), classifier, config)
}

#[test]
fn ask_is_off_by_default_and_classic_outcomes_hold() {
    let t = Timestamp::from_ymd_hms(2026, 12, 7, 10, 0, 0);
    let mut engine = engine_with(
        AskConfig::default(),
        Fixed {
            action_p: 0.4,
            action_required: 0.9,
        },
    );
    let r = engine
        .ingest_signal(email("e1", t), &RuntimeState::default())
        .expect("ingest");
    assert!(!matches!(r.decision, WakeDecision::Ask { .. }));
    assert!((r.addressed_p - 0.9).abs() < 1e-9);
}

#[test]
fn uncertain_but_addressed_signal_asks_and_the_answer_calibrates() {
    let t = Timestamp::from_ymd_hms(2026, 12, 7, 10, 0, 0);
    let mut engine = engine_with(
        AskConfig::enabled(),
        Fixed {
            action_p: 0.4,
            action_required: 0.9,
        },
    );
    let r = engine
        .ingest_signal(email("e1", t), &RuntimeState::default())
        .expect("ingest");
    let WakeDecision::Ask {
        action_p,
        addressed_p,
        act_threshold,
        ask_threshold,
        ..
    } = r.decision
    else {
        panic!("expected Ask, got {:?}", r.decision);
    };
    assert!(r.lease.is_none());
    assert!(action_p <= act_threshold);
    assert!(addressed_p > ask_threshold);
    assert!((act_threshold - 5.0 / 6.0).abs() < 1e-12);

    let scope = ScopeId::new("ask");
    let source = SourceKey::new("mail:client");
    let before = engine
        .source_stats(&scope, &source)
        .expect("stats")
        .expect("seeded")
        .posterior_p();
    let after = engine
        .commit_ask_answer(&scope, &source, true, t.plus_minutes(2))
        .expect("answer")
        .posterior_p();
    assert!(after > before);
}

#[test]
fn confident_signal_acts_without_asking() {
    let t = Timestamp::from_ymd_hms(2026, 12, 7, 10, 0, 0);
    let mut engine = engine_with(
        AskConfig::enabled(),
        Fixed {
            action_p: 0.95,
            action_required: 0.9,
        },
    );
    let r = engine
        .ingest_signal(email("e1", t), &RuntimeState::default())
        .expect("ingest");
    assert!(
        matches!(r.decision, WakeDecision::WakeNow { .. }),
        "got {:?}",
        r.decision
    );
}

#[test]
fn unaddressed_low_confidence_signal_stays_silent_and_quiet_hours_never_ask() {
    let t = Timestamp::from_ymd_hms(2026, 12, 7, 10, 0, 0);
    let mut engine = engine_with(
        AskConfig::enabled(),
        Fixed {
            action_p: 0.3,
            action_required: 0.05,
        },
    );
    let r = engine
        .ingest_signal(email("e1", t), &RuntimeState::default())
        .expect("ingest");
    assert!(!matches!(r.decision, WakeDecision::Ask { .. }));

    let mut night = engine_with(
        AskConfig::enabled(),
        Fixed {
            action_p: 0.4,
            action_required: 0.9,
        },
    );
    let r = night
        .ingest_signal(
            email("e2", t),
            &RuntimeState::default().with_quiet_hours(true, Some(3_600)),
        )
        .expect("ingest");
    assert!(
        matches!(r.decision, WakeDecision::DeferUntil { .. }),
        "got {:?}",
        r.decision
    );
}

#[test]
fn a_noisy_source_that_changes_is_relearned_quickly() {
    let t = Timestamp::from_ymd_hms(2026, 12, 7, 0, 0, 0);
    let mut engine = engine_with(
        AskConfig::default(),
        Fixed {
            action_p: 0.5,
            action_required: 0.5,
        },
    );
    let scope = ScopeId::new("ask");
    let source = SourceKey::new("mail:client");
    engine
        .ingest_signal(email("seed", t), &RuntimeState::default())
        .expect("seed");
    for i in 0..30 {
        engine
            .commit_ask_answer(&scope, &source, false, t.plus_minutes(i))
            .expect("no");
    }
    let low = engine
        .source_stats(&scope, &source)
        .expect("stats")
        .expect("kept");
    assert_eq!(low.drift.change_points, 0);
    for i in 30..34 {
        engine
            .commit_ask_answer(&scope, &source, true, t.plus_minutes(i))
            .expect("yes");
    }
    let changed = engine
        .source_stats(&scope, &source)
        .expect("stats")
        .expect("kept");
    assert_eq!(changed.drift.change_points, 1);
    let cfg = CalibrationConfig::adaptive();
    let forgetting = cfg.forgetting.as_ref().expect("adaptive");
    let relearned = changed.posterior_p_at(forgetting, t.plus_minutes(34));
    assert!(relearned > 0.4, "relearned {relearned}, stats {changed:?}");
    assert!(relearned > 2.5 * changed.posterior_p());
    // Classic counts would still say the source almost never acts.
    assert!(changed.posterior_p() < 0.25);

    // The snapshot keeps it.
    let snapshot = engine.store().snapshot();
    let restored = InMemoryWakeStore::restore(snapshot);
    let back = restored
        .get_source_stats(&scope, &source)
        .expect("get")
        .expect("kept");
    assert_eq!(back, changed);
}
