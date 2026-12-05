//! 30-day active-recall simulation across four linked distributed-systems concepts.
//!
//! Run with:
//! ```bash
//! cargo run -p bunyan-mnemonic --example walkthrough
//! ```
//!
//! What to watch in the output:
//! 1. **Prerequisite-aware scheduling:** `Dual-Write Problem` and `At-Least-Once
//!    Delivery` enter the queue ahead of `Transactional Outbox` and `Idempotent
//!    Consumer`, which depend on them via `LinkKind::Requires`.
//! 2. **Retrievability decay & desirable difficulty:** Each review prints the
//!    concept's predicted recall probability `R` right before recall, the new
//!    stability `S'`, difficulty `D'`, and the next due date.
//! 3. **Mid-month lapse & recovery:** On Day 16, `Idempotent Consumer` suffers a
//!    lapse (`Rating::Again`), dropping its stability cleanly rather than wiping
//!    prior consolidation to zero, then recovers on subsequent recall.
//! 4. **30-day ASCII retention chart:** Summarizes every concept's recall curve
//!    across the full month.

use bunyan_mnemonic::fsrs;
use bunyan_mnemonic::prompt::PromptStyle;
use bunyan_mnemonic::{
    Concept, ConceptId, ConceptLink, DeterministicPromptEngine, InMemoryStore, LinkKind,
    MnemonicEngine, QueuePolicy, Rating, ScopeId, SourceRef, Timestamp,
};

struct ConceptSeed {
    id: &'static str,
    title: &'static str,
    intuition: &'static str,
    formal_anchor: &'static str,
    where_it_breaks: &'static str,
}

struct PlannedReview {
    day: u32,
    concept_id: &'static str,
    rating: Rating,
    note: &'static str,
}

struct DailySnapshot {
    day: u32,
    concept_id: &'static str,
    retrievability: f64,
}

const CONCEPT_IDS: [&str; 4] = [
    "dual-write",
    "at-least-once",
    "outbox",
    "idempotent-consumer",
];

const SESSION_PLAN: &[PlannedReview] = &[
    PlannedReview {
        day: 0,
        concept_id: "dual-write",
        rating: Rating::Good,
        note: "Explained partial crash between DB commit and broker publish.",
    },
    PlannedReview {
        day: 0,
        concept_id: "at-least-once",
        rating: Rating::Easy,
        note: "Immediate grasp of ack-timeout retries producing duplicates.",
    },
    PlannedReview {
        day: 1,
        concept_id: "outbox",
        rating: Rating::Good,
        note: "Connected single ACID commit to async relay.",
    },
    PlannedReview {
        day: 1,
        concept_id: "idempotent-consumer",
        rating: Rating::Hard,
        note: "Remembered deduplication table, hesitated on transactional inbox boundary.",
    },
    PlannedReview {
        day: 3,
        concept_id: "dual-write",
        rating: Rating::Good,
        note: "Recalled near 90% boundary -> crisp stability jump.",
    },
    PlannedReview {
        day: 4,
        concept_id: "idempotent-consumer",
        rating: Rating::Good,
        note: "Clearly explained Insert(SeenMessages) inside consumer ACID txn.",
    },
    PlannedReview {
        day: 6,
        concept_id: "outbox",
        rating: Rating::Easy,
        note: "Derived relay duplicate trade-off effortlessly.",
    },
    PlannedReview {
        day: 12,
        concept_id: "dual-write",
        rating: Rating::Good,
        note: "Explained distributed lock fallacy vs. atomic commit boundary.",
    },
    PlannedReview {
        day: 16,
        concept_id: "at-least-once",
        rating: Rating::Good,
        note: "Clean contrast against at-most-once and exactly-once illusions.",
    },
    PlannedReview {
        day: 16,
        concept_id: "idempotent-consumer",
        rating: Rating::Again,
        note: "LAPSE: forgot what breaks when producer regenerates message IDs on retry.",
    },
    PlannedReview {
        day: 17,
        concept_id: "idempotent-consumer",
        rating: Rating::Good,
        note: "Relearned unstable-message-ID failure mode cleanly.",
    },
    PlannedReview {
        day: 23,
        concept_id: "idempotent-consumer",
        rating: Rating::Good,
        note: "Recovered post-lapse stability after 6 days.",
    },
    PlannedReview {
        day: 26,
        concept_id: "outbox",
        rating: Rating::Good,
        note: "Held sharp retention across a 20-day gap.",
    },
    PlannedReview {
        day: 29,
        concept_id: "dual-write",
        rating: Rating::Easy,
        note: "Effortless long-term recall after 17-day gap.",
    },
];

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let scope = ScopeId::new("distributed-systems");
    let day0 = Timestamp::from_ymd(2026, 12, 1);
    let mut engine = MnemonicEngine::with_defaults(InMemoryStore::new());

    seed_curriculum(&mut engine, &scope, day0)?;
    print_initial_queue(&engine, &scope, day0)?;

    let snapshots = run_simulation(&mut engine, &scope, day0)?;
    print_sparkline(&engine, &scope, day0, &snapshots)?;

    Ok(())
}

fn seed_curriculum(
    engine: &mut MnemonicEngine<InMemoryStore>,
    scope: &ScopeId,
    day0: Timestamp,
) -> Result<(), Box<dyn std::error::Error>> {
    let seeds = [
        ConceptSeed {
            id: "dual-write",
            title: "Dual-Write Problem",
            intuition: "Updating two independent stores sequentially without distributed transactions creates partial failure windows.",
            formal_anchor: "Write(DB) and Publish(Broker) lack an atomic commit boundary.",
            where_it_breaks: "A crash or timeout between the two writes leaves database state and published events permanently diverged.",
        },
        ConceptSeed {
            id: "at-least-once",
            title: "At-Least-Once Delivery",
            intuition: "Retrying unacknowledged deliveries prevents message loss at the cost of duplicate deliveries after network timeouts.",
            formal_anchor: "P(deliveries >= 1) -> 1 under retries, P(deliveries > 1) > 0.",
            where_it_breaks: "Non-idempotent side effects double-charge or corrupt state when a duplicate message arrives.",
        },
        ConceptSeed {
            id: "outbox",
            title: "Transactional Outbox",
            intuition: "Persist the state mutation and outgoing event row inside one local ACID database transaction, then relay asynchronously.",
            formal_anchor: "Commit(State + OutboxRow) is atomic; Relay publishes >= 1 time.",
            where_it_breaks: "Outbox solves atomicity on the producer side, but still requires an idempotent consumer downstream because relay crashes trigger retries.",
        },
        ConceptSeed {
            id: "idempotent-consumer",
            title: "Idempotent Consumer",
            intuition: "Record each processed message key inside the consumer's local transaction so replaying duplicates becomes a safe no-op.",
            formal_anchor: "Apply(m) occurs iff Insert(SeenMessages, m.id) succeeds in the same ACID txn.",
            where_it_breaks: "Breaks when message IDs are unstable across producer retries or external side effects execute outside the transaction.",
        },
    ];

    for seed in seeds {
        let concept = Concept::new(seed.id, scope.clone(), seed.title, seed.intuition, day0)
            .with_formal_anchor(seed.formal_anchor)
            .with_where_it_breaks(seed.where_it_breaks)
            .with_topics(["distributed-systems", "reliability"])
            .with_source(
                SourceRef::new(format!("notes://reliability/{}", seed.id))
                    .with_excerpt(seed.formal_anchor),
            );
        engine.capture_concept(concept)?;
    }

    let links = [
        (
            "outbox",
            "dual-write",
            LinkKind::Solves,
            "Replaces cross-system dual writes with one local ACID commit + async relay.",
        ),
        (
            "outbox",
            "dual-write",
            LinkKind::Requires,
            "Understanding why outbox exists requires understanding the dual-write failure window.",
        ),
        (
            "outbox",
            "at-least-once",
            LinkKind::Requires,
            "The async relay guarantees at-least-once publication, not exactly-once.",
        ),
        (
            "idempotent-consumer",
            "at-least-once",
            LinkKind::Requires,
            "Idempotency is only necessary because retries create duplicates.",
        ),
        (
            "idempotent-consumer",
            "outbox",
            LinkKind::Extends,
            "Completes end-to-end reliable messaging when paired with a transactional outbox.",
        ),
        (
            "idempotent-consumer",
            "dual-write",
            LinkKind::ContrastsWith,
            "Outbox fixes producer atomicity; idempotent consumer fixes consumer duplicate handling.",
        ),
    ];

    for (from, to, kind, rationale) in links {
        engine.link_concepts(
            ConceptLink::new(scope.clone(), from, to, kind, day0).with_rationale(rationale),
        )?;
    }
    Ok(())
}

fn print_initial_queue(
    engine: &MnemonicEngine<InMemoryStore>,
    scope: &ScopeId,
    day0: Timestamp,
) -> Result<(), Box<dyn std::error::Error>> {
    println!("========================================================================");
    println!("  bunyan-mnemonic :: 30-Day Active-Recall & FSRS-5 Walkthrough");
    println!("========================================================================\n");

    let initial_queue = engine.due_queue(scope, day0, &QueuePolicy::default())?;
    println!("Day 00 initial queue order (foundations rank before dependents):");
    for (idx, item) in initial_queue.iter().enumerate() {
        println!(
            "  {}. {:<22} [health={}, prereqs_ready={}, unready={}]",
            idx + 1,
            item.title,
            item.health,
            item.prerequisites_ready,
            item.unready_prerequisites.len()
        );
    }
    Ok(())
}

fn run_simulation(
    engine: &mut MnemonicEngine<InMemoryStore>,
    scope: &ScopeId,
    day0: Timestamp,
) -> Result<Vec<DailySnapshot>, Box<dyn std::error::Error>> {
    let evaluator = DeterministicPromptEngine;
    println!("\nReview Timeline:");
    println!(
        "{:<5} {:<21} {:<6} {:>7} {:>8} {:>8} {:>9}",
        "Day", "Concept", "Rate", "R_prev", "S_after", "D_after", "NextDue"
    );
    println!("{}", "-".repeat(72));

    let mut prompt_showcase_done = false;
    let mut history_snapshots = Vec::new();
    let mut plan_idx = 0usize;

    for day in 0..=30_u32 {
        let now = day0.plus_days(f64::from(day));
        while plan_idx < SESSION_PLAN.len() && SESSION_PLAN[plan_idx].day == day {
            let step = &SESSION_PLAN[plan_idx];
            let concept_id = ConceptId::new(step.concept_id);

            let prompt = engine.prompt_for_concept(
                scope,
                &concept_id,
                &evaluator,
                Some(PromptStyle::WhereItBreaks),
            )?;
            let outcome = engine.record_review(
                scope,
                &concept_id,
                step.rating,
                now,
                Some(prompt.question.clone()),
                Some(step.note.to_owned()),
            )?;

            if !prompt_showcase_done && step.concept_id == "outbox" {
                prompt_showcase_done = true;
                println!(
                    "  [Sample Elaborative Prompt ({}) for '{}': {}]",
                    prompt.style, step.concept_id, prompt.question
                );
            }

            let due_day = f64::from(day) + outcome.next_interval_days;
            println!(
                "D{day:<4} {:<21} {:<6} {:>6.1}% {:>7.2}d {:>8.2} {:>7.1}d",
                step.concept_id,
                step.rating.to_string(),
                outcome.retrievability_before * 100.0,
                outcome.state.stability,
                outcome.state.difficulty,
                due_day
            );
            plan_idx += 1;
        }

        for cid in CONCEPT_IDS {
            let snap = engine.concept_snapshot(
                scope,
                &ConceptId::new(cid),
                now,
                &QueuePolicy::default(),
            )?;
            history_snapshots.push(DailySnapshot {
                day,
                concept_id: cid,
                retrievability: snap.retrievability.unwrap_or(0.0),
            });
        }
    }

    Ok(history_snapshots)
}

fn print_sparkline(
    engine: &MnemonicEngine<InMemoryStore>,
    scope: &ScopeId,
    day0: Timestamp,
    snapshots: &[DailySnapshot],
) -> Result<(), Box<dyn std::error::Error>> {
    println!(
        "\n30-Day Retrievability Decay & Recall Sparkline (every 2 days, R >= 90% = '#', 75-90% = '+', <75% = '.'):"
    );
    for cid in CONCEPT_IDS {
        print!("  {cid:<21} ");
        for day in (0..=30_u32).step_by(2) {
            let r = snapshots
                .iter()
                .find(|s| s.day == day && s.concept_id == cid)
                .map_or(0.0, |s| s.retrievability);
            let glyph = if r == 0.0 {
                '_'
            } else if r >= 0.90 {
                '#'
            } else if r >= 0.75 {
                '+'
            } else {
                '.'
            };
            print!("{glyph}");
        }
        let end_snap = engine.concept_snapshot(
            scope,
            &ConceptId::new(cid),
            day0.plus_days(30.0),
            &QueuePolicy::default(),
        )?;
        let mem = end_snap.state.memory.expect("concept was reviewed");
        let next_int = fsrs::next_interval(mem.stability, 0.90);
        println!(
            "  | Day 30: R={:>5.1}%, S={:>6.2}d, D={:.2}, health={}, next_int={:.1}d",
            end_snap.retrievability.unwrap_or(0.0) * 100.0,
            mem.stability,
            mem.difficulty,
            end_snap.health,
            next_int
        );
    }
    Ok(())
}
