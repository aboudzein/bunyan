//! End-to-end software-release lifecycle walkthrough for `bunyan-revision`.
//!
//! Run with:
//! ```bash
//! cargo run -p bunyan-revision --example walkthrough
//! ```
//!
//! What this walkthrough demonstrates:
//! 1. **Initial belief & Doyle TMS dependencies:** `latest_release = v0.9.0`
//!    justifies `PendingUpload(v0.9.0)`, which transitively justifies
//!    `ReleaseAnnouncement(v0.9.0)`.
//! 2. **Noisy-OR corroboration:** A second independent `Observed` build check
//!    reinforces `v0.9.0` confidence from `0.70` to `0.88` without losing history.
//! 3. **Non-prioritized entrenchment guard:** An `Inferred` rumor claiming
//!    `v0.9.1-rc1` is rejected cleanly (`RejectedByEntrenchment`).
//! 4. **Bi-temporal supersession & Outbox cascade:** Shipping `v0.10.0` closes
//!    `v0.9.0`'s valid window at Wednesday and emits deterministic Outbox
//!    `InvalidationEvent`s marking both downstream dependents stale.
//! 5. **Contradiction handling & adjudication:** Two concurrent `Observed` reports
//!    clash (`Contested`) until an `Authoritative` signed release tag resolves
//!    the conflict and cascades `ConflictLost` invalidation.
//! 6. **Bi-temporal replay:** Comparing *"what the system believed on Tuesday"*
//!    against *"what actually held on Tuesday given Friday's knowledge"*.

use bunyan_revision::{
    Authority, Claim, ClaimId, Dependency, InMemoryRevisionStore, RevisionEngine, RevisionOutcome,
    ScopeId, SlotKey, SourceRef, parse_timestamp,
};

struct Timeline {
    mon: bunyan_revision::Timestamp,
    tue: bunyan_revision::Timestamp,
    wed: bunyan_revision::Timestamp,
    thu: bunyan_revision::Timestamp,
    fri: bunyan_revision::Timestamp,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let scope = ScopeId::new("release-ops");
    let release_slot = SlotKey::functional(scope.clone(), "repo:bunyan", "latest_release");
    let mirror_slot = SlotKey::functional(scope.clone(), "mirror:eu", "published_tag");
    let ts = Timeline {
        mon: parse_timestamp("2026-12-01T09:00:00Z")?,
        tue: parse_timestamp("2026-12-02T12:00:00Z")?,
        wed: parse_timestamp("2026-12-03T15:00:00Z")?,
        thu: parse_timestamp("2026-12-04T10:00:00Z")?,
        fri: parse_timestamp("2026-12-05T16:00:00Z")?,
    };

    let mut engine = RevisionEngine::with_defaults(InMemoryRevisionStore::new());

    println!("========================================================================");
    println!("  bunyan-revision :: Software Release Belief Revision Walkthrough");
    println!("========================================================================\n");

    run_release_lifecycle(&mut engine, &scope, &release_slot, &ts)?;
    run_mirror_conflict(&mut engine, &scope, &mirror_slot, &ts)?;
    print_bitemporal_replay(&engine, &scope, &ts)?;

    Ok(())
}

fn run_release_lifecycle(
    engine: &mut RevisionEngine<InMemoryRevisionStore>,
    scope: &ScopeId,
    release_slot: &SlotKey,
    ts: &Timeline,
) -> Result<(), Box<dyn std::error::Error>> {
    let r1 = engine.assert_claim(
        Claim::new(
            "c-v09",
            release_slot.clone(),
            "v0.9.0",
            ts.mon,
            ts.mon,
            Authority::Observed,
        )
        .with_confidence(0.70)
        .with_source(SourceRef::new("ci://tag-check/v0.9.0")),
    )?;
    println!(
        "[Mon 09:00] Assert c-v09 (v0.9.0, Observed, conf=0.70) -> {:?}",
        r1.outcome
    );

    engine.register_dependency(Dependency::new(
        scope.clone(),
        "PendingUpload(v0.9.0)",
        "artifact",
        "Upload v0.9.0 tarball to release bucket",
        vec![ClaimId::new("c-v09")],
        ts.mon.plus_hours(1),
    ))?;
    engine.register_dependency(
        Dependency::new(
            scope.clone(),
            "ReleaseAnnouncement(v0.9.0)",
            "doc",
            "Publish v0.9.0 release announcement",
            vec![],
            ts.mon.plus_hours(1),
        )
        .with_upstream_dependents(["PendingUpload(v0.9.0)"]),
    )?;
    println!(
        "[Mon 10:00] Registered TMS chain: c-v09 -> PendingUpload(v0.9.0) -> ReleaseAnnouncement(v0.9.0)"
    );

    let r2 = engine.assert_claim(
        Claim::new(
            "c-v09-check2",
            release_slot.clone(),
            "v0.9.0",
            ts.mon.plus_hours(3),
            ts.tue.plus_secs(-3600),
            Authority::Observed,
        )
        .with_confidence(0.60)
        .with_source(SourceRef::new("ci://checksum-verify/v0.9.0")),
    )?;
    println!(
        "[Tue 11:00] Corroborate v0.9.0 (conf=0.60) -> {:?}",
        r2.outcome
    );

    let r3 = engine.assert_claim(
        Claim::new(
            "c-rumor",
            release_slot.clone(),
            "v0.9.1-rc1",
            ts.tue,
            ts.tue,
            Authority::Inferred,
        )
        .with_confidence(0.95),
    )?;
    println!(
        "[Tue 12:00] Weak rumor c-rumor (Inferred, conf=0.95) -> {:?}",
        r3.outcome
    );

    let r4 = engine.assert_claim(
        Claim::new(
            "c-v10",
            release_slot.clone(),
            "v0.10.0",
            ts.wed,
            ts.wed,
            Authority::Observed,
        )
        .with_confidence(0.92)
        .with_source(SourceRef::new("ci://tag-check/v0.10.0")),
    )?;
    println!("\n[Wed 15:00] Ship v0.10.0 -> {:?}", r4.outcome);
    println!(
        "  Emitted Outbox InvalidationEvents ({}):",
        r4.invalidation_events.len()
    );
    for ev in &r4.invalidation_events {
        println!(
            "    - [depth={}] {} invalidated (claim={}, reason={}, superseded_by={:?}, via={:?})",
            ev.propagation_depth,
            ev.dependent_id,
            ev.invalidated_claim_id,
            ev.reason,
            ev.superseded_by.as_ref().map(ClaimId::as_str),
            ev.via_dependent
        );
    }
    Ok(())
}

fn run_mirror_conflict(
    engine: &mut RevisionEngine<InMemoryRevisionStore>,
    scope: &ScopeId,
    mirror_slot: &SlotKey,
    ts: &Timeline,
) -> Result<(), Box<dyn std::error::Error>> {
    engine.assert_claim(Claim::new(
        "m-v10",
        mirror_slot.clone(),
        "v0.10.0",
        ts.thu,
        ts.thu,
        Authority::Observed,
    ))?;
    let r5 = engine.assert_claim(Claim::new(
        "m-rc2",
        mirror_slot.clone(),
        "v0.10.0-rc2",
        ts.thu,
        ts.thu.plus_secs(15),
        Authority::Observed,
    ))?;
    println!(
        "\n[Thu 10:00] Concurrent mirror mismatch -> {:?}",
        r5.outcome
    );

    engine.register_dependency(Dependency::new(
        scope.clone(),
        "MirrorCacheWarm(eu-v10-rc2)",
        "cache",
        "CDN edge preload for v0.10.0-rc2",
        vec![ClaimId::new("m-rc2")],
        ts.thu.plus_secs(20),
    ))?;

    let r6 = engine.assert_claim(
        Claim::new(
            "m-signed",
            mirror_slot.clone(),
            "v0.10.0",
            ts.thu,
            ts.fri,
            Authority::Authoritative,
        )
        .with_confidence(0.99)
        .with_source(SourceRef::new("gpg://release-signing/v0.10.0")),
    )?;
    if let RevisionOutcome::Superseded {
        ref resolved_conflict_ids,
        ..
    } = r6.outcome
    {
        println!(
            "[Fri 16:00] Authoritative claim m-signed superseded rivals & auto-resolved conflicts: {resolved_conflict_ids:?}"
        );
    }
    Ok(())
}

fn print_bitemporal_replay(
    engine: &RevisionEngine<InMemoryRevisionStore>,
    scope: &ScopeId,
    ts: &Timeline,
) -> Result<(), Box<dyn std::error::Error>> {
    println!("\nBi-Temporal Replay Summary:");
    println!("  1) What system believed on Tue 12:00 about Tue 12:00 (as_of_bitemporal):");
    for c in engine.as_of_bitemporal(scope, ts.tue, ts.tue)? {
        println!(
            "     - {}.{} = {} (conf={:.2}, auth={})",
            c.slot.entity, c.slot.attribute, c.value, c.confidence, c.authority
        );
    }

    println!("  2) What held on Tue 12:00 given Friday knowledge (as_of_valid_time):");
    for c in engine.as_of_valid_time(scope, ts.tue)? {
        println!(
            "     - {}.{} = {} (valid=[{}, {}))",
            c.slot.entity,
            c.slot.attribute,
            c.value,
            c.valid_from,
            c.valid_until
                .map_or_else(|| "inf".to_owned(), |t| t.to_string())
        );
    }

    println!("  3) Current active beliefs on Fri 16:00 (active_beliefs):");
    for c in engine.active_beliefs(scope, ts.fri)? {
        println!(
            "     - {}.{} = {} (conf={:.2}, auth={})",
            c.slot.entity, c.slot.attribute, c.value, c.confidence, c.authority
        );
    }

    println!("\n  4) Current stale dependents awaiting repair:");
    for stale in engine.stale_dependents(scope)? {
        println!(
            "     - {} ({}): {} stale premise(s)",
            stale.dependent_id,
            stale.kind,
            stale.reasons.len()
        );
    }
    Ok(())
}
