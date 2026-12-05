# ADR-0001: Architecture of `bunyan-wake`

- **Status:** Accepted
- **Date:** 2026-12-05
- **Context:** Designing the fourth pillar of the `bunyan` workspace (`crates/bunyan-wake`).

---

## Decisions

### 1. Cohesive `wake` Pillar: Salience Cascade, VoC, Coalescing, Calibration, and Leases Together
Always-on agent orchestrators routinely fail along the seams between four separate subsystems:

1. **Pre-filtering** (dropping unchanged polls and bulk headers in `< 1 ms` before spending tokens).
2. **Cost-benefit gating** (weighing exponential delay loss against live room bloat, congestion, and sleep windows).
3. **Burst coalescing** (preventing four consecutive chat fragments from firing four redundant reasoning turns).
4. **Closed-loop recovery** (feeding `NO_REPLY` and `MissedUrgency` outcomes back into thresholds while surviving worker crashes without losing wakes).

Separating these into fragmented crates splits the feedback loop between lease outcomes (`AckNoReply` / `AckMissedUrgency`), Beta-Bernoulli priors, and `PendingBucket` thresholds. Keeping them in one pure zero-I/O `bunyan-wake` core makes every transition single-step, deterministic, and mathematically auditable.

### 2. One Folder per Pillar + Cargo Feature Gates (`default` / `sqlite` / `mcp`)
Following the standing `bunyan` layout (matching `bunyan-mnemonic` and `bunyan-revision`), all code stays inside `crates/bunyan-wake/`:

- **`default = []`:** Pure zero-I/O domain core (`serde` + `thiserror` only). Zero SQLite, zero async runtime, zero HTTP clients.
- **`sqlite = ["dep:rusqlite", "dep:serde_json"]`:** Adds [`SqliteWakeStore`](../src/sqlite.rs) using bundled SQLite, WAL journaling, foreign keys, `schema_migrations`, and strict `(scope, ...)` multi-tenant keys.
- **`mcp = ["sqlite"]`:** Adds [`bunyan-wake-mcp`](../src/bin/bunyan-wake-mcp.rs) exposing six stdio JSON-RPC 2.0 tools alongside [`plugin/SKILL.md`](../plugin/SKILL.md) for Claude Code and Codex.

### 3. Hexagonal `SignalClassifier` Port Designed Around Typed System-1 Decisions
Rather than coupling the core to an HTTP client or specific LLM SDK, Tier 1 is a single synchronous trait [`SignalClassifier`](../src/cascade.rs) returning a structured [`Tier1Estimate`](../src/cascade.rs):

- `choice: CategoryDistribution` (`Choice` probability vector across `Noise..Critical`),
- `urgency_score: f64` (`Score` in `[0, 1]`, mapped smoothly onto exponential decay `tau`),
- `action_needed_prob: f64` (`Noul` probability in `[0, 1]`).

This matches constrained typed classifier pipelines and tiny local models cleanly while shipping `NoopClassifier` and `DeterministicStubClassifier` zero-I/O out of the box.

### 4. Explicit Leases with Deterministic `IdempotencyKey` Over Fire-and-Forget Callbacks
`WakeEngine::ingest_signal` never spawns background callbacks or holds in-process locks across turns. Instead it returns an [`IngestReceipt`](../src/engine.rs) and (when triggered) a `Pending` [`WakeLease`](../src/lease.rs). Workers explicitly `claim_lease` (enforcing mutual exclusion and TTL fencing against stale workers), `commit_outcome`, and run `reclaim_expired` after crashes—preserving the exact `IdempotencyKey` derived from `(scope, target, sorted signal_ids)`.

---

## Accepted Trade-Offs
- **Synchronous `WakeStore` & `SignalClassifier` traits:** Eliminating `async` from the core removes `tokio`/`async-trait` complexity and keeps every function directly readable. Async runtimes can invoke Tier 1 before constructing/injecting a synchronous wrapper or run `WakeEngine` on a dedicated blocking task.
- **Explicit `RuntimeState` telemetry:** The engine does not inspect token counters, wall clocks, or sleep schedules behind the caller's back; passing `RuntimeState` explicitly preserves determinism and reproducibility in tests and simulations.
- **Per-`(scope, source)` calibration independence:** Modeling each `SourceKey` with its own independent Beta-Bernoulli posterior keeps math trivial and explainable, at the cost that two brand-new aliases for the same noisy sender do not share priors automatically unless mapped to one `SourceKey`.
