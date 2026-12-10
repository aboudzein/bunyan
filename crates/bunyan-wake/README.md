# `bunyan-wake`

**Zero-I/O 3-tier salience cascade, Value of Computation (`VoC`) gating, leaky integrate-and-fire burst coalescing, online `NO_REPLY` calibration, and durable wake leases** — written like a clear systems textbook in pure Rust, with Cargo feature-gated SQLite storage (`sqlite`) and an MCP stdio server (`mcp`).

Companion visual explainer & mathematical walkthrough: **[aboudzein.github.io/bunyan/wake/](https://aboudzein.github.io/bunyan/wake/)**

---

## Reading Map (Start Here)

Read the crate in exact numerical order from primitives up to the orchestration façade:

| Step | File | What it teaches |
| --- | --- | --- |
| 1 | [`src/signal.rs`](src/signal.rs) | Multi-tenant `ScopeId`, `TargetId`, `SourceKey`, `ChannelKind`, `CategoryDistribution`, `KnownContext`, `Signal`, and dependency-free UTC `Timestamp` |
| 2 | [`src/cascade.rs`](src/cascade.rs) | Deterministic **Tier 0** metadata rules (`< 1 ms`), deadline boost, urgency-to-decay mapping, and hexagonal **Tier 1** `SignalClassifier` port (`NoopClassifier`, `DeterministicStubClassifier`) |
| 3 | [`src/voc.rs`](src/voc.rs) | **Russell & Wefald** Value of Computation math: `delay_loss`, `wake_cost` (tokens + quadratic congestion + quiet hours - warm cache), `net_value`, and `WakeDecision` |
| 4 | [`src/bucket.rs`](src/bucket.rs) | **Lapicque / Tabuada** Leaky Integrate-and-Fire `PendingBucket` burst coalescing and quiet-hours deferral |
| 5 | [`src/calibrate.rs`](src/calibrate.rs) | Online **Beta-Bernoulli** `NO_REPLY` calibration, asymmetric `lambda_FN >> lambda_FP` threshold offset, and minimum-stakes safety floor |
| 6 | [`src/lease.rs`](src/lease.rs) | Durable at-least-once `WakeLease`, deterministic order-independent `IdempotencyKey`, and closed-loop `WakeOutcome` |
| 7 | [`src/store.rs`](src/store.rs) & [`src/engine.rs`](src/engine.rs) | Hexagonal `WakeStore` port, `InMemoryWakeStore`, and end-to-end `WakeEngine` façade |
| 8 | [`docs/CONCEPTS.md`](docs/CONCEPTS.md) | Formal grounding (Menon & Uddin 2010, Tabuada 2007, Russell & Wefald 1989/1991, Horvitz 1987/1989) & failure modes |
| 9 | [`docs/ADR-0001-wake-architecture.md`](docs/ADR-0001-wake-architecture.md) | Why zero-I/O core, one-folder-per-pillar Cargo features, typed System-1 classifier port, and explicit leases |
| 10 | [`examples/walkthrough.rs`](examples/walkthrough.rs) | Runnable 24-hour multi-channel simulation from 02:30 AM quiet hours through burst coalescing, Tier 1 billing escalation, calibration, and crash recovery |

### 2026 upgrades (opt-in)

Three additions from the 2026 literature. All are off by default, so existing callers keep the four classic outcomes and counts that never forget:

| File | What it adds | Switch |
| --- | --- | --- |
| [`src/ask.rs`](src/ask.rs) | A fifth outcome, `WakeDecision::Ask`: one question to a person instead of a guess. Latif et al. 2026 (arXiv:2611.23847) closed form: act iff `p > 1 − κ/(G+C)`, ask iff `α > κ/(G+M)`, ties toward silence. `p` is the calibrated source rate, `α` the classifier's `ActionRequired + Critical` mass. Never under the safety floor, never in quiet hours. Answers come back through `WakeEngine::commit_ask_answer`. | `WakeConfig { ask: AskConfig::enabled(), .. }` |
| [`src/calibrate.rs`](src/calibrate.rs) | **Forgetting**: each update discounts the Beta evidence and the threshold offset by `2^(−Δt/h)` (BRAG half-life step, Movellan et al. 2026), and reads use the same discount (`effective_parameters_at`). **Source-change detection**: a two-sided Bernoulli LR-CUSUM (Page 1954, after Zhou et al. 2026) against `p0 ± shift`; on an alarm the old evidence is cut to 10% and the offset cleared. | `CalibrationConfig::adaptive()` |
| [`src/fit.rs`](src/fit.rs) | **Fitting the cost constants** from shadow-mode samples (benefit, measured cost, quiet hours, acted vs `NO_REPLY`). An exact `O(n log n)` sweep minimises `λ_FP·wasted + λ_FN·missed` for `base_cost`, then `quiet_hours_penalty`. The report sets the fit against waking on everything and against an equal-budget random gate (Diei 2026). | `fit_cost_constants` |

`InMemoryWakeStore::snapshot` / `restore` / `prune` let a long-running host persist the engine without the SQLite adapter. The SQLite store keeps the forgetting state in schema v2 (`drift_json`).

Feature-gated adapters (all inside this single crate):

| Feature | Modules / Binaries | Dependencies Added |
| --- | --- | --- |
| `default = []` | Pure domain core + `InMemoryWakeStore` | `serde`, `thiserror` only (zero DB, zero network) |
| `sqlite` | `src/sqlite.rs` (`SqliteWakeStore` with WAL, FKs, `schema_migrations`) | `rusqlite` (`bundled`), `serde_json` |
| `mcp` | `sqlite` + `src/bin/bunyan-wake-mcp.rs` (stdio JSON-RPC 2.0 MCP server) + [`plugin/`](plugin/README.md) | Same as `sqlite` |

---

## Quick Usage

```rust
use bunyan_wake::{
    ChannelKind, InMemoryWakeStore, KnownContext, RuntimeState, Signal,
    Timestamp, WakeDecision, WakeEngine, WakeOutcome,
};

let mut engine = WakeEngine::new(InMemoryWakeStore::new());
let t = Timestamp::from_ymd_hms(2026, 12, 5, 10, 15, 0);

let vip_dm = Signal::new(
    "ops",
    "sig-vip-1",
    "agent:main",
    "vip:lead",
    ChannelKind::DirectMessage,
    t,
    "Share latest metrics before 11:15 demo",
)
.with_context(
    KnownContext::default()
        .with_vip(true)
        .with_valid_until(t.plus_hours(1)),
);

let runtime = RuntimeState::default()
    .with_room_tokens(40_000)
    .with_wakes_this_hour(1);

let receipt = engine.ingest_signal(vip_dm, &runtime)?;
assert!(matches!(receipt.decision, WakeDecision::WakeNow { .. }));

let lease = receipt.lease.expect("minted lease");
let claimed = engine.claim_lease(&"ops".into(), &lease.lease_id, t.plus_secs(1), None)?;
engine.commit_outcome(&"ops".into(), &claimed.lease_id, WakeOutcome::AckActed, t.plus_secs(15))?;
# Ok::<(), bunyan_wake::WakeError>(())
```

---

## Run Tests, Walkthrough, and MCP Server

```bash
# Pure core tests (zero DB deps)
cargo test -p bunyan-wake

# Pure + SQLite conformance + MCP persistence integration suite
cargo test -p bunyan-wake --all-features

# Runnable 24-hour multi-channel attention walkthrough
cargo run -p bunyan-wake --example walkthrough

# Build the Claude Code / Codex MCP server binary
cargo build --release -p bunyan-wake --features mcp
```
