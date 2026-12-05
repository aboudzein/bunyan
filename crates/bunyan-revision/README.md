# `bunyan-revision`

**Bi-temporal AGM belief revision, epistemic entrenchment, and Doyle TMS staleness tracking** — written like a clear systems textbook in pure zero-I/O Rust, with Cargo feature-gated SQLite storage (`sqlite`) and an MCP stdio server (`mcp`).

Companion visual explainer & mathematical walkthrough: **[aboudzein.github.io/bunyan/revision/](https://aboudzein.github.io/bunyan/revision/)**

---

## Reading Map (Start Here)

Read the crate in exact numerical order from primitives up to the orchestration façade:

| Step | File | What it teaches |
| --- | --- | --- |
| 1 | [`src/slot.rs`](src/slot.rs) | Canonical slot identity: `ScopeId` multi-tenant isolation, `EntityKey`, `AttributeKey`, `Cardinality` (`Functional` vs. `SetValued`), `SlotKey`, and dependency-free UTC `Timestamp` |
| 2 | [`src/claim.rs`](src/claim.rs) | Bi-temporal `Claim` (`valid_from`, `valid_until`, `asserted_valid_until`, `recorded_at`, `superseded_at`), `Authority` epistemic entrenchment, `ConflictRecord`, and `Dependency` |
| 3 | [`src/revise.rs`](src/revise.rs) | Pure **AGM Belief Revision** (expansion, Noisy-OR corroboration, contraction/retraction, bi-temporal supersession, non-prioritized rejection, and explicit `Contested` handling) |
| 4 | [`src/tms.rs`](src/tms.rs) | Pure **Doyle Truth Maintenance System (TMS)** cycle-safe justification cascade emitting deterministic, Outbox-ready `InvalidationEvent`s |
| 5 | [`src/query.rs`](src/query.rs) | Three point-in-time lenses: `active_beliefs`, `as_of_valid_time`, `as_of_bitemporal` (2-rectangle Snodgrass replay), `open_conflicts`, and `stale_dependents` |
| 6 | [`src/store.rs`](src/store.rs) | Hexagonal `RevisionStore` port and ordered `InMemoryRevisionStore` |
| 7 | [`src/engine.rs`](src/engine.rs) | End-to-end `RevisionEngine<S>` façade returning Outbox-ready `RevisionReceipt` values |
| 8 | [`docs/CONCEPTS.md`](docs/CONCEPTS.md) | Formal lineage (AGM 1985, Gärdenfors & Makinson 1988, Doyle 1979, Snodgrass 1995/1999, Zep/Graphiti 2025) & where models break |
| 9 | [`docs/ADR-0001-revision-architecture.md`](docs/ADR-0001-revision-architecture.md) | Why slots, truth, reconciler, and temporal invalidation form one pillar; why one crate + feature gates; Outbox boundary design |
| 10 | [`examples/walkthrough.rs`](examples/walkthrough.rs) | Runnable software-release simulation showing reinforcement, supersession, TMS cascade, contestation, conflict resolution, and bi-temporal replay |

Feature-gated adapters (all inside this single crate):

| Feature | Modules / Binaries | Dependencies Added |
| --- | --- | --- |
| `default = []` | Pure domain core + `InMemoryRevisionStore` | `serde`, `thiserror` only (zero DB, zero network) |
| `sqlite` | `src/sqlite.rs` (`SqliteRevisionStore` with WAL, FKs, `schema_migrations`, Outbox table) | `rusqlite` (`bundled`), `serde_json` |
| `mcp` | `sqlite` + `src/bin/bunyan-revision-mcp.rs` (stdio JSON-RPC 2.0 MCP server) + [`plugin/`](plugin/README.md) | Same as `sqlite` |

---

## Quick Usage

```rust
use bunyan_revision::{
    Authority, Claim, ClaimId, Dependency, InMemoryRevisionStore, RevisionEngine,
    RevisionOutcome, ScopeId, SlotKey, Timestamp,
};

let scope = ScopeId::new("release-ops");
let slot = SlotKey::functional(scope.clone(), "repo:bunyan", "latest_release");
let mon = Timestamp::from_ymd(2026, 12, 1);
let wed = mon.plus_days(2);

let mut engine = RevisionEngine::with_defaults(InMemoryRevisionStore::new());
engine.assert_claim(Claim::new("c1", slot.clone(), "v0.9.0", mon, mon, Authority::Observed))?;
engine.register_dependency(Dependency::new(
    scope.clone(),
    "PendingUpload(v0.9.0)",
    "artifact",
    "Stage v0.9.0 release upload",
    vec![ClaimId::new("c1")],
    mon,
))?;

// Supersede v0.9.0 with v0.10.0 on Wednesday
let receipt = engine.assert_claim(
    Claim::new("c2", slot, "v0.10.0", wed, wed, Authority::Observed),
)?;
assert!(matches!(receipt.outcome, RevisionOutcome::Superseded { .. }));
assert_eq!(receipt.invalidation_events.len(), 1);

// Bi-temporal replay: what did we believe on Tuesday?
let tue = mon.plus_days(1);
let tue_beliefs = engine.as_of_bitemporal(&scope, tue, tue)?;
assert_eq!(tue_beliefs[0].value, "v0.9.0");
# Ok::<(), bunyan_revision::RevisionError>(())
```

---

## Run Tests, Walkthrough, and MCP Server

```bash
# Pure core tests (zero DB deps)
cargo test -p bunyan-revision

# Pure + SQLite conformance + MCP integration suite
cargo test -p bunyan-revision --all-features

# Runnable software-release lifecycle walkthrough
cargo run -p bunyan-revision --example walkthrough

# Build the Claude Code / Codex MCP server binary
cargo build --release -p bunyan-revision --features mcp
```
