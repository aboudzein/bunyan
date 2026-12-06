# `bunyan-ground`

**Zero-I/O entity, relation, predicate (`EDC`), and UTC temporal grounding** — featuring a deterministic Stage 0 `ExternalKey` fast-path, dual graphs (`ContextGraph` + `AliasGraph`), a calibrated 3-way Bayes risk gate, reversible correlation clustering, and Cargo feature-gated SQLite storage (`sqlite`) + an MCP stdio server (`mcp`).

Companion visual explainer & mathematical walkthrough: **[aboudzein.github.io/bunyan/ground/](https://aboudzein.github.io/bunyan/ground/)**

---

## Reading Map (Start Here)

Read the crate in exact numerical order from primitives up to the orchestration façade:

| Step | File | What it teaches |
| --- | --- | --- |
| 1 | [`src/mention.rs`](src/mention.rs) | Multi-tenant `ScopeId`, `EntityId`, `MentionId`, `ExternalKey`, `EntityType`, `Mention`, `RawClaim`, `Polarity`, `Cardinality`, and dependency-free UTC `Timestamp` / `TimeInterval` |
| 2 | [`src/ports.rs`](src/ports.rs) | Hexagonal `MentionExtractor`, `PairScorer`, and `PredicateMatcher` traits plus offline zero-I/O baseline implementations |
| 3 | [`src/external_key.rs`](src/external_key.rs) | Stage 0 deterministic `(kind, value)` `Must-Link` fast-path, exclusive `Cannot-Link` blocks, `EntityType` clashes, and automatic late conflict splitting |
| 4 | [`src/graph.rs`](src/graph.rs) | Dual-graph separation: `ContextGraph` (blocking, neighborhood Jaccard, natural-log `Adamic-Adar`, blended score) and `AliasGraph` |
| 5 | [`src/gate.rs`](src/gate.rs) | Asymmetric `CostProfile`, closed-form 3-way Bayes gate (`T_low`, `T_high`, 2-way collapse), `DecisionReceipt`, and online Platt `ECE` calibration |
| 6 | [`src/cluster.rs`](src/cluster.rs) | Reversible correlation clustering (`Cost(C)`, `plan_merge`, `plan_split_by_mentions`, `plan_split_by_phrases`) with permanent `Cannot-Link` walls |
| 7 | [`src/predicate.rs`](src/predicate.rs) | 3-stage `EDC` (`Extract -> Define -> Canonicalize`), live `AttributeRegistry` with cardinality lock, and `Polarity` gate |
| 8 | [`src/temporal.rs`](src/temporal.rs) | Deterministic UTC relative-date anchoring (`yesterday`, `last <weekday>`, `N days ago`, `until <date>`) and all 13 Allen interval relations |
| 9 | [`src/handshake.rs`](src/handshake.rs) | Typed downstream handshake (`GroundedClaim`, `SlotMergeEvent`, `SlotSplitEvent`, `GroundReceipt`) matching `bunyan-revision` |
| 10 | [`src/store.rs`](src/store.rs) & [`src/engine.rs`](src/engine.rs) | Hexagonal `GroundStore` port, `InMemoryGroundStore`, and end-to-end `GroundEngine` façade |
| 11 | [`docs/CONCEPTS.md`](docs/CONCEPTS.md) | Formal grounding (16 verified citations) & honest failure boundaries |
| 12 | [`docs/ADR-0001-ground-architecture.md`](docs/ADR-0001-ground-architecture.md) | Architectural Decision Record & accepted trade-offs |
| 13 | [`examples/walkthrough.rs`](examples/walkthrough.rs) | Runnable multi-day release-ops simulation across all six stages |

Feature-gated adapters (all inside this single crate):

| Feature | Modules / Binaries | Dependencies Added |
| --- | --- | --- |
| `default = []` | Pure domain core + `InMemoryGroundStore` | `serde`, `thiserror` only (zero DB, zero network) |
| `sqlite` | `src/sqlite.rs` (`SqliteGroundStore` with WAL, FKs, `schema_migrations`) | `rusqlite` (`bundled`), `serde_json` |
| `mcp` | `sqlite` + `src/bin/bunyan-ground-mcp.rs` (stdio JSON-RPC 2.0 MCP server) + [`plugin/`](plugin/README.md) | Same as `sqlite` |

---

## Quick Usage

```rust
use bunyan_ground::{
    ClaimAction, EntityType, ExternalKey, GroundEngine, InMemoryGroundStore,
    IngestBatch, Mention, Polarity, RawClaim, RawTemporalExpr, ScopeId,
    Timestamp,
};

let scope = ScopeId::new("release-ops");
let fri = Timestamp::from_ymd_hms(2026, 12, 4, 15, 0, 0);
let mut engine = GroundEngine::with_defaults(InMemoryGroundStore::new());

let prod = Mention::new("m-1", scope.clone(), "checkout-prod", EntityType::Service, fri)
    .with_external_key(ExternalKey::exclusive("deploy_env", "production"));
let demo = Mention::new("m-2", scope.clone(), "checkout-demo", EntityType::Service, fri)
    .with_external_key(ExternalKey::exclusive("deploy_env", "demo"));

let claim = RawClaim::new("c-1", scope.clone(), "m-1", "migrated off", "aws", fri)
    .with_polarity(Polarity::Retract)
    .with_temporal(RawTemporalExpr::relative("yesterday"));

let receipt = engine.ingest(IngestBatch::new(scope, vec![prod, demo], vec![claim]))?;
assert_eq!(receipt.grounded_claims[0].action, ClaimAction::Retract);
assert_eq!(receipt.grounded_claims[0].slot.attribute.as_str(), "cloud_provider");
# Ok::<(), bunyan_ground::GroundError>(())
```

---

## Run Tests, Benchmark, Walkthrough, and MCP Server

```bash
# Pure core unit, invariant, and 32-scenario adversarial benchmark suite
cargo test -p bunyan-ground

# Pure + SQLite conformance + MCP stdio persistence suite
cargo test -p bunyan-ground --all-features

# Runnable multi-day release-ops grounding walkthrough
cargo run -p bunyan-ground --example walkthrough

# Build the Claude Code / Codex MCP server binary
cargo build --release -p bunyan-ground --features mcp
```
