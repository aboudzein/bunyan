# `bunyan-mnemonic`

**Human concept memory and active recall** — written to be read like an engineering textbook and embedded as a zero-framework Rust crate.

Companion visual explainer & math walkthrough: **[aboudzein.github.io/bunyan/mnemonic/](https://aboudzein.github.io/bunyan/mnemonic/)**

## Reading Map (Start Here)

Read the crate in this exact order to understand every mechanism from first principles:

| Step | File | What it teaches |
| --- | --- | --- |
| 1 | [`src/concept.rs`](src/concept.rs) | Atomic `Concept`, `ScopeId` multi-tenant isolation, `ConceptLink`, `SourceRef`, minimal `Timestamp` |
| 2 | [`src/fsrs.rs`](src/fsrs.rs) | Pure **FSRS-5** DSR equations, power-law forgetting curve, desirable difficulty, lapse reset |
| 3 | [`src/graph.rs`](src/graph.rs) | Zettelkasten `ConceptGraph`, cycle-safe transitive prerequisites, local neighborhoods |
| 4 | [`src/queue.rs`](src/queue.rs) | Live retrievability evaluation, `ConceptHealth` bands, prerequisite-aware queue ranking |
| 5 | [`src/prompt.rs`](src/prompt.rs) | Elaborative interrogation ports (`ConceptDistiller`, `RecallEvaluator`) & deterministic stub |
| 6 | [`src/store.rs`](src/store.rs) | Hexagonal `MnemonicStore` trait & ordered `InMemoryStore` |
| 7 | [`src/engine.rs`](src/engine.rs) | End-to-end `MnemonicEngine<S>` orchestration façade |
| 8 | [`src/sqlite.rs`](src/sqlite.rs) | Feature-gated (`sqlite`) `SqliteStore` with bundled SQLite, WAL, migrations & composite `(scope, id)` FK isolation |
| 9 | [`src/mcp.rs`](src/mcp.rs) & [`src/bin/bunyan-mnemonic-mcp.rs`](src/bin/bunyan-mnemonic-mcp.rs) | Feature-gated (`mcp`) stdio JSON-RPC 2.0 server (`bunyan-mnemonic-mcp`) exposing 6 recall tools |
| 10 | [`plugin/SKILL.md`](plugin/SKILL.md) | Claude Code & Codex skill for atomic capture + elaborative active recall ([setup](plugin/README.md)) |
| — | [`docs/CONCEPTS.md`](docs/CONCEPTS.md) | Cognitive science foundations, bibliography, and where models break |
| — | [`docs/ADR-0001-mnemonic-architecture.md`](docs/ADR-0001-mnemonic-architecture.md) | Architecture choices: human vs. agent memory, FSRS-5 vs. SM-2, hexagonal ports, feature-flag layout |
| — | [`tests/store_conformance.rs`](tests/store_conformance.rs) | Shared behavioral & multi-tenant parity tests across `InMemoryStore` and `SqliteStore` |
| — | [`examples/walkthrough.rs`](examples/walkthrough.rs) | Runnable 30-day simulation of 4 linked systems concepts with decay, boosts, and a lapse |

## Feature Flags (Pure Core by Default)

`crates/` keeps **one folder per scientific pillar**, layering optional storage and agent adapters behind Cargo features inside `bunyan-mnemonic`:

| Feature | Enables | Dependencies added |
| --- | --- | --- |
| `default` (`[]`) | Pure zero-I/O domain core, FSRS-5 math, graph, queue, `InMemoryStore`, `MnemonicEngine` | Only `serde` + `thiserror` |
| `sqlite` | `SqliteStore` (`rusqlite` with `bundled` SQLite — zero system `libsqlite3` required), WAL mode, migrations | `rusqlite`, `serde_json` |
| `mcp` | Everything in `sqlite`, `mcp::McpServer`, and the `bunyan-mnemonic-mcp` stdio binary | *(same as `sqlite`)* |

Enable SQLite persistence in Rust:

```toml
[dependencies]
bunyan-mnemonic = { version = "0.1", features = ["sqlite"] }
```

Run the MCP stdio server and see Claude Code / Codex plugin installation in [`plugin/README.md`](plugin/README.md):

```bash
cargo run -p bunyan-mnemonic --features mcp --bin bunyan-mnemonic-mcp -- \
  --db ~/.bunyan/mnemonic.db --scope default
```

## Quick Usage

```rust
use bunyan_mnemonic::{
    Concept, ConceptId, ConceptLink, InMemoryStore, LinkKind, MnemonicEngine,
    QueuePolicy, Rating, ScopeId, Timestamp,
};

let scope = ScopeId::new("systems-study");
let day0 = Timestamp::from_ymd(2026, 12, 1);

let mut engine = MnemonicEngine::with_defaults(InMemoryStore::new());
engine.capture_concept(
    Concept::new(
        "dual-write",
        scope.clone(),
        "Dual-Write Problem",
        "Writing separately to two independent stores cannot be atomic without coordination.",
        day0,
    )
    .with_where_it_breaks("A crash between the two writes leaves state permanently split."),
)?;
engine.capture_concept(
    Concept::new(
        "outbox",
        scope.clone(),
        "Transactional Outbox",
        "Persist state and the outgoing event inside one local ACID transaction, then relay asynchronously.",
        day0,
    )
    .with_where_it_breaks("Requires downstream idempotency because the relay delivers at-least-once."),
)?;
engine.link_concepts(ConceptLink::new(
    scope.clone(),
    "outbox",
    "dual-write",
    LinkKind::Solves,
    day0,
))?;

engine.record_review(&scope, &ConceptId::new("dual-write"), Rating::Good, day0, None, None)?;
let due = engine.due_queue(&scope, day0.plus_days(4.0), &QueuePolicy::default())?;
assert!(!due.is_empty());
# Ok::<(), bunyan_mnemonic::MnemonicError>(())
```

## Run the 30-Day Simulation

```bash
cargo run -p bunyan-mnemonic --example walkthrough
```
