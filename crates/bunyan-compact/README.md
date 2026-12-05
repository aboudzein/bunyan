# `bunyan-compact`

**Pure zero-I/O context compaction engine** — deterministic observation masking, epistemic belief-revision pruning, information-bottleneck knapsack selection, 4-layer KV-cache stratification, and lossless MemGPT disk paging, with Cargo feature-gated SQLite persistence (`sqlite`) and a stdio MCP server (`mcp`).

Companion visual explainer & worked mathematical walkthrough: **[aboudzein.github.io/bunyan/compact/](https://aboudzein.github.io/bunyan/compact/)**

---

## Reading Map (Start Here)

Read the crate in exact numerical order from primitives up to the orchestration façade:

| Step | File | What it teaches |
| --- | --- | --- |
| 1 | [`src/item.rs`](src/item.rs) | Multi-tenant `ScopeId`/`SessionId`/`ItemId`, `ItemKind`, `CacheLayer`, `EpistemicState`, lossless `DiskPointer`, and UTC `Timestamp` |
| 2 | [`src/mask.rs`](src/mask.rs) | Stage A deterministic **Observation Masking** (*The Complexity Trap*) + **Epistemic Pruning** preserving exact token conservation |
| 3 | [`src/score.rs`](src/score.rs) | **Information-Bottleneck Retention Scoring** (`KeepScoreBreakdown`) and **Modified Density-Greedy 0/1 Knapsack** under a hard budget |
| 4 | [`src/cache.rs`](src/cache.rs) | **4-Layer Stability Stratification** (`Frozen -> Warm -> Working -> WakePacket`), pure FIPS 180-4 SHA-256 prefix fingerprinting, **TTL Trigger Policy**, and 3-strategy USD cache cost math |
| 5 | [`src/checkpoint.rs`](src/checkpoint.rs) | **Anti-Drift Structured Checkpoint** compiler (`summary_generation == 0` guard against recursive summary drift) and `DeterministicExtractiveSummarizer` |
| 6 | [`src/store.rs`](src/store.rs) | Hexagonal `CompactStore` port and deterministic `BTreeMap`-backed `InMemoryCompactStore` |
| 7 | [`src/engine.rs`](src/engine.rs) | End-to-end `CompactEngine<S>` façade emitting `CompactionReceipt` + SHA-256 verified `page_in` recovery |
| 8 | [`docs/CONCEPTS.md`](docs/CONCEPTS.md) | Formal theory (*Context Rot*, *Lost in the Middle*, *The Complexity Trap*, Tishby IB, MemGPT, LLMLingua, KV economics) vs. heuristics & failure modes |
| 9 | [`docs/ADR-0001-compact-architecture.md`](docs/ADR-0001-compact-architecture.md) | Why masking, epistemic pruning, IB knapsack, cache stratification, and MemGPT paging form one cohesive pillar |
| 10 | [`examples/walkthrough.rs`](examples/walkthrough.rs) | 40-turn `Provider-Alpha` -> `Provider-Beta` migration collapsing ~120k tokens to ~4k with 0 stale distractors, KV-cache table, and live `page_in` |

Feature-gated adapters inside this same crate folder:

| Feature | Modules / Binaries | Dependencies Added |
| --- | --- | --- |
| `default = []` | Pure domain core + `InMemoryCompactStore` | `serde`, `thiserror` only (zero DB, zero network) |
| `sqlite` | `src/sqlite.rs` (`SqliteCompactStore` with WAL, FKs, `schema_migrations`) | `rusqlite` (`bundled`), `serde_json` |
| `mcp` | `sqlite` + `src/bin/bunyan-compact-mcp.rs` (6-tool stdio JSON-RPC 2.0 server) + [`plugin/`](plugin/README.md) | Same as `sqlite` |

---

## Quick Usage

```rust
use bunyan_compact::{
    CompactEngine, CompactRequest, ContextItem, EpistemicState, InMemoryCompactStore,
    ItemId, ItemKind, ScopeId, SessionId, TaskId, Timestamp,
};

let scope = ScopeId::new("gateway-ops");
let session = SessionId::new("sess-1");
let ts = Timestamp::from_ymd(2026, 12, 5);

let mut engine = CompactEngine::with_defaults(InMemoryCompactStore::new());
engine.append_item(
    ContextItem::new("rule-1", scope.clone(), session.clone(), ItemKind::SystemRule, "Never log plaintext credentials.", 0, ts)
        .with_tokens(40),
)?;
engine.append_item(
    ContextItem::new("dec-alpha", scope.clone(), session.clone(), ItemKind::Decision, "Use Provider-Alpha.", 2, ts)
        .with_tokens(80)
        .with_epistemic(EpistemicState::Superseded { by: "dec-beta".to_owned() }),
)?;
engine.append_item(
    ContextItem::new("log-1", scope.clone(), session.clone(), ItemKind::ToolOutput, "Verbose Provider-Alpha trace...", 4, ts)
        .with_tokens(3_000),
)?;

let receipt = engine.compact(CompactRequest {
    scope: scope.clone(),
    session_id: session,
    current_turn: 20,
    timestamp: ts,
    target_token_budget: 500,
    last_k_turns: 2,
    active_tasks: vec![TaskId::new("migrate-beta")],
    wake_items: Vec::new(),
    checkpoint_id: None,
    remaining_turns: 8,
    avg_new_tokens_per_turn: 900,
    idle_secs: 60,
})?;

assert_eq!(receipt.epistemically_pruned_count, 1);
assert_eq!(receipt.masked_count, 1);

let ptr_id = receipt.evicted_pointers
    .iter()
    .find(|p| p.item_id == ItemId::new("log-1"))
    .expect("pointer")
    .pointer_id
    .clone();
let restored = engine.page_in(&scope, &ptr_id)?;
assert!(restored.integrity_verified);
# Ok::<(), bunyan_compact::CompactError>(())
```

---

## Run Tests, Walkthrough, and MCP Server

```bash
# Pure core tests (zero DB deps)
cargo test -p bunyan-compact

# Pure + SQLite conformance + MCP integration suite
cargo test -p bunyan-compact --all-features

# Runnable 40-turn provider-reversal walkthrough
cargo run -p bunyan-compact --example walkthrough

# Build the Claude Code / Codex MCP server binary
cargo build --release -p bunyan-compact --features mcp
```
