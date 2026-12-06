# `bunyan-focus`

**Zero-I/O discourse focus & task working-memory engine** — combining a Grosz & Sidner discourse focus stack, Sticky-CRP 3-way turn routing with provisional candidate promotion, `ACT-R` base-level + spreading activation, a dual `Precedence` + `Dominance` task DAG, and exact 4-tier `MCKP` context packing under strict token budgets (plus optional `sqlite` storage and `mcp` stdio server).

Companion visual explainer & mathematical walkthrough: **[aboudzein.github.io/bunyan/focus/](https://aboudzein.github.io/bunyan/focus/)**

---

## Input → What Happens → Output (Before Any Theory)

Imagine an engineering assistant juggling a long multi-topic conversation inside `ScopeId("workspace")`:

- **Input:**
  1. You start **"Release v2"** (pinned parent goal) split into two sub-frames (**"API Gateway"** and **"Docs Refresh"**), where `"Publish API changelog"` (`step-docs`) is blocked until `"Run load benchmark"` (`step-bench`) completes.
  2. Halfway through, an alert hits: **"Hotfix Latency Bug: p99 spikes on connection pool"** (`t0 + 5m`).
  3. Next, you ask one passing tangent: *"Weekly Budget Review: check Q4 travel receipts"* (`t0 + 10m`).
  4. Two turns later, you mention **"Research Paper Draft"** twice in a row (`t0 + 14m`, `t0 + 18m`), then ask an ambiguous question: *"let's verify those target numbers"* (`t0 + 20m`).
  5. Finally, you finish **"Hotfix Latency Bug"** and request a compact prompt under a tight **`260`-token budget**.

- **What Happens:**
  1. **Grosz & Sidner Focus Stack:** Pushing `"Hotfix Latency Bug"` suspends `"Release v2"` cleanly underneath (`stack = [Release v2, Hotfix Latency Bug]`) instead of overwriting it.
  2. **Sticky-CRP 3-Way Gate + Candidate Promotion:** The single `"Weekly Budget Review"` tangent lands in `CreateCandidate { reinforcements: 1 }` and leaves the focus stack untouched (zero pollution). `"Research Paper Draft"` promotes cleanly to a full frame only on its 2nd turn (`reinforcements = 2`), while the vague `"verify those target numbers"` triggers `Abstain` instead of silent misrouting.
  3. **Auto-Resume + Dual DAG Unblocking:** Popping the completed `"Hotfix Latency Bug"` automatically resumes `"Release v2"`. `"step-docs"` remains excluded from `ready_steps()` until `"step-bench"` turns `Done`, and bottom-up weighted progress rolls up from child frames to `"Release v2"`.
  4. **`ACT-R` Salience + 4-Tier `MCKP` Packing:** `MCKP` guarantees `Tier1Summary` floors for `"Release v2"` (active + pinned) and `Tier0Micro` for suspended stack threads, then optimally packs residual budget without dropping active tasks.

- **Exact Output:**
  - `0` focus-stack pollutions from one-off tangents;
  - `0` misrouted ambiguous turns (`Abstain` surfaces top candidates cleanly);
  - `100%` survival of active, pinned, and suspended threads under `<= 260` tokens (`Tier1` / `Tier2` for primary goals, `Tier0` breadcrumbs for side threads).

---

## Reading Map (Start Here)

Read the crate in exact numerical order from primitives up to the orchestration façade:

| Step | File | What it teaches |
| --- | --- | --- |
| 1 | [`src/frame.rs`](src/frame.rs) | Typed IDs (`ScopeId`, `FrameId`, `StepId`, `TurnId`, `CandidateId`), UTC `Timestamp`, `FocusFrame`, `FocusStep`, `FocusEdge`, `TurnRecord`, `CandidateFrame`, `FocusEvent`, `FocusSnapshot` |
| 2 | [`src/ports.rs`](src/ports.rs) | Hexagonal `TurnScorer` (Mode 1 `LexicalTurnScorer` `BM25`+recency, Mode 2 `EmbeddingTurnScorer`, Mode 3 `ClassifierTurnScorer` for typed `Choice`/`Score` models) & `CandidateSignalExtractor` |
| 3 | [`src/activation.rs`](src/activation.rs) | `ACT-R` base-level decay `B_i = ln(sum_k t_k^(-d))` + fan-attenuated spreading `A_i = B_i + sum_j W_j * S_{ji}` |
| 4 | [`src/router.rs`](src/router.rs) | Grosz & Sidner Focus Stack (`push`, `pop`, `suspend`, `resume`), Sticky-CRP `kappa` stickiness, 3-way gate (`Attach \| CreateCandidate \| Abstain`), and candidate promotion |
| 5 | [`src/dag.rs`](src/dag.rs) | Dual `Precedence` + `Dominance` DAGs, cycle path reporting, ready-step scheduling, and bottom-up weighted progress rollup |
| 6 | [`src/packer.rs`](src/packer.rs) | Exact floor-constrained 4-tier Multiple-Choice Knapsack (`MCKP`) context packer (`Tier0Micro` → `Tier3Deep`) |
| 7 | [`src/engine.rs`](src/engine.rs) | `FocusEngine` state machine, lossless `FocusSnapshot` round-trip, `FocusStore` trait, and `InMemoryFocusStore` |
| 8 | [`docs/CONCEPTS.md`](docs/CONCEPTS.md) | Formal cognitive & algorithmic foundations and honest failure boundaries |
| 9 | [`docs/ADR-0001-focus-architecture.md`](docs/ADR-0001-focus-architecture.md) | Architectural Decision Record & accepted trade-offs |
| 10 | [`examples/walkthrough.rs`](examples/walkthrough.rs) | Runnable multi-topic interleaving, DAG unblocking, `ACT-R`, and `MCKP` simulation |

Feature-gated adapters (all inside this single crate):

| Feature | Modules / Binaries | Dependencies Added |
| --- | --- | --- |
| `default = []` | Pure zero-I/O core + `InMemoryFocusStore` | `serde`, `thiserror` only |
| `sqlite` | `src/sqlite.rs` (`SqliteFocusStore` with WAL, FKs, `schema_migrations`) | `rusqlite` (`bundled`), `serde_json` |
| `mcp` | `sqlite` + `src/mcp.rs` + `src/bin/bunyan-focus-mcp.rs` (stdio MCP server) + [`plugin/`](plugin/README.md) | Same as `sqlite` |

---

## Quick Usage

```rust
use bunyan_focus::{
    FocusEngine, FocusFrame, FocusStatus, ScopeId, Timestamp, TurnRecord,
};

let scope = ScopeId::new("workspace");
let t0 = Timestamp::from_ymd_hms(2026, 12, 6, 9, 0, 0);
let mut engine = FocusEngine::new(scope.clone());

engine.create_frame(
    FocusFrame::new("rel-v2", scope.clone(), "Release v2", t0).with_pinned(true),
    true,
)?;
let receipt = engine.route_turn(TurnRecord::new(
    "t-1",
    scope,
    "Release v2 gateway smoke tests passed",
    t0.plus_mins(3),
))?;
let packed = engine.pack_context(200, t0.plus_mins(4))?;
assert!(packed.used_tokens <= 200);
assert_eq!(engine.active_frame().map(|f| f.status), Some(FocusStatus::Active));
# let _ = receipt;
# Ok::<(), bunyan_focus::FocusError>(())
```

---

## Run Tests, Benchmark, Walkthrough, and MCP Server

```bash
# Pure core unit, invariant, and adversarial benchmark tests
cargo test -p bunyan-focus

# Pure + SQLite conformance + MCP stdio server integration tests
cargo test -p bunyan-focus --all-features

# Runnable multi-topic simulation
cargo run -p bunyan-focus --example walkthrough

# Build the stdio MCP server
cargo build --release -p bunyan-focus --features mcp
```
