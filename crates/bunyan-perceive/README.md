# `bunyan-perceive`

**Zero-I/O bilingual conversational perception engine** — the seventh pillar in the Bunyan workspace, turning noisy English, Arabic (`MSA` / Levantine), and code-switched messages into calibrated, UTF-8 span-verified, mutation-gated downstream handoffs (`Ground`, `Focus`, `Wake`, `Provenance`) without silently dropping human nuance or trusting saturated whole-sequence logprobs.

Companion visual explainer & mathematical walkthrough: **[aboudzein.github.io/bunyan/perceive/](https://aboudzein.github.io/bunyan/perceive/)**

---

## Input → What Happens → Output (Before Any Theory)

Imagine an always-on assistant observing four consecutive messages inside `ScopeId("workspace")`:

- **Input:**
  1. Maya previously proposed: `"Meet at 6?"` (`OpenProposal("p-meet")`). Tariq replies: **`"sounds good"`**.
  2. Minutes later in a group thread with **no open proposals**, Omar writes: **`"sounds good"`**.
  3. Freight falls three weeks behind and Nadia jokes: **`"Oh sure, let's just buy a private jet for the cartons"`** (while a `1.7B` model leaks a candidate claim `{ entity: "freight", value: "private jet" }` alongside `should_mutate_belief: false`).
  4. Rami messages in Levantine Arabic with an anchor: **`"أنا رح أتابع الشحنة OPS-402 بكرة عبر https://status.example.com/inc/42"`** (`2026-12-06`).

- **What Happens:**
  1. **Sans-I/O `Prepare` (`envelope.rs`):** Binds `"أنا"` → `"Rami"`, `"بكرة"` → `"2026-12-07"`, extracts additive anchors `OPS-402` and `https://status.example.com/inc/42` without touching the human prose, and exports a byte-locked `llama.cpp` GBNF grammar + Draft 2020-12 JSON Schema (`schema.rs`).
  2. **GBNF Strict Parse & Decision-Token Calibration (`calibration.rs`):** Instead of averaging forced JSON punctuation logprobs (which saturate near `1.0` at `AUROC 0.391`), `bunyan-perceive` extracts decision-field probabilities and top-2 semantic margins (`key_field_min_prob`, `gate_geom_prob`, `mutation_gate_margin`, reaching `AUROC 0.720–0.802`), runs online Platt scaling + split-conformal risk cutoffs, and routes borderline items through a 3-way Bayes cascade (`AcceptLocal | Escalate | Abstain`).
  3. **Strict Mutation Gate & UTF-8 Byte-Span Verification (`gate.rs`, `span.rs`):**
     - Case 1 confirms `OpenProposal("p-meet")`, verifies `"Meet at 6?"` byte-for-byte in UTF-8, and emits `1` grounded claim.
     - Case 2 sees `open_proposals = []` and keeps `"sounds good"` as an ambient `Backchannel` (`0` state mutations) while preserving Track B `Warm` tone.
     - Case 3 **quarantines** the leaked `"private jet"` claim (`95%` trap poisoning unfiltered → `<= 10%` gated, `0%` with margin escalation) while keeping Track B `"sarcastic"` summary intact.
     - Case 4 resolves `"أنا"` → `"Rami"`, grounds the Arabic quote at exact UTF-8 byte offsets, and attaches `OPS-402` + URL anchors.

- **Exact Output:**
  - **`100%`** strict raw schema compliance under exported GBNF vs `11.7%` unconstrained (`LFM3-1.7B Q4_K_M`, `1,048.69 MB`, `809.6 ms` p50);
  - **`0`** false beliefs from sarcastic jokes or ambient backchannels;
  - **`100%`** preservation of Track B social mood and raw message text across all four downstream handoffs (`Ground`, `Focus`, `Wake`, `Provenance`).

---

## Reading Map (Start Here)

Read the crate in exact numerical order from primitives up to the Sans-I/O façade:

| Step | File | What it teaches |
| --- | --- | --- |
| 1 | [`src/envelope.rs`](src/envelope.rs) | Typed IDs, dependency-free UTC `Timestamp`, `PerceptionEnvelope`, deterministic `resolve_deictic_bindings`, additive `DeterministicKeyExtractor` |
| 2 | [`src/schema.rs`](src/schema.rs) | `DialogueAct`, `EpistemicModality`, `Polarity`, `SocialTone`, `CandidateLift`, `export_json_schema`, `export_gbnf_grammar`, strict `parse_candidate_lift` |
| 3 | [`src/span.rs`](src/span.rs) | Exact UTF-8 byte-span verification (`verify_span`) + Arabic orthographic normalization (`أ/إ/آ/ٱ -> ا`, `ة -> ه`, `ى -> ي`, tatweel & diacritic folding) |
| 4 | [`src/calibration.rs`](src/calibration.rs) | `TokenMarginSignal`, `diagnose_sequence_saturation`, online `PlattCalibrator`, `ConformalThresholds`, 3-way `decide_cascade`, `AUROC` / `ECE` / `Risk-Coverage` |
| 5 | [`src/gate.rs`](src/gate.rs) | Strict Track A `evaluate_mutation_gate`, unconditional Track B `SocialSignal` preservation, typed 4-way `FanOutPackets` |
| 6 | [`src/ports.rs`](src/ports.rs) | Hexagonal `PerceptionModel`, optional `EntailmentVerifier` NLI port, `PerceptionStore`, `InMemoryPerceptionStore`, `ReplayModel`, `DeterministicStubModel` |
| 7 | [`src/engine.rs`](src/engine.rs) | Sans-I/O `PerceptionEngine` coordinator (`prepare` & `verify_and_finalize`) + snapshot export/restore |
| 8 | [`docs/CONCEPTS.md`](docs/CONCEPTS.md) | Empirical `v0` findings (`LFM3-1.7B`), mathematical foundations, and honest failure boundaries |
| 9 | [`docs/ADR-0001-perceive-architecture.md`](docs/ADR-0001-perceive-architecture.md) | Architectural Decision Record & accepted trade-offs |
| 10 | [`examples/walkthrough.rs`](examples/walkthrough.rs) | Runnable 6-turn bilingual walkthrough tracing every stage on stdout |

Feature-gated adapters (all inside this single crate folder):

| Feature | Modules / Binaries | Dependencies Added |
| --- | --- | --- |
| `default = []` | Pure zero-I/O core + `InMemoryPerceptionStore` | `serde`, `serde_json`, `thiserror` only |
| `sqlite` | `src/sqlite.rs` (`SqlitePerceptionStore` with WAL, FKs, `schema_migrations`) | `rusqlite` (`bundled`) |
| `mcp` | `sqlite` + `src/mcp.rs` + `src/bin/bunyan-perceive-mcp.rs` (stdio MCP server) + [`plugin/`](plugin/README.md) | Same as `sqlite` |

---

## Quick Usage

```rust
use bunyan_perceive::{
    CascadeAction, DeterministicStubModel, OpenProposal, PerceptionEngine,
    PerceptionEnvelope, ScopeId, SenderIdentity, Timestamp,
};

let scope = ScopeId::new("workspace");
let ts = Timestamp::from_ymd_hms(2026, 12, 6, 18, 0, 0);
let mut engine = PerceptionEngine::new(scope.clone());
let stub = DeterministicStubModel::new();

let env = PerceptionEnvelope::new(
    "env-1",
    scope,
    "direct_message",
    SenderIdentity::new("u-tariq", "Tariq"),
    ts,
    "sounds good",
)
.with_open_proposal(OpenProposal::new("p-meet", "Maya", "Meet at 6?"));

let decision = engine.perceive_with(&env, &[], &stub, None)?;
assert_eq!(decision.cascade_action, CascadeAction::AcceptLocal);
assert_eq!(decision.mutated_belief_count(), 1);
# Ok::<(), bunyan_perceive::PerceiveError>(())
```

---

## Run Tests, Benchmark, Walkthrough, and MCP Server

```bash
# Pure core unit, invariant, and empirical replay benchmark tests
cargo test -p bunyan-perceive

# Pure + SQLite conformance + MCP stdio server integration tests
cargo test -p bunyan-perceive --all-features

# Runnable bilingual perception walkthrough
cargo run -p bunyan-perceive --example walkthrough

# Build the stdio MCP server
cargo build --release -p bunyan-perceive --features mcp
```
