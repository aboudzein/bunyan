# Bunyan — بُنيان

> *البُنيان: البناء المُحكَم يُشدّ بعضه بعضاً*  
> *Bunyan* means a sound structure laid stone upon stone, where each course braces the next.

**Bunyan** is a public multi-crate Rust research workspace of standalone, composable building blocks. Each crate is written for two readers:

1. **A human studying the subject from first principles** — clean, linear modules with inline mathematical derivations, cognitive-science or algorithmic citations, architectural decision records, and runnable simulations.
2. **A systems engineer embedding a module cleanly** — zero-framework domain cores, hexagonal storage and model ports, multi-tenant scope isolation, strict lints (`unsafe_code = "deny"`, `missing_docs = "warn"`), and zero hidden I/O.

Read the visual explainers and mathematical walkthroughs on the companion site: **[aboudzein.github.io/bunyan](https://aboudzein.github.io/bunyan/)**

## Human Reading Guide

Every live crate in this workspace follows the same reading path:

1. **`crates/<name>/README.md`** — scope, module map, and minimal usage snippet.
2. **`crates/<name>/docs/CONCEPTS.md`** — the underlying science, terminology, and where the models stop holding.
3. **`crates/<name>/docs/ADR-*.md`** — why the crate is shaped the way it is and which trade-offs were accepted.
4. **`crates/<name>/src/lib.rs`** — the crate-level tour telling you the exact file order to read from primitives up to the façade.
5. **`crates/<name>/examples/`** — runnable simulations you can trace line by line.

## One Folder per Pillar & Cargo Feature Flags

`crates/` stays organized strictly as **one folder per scientific pillar**. Every pillar ships a pure, zero-I/O domain core under `default = []` (no database, network, or async runtime compiled unless requested), while optional storage and protocol adapters live inside the same crate behind Cargo feature flags:

- `bunyan-mnemonic` (`default`): pure FSRS-5 math, Zettelkasten graph, queue ranking, prompt ports, and `InMemoryStore`.
- `bunyan-mnemonic` (`--features sqlite`): `SqliteStore` with bundled SQLite, WAL mode, versioned migrations, and multi-tenant isolation.
- `bunyan-mnemonic` (`--features mcp`): `bunyan-mnemonic-mcp` stdio JSON-RPC 2.0 server + Claude Code / Codex `plugin/SKILL.md`.
- `bunyan-revision` (`default`): pure bi-temporal AGM belief revision, epistemic entrenchment, Doyle TMS cascades, and `InMemoryRevisionStore`.
- `bunyan-revision` (`--features sqlite`): `SqliteRevisionStore` with bundled SQLite, WAL mode, foreign keys, versioned migrations, and Outbox `invalidation_events`.
- `bunyan-revision` (`--features mcp`): `bunyan-revision-mcp` stdio JSON-RPC 2.0 server (6 tools) + Claude Code / Codex `plugin/SKILL.md`.
- `bunyan-compact` (`default`): pure observation masking, epistemic pruning, IB knapsack selection, 4-layer KV-cache stratification, anti-drift checkpoints, and `InMemoryCompactStore`.
- `bunyan-compact` (`--features sqlite`): `SqliteCompactStore` with bundled SQLite, WAL mode, foreign keys, versioned migrations, lossless `DiskPointer`s, and checkpoints.
- `bunyan-compact` (`--features mcp`): `bunyan-compact-mcp` stdio JSON-RPC 2.0 server (6 tools) + Claude Code / Codex `plugin/SKILL.md`.
- `bunyan-wake` (`default`): pure 3-tier salience cascade, Value of Computation gating, leaky integrate-and-fire coalescing, online `NO_REPLY` calibration, durable leases, and `InMemoryWakeStore`.
- `bunyan-wake` (`--features sqlite`): `SqliteWakeStore` with bundled SQLite, WAL mode, foreign keys, versioned migrations, and multi-tenant isolation.
- `bunyan-wake` (`--features mcp`): `bunyan-wake-mcp` stdio JSON-RPC 2.0 server (6 tools) + Claude Code / Codex `plugin/SKILL.md`.

## Modules

| Crate | Status | Focus | Explainer |
| --- | --- | --- | --- |
| [`bunyan-mnemonic`](crates/bunyan-mnemonic) | **Live** | Human concept memory & active recall (FSRS-5 DSR + Zettelkasten graph + optional `sqlite` & `mcp` server) | [aboudzein.github.io/bunyan/mnemonic/](https://aboudzein.github.io/bunyan/mnemonic/) |
| [`bunyan-revision`](crates/bunyan-revision) | **Live** | Bi-temporal AGM belief revision, epistemic entrenchment, conflict handling, and Doyle TMS cascades (+ optional `sqlite` & `mcp` server) | [aboudzein.github.io/bunyan/revision/](https://aboudzein.github.io/bunyan/revision/) |
| [`bunyan-compact`](crates/bunyan-compact) | **Live** | Zero-I/O observation masking, epistemic pruning, IB knapsack selection, 4-layer KV-cache stratification, and lossless MemGPT disk paging (+ optional `sqlite` & `mcp` server) | [aboudzein.github.io/bunyan/compact/](https://aboudzein.github.io/bunyan/compact/) |
| [`bunyan-wake`](crates/bunyan-wake) | **Live** | 3-tier salience cascade, Value of Computation gating, leaky integrate-and-fire coalescing, online `NO_REPLY` calibration, and durable leases (+ optional `sqlite` & `mcp` server) | [aboudzein.github.io/bunyan/wake/](https://aboudzein.github.io/bunyan/wake/) |
| `bunyan-provenance` | Planned | Claim lineage, excerpt grounding, and verifiable citation graphs | — |

## Quickstart

```bash
# Run pure-core tests (default features)
cargo test --workspace

# Run full test suite including SQLite persistence parity and MCP stdio server
cargo test --workspace --all-features

# Run the 30-day learning simulation for bunyan-mnemonic
cargo run -p bunyan-mnemonic --example walkthrough

# Run the software-release belief revision simulation for bunyan-revision
cargo run -p bunyan-revision --example walkthrough

# Run the 40-turn provider-reversal context compaction simulation for bunyan-compact
cargo run -p bunyan-compact --example walkthrough

# Run the 24-hour salience cascade and VoC simulation for bunyan-wake
cargo run -p bunyan-wake --example walkthrough

# Build local API documentation with zero missing-docs warnings
cargo doc --workspace --all-features --no-deps --open
```

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), copyright `aboudzein`.
