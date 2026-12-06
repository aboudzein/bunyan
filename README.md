# Bunyan — بُنيان

> *البُنيان: البناء المُحكَم يُشدّ بعضه بعضاً*  
> *Bunyan* means a sound structure laid stone upon stone, where each course braces the next.

**Bunyan** is a public multi-crate Rust research workspace of standalone, composable building blocks. Each crate is written for two readers:

1. **A human studying the subject from first principles** — clean, linear modules with inline mathematical derivations, cognitive-science or algorithmic citations, architectural decision records, and runnable simulations.
2. **A systems engineer embedding a module cleanly** — zero-framework domain cores, hexagonal storage and model ports, multi-tenant scope isolation, strict lints (`unsafe_code = "deny"`, `missing_docs = "warn"`), and zero hidden I/O.

Read the visual explainers and mathematical walkthroughs on the companion site: **[aboudzein.github.io/bunyan](https://aboudzein.github.io/bunyan/)**

## Modules

Each crate ships a zero-I/O core by default, with optional `sqlite` and `mcp` Cargo features.

| Crate | Status | Focus | Explainer |
| --- | --- | --- | --- |
| [`bunyan-mnemonic`](crates/bunyan-mnemonic) | **Live** | Human concept memory & active recall (FSRS-5 DSR + Zettelkasten graph + optional `sqlite` & `mcp` server) | [aboudzein.github.io/bunyan/mnemonic/](https://aboudzein.github.io/bunyan/mnemonic/) |
| [`bunyan-ground`](crates/bunyan-ground) | **Live** | Entity, relation, predicate (`EDC`), and UTC temporal grounding: Stage 0 `ExternalKey`, dual graphs, 3-way Bayes gate, and reversible clustering (+ optional `sqlite` & `mcp` server) | [aboudzein.github.io/bunyan/ground/](https://aboudzein.github.io/bunyan/ground/) |
| [`bunyan-revision`](crates/bunyan-revision) | **Live** | Bi-temporal AGM belief revision, epistemic entrenchment, conflict handling, and Doyle TMS cascades (+ optional `sqlite` & `mcp` server) | [aboudzein.github.io/bunyan/revision/](https://aboudzein.github.io/bunyan/revision/) |
| [`bunyan-compact`](crates/bunyan-compact) | **Live** | Zero-I/O observation masking, epistemic pruning, IB knapsack selection, 4-layer KV-cache stratification, and lossless MemGPT disk paging (+ optional `sqlite` & `mcp` server) | [aboudzein.github.io/bunyan/compact/](https://aboudzein.github.io/bunyan/compact/) |
| [`bunyan-wake`](crates/bunyan-wake) | **Live** | 3-tier salience cascade, Value of Computation gating, leaky integrate-and-fire coalescing, online `NO_REPLY` calibration, and durable leases (+ optional `sqlite` & `mcp` server) | [aboudzein.github.io/bunyan/wake/](https://aboudzein.github.io/bunyan/wake/) |
| [`bunyan-focus`](crates/bunyan-focus) | **Live** | Discourse focus stack (Grosz & Sidner), Sticky-CRP 3-way routing + candidate promotion, `ACT-R` activation, dual `Precedence`/`Dominance` DAGs, and 4-tier `MCKP` context packing (+ optional `sqlite` & `mcp` server) | [aboudzein.github.io/bunyan/focus/](https://aboudzein.github.io/bunyan/focus/) |
| [`bunyan-perceive`](crates/bunyan-perceive) | **Live** | Sans-I/O bilingual perception: constrained `GBNF` grammar export, verbatim UTF-8 byte-span checks, decision-token logprob calibration, strict Track A mutation gating, and typed 4-way fan-out (+ optional `sqlite` & `mcp` server) | [aboudzein.github.io/bunyan/perceive/](https://aboudzein.github.io/bunyan/perceive/) |
| `bunyan-provenance` | Planned | Claim lineage, excerpt grounding, and verifiable citation graphs | — |

## Human Reading Guide

Every live crate in this workspace follows the same reading path:

1. **`crates/<name>/README.md`** — scope, module map, and minimal usage snippet.
2. **`crates/<name>/docs/CONCEPTS.md`** — the underlying science, terminology, and where the models stop holding.
3. **`crates/<name>/docs/ADR-*.md`** — why the crate is shaped the way it is and which trade-offs were accepted.
4. **`crates/<name>/src/lib.rs`** — the crate-level tour telling you the exact file order to read from primitives up to the façade.
5. **`crates/<name>/examples/`** — runnable simulations you can trace line by line.

## Quickstart

```bash
# Run pure-core tests (default features)
cargo test --workspace

# Run full test suite including SQLite persistence parity and MCP stdio server
cargo test --workspace --all-features

# Run the 30-day learning simulation for bunyan-mnemonic
cargo run -p bunyan-mnemonic --example walkthrough

# Run the multi-day entity, predicate (EDC), and UTC temporal grounding simulation for bunyan-ground
cargo run -p bunyan-ground --example walkthrough

# Run the software-release belief revision simulation for bunyan-revision
cargo run -p bunyan-revision --example walkthrough

# Run the 40-turn provider-reversal context compaction simulation for bunyan-compact
cargo run -p bunyan-compact --example walkthrough

# Run the 24-hour salience cascade and VoC simulation for bunyan-wake
cargo run -p bunyan-wake --example walkthrough

# Run the multi-topic interleaving, DAG rollup, and MCKP packing walkthrough for bunyan-focus
cargo run -p bunyan-focus --example walkthrough

# Run the bilingual constrained-GBNF, mutation-gating, and decision-token calibration walkthrough for bunyan-perceive
cargo run -p bunyan-perceive --example walkthrough

# Build local API documentation with zero missing-docs warnings
cargo doc --workspace --all-features --no-deps --open
```

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), copyright `aboudzein`.
