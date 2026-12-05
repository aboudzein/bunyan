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

## Modules

| Crate | Status | Focus | Explainer |
| --- | --- | --- | --- |
| [`bunyan-mnemonic`](crates/bunyan-mnemonic) | **Live** | Human concept memory & active recall (FSRS-5 DSR + Zettelkasten graph + elaborative interrogation ports) | [aboudzein.github.io/bunyan/mnemonic/](https://aboudzein.github.io/bunyan/mnemonic/) |
| `bunyan-revision` | Planned | Belief revision, confidence decay, and structured contradiction handling | — |
| `bunyan-provenance` | Planned | Claim lineage, excerpt grounding, and verifiable citation graphs | — |

## Quickstart

```bash
# Run all unit, invariant, and doc tests
cargo test --workspace

# Run the 30-day learning simulation for bunyan-mnemonic
cargo run -p bunyan-mnemonic --example walkthrough

# Build local API documentation with zero missing-docs warnings
cargo doc --workspace --no-deps --open
```

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), copyright `aboudzein`.
