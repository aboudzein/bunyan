# ADR-0001: Architecture of `bunyan-mnemonic`

- **Status:** Accepted
- **Date:** 2026-12-05
- **Context:** Designing the first reusable building block in the `bunyan` workspace (`crates/bunyan-mnemonic`).

## Decisions

### 1. Human Memory Is Kept Separate from AI Agent Memory
Human memory and LLM/agent memory solve opposite problems:

- **Agent memory** wants lossless, high-bandwidth retrieval at minimal latency (RAG indices, exact tool transcripts, compaction logs). Storing an agent fact means copying bytes so the agent *does not* have to reconstruct it.
- **Human memory** gets *stronger* only through effortful reconstruction (the testing effect). Giving a human the answer immediately defeats learning; we want to schedule the exact moment just before forgetting ($R \approx 0.90$) and prompt for causal explanation.

Mixing agent conversation buffers and human concept schedules into one schema corrupts both invariants. `bunyan-mnemonic` therefore models only **human concept mastery**, leaving agent-side memory/provenance to separate future crates (`bunyan-revision`, `bunyan-provenance`).

### 2. FSRS-5 over SM-2 (and over FSRS-6/7 for This Crate)
We chose canonical **FSRS-5** (`19` parameters, `DECAY = -0.5`, `FACTOR = 19/81`) over two alternatives:

- **Why not SM-2?** SuperMemo SM-2 mixes interval scheduling with ease-factor updates that trap hard concepts in "ease hell," ignores overdue spacing gains (linear instead of saturating), and offers no explicit retrievability curve $R(t, S)$ for ranking mixed overdue queues.
- **Why FSRS-5 over FSRS-6 / FSRS-7?** FSRS-6 makes decay trainable ($w_{20}$), and FSRS-7 splits stability into short-term and long-term components requiring iterative numerical root-finding to compute the next interval. FSRS-5 retains FSRS-5's key empirical improvements (exponential $D_0$, linear difficulty damping, mean reversion toward $D_0(\text{Easy})$, same-day step) while keeping `next_interval(S, r)` a **closed-form inverse** of `retrievability(t, S)`. That makes the code self-contained, fast, and dramatically easier for a human reader to derive line by line.

### 3. Hexagonal Boundaries (`ScopeId`, `MnemonicStore`, `SourceRef`, `Timestamp`)
- **`ScopeId`:** Every stored record carries a multi-tenant scope ID so callers can host multiple learners or isolated curricula in one backend without mixing graphs or queues.
- **`MnemonicStore`:** Abstracts persistence completely behind synchronous traits (`upsert_concept`, `add_link`, `put_state`, `append_review`, etc.) with an `InMemoryStore` reference implementation. Callers backed by an embedded key-value store, a relational database, or markdown files write a thin adapter without touching FSRS or graph logic.
- **`ConceptDistiller` & `RecallEvaluator`:** Abstract LLM/NLP prompt generation and grading behind traits, paired with a zero-I/O `DeterministicPromptEngine` so the crate stays runnable offline and testable without API keys.
- **`SourceRef` & `Timestamp`:** Provenance is an opaque URI + optional excerpt (`SourceRef`), and time is Unix epoch seconds (`Timestamp(i64)`) with self-contained civil calendar helpers—avoiding forced transitive dependencies on `chrono`, `time`, `tokio`, or HTTP clients.

### 4. One-Folder-Per-Pillar Crate with Layered Cargo Feature Flags (`default` → `sqlite` → `mcp`)
Rather than fragmenting `crates/` into separate micro-crates (`bunyan-mnemonic-sqlite`, `bunyan-mnemonic-mcp`), optional I/O adapters stay inside `crates/bunyan-mnemonic/` behind additive Cargo feature flags:

- **`default = []`:** Compiles zero storage engines, zero C dependencies, and zero I/O protocol code. Downstream libraries embedding pure FSRS-5 or graph logic pay only for `serde` and `thiserror`.
- **`sqlite` (`dep:rusqlite` with `bundled`, `dep:serde_json`):** Adds `SqliteStore` (`src/sqlite.rs`) with bundled SQLite (no system `libsqlite3` requirement), WAL mode, lightweight versioned `schema_migrations`, safe `ON CONFLICT ... DO UPDATE` upserts, and composite `(scope, id)` foreign keys. Behavioral parity with `InMemoryStore` is enforced continuously by `tests/store_conformance.rs`.
- **`mcp` (`sqlite`):** Adds the dependency-light JSON-RPC 2.0 stdio module (`src/mcp.rs`) and `bunyan-mnemonic-mcp` CLI binary (`src/bin/bunyan-mnemonic-mcp.rs`), reusing `serde_json` and `std::io` with zero async runtime, paired with `plugin/SKILL.md` for Claude Code and Codex.

Keeping adapters inside the pillar crate preserves the workspace's "one directory per scientific pillar" reading map while maintaining a hard compiler-checked zero-I/O boundary for default consumers.

## Known Trade-offs & Consequences
- **Pure synchronous core:** `MnemonicStore` and `RecallEvaluator` are synchronous traits. Async database or LLM callers can either fetch/evaluate outside the pure math/graph helpers or wrap sync adapters; keeping the core sync avoids `async-trait` / `Send + Sync` clutter while studying the code.
- **Unlinked implicit cross-reactivation:** Reviewing one concept only updates that concept's FSRS `MemoryState` (`ReviewRecord` logs remain clean per-concept), even though prerequisite readiness in `queue.rs` couples concepts during scheduling.
- **No built-in L-BFGS parameter optimizer:** Training personalized weights from a user's `ReviewRecord` history requires optimization machinery outside `bunyan-mnemonic`'s zero-dependency footprint; `Parameters.weights` can be injected once fitted externally.
