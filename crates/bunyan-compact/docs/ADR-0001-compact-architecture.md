# ADR-0001: Architecture of `bunyan-compact`

- **Status:** Accepted
- **Date:** 2026-12-05
- **Context:** Designing the third pillar of the `bunyan` workspace (`crates/bunyan-compact`).

---

## Decisions

### 1. One Cohesive Pillar: Masking, Epistemic Filtering, IB Knapsack, Cache Stratification, & Paging
Context compaction failures usually stem from optimizing one axis while breaking another:
- Summarizers compress tokens blindly, silently keeping invalidated beliefs and destroying prompt prefixes.
- Prefix-cache wrappers keep byte stability, letting 100k tokens of old build logs accumulate until Context Rot degrades reasoning.
- Pure epistemic filters know what became stale, but have no mechanism to compute KV-cache break-even horizons or externalize bulky raw observations behind SHA-256 disk pointers.

Grouping `item`, `mask`, `score`, `cache`, `checkpoint`, `store`, and `engine` inside one pure zero-I/O `bunyan-compact` core ensures every compaction pass simultaneously preserves **epistemic hygiene**, **strict token budgets**, **KV-cache prefix hashes**, and **lossless disk recovery**.

### 2. Loose Coupling to Belief Revision via `EpistemicState` & `ClaimRef`
Rather than adding a hard Cargo dependency on `bunyan-revision`, `ContextItem` carries lightweight `linked_claims: Vec<ClaimRef>` and `epistemic: EpistemicState` (`Active`, `Contested`, `Superseded { by }`, `Retracted`, `StaleDependent { invalidated_claim }`, `Unclassified`). Orchestrators or MCP callers translate upstream `InvalidationEvent`s into `compact_mark_epistemic` updates while leaving both crates independently compilable and testable.

### 3. One Folder per Pillar + Cargo Feature Flags (`default` / `sqlite` / `mcp`)
Following `bunyan-mnemonic` and `bunyan-revision`, all adapters live inside `crates/bunyan-compact/`:
- **`default = []`:** Pure domain core + `InMemoryCompactStore` (`serde`, `thiserror` only; zero I/O, zero cryptography dependencies via an inline pure-Rust FIPS 180-4 SHA-256 implementation).
- **`sqlite = ["dep:rusqlite", "dep:serde_json"]`:** Activates [`SqliteCompactStore`](../src/sqlite.rs) using `rusqlite` (`bundled`), WAL journaling, foreign keys, `schema_migrations`, and multi-tenant `(scope, ...)` isolation.
- **`mcp = ["sqlite"]`:** Activates the `bunyan-compact-mcp` binary exposing six stdio JSON-RPC 2.0 tools alongside [`plugin/SKILL.md`](../plugin/SKILL.md) for Claude Code and Codex.

### 4. Structured DB-Compiled Checkpoints Over Recursive Summarization
[`compile_checkpoint`](../src/checkpoint.rs) compiles surviving `Frozen` rules, `Warm` constraints/decisions, `Contested` conflicts, active tasks, recent `last_k` turns, and the `Evicted Disk Pointer Index` directly from the persistent item store. When an optional [`Summarizer`](../src/checkpoint.rs) runs, [`validate_anti_drift`](../src/checkpoint.rs) strictly rejects any input item with `summary_generation >= 1` or `ItemKind::Summary`, eliminating multi-round summary drift at compile/runtime boundaries.

### 5. Pure-Rust Dependency-Free SHA-256 for Prefix Hashing & `page_in` Checksums
Prompt prefix stratification and lossless disk recovery both require deterministic cryptographic digests (`PrefixFingerprint` and `DiskPointer::content_sha256`). Embedding a compact, safe, 80-line FIPS 180-4 implementation inside [`src/cache.rs`](../src/cache.rs) avoids pulling external hash/C-FFI crates into the zero-I/O default build while passing standard NIST vectors cleanly.

---

## Accepted Trade-Offs
- **Synchronous `CompactStore` trait:** Keeps the core textbook-readable without `async-trait` or `tokio` runtime coupling. Async hosts can wrap `SqliteCompactStore` on a blocking thread pool or invoke pure functions (`run_stage_a`, `select_under_budget`, `StratifiedPrompt`, `evaluate_trigger`, `compile_checkpoint`) directly.
- **Modified Density-Greedy Knapsack ($\ge \frac{1}{2}$ OPT):** Chosen over exponential/pseudo-polynomial DP so Stage B scales deterministically in $O(n \log n)$ regardless of large `target_token_budget` values (100k+ tokens).
- **Host-Controlled Session Lifecycle:** `bunyan-compact` recommends `ResumeWarm`, `MaskInPlace`, or `ColdResetCheckpoint` and compiles the reset Markdown payload; actually starting a new CLI/SDK session or truncating MCP tool responses remains the host runner's responsibility.
