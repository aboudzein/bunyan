# ADR-0001: Architecture of `bunyan-revision`

- **Status:** Accepted
- **Date:** 2026-12-05
- **Context:** Designing the second pillar of the `bunyan` workspace (`crates/bunyan-revision`).

---

## Decisions

### 1. Cohesive `revision` Pillar: Slots, Truth, Reconciler, and Temporal Invalidation Belong Together
In production agent and knowledge systems, four bugs repeatedly show up separately and tempt teams to build four fragile micro-libraries:

1. **Canonical slot addressing** (knowing *which* two assertions actually contradict each other).
2. **Bi-temporal truth** (distinguishing when a fact was true in the world vs. when the system learned or corrected it).
3. **Contradiction reconciliation** (deciding whether a new claim reinforces, supersedes, gets rejected by entrenchment, or opens an explicit `Contested` conflict).
4. **Staleness propagation** (notifying downstream artifacts, cached summaries, or pending tasks when their premise stops holding).

Splitting those four across separate crates creates circular dependencies between truth statuses, revision transitions, and TMS dependency edges. Combining them inside one cohesive `bunyan-revision` core lets every state mutation produce a single atomic [`RevisionReceipt`](../src/engine.rs) containing both the revised claim graph and its Outbox-ready [`InvalidationEvent`](../src/tms.rs)s.

### 2. One Folder per Pillar + Cargo Feature Gates (`default` / `sqlite` / `mcp`)
Rather than scattering sibling crates (`bunyan-revision-sqlite`, `bunyan-revision-mcp`) across the repository, everything lives cleanly inside `crates/bunyan-revision/`:

- **`default = []`:** Pure zero-I/O Rust domain core (`serde` + `thiserror` only). Ideal for unit tests, simulations, WebAssembly targets, or embedding inside an existing Postgres/Dynamo/SQLite service.
- **`sqlite = ["dep:rusqlite", "dep:serde_json"]`:** Activates [`SqliteRevisionStore`](../src/sqlite.rs) using `rusqlite` with the `bundled` feature, WAL mode, foreign keys, `schema_migrations`, and transactional persistence.
- **`mcp = ["sqlite"]`:** Activates the `bunyan-revision-mcp` binary exposing six stdio JSON-RPC 2.0 tools alongside [`plugin/SKILL.md`](../plugin/SKILL.md) for Claude Code and Codex.

### 3. Transactional Outbox-Ready Receipts Keep External Schemas Clean
Host applications already have domain tables (`artifacts`, `tasks`, `deployments`, `pull_requests`). `bunyan-revision` never asks external apps to migrate domain columns into the belief store. Instead:

- External hosts register lightweight [`Dependency`](../src/claim.rs) links (`dependent_id`, `kind`, `label`, `depends_on: Vec<ClaimId>`).
- Every mutating method on [`RevisionEngine`](../src/engine.rs) returns a [`RevisionReceipt`](../src/engine.rs) carrying deterministic, idempotent [`InvalidationEvent`](../src/tms.rs) values (also persisted to SQLite's `invalidation_events` table under `--features sqlite`).
- External databases simply consume those events (or read them inside the same SQLite transaction) using `event_id` as an idempotency key.

### 4. Preserve Original `asserted_valid_until` for Non-Duplicating Snodgrass Replay
When a claim originally arrives open-ended (`valid_until = None`) on Monday and gets superseded on Wednesday (`valid_until = Wed, superseded_at = Wed`), storing *only* `valid_until` would make a replay of Tuesday's belief at transaction time `Tue` (`valid_at = Thu, recorded_at = Tue`) forget that on Tuesday the system believed the claim was open-ended.

Keeping both `asserted_valid_until` (immutable pre-revision boundary) and `valid_until` (current boundary) lets [`as_of_bitemporal`](../src/query.rs) execute exact Snodgrass two-rectangle time travel without duplicating claim rows on every revision.

---

## Accepted Trade-Offs
- **Synchronous `RevisionStore` trait:** Just like `bunyan-mnemonic`, keeping the core trait synchronous eliminates `async-trait`, `tokio`, and lifetime gymnastics for human readers. Async applications can run `RevisionStore` on a blocking pool or extract pure [`revise::plan_revision`](../src/revise.rs) + [`tms::cascade_invalidations`](../src/tms.rs) directly around async SQL queries.
- **No automatic dependency repair:** `bunyan-revision` guarantees stale dependents are flagged deterministically via [`InvalidationEvent`](../src/tms.rs) and [`stale_dependents`](../src/query.rs). Automatically re-running builds, invalidating caches, or re-issuing API calls stays the caller's responsibility.
- **Fixed total preorder for `Authority`:** Five named ranks (`Inferred < Reported < Observed < Authoritative < Axiomatic`) cover most engineering triage cases clearly; domain-specific partial orders (e.g., *"Security overrides Ops on secrets, Ops overrides Security on routing"*) would require slot-level authority policies in a future revision.
