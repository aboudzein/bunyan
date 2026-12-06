# ADR-0001: Architecture of `bunyan-ground`

- **Status:** Accepted
- **Date:** 2026-12-06
- **Context:** Designing the fifth pillar of the `bunyan` workspace (`crates/bunyan-ground`) sitting directly upstream of `bunyan-revision`.

---

## Decisions

### 1. Stage 0 Deterministic Fast-Path Before Probabilistic Scoring
Probabilistic scorers and LLMs are expensive and prone to overconfident lexical traps (merging `checkout-prod` and `checkout-demo` because 80% of characters overlap). Placing `external_key.rs` ahead of all scoring guarantees:
- Matching `(kind, value)` keys resolve deterministically with `scorer_invoked = false`.
- Conflicting values on `exclusive` keys or mismatched concrete `EntityType`s erect permanent `Cannot-Link` walls immediately and trigger automatic cluster splits when discovered inside existing clusters.

### 2. Dual-Graph Separation (`ContextGraph` vs `AliasGraph`)
Mixing social/technical co-occurrence edges (`Alex` owns `checkout-api`) with surface alias links (`"Alex"` == `"alex-core"`) inside one untyped graph turns bad merges into irreversible transitive snowballs. Separating:
- `ContextGraph` (blocking, Jaccard, natural-log `Adamic-Adar`, disjoint-neighbor homonym guard), and
- `AliasGraph` (provenance-preserving raw mentions, signed edges, hard `Must-Link` / `Cannot-Link` sets)

keeps every merge cleanly reversible via `split_by_mentions` and `split_by_phrases`.

### 3. Calibrated 3-Way Bayes Gate + Online `ECE` Feedback
A binary link/spawn threshold forces every borderline mention into either a costly false merge (`C_FM`) or an unnecessary split (`C_FS`). Using closed-form asymmetric Bayes risk thresholds (`T_low = C_D / C_FS`, `T_high = 1 - C_D / C_FM`) with automatic 2-way collapse, coupled with Platt logit scaling calibrated online from `record_feedback()`, protects high-stakes clusters while keeping `ECE` bounded.

### 4. Pure Zero-I/O Core + Hexagonal Ports + Feature-Gated `sqlite` / `mcp`
Matching every pillar in `bunyan`:
- `default = []` depends only on `serde` and `thiserror`.
- `MentionExtractor`, `PairScorer`, `PredicateMatcher`, and `GroundStore` are pure synchronous traits.
- `sqlite` enables `SqliteGroundStore` (WAL, FKs, `schema_migrations`, `(scope, ...)` isolation).
- `mcp` enables `bunyan-ground-mcp` (6 stdio JSON-RPC 2.0 tools) and `plugin/SKILL.md`.

### 5. Decoupled `bunyan-revision` Handshake
`crates/bunyan-ground` depends **zero** crates on `bunyan-revision`. Instead, `src/handshake.rs` defines structural slot-address, grounded-claim, and topology-event types (`SlotAddress`, `GroundedClaim`, `SlotMergeEvent`, `SlotSplitEvent`, `GroundReceipt`) matching `bunyan-revision`'s slot model cleanly so downstream systems can connect both crates with a thin adapter and zero circular dependencies.

---

## Accepted Trade-Offs
- **Synchronous hexagonal ports:** Eliminates `async`/runtime bloat in core at the cost that async callers batch or run inference outside `GroundEngine::ingest`.
- **Deterministic UTC temporal engine:** Avoids shipping timezone/IANA databases in core; local timezones must normalize to UTC upstream.
- **In-cluster `PairScorer` call minimization during phrase splits:** Anchors, `Must-Link` chains, and decisive `AliasGraph` edges resolve with zero scorer calls, invoking `PairScorer` strictly on ambiguous prose mentions and explicitly surfacing middle-zone `ambiguous_mentions` instead of fabricating certainty.
