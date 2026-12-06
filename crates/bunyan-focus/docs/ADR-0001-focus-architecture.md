# ADR-0001: Architecture of `bunyan-focus`

- **Status:** Accepted
- **Date:** 2026-12-06
- **Context:** Designing the sixth pillar of the `bunyan` workspace (`crates/bunyan-focus`) to coordinate discourse focus, turn routing, hierarchical task readiness, and multi-tier context packing with zero hidden I/O.

---

## Decisions

### 1. Grosz & Sidner Focus Stack + Sticky-CRP 3-Way Gate + Candidate Promotion
Naive similarity-only turn routers thrash focus whenever a user mentions a passing side-remark or overlaps two ongoing tasks. Coupling a deterministic focus stack (`push`, `pop`, `suspend`, `resume`) with Sticky-CRP stickiness `kappa`, shortlist normalization, a 3-way gate (`Attach | CreateCandidate | Abstain`), and a `CandidateFrame` reinforcement gate prevents both single-turn tangent pollution and silent misrouting.

### 2. Three Caller Modes Behind Synchronous Hexagonal Ports (`ports.rs`)
Keeping the core dependency-free (`serde` + `thiserror` only) while supporting varied host runtimes led to `TurnScorer` and `CandidateSignalExtractor` traits with three ready-to-use adapters:
- `LexicalTurnScorer`: zero-dependency Okapi `BM25` + token coverage + recency fallback (with capped zero-overlap recency so fresh timestamps never hijack unrelated topics).
- `EmbeddingTurnScorer`: caller-supplied dense vectors and/or precomputed similarity maps.
- `ClassifierTurnScorer<C>`: typed probability distribution + new-topic probability + confidence (`ClassifierScore`), fitting constrained local classifiers or structured model outputs cleanly.

### 3. `ACT-R` Cognitive Activation Projected Across Dual `Dominance` / `Precedence` DAGs
Separating hierarchical `Dominance` (`Parent -> Child`) from dependency `Precedence` (`Blocking -> Blocked`) avoids ambiguous edge semantics:
- Cycle detection enforces acyclicity independently per DAG kind and returns explicit `CycleDetected { kind, path }`.
- Unsatisfied parent-frame `Precedence` blockers cascade down `Dominance` links into `ready_steps()`.
- `ACT-R` spreading activation projects both step-level and frame-level edges onto frame nodes with logarithmic fan-effect attenuation (`S_max - ln(fan)`), preserving stack salience without flooding wide task trees.

### 4. Exact Floor-Constrained `MCKP` 4-Tier Context Packing
Rather than truncating a flat prompt chronologically (which drops suspended stack threads), `packer.rs` builds four explicit detail tiers per frame (`Tier0Micro` through `Tier3Deep`), reserves priority-ordered floor guarantees (`Active -> Pinned -> SuspendedStack`), and solves Multiple-Choice Knapsack DP over the residual token budget (`max_dp_states = 4096` for exact 1-token optimality on typical budgets, with conservative ceiling bucketing on huge budgets so `used_tokens <= budget_tokens` always holds).

### 5. Feature-Gated `sqlite` and `mcp` Adapters Inside the Same Crate
Matching sibling pillars:
- `default = []` performs zero filesystem, network, clock, or async runtime I/O.
- `sqlite` enables `SqliteFocusStore` (`WAL`, foreign keys, `schema_migrations`, `(scope, ...)` isolation).
- `mcp` enables `McpDispatcher` and `bunyan-focus-mcp` (6 stdio JSON-RPC 2.0 tools) plus `plugin/SKILL.md`.

---

## Accepted Trade-Offs
- **Ceiling bucket scaling for `budget_tokens > max_dp_states`:** Bounds DP memory and latency while guaranteeing strict `used_tokens <= budget_tokens`, sacrificing sub-bucket optimality only on multi-thousand-token frame packs.
- **Shortlist evaluation (`shortlist_size = 5`) in Sticky-CRP:** Prevents `P(new)` from collapsing when a workspace accumulates dozens of historical frames, assuming genuine attach candidates appear in the active stack top or top-5 affinity frames.
- **Snapshot JSON + indexed frame metadata in SQLite:** Keeps schema migration simple (`v1`) and validates full DAG/stack invariants atomically on load via `FocusEngine::from_snapshot`, while indexing `(scope, status, priority, pinned)` in `focus_frames` for fast SQL inspection.
