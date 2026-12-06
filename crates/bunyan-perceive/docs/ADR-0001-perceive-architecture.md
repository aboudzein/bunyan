# ADR-0001: Architecture of `bunyan-perceive`

- **Status:** Accepted
- **Date:** 2026-12-06
- **Context:** Designing the seventh pillar of the `bunyan` workspace (`crates/bunyan-perceive`) as a zero-I/O perception layer connecting compact constrained local models (`~1 GB` GGUF) cleanly to `bunyan-ground`, `bunyan-focus`, `bunyan-wake`, and `bunyan-provenance`.

---

## Decisions

### 1. Sans-I/O `Prepare -> Call Model -> Verify` Split
Embedding HTTP clients, `llama.cpp` FFI, or async runtimes inside the core library would lock callers to one inference backend and complicate deterministic testing. Splitting `PerceptionEngine` into pure synchronous `prepare(envelope, open_proposals) -> LiftRequest` and `verify_and_finalize(envelope, raw_model_output, margin_signal) -> PerceptionDecision` (plus an optional `PerceptionModel` trait for callers wanting single-call `perceive_with`) preserves strict zero hidden I/O while integrating identically with local CUDA servers, MLX, WebGPU, or cloud endpoints.

### 2. Wire `track_b` Before `track_a` & Single-Source-of-Truth Schema/GBNF
Ordering `track_b` (`social_tone`, `summary_notes`) ahead of `track_a` (`dialogue_act`, `modality`, `polarity`, `should_mutate_belief`, `claims`) forces autoregressive decoding to articulate social sarcasm/banter before committing to belief mutation. Generating `CandidateLift`, `export_json_schema()`, and `export_gbnf_grammar()` from one canonical set of variant slices guarantees schema and grammar never diverge.

### 3. Decision-Token Margins Over Sequence-Mean Logprobs
Because empirical `v0` runs proved whole-sequence `seq_conf` saturates under GBNF syntax forcing (`AUROC 0.391`), `calibration.rs` isolates Track A decision tokens (`dialogue_act`, `modality`, `polarity`, `should_mutate_belief`), surfaces an explicit `diagnose_sequence_saturation()` check, and drives online Platt scaling + split-conformal risk cutoffs + the 3-way Bayes cascade (`AcceptLocal | Escalate | Abstain`) strictly off decision-token probabilities and margins (`AUROC 0.720–0.802`).

### 4. Strict Mutation Gate + Unconditional Track B + Decoupled 4-Way Fan-Out
Even when setting `should_mutate_belief: false`, `1.7B` models still emit `claims[]` on `95%` of trap messages. `gate.rs` unconditionally suppresses `claims[]` whenever the mutation flag, dialogue act, modality, open-proposal prerequisite, non-literal tone, pronoun resolution, or UTF-8 byte span fails — and clears `fan_out.ground.raw_claims` unless `CascadeAction::AcceptLocal` holds. Simultaneously, `SocialSignal` guarantees raw text and Track B context survive for episodic recall. All four handoff types (`GroundHandoff`, `FocusHandoff`, `WakeHandoff`, `ProvenanceHandoff`) are plain serializable structs with zero cross-crate Cargo dependencies.

### 5. Feature-Gated `sqlite` and `mcp` Adapters Inside the Same Crate
Matching sibling Bunyan pillars:
- `default = []` performs zero filesystem, network, clock, or async runtime I/O.
- `sqlite` enables `SqlitePerceptionStore` (`WAL`, foreign keys, `schema_migrations`, `(scope, ...)` isolation).
- `mcp` enables `McpDispatcher` and `bunyan-perceive-mcp` (6 stdio JSON-RPC 2.0 tools) plus `plugin/SKILL.md`.

---

## Accepted Trade-Offs
- **`serde_json` kept in default dependencies:** Parsing untrusted model strings and exporting Draft 2020-12 JSON Schema inside the zero-I/O core requires in-memory JSON support (`serde_json` uses zero filesystem/network I/O).
- **Exact Arabic normalization restricted to orthographic variants:** `span.rs` folds Alef, Teh Marbuta, Alef Maksura, tatweel, and harakat while tracking exact UTF-8 byte slices; dialectal lexical synonyms are handled downstream by `bunyan-ground` rather than fuzzy byte matching.
- **Snapshot-bounded decision history (`max_decisions_in_snapshot = 512`):** Bounds SQLite snapshot size while keeping recent `DecisionId`s available for online `record_outcome` Platt updates.
