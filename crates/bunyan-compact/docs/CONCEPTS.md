# Concepts & Scientific Lineage of `bunyan-compact`

`bunyan-compact` builds context compression for long-horizon agents out of established empirical findings and information-theoretic bounds rather than blind recursive prose summarization. This document summarizes the underlying research, distinguishes **proven results** from **engineering heuristics**, and catalogs **where each model breaks**.

---

## 1. Established Science

### 1.1 Context Rot & Effective Window Collapse (Chroma, 2025)
Empirical evaluations across 18 frontier models (*Context Rot: How Increasing Input Tokens Impacts LLM Performance*, Chroma Research, 2025) show that reasoning reliability degrades non-monotonically well before nominal context limits. The dominant culprit is not merely length—it is **semantic distractors**: plausible, topically similar passages that are outdated, contradicted, or irrelevant to the current sub-task. Adding distracting passages lowers multi-hop accuracy even when the exact gold answer remains inside the window.

### 1.2 Positional Attention Bias (Liu et al., 2023/2024)
*Lost in the Middle: How Language Models Use Long Contexts* (TACL 2024) demonstrates a pronounced **U-shaped performance curve**: transformer models attend strongly to tokens near the **start** (primacy) and **end** (recency) of the prompt while neglecting facts buried inside the noisy middle. Placing durable constraints near the prompt head (`Frozen` / `Warm`) and dynamic cues at the prompt tail (`WakePacket`) while aggressively clearing middle `ToolOutput` clutter directly counteracts middle-window attenuation.

### 1.3 Observation Masking vs. LLM Summarization (*The Complexity Trap*, NeurIPS 2025)
JetBrains Research and TU Munich (*The Complexity Trap: Simple Observation Masking Is as Efficient as LLM Summarization for Agent Context Management*, Lindenbauer et al., NeurIPS 2025) analyzed multi-turn software-engineering agent trajectories and established two empirical facts:
- Token volume grows overwhelmingly in **tool observations** (`ToolOutput` logs, directory scans, compiler diagnostics), not reasoning steps.
- Replacing aged `ToolOutput` blocks outside a trailing window $W$ with compact placeholders (**Observation Masking**) reduces token cost by **50–57%** while matching or beating LLM-generated summaries on solve rate—and avoiding the extra summarization latency/cost.

### 1.4 Information Bottleneck & Selection vs. Generation Games (Tishby et al., 1999; 2026)
Under **Information Bottleneck** theory (Tishby, Pereira, & Bialek, 1999), an optimal compressed context $Z$ of history $H$ maximizes relevance to the downstream answer $Y$ subject to a capacity penalty:

$$\max_{p(z \mid h)} I(Z; Y) - \beta \, I(H; Z)$$

Recent formalizations (*Context Compaction Theory*, 2026) separate:
- **Selection Games:** choosing an exact subset $S \subseteq H$ under a hard token budget $B$ (a **0/1 Knapsack** over item utilities $V(x)$ and token weights $\text{tok}(x)$).
- **Generation Games:** synthesizing free-form prose summaries, which carry strictly higher distortion risk whenever exact invariants must survive intact.

### 1.5 Data Processing Inequality & Summary Drift (Cover & Thomas, 2006)
Repeated lossy transformations form a Markov chain $H \to Z_1 \to Z_2 \to \dots \to Z_g$ obeying the **Data Processing Inequality**:

$$I(H; Y) \ge I(Z_1; Y) \ge I(Z_2; Y) \ge \dots \ge I(Z_g; Y)$$

Equality holds only when $Z_{k}$ is a lossless sufficient statistic for $Y$—which prose LLM summaries are not. Re-summarizing prior summaries accelerates irreversible loss of version tags, edge constraints, and provenance. Hence `bunyan-compact` enforces `summary_generation == 0` in [`validate_anti_drift`](../src/checkpoint.rs) and compiles checkpoints directly from persistent records instead of feeding summaries back into summaries.

### 1.6 Virtual Context Paging (MemGPT, Packer et al., 2023)
*MemGPT: Towards LLMs as Operating Systems* treats the active prompt window like **RAM** and persistent storage as **disk**, giving the agent explicit control to swap evicted state back in on demand (`page_in`) via compact inline references (`DiskPointer`) verified by SHA-256 content digests.

### 1.7 Token-Level Perplexity Pruning Contrast (LLMLingua, Jiang et al., 2023)
Perplexity-based token dropping (`LLMLingua`) compresses generic prose by deleting low-information tokens under a small scoring LM. In engineering contexts, however, punctuation, variable suffixes, exit codes, and negations (`not`, `!=`, `<=`) often have atypical perplexity yet carry critical semantics. `bunyan-compact` favors **structural masking + exact item selection + lossless `page_in`** over intra-line token deletion.

---

## 2. Engineering Heuristics vs. Exact Math

| Component | Exact Guarantee | Engineering Heuristic / Choice |
| --- | --- | --- |
| **Stage A Token Conservation** | `tokens_after + saved_masking + saved_epistemic == tokens_before` | Default window $W = 10$ turns and minimum length `200` tokens. |
| **Epistemic Factor $E(x)$** | `Superseded`, `Retracted`, `StaleDependent` strictly earn `0.0` (zero survivors). | `Contested` boost `1.2` + `structural_recency_floor = 0.75` keep open conflicts and early invariants pinned ahead of routine chatter. |
| **0/1 Knapsack** | Modified Density-Greedy is provably $\ge \frac{1}{2}$ OPT in $O(n \log n)$ and strictly enforces $\sum \text{tok} \le B$. | Heuristic weights (`SystemRule = 3.0` down to `ToolOutput = 0.5`) and `half_life_turns = 12` tune priority ordering. |
| **KV-Cache Economics** | Exact token billing identity + analytical break-even horizon $K^* = \frac{(\alpha - 1) T_{\text{comp}}}{T_{\text{curr}} - T_{\text{comp}}}$. | Default provider pricing (`$3/M`, `1.25x` write, `0.10x` read, `300s` TTL) and `min_economic_gain_margin = 5%`. |
| **Token Counter** | Deterministic dependency-free `chars.div_ceil(4)` fallback. | Callers should pass exact `.with_tokens(n)` counts from their target model's tokenizer when budgets are tight. |

---

## 3. Where Each Model Breaks (Honest Limits)

1. **Missing Upstream Epistemic Transitions:** If an application reverses an architectural choice without marking the old items `Superseded` or `StaleDependent` (for example via `bunyan-revision` invalidation events), Stage A keeps both active and falls back to recency/task scoring.
2. **Oversized Pin Saturation:** If a caller tags thousands of tokens as `SystemRule`, `Contested`, or inside `last_k_turns` exceeding `target_token_budget`, the strict budget invariant forces overflow pins into `dropped_pinned` (prioritizing `SystemRule > Contested > ExplicitPin > RecentTurnWindow`).
3. **Host CLI `--resume` Opacity:** When driving an external CLI (`claude --resume`) that owns its internal message log, a library cannot surgically rewrite middle turns *inside* an active session without breaking its KV prefix. `bunyan-compact` explicitly separates what is possible *mid-session* (MCP tool boundary truncation + tail cues) from **cold-reset checkpoint handoffs** starting a clean session at TTL or economic break-even boundaries.
4. **Heuristic Token Estimation:** Character-divided-by-four (`chars / 4`) under-estimates dense minified JSON or non-Latin UTF-8 tokens and over-estimates whitespace-heavy tables. Supply exact model counts via `ContextItem::with_tokens` whenever sub-5% budget precision matters.
5. **No Exact Semantic Deduplication:** Two identical-meaning messages phrased differently without shared belief slots or `DiskPointer`s are scored independently.
