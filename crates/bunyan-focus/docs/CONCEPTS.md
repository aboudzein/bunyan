# Concepts, Mathematical Foundations, and Failure Modes in `bunyan-focus`

Long-horizon chat and task agents rarely fail because they forget how to reason—they fail because **thread discipline collapses**. Users interleave projects (`"Release v2"`), urgent interruptions (`"Hotfix Latency Bug"`), casual one-off tangents (`"Weekly Budget Review"`), and stalled dependencies across hundreds of turns. Without an explicit working-memory model, flat prompt compaction evicts suspended goals while naive similarity routing thrashes between topics on every noisy remark.

`bunyan-focus` unifies five classical cognitive and combinatorial models into a pure zero-I/O Rust core:

---

## 1. Grosz & Sidner Discourse Focus Stack (1986)

Building on **Grosz & Sidner (1986)** (*Attention, Intentions, and the Structure of Discourse*), discourse separates into:
- **Linguistic structure** (incoming turns),
- **Intentional structure** (hierarchical task goals and precedence relations), and
- **Attentional state** (the **focus stack** tracking which goal currently holds foreground focus).

Stack transitions preserve interrupted work cleanly:
- `push_focus(frame)`: marks the previous active top `Suspended`, pushes `frame` to the top, and marks it `Active`.
- `pop_focus(target_status)`: sets the finished top frame to `Completed` / `Suspended` / `Archived` and automatically restores the underlying frame to `Active`.
- `suspend_frame` / `resume_frame`: allow non-destructive context switching without losing turn history or steps.

---

## 2. Sticky-CRP Turn Routing & Candidate Promotion

Inspired by **Fox et al. (2011)** (Sticky HDP-HMM) and **Adams & MacKay (2007)** (Bayesian online change-point detection), `bunyan-focus` models turn attachment with a **Sticky Chinese Restaurant Process (`Sticky-CRP`)**:

- Each active shortlisted frame $i$ carries sublinear effective turn mass $m_i = 1 + \ln(1 + \text{turns}_i)$, stickiness bonus $\kappa$ when $i = f_{\text{curr}}$ (top of stack), and return bonus $\gamma_{\text{stack}}$ when suspended on the stack:
  $$\pi_i = m_i + \kappa \, \mathbb{I}[i = f_{\text{curr}}] + \gamma_{\text{stack}} \, \mathbb{I}[i \in \text{stack} \setminus \{f_{\text{curr}}\}]$$
- A hypothetical new topic carries concentration prior $\pi_{\text{new}} = \alpha \cdot c_{\text{cue}}$ (boosted when explicit phrases like `"by the way"` or `"new topic"` appear, and damped on vague pronoun turns).
- Given turn-to-frame affinity $s_i \in [0, 1]$ (`BM25`+recency, dense cosine embedding, or typed classifier probability) and novelty baseline $s_0$:
  $$P(f_i \mid x) \propto \pi_i \exp(\lambda s_i), \qquad P(\text{new} \mid x) \propto \pi_{\text{new}} \exp(\lambda s_0)$$

### 3-Way Gate & Candidate Promotion
1. **Attach:** If $\max_i P(f_i) \ge \tau_{\text{attach}}$, lead margin $P(f_{(1)}) - P(f_{(2)}) \ge \Delta_{\min}$, and $P(f_{(1)}) \ge P(\text{new})$, attach the turn (pushing onto the stack only if $f_{(1)} \neq f_{\text{curr}}$).
2. **CreateCandidate:** If $P(\text{new}) \ge \tau_{\text{new}}$ and $P(\text{new}) > \max_i P(f_i)$ with sufficient content tokens, create or reinforce a provisional `CandidateFrame`. Only when `reinforcements >= promotion_threshold` (default `2`) does the candidate materialize as a full `FocusFrame` and push onto the stack—eliminating single-turn tangent pollution.
3. **Abstain:** Otherwise, emit `Abstain` with top competing candidates and a diagnostic reason rather than guessing silently.

---

## 3. `ACT-R` Cognitive Activation (Anderson & Lebiere 1998; Anderson et al. 2004)

Working-memory salience combines **base-level decay** from rehearsal history with **spreading activation** from live stack sources:

$$B_i(t) = \ln\!\left(\sum_{k=1}^{n_i} \max(t - t_{i,k},\, t_{\min})^{-d}\right)$$

$$S_{ji} = \max\bigl(0,\, S_{\max} - \ln(\max(\text{fan}_j, 1))\bigr) \cdot w_{\text{kind}} \cdot w_{\text{edge}}$$

$$A_i(t) = B_i(t) + \sum_{j \in \text{stack}} W_j \, S_{ji}$$

- Classical ACT-R exponent $d = 0.5$ produces smooth power-law forgetting while rewarding frequent/recent rehearsals.
- The **fan effect** $\ln(\text{fan}_j)$ attenuates spread when a parent frame links to many sub-frames, preventing noisy hubs from flooding every sibling.

---

## 4. Dual Task DAG (`Precedence` + `Dominance`)

Modeled after **Grosz & Sidner (1986)** *satisfaction-precedence* and *dominance*:
- **`Precedence` (`Blocking -> Blocked`):** Supports both step-to-step (`s1 -> s2`) and frame-to-frame/step blockers. Parent-frame blockers automatically propagate down `Dominance` links so child steps cannot falsely appear ready while a prerequisite milestone is unfinished.
- **`Dominance` (`Parent -> Child`):** Decomposes high-level initiatives into sub-frames, validates acyclicity via Kahn + path reconstruction (`CycleDetected`), and computes weighted progress bottom-up:
  $$\text{progress}(f) = \frac{\sum_{s \in \text{Done}(f)} w_s + \sum_{c \in \text{Children}(f)} (e_{fc} \cdot p_c) \cdot \text{progress}(c)}{\sum_{s \notin \text{Skipped}(f)} w_s + \sum_{c \in \text{Children}(f)} (e_{fc} \cdot p_c)}$$

---

## 5. Multiple-Choice Knapsack (`MCKP`) 4-Tier Context Packing

Standard **MCKP** (**Sinha & Zoltners 1979**; **Kellerer, Pferschy & Pisinger 2004**) allocates a tight token budget $B$ across active and background threads without dropping critical state:

- Each frame $i$ provides 4 monotonically richer tiers $k \in \{0, 1, 2, 3\}$ (`Tier0Micro`, `Tier1Summary`, `Tier2Plan`, `Tier3Deep`) with deterministic token cost $c_{i,k}$ and concave utility $u_{i,k} = \text{salience}_i \cdot g_k$.
- **Floor Reservation Pass:** Guarantees `active_min_tier` (`Tier1Summary`) for the top-of-stack frame, `pinned_min_tier` (`Tier1Summary`) for pinned frames, and `suspended_stack_min_tier` (`Tier0Micro`) for paused stack frames (gracefully degrading to `Tier0Micro` only if `B` is tiny).
- **Exact Dynamic Program:** Over residual capacity $B_{\text{rem}}$, maximizes $\sum_i u_{i, k_i}$ subject to choosing at most one tier per frame and $\sum_i c_{i, k_i} \le B$.

---

## 6. Honest Failure Boundaries

1. **Zero-I/O lexical baseline (`LexicalTurnScorer`):** Okapi `BM25` + coverage matches explicit lexical overlap and keyword variations cleanly, but cannot resolve pure synonyms with zero shared words (e.g., `"canary latency spike"` vs `"checkout slow"` without shared terms) unless the caller plugs in `EmbeddingTurnScorer` or `ClassifierTurnScorer`.
2. **Minimum candidate surface:** Because candidate promotion requires `promotion_threshold` turns (`2` by default), a deliberate genuine topic shift stated only once sits in `CandidateFrame` until either a follow-up turn reinforces it or the caller calls `promote_candidate` directly.
3. **Token estimation:** Built-in deterministic token estimates (`ceil(words * 4 / 3)`) guarantee zero external tokenizer dependencies; exact model BPE token counts may vary by ~5–10% on code-heavy payloads unless callers leave headroom in `budget_tokens`.
4. **Synchronous core:** `FocusEngine` intentionally avoids async traits; callers wrapping remote embedding/LLM classifiers pre-score turns asynchronously and pass scores into `EmbeddingTurnScorer` or `ClassifierTurnScorer`.

---

## Key Citations

- Grosz, B. J., & Sidner, C. L. (1986). *Attention, Intentions, and the Structure of Discourse*. Computational Linguistics, 12(3), 175–204.
- Fox, E. B., Sudderth, E. B., Jordan, M. I., & Willsky, A. S. (2011). *A Sticky HDP-HMM with Application to Speaker Diarization*. Annals of Applied Statistics, 5(2A), 1020–1056.
- Adams, R. P., & MacKay, D. J. C. (2007). *Bayesian Online Changepoint Detection*. arXiv:0710.3742.
- Anderson, J. R., & Lebiere, C. (1998). *The Atomic Components of Thought*. Lawrence Erlbaum Associates.
- Anderson, J. R., Bothell, D., Byrne, M. D., Douglass, S., Lebiere, C., & Qin, Y. (2004). *An Integrated Theory of the Mind*. Psychological Review, 111(4), 1036–1060.
- Sinha, P., & Zoltners, A. A. (1979). *The Multiple-Choice Knapsack Problem*. Operations Research, 27(3), 503–515.
- Kellerer, H., Pferschy, U., & Pisinger, D. (2004). *Knapsack Problems*. Springer.
- Robertson, S., & Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond*. Foundations and Trends in Information Retrieval, 3(4), 333–389.
