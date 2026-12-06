# Concepts, Mathematical Foundations, and Failure Modes in `bunyan-ground`

Upstream of belief revision sits a quiet semantic trap: an LLM extractor reads messy logs, tickets, and chat threads and produces prose triples like `("Alex", "migrated off", "AWS", "yesterday")` or `("checkout service", "runs on", "demo cluster")`. Before [`bunyan-revision`](../../bunyan-revision) can detect contradictions or supersede stale values inside canonical claim slots, every assertion needs four invariants enforced:

1. **Deterministic external identity & type guards** (`Stage 0 ExternalKey`),
2. **Graph-informed homonym disambiguation & calibrated 3-way risk gating**,
3. **Reversible clustering (`Must-Link` / `Cannot-Link` / `SlotSplitEvent`)**, and
4. **Canonicalized predicates (`EDC`), polarity filtering, and deterministic UTC intervals**.

---

## 1. Stage 0 Deterministic Fast-Path (`ExternalKey` + `EntityType`)

Probabilistic entity resolution should **never** run when structured identity keys are already known. When two mentions inside `ScopeId` share an identical normalized `(kind, value)` key (for instance, `github_repo:org/checkout-api`) and compatible `EntityType`, Stage 0 emits an immediate `Must-Link` with zero `PairScorer` calls (`scorer_invoked = false`).

Conversely:
- Differing values on an **exclusive** key (`deploy_env:production` vs `deploy_env:demo`), or
- Incompatible concrete `EntityType`s (`Person` vs `Service`),

emit an immediate permanent `Cannot-Link` wall. If a newly ingested key exposes a contradiction inside an already merged cluster, `detect_internal_cluster_conflict()` automatically triggers a reversible cluster split + permanent `Cannot-Link` wall.

---

## 2. Dual-Graph Collective Entity Resolution

Inspired by **Bhattacharya & Getoor (2007)** collective entity resolution and **Adamic & Adar (2003)** neighbor weighting, `bunyan-ground` separates knowledge into two distinct graphs:

1. **`ContextGraph`** (scoped undirected entity/neighbor co-occurrence graph):
   - **Neighborhood Jaccard:**
     $$\operatorname{Jaccard}(A, B) = \frac{|A \cap B|}{|A \cup B|}$$
   - **Natural-log Adamic-Adar** (down-weighting noisy high-degree hubs like `#general`):
     $$\operatorname{AA}(A, B) = \sum_{z \in A \cap B} \frac{1}{\ln(\max(\deg(z), 2))}$$
   - **Monotonic normalization & blended score:**
     $$\operatorname{AA}_{\text{norm}} = 1 - e^{-\operatorname{AA}}, \qquad s_{\text{blend}} = \alpha \, s_{\text{text}} + (1 - \alpha) \, s_{\text{graph}}$$
     When both neighborhoods are non-empty and share **zero** common neighbors, a homonym penalty reduces $s_{\text{blend}}$ so identical names on disjoint teams do not false-merge.

2. **`AliasGraph`** (provenance-preserving mention cluster graph):
   Stores every raw `Mention`, its cluster assignment `MentionId -> EntityId`, signed edge weights, and hard `Must-Link` / `Cannot-Link` sets so merges can always be audited and reversed.

---

## 3. Calibrated 3-Way Bayes Risk Gate & Online `ECE`

Following **Fellegi & Sunter (1969)** likelihood-ratio linkage extended with a deferral option under asymmetric error costs ($C_{FM}$ false merge, $C_{FS}$ false split, $C_D$ defer):

- $\mathbb{E}[\text{Risk}(\text{Link}) \mid p] = (1 - p)\, C_{FM}$
- $\mathbb{E}[\text{Risk}(\text{Defer}) \mid p] = C_D$
- $\mathbb{E}[\text{Risk}(\text{Spawn}) \mid p] = p\, C_{FS}$

Minimizing expected Bayes risk gives exact closed-form cutoffs:

$$T_{\text{low}} = \frac{C_D}{C_{FS}}, \qquad T_{\text{high}} = 1 - \frac{C_D}{C_{FM}}$$

- If $p \le T_{\text{low}}$, pick **`SpawnNew`**.
- If $p \ge T_{\text{high}}$, pick **`Link`**.
- If $T_{\text{low}} < p < T_{\text{high}}$, pick **`Defer`** (materialize a provisional cluster rather than corrupting an established entity).
- When $T_{\text{low}} \ge T_{\text{high}}$ (deferring is costlier than deciding), the gate collapses algebraically into the exact 2-way threshold $T^* = \frac{C_{FM}}{C_{FM} + C_{FS}}$.

`CalibrationState` tracks 10-bin **Expected Calibration Error (`ECE`)**

$$\operatorname{ECE} = \sum_{b=1}^{10} \frac{|B_b|}{N} \, \left|\operatorname{acc}(B_b) - \operatorname{conf}(B_b)\right|$$

and updates Platt logit scaling $(T, b)$ plus error-cost multipliers online whenever `record_feedback()` arrives.

---

## 4. Reversible Correlation Clustering (`Must-Link` / `Cannot-Link`)

Building on **Bansal, Blum & Chawla (2004)**, **Wagstaff et al. (2001)**, **Ailon, Charikar & Newman (2008)**, and **Gruenheid, Dong & Srivastava (2014)**, clusters minimize signed disagreement cost:

$$\operatorname{Cost}(C) = \sum_{w > 0,\, C(u) \neq C(v)} w + \sum_{w < 0,\, C(u) = C(v)} |w|$$

subject to hard `Must-Link` and permanent `Cannot-Link` axioms. Calling `split_by_phrases(keep_phrases, split_phrases)`:
1. Grounds phrase anchors and `Must-Link` companions inside the cluster directly (`0` scorer calls).
2. Partitions mentions with decisive signed `AliasGraph` edges (`0` scorer calls).
3. Invokes `PairScorer` **only** on remaining un-scored prose mentions, routing uncertain middle items to `ambiguous_mentions` via the 3-way Bayes gate.
4. Injects permanent `Cannot-Link` walls across every `(retained, moved)` pair and `(source_entity, new_entity)`, emitting a typed `SlotSplitEvent`.

---

## 5. `EDC` Predicate Alignment, Polarity Gate, & UTC / Allen Temporal Grounding

Following **Vashishth et al. (2018)** (`CESI`) and **Zhang & Soh (2024)** (`EDC`), every open predicate runs through **Extract -> Define -> Canonicalize**:

$$S_{\text{pred}} = 0.6 \cdot s_{\text{sem}} + 0.4 \cdot \operatorname{compat}_{\text{dom}}$$

Matched predicates inherit their locked `Cardinality` (`Functional` vs `SetValued`) from the scope's `AttributeRegistry`; incompatible domain types guard against mis-mapping infrastructure attributes onto people. Before emitting any `GroundedClaim`:
- `Polarity::Speculate` is filtered out cleanly into `filtered_speculations`,
- `Polarity::Retract` becomes `ClaimAction::Retract`,
- `RawTemporalExpr` phrases anchor deterministically to UTC half-open intervals `[start, end)` (`86_400 s/day`), supporting all **13 mutually exclusive Allen (1983) interval relations** (`Before`, `After`, `Meets`, `MetBy`, `Overlaps`, `OverlappedBy`, `Starts`, `StartedBy`, `During`, `Contains`, `Finishes`, `FinishedBy`, `Equals`) where adjacent windows (`Meets`) have strictly zero overlap.

---

## 6. Verified Citations

1. Fellegi, I. P., & Sunter, A. B. (1969). *A Theory for Record Linkage.* JASA, 64(328), 1183–1210.
2. Bhattacharya, I., & Getoor, L. (2007). *Collective Entity Resolution in Relational Data.* ACM TKDD, 1(1), Article 5.
3. Adamic, L. A., & Adar, E. (2003). *Friends and Neighbors on the Web.* Social Networks, 25(3), 211–230.
4. Vashishth, S., Jain, P., & Talukdar, P. (2018). *CESI: Canonicalizing Open Knowledge Bases using Embeddings and Side Information.* WWW '18, 1317–1327.
5. Zhang, B., & Soh, H. (2024). *Extract, Define, Canonicalize: An LLM-based Framework for Knowledge Graph Construction (EDC).* EMNLP 2024, 9820–9836.
6. Bansal, N., Blum, A., & Chawla, S. (2004). *Correlation Clustering.* Machine Learning, 56(1–3), 89–113.
7. Ailon, N., Charikar, M., & Newman, A. (2008). *Aggregating Inconsistent Information: Ranking and Clustering.* JACM, 55(5), Article 23.
8. Wagstaff, K., Cardie, C., Rogers, S., & Schrödl, S. (2001). *Constrained K-means Clustering with Background Knowledge.* ICML 2001, 577–584.
9. Gruenheid, A., Dong, X. L., & Srivastava, D. (2014). *Incremental Record Linkage.* PVLDB, 7(9), 697–708.
10. Allen, J. F. (1983). *Maintaining Knowledge about Temporal Intervals.* CACM, 26(11), 832–843.
11. Pustejovsky, J., et al. (2003). *TimeML: Robust Specification of Event and Temporal Expressions in Text.* AAAI Spring Symposium.
12. Strötgen, J., & Gertz, M. (2010). *HeidelTime: High Quality Rule-Based Extraction and Normalization of Temporal Expressions.* SemEval-2010, 321–324.
13. Chang, A. X., & Manning, C. D. (2012). *SUTime: A Library for Recognizing and Normalizing Time Expressions.* LREC 2012, 3735–3740.
14. Chhikara, P., et al. (2025). *Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory.* arXiv:2504.19413.
15. Rasmussen, P., et al. (2025). *Zep: A Temporal Knowledge Graph Architecture for Agent Memory.* arXiv:2501.13956.
16. Gutiérrez, B. J., et al. (2024 / 2025). *HippoRAG* (NeurIPS 2024, arXiv:2405.14831) & *HippoRAG 2* (ICML 2025, arXiv:2502.14802).

---

## 7. Honest Failure Boundaries

Where `bunyan-ground` stops holding without external assistance:

- **Offline lexical ports cannot understand unseen metaphors or cross-language synonyms:** `LexicalPairScorer` and `LexicalPredicateMatcher` cover offline token, trigram, environment-clash, and alias overlap; production semantic paraphrase matching relies on callers injecting embedding or model adapters behind `PairScorer` and `PredicateMatcher`.
- **Uncontextualized cold-start pronouns:** An isolated pronoun (`"it"`, `"that team"`) with zero context neighbors and zero `ExternalKey`s defaults safely to `Defer` (or `SpawnNew` provisional) until surrounding coreference supplies anchors.
- **Timezone assumptions on naive dates:** All date-only phrases (`"yesterday"`, `"last Tuesday"`) resolve in **UTC**; callers working in local calendars must anchor wall times to UTC before ingestion.
- **Downstream handoff boundary:** `SlotMergeEvent` and `SlotSplitEvent` emit exact affected slot addresses and claim IDs, while actual belief-revision replay lives inside downstream stores (such as `bunyan-revision`).
