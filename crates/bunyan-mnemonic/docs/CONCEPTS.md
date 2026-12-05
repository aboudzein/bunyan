# Cognitive Science Foundations & Glossary

`bunyan-mnemonic` sits at the intersection of spaced repetition research, knowledge representation, and instructional psychology. Being honest about *which parts are established science* versus *which parts are engineering choices*—and where each model breaks—is central to keeping the crate trustworthy.

---

## 1. Glossary & Lineage

### DSR Model (Difficulty, Stability, Retrievability)
- **Origin:** Piotr Woźniak (SuperMemo SM-17/SM-18) formalized human memory around three distinct quantities rather than a single ad-hoc "ease factor."
- **Retrievability ($R \in [0, 1]$):** Instantaneous probability of recalling a concept right now.
- **Stability ($S > 0$, days):** The exact time interval after a review at which $R$ drops from $100\%$ to $90\%$.
- **Difficulty ($D \in [1, 10]$):** How fast or slowly a concept resists future stability gains and recovers after lapses.

### FSRS-5 (Free Spaced Repetition Scheduler)
- **Primary Paper:** Jarrett Ye, Jingyong Su, & Yilong Cao, *"A Stochastic Shortest Path Algorithm for Optimizing Spaced Repetition Scheduling"*, **ACM SIGKDD 2022**.
- **Specification:** Open Spaced Repetition `awesome-fsrs` / `fsrs-rs` v1.4.2 (19 parameters `w[0..=18]`, power-law decay $\text{DECAY} = -0.5$, normalization $\text{FACTOR} = 19/81$).
- **Key property:** Models the **spacing effect** and **desirable difficulty** mathematically: a successful recall when $R$ is lower (near the forgetting boundary) yields a strictly larger stability multiplier $S'_r / S$ than an effortless review when $R \approx 1$.

### Testing Effect (Retrieval Practice)
- **Primary Paper:** Henry L. Roediger III & Jeffrey D. Karpicke (2006), *"Test-Enhanced Learning: Taking Memory Tests Improves Long-Term Retention"*, *Psychological Science*, 17(3), 249–255.
- **Core finding:** Actively reconstructing an explanation from memory strengthens long-term retention significantly more than repeated passive rereading, even when total study time is held constant.

### Desirable Difficulties
- **Primary Paper:** Robert A. Bjork (1994) & Elizabeth L. Bjork / Robert A. Bjork (2011), *"Making Things Hard on Yourself, But in a Good Way"*.
- **Core finding:** Conditions that create short-term retrieval effort (spacing reviews out, interleaving related ideas, generating explanations instead of recognizing multiple choice) feel harder during practice while producing dramatically stronger durable learning.

### Mnemonic Medium
- **Primary Work:** Andy Matuschak & Michael Nielsen (2019), *"How can we develop transformative tools for thought?"* (Quantum Country).
- **Core idea:** Embedding active-recall prompts directly alongside explanatory prose turns reading from ephemeral consumption into durable internalization. Every concept in `bunyan-mnemonic` preserves [`SourceRef`](../src/concept.rs) provenance back to the reading that introduced it.

### Elaborative Interrogation
- **Primary Papers:** Michael Pressley et al. (1987); John Dunlosky et al. (2013), *"Improving Students' Learning With Effective Learning Techniques"*, *Psychological Science in the Public Interest*.
- **Core idea:** Asking *"why does this fact hold?"*, *"how does X contrast with Y?"*, and *"when does this assumption fail?"* consistently outperforms passive highlighting and rote definition drills because it forces the learner to integrate new concepts with existing schemas.

### Incremental Reading
- **Origin:** Piotr Woźniak (SuperMemo).
- **Core idea:** Large technical texts are decomposed over time into small, source-grounded conceptual units and interleaved with ongoing reviews rather than binged once and forgotten.

### Zettelkasten (Connected Atomic Notes)
- **Origin:** Niklas Luhmann (1981, *Kommunikation mit Zettelkästen*).
- **Core idea:** Value emerges from the *links between* atomic concepts rather than folder hierarchies. `ConceptLink` models `Requires`, `Solves`, `ContrastsWith`, `PartOf`, and `Extends` directly.

---

## 2. Established Science vs. Engineering Choices

| Claim or Mechanism | Status | Evidence / Rationale |
| --- | --- | --- |
| Active retrieval beats passive rereading for multi-week retention | **Established science** | Robust across decades of lab and classroom trials (Roediger & Karpicke 2006). |
| Spaced practice beats massed cramming | **Established science** | One of the most replicated effects in cognitive psychology (Cepeda et al. 2006). |
| Asking *why* / *contrast* / *failure boundary* deepens comprehension | **Established science** | Moderate-to-high utility across domains (Dunlosky et al. 2013), provided the learner has enough baseline schema. |
| Power-law forgetting curve & FSRS-5 19-parameter fit | **Empirical ML model on SRS logs** | Outperforms SM-2 log-loss across large Anki review corpora (Jarrett Ye KDD 2022), though population defaults approximate an *average* learner on atomic cards. |
| Deferring dependents when prerequisites are unready (`queue.rs`) | **Engineering heuristic** | Grounded in cognitive load / prerequisite pedagogy, while exact numeric weights (`-35.0` penalty, `0.75` readiness floor) are tunable policy choices, not universal constants. |
| `PromptStyle` rotation & `DeterministicPromptEngine` | **Engineering abstraction** | `DeterministicPromptEngine` is a transparent offline baseline; real semantic grading of free-text explanations belongs in an external LLM or human adapter implementing `RecallEvaluator`. |

---

## 3. Where These Models Break

1. **Non-atomic concepts violate FSRS assumptions:** FSRS parameters were trained on tight, single-idea prompts. Packing an entire textbook chapter into one `Concept` produces noisy self-grades because you recall part of it and forget the rest.
2. **Conceptual interference & shared reactivation:** FSRS treats each concept's stability independently. In reality, reviewing *Transactional Outbox* partially reactivates *Dual-Write Problem* and *At-Least-Once Delivery* in human memory. `bunyan-mnemonic` tracks graph prerequisites in `queue.rs`, **not** cross-node implicit stability updates (that coupling is deliberately left out until empirically calibrated).
3. **Population defaults vs. individual optimization:** `DEFAULT_WEIGHTS` fit the median Anki learner. A learner studying abstract distributed-systems proofs will diverge from vocabulary-card defaults; real deployments should periodically optimize `Parameters.weights` from `ReviewRecord` history.
4. **Elaborative interrogation requires prior anchors:** Asking a complete beginner *"why does this invariant break?"* before they hold any mental model produces frustration, not insight—which is why `Concept` requires a clear `intuition` and why `queue.rs` lowers priority when prerequisites are unready.
5. **Same-day interleaving vs. multi-day consolidation:** FSRS-5 handles `elapsed_days < 1.0` with a simple multiplicative factor (`stability_same_day`), whereas sub-hour recall dynamics actually reflect working memory rather than sleep-consolidated long-term stability.
