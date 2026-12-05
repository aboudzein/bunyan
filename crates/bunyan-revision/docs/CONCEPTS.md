# Epistemological & Temporal Foundations

`bunyan-revision` rests on four well-studied lines of research across symbolic AI, logic, and temporal relational databases. Just as important as the math itself is drawing an honest line between **proven mathematical theory** and **pragmatic engineering heuristics**—and documenting exactly where each assumption breaks.

---

## 1. Lineage & Core Glossary

### AGM Belief Revision (1985)
- **Primary Paper:** Carlos E. Alchourrón, Peter Gärdenfors, & David Makinson (1985), *"On the Logic of Theory Change: Partial Meet Contraction and Revision Functions"*, *Journal of Symbolic Logic*, 50(2), 510–530.
- **Core idea:** Rational belief change separates three operators on a belief set $K$:
  1. **Expansion ($K + \varphi$):** Adding a new sentence $\varphi$ without removing anything.
  2. **Contraction ($K \div \varphi$):** Giving up $\varphi$ cleanly without necessarily asserting $\neg\varphi$.
  3. **Revision ($K * \varphi$):** Incorporating $\varphi$ consistently when $\neg\varphi \in K$, connected to contraction by the **Levi Identity**:
     $$K * \varphi = (K \div \neg\varphi) + \varphi$$
- **Mapping in `bunyan-revision`:** Canonical [`SlotKey`](../src/slot.rs) identity defines when two statements collide ($\neg\varphi$ on a `Functional` slot means an incompatible overlapping value on the same `(scope, entity, attribute)`).

### Epistemic Entrenchment & Non-Prioritized Revision
- **Primary Papers:** Peter Gärdenfors & David Makinson (1988), *"Revisions of Knowledge Systems Using Epistemic Entrenchment"*, *TARK*; Sven Ove Hansson (1999), *A Textbook of Belief Dynamics* (non-prioritized revision).
- **Core idea:** Classical AGM assumes the newest assertion always wins (*"Success postulate"*). In real software and multi-source environments, an unverified rumor must **not** blindly displace a verified observation. Beliefs carry an **epistemic entrenchment preorder** ($\varphi \preceq \psi$) so weaker evidence loses (`RejectedByEntrenchment`), stronger evidence overrides, and incomparable peers trigger explicit contestation (`Contested`).
- **Mapping in `bunyan-revision`:** [`Authority`](../src/claim.rs) (`Inferred < Reported < Observed < Authoritative < Axiomatic`) plus [`ConflictRecord`](../src/claim.rs).

### Doyle Justification-Based Truth Maintenance System (JTMS, 1979)
- **Primary Paper:** Jon Doyle (1979), *"A Truth Maintenance System"*, *Artificial Intelligence*, 12(3), 231–272.
- **Core idea:** Reasoning systems do not only store beliefs; they store **justifications** linking derived conclusions, tasks, or cached artifacts back to the premises that support them. When a premise loses `IN` status (`Active`), a TMS propagates `OUT` invalidations through the dependency graph so downstream decisions do not keep executing on stale assumptions.
- **Mapping in `bunyan-revision`:** [`Dependency`](../src/claim.rs) and [`cascade_invalidations`](../src/tms.rs), emitting deterministic Outbox-ready [`InvalidationEvent`](../src/tms.rs) receipts.

### Snodgrass Bi-Temporal Relational Model (1995 / 1999)
- **Primary Work:** Richard T. Snodgrass (1995), *The TSQL2 Temporal Query Language*; Snodgrass (1999), *Developing Time-Oriented Database Applications in SQL*.
- **Core idea:** Single timestamps conflate **when a fact was true in the world** (*valid time*, $[v_{\text{from}}, v_{\text{until}})$) with **when the database believed it** (*transaction time*, $[r_{\text{at}}, s_{\text{at}})$). Separating those two orthogonal timelines lets audits answer *"what did the service believe at 10:00 AM on Tuesday about Monday's state?"* even after retroactive corrections arrive on Thursday.
- **Mapping in `bunyan-revision`:** Every [`Claim`](../src/claim.rs) tracks both `[valid_from, valid_until)` (plus original `asserted_valid_until`) and `[recorded_at, superseded_at)` queried via [`as_of_valid_time`](../src/query.rs) and [`as_of_bitemporal`](../src/query.rs).

### Bi-Temporal Agent Knowledge Graphs (Zep / Graphiti)
- **Primary Paper:** Preston Rasmussen et al. (2025), *"Zep: A Temporal Knowledge Graph Architecture for Agent Memory"* (`arXiv:2501.13956`).
- **Core idea:** Agent memories frequently invalidate older edges when facts evolve (*"service A runs in us-east-1"* -> *"migrated to eu-west-1"*). Rather than deleting outdated edges or letting embeddings contradict each other blindly, Graphiti closes the superseded edge's validity interval while preserving full temporal auditability. `bunyan-revision` generalizes that pattern with formal epistemic entrenchment, explicit conflict states, and Doyle TMS downstream cascading.

---

## 2. Established Theory vs. Engineering Choices

| Mechanism | Classification | Grounding / Rationale |
| --- | --- | --- |
| Separation of Expansion, Contraction, and Revision via Levi Identity | **Established formal theory** | AGM postulates (Alchourrón, Gärdenfors, & Makinson 1985). |
| Non-prioritized rejection when weaker evidence clashes with stronger incumbent | **Established formal theory** | Hansson (1999) non-prioritized revision + Gärdenfors & Makinson (1988) entrenchment. |
| Orthogonal valid-time vs. transaction-time intervals (`[v_from, v_until) × [r_at, s_at)`) | **Established database theory** | Snodgrass (1995/1999) bi-temporal relational model & SQL:2011 temporal tables. |
| Cycle-safe BFS invalidation cascade (`Dependency` -> `InvalidationEvent`) | **Established AI + systems pattern** | Doyle JTMS (1979) coupled with Transactional Outbox idempotency keys. |
| Five discrete [`Authority`] ranks (`Inferred..Axiomatic`) | **Engineering choice** | Total discrete preorder makes conflict arbitration deterministic without tuning arbitrary weights; real deployments can map source types onto ranks cleanly. |
| Noisy-OR corroboration $1 - (1 - c_1)(1 - c_2)$ | **Engineering heuristic** | Convenient closed-form bounded update in `[0, 1]` that rewards corroboration monotonically, **assuming source independence**. |
| `allow_equal_authority_succession` with `min_succession_gap_secs` | **Engineering policy** | Treats clearly separated sequential observations on open-ended functional slots as natural evolution while reserving `Contested` for near-simultaneous or overlapping contradictions. |

---

## 3. Where These Models Break

1. **Noisy-OR assumes independent evidence ("echo-chamber inflation"):** If Service B merely scrapes Service A and repeats `"v0.9.0"`, corroborating both claims raises confidence via $1 - (1 - c_1)(1 - c_2)$ as though two independent sensors confirmed it. Callers must deduplicate provenance or avoid double-reporting echoed copies.
2. **Slot normalization is external:** `bunyan-revision` detects contradictions **within a canonical `(scope, entity, attribute)` `SlotKey`**. If one component writes `entity = "bunyan"`, `attr = "version"` and another writes `entity = "repo:bunyan"`, `attr = "latest_release"`, those sit in different slots and will not collide unless a canonicalizer maps aliases first.
3. **Closed-world propositional scope (no general SAT/SMT theorem proving):** Full logical theories suffer exponential contraction ambiguity (*remainder sets*). Restricting contradictions to finite functional slots guarantees $O(|C_{\text{slot}}|)$ deterministic updates, at the cost that cross-slot constraints (e.g., *"region X implies regulatory zone Y"*) are modeled via `Dependency` links rather than general SAT solving.
4. **Incomparable values require human or external arbitration:** When two `Observed` claims clash on the exact same valid interval, `bunyan-revision` deliberately refuses to guess and puts both in `Contested`. Downstream consumers must check `open_conflicts` or poll `InvalidationEvent`s rather than silently assuming a winner exists.
5. **Valid-time vs. transaction-time clock skew:** Bi-temporal accuracy assumes callers pass sensible UTC timestamps for `valid_from` and `recorded_at`. Back-dating `recorded_at` out of order can confuse historical transaction-time audits if ingest pipelines lie about when a record arrived.
