# Attention, Salience, and Value-of-Computation Foundations

`bunyan-wake` unifies four research threads spanning neuroscience, control theory, decision-theoretic metareasoning, and distributed systems—while explicitly separating **established formal theory** from **practical engineering heuristics** and documenting where each assumption fails.

---

## 1. Lineage & Core Glossary

### Salience Network Gating (Neuroscience, 2010)
- **Primary Paper:** Vinod Menon & Lucina Q. Uddin (2010), *"Saliency, switching, attention and control: a network model of insula function"*, *Brain Structure & Function*, 214, 655–667.
- **Core idea:** Human executive control (the central executive network) is metabolically expensive to keep continuously engaged. The **Salience Network** (anterior insula + dorsal anterior cingulate cortex) acts as a continuous low-cost filter that evaluates incoming sensory and interoceptive stimuli, suppresses routine background noise, and gates when the costly executive network takes over.
- **Mapping in `bunyan-wake`:** The 3-tier cascade separates deterministic metadata filtering (**Tier 0**, `< 1 ms`, zero models) from optional fast System-1 triage (**Tier 1**, [`SignalClassifier`](../src/cascade.rs) returning typed `Choice` + `Score` + `Noul`) and full reasoning turns (**Tier 2**, minted [`WakeLease`](../src/lease.rs)).

### Event-Triggered Control (Control Theory, 2002 / 2007)
- **Primary Papers:** Karl Johan Åström & Bo Bernhardsson (2002), *"Comparison of Riemann and Lebesgue sampling for first order stochastic systems"*, *IEEE CDC*; Paulo Tabuada (2007), *"Event-Triggered Real-Time Scheduling of Stabilizing Control Tasks"*, *IEEE Transactions on Automatic Control*, 52(9), 1680–1685.
- **Core idea:** Periodic polling (*time-triggered sampling*, or fixed cron loops) wakes the controller at constant intervals even when nothing changed, wasting bandwidth and computation—while still lagging behind sudden disturbances between ticks. **Event-triggered control** (Lebesgue sampling) triggers actuation **only when an error or accumulated deviation crosses a state-dependent threshold**, achieving equal or tighter bounds with dramatically fewer activations.
- **Mapping in `bunyan-wake`:** Unchanged timer ticks drop immediately at Tier 0, while fragmented daytime messages integrate inside [`PendingBucket`](../src/bucket.rs) using **Lapicque's (1907) Leaky Integrate-and-Fire** dynamics until crossing the adaptive Value-of-Computation threshold.

### Value of Computation (VoC) & Value of Information (VoI) (AI, 1987–1991)
- **Primary Papers:** Eric J. Horvitz (1987), *"Reasoning about beliefs and actions under computational resource constraints"*, *UAI*; Horvitz (1989), *"Rational Metareasoning and Compilation for Optimizing Decisions Under Bounded Resources"*; Stuart J. Russell & Eric Wefald (1989, 1991), *Principles of Metareasoning* / *Do the Right Thing: Studies in Limited Rationality* (MIT Press).
- **Core idea:** Deliberation is itself an action with a **cost** (`WakeCost`) and an **opportunity value** (`DelayLoss` avoided by acting sooner). A rational bounded agent computes **Net Value of Computation**:
  $$\text{NetValue} = p \cdot \text{DelayLoss}(V, \Delta t, \tau) - \text{WakeCost}$$
  and invokes the full reasoning engine strictly when $\text{NetValue} \ge 0$ (plus any calibrated offset $\theta_{\text{eff}}$).
- **Mapping in `bunyan-wake`:** [`voc.rs`](../src/voc.rs) computes exact exponential cost of delay $V(1 - e^{-\Delta t / \tau})$ against live room bloat, quadratic wake congestion, quiet-hours disruption, and warm prompt-cache savings.

### Online Beta-Bernoulli Calibration & Asymmetric Loss
- **Core idea:** Static wake thresholds either drown users in noisy pollers or silently starve critical alerts. Treating each `(ScopeId, SourceKey)`'s true action rate as an unknown Bernoulli parameter with a conjugate $\text{Beta}(\alpha_0, \beta_0)$ prior yields an analytic closed-form posterior mean after every closed-loop `AckActed` or `AckNoReply`. Coupling that rate with **asymmetric loss** ($\lambda_{\text{FN}} \gg \lambda_{\text{FP}}$) ensures false negatives (*missed urgency*) pull sensitivity back up five times faster than false alarms (*no reply*) damp it down, backed by a hard minimum-stakes safety floor.

---

## 2. Established Theory vs. Engineering Choices

| Mechanism | Classification | Grounding / Rationale |
| --- | --- | --- |
| Tiered filtering before executive compute (Salience Network) | **Established cognitive & systems principle** | Menon & Uddin (2010); cascades eliminate redundant Tier 2 calls before model dispatch. |
| Event-triggered activation over fixed periodic polling | **Established control theory** | Åström & Bernhardsson (2002); Tabuada (2007). |
| Metareasoning via expected delay loss minus wake cost (`VoC`) | **Established decision theory** | Horvitz (1987/1989); Russell & Wefald (1989/1991). |
| Conjugate Beta-Bernoulli posterior mean for online action rate | **Established Bayesian statistics** | Closed-form shrinkage strictly bounded inside `(0, 1)` under arbitrary counts. |
| Leased state machine (`Pending -> Claimed -> Completed`) + deterministic `IdempotencyKey` | **Established distributed systems pattern** | Fencing by lease expiration + idempotent replay prevent crash loss and duplicate execution. |
| Category utility weights (`[0, 1.5, 5, 12, 30]`) and quadratic congestion exponent `2` | **Engineering heuristic** | Expresses relative stakes and steep wake-storm damping cleanly; deployments should tune weights per domain. |
| Leaky Integrate-and-Fire coalescing + `900s` max-wait ceiling | **Engineering heuristic** | Groups conversational bursts (`"hey"`, `"quick question"`, ...) while bounding worst-case latency when senders stop typing early. |
| Minimum-stakes safety floor (`V >= 15.0 -> p >= 0.50, theta <= 0`) | **Safety guardrail** | Prevents repeated routine `NO_REPLY` polls from muting a rare high-stakes incident arriving from the same channel. |

---

## 3. Where These Models Break

Every model in `bunyan-wake` relies on assumptions that can fail in production if ignored:

1. **Cold start on brand-new sources:** Before a source accumulates outcomes, `bunyan-wake` trusts the Tier 0/Tier 1 prior $p_{\text{cls}}$ anchored with `prior_strength = 4.0`. If an untrusted external mailing list spoofs urgency headers or lacks `List-Unsubscribe`, its first couple of wakes may trigger false alarms until `NO_REPLY` feedback pulls its posterior down (mitigated by pairing Tier 1 classifiers with sender authentication).
2. **Unexpected urgency disguised inside casual channels:** If a VIP or colleague normally drops casual social chatter on a source that gets calibrated down (`p` drops after several `NO_REPLY` cycles), a sudden subtle message *without* VIP/deadline/Tier-1 emergency markers (`"btw, production DB disk is at 99%"`) will inherit the source's damped prior unless either (a) Tier 1 inspects the text or (b) the caller flags `AckMissedUrgency` afterward.
3. **Silent false negatives (missing feedback loop):** `AckNoReply` is observed automatically whenever a wake runs and does nothing. `AckMissedUrgency`, by contrast, requires an external audit, user correction, or late incident tag (`record_missed_urgency`). If callers never report missed urgencies, calibration only moves monotonically toward quieter thresholds—making the `safety_floor_stakes` guardrail essential, not optional.
4. **Shared `SourceKey` aliasing:** Calibration tracks statistics per `(ScopeId, SourceKey)`. If an upstream adapter collapses all emails into one generic `"email"` source key instead of `"mail:sender@domain"`, noisy newsletters will poison the prior of legitimate billing emails from the same `SourceKey`. Always pass granular `SourceKey` values.
5. **External `RuntimeState` honesty:** `bunyan-wake` computes `WakeCost` purely from the `RuntimeState` supplied on each `ingest_signal` call. Stale `room_tokens`, forgotten `is_quiet_hours`, or un-updated `wakes_this_hour` produce correspondingly stale cost decisions.
