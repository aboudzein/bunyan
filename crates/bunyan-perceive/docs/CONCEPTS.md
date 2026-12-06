# Concepts, Empirical Grounding, and Failure Modes in `bunyan-perceive`

An autonomous assistant watching live English, Arabic (`MSA` / Levantine), and code-switched conversations faces a painful cost asymmetry: waking a frontier LLM on every `"sounds good"`, greeting, or sarcastic joke wastes tokens and latency, while blindly trusting a compact local `1B–2B` model risks **false-belief poisoning** — turning banter into permanent memory assertions.

`bunyan-perceive` turns compact local decoding into a deterministic, empirically calibrated sensory front-end grounded in four verified `v0` baseline findings (`LiquidAI/LFM3-1.7B` `Q4_K_M` at `1,048.69 MB` / `1,391 MB` peak VRAM and `Q8_0` at `1,760.71 MB` / `2,101 MB` peak VRAM, evaluated across 60 bilingual `en` / `ar-msa` / `ar-lev` / `ar-en` messages on `llama.cpp b13024`).

---

## 1. Constrained GBNF Grammar Is Mandatory (`11.7% -> 100%`)

Without grammar constraints, a compact `1.7B` model frequently wraps JSON inside markdown fences, drops required keys, invents enum spellings, or rambles past token limits:

| Decoding Mode (`LFM3-1.7B Q4_K_M`) | Strict Raw Compliance | p50 Latency | p95 Latency |
| --- | --- | --- | --- |
| Unconstrained zero-shot | `11.7%` (`7/60`) | `1,189.6 ms` | `2,907.2 ms` |
| **Constrained GBNF (`export_gbnf_grammar`)** | **`100.0%` (`60/60`)** | **`809.6 ms`** | **`1,184.9 ms`** |

Because `export_json_schema()`, `export_gbnf_grammar()`, and `CandidateLift` in `src/schema.rs` derive from one canonical set of variant arrays, schema drift between prompt grammar and Rust deserialization is impossible.

---

## 2. Track B First + Strict Track A Mutation Gate (`95% -> 10% -> 0%`)

Small models exhibit **claim leakage**: on non-mutating traps (sarcasm, banter, hedges, ambient backchannels), `LFM3-1.7B Q4_K_M` often sets `should_mutate_belief: false` while *still* populating `claims[]`:

- Unfiltered ingestion of `claims[]`: **`95.0%`** (`19/20`) trap poisoning (`50.0%` on `Q8_0`).
- Strict Track A mutation gate (`evaluate_mutation_gate`): **`10.0%`** (`2/20`) on `Q4_K_M`, **`5.0%`** (`1/20`) on `Q8_0`.
- Combined with `mutation_gate_margin` selective escalation: **`0.0%`** (`0/20`) remaining poisoning at `50%` escalation on `Q4_K_M` and `30%` on `Q8_0`.

Meanwhile, placing `track_b` *ahead of* `track_a` in the wire schema preserves **`90.0%`** (`9/10`) of sarcasm/humor notes and **`83.3%`** (`90.0%` on `Q8_0`) acceptable social tone accuracy — and `SocialSignal` guarantees **zero silent drops** of raw human prose.

---

## 3. Why Sequence-Mean Logprobs Fail Under GBNF (`AUROC 0.391 vs 0.720–0.802`)

Under GBNF decoding, roughly two-thirds of generated tokens are structurally forced JSON syntax punctuation (`{`, `}`, `:`, `"`, `[`, `]`, `,`) or static key names (`"track_b"`, `"dialogue_act"`, `"claims"`). Their token probabilities sit near `1.0` regardless of semantic confusion.

- **Sequence-mean `seq_conf` on Track A Gate:** `AUROC = 0.391` (`Q4_K_M`) / `0.376` (`Q8_0`) — worse than a random coin flip!
- **Decision-token signals (`TokenMarginSignal`):**
  - `key_field_min_prob`: `AUROC = 0.720` (`Q4_K_M`), `0.738` (`Q8_0`) on Track A Gate.
  - `gate_geom_prob`: `AUROC = 0.735` (`Q4_K_M`), `0.751` (`Q8_0`) on Track A Gate.
  - `mutation_gate_margin`: `AUROC = 0.802` (`Q4_K_M`), `0.797` (`Q8_0`) on gate-only non-poisoning.

For every decision field $f \in \{\text{dialogue\_act}, \text{modality}, \text{polarity}, \text{should\_mutate\_belief}\}$ with overlapping value tokens $T_f$:

$$
p_f = \exp\!\left(\sum_{t \in T_f} \ell_t\right), \qquad m_f = \min_{t \in T_f} \left(\ell_t - \max_{v \neq t_{\text{norm}}} \ell_t(v)\right)
$$

[`diagnose_sequence_saturation`](../src/calibration.rs) explicitly flags whenever forced syntax saturation masks semantic doubt.

---

## 4. Online Platt Scaling, Split-Conformal Cutoffs & 3-Way Bayes Risk Cascade

Raw decision scores are mapped to calibrated probabilities $\hat{p} = \sigma(a \cdot s + b)$ via online L2-regularized SGD (`PlattCalibrator`), and split into three risk-optimal actions using error cost matrix $(C_{\text{FA}}, C_{\text{ESC}}, C_{\text{FR}}, C_{\text{ABST}})$:

$$
\tau_{\text{low}} = \frac{C_{\text{ESC}} - C_{\text{ABST}}}{C_{\text{FR}}}, \qquad \tau_{\text{high}} = 1 - \frac{C_{\text{ESC}}}{C_{\text{FA}}}
$$

- $\hat{p} \ge \tau_{\text{high}}$ (and `mutation_gate_margin >= min_mutation_margin` and zero span failures): **`AcceptLocal`**.
- $\tau_{\text{low}} \le \hat{p} < \tau_{\text{high}}$ (or low margin / span failure): **`Escalate`** to a stronger frontier model.
- $\hat{p} < \tau_{\text{low}}$: **`Abstain`** safely without mutating beliefs or wasting an escalation call.

When held-out calibration errors $\{e_1, \dots, e_m\}$ are supplied, `ConformalThresholds::fit_split_conformal` computes the finite-sample quantile at rank $k = \lceil (m+1)(1 - \alpha) \rceil$ so future false-acceptance miscoverage stays bounded by $\alpha$.

---

## 5. Verbatim UTF-8 Byte Spans & Additive Bilingual Anchors

In `v0`, `94.67%` (`71/75`) of emitted quotes matched verbatim in `incoming_message`, `97.33%` (`73/75`) matched across the full envelope (`open_proposals` fallback), and `2.67%` (`2/75`) were fabricated paraphrases caught deterministically.

[`verify_span`](../src/span.rs) checks exact UTF-8 byte substrings first, then optionally folds Arabic variants (`أ/إ/آ/ٱ -> ا`, `ة -> ه`, `ى -> ي`, tatweel and harakat removal) while maintaining an exact index back-map so returned `(start_byte, end_byte)` slices are always valid UTF-8 character boundaries in the original text.

Meanwhile, [`DeterministicKeyExtractor`](../src/envelope.rs) and [`resolve_deictic_bindings`](../src/envelope.rs) extract emails, URLs, PR refs, task keys, ISO dates, and `"I"`/`"you"`/`"أنا"`/`"أنت"`/`"بكرة"` bindings strictly additively.

---

## Honest Failure Boundaries

1. **Multi-hop third-person coreference (`"he"` / `"إياه"`):** Deterministic binding resolves first- and second-person pronouns (`"I"`, `"me"`, `"you"`, `"أنا"`, `"أنت"`), while ambiguous bare third-person pronouns are quarantined rather than guessed unless resolved by the model (`"Rami"`, `"Harbor Logistics"`).
2. **Sarcasm without literal cues on `1.7B` models:** Pure deadpan irony without hyperbole remains hard for compact models (`sarcasm_banter` Track A exact accuracy `0.30` on `1.7B`); `mutation_gate_margin` escalation is the primary safety net that catches uncertain gate flips (`0%` poisoning at `30%–50%` escalation).
3. **Zero external NLI weights bundled:** `bunyan-perceive` ships `NoopEntailmentVerifier` and `TableEntailmentVerifier` behind `EntailmentVerifier` so hosts wanting a cross-encoder check can plug one in without adding ONNX/Python dependencies to the Rust core.
