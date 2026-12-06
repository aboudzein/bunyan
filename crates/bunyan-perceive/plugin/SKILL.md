---
name: bunyan-perceive
description: Enforce Sans-I/O perception preparation/verification, constrained GBNF schema compliance, verbatim UTF-8 byte-span checks, strict Track A mutation gating, and decision-token confidence cascades via bunyan-perceive MCP tools.
---

# `bunyan-perceive` Agent Playbook

Use `bunyan-perceive` MCP tools whenever ingesting noisy multilingual human messages into downstream grounding (`bunyan-ground`), focus routing (`bunyan-focus`), wake salience (`bunyan-wake`), or provenance (`bunyan-provenance`).

## Core Discipline

1. **Always isolate by `scope`:** Pass an explicit `scope` (e.g. `"workspace"` or `"team-ops"`) so Platt calibration weights, conformal thresholds, and decision logs remain separated per tenant.
2. **Never decode unstructured prose from local models:** Call `perceive_export_grammar` (or read `gbnf_grammar` from `perceive_prepare`) and pass that exact GBNF grammar / strict JSON Schema to the local inference engine.
3. **Never emit `claims[]` directly into belief memory:** Always pass raw model output + `margin_signal` (or `tokens`) through `perceive_verify`. Read `fan_out.ground.raw_claims` rather than raw `candidate_lift.track_a.claims` so leaked claims on jokes, hedges, or empty-proposal confirmations stay quarantined.
4. **Escalate on decision-token margins, not whole-sequence averages:** Provide `key_field_min_prob`, `gate_geom_prob`, and `mutation_gate_margin` inside `margin_signal`. When `cascade_action` returns `escalate` (or `wake.requires_escalation` is `true`), route that turn to a stronger frontier model; when `abstain`, preserve `social_signal` without mutating hard beliefs.
5. **Verify quotes before citing (`perceive_verify_span`):** Never trust paraphrased quotes; require exact `(start_byte, end_byte)` UTF-8 anchors (with bilingual Arabic normalization enabled for `MSA` / Levantine text).
6. **Close the calibration loop (`perceive_feedback`):** Whenever a user or downstream verifier confirms or corrects a decision, record `(decision_id, was_correct)` so online Platt calibration adapts to your traffic distribution.
