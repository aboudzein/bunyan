---
name: bunyan-ground
description: Use when resolving messy entity mentions, canonicalizing open predicates (EDC), anchoring relative timestamps, or reversibly splitting polluted entity clusters using bunyan-ground MCP tools.
---

# `bunyan-ground` Agent Playbook

Use `bunyan-ground` MCP tools upstream of belief revision whenever incoming prose, webhooks, or tickets mention entities, open verbs, or relative dates that must be cleanly grounded before mutating canonical slots.

## Core Discipline

1. **Always isolate by `scope`:** Pass an explicit `scope` (such as `"release-ops"` or `"workspace-a"`) so alias graphs, context edges, attribute schemas, and ECE calibration state never bleed across tenants.
2. **Pass deterministic `external_keys` and `entity_type` whenever known:**
   - Include `github_repo`, `deploy_env`, `k8s_uid`, `arn`, or `email` keys with `exclusive: true` when an entity may only hold one value. Stage 0 immediately links matching keys and blocks conflicting values (`production` vs `demo`) without guessing.
3. **Supply relational `context_neighbors` for homonym disambiguation:**
   - Include neighboring components, repos, or channels on mentions so the Context/Relation Graph separates identical surface names (`"Alex"` on `checkout-api` vs `"Alex"` on `ios-sdk`) via Jaccard and natural-log Adamic-Adar.
4. **Respect `Defer` decisions and close the loop with `ground_feedback`:**
   - When the 3-way Bayes gate returns `defer`, treat the new cluster as provisional rather than forcing a risky merge. Confirm or reject via `ground_feedback` so Platt calibration improves `ECE` and tightens thresholds online.
5. **Recover cleanly from polluted clusters with `ground_split`:**
   - Use `move_mentions` for known splits or `keep_phrases` / `split_phrases` for semantic splits. Inspect `ambiguous_mentions` in the returned `SlotSplitEvent` before assigning middle-zone prose, and rely on the injected `Cannot-Link` walls to prevent future re-merges.
6. **Verify grounding state with `ground_lookup` and `ground_inspect`:**
   - Check anchored UTC intervals (`valid_from`, `valid_until`), EDC-canonicalized attribute keys + locked cardinalities, and live calibration `calibrated_ece` directly via `ground_lookup` and `ground_inspect`.
