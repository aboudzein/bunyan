---
name: bunyan-revision
description: Track evolving engineering beliefs, detect contradictions, and cascade staleness to dependent artifacts using bunyan-revision MCP tools.
---

# `bunyan-revision` Agent Playbook

Use the `bunyan-revision` MCP tools whenever work depends on facts that can change over time (release versions, deployment regions, API schemas, service owners, incident status, or environment endpoints).

## Core Discipline

1. **Always isolate by `scope`:** Pass an explicit `scope` (for example `"repo:bunyan"` or `"staging-cluster"`) whenever managing multiple projects or environments in the same SQLite store.
2. **Choose slot `cardinality` intentionally:**
   - `"functional"` when at most one truth should hold at a time (`latest_release`, `primary_region`, `owner`).
   - `"set_valued"` when multiple independent facts coexist (`supported_targets`, `active_maintainers`).
3. **Tag `authority` accurately (epistemic entrenchment):**
   - `inferred` — heuristic deduction or unverified guess.
   - `reported` — mirror, webhook, or indirect notice.
   - `observed` — direct test execution, API response, or CI output.
   - `authoritative` — signed release tag, canonical config, or explicit operator truth.
   - `axiomatic` — immutable system invariant.
4. **Register justification links *before* building downstream artifacts:**
   Whenever a plan step, generated config, cached build, or pending upload assumes a claim is true, call `revision_register_dependency` with `depends_on: [claim_id]`. When that fact changes later, the engine automatically flags the dependent stale.
5. **Handle `Contested` explicitly — never guess silently:**
   If `revision_assert_claim` returns outcome `Contested`, two incomparable claims clash. Inspect both contenders with `revision_query_beliefs`, verify external ground truth, and resolve cleanly with `revision_resolve_conflict` (or retract the mistaken claim with `revision_retract_claim`).
6. **Check `revision_stale_dependents` before acting on prior plans:**
   Before resuming work across turns or shipping staged artifacts, poll `revision_stale_dependents` so stale assumptions are repaired rather than shipped silently.
7. **Use bi-temporal queries during post-mortems:**
   Pass both `valid_at` and `recorded_at` to `revision_query_beliefs` to distinguish *"what actually happened at time $t_v$"* from *"what this workspace believed at transaction time $t_x$"*.
