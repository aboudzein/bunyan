---
name: bunyan-wake
description: Gate agent wakes through a 3-tier salience cascade, Value of Computation math, burst coalescing, online NO_REPLY calibration, and durable leases using bunyan-wake MCP tools.
---

# `bunyan-wake` Agent Playbook

Use `bunyan-wake` MCP tools whenever an agent monitors asynchronous channels (DMs, group mentions, billing emails, monitoring alerts, belief invalidations, or timer polls) and needs principled wake/coalesce/defer/drop gating with crash-safe delivery.

## Core Discipline

1. **Always isolate by `scope`:** Pass an explicit `scope` (such as `"prod-ops"` or `"workspace-a"`) so buckets, leases, and `NO_REPLY` calibration histories never bleed across projects or tenants.
2. **Pass truthful Tier 0 metadata and `RuntimeState`:**
   - Include `is_vip_sender`, `valid_until`, `has_list_unsubscribe`, `state_unchanged`, and `explicit_mention` so Tier 0 eliminates obvious noise and promotes urgent deadlines in `< 1 ms`.
   - Report live `room_tokens`, `wakes_this_hour`, `is_quiet_hours` (`quiet_hours_remaining_secs`), and `warm_cache` accurately so `WakeCost` tracks context bloat, congestion, and sleep windows.
3. **Respect `Coalesce` and `DeferUntil` instead of polling blindly:**
   - When `wake_ingest_signal` returns `Coalesce` or `DeferUntil`, no `WakeLease` is minted yet. Call `wake_poll_due` periodically (or at the returned `at` timestamp) to flush expired buckets.
4. **Execute strictly inside claimed leases (`wake_claim_lease`):**
   - Claim a `Pending` lease before starting an expensive reasoning turn, and respect its `idempotency_key` if a previous attempt crashed and was recovered.
5. **Report honest closed-loop outcomes (`wake_commit_outcome`):**
   - Report `"acted"` when waking produced real work.
   - Report `"no_reply"` whenever the turn intentionally ended without acting, allowing online calibration to quiet noisy pollers automatically.
   - Report `"missed_urgency"` immediately whenever post-hoc review discovers a delayed or suppressed urgent item (`lambda_FN >> lambda_FP` recovers sensitivity quickly).
6. **Recover stalled workers with `wake_reclaim_expired`:**
   - Run `wake_reclaim_expired` on startup or cron ticks so orphaned `Claimed` leases return to `Pending` with `idempotency_key` preserved and `attempt` incremented.
