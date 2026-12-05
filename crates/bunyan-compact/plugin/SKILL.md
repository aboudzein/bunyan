---
name: bunyan-compact
description: Keep long-horizon coding-agent sessions crisp and cache-friendly using bunyan-compact MCP tools for observation masking, epistemic pruning, IB knapsack compaction, KV-cache break-even analysis, and lossless page_in.
---

# `bunyan-compact` Agent Playbook

Use the `bunyan-compact` MCP tools whenever an engineering session spans many tool calls, accumulates bulky stdout/log observations, reverses an earlier technical assumption, or approaches a prompt-cache reset decision.

## Core Discipline

1. **Isolate workspaces with `scope` and sessions with `session_id`:**
   Always pass an explicit `scope` (e.g., `"repo:service-gateway"`) and `session_id` so raw items, disk pointers, and checkpoints never bleed across projects.
2. **Respect 4-layer prefix stratification (`Frozen -> Warm -> Working -> WakePacket`):**
   - `system_rule` (`frozen`) — immutable instructions and schema contracts.
   - `constraint`, `decision`, `fact` (`warm`) — stable project invariants and verified findings.
   - `task_state`, `user_turn`, `assistant_turn`, `tool_call`, `tool_output` (`working`) — append-only conversation turns and observations.
   - `wake_packet` — dynamic per-turn cues placed strictly at the tail of the prompt so Layer 0–2 KV-cache hashes never invalidate on routine turns.
3. **Propagate belief reversals immediately via `compact_mark_epistemic`:**
   Whenever a design decision reverses or a claim fails (for example from `bunyan-revision`), mark obsolete decisions `superseded` (`by: <new_id>`), withdrawn plans `retracted`, and invalidated tool logs `stale_dependent` (`invalidated_claim: <claim_id>`). Never leave stale claims competing by semantic similarity. Keep unresolved clashes marked `contested` so they stay pinned and surfaced.
4. **Check `compact_evaluate_trigger` before deciding `--resume` vs. fresh-session reset:**
   - `resume_warm`: keep `--resume` intact; prefix cache is warm and well under break-even.
   - `mask_in_place`: trim aged `ToolOutput` payloads cleanly via Stage A stubs without discarding session continuity.
   - `cold_reset_checkpoint`: stop extending an inflated `--resume` trace (especially after TTL expiration, an epistemic shock, or passing $K^*$), call `compact_run`, and boot a clean session directly from `rendered_markdown`.
5. **Recover evicted details losslessly via `compact_page_in`:**
   Every `[masked: N tokens, ref ptr:...]` or `[Evicted Disk Pointer Index]` entry keeps its raw text on disk with a SHA-256 checksum. Call `compact_page_in` whenever a subsequent turn needs exact line numbers, full traces, or untouched raw evidence.
6. **Avoid summary-of-summary drift:**
   Compile structured checkpoints directly from raw turns and durable constraints (`use_extractive_summarizer: false` by default). Never feed prior `summary` items back into another lossy summarization pass.
