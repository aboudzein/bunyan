---
name: bunyan-focus
description: Manage multi-thread agent focus stacks, Sticky-CRP 3-way turn routing, dual Dominance/Precedence task DAGs, ACT-R working-memory salience, and MCKP 4-tier context packing via bunyan-focus MCP tools.
---

# `bunyan-focus` Agent Playbook

Use `bunyan-focus` MCP tools whenever an agent session spans multiple parallel projects, sudden interruptions, blocked subtasks, or long contexts approaching compaction.

## Core Discipline

1. **Always isolate by `scope`:** Pass an explicit `scope` (such as `"release-workspace"` or `"sprint-42"`) so focus stacks, candidate threads, DAGs, and event logs stay cleanly separated per project/tenant.
2. **Route every incoming user message through `focus_route_turn` before mutating state:**
   - Supply `embedding` or `classifier` (`frame_probs`, `new_topic_prob`, `confidence`) whenever available; otherwise zero-I/O `LexicalTurnScorer` evaluates `BM25` + recency deterministically.
   - Respect `abstain` decisions by asking a brief clarifying question (`candidates` lists top competing frames) instead of guessing.
   - Do **not** force single-turn tangents onto the focus stack; let `CandidateFrame` promotion elevate recurring threads automatically once reinforced.
3. **Use `focus_transition` (`push`, `pop`, `complete`, `suspend`, `resume`) cleanly:**
   - Push urgent interruptions onto the stack (`push`) so suspended goals wait safely underneath.
   - Finish interruptions via `pop` (`target_status: "completed"`) or `complete` so `bunyan-focus` automatically resumes the paused parent/prior thread.
4. **Track blockers and hierarchy with `focus_update_dag`:**
   - Use `dominance` edges (`Parent -> Child`) for sub-frame decomposition and automatic weighted progress rollup.
   - Use `precedence` edges (`Blocking -> Blocked`) across steps or frames; always query `ready_steps` before picking the next action so blocked work is never executed prematurely.
5. **Pack bounded prompts with `focus_pack_context`:**
   - Call `focus_pack_context(budget_tokens, timestamp)` before injecting task state into the LLM prompt so active and pinned frames keep guaranteed floor detail while older threads compress cleanly into `Tier0Micro` breadcrumbs.
6. **Inspect state via `focus_inspect`:**
   - Check `stack`, `ready_steps`, `blocked_steps`, `progress`, `activations`, and pending `candidates` whenever recovering after a restart or compaction checkpoint.
