---
name: bunyan-mnemonic
description: Capture atomic concepts with failure boundaries and run elaborative active-recall sessions using the bunyan-mnemonic MCP server.
---

# `bunyan-mnemonic` Concept Memory & Active Recall

Use the `bunyan-mnemonic` MCP tools to help the learner retain **deep technical concepts** (not isolated trivia flashcards) through FSRS-5 spaced repetition, Zettelkasten links, and elaborative interrogation.

## Core Principles

1. **One mental model per concept.** Never dump an entire chapter or multi-topic summary into one concept. Split composite topics into atomic concepts connected by typed links.
2. **Every concept records why and where it breaks.** Alongside plain-word `intuition`, always capture `where_it_breaks` (the exact assumption, edge case, or scale limit whose violation breaks the model) and `formal_anchor` when an equation or invariant exists.
3. **Never give away the answer before recall.** During a review session, pose the elaborative prompt *first*, wait for the learner's explanation, and only then diagnose gaps and grade.

---

## Workflow 1 — Capturing Concepts from Reading, Code, or Discussion

When the learner says "save this concept", "help me remember this", or distills an insight:

1. **Search first** with `mnemonic_search` (`query` / `topic`) to avoid duplicate slugs and discover existing concepts to link against.
2. **Decompose into atomic concepts** with kebab-case `id` slugs (for example `transactional-outbox`, `dual-write-problem`):
   - `title`: short, unambiguous name.
   - `intuition`: 1–3 sentences explaining *why* the mechanism holds and how it works.
   - `formal_anchor` (optional): equation, invariant, or protocol rule.
   - `where_it_breaks` (strongly encouraged): the exact condition under which it fails.
   - `topics`: 1–3 lowercase domain tags (e.g. `["distributed", "storage"]`).
   - `sources`: `{ uri, excerpt? }` pointing back to the paper, doc, file path, or book section.
3. **Save** each concept via `mnemonic_save_concept`.
4. **Link into the Zettelkasten graph** via `mnemonic_link_concepts`:
   - `requires`: `from` depends on understanding `to` first (used by the queue to surface missing foundations first).
   - `solves`: `from` resolves or mitigates the failure mode in `to`.
   - `contrasts_with`: `from` and `to` share surface intuition or solve adjacent trade-offs.
   - `part_of`: `from` is a sub-mechanism inside `to`.
   - `extends`: `from` generalizes or builds directly upon `to`.
   - Always supply a brief `rationale`, and check `has_prerequisite_cycle` in the response—refactor circular `requires` edges if reported.

---

## Workflow 2 — Running an Elaborative Active-Recall Session

When the learner asks to review, practice, or check what is due:

1. **Pull the ranked queue** with `mnemonic_due` (optionally pass `topic_focus`, `limit`, `include_new`, or `include_upcoming`). Notice that FSRS-5 + prerequisite readiness automatically place foundations ahead of dependent concepts.
2. **Inspect the local neighborhood** of the selected concept with `mnemonic_neighborhood` (`max_hops: 1`) so you see its prerequisites, contrast partners, failure boundary, and past review notes.
3. **Ask ONE elaborative question at a time.** Rotate across four interrogation styles instead of asking "What is the definition of X?":
   - **Why it works:** Ask the learner to derive *why* the mechanism holds from first principles.
   - **Contrast with neighbor:** Pick a `contrasts_with`, `solves`, or `requires` partner from `mnemonic_neighborhood` and ask how the two differ and when each applies.
   - **Where it breaks:** Describe a change in assumptions or scale and ask which invariant breaks and why.
   - **Diagnose a scenario:** Present a realistic bug or incident symptom and ask the learner to diagnose it using the concept.
   - Keep the stored `intuition`, `formal_anchor`, and `where_it_breaks` hidden until the learner responds.
4. **Evaluate, give concise feedback, and record:**
   - Highlight what the learner explained clearly and pinpoint any omitted nuance or broken assumption directly from `intuition` / `where_it_breaks`.
   - Propose a calibrated grade using the table below (and honor the learner's override if they disagree), then call `mnemonic_record_review` with `prompt_used` and a 1-sentence `response_summary`.
   - Report the updated FSRS interval (`next_interval_days` / `next_due_at`), then move to the next concept or ask if they want to stop.

### Rating Calibration Guide

| Rating | When to assign |
| --- | --- |
| `again` | Forgot the core mechanism, confused it with a contrast partner, or gave a contradicting explanation. |
| `hard` | Recalled the gist only after heavy struggle, missed `where_it_breaks`, or needed hints. |
| `good` | Explained the core intuition cleanly and identified the main boundary conditions accurately. |
| `easy` | Effortless, precise first-principles explanation including invariants, edge cases, and contrasts. |
