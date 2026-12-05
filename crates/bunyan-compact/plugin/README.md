# `bunyan-compact` Plugin for Claude Code & Codex

Connect `bunyan-compact-mcp` to Claude Code or Codex so coding agents mask bulky tool outputs deterministically, prune superseded or stale beliefs, compile anti-drift MemGPT-style checkpoints, evaluate `--resume` vs. cold-reset KV-cache break-even costs, and recover evicted payloads losslessly via `compact_page_in`.

## 1. Build the MCP Binary

From the `bunyan` repository root:

```bash
cargo build --release -p bunyan-compact --features mcp
```

The binary is emitted at:

```text
target/release/bunyan-compact-mcp
```

## 2. Register in Claude Code

### Option A — CLI registration

```bash
claude mcp add --transport stdio bunyan-compact \
  --env BUNYAN_COMPACT_DB="$HOME/.bunyan/compact.db" \
  --env BUNYAN_COMPACT_SCOPE="default" \
  -- /path/to/bunyan/target/release/bunyan-compact-mcp
```

### Option B — Project `.mcp.json`

```json
{
  "mcpServers": {
    "bunyan-compact": {
      "command": "/path/to/bunyan/target/release/bunyan-compact-mcp",
      "args": ["--scope", "default"],
      "env": {
        "BUNYAN_COMPACT_DB": "${HOME}/.bunyan/compact.db"
      }
    }
  }
}
```

Copy [`SKILL.md`](SKILL.md) into `.claude/skills/bunyan-compact/SKILL.md` (or `~/.claude/skills/bunyan-compact/SKILL.md`) so Claude automatically applies the compaction and KV-cache discipline.

## 3. Register in Codex

Add to `~/.codex/config.toml`:

```toml
[mcp_servers.bunyan_compact]
command = "/path/to/bunyan/target/release/bunyan-compact-mcp"
args = ["--db", "/home/<user>/.bunyan/compact.db", "--scope", "default"]
```

Optionally copy [`SKILL.md`](SKILL.md) into your Codex skills directory (`~/.codex/skills/bunyan-compact/SKILL.md`).

## 4. Configuration Flags & Environment Variables

| Option | Env Var | Default | Purpose |
| --- | --- | --- | --- |
| `--db <path>` | `BUNYAN_COMPACT_DB` | `~/.bunyan/compact.db` | SQLite file path (WAL mode, auto-migrated) |
| `--scope <id>` | `BUNYAN_COMPACT_SCOPE` | `default` | Default multi-tenant `ScopeId` when tool calls omit `scope` |

## 5. Exposed MCP Tools

| Tool | Purpose |
| --- | --- |
| `compact_append_item` | Append a raw `ContextItem` with explicit `kind`, `layer`, `tokens`, and `epistemic` state |
| `compact_mark_epistemic` | Transition an item to `active`, `contested`, `superseded`, `retracted`, or `stale_dependent` |
| `compact_evaluate_trigger` | Evaluate prompt bloat, maskable `ToolOutput`, epistemic shock, and TTL break-even (`resume_warm` vs `mask_in_place` vs `cold_reset_checkpoint`) |
| `compact_run` | Run Stage A + Stage B IB knapsack, persist lossless `DiskPointer`s, and compile a stratified `Checkpoint` |
| `compact_page_in` | Losslessly retrieve and SHA-256 verify raw context behind an evicted or masked `DiskPointer` |
| `compact_estimate_cache_cost` | Compare 3-strategy USD cache economics (`broken_prefix` vs `stratified_warm` vs `cold_reset`) and compute break-even horizon $K^*$ |
