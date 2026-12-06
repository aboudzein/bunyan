# `bunyan-perceive` Plugin for Claude Code & Codex

Connect `bunyan-perceive-mcp` to Claude Code or Codex so agents export exact GBNF grammars for local models, verify verbatim UTF-8 evidence spans (English & Arabic), enforce strict Track A mutation gating, calibrate decision-token margins, and track online Platt feedback cleanly per scope.

## 1. Build the MCP Binary

From the `bunyan` repository root:

```bash
cargo build --release -p bunyan-perceive --features mcp
```

The binary is emitted at:

```text
target/release/bunyan-perceive-mcp
```

## 2. Register in Claude Code

### Option A — CLI registration

```bash
claude mcp add --transport stdio bunyan-perceive \
  --env BUNYAN_PERCEIVE_DB="$HOME/.bunyan/perceive.db" \
  --env BUNYAN_PERCEIVE_SCOPE="default" \
  -- /path/to/bunyan/target/release/bunyan-perceive-mcp
```

### Option B — Project `.mcp.json`

```json
{
  "mcpServers": {
    "bunyan-perceive": {
      "command": "/path/to/bunyan/target/release/bunyan-perceive-mcp",
      "args": ["--scope", "default"],
      "env": {
        "BUNYAN_PERCEIVE_DB": "${HOME}/.bunyan/perceive.db"
      }
    }
  }
}
```

Copy [`SKILL.md`](SKILL.md) into `.claude/skills/bunyan-perceive/SKILL.md` (or `~/.claude/skills/bunyan-perceive/SKILL.md`).

## 3. Register in Codex

Add to `~/.codex/config.toml`:

```toml
[mcp_servers.bunyan_perceive]
command = "/path/to/bunyan/target/release/bunyan-perceive-mcp"
args = ["--db", "/home/<user>/.bunyan/perceive.db", "--scope", "default"]
```

Optionally copy [`SKILL.md`](SKILL.md) into `~/.codex/skills/bunyan-perceive/SKILL.md`.

## 4. Configuration Flags & Environment Variables

| Option | Env Var | Default | Purpose |
| --- | --- | --- | --- |
| `--db <path>` | `BUNYAN_PERCEIVE_DB` | `~/.bunyan/perceive.db` | SQLite file path (WAL mode, auto-migrated) |
| `--scope <id>` | `BUNYAN_PERCEIVE_SCOPE` | `default` | Default multi-tenant `ScopeId` when tool calls omit `scope` |

## 5. Exposed MCP Tools

| Tool | Purpose |
| --- | --- |
| `perceive_export_grammar` | Export canonical Draft 2020-12 JSON Schema and byte-locked `llama.cpp` GBNF grammar |
| `perceive_prepare` | Prepare a `LiftRequest` with deictic bindings, additive anchors, open proposals, and GBNF grammar |
| `perceive_verify` | Strictly validate raw model output, verify UTF-8 spans, enforce Track A gate, calibrate margins, and emit 4-way fan-out |
| `perceive_verify_span` | Verify a verbatim or Arabic-normalized quote against text/proposals and return exact `(start_byte, end_byte)` |
| `perceive_feedback` | Record `was_correct` outcome feedback for a past `DecisionId` to update online Platt calibration |
| `perceive_inspect` | Inspect scope calibration parameters, conformal cutoffs, feedback count, and recent decisions |
