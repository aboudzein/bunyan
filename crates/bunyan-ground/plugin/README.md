# `bunyan-ground` Plugin for Claude Code & Codex

Connect `bunyan-ground-mcp` to Claude Code or Codex so agents resolve messy surface mentions, canonicalize predicates (`EDC`), anchor relative UTC expressions, and recover cleanly from bad entity merges before updating downstream belief stores.

## 1. Build the MCP Binary

From the `bunyan` repository root:

```bash
cargo build --release -p bunyan-ground --features mcp
```

The binary is emitted at:

```text
target/release/bunyan-ground-mcp
```

## 2. Register in Claude Code

### Option A — CLI registration

```bash
claude mcp add --transport stdio bunyan-ground \
  --env BUNYAN_GROUND_DB="$HOME/.bunyan/ground.db" \
  --env BUNYAN_GROUND_SCOPE="default" \
  -- /path/to/bunyan/target/release/bunyan-ground-mcp
```

### Option B — Project `.mcp.json`

```json
{
  "mcpServers": {
    "bunyan-ground": {
      "command": "/path/to/bunyan/target/release/bunyan-ground-mcp",
      "args": ["--scope", "default"],
      "env": {
        "BUNYAN_GROUND_DB": "${HOME}/.bunyan/ground.db"
      }
    }
  }
}
```

Copy [`SKILL.md`](SKILL.md) into `.claude/skills/bunyan-ground/SKILL.md` (or `~/.claude/skills/bunyan-ground/SKILL.md`) so Claude applies Stage 0 `ExternalKey`, `Defer` discipline, and reversible splitting automatically.

## 3. Register in Codex

Add to `~/.codex/config.toml`:

```toml
[mcp_servers.bunyan_ground]
command = "/path/to/bunyan/target/release/bunyan-ground-mcp"
args = ["--db", "/home/<user>/.bunyan/ground.db", "--scope", "default"]
```

Optionally copy [`SKILL.md`](SKILL.md) into `~/.codex/skills/bunyan-ground/SKILL.md`.

## 4. Configuration Flags & Environment Variables

| Option | Env Var | Default | Purpose |
| --- | --- | --- | --- |
| `--db <path>` | `BUNYAN_GROUND_DB` | `~/.bunyan/ground.db` | SQLite file path (WAL mode, auto-migrated) |
| `--scope <id>` | `BUNYAN_GROUND_SCOPE` | `default` | Default multi-tenant `ScopeId` when tool calls omit `scope` |

## 5. Exposed MCP Tools

| Tool | Purpose |
| --- | --- |
| `ground_ingest` | Resolve mentions (Stage 0 + dual graph + 3-way Bayes gate), align predicates (`EDC`), and anchor UTC intervals |
| `ground_split` | Reversibly split polluted clusters via explicit mention IDs or natural-language keep/split phrases |
| `ground_merge` | Merge compatible entity clusters while strictly enforcing `Cannot-Link` walls and exclusive keys |
| `ground_feedback` | Record ground-truth outcomes to calibrate Platt `ECE` bins, adjust risk costs, and settle `Defer` clusters |
| `ground_lookup` | Search canonical entities, mentions, and grounded claims in a scope |
| `ground_inspect` | Inspect clusters, live `AttributeRegistry`, calibration metrics, constraints, and merge/split topology logs |
