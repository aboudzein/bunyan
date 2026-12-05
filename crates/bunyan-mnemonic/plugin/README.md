# `bunyan-mnemonic` Plugin for Claude Code & Codex

Run `bunyan-mnemonic` as a persistent local MCP server backed by bundled SQLite (`SqliteStore`), paired with [`SKILL.md`](SKILL.md) to guide atomic concept capture and elaborative active-recall sessions.

## 1. Build or Install the MCP Binary

From the repository root:

```bash
# Install `bunyan-mnemonic-mcp` onto your PATH (~/.cargo/bin)
cargo install --path crates/bunyan-mnemonic --features mcp

# Or build in release mode without installing globally
cargo build --release -p bunyan-mnemonic --features mcp
# Binary path: target/release/bunyan-mnemonic-mcp
```

SQLite is compiled directly into the binary (`rusqlite` `bundled` feature), so no system `libsqlite3` package is required.

---

## 2. Configure Claude Code

Register the MCP server (user-wide):

```bash
claude mcp add --scope user bunyan-mnemonic -- \
  bunyan-mnemonic-mcp --db ~/.bunyan/mnemonic.db --scope default
```

Install the companion skill (user-wide or per-project):

```bash
mkdir -p ~/.claude/skills/bunyan-mnemonic
cp crates/bunyan-mnemonic/plugin/SKILL.md ~/.claude/skills/bunyan-mnemonic/SKILL.md
```

---

## 3. Configure Codex

Add the server entry to `~/.codex/config.toml`:

```toml
[mcp_servers.bunyan_mnemonic]
command = "bunyan-mnemonic-mcp"
args = ["--db", "/home/<user>/.bunyan/mnemonic.db", "--scope", "default"]
```

(Replace `/home/<user>/.bunyan/mnemonic.db` or omit `--db` to use the automatic default `~/.bunyan/mnemonic.db`.)

Install the companion skill:

```bash
mkdir -p ~/.codex/skills/bunyan-mnemonic
cp crates/bunyan-mnemonic/plugin/SKILL.md ~/.codex/skills/bunyan-mnemonic/SKILL.md
```

---

## 4. Configuration Reference

| Flag | Environment Variable | Default | Purpose |
| --- | --- | --- | --- |
| `--db <PATH>` | `BUNYAN_MNEMONIC_DB` | `~/.bunyan/mnemonic.db` | SQLite database file (parent directories are created automatically; WAL mode & foreign keys enabled). |
| `--scope <ID>` | `BUNYAN_MNEMONIC_SCOPE` | `default` | Default multi-tenant knowledge scope isolating learners or topics. |

### Exposed MCP Tools

- `mnemonic_save_concept` — Save or update an atomic concept (`id`, `title`, `intuition`, `formal_anchor`, `where_it_breaks`, `topics`, `sources`).
- `mnemonic_link_concepts` — Connect two concepts in the same scope (`requires`, `solves`, `contrasts_with`, `part_of`, `extends`).
- `mnemonic_due` — Evaluate live FSRS-5 retrievability and return prerequisite-ordered concepts with suggested elaborative prompts.
- `mnemonic_record_review` — Grade active recall (`again`, `hard`, `good`, `easy`), advancing FSRS-5 state and appending an immutable `ReviewRecord`.
- `mnemonic_search` — Search concepts by keyword/topic with live retrievability and health bands.
- `mnemonic_neighborhood` — Inspect a concept's live snapshot, local Zettelkasten graph, and recent review history.

### Quick Stdio Smoke Test

```bash
printf '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}\n{"jsonrpc":"2.0","id":2,"method":"tools/list"}\n{"jsonrpc":"2.0","id":3,"method":"shutdown"}\n' \
  | bunyan-mnemonic-mcp --db /tmp/mnemonic-smoke.db
```
