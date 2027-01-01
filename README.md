# Kaede Agent

Fast, modular AI agent runtime written in Rust with **Kaede Memory** built directly into its core. Designed for minimal RAM footprint, maximum provider prefix-cache reuse, native Rust tool execution, MCP interoperability, and real-time shared sessions across CLI/TUI, Telegram, Discord, and WhatsApp.

## Features

- **Kaede Memory OS & Evolving Workflows (`kaede-memory` + Qdrant)**: Single unified vector memory backed by Qdrant (`localhost:6333`) and native ONNX FastEmbed (`jinaai/jina-embeddings-v2-base-es`, 768 dims). Kaede Agent talks to Kaede Memory directly through built-in native tools (`memory_recall`, `memory_write`, `memory_update`, `memory_delete`, `workflow`, `credential`), while external coding agents (Claude Code, Codex, Antigravity, OpenCode) can access the exact same collection via `kaede memory mcp`. Includes runtime startup memory/workflow gating and self-optimizing `workflow` flows that minimize steps and record error/avoid observations across runs.
- **Encrypted Credential Vault Tree (`vault.db`)**: ChaCha20-Poly1305 AEAD per-record encryption with masked metadata (`category / service / label`), tag/entity precision search, bilateral linking to workflows and memories, and zero plaintext secret exposure in vector embeddings or preflight prompts.
- **Native Codebase Intelligence & Web Research**: Built-in SQLite+FTS5 code graph (`index_repository`, `get_architecture`, `search_graph`, `get_code_snippet`, `trace_path`), zero-API-key `web_search`, built-in HTML-to-Markdown `web_fetch`, and runtime anti-stagnation escalation when loops or repeated tool failures occur.
- **Prefix-Cache Discipline**: Keeps the system prompt and deterministically sorted tool schemas byte-identical across turns to preserve provider KV prefix caching (tested against `deepseek-v4.1-flash-1017` and OpenAI-compatible endpoints), applies always-on byte-preserving RFC 8259 Section 2 JSON minification before request serialization and cache-key hashing, and bounds tool output bytes at the source.
- **Multimodal Vision Support**: Normalizes, resizes, and base64-encodes inbound images from CLI, Telegram, Discord, or WhatsApp for vision-capable models.
- **Native Rust Toolset + MCP Bridge**: Fast in-process `read_file`, `write_file`, atomic multi-edit `edit_file` (with unified diff output), `find_files`, `grep_search`, `list_dir`, `proc_inspect`, `json_query`, `sys_probe`, `service_ctl`, `port_scan`, `file_outline`, foreground/background `bash`, `manage_task`, `web_search`, `web_fetch`, `workflow`, `credential`, `send_media`, live checklist (`update_steps`), interactive `ask_question`, reusable subagents (`invoke_subagent`, `define_subagent`, `send_message`, `manage_subagents`, `parallel_tasks`, git `worktree` isolation), and 5-field cron/interval `schedule`, plus eager and deferred (`tool_search` / `tool_call_mcp`) stdio MCP servers.
- **Multi-Session & Clean Starts by Default**: Invoking `kaede` or interacting from Telegram/Discord/WhatsApp without binding an explicit session starts cleanly in a fresh session instead of inheriting stale history. Use `kaede -c` to resume the latest session, `kaede attach <id>` or `Ctrl+S` in the TUI to jump into or share any session in real time across CLI, Telegram, Discord, and WhatsApp.
- **Rich Terminal UI**: Renders styled Markdown, tables, boxed code blocks, red/green inline diffs, animated reasoning spinners, interactive `ask_question` prompts, `@image` vision attachments, and a live graphical **Active Tasks & Progress** panel tracking checklists, subagents, and background jobs.

## Quick Install

### One-Command Install (Recommended)

Installs prebuilt release binaries when available (or clones & builds from source automatically), sets up `PATH`, and initializes `~/.config/kaede-agent/`:

```bash
curl -fsSL https://raw.githubusercontent.com/MapleProjects/kaede-agent/main/install.sh | bash
kaede init --force   # interactive LLM provider & API key setup
```

### Build and Install from Source

Prerequisites: Rust toolchain (`rustc` + `cargo`, edition 2024), optional Go (`>= 1.24`) for WhatsApp sidecar, optional Qdrant (`http://localhost:6333`).

```bash
git clone https://github.com/MapleProjects/kaede-agent.git
cd kaede-agent
./install.sh
```

Or install manually with Cargo:

```bash
cargo install --path crates/kaede-cli
kaede init
```

Optional WhatsApp bridge:

```bash
cd bridges/whatsapp
go build -o ~/.local/bin/kaede-wa-bridge .
```

## Configuration

1. Edit `~/.config/kaede-agent/config.toml` (see [`config.example.toml`](config.example.toml) for all fields).
2. Add your API keys and tokens to `~/.config/kaede-agent/.env`:

```env
KAEDE_LLM_API_KEY=your_provider_key
TELEGRAM_BOT_TOKEN=your_telegram_bot_token
DISCORD_BOT_TOKEN=your_discord_bot_token
```

3. Verify your setup:

```bash
kaede doctor
```

4. Start the daemon and open the interactive TUI:

```bash
systemctl --user enable --now kaede-agentd.service
kaede          # starts in a fresh clean session
kaede -c       # continue most recent session
kaede attach <id>
```

Or run one-shot prompts from anywhere (fresh clean session unless `-s <id>` or `-c` is given):

```bash
kaede ask "Summarize the repository structure"
```

### Discord Setup (Fail-Closed Single/Allowlisted Access)

1. In the [Discord Developer Portal](https://discord.com/developers/applications), create an application, open **Bot**, toggle **Message Content Intent** ON, and copy your Bot Token.
2. Put `DISCORD_BOT_TOKEN=...` in `~/.config/kaede-agent/.env` and verify token, intents, owner ID, and OAuth2 invite URL with:

```bash
kaede discord check
```

3. Enable `[channels.discord]` in `~/.config/kaede-agent/config.toml` and put your numeric Discord user ID in `allowed_users = ["YOUR_DISCORD_USER_ID"]` (fail-closed: empty `allowed_users` rejects all traffic). Restart `kaede-agentd.service`.

### Pairing WhatsApp

Enable `[channels.whatsapp]` in `~/.config/kaede-agent/config.toml`, add your allowed JIDs (`"1234567890@s.whatsapp.net"`), and run:

```bash
kaede whatsapp pair
```

Scan the terminal QR code from WhatsApp Linked Devices, then restart `kaede-agentd.service`.

## Hot Session Commands

Works identically in the TUI, Telegram, Discord, and WhatsApp:

- `/resume [id]` or `/bind <id>` — list sessions or switch/pin the active session across channels
- `/new [id]` or `/clear` or `/unbind` — start a brand-new clean session
- `/rewind [n]` — roll back the last N turns
- `/plan [task]` or `/mode plan|build` — toggle read-only exploration vs full editing mode (`Shift+Tab` in TUI)
- `/diff` — inspect git diff inside interactive TUI viewer
- `/btw <question>` — ask a quick side question without mutating session history
- `/copy` — copy latest response to clipboard in TUI
- `/route all|origin|telegram|discord|whatsapp|tui` — change real-time delivery targets on the fly
- `/cwd <path>` — change active workspace directory
- `/model <id>` — switch model for the current session
- `/rename <title>` — rename active session
- `/compact` — summarize older turns to reclaim context
- `/abort` — cancel the current in-flight run (`Esc` / `Ctrl+X` in TUI)
- `/status` / `/context` / `/tasks` — inspect cache hit ratio, switch sessions (`Ctrl+S`), or manage subagents and background jobs (`Ctrl+T`)

## Workspace Layout

```text
crates/
  kaede-core/     Config, XDG paths, WebSocket/IPC protocol, SQLite WAL state
  kaede-memory/   Kaede Memory OS (Qdrant backend, FastEmbed ONNX, preflight, slotting, vault)
  kaede-llm/      OpenAI-compatible SSE client, vision resizing, cache telemetry
  kaede-tools/    Native Rust tools, background jobs, stdio MCP manager
  kaede-agentd/   Central daemon, ReAct loop, subagents, scheduler, channel adapters
  kaede-cli/      `kaede` binary: TUI, CLI, daemon launcher, init, doctor, memory CLI
bridges/
  whatsapp/       Minimal Go whatsmeow sidecar speaking JSON lines over Unix socket
```

## Documentation

See [`docs/architecture.md`](docs/architecture.md) for the wire protocol, prefix-cache invariants, workflow lifecycle, credential vault encryption, and memory retrieval pipeline.

## CLI Helpers for Memory & Vault

```bash
kaede memory install     # verify/install Qdrant and Jina FastEmbed model if missing
kaede memory setup-mcp   # register `kaede memory mcp` for Claude Code, Codex, Antigravity
kaede memory workflows
kaede memory recall "query"
kaede vault tree
kaede vault add --service github --username alice --secret "ghp_..." --tags dev,git
```

## License

Apache-2.0 — see [`LICENSE`](LICENSE).
