# Kaede Agent

Fast, modular AI agent runtime written in Rust with **Kaede Memory** built directly into its core. Designed for minimal RAM footprint, maximum provider prefix-cache reuse, native Rust tool execution, MCP interoperability, and real-time shared sessions across CLI/TUI, Telegram, Discord, and WhatsApp.

## Features

- **Embedded Kaede Memory OS (`kaede-memory`)**: Typed vector nodes (`fact`, `preference`, `profile`, `decision`, `problem`, `procedure`, `trace`, `doc`), deterministic `uuid5` point IDs, dynamic entity slotting without hardcoded vocabularies, dual-body progressive retrieval under a hard byte cap, graph hops via payload `edges`/`backlinks`, pre-turn preflight with an O(1) density guard, and async post-turn learning.
- **Zero-Dependency Fallback or Production Qdrant**: Connect to Qdrant (`http://localhost:6333`) with an HTTP embedding daemon (e.g. `127.0.0.1:7451/embed`) or any OpenAI `/v1/embeddings` server, or run out of the box with the embedded SQLite vector backend (`backend = "embedded"`).
- **Prefix-Cache Discipline**: Keeps the system prompt and deterministically sorted tool schemas byte-identical across turns to preserve provider KV prefix caching (tested against `deepseek-v4.1-flash-1017` and OpenAI-compatible endpoints), while bounding tool output bytes at the source.
- **Multimodal Vision Support**: Normalizes, resizes, and base64-encodes inbound images from CLI, Telegram, Discord, or WhatsApp for vision-capable models.
- **Native Rust Toolset + MCP Bridge**: Fast in-process `read_file`, `write_file`, atomic multi-edit `edit_file` (with unified diff output), `find_files`, `grep_search`, foreground/background `bash`, `manage_task`, `web_fetch` (`obscura` + fallback), `send_media`, live checklist (`update_steps`), interactive `ask_question`, reusable subagents (`invoke_subagent`, `define_subagent`, `send_message`, `manage_subagents`, `parallel_tasks`, git `worktree` isolation), and 5-field cron/interval `schedule`, plus eager and deferred (`tool_search` / `tool_call_mcp`) stdio MCP servers.
- **Multi-Session & Clean Starts by Default**: Invoking `kaede` or interacting from Telegram/Discord/WhatsApp without binding an explicit session starts cleanly in a fresh session instead of inheriting stale history. Use `kaede -c` to resume the latest session, `kaede attach <id>` or `Ctrl+S` in the TUI to jump into or share any session in real time across CLI, Telegram, Discord, and WhatsApp.
- **Antigravity-Style TUI**: Renders styled Markdown, tables, boxed code blocks, red/green inline diffs, animated reasoning spinners, interactive `ask_question` prompts, `@image` vision attachments, and a live graphical **Active Tasks & Progress** panel tracking checklists, subagents, and background jobs.

## Quick Install

### Prerequisites

- Rust toolchain (`rustc` + `cargo`, edition 2024)
- Optional: Go (`>= 1.24`) if you want the WhatsApp Multi-Device sidecar (`kaede-wa-bridge`)
- Optional: Qdrant (`http://localhost:6333`) for production vector storage (otherwise `kaede init` selects the built-in SQLite vector backend automatically)

### Build and Install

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
  kaede-memory/   Embedded Kaede Memory OS (Qdrant + SQLite, preflight, slotting)
  kaede-llm/      OpenAI-compatible SSE client, vision resizing, cache telemetry
  kaede-tools/    Native Rust tools, background jobs, stdio MCP manager
  kaede-agentd/   Central daemon, ReAct loop, subagents, scheduler, channel adapters
  kaede-cli/      `kaede` binary: TUI, CLI, daemon launcher, init, doctor, memory CLI
bridges/
  whatsapp/       Minimal Go whatsmeow sidecar speaking JSON lines over Unix socket
```

## Documentation

See [`docs/architecture.md`](docs/architecture.md) for the wire protocol, prefix-cache invariants, and memory retrieval pipeline.

## License

Apache-2.0 — see [`LICENSE`](LICENSE).
