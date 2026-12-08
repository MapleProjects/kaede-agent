# Kaede Agent

Fast, modular AI agent runtime written in Rust with **Kaede Memory** built directly into its core. Designed for minimal RAM footprint, maximum provider prefix-cache reuse, native Rust tool execution, MCP interoperability, and real-time shared sessions across CLI/TUI, Telegram, and WhatsApp.

## Features

- **Embedded Kaede Memory OS (`kaede-memory`)**: Typed vector nodes (`fact`, `preference`, `profile`, `decision`, `problem`, `procedure`, `trace`, `doc`), deterministic `uuid5` point IDs, dynamic entity slotting without hardcoded vocabularies, dual-body progressive retrieval under a hard byte cap, graph hops via payload `edges`/`backlinks`, pre-turn preflight with an O(1) density guard, and async post-turn learning.
- **Zero-Dependency Fallback or Production Qdrant**: Connect to Qdrant (`http://localhost:6333`) with an HTTP embedding daemon (e.g. `127.0.0.1:7451/embed`) or any OpenAI `/v1/embeddings` server, or run out of the box with the embedded SQLite vector backend (`backend = "embedded"`).
- **Prefix-Cache Discipline**: Keeps the system prompt and deterministically sorted tool schemas byte-identical across turns to preserve provider KV prefix caching (tested against `deepseek-v4.1-flash-1017` and OpenAI-compatible endpoints), while bounding tool output bytes at the source.
- **Multimodal Vision Support**: Normalizes, resizes, and base64-encodes inbound images from CLI, Telegram, or WhatsApp for vision-capable models.
- **Native Rust Toolset + MCP Bridge**: Fast in-process `read_file`, `write_file`, `edit_file`, `find_files`, `grep_search`, foreground/background `bash`, `web_fetch` (with `obscura` integration), `send_media`, `spawn_task`, and `schedule_task`, plus eager and deferred (`tool_search` / `tool_call_mcp`) stdio MCP servers.
- **Real-Time Shared Sessions**: A single central daemon (`kaede-agentd`) owns sessions in SQLite WAL and streams events live over Unix socket and WebSocket (`127.0.0.1:7460`). Messages from Telegram, WhatsApp, or terminal TUI share the same timeline and update simultaneously across every open interface, with hot commands (`/session`, `/route`, `/cwd`, `/model`, `/abort`).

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
```

3. Verify your setup:

```bash
kaede doctor
```

4. Start the daemon and open the interactive TUI:

```bash
systemctl --user enable --now kaede-agentd.service
kaede
```

Or run one-shot prompts from anywhere:

```bash
kaede ask "Summarize the repository structure"
```

### Pairing WhatsApp

Enable `[channels.whatsapp]` in `~/.config/kaede-agent/config.toml`, add your allowed JIDs (`"1234567890@s.whatsapp.net"`), and run:

```bash
kaede whatsapp pair
```

Scan the terminal QR code from WhatsApp Linked Devices, then restart `kaede-agentd.service`.

## Hot Session Commands

Works identically in the TUI, Telegram, and WhatsApp:

- `/session <id>` or `/attach <id>` — switch active session without restarting
- `/new [id]` — start a fresh session
- `/route all|origin|telegram|whatsapp|tui` — change real-time delivery targets on the fly
- `/cwd <path>` — change active workspace directory
- `/model <id>` — switch model for the current session
- `/compact` — summarize older turns to reclaim context
- `/abort` — cancel the current in-flight run
- `/status` / `/sessions` — inspect cache hit ratio, active model, and open sessions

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
