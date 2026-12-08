# Kaede Agent Architecture

## 1. Hub-and-Spoke Daemon

`kaede-agentd` runs as a single user service listening on:

- Unix domain socket (`~/.local/share/kaede-agent/kaede.sock`) for local TUI/CLI attach
- WebSocket (`ws://127.0.0.1:7460/ws`) and health endpoint (`GET /health`)

Every channel adapter (`Telegram`, `WhatsApp`, `Cron`, `Tui`, `Cli`) writes user messages into the same SQLite WAL database (`~/.local/share/kaede-agent/state.db`) and subscribes to the broadcast `ServerEvent` channel.

```text
  TUI / CLI  <-- Unix / WS -->
  Telegram   <-- Bot API   -->  [ kaede-agentd ] ---> SQLite WAL (state.db)
  WhatsApp   <-- Go socket -->         |
                                       +---> Embedded Kaede Memory (Qdrant / SQLite)
                                       +---> LLM SSE Client (CheaperInference / OpenAI)
                                       +---> Native Rust Tools + MCP stdio children
```

## 2. Prefix-Cache Invariants

To maximize KV prefix cache hits on DeepSeek / OpenAI-compatible APIs:

1. The `system` message is loaded once from config (`prompt.system_prompt` or `prompt.soul_path`) and never mutated per turn with timestamps or variable memory snippets.
2. Tool definitions from `ToolRegistry::tool_definitions` are sorted alphabetically by `function.name` on every call.
3. Pre-turn memory hits from `KaedeMemory::preflight` are stored on the user turn (`preflight_context`) and prepended inside that specific `user` message as `<kaede_memory>...</kaede_memory>`, keeping prior turns append-only and byte-identical.
4. Any tool output exceeding `prompt.max_tool_output_bytes` is persisted to `~/.local/share/kaede-agent/blobs/` and truncated at source before entering conversation history.

## 3. Embedded Kaede Memory OS

`crates/kaede-memory` mirrors the Kaede Memory OS specification natively in Rust:

- Deterministic `uuid5` point IDs under the canonical `kaede-recall-mcp/point` namespace and SHA-256 `content_hash(kind, normalized_text)` deduplication.
- Dynamic `EntityRegistry` built from backend `entities` facets with a 12% IDF ceiling and morphological identifier extraction (`extract_identifiers`).
- Single-vectorization recall combining global search, entity-filtered slot search, exact path/file/hex lane (`+0.08`), additive entity bonuses (`+0.04` / `+0.02`, cap `+0.06`, floor `0.30`), dual-body opening (`<= 0.015` tie, `<= 0.047` complementary, `<= 0.09` high-confidence shared entity), and payload graph traversal (`edges` / `backlinks`).
- Pre-turn `preflight` executes in-process with an O(1) non-user skip, short/low-density filter, and an in-memory 900s bounded cache invalidated immediately on writes, updates, or deletes.

## 4. WhatsApp Sidecar IPC

`bridges/whatsapp` (`kaede-wa-bridge`) isolates WhatsApp Multi-Device Signal/Noise protocol handling inside a tiny Go binary using `whatsmeow` + pure-Go SQLite (`modernc.org/sqlite`). It communicates with `kaede-agentd` using newline-delimited JSON over `~/.local/share/kaede-agent/wa-bridge.sock`:

- Bridge -> Daemon: `{"type":"qr","code":"..."}`, `{"type":"connected"}`, `{"type":"message","jid":"...","text":"...","image_path":"..."}`
- Daemon -> Bridge: `{"type":"typing","jid":"..."}`, `{"type":"send_text","jid":"...","text":"..."}`, `{"type":"send_media","jid":"...","path":"...","kind":"photo|document","caption":"..."}`
