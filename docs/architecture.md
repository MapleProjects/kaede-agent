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
                                       +---> Kaede Memory (Qdrant + native FastEmbed Jina ONNX)
                                       +---> LLM SSE Client (CheaperInference / OpenAI)
                                       +---> Native Rust Tools + MCP stdio children
```

External coding agents (Claude Code, Codex, Antigravity, OpenCode) can connect to the same Qdrant collection and embeddings via `kaede memory mcp`, while Kaede Agent itself calls Kaede Memory natively without an MCP layer.

## 2. Prefix-Cache Invariants

To maximize KV prefix cache hits on DeepSeek / OpenAI-compatible APIs:

1. The `system` message is loaded once from config (`prompt.system_prompt` or `prompt.soul_path`) and never mutated per turn with timestamps or variable memory snippets.
2. Tool definitions from `ToolRegistry::tool_definitions` are sorted alphabetically by `function.name` on every call; situational native groups (`ui_*`, `see`/`act`/`web`, `power`) stay deferred behind `tool_search` and `tool_call_mcp(server="native", ...)` to keep the fixed tool schema payload compact while remaining directly callable.
3. Pre-turn memory/workflow hits and runtime gates (`KaedeMemory::preflight` + `agent_guard`) are stored on the user turn (`preflight_context`) and emitted as a trailing `system` message on the request, keeping prior turns append-only and byte-identical.
4. Any tool output exceeding `prompt.max_tool_output_bytes` is minified as RFC 8259 JSON first and, only if it still exceeds the cap, persisted verbatim to `~/.local/share/kaede-agent/blobs/` and truncated before entering conversation history.
5. Deterministic, byte-preserving RFC 8259 Section 2 JSON minification (`kaede-core::json_minify`, re-exported by `kaede-llm`) strips insignificant whitespace (`%x20`, `%x09`, `%x0A`, `%x0D`) from valid JSON payloads during `build_payload_with_reasoning_style`, `KaedeMemory::preflight_with_workflows`, `KaedeMemory::recall_with_hits`, and `build_correction_directive`, preserving exact key order, duplicate keys, number lexemes, and string escapes while keeping embeddings, `PreflightCache`, wire payloads, `ResponseCache` keys, and byte budgets aligned.
6. Pre-turn `preflight` renders all memory kinds header-only (~20-35 tokens per candidate, matching `workflow` lazy recall) and keeps `procedure` header-only in search recalls; full bodies load on demand via `memory_recall(ids="...")` or `workflow(action="get", id="...")`, and credential matching scans only prompt/summaries instead of full memory bodies.

## 3. Kaede Memory OS, Workflows & Credential Vault

`crates/kaede-memory` implements the Kaede Memory OS natively in Rust directly against Qdrant and FastEmbed (`jinaai/jina-embeddings-v2-base-es`, 768 dims, sharing an optional local `127.0.0.1:7451` `/embed` daemon when running):

- Deterministic `uuid5` point IDs under the canonical `kaede-recall-mcp/point` namespace and SHA-256 `content_hash(kind, normalized_text)` deduplication.
- Dynamic `EntityRegistry` built from backend `entities` facets with a 12% IDF ceiling and morphological identifier extraction (`extract_identifiers`).
- Single-vectorization recall combining global search, entity-filtered slot search, exact path/file/hex lane (`+0.08`), additive entity bonuses (`+0.04` / `+0.02`, cap `+0.06`, floor `0.30`), dual-body opening (`<= 0.015` tie, `<= 0.047` complementary, `<= 0.09` high-confidence shared entity), and payload graph traversal (`edges` / `backlinks`).
- Pre-turn `preflight` executes in-process with an O(1) greeting guard, workflow-first recall (even on short 2-word prompts), and an in-memory 900s bounded cache invalidated immediately on writes, updates, or deletes.
- **Evolving Workflows (`kind = "workflow"`)**: Stored inside `KaedeMemory` with structured steps, triggers, observations, and avoid-rules. The daemon surfaces matched workflows at turn start, prompts workflow evaluation/minimization in the final checklist step & completion audit (`workflow(record_run)` vs `workflow(optimize)`), and passes execution traces to async `auto_learn`.
- **Encrypted Credential Vault (`vault.db` + `vault.key`)**: Secrets are encrypted individually with ChaCha20-Poly1305 (`ring::aead`) and a 96-bit random nonce per entry, organized as a `category / service / label` tree with tag/entity scoring, and linked bilaterally to workflows/memories via non-secret `kind = "credential"` index pointers.
- **Runtime Progress Monitor (`agent_guard.rs`)**: Tracks tool failures (including non-zero `bash` exit codes) and target repetition inside `run_turn`, triggering targeted `web_search` / `web_fetch` / `memory_recall` escalation only when stagnation occurs.

## 4. WhatsApp Sidecar IPC

`bridges/whatsapp` (`kaede-wa-bridge`) isolates WhatsApp Multi-Device Signal/Noise protocol handling inside a tiny Go binary using `whatsmeow` + pure-Go SQLite (`modernc.org/sqlite`). It communicates with `kaede-agentd` using newline-delimited JSON over `~/.local/share/kaede-agent/wa-bridge.sock`:

- Bridge -> Daemon: `{"type":"qr","code":"..."}`, `{"type":"connected"}`, `{"type":"message","jid":"...","text":"...","image_path":"..."}`
- Daemon -> Bridge: `{"type":"typing","jid":"..."}`, `{"type":"send_text","jid":"...","text":"..."}`, `{"type":"send_media","jid":"...","path":"...","kind":"photo|document","caption":"..."}`
