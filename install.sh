#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN_DIR="${HOME}/.local/bin"
mkdir -p "$BIN_DIR"

echo "Building kaede CLI & daemon (release)..."
cd "$ROOT"
cargo build --release -p kaede-cli
install -m 755 "$ROOT/target/release/kaede" "$BIN_DIR/kaede"
echo "Installed $BIN_DIR/kaede"

if command -v go >/dev/null 2>&1; then
  echo "Building WhatsApp Multi-Device sidecar (kaede-wa-bridge)..."
  (cd "$ROOT/bridges/whatsapp" && go mod tidy && go build -o "$BIN_DIR/kaede-wa-bridge" .)
  echo "Installed $BIN_DIR/kaede-wa-bridge"
else
  echo "Go not found; skipping WhatsApp sidecar build (Telegram and CLI/TUI work without it)."
fi

echo "Initializing Kaede Agent config..."
"$BIN_DIR/kaede" init
echo "Done. Review ~/.config/kaede-agent/config.toml and ~/.config/kaede-agent/.env, then run: $BIN_DIR/kaede doctor"
