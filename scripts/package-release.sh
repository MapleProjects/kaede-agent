#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARCH="$(uname -m)"
OS="$(uname -s | tr '[:upper:]' '[:lower:]')"
TARGET="${1:-${OS}-${ARCH}}"
STAGE_DIR="$ROOT/dist/kaede-${TARGET}"
ARCHIVE="$ROOT/dist/kaede-${TARGET}.tar.gz"

rm -rf "$STAGE_DIR"
mkdir -p "$STAGE_DIR"

cd "$ROOT"
cargo build --release -p kaede-cli
install -m 755 "$ROOT/target/release/kaede" "$STAGE_DIR/kaede"

if command -v go >/dev/null 2>&1; then
  (cd "$ROOT/bridges/whatsapp" && go build -o "$STAGE_DIR/kaede-wa-bridge" .)
  chmod 755 "$STAGE_DIR/kaede-wa-bridge"
fi

cp "$ROOT/README.md" "$ROOT/config.example.toml" "$ROOT/install.sh" "$ROOT/LICENSE" "$STAGE_DIR/"
tar -C "$ROOT/dist" -czf "$ARCHIVE" "kaede-${TARGET}"
sha256sum "$ARCHIVE" > "${ARCHIVE}.sha256"

echo "Built release bundle:"
echo "  $ARCHIVE"
cat "${ARCHIVE}.sha256"
