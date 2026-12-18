#!/usr/bin/env bash
set -euo pipefail

# Kaede Agent universal one-command installer.
# Works both from a local git clone (`./install.sh`) and directly via:
#   curl -fsSL https://raw.githubusercontent.com/MapleProjects/kaede-agent/main/install.sh | bash

REPO="${KAEDE_REPO:-MapleProjects/kaede-agent}"
BIN_DIR="${KAEDE_BIN_DIR:-${HOME}/.local/bin}"
FROM_SOURCE=0
RUN_INIT=1
NON_INTERACTIVE=0
SETUP_MCP=0

while [ $# -gt 0 ]; do
  case "$1" in
    --from-source) FROM_SOURCE=1 ;;
    --no-init) RUN_INIT=0 ;;
    --non-interactive) NON_INTERACTIVE=1 ;;
    --setup-mcp) SETUP_MCP=1 ;;
    --prefix)
      shift
      BIN_DIR="${1:?missing value for --prefix}"
      ;;
    --repo)
      shift
      REPO="${1:?missing value for --repo}"
      ;;
    -h|--help)
      cat <<'EOF'
Usage: install.sh [OPTIONS]

Options:
  --from-source       Always compile from source instead of downloading a release binary
  --prefix <dir>      Target bin directory (default: ~/.local/bin)
  --non-interactive   Pass --non-interactive to `kaede init`
  --setup-mcp         Register `kaede memory mcp` in detected external agents (Claude Code, Codex, Antigravity)
  --no-init           Install binaries only, skip `kaede init` (which verifies/installs Qdrant & Jina model)
  --repo <owner/name> GitHub repository slug (default: MapleProjects/kaede-agent)
EOF
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
  shift
done

mkdir -p "$BIN_DIR"

detect_target() {
  local os arch
  os="$(uname -s | tr '[:upper:]' '[:lower:]')"
  arch="$(uname -m)"
  case "${os}:${arch}" in
    linux:x86_64) echo "linux-x86_64" ;;
    linux:aarch64|linux:arm64) echo "linux-aarch64" ;;
    *) echo "" ;;
  esac
}

ensure_cargo() {
  if command -v cargo >/dev/null 2>&1; then
    return 0
  fi
  if [ -x "${HOME}/.cargo/bin/cargo" ]; then
    export PATH="${HOME}/.cargo/bin:${PATH}"
    return 0
  fi
  if command -v curl >/dev/null 2>&1; then
    echo "Rust toolchain not found. Installing rustup cleanly..."
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal
    export PATH="${HOME}/.cargo/bin:${PATH}"
    return 0
  fi
  echo "Error: Rust toolchain (cargo) and curl are missing. Install Rust from https://rustup.rs and retry." >&2
  exit 1
}

build_from_source() {
  local src_dir="$1"
  ensure_cargo
  echo "Building kaede CLI & daemon from source (release)..."
  (cd "$src_dir" && cargo build --release -p kaede-cli)
  install -m 755 "$src_dir/target/release/kaede" "$BIN_DIR/kaede"
  echo "Installed $BIN_DIR/kaede"

  if command -v go >/dev/null 2>&1; then
    echo "Building WhatsApp Multi-Device sidecar (kaede-wa-bridge)..."
    (cd "$src_dir/bridges/whatsapp" && go build -o "$BIN_DIR/kaede-wa-bridge" .)
    chmod 755 "$BIN_DIR/kaede-wa-bridge"
    echo "Installed $BIN_DIR/kaede-wa-bridge"
  else
    echo "Go not found; skipping optional WhatsApp sidecar build (CLI/TUI, memory, vault, Telegram, and Discord work without it)."
  fi
}

try_download_release() {
  local target="$1"
  [ -z "$target" ] && return 1
  command -v curl >/dev/null 2>&1 || return 1
  command -v tar >/dev/null 2>&1 || return 1

  local url="https://github.com/${REPO}/releases/latest/download/kaede-${target}.tar.gz"
  local tmp
  tmp="$(mktemp -d)"
  trap 'rm -rf "$tmp"' RETURN

  echo "Checking prebuilt release bundle (${target})..."
  if curl -fsSL --connect-timeout 8 "$url" -o "$tmp/kaede.tar.gz" 2>/dev/null; then
    tar -xzf "$tmp/kaede.tar.gz" -C "$tmp"
    local kaede_bin bridge_bin
    kaede_bin="$(find "$tmp" -type f -name 'kaede' | head -n 1 || true)"
    if [ -n "$kaede_bin" ]; then
      install -m 755 "$kaede_bin" "$BIN_DIR/kaede"
      echo "Installed prebuilt $BIN_DIR/kaede"
      bridge_bin="$(find "$tmp" -type f -name 'kaede-wa-bridge' | head -n 1 || true)"
      if [ -n "$bridge_bin" ]; then
        install -m 755 "$bridge_bin" "$BIN_DIR/kaede-wa-bridge"
        echo "Installed prebuilt $BIN_DIR/kaede-wa-bridge"
      fi
      return 0
    fi
  fi
  return 1
}

SCRIPT_DIR=""
if [ -n "${BASH_SOURCE[0]:-}" ] && [ -f "${BASH_SOURCE[0]}" ]; then
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi

if [ -n "$SCRIPT_DIR" ] && [ -f "$SCRIPT_DIR/Cargo.toml" ] && [ -d "$SCRIPT_DIR/crates/kaede-cli" ]; then
  build_from_source "$SCRIPT_DIR"
else
  TARGET="$(detect_target)"
  if [ "$FROM_SOURCE" -eq 0 ] && try_download_release "$TARGET"; then
    :
  else
    command -v git >/dev/null 2>&1 || { echo "Error: git is required to clone ${REPO}" >&2; exit 1; }
    CLONE_DIR="$(mktemp -d)"
    trap 'rm -rf "$CLONE_DIR"' EXIT
    echo "Cloning https://github.com/${REPO}.git..."
    git clone --depth 1 "https://github.com/${REPO}.git" "$CLONE_DIR"
    build_from_source "$CLONE_DIR"
  fi
fi

ensure_path_hint() {
  case ":${PATH}:" in
    *":${BIN_DIR}:"*) return 0 ;;
  esac
  local rc_updated=0
  for rc in "${HOME}/.bashrc" "${HOME}/.zshrc"; do
    if [ -f "$rc" ] && ! grep -q "$BIN_DIR" "$rc" 2>/dev/null; then
      printf '\nexport PATH="%s:$PATH"\n' "$BIN_DIR" >> "$rc"
      rc_updated=1
    fi
  done
  if [ "$rc_updated" -eq 1 ]; then
    echo "Added ${BIN_DIR} to PATH in shell profile (open a new shell or run: export PATH=\"${BIN_DIR}:\$PATH\")."
  else
    echo "Note: add ${BIN_DIR} to PATH: export PATH=\"${BIN_DIR}:\$PATH\""
  fi
}

ensure_path_hint

if [ "$RUN_INIT" -eq 1 ]; then
  echo "Initializing Kaede Agent (verifying Qdrant, FastEmbed Jina model, Vault, and units)..."
  INIT_ARGS=()
  [ "$SETUP_MCP" -eq 1 ] && INIT_ARGS+=(--setup-mcp)
  if [ "$NON_INTERACTIVE" -eq 1 ] || [ ! -t 0 ]; then
    "$BIN_DIR/kaede" init --non-interactive "${INIT_ARGS[@]}"
    echo "Tip: run 'kaede init --force' in your terminal to pick your LLM provider & API key interactively."
  else
    "$BIN_DIR/kaede" init "${INIT_ARGS[@]}"
  fi
fi

echo "Installation complete. Verify with: $BIN_DIR/kaede doctor"
