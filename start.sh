#!/usr/bin/env bash
# =============================================================================
# DraftSage One-Click Launcher (macOS & Linux)
# - Zero manual virtual environment activation needed
# - Auto-installs Python backend & builds React UI on first run
# - Automatically opens http://127.0.0.1:8765 in your default browser
#
# Usage:
#   ./start.sh                    # First-run setup (if needed) + launch UI
#   ./start.sh --setup-only       # Install dependencies & build UI without starting
#   ./start.sh --reinstall        # Force reinstall dependencies & rebuild UI
#   ./start.sh --install-command  # Add global `draftsage` command to ~/.local/bin
#   ./start.sh --no-open          # Launch without auto-opening browser
#   ./start.sh --port 8765        # Custom port
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

VENV_DIR="$SCRIPT_DIR/.venv"
VENV_PY="$VENV_DIR/bin/python"
STAMP_FILE="$VENV_DIR/.draftsage_ready"

SETUP_ONLY=false
REINSTALL=false
INSTALL_CMD=false
WITH_ANTIGRAVITY=false
CLI_ARGS=()

for arg in "$@"; do
  case "$arg" in
    --setup-only)
      SETUP_ONLY=true
      ;;
    --reinstall)
      REINSTALL=true
      ;;
    --install-command)
      INSTALL_CMD=true
      ;;
    --with-antigravity)
      WITH_ANTIGRAVITY=true
      ;;
    --help|-h)
      cat <<'EOF'
DraftSage One-Click Launcher (macOS / Linux)

Usage:
  ./start.sh                    Auto-setup (first run) and launch DraftSage UI
  ./start.sh --setup-only       Install/update backend & frontend without starting
  ./start.sh --reinstall        Force clean reinstall of backend & frontend
  ./start.sh --with-antigravity Also install optional google-antigravity Python SDK
  ./start.sh --install-command  Install global `draftsage` command in ~/.local/bin
  ./start.sh --no-open          Start server without opening a browser tab
  ./start.sh --port <PORT>      Use a custom port (default: 8765)
EOF
      exit 0
      ;;
    *)
      CLI_ARGS+=("$arg")
      ;;
  esac
done

find_python() {
  for candidate in python3.13 python3.12 python3.11 python3 python; do
    if command -v "$candidate" >/dev/null 2>&1; then
      if "$candidate" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' >/dev/null 2>&1; then
        command -v "$candidate"
        return 0
      fi
    fi
  done
  return 1
}

needs_setup() {
  if [ "$REINSTALL" = true ]; then
    return 0
  fi
  if [ ! -x "$VENV_PY" ] || [ ! -f "$STAMP_FILE" ]; then
    return 0
  fi
  if [ "$SCRIPT_DIR/pyproject.toml" -nt "$STAMP_FILE" ]; then
    return 0
  fi
  return 1
}

if needs_setup; then
  echo ""
  echo "  [DraftSage] First-time setup — configuring isolated environment..."
  PYTHON_BIN="$(find_python || true)"
  if [ -z "$PYTHON_BIN" ]; then
    echo ""
    echo "  ERROR: Python 3.11 or newer was not found on your PATH."
    echo "  Please install Python 3.11+ from https://www.python.org/downloads/ and re-run ./start.sh."
    echo ""
    exit 1
  fi

  if [ "$REINSTALL" = true ] || [ ! -x "$VENV_PY" ]; then
    echo "  -> Creating local Python environment (.venv) using $PYTHON_BIN..."
    "$PYTHON_BIN" -m venv "$VENV_DIR"
  fi

  echo "  -> Installing DraftSage Python packages..."
  "$VENV_PY" -m pip install --upgrade pip --quiet
  if [ "$WITH_ANTIGRAVITY" = true ]; then
    "$VENV_PY" -m pip install -e ".[antigravity]"
  else
    "$VENV_PY" -m pip install -e .
  fi

  touch "$STAMP_FILE"
fi

# Build frontend automatically if missing or --reinstall requested
if [ "$REINSTALL" = true ] || [ ! -f "$SCRIPT_DIR/frontend/dist/index.html" ]; then
  if command -v npm >/dev/null 2>&1; then
    echo "  -> Building DraftSage War-Room UI (frontend/dist)..."
    (
      cd "$SCRIPT_DIR/frontend"
      if [ -f package-lock.json ] && [ ! -d node_modules ]; then
        npm ci
      elif [ ! -d node_modules ] || [ "$REINSTALL" = true ]; then
        npm install
      fi
      npm run build
    )
  else
    echo ""
    echo "  WARNING: Node.js / npm not found, so frontend/dist could not be built."
    echo "  Install Node.js 20+ from https://nodejs.org/ and re-run ./start.sh --reinstall."
    echo ""
  fi
fi

# Seed local gitignored .env from template on first run if absent
if [ ! -f "$SCRIPT_DIR/.env" ] && [ -f "$SCRIPT_DIR/.env.example" ]; then
  cp "$SCRIPT_DIR/.env.example" "$SCRIPT_DIR/.env"
  chmod 600 "$SCRIPT_DIR/.env" 2>/dev/null || true
fi

if [ "$INSTALL_CMD" = true ]; then
  TARGET_DIR="$HOME/.local/bin"
  TARGET_BIN="$TARGET_DIR/draftsage"
  mkdir -p "$TARGET_DIR"
  cat > "$TARGET_BIN" <<EOF
#!/usr/bin/env bash
exec "$SCRIPT_DIR/start.sh" "\$@"
EOF
  chmod +x "$TARGET_BIN"
  echo ""
  echo "  [DraftSage] Installed global command: $TARGET_BIN"
  case ":$PATH:" in
    *":$TARGET_DIR:"*)
      echo "  You can now run 'draftsage' from ANY terminal without activating a virtual environment!"
      ;;
    *)
      echo "  Add this line to your ~/.zshrc or ~/.bashrc to run 'draftsage' anywhere:"
      echo "    export PATH=\"\$HOME/.local/bin:\$PATH\""
      ;;
  esac
  echo ""
  if [ "$SETUP_ONLY" = true ]; then
    exit 0
  fi
fi

if [ "$SETUP_ONLY" = true ]; then
  echo ""
  echo "  [DraftSage] Setup complete! Run ./start.sh anytime to launch."
  echo ""
  exit 0
fi

exec "$VENV_PY" -m draftsage.cli "${CLI_ARGS[@]}"
