#!/bin/sh
# Home Plate installer for macOS and Linux.
#
#   curl -fsSL https://homeplate-app.pages.dev/install.sh | sh
#
# Installs the `homeplate` Python package with uv, pipx or pip, in that order of preference.
# It needs no root and changes no system settings. Builds are not code-signed.
# Set HOMEPLATE_SOURCE to install from a specific wheel file or URL instead of the package index.
set -eu

SOURCE="${HOMEPLATE_SOURCE:-homeplate}"

find_python() {
  for py in python3 python; do
    if command -v "$py" >/dev/null 2>&1; then
      if "$py" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)' 2>/dev/null; then
        echo "$py"
        return 0
      fi
    fi
  done
  return 1
}

echo "Installing Home Plate..."
if command -v uv >/dev/null 2>&1; then
  echo "  using uv"
  uv tool install --force "$SOURCE"
  [ -n "${HOMEPLATE_NO_MODIFY_PATH:-}" ] || uv tool update-shell >/dev/null 2>&1 || true
elif command -v pipx >/dev/null 2>&1; then
  echo "  using pipx"
  pipx install --force "$SOURCE"
else
  if ! PY="$(find_python)"; then
    echo ""
    echo "Home Plate needs Python 3.9 or newer."
    echo "  macOS:  install it from https://www.python.org/downloads/ or with: brew install python"
    echo "  Linux:  install python3 and python3-pip with your package manager"
    echo "Then run this again."
    exit 1
  fi
  echo "  using pip ($PY)"
  if ! "$PY" -m pip install --user --upgrade "$SOURCE" 2>/tmp/homeplate-pip.err; then
    if grep -q "externally-managed-environment" /tmp/homeplate-pip.err 2>/dev/null; then
      echo ""
      echo "This system's Python does not allow pip installs. Install pipx (for example: sudo apt install pipx,"
      echo "or brew install pipx), then run this again."
      exit 1
    fi
    cat /tmp/homeplate-pip.err >&2
    exit 1
  fi
  BIN="$("$PY" -c 'import site, os; print(os.path.join(site.USER_BASE, "bin"))')"
  case ":$PATH:" in
    *":$BIN:"*) ;;
    *) echo ""; echo "Add $BIN to your PATH to run homeplate from anywhere (or run: $PY -m homeplate)." ;;
  esac
fi

echo ""
echo "Done. Try:"
echo "  homeplate scan"
echo "  homeplate pick --task chat"
