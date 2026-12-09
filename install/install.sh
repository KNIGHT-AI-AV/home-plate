#!/bin/sh
# Home Plate installer for macOS and Linux.
#
#   curl -fsSL https://homeplate-app.pages.dev/install.sh | sh
#
# Installs the `homeplate` Python package with uv, pipx or pip, in that order of preference. When none
# of those can install it (no pip, or a system Python that refuses pip installs), it installs Home
# Plate as one self-contained file in ~/.local/bin instead: it uses only the Python standard library.
# It needs no root and changes no system settings. Builds are not code-signed.
#
# Settings (all optional):
#   HOMEPLATE_SOURCE    install from this wheel file or URL instead of the package index
#   HOMEPLATE_DOWNLOAD  where the single-file build and SHA256SUMS live
#   HOMEPLATE_BIN_DIR   where the single-file build goes (default ~/.local/bin)
#
# Uninstall: `uv tool uninstall homeplate`, `pipx uninstall homeplate`, `pip uninstall homeplate`,
# or for the single-file build: rm ~/.local/bin/homeplate
set -eu

SOURCE="${HOMEPLATE_SOURCE:-homeplate}"
DOWNLOAD="${HOMEPLATE_DOWNLOAD:-https://homeplate-app.pages.dev/download}"
BIN_DIR="${HOMEPLATE_BIN_DIR:-$HOME/.local/bin}"

find_python() {
  for py in python3 python; do
    if command -v "$py" >/dev/null 2>&1; then
      if "$py" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)' 2>/dev/null; then
        command -v "$py"
        return 0
      fi
    fi
  done
  return 1
}

fetch() {
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL "$1" -o "$2"
  elif command -v wget >/dev/null 2>&1; then
    wget -q "$1" -O "$2"
  else
    "$PY" -c 'import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])' "$1" "$2"
  fi
}

path_hint() {
  case ":$PATH:" in
    *":$1:"*) ;;
    *) echo ""; echo "Add $1 to your PATH to run homeplate from anywhere. Most Linux systems do this"
       echo "the next time you log in. For now you can run: $1/homeplate" ;;
  esac
}

# One self-contained file: a Python zipapp with a #!/usr/bin/env python3 line, made executable.
single_file_install() {
  echo "  installing the single-file build into $BIN_DIR"
  mkdir -p "$BIN_DIR"
  DEST="$BIN_DIR/homeplate"
  WORK="$(mktemp -d)"
  case "$SOURCE" in
    *.whl)
      if [ -f "$SOURCE" ]; then cp "$SOURCE" "$WORK/homeplate.whl"; else fetch "$SOURCE" "$WORK/homeplate.whl"; fi
      # A wheel of a pure-Python package holds everything a zipapp needs; repack it with the
      # standard library, offline.
      "$PY" -c '
import sys, zipapp, zipfile
from pathlib import Path
whl, stage, out = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
with zipfile.ZipFile(whl) as z:
    z.extractall(stage, [n for n in z.namelist() if n.startswith("homeplate/")])
(stage / "__main__.py").write_text("import sys\nfrom homeplate.cli import main\nsys.exit(main())\n", encoding="utf-8")
zipapp.create_archive(stage, out, interpreter="/usr/bin/env python3", compressed=True)
' "$WORK/homeplate.whl" "$WORK/app" "$WORK/homeplate"
      ;;
    *)
      fetch "$DOWNLOAD/homeplate.pyz" "$WORK/homeplate"
      fetch "$DOWNLOAD/SHA256SUMS" "$WORK/SHA256SUMS"
      WANT="$(awk '$2 ~ /(^|\/)homeplate\.pyz$/ { print $1 }' "$WORK/SHA256SUMS")"
      GOT="$("$PY" -c 'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' "$WORK/homeplate")"
      if [ -z "$WANT" ] || [ "$WANT" != "$GOT" ]; then
        rm -rf "$WORK"
        echo "The download does not match the published SHA256SUMS, so nothing was installed." >&2
        exit 1
      fi
      ;;
  esac
  chmod 755 "$WORK/homeplate"
  mv -f "$WORK/homeplate" "$DEST"
  rm -rf "$WORK"
  path_hint "$BIN_DIR"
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
    echo "  Linux:  install python3 with your package manager (for example: sudo apt install python3)"
    echo "Then run this again."
    exit 1
  fi
  if "$PY" -m pip --version >/dev/null 2>&1; then
    echo "  using pip ($PY)"
    ERR="$(mktemp)"
    if "$PY" -m pip install --user --upgrade "$SOURCE" 2>"$ERR"; then
      rm -f "$ERR"
      path_hint "$("$PY" -c 'import site, os; print(os.path.join(site.USER_BASE, "bin"))')"
    elif grep -q "externally-managed-environment" "$ERR"; then
      rm -f "$ERR"
      echo "  this system's Python does not allow pip installs"
      single_file_install
    else
      cat "$ERR" >&2
      rm -f "$ERR"
      exit 1
    fi
  else
    echo "  pip is not available for $PY"
    single_file_install
  fi
fi

echo ""
echo "Done. Try:"
echo "  homeplate scan"
echo "  homeplate pick --task chat"
