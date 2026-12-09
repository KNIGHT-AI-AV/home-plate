"""Build every release file into dist/ and write SHA256SUMS and version.json. Publishes nothing.

    python scripts/build_release.py

Outputs:
  homeplate-<version>-py3-none-any.whl   pip, uv and pipx install this (all operating systems)
  homeplate-<version>.tar.gz             source distribution
  homeplate.pyz                          single file: `python homeplate.pyz scan` (Python 3.9+, any OS)
  homeplate-js.tgz                       the JavaScript package: `npm install <url of this file>`
  install.ps1, install.sh                one-line installers
  SHA256SUMS, version.json               checksums and the version `self-update` compares against

Everything is pure Python, so one wheel serves Windows, macOS and Linux; there is nothing per-OS to
compile. Builds are not code-signed.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import zipapp
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"


def version() -> str:
    for line in (ROOT / "src" / "homeplate" / "__init__.py").read_text(encoding="utf-8").splitlines():
        if line.startswith("__version__"):
            return line.split("=", 1)[1].strip().strip('"')
    raise SystemExit("no __version__ found")


def build_packages() -> None:
    uv = shutil.which("uv")
    if uv:
        cmd = [uv, "build", "--out-dir", str(DIST), str(ROOT)]
    else:
        cmd = [sys.executable, "-m", "build", "--outdir", str(DIST), str(ROOT)]
    print("running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def build_pyz(ver: str) -> Path:
    with tempfile.TemporaryDirectory() as t:
        stage = Path(t) / "app"
        shutil.copytree(ROOT / "src" / "homeplate", stage / "homeplate",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        (stage / "__main__.py").write_text("import sys\nfrom homeplate.cli import main\nsys.exit(main())\n", encoding="utf-8")
        shutil.copy2(ROOT / "LICENSE", stage / "LICENSE")  # MIT: the notice travels with every copy
        out = DIST / "homeplate.pyz"
        zipapp.create_archive(stage, out, interpreter="/usr/bin/env python3", compressed=True)
    return out


def build_js(ver: str) -> Path:
    """npm pack of sdk/js, under a stable name so install instructions never go stale."""
    pkg = json.loads((ROOT / "sdk" / "js" / "package.json").read_text(encoding="utf-8"))
    if pkg["version"] != ver:
        raise SystemExit(f"sdk/js/package.json is {pkg['version']}, the Python package is {ver}")
    npm = shutil.which("npm")
    if not npm:
        raise SystemExit("npm is needed to pack the JavaScript package")
    with tempfile.TemporaryDirectory() as t:
        subprocess.run([npm, "pack", "--silent", "--pack-destination", t], cwd=ROOT / "sdk" / "js", check=True,
                       stdout=subprocess.DEVNULL)
        packed = next(Path(t).glob("*.tgz"))
        out = DIST / "homeplate-js.tgz"
        shutil.move(str(packed), out)
    return out


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ver = version()
    if DIST.exists():
        shutil.rmtree(DIST)
    DIST.mkdir()
    build_packages()
    build_pyz(ver)
    build_js(ver)
    for name in ("install.ps1", "install.sh"):
        shutil.copy2(ROOT / "install" / name, DIST / name)
    files = sorted(p for p in DIST.iterdir() if p.is_file() and not p.name.startswith("."))
    sums = "".join(f"{sha256(p)}  {p.name}\n" for p in files)
    (DIST / "SHA256SUMS").write_text(sums, encoding="utf-8", newline="\n")
    wheel = next(p.name for p in files if p.suffix == ".whl")
    (DIST / "version.json").write_text(json.dumps({"version": ver, "wheel": wheel, "pyz": "homeplate.pyz",
                                                   "js": "homeplate-js.tgz", "signed": False}, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(sums, end="")
    print(f"built {len(files)} files for {ver} in {DIST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
