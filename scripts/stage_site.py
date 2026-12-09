"""Copy the built release (dist/) into the website so one deploy publishes it. Publishes nothing.

    python scripts/build_release.py
    python scripts/stage_site.py

Puts install.ps1 and install.sh at the site root (the one-line install commands fetch them there)
and every release file under /download/, after checking each against dist/SHA256SUMS. The staged
copies are git-ignored; site/public/download/index.html is the only tracked file in that folder.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"
PUB = ROOT / "site" / "public"
DL = PUB / "download"


def main() -> int:
    sums_file = DIST / "SHA256SUMS"
    if not sums_file.exists():
        raise SystemExit("dist/SHA256SUMS is missing: run scripts/build_release.py first")
    listed = {}
    for line in sums_file.read_text(encoding="utf-8").splitlines():
        h, name = line.split()
        listed[name] = h
    for old in DL.iterdir():
        if old.name != "index.html":
            old.unlink()
    for name, want in sorted(listed.items()):
        src = DIST / name
        got = hashlib.sha256(src.read_bytes()).hexdigest()
        if got != want:
            raise SystemExit(f"{name} does not match dist/SHA256SUMS; rebuild")
        shutil.copy2(src, DL / name)
    for name in ("SHA256SUMS", "version.json"):
        shutil.copy2(DIST / name, DL / name)
    for name in ("install.ps1", "install.sh"):
        shutil.copy2(DIST / name, PUB / name)
    ver = json.loads((DIST / "version.json").read_text(encoding="utf-8"))
    print(f"staged {len(listed)} release files for {ver['version']} into site/public/download and both installers at the site root")
    return 0


if __name__ == "__main__":
    sys.exit(main())
