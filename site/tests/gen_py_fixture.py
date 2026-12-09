"""Regenerate fixtures/py-verdicts.json: the Python client's catalog-only verdicts for every site tier
and task, so the site's JavaScript tier logic can be checked against the command line's.

    python site/tests/gen_py_fixture.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))

from homeplate import catalog  # noqa: E402
from homeplate.logic import suggest_downloads  # noqa: E402
from homeplate.mcp_server import tier_hardware  # noqa: E402
from homeplate.tasks import TASKS  # noqa: E402

TIERS = {
    "cpu16": dict(vram_gb=0, ram_gb=16), "gpu8": dict(vram_gb=8, ram_gb=16), "gpu12": dict(vram_gb=12, ram_gb=32),
    "gpu16": dict(vram_gb=16, ram_gb=32), "gpu24": dict(vram_gb=24, ram_gb=32),
    "mac16": dict(vram_gb=16, apple=True), "mac32": dict(vram_gb=32, apple=True), "mac64": dict(vram_gb=64, apple=True),
}

cat = catalog._seed()
out = {"catalog_generated_at": cat.get("generated_at"), "tiers": {}}
for tid, kw in TIERS.items():
    hw = tier_hardware(**kw)
    out["tiers"][tid] = {}
    for task in TASKS:
        rows = suggest_downloads(task, hw, cat, set(), limit=999)
        out["tiers"][tid][task] = [[r["id"], r["verdict"], r["artifact"]["size_bytes"]] for r in rows]
path = os.path.join(HERE, "fixtures", "py-verdicts.json")
with open(path, "w", encoding="utf-8", newline="\n") as f:
    json.dump(out, f, indent=1)
print("wrote", path)
