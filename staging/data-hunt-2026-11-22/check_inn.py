#!/usr/bin/env python3
"""Usage: python3 staging/data-hunt-2026-11-22/check_inn.py INN [INN...]
Prints BLOCKED (with reason) or OK for each INN. Uses the repo's own guards."""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline"))
import guards
split = {x.lower() for x in guards.heldout(ROOT)}
fresh = set()
fd = ROOT / "src/neurocascade/benchmark/v2/truth_fresh/drugs.json"
if fd.exists():
    d = json.loads(fd.read_text())
    items = d if isinstance(d, list) else d.get("drugs", d)
    for x in items:
        fresh.add((x if isinstance(x, str) else x.get("inn", x.get("name", ""))).lower())
for inn in sys.argv[1:]:
    k = inn.strip().lower(); r = []
    if k in split: r.append("P28.1 split held-out")
    if guards.v2_heldout(k): r.append("v2 hash held-out")
    if k in fresh: r.append("P34 fresh held-out")
    print(f"{inn}: " + ("BLOCKED (" + "; ".join(r) + ")" if r else "OK"))
