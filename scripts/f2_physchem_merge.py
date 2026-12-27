"""Merge curated F2 physchem records into src/neurocascade/benchmark/physchem.json.

Reads a curation table (JSON, drug -> record) from the path given as argv[1],
validates that every record carries the fields the P29.6 arm and its tests
require, and writes the merged file back with stable key order. Refuses to
overwrite an existing drug record unless --force is given, so a curation pass
cannot silently restate a frozen input.
"""
import json
import sys
from pathlib import Path

TARGET = Path("src/neurocascade/benchmark/physchem.json")
REQUIRED = ("chembl_id", "logp", "logp_source", "pka_source",
            "ionization_class", "rb", "rb_basis", "rb_source")


def main(argv):
    if len(argv) < 2:
        print("usage: merge_physchem.py <curation.json> [--force]", file=sys.stderr)
        return 2
    force = "--force" in argv
    curation = json.loads(Path(argv[1]).read_text())
    blob = json.loads(TARGET.read_text())
    drugs = blob["drugs"]
    added = []
    for inn, rec in curation.items():
        missing = [f for f in REQUIRED if f not in rec or rec[f] in (None, "")]
        if missing:
            print(f"REFUSED {inn}: missing {missing}", file=sys.stderr)
            return 1
        if rec["ionization_class"] not in {"base", "neutral", "acid"}:
            print(f"REFUSED {inn}: bad ionization_class", file=sys.stderr)
            return 1
        if rec["rb_basis"] not in {"measured", "default"}:
            print(f"REFUSED {inn}: rb_basis must be measured or default",
                  file=sys.stderr)
            return 1
        if rec["rb_basis"] == "default" and "searched-and-empty" not in rec["rb_source"]:
            print(f"REFUSED {inn}: a default Rb must record searched-and-empty",
                  file=sys.stderr)
            return 1
        if rec["rb_basis"] == "measured" and not rec.get("rb_pmid", "").isdigit():
            print(f"REFUSED {inn}: a measured Rb must cite a numeric PMID",
                  file=sys.stderr)
            return 1
        if inn in drugs and not force:
            print(f"REFUSED {inn}: already present (use --force)", file=sys.stderr)
            return 1
        drugs[inn] = rec
        added.append(inn)
    # keep the existing records in their current order (a reordering would
    # bury the real diff) and append the new ones alphabetically
    existing = [k for k in drugs if k not in added]
    blob["drugs"] = {k: drugs[k] for k in existing + sorted(added)}
    TARGET.write_text(json.dumps(blob, indent=2, sort_keys=False) + "\n")
    print("merged:", ", ".join(added))
    print("physchem records now:", len(blob["drugs"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
