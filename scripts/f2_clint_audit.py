#!/usr/bin/env python3
"""F2 audit: which human-CLint rows the loader pools that are not whole-liver
in-vitro CLint at all.

``_liver_clint`` groups human CLint measurements by (matrix, bound, units),
reduces each ChEMBL *reference* to its geometric mean, drops a reference more
than ``CLINT_REF_OUTLIER_FOLD`` from the median of the others as unit-suspect,
and returns the median of what is left. The reject list screens descriptions for
brain, intestine, cytosol, S9, reactive-metabolite and transporter rows.

It does not screen **single-enzyme** rows. A ChEMBL row described as
"CYP2C19-mediated intrinsic clearance" or "Intrinsic clearance in recombinant
human UGT1A4" carries matrix "microsomes" and per-protein units, so it is pooled
as if it were a whole-microsome depletion CLint, which it is not: one pathway or
one recombinant enzyme is a fraction of total metabolism and reads orders of
magnitude lower. Pooled into a reference median, such rows pull the aggregate
down.

This script reports, per split drug and without printing any truth value:
  * the reference groups the loader would pool, with their geometric means;
  * which of those references are single-enzyme rows by description;
  * what the aggregate is now, and what it would be with those references
    excluded, for TRAIN drugs. For held-out drugs it reports only whether the
    aggregate WOULD move, not by how much, so that reading this file is not a
    held-out peek.

Run: PYTHONPATH=src python3 -I scripts/f2_clint_audit.py
"""
import re
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from neurocascade.benchmark import load_split, load_adme_record  # noqa: E402
from neurocascade.benchmark import human_pk_translation as H  # noqa: E402
from statistics import geometric_mean  # noqa: E402

# a description that names one enzyme, not the whole microsomal incubation
SINGLE_ENZYME = re.compile(
    r"\b(cyp\s?\d[a-z]\d*|ugt\s?\d[a-z]\d*|fmo\d|recombinant|supersome|"
    r"insect cell|baculo)", re.I)
MEDIATED = re.compile(r"\bmediated\b", re.I)


def groups_for(record):
    """Reproduce the loader's grouping, keeping each row's description."""
    blob = (record or {}).get("fields", {}).get("clint")
    if not blob:
        return {}
    out = {}
    for m in blob.get("measurements", []):
        if m.get("species") != "human" or m.get("relation") != "=" or m.get("value") is None:
            continue
        desc = (m.get("description") or "")
        low = desc.lower()
        if any(tok in low for tok in H._CLINT_REJECT):
            continue
        units, matrix = m.get("units"), m.get("matrix")
        if units == H.MICROSOME_CLINT_UNITS and matrix == "microsomes":
            if "liver" not in low and "hepat" not in low:
                continue
        elif units == H.HEPATOCYTE_CLINT_UNITS and matrix == "hepatocytes":
            pass
        else:
            continue
        bound = "unbound" if "unbound" in low else "total"
        key = ("liver", matrix, bound, units)
        out.setdefault(key, {}).setdefault(m.get("ref"), []).append(
            (float(m["value"]), desc))
    return out


def preferred(groups):
    if not groups:
        return None
    return sorted(groups, key=lambda k: (0 if k[1] == "microsomes" else 1,
                                         0 if k[2] == "total" else 1))[0]


def aggregate(per_ref):
    """The loader's outlier-drop plus median, over {ref: value}."""
    kept = {
        ref: v for ref, v in per_ref.items()
        if len(per_ref) < 3 or max(v, mid := median(
            x for r, x in per_ref.items() if r != ref)) / min(v, mid)
        <= H.CLINT_REF_OUTLIER_FOLD
    } or per_ref
    return median(kept.values()), sorted(kept)


def main():
    split = load_split()
    member = {d: "train" for d in split["train"]}
    member.update({d: "heldout" for d in split["heldout"]})
    moved_train, moved_heldout, clean = [], [], 0

    for drug in list(split["train"]) + list(split["heldout"]):
        try:
            record = load_adme_record(drug)
        except Exception:
            continue
        groups = groups_for(record)
        key = preferred(groups)
        if key is None:
            continue
        rows = groups[key]
        per_ref = {ref: geometric_mean([v for v, _d in vals])
                   for ref, vals in rows.items()}
        suspect = {
            ref for ref, vals in rows.items()
            if all(SINGLE_ENZYME.search(d) or MEDIATED.search(d) for _v, d in vals)
        }
        now, _kept_now = aggregate(per_ref)
        if not suspect:
            clean += 1
            continue
        rest = {r: v for r, v in per_ref.items() if r not in suspect}
        after = aggregate(rest)[0] if rest else None
        fold = None if after in (None, 0) else max(now, after) / min(now, after)
        line = (f"{member[drug]:8} {drug:20} refs={len(per_ref)} "
                f"single-enzyme refs={sorted(suspect)}")
        if member[drug] == "train":
            print(line)
            print(f"           per-ref={ {r: round(v, 4) for r, v in per_ref.items()} }")
            print(f"           aggregate now={round(now, 4)}  "
                  f"excluding single-enzyme refs="
                  f"{None if after is None else round(after, 4)}  "
                  f"fold={None if fold is None else round(fold, 2)}")
            if fold and fold > 1.001:
                moved_train.append((drug, round(fold, 2)))
        else:
            # held-out: say only WHETHER it moves, never the value
            moves = bool(fold and fold > 1.001)
            print(f"{line}  -> aggregate would move: {moves}")
            if moves:
                moved_heldout.append(drug)

    print("\nsummary")
    print("  drugs with no single-enzyme reference in the pooled group:", clean)
    print("  train drugs whose aggregate moves:", moved_train)
    print("  held-out drugs whose aggregate moves (names only):", moved_heldout)


if __name__ == "__main__":
    main()
