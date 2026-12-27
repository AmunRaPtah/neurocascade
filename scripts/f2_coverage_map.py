#!/usr/bin/env python3
"""F2 coverage map: which frozen-split drugs are scorable for human CL translation,
and which are one sourced input away.

Run: PYTHONPATH=src python3 -I scripts/f2_coverage_map.py

A drug scores for the human CL translation arm only if it has, together:
  - a human LIVER CLint input (microsome or hepatocyte, per-protein/per-cell
    units), OR a rat CL for the allometric fallback;
  - a human plasma fu (species-tagged "human");
  - a human IV CL truth value.
The binding-corrected arm additionally needs a sourced physchem record
(logP + ionisation for fu_mic, Rb).

This script reports the gate per drug so F2's sourcing targets are explicit.
It reads only frozen inputs and no truth values beyond presence/absence, so it
is safe to run in the dev sandbox. It does not score anything.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from neurocascade.benchmark import load_split, load_adme_record  # noqa: E402
from neurocascade.benchmark import human_pk_translation as H  # noqa: E402


def main() -> None:
    split = load_split()
    member = {d: "train" for d in split["train"]}
    member.update({d: "heldout" for d in split["heldout"]})
    drugs = list(split["train"]) + list(split["heldout"])

    rows = []
    records = {}
    for d in drugs:
        try:
            adme = load_adme_record(d)
        except Exception:
            adme = None
        records[d] = adme
        rows.append((
            d, member[d],
            adme is not None and H._liver_clint(adme) is not None,      # 2 clint
            adme is not None and H._plasma_fu(adme, "human") is not None,  # 3 fu
            adme is not None and H._rat_cl(adme) is not None,           # 4 ratCL
            H._human_truth(d, "cl") is not None,                        # 5 truth
            H._binding_inputs(d) is not None,                           # 6 physchem
        ))

    def c(pred):
        return sum(1 for r in rows if pred(r))

    print("total split drugs:", len(rows))
    print("have human IV CL truth:", c(lambda r: r[5]))
    print("have liver CLint:", c(lambda r: r[2]))
    print("have human plasma fu:", c(lambda r: r[3]))
    print("have rat CL (allometry fallback):", c(lambda r: r[4]))
    print("have physchem:", c(lambda r: r[6]))

    scor = lambda r: r[2] and r[3] and r[5] and r[6]
    print("\nscorable binding-corrected now:", c(scor),
          "(train %d, heldout %d)" % (c(lambda r: scor(r) and r[1] == "train"),
                                      c(lambda r: scor(r) and r[1] == "heldout")))

    excluded = H.NON_MICROSOMAL_CLEARANCE
    print("\n=== truth-drugs excluded from the hepatic IVIVE arm by their own ADME ===")
    print("    (not sourcing targets: a liver-microsomal CLint cannot represent")
    print("     their clearance, so filling their inputs would not test the arm)")
    for r in rows:
        if r[5] and r[0] in excluded:
            print(f"  {r[1]:8} {r[0]:20} {excluded[r[0]][:70]}...")
    print("  ceiling: %d truth-drugs, %d excluded, so %d reachable by this arm"
          % (c(lambda r: r[5]),
             c(lambda r: r[5] and r[0] in excluded),
             c(lambda r: r[5] and r[0] not in excluded)))

    print("\n=== truth-drugs not yet scorable, by missing input ===")
    for r in rows:
        if r[5] and not scor(r) and r[0] not in excluded:
            miss = [n for n, ok in (("clint", r[2]), ("fu", r[3]), ("physchem", r[6])) if not ok]
            print(f"  {r[1]:8} {r[0]:20} missing: {','.join(miss)}")

    provenance_caveats(rows, records)


def _fu_rows(adme):
    """Every plasma-fu summary row, by species tag, with document counts."""
    blob = (adme or {}).get("fields", {}).get("plasma_fu") or {}
    out = []
    for s in blob.get("summary", []):
        out.append((s.get("species"), s.get("value"), s.get("n_documents"),
                    s.get("n_censored")))
    return out


def _clint_rows(adme):
    """Human CLint measurements grouped by (matrix, units), with censoring.

    Shows what a drug HAS even when ``_liver_clint`` rejects it, which is the
    distinction F2 needs: a censored or wrong-unit row is a different sourcing
    problem from no row at all.
    """
    blob = (adme or {}).get("fields", {}).get("clint") or {}
    groups = {}
    for m in blob.get("measurements", []):
        if m.get("species") != "human":
            continue
        key = (m.get("matrix"), m.get("units"))
        g = groups.setdefault(key, {"n": 0, "censored": 0})
        g["n"] += 1
        if m.get("relation") and m.get("relation") != "=":
            g["censored"] += 1
    return groups


def provenance_caveats(rows, records):
    """Why each blocked truth-drug is blocked, at the provenance level.

    The map above answers "which input is missing". This answers the question
    the 2026-12-16 Tier-1 sourcing pass raised: for a drug counted as missing,
    is there a value present that fails the provenance bar (species tag not
    human, censored relation, per-kg unit) rather than no value at all? Those
    two cases need different sourcing work.
    """
    print("\n=== provenance caveats for blocked truth-drugs ===")
    for r in rows:
        drug, group, has_clint, has_fu, _rat, has_truth, _phys = r
        if not has_truth or (has_clint and has_fu):
            continue
        if drug in __import__("neurocascade.benchmark.human_pk_translation",
                              fromlist=["x"]).NON_MICROSOMAL_CLEARANCE:
            continue  # excluded from the arm; see the exclusion section
        adme = records.get(drug)
        notes = []
        if not has_fu:
            present = _fu_rows(adme)
            if not present:
                notes.append("fu: no plasma-fu row at all")
            else:
                notes.append("fu: rows present but none usable -> " + "; ".join(
                    f"species={sp} n_docs={nd} censored={nc}"
                    for sp, _v, nd, nc in present))
        if not has_clint:
            present = _clint_rows(adme)
            if not present:
                notes.append("clint: no human CLint row at all")
            else:
                notes.append("clint: human rows present but none usable -> " + "; ".join(
                    f"{matrix or 'no-matrix'}/{units} n={g['n']} censored={g['censored']}"
                    for (matrix, units), g in sorted(
                        present.items(), key=lambda kv: str(kv[0]))))
        if notes:
            print(f"  {group:8} {drug:20}")
            for n in notes:
                print(f"           {n}")


if __name__ == "__main__":
    main()
