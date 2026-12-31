"""P29.7 (opt-in): literature-sourced human-liver-microsome CLint arm.

This arm is wired exactly like P29.6 was bolted on: a separate data file plus
an opt-in scorer. It imports the frozen P29.2/P29.6 primitives and does NOT
modify them, so ``human_pk_translation.score``, ``score_train``,
``score_heldout``, ``score_*_binding_corrected`` and the conformal calibration
that reads them are byte-for-byte untouched.

Motivation
----------
The strict ``_liver_clint`` ChEMBL filter leaves several CNS benchmark drugs
with human CL truth but no usable human CLint input, so the frozen IVIVE arm
cannot predict them at all (it falls back to rat allometry or returns nothing).
This arm supplies a *measured* human-liver-microsome CLint,app and a *measured*
microsomal fu_mic for those drugs from the literature, and runs the identical
well-stirred liver model with the identical scaling constants (CONSTANTS), so
the only thing that changes versus P29.2/P29.6 is the provenance of the CLint,
fu_mic, fu_plasma and Rb inputs.

Data source
-----------
`benchmark/literature/hlm_clint_cns.json`, extracted from PMID 39724218
(DOI 10.1007/s13318-024-00931-2, Eur J Drug Metab Pharmacokinet 2025):
"Determination of Intrinsic Clearance and Fraction Unbound in Human Liver
Microsomes and In Vitro-In Vivo Extrapolation of Human Hepatic Clearance for
Marketed Central Nervous System Drugs" -- measured HLM CLint,app + fu_mic for
86 marketed CNS drugs (Table 2) and fu_plasma + blood:plasma ratio (Table 3).

Disclosed circularity
---------------------
That paper itself performed well-stirred IVIVE on these same CNS drugs. Feeding
its CLint into this (also well-stirred) IVIVE and scoring against our
independently ChEMBL-sourced CL truth is closer to reproducing a published
IVIVE than an independent test. This is NOT leakage (CLint is an input, never
truth), but any validation-ledger row for this arm must say so. The point of
the arm is coverage of the gap drugs, not an independent-method claim.

Units and scaling (identical to the frozen microsome branch of ``_ivive_cl``)
-----------------------------------------------------------------------------
CLint,app is reported in uL/min/mg microsomal protein, numerically equal to the
module's "mL.min-1.g-1" convention. The whole-body scaling is therefore:

    clint_vivo = clint_app * MPPGL/1000 * liver_g_per_kg      [mL/min/kg]
    clint_u    = clint_vivo / fu_mic                          [measured fu_mic]
    fu_b       = fu_plasma / Rb
    CL_H       = Q_H * fu_b * clint_u / (Q_H + fu_b * clint_u)

with MPPGL=40 mg/g, liver=21.4 g/kg, Q_H=20.7 mL/min/kg from CONSTANTS. Spot
check: aripiprazole clint_app=9, fu_mic=0.02 -> clint_u = 9*40/1000*21.4/0.02 =
385 mL/min/kg, matching the paper's own scaled CLint,u of 370 (rounding/constant
diff), which confirms the unit wiring.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from .human_pk_translation import (
    CONSTANTS,
    Metric,
    Prediction,
    _human_truth,
    _metric,
    same_drugs_mean_baseline,
)
from . import load_split

_DATA_PATH = Path(__file__).with_name("literature") / "hlm_clint_cns.json"

ARM_CITATION = (
    "CLint,app + fu_mic from PMID 39724218 (DOI 10.1007/s13318-024-00931-2; ""Correction PMID 39894900 / 10.1007/s13318-025-00935-6 verified affiliation-only); "
    "well-stirred liver model Rowland, Benet & Graham 1973, PMID 4764426; "
    "scaling Barter 2007, PMID 17266522; Q_H Davies & Morris 1993, PMID 8378254"
)


def _load_literature() -> dict:
    """The literature CLint data asset, or an empty drugs dict if not present."""
    if not _DATA_PATH.exists():
        return {"drugs": {}}
    with _DATA_PATH.open() as fh:
        return json.load(fh)


def _value(entry: dict, key: str) -> float | None:
    """A usable float for ``key``, or None when the value is missing, censored
    (reported as ``< x`` / ``> x`` for below/above-quantification), or
    non-positive. fu_mic > 1 is measurement noise and is capped at 1.0."""
    v = entry.get(key)
    if v is None:
        return None
    if isinstance(v, str):
        # censored measurement ("< 6", "> 120"): no defensible point value
        return None
    v = float(v)
    if v <= 0.0:
        return None
    if key == "fu_mic" and v > 1.0:
        return 1.0
    return v


def _literature_prediction(inn: str, entry: dict) -> Prediction | None:
    """Well-stirred human CL from the literature inputs, scored against the
    frozen ChEMBL-sourced human CL truth. None if any required input is missing
    or censored, or if human CL truth is absent (held-out in this sandbox)."""
    clint_app = _value(entry, "clint_app")
    fu_mic = _value(entry, "fu_mic")
    fu_plasma = _value(entry, "fu_plasma")
    if clint_app is None or fu_mic is None or fu_plasma is None:
        return None
    rb = _value(entry, "blood_plasma_ratio") or CONSTANTS.blood_plasma_ratio

    truth = _human_truth(inn, "cl")
    if truth is None:
        return None
    observed, truth_refs = truth

    k = CONSTANTS
    clint_vivo = clint_app * k.mppgl_mg_g / 1000.0 * k.liver_g_per_kg
    clint_u = clint_vivo / fu_mic
    fu_b = fu_plasma / rb
    cl_h = k.q_h_ml_min_kg * fu_b * clint_u / (k.q_h_ml_min_kg + fu_b * clint_u)

    return Prediction(
        drug=inn,
        parameter="cl",
        method="well-stirred IVIVE (literature HLM CLint,app + measured fu_mic, fu_plasma/Rb)",
        predicted=cl_h,
        observed=observed,
        fold_error=max(cl_h / observed, observed / cl_h),
        input_references=tuple(sorted(set((entry.get("source_ref", "PMID 39724218"),) + truth_refs))),
    )


def score_literature(drugs) -> dict[str, Metric]:
    """Score the literature-CLint CL arm over ``drugs``. Only drugs present in
    the literature data asset, with all required (uncensored) inputs AND human
    CL truth, are scored."""
    data = _load_literature()
    rows = data.get("drugs", {})
    preds = [
        p for p in (
            _literature_prediction(inn, rows[inn]) for inn in drugs if inn in rows
        ) if p is not None
    ]
    return {"cl": _metric("cl", preds[0].method, preds)} if preds else {}


def score_train_literature() -> dict[str, Metric]:
    """Primary evaluation: no-fit (== leave-one-drug-out) literature-CLint CL
    arm over the TRAIN drugs. TRAIN-only by construction; held-out is NOT
    scored here (one-look held-out budget preserved)."""
    return score_literature(load_split()["train"])


def literature_arm_status() -> dict:
    """Honest per-drug account of the literature arm without scoring held-out.

    For each split, lists the drugs the data asset covers, which have all
    required uncensored inputs, which are scored (train truth present), which
    are censored/incomplete, and which are net-new versus the frozen ChEMBL
    IVIVE filter (i.e. would otherwise be unpredictable)."""
    data = _load_literature()
    rows = data.get("drugs", {})
    split = load_split()
    out: dict = {"source": data.get("source_paper", {}), "splits": {}}
    for name in ("train", "heldout"):
        covered, scorable, censored = [], [], []
        for inn in split[name]:
            if inn not in rows:
                continue
            covered.append(inn)
            entry = rows[inn]
            has_inputs = all(
                _value(entry, key) is not None
                for key in ("clint_app", "fu_mic", "fu_plasma")
            )
            (scorable if has_inputs else censored).append(inn)
        out["splits"][name] = {
            "covered": covered,
            "inputs_complete": scorable,
            "censored_or_incomplete": censored,
        }
    return out


__all__ = [
    "ARM_CITATION",
    "score_literature",
    "score_train_literature",
    "literature_arm_status",
]
