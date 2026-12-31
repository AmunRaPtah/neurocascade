"""F2 expanded train-only human IVIVE clearance evaluation and conformal bands.

Why this module exists
----------------------
In the frozen P28.1 split, P29.2/P29.6 scores n=15 train drugs (and n=5
held-out). That leaves two structural gaps documented in
``docs/plan-get-to-useful.md`` and ``docs/validation-ledger.md`` (V17h, V20):

1. **Conformal power gap:** finite-sample split-conformal 95% bands require
   n >= 19 calibration drugs (rank = ceil((n+1)*0.95) <= n), so at n=15 the
   95% IVIVE CL band is unbounded (infinite).
2. **Mechanism test power gap:** testing whether Hallifax-Houston ``fu_mic``
   and ``Rb`` selectively fix lipophilic bases without over-correcting
   non-bases needs enough bases and non-bases in the calibration set.

This module adds an opt-in, strictly **train-only** expansion combining:

* **Tier A (``tier="chembl"``, n=22):** the 15 frozen P29.6 P28.1-train drugs
  plus 8 v2-train drugs with unit/organ/single-enzyme/outlier-QC'd ChEMBL HLM
  CLint, ChEMBL human plasma fu, ChEMBL_37 ALogP, and ChEMBL human IV CL truth.
  Every drug in Tier A is strictly disjoint from BOTH ``P28.1 held-out`` AND
  ``v2 held-out``, shares the same ChEMBL provenance class as P29.2/P29.6, and
  introduces zero Palacharla circularity.
* **Tier B (``tier="all"``, n=26):** Tier A plus 2 P28.1-train drugs from the
  Palacharla 2025 CNS HLM arm (``aripiprazole``, ``doxepin``; measured fu_mic
  and Rb, circularity disclosed; Correction PMID 39894900 verified
  affiliation-only) plus 2 v2-train anionic acids with DruMAP v3.0 NIBIOHN HLM
  CLint at 1.0 mg/mL (``entacapone``, ``tolcapone``; Henderson-Hasselbalch
  logD7.4 and acid Rb=0.55).

Frozen P29.2, P29.6, and V20 bands are imported read-only and never modified.
No held-out truth is ever read or scored here.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

from . import conformal, load_split
from .human_pk_translation import (
    CONSTANTS,
    Metric,
    Prediction,
    _PHYSCHEM,
    _metric,
    fu_mic,
    geometric_mean,
    same_drugs_mean_baseline,
    score_train,
    score_train_binding_corrected,
)
from .literature_clint_arm import _load_literature, _literature_prediction
from .v2 import v2_partition

_EXPANSION_PATH = Path(__file__).resolve().with_name("v2") / "f2_train_clint_expansion.json"
_LITERATURE_TRAIN_NET_NEW = ("aripiprazole", "doxepin")
_BASE_CLASSES = {"base"}


@dataclass(frozen=True)
class F2DrugRow:
    drug: str
    source_tier: str
    ionization_class: str
    observed: float
    pred_uncorrected: float
    pred_fumic_only: float
    pred_binding_corrected: float
    cl_exceeds_qh: bool
    refs: tuple[str, ...]


def load_f2_train_expansion_asset() -> dict[str, Any]:
    with _EXPANSION_PATH.open() as fh:
        return json.load(fh)


def _effective_logd74(logp: float, pka: float | None, ion_class: str) -> float:
    """Lipophilicity descriptor for Hallifax-Houston fu_mic.

    Hallifax & Houston 2006 / Austin 2002 use logP for bases and logD7.4 for
    neutrals and acids. For anionic acids with acidic pKa < 7.4,
    logD7.4 = logP - log10(1 + 10^(7.4 - pKa)).
    """
    if ion_class == "acid" and pka is not None:
        return logp - math.log10(1.0 + 10.0 ** (7.4 - pka))
    return logp


def _well_stirred_cl(clint_ul_min_mg: float, fu_p: float, fu_mic_val: float, rb: float) -> float:
    k = CONSTANTS
    clint_vivo = clint_ul_min_mg * k.mppgl_mg_g / 1000.0 * k.liver_g_per_kg
    clint_u = clint_vivo / fu_mic_val
    fu_b = fu_p / rb
    return k.q_h_ml_min_kg * fu_b * clint_u / (k.q_h_ml_min_kg + fu_b * clint_u)


def _p296_rows() -> list[F2DrugRow]:
    uncorr = {p.drug: p for p in score_train()["cl"].predictions}
    bc = {p.drug: p for p in score_train_binding_corrected()["cl"].predictions}
    rows: list[F2DrugRow] = []
    protein = float(_PHYSCHEM["fu_mic"]["protein_mg_mL"])
    for inn in sorted(bc):
        p_bc = bc[inn]
        p_un = uncorr[inn]
        ps = _PHYSCHEM["drugs"][inn]
        ion = str(ps.get("ionization_class", "unknown")).lower()
        # Recompute fu_mic-only (Rb = 1.0) cleanly from the same P29.6 inputs
        rb = float(ps["rb"])
        if abs(rb - 1.0) < 1e-12:
            pred_fm_only = p_bc.predicted
        else:
            # Invert well-stirred for CLint_u*fu_p = CL*Q / (Q - CL) with Rb,
            # then re-evaluate with Rb=1.0 (exact algebraic identity).
            q = CONSTANTS.q_h_ml_min_kg
            x_with_rb = (p_bc.predicted * q) / (q - p_bc.predicted)
            x_rb1 = x_with_rb * rb
            pred_fm_only = q * x_rb1 / (q + x_rb1)
        rows.append(
            F2DrugRow(
                drug=inn,
                source_tier="p29.6_chembl",
                ionization_class=ion,
                observed=p_bc.observed,
                pred_uncorrected=p_un.predicted,
                pred_fumic_only=pred_fm_only,
                pred_binding_corrected=p_bc.predicted,
                cl_exceeds_qh=p_bc.observed > CONSTANTS.q_h_ml_min_kg,
                refs=p_bc.input_references,
            )
        )
    return rows


def _v2_expansion_rows(include_drumap: bool) -> list[F2DrugRow]:
    asset = load_f2_train_expansion_asset()
    split = load_split()
    p28_ho = set(split["heldout"])
    _, v2_ho = v2_partition()
    v2_ho_set = set(v2_ho)

    rows: list[F2DrugRow] = []
    for inn, rec in sorted(asset["drugs"].items()):
        if inn in p28_ho or inn in v2_ho_set:
            raise AssertionError(f"held-out drug {inn!r} must never appear in F2 train expansion")
        tier = rec["tier"]
        if tier == "drumap_nibiohn" and not include_drumap:
            continue
        clint = float(rec["clint"]["clint_ul_min_mg"])
        protein = float(rec["clint"]["protein_mg_mL"])
        fu_p = float(rec["fu"]["fu_plasma"])
        ps = rec["physchem"]
        ion = str(ps["ionization_class"]).lower()
        x = _effective_logd74(float(ps["logp"]), ps.get("pka"), ion)
        fm = fu_mic(x, protein)
        rb = float(ps["rb"])
        obs = float(rec["cl_truth_ml_min_kg"])

        p_un = _well_stirred_cl(clint, fu_p, 1.0, 1.0)
        p_fm = _well_stirred_cl(clint, fu_p, fm, 1.0)
        p_bc = _well_stirred_cl(clint, fu_p, fm, rb)
        refs = tuple(
            sorted(
                set(
                    rec["clint"]["refs"]
                    + rec["fu"]["refs"]
                    + rec["cl_truth_refs"]
                    + [ps["logp_source"], ps["rb_source"]]
                )
            )
        )
        rows.append(
            F2DrugRow(
                drug=inn,
                source_tier=f"v2_{tier}",
                ionization_class=ion,
                observed=obs,
                pred_uncorrected=p_un,
                pred_fumic_only=p_fm,
                pred_binding_corrected=p_bc,
                cl_exceeds_qh=obs > CONSTANTS.q_h_ml_min_kg,
                refs=refs,
            )
        )
    return rows


def _palacharla_net_new_train_rows() -> list[F2DrugRow]:
    lit = _load_literature().get("drugs", {})
    split_train = set(load_split()["train"])
    rows: list[F2DrugRow] = []
    for inn in _LITERATURE_TRAIN_NET_NEW:
        if inn not in split_train or inn not in lit:
            continue
        entry = lit[inn]
        pred_bc = _literature_prediction(inn, entry)
        if pred_bc is None:
            continue
        clint = float(entry["clint_app"])
        fu_p = float(entry["fu_plasma"])
        fm = min(1.0, float(entry["fu_mic"]))
        p_un = _well_stirred_cl(clint, fu_p, 1.0, 1.0)
        p_fm = _well_stirred_cl(clint, fu_p, fm, 1.0)
        ps = _PHYSCHEM["drugs"].get(inn, {})
        ion = str(ps.get("ionization_class", "base")).lower()
        rows.append(
            F2DrugRow(
                drug=inn,
                source_tier="p29.7_palacharla",
                ionization_class=ion,
                observed=pred_bc.observed,
                pred_uncorrected=p_un,
                pred_fumic_only=p_fm,
                pred_binding_corrected=pred_bc.predicted,
                cl_exceeds_qh=pred_bc.observed > CONSTANTS.q_h_ml_min_kg,
                refs=pred_bc.input_references,
            )
        )
    return rows


def f2_train_rows(tier: str = "chembl", *, exclude_v2_heldout: bool = True) -> list[F2DrugRow]:
    """Return the train-only F2 calibration rows for ``tier`` ('chembl' or 'all').

    When ``exclude_v2_heldout`` is True (default), rows are strictly doubly
    disjoint from BOTH ``P28.1 held-out`` AND ``v2 held-out`` (dropping
    ``oxazepam``, the single P28.1-train drug that lands in v2_heldout).
    """
    if tier not in ("chembl", "all"):
        raise ValueError(f"tier must be 'chembl' or 'all', got {tier!r}")
    rows = _p296_rows() + _v2_expansion_rows(include_drumap=(tier == "all"))
    if tier == "all":
        rows += _palacharla_net_new_train_rows()
    if exclude_v2_heldout:
        _, v2_ho = v2_partition()
        v2_ho_set = set(v2_ho)
        rows = [r for r in rows if r.drug not in v2_ho_set]
    return sorted(rows, key=lambda r: r.drug)


def _summarize_arm(rows: list[F2DrugRow], attr: str) -> dict[str, Any]:
    if not rows:
        return {"n": 0}
    folds = [max(getattr(r, attr) / r.observed, r.observed / getattr(r, attr)) for r in rows]
    signed_log10 = [math.log10(getattr(r, attr) / r.observed) for r in rows]
    return {
        "n": len(rows),
        "gmfe": geometric_mean(folds),
        "within_2_fold": sum(f <= 2.0 for f in folds) / len(folds),
        "within_3_fold": sum(f <= 3.0 for f in folds) / len(folds),
        "median_signed_log10": median(signed_log10),
    }


def _train_mean_loo_gmfe(rows: list[F2DrugRow]) -> float:
    obs = [r.observed for r in rows]
    folds = []
    for i, y in enumerate(obs):
        others = [x for j, x in enumerate(obs) if j != i]
        pred = geometric_mean(others)
        folds.append(max(pred / y, y / pred))
    return geometric_mean(folds)


def score_f2_train_expansion(tier: str = "chembl") -> dict[str, Any]:
    """Score uncorrected, fu_mic-only, and binding-corrected IVIVE on F2 train."""
    rows = f2_train_rows(tier)
    bases = [r for r in rows if r.ionization_class in _BASE_CLASSES]
    non_bases = [r for r in rows if r.ionization_class not in _BASE_CLASSES]
    hepatic_bounded = [r for r in rows if not r.cl_exceeds_qh]

    def block(sub: list[F2DrugRow]) -> dict[str, Any]:
        return {
            "n": len(sub),
            "uncorrected": _summarize_arm(sub, "pred_uncorrected"),
            "fumic_only": _summarize_arm(sub, "pred_fumic_only"),
            "binding_corrected": _summarize_arm(sub, "pred_binding_corrected"),
            "train_mean_loo_gmfe": _train_mean_loo_gmfe(sub) if len(sub) >= 2 else None,
        }

    return {
        "tier": tier,
        "overall": block(rows),
        "bases": block(bases),
        "non_bases": block(non_bases),
        "within_qh_ceiling": block(hepatic_bounded),
        "drugs": [
            {
                "drug": r.drug,
                "source_tier": r.source_tier,
                "ionization_class": r.ionization_class,
                "observed": r.observed,
                "pred_uncorrected": r.pred_uncorrected,
                "pred_fumic_only": r.pred_fumic_only,
                "pred_binding_corrected": r.pred_binding_corrected,
                "fold_uncorrected": max(r.pred_uncorrected / r.observed, r.observed / r.pred_uncorrected),
                "fold_binding_corrected": max(r.pred_binding_corrected / r.observed, r.observed / r.pred_binding_corrected),
                "cl_exceeds_qh": r.cl_exceeds_qh,
            }
            for r in rows
        ],
    }


def calibrate_f2_conformal(
    tier: str = "chembl",
    arm: str = "binding_corrected",
) -> dict[str, Any]:
    """Finite-sample split-conformal 80% and 95% multiplicative bands on F2 train.

    At n >= 19 the 95% band becomes finite (bounded); at n >= 20 every nested
    leave-one-drug-out jackknife fold (size n-1 >= 19) is also bounded.
    """
    attr_map = {
        "uncorrected": "pred_uncorrected",
        "fumic_only": "pred_fumic_only",
        "binding_corrected": "pred_binding_corrected",
    }
    if arm not in attr_map:
        raise ValueError(f"unknown arm {arm!r}")
    attr = attr_map[arm]
    rows = f2_train_rows(tier)
    scores = [abs(math.log10(getattr(r, attr) / r.observed)) for r in rows]

    bands: dict[str, Any] = {}
    for level in conformal.LEVELS:
        q = conformal.conformal_quantile(scores, level)
        lodo = conformal.lodo_coverage(scores, level)
        bands[f"{level:.2f}"] = {
            "level": level,
            "q_log10": q,
            "fold_factor": (10.0 ** q) if q is not None else None,
            "bounded": q is not None,
            "lodo_coverage": lodo,
        }
    return {
        "tier": tier,
        "arm": arm,
        "n_calibration": len(rows),
        "bands": bands,
    }


def render_f2_train_report() -> str:
    """Programmatically generate results/F2-train-expansion-results.md (zero hand-copied numbers)."""
    lines: list[str] = [
        "# F2 Train-Only IVIVE Expansion and Bounded 95% Conformal Calibration",
        "",
        "_Generated programmatically by `neurocascade.benchmark.f2_ivive_expansion.render_f2_train_report()`. "
        "Strictly train-only: excludes both `P28.1 held-out` and `v2 held-out` splits. "
        "Frozen P29.2, P29.6, and V20 bands are untouched; no held-out drug is scored._",
        "",
    ]
    for tier, label in (
        ("chembl", "Tier A — Pure ChEMBL HLM + ChEMBL fu (same provenance class as P29.2/P29.6, zero Palacharla circularity)"),
        ("all", "Tier B — All-sources opt-in (ChEMBL + Palacharla 2025 P28-train + DruMAP NIBIOHN acids; circularity disclosed)"),
    ):
        res = score_f2_train_expansion(tier)
        conf_bc = calibrate_f2_conformal(tier, "binding_corrected")
        conf_un = calibrate_f2_conformal(tier, "uncorrected")
        lines.append(f"## {label}")
        lines.append("")
        lines.append("| Stratum | n | Uncorrected GMFE (w2 / med log10) | fu_mic-only GMFE (w2 / med log10) | Binding-corrected GMFE (w2 / med log10) | Train-mean LOO GMFE |")
        lines.append("|---|---:|---|---|---|---:|")
        for key, title in (
            ("overall", "All drugs"),
            ("bases", "Bases (lipophilic-base class)"),
            ("non_bases", "Non-bases (neutrals + acids)"),
            ("within_qh_ceiling", "Within hepatic Q_H ceiling (CL_obs <= 20.7)"),
        ):
            b = res[key]
            if b["n"] == 0:
                continue
            un, fm, bc = b["uncorrected"], b["fumic_only"], b["binding_corrected"]
            tm = f"{b['train_mean_loo_gmfe']:.3f}" if b["train_mean_loo_gmfe"] is not None else "n/a"
            lines.append(
                f"| {title} | {b['n']} "
                f"| {un['gmfe']:.3f} ({un['within_2_fold']:.0%} / {un['median_signed_log10']:+.3f}) "
                f"| {fm['gmfe']:.3f} ({fm['within_2_fold']:.0%} / {fm['median_signed_log10']:+.3f}) "
                f"| {bc['gmfe']:.3f} ({bc['within_2_fold']:.0%} / {bc['median_signed_log10']:+.3f}) "
                f"| {tm} |"
            )
        lines.append("")
        lines.append("### Finite-sample split-conformal bands (Lei et al. 2018)")
        lines.append("")
        lines.append("| Arm | n | 80% fold band (LODO cov / unbounded) | 95% fold band (LODO cov / unbounded) |")
        lines.append("|---|---:|---|---|")
        for name, c in (("Uncorrected IVIVE", conf_un), ("Binding-corrected IVIVE", conf_bc)):
            b80, b95 = c["bands"]["0.80"], c["bands"]["0.95"]
            f80 = f"x/ {b80['fold_factor']:.2f}" if b80["bounded"] else "UNBOUNDED"
            f95 = f"x/ {b95['fold_factor']:.2f}" if b95["bounded"] else "UNBOUNDED"
            l80, l95 = b80["lodo_coverage"], b95["lodo_coverage"]
            lines.append(
                f"| {name} | {c['n_calibration']} "
                f"| {f80} ({l80['covered']}/{l80['n']}, {l80['n_unbounded']} unb) "
                f"| {f95} ({l95['covered']}/{l95['n']}, {l95['n_unbounded']} unb) |"
            )
        lines.append("")

    # Per-drug table for Tier B
    res_all = score_f2_train_expansion("all")
    lines.append("## Per-drug breakdown (Tier B, n=" + str(res_all["overall"]["n"]) + ", train-only)")
    lines.append("")
    lines.append("| Drug | Source | Class | Obs CL | Uncorr CL (fold) | Binding-corr CL (fold) | Note |")
    lines.append("|---|---|---|---:|---|---|---|")
    for d in res_all["drugs"]:
        note = "CL_obs > Q_H (20.7)" if d["cl_exceeds_qh"] else ""
        lines.append(
            f"| {d['drug']} | {d['source_tier']} | {d['ionization_class']} "
            f"| {d['observed']:.2f} "
            f"| {d['pred_uncorrected']:.2f} ({d['fold_uncorrected']:.2f}x) "
            f"| {d['pred_binding_corrected']:.2f} ({d['fold_binding_corrected']:.2f}x) "
            f"| {note} |"
        )
    lines.append("")
    return "\n".join(lines)


__all__ = [
    "F2DrugRow",
    "load_f2_train_expansion_asset",
    "f2_train_rows",
    "score_f2_train_expansion",
    "calibrate_f2_conformal",
    "render_f2_train_report",
]
