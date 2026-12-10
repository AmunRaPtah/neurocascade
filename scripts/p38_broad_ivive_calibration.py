#!/usr/bin/env python3
"""P-38 broad (non-CNS) IVIVE calibration set, gated by exchangeability.

Pre-registered: see docs/prereg-p38-broad-ivive-calibration.md. Run with
    python3 -I scripts/p38_broad_ivive_calibration.py

What this does, in the fixed order of the pre-registration:
  1. Extract the broad reference set from /root/datalake under the frozen
     section-2 inclusion rule (human systemic CL + in-vitro human liver CLint +
     human fu, salts collapsed to parent ChEMBL id, CL <= 1.5*Q_h).
  2. Seal it (sha256 over the sorted input rows) BEFORE any residual is read.
  3. Score every broad compound AND the 15 frozen CNS calibration drugs through
     the arm's own well-stirred function (human_pk_translation._ivive_cl) with
     the arm's own CONSTANTS. No reimplementation; identical estimator for both
     groups, which is the precondition for the exchangeability test to be valid.
     The CNS residuals are checked against the frozen conformal_bands.json
     quantiles to prove the reuse is faithful.
  4. Run the pre-committed exchangeability gate on the signed log10 fold errors
     e = log10(CL_pred / CL_obs): two-sample KS, Mann-Whitney U, and a 90%
     bootstrap CI (seed 20261210) of the median difference against a +/-0.30
     log10 equivalence margin. License = all three pass.
  5. If licensed, recompute split-conformal bands IN MEMORY on the pooled
     |log10| residuals (conformal.conformal_quantile; never freeze()) and grade
     CNS coverage under P-37 section 5 (Clopper-Pearson lower bound). If not
     licensed, report the honest negative.

Nothing here writes to benchmark/split.json or benchmark/conformal_bands.json.
freeze() is never called. The datalake is opened read_only.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import duckdb  # noqa: E402
from scipy.stats import beta, ks_2samp, mannwhitneyu  # noqa: E402
import numpy as np  # noqa: E402

from neurocascade.benchmark import load_adme_record  # noqa: E402
from neurocascade.benchmark import human_pk_translation as hpt  # noqa: E402
from neurocascade.benchmark import conformal  # noqa: E402

LAKE = "/root/datalake/lake.duckdb"
BANDS = ROOT / "src/neurocascade/benchmark/conformal_bands.json"
Q_H = hpt.CONSTANTS.q_h_ml_min_kg            # 20.7 mL/min/kg
CL_CAP = 1.5 * Q_H                           # 31.05, pre-registered
BOOT_SEED = 20261210
BOOT_N = 10000
EQUIV_MARGIN = 0.30                          # log10 units, pre-registered
ALPHA_GATE = 0.05
LEVELS = conformal.LEVELS                    # (0.80, 0.95)


# --------------------------------------------------------------------------- #
# 1. extract the broad reference set (frozen section-2 query)
# --------------------------------------------------------------------------- #
def extract_broad() -> list[dict]:
    con = duckdb.connect(LAKE, read_only=True)
    con.execute("""
    create temp view chembl_parent as
    select c.chembl_id as chembl_id,
           coalesce(p.chembl_id, c.chembl_id) as parent_chembl_id
    from core.compound c
    left join core.compound_parent cp on cp.compound_id = c.compound_id
    left join core.compound p on p.compound_id = cp.parent_compound_id
    where c.chembl_id is not null
    """)
    con.execute("""
    create temp view cl_leg as
    select kp.parent_chembl_id as pid,
           exp(avg(ln(m.value))) as cl, count(*) as n_cl
    from core.pk_measurement m
    join chembl_parent kp on kp.chembl_id = m.molecule_chembl_id
    where m.species='human' and m.standard_type='CL' and m.parameter='CL'
      and m.in_vitro_or_predicted=false and m.assay_type='A'
      and m.plausible=true and m.relation='=' and m.value>0
    group by 1
    """)
    con.execute("""
    create temp view clint_micro as
    select kp.parent_chembl_id as pid, avg(t.Y) as v
    from admet.tdc_clearance_microsome_az t
    join chembl_parent kp on kp.chembl_id = t.Drug_ID
    where t.Y>3 and t.Y<150 group by 1
    """)
    con.execute("""
    create temp view clint_hepato as
    select kp.parent_chembl_id as pid, avg(t.Y) as v
    from admet.tdc_clearance_hepatocyte_az t
    join chembl_parent kp on kp.chembl_id = t.Drug_ID
    where t.Y>3 and t.Y<150 group by 1
    """)
    con.execute("""
    create temp view fu_leg as
    select kp.parent_chembl_id as pid, avg((100.0 - t.Y)/100.0) as fu
    from admet.tdc_ppbr_az t
    join chembl_parent kp on kp.chembl_id = t.Drug_ID
    where t.Y>0 and t.Y<100 group by 1
    """)
    con.execute("""
    create temp view names as
    select chembl_id, min(name) as name from core.compound
    where name is not null group by 1
    """)
    rows = con.execute(f"""
    select cl.pid, nm.name, cl.cl, cl.n_cl, cm.v as micro, ch.v as hepato, fu.fu
    from cl_leg cl
    join fu_leg fu on fu.pid = cl.pid
    left join clint_micro cm on cm.pid = cl.pid
    left join clint_hepato ch on ch.pid = cl.pid
    left join names nm on nm.chembl_id = cl.pid
    where cl.cl <= {CL_CAP} and (cm.pid is not null or ch.pid is not null)
    order by cl.pid
    """).fetchall()
    con.close()
    out = []
    for pid, name, cl, n_cl, micro, hepato, fu in rows:
        out.append({
            "pid": pid, "name": (name or pid), "cl_obs": float(cl),
            "n_cl_rows": int(n_cl),
            "clint_micro": None if micro is None else float(micro),
            "clint_hepato": None if hepato is None else float(hepato),
            "fu": float(fu),
        })
    return out


def seal(rows: list[dict]) -> str:
    """sha256 over the sorted frozen input rows, before any residual is read."""
    payload = [
        [r["pid"], round(r["cl_obs"], 6),
         None if r["clint_micro"] is None else round(r["clint_micro"], 6),
         None if r["clint_hepato"] is None else round(r["clint_hepato"], 6),
         round(r["fu"], 6)]
        for r in sorted(rows, key=lambda r: r["pid"])
    ]
    blob = json.dumps(payload, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


# --------------------------------------------------------------------------- #
# 2. build an in-memory ADME record the arm's _ivive_cl / _plasma_fu will read
# --------------------------------------------------------------------------- #
def broad_adme_record(r: dict) -> dict:
    measurements = []
    if r["clint_micro"] is not None:
        measurements.append({
            "species": "human", "relation": "=", "value": r["clint_micro"],
            "units": hpt.MICROSOME_CLINT_UNITS, "matrix": "microsomes",
            "description": "intrinsic clearance in human liver microsomes",
            "ref": "TDC_CLEARANCE_MICROSOME_AZ",
        })
    if r["clint_hepato"] is not None:
        measurements.append({
            "species": "human", "relation": "=", "value": r["clint_hepato"],
            "units": hpt.HEPATOCYTE_CLINT_UNITS, "matrix": "hepatocytes",
            "description": "intrinsic clearance in human hepatocytes",
            "ref": "TDC_CLEARANCE_HEPATOCYTE_AZ",
        })
    return {
        "inn": r["name"],
        "fields": {
            "clint": {"measurements": measurements, "summary": []},
            "plasma_fu": {
                "summary": [{"species": "human", "value": r["fu"]}],
                "measurements": [{
                    "species": "human", "relation": "=", "value": r["fu"],
                    "description": "fraction unbound in human plasma",
                    "ref": "TDC_PPBR_AZ",
                }],
            },
        },
    }


def signed_e(pred: float, obs: float) -> float:
    return math.log10(pred / obs)


def score_broad(rows: list[dict]) -> list[dict]:
    scored = []
    for r in rows:
        rec = broad_adme_record(r)
        feat = hpt._ivive_cl(rec, r["name"].lower(), hpt.CONSTANTS)
        if feat is None:
            scored.append({**r, "cl_pred": None, "e": None, "dropped": True})
            continue
        e = signed_e(feat.value, r["cl_obs"])
        scored.append({**r, "cl_pred": feat.value, "e": e, "dropped": False})
    return scored


def score_cns(drugs: list[str]) -> list[dict]:
    """Reuse the arm on the real CNS records; must reproduce frozen residuals."""
    out = []
    for inn in drugs:
        rec = load_adme_record(inn)
        feat = hpt._ivive_cl(rec, inn, hpt.CONSTANTS)
        truth = hpt._human_truth(inn, "cl")
        if feat is None or truth is None:
            out.append({"inn": inn, "cl_pred": None, "cl_obs": None, "e": None})
            continue
        obs = truth[0]
        out.append({"inn": inn, "cl_pred": feat.value, "cl_obs": obs,
                    "e": signed_e(feat.value, obs)})
    return out


# --------------------------------------------------------------------------- #
# 3. Clopper-Pearson (same estimator as P-37)
# --------------------------------------------------------------------------- #
def clopper_pearson(k: int, n: int, alpha: float = 0.05):
    if not 0 <= k <= n or n <= 0:
        raise ValueError("need 0<=k<=n, n>0")
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> int:
    report: dict = {"prereg": "docs/prereg-p38-broad-ivive-calibration.md",
                    "constants": {"q_h_ml_min_kg": Q_H, "cl_cap": CL_CAP,
                                  "equiv_margin_log10": EQUIV_MARGIN,
                                  "boot_seed": BOOT_SEED, "boot_n": BOOT_N,
                                  "alpha_gate": ALPHA_GATE}}

    # --- 1-2. extract + seal (before residuals) ---
    broad = extract_broad()
    report["broad_set_seal_sha256"] = seal(broad)
    report["broad_set_n_extracted"] = len(broad)

    # --- 3. score both groups through the arm, unchanged ---
    broad_scored = score_broad(broad)
    kept = [s for s in broad_scored if not s["dropped"]]
    report["broad_n_scored"] = len(kept)
    report["broad_n_dropped_by_arm"] = len(broad_scored) - len(kept)
    report["broad_dropped_pids"] = [s["pid"] for s in broad_scored if s["dropped"]]

    cns_drugs = json.loads(BANDS.read_text())["quantities"]["human_cl_ivive"]["calibration_drugs"]
    cns_scored = score_cns(cns_drugs)
    cns_ok = [s for s in cns_scored if s["e"] is not None]
    report["cns_n_scored"] = len(cns_ok)

    # faithful-reuse check: our |e| over the 15 must match the frozen quantiles
    frozen_raw = json.loads(BANDS.read_text())["quantities"]["human_cl_ivive"]["quantiles"]
    # frozen keys are strings like "0.80"/"0.95"; match them to LEVELS by value
    frozen_q = {float(k): v for k, v in frozen_raw.items()}
    cns_abs = sorted(abs(s["e"]) for s in cns_ok)
    recomputed_q = {L: conformal.conformal_quantile(cns_abs, L) for L in LEVELS}
    report["cns_frozen_quantiles"] = {str(L): frozen_q.get(L) for L in LEVELS}
    report["cns_recomputed_quantiles"] = {str(L): recomputed_q[L] for L in LEVELS}
    report["cns_reuse_matches_frozen"] = all(
        (frozen_q.get(L) is None and recomputed_q[L] is None) or
        (frozen_q.get(L) is not None and recomputed_q[L] is not None and
         abs(frozen_q[L] - recomputed_q[L]) < 1e-6)
        for L in LEVELS)

    # --- 4. the exchangeability gate (pre-committed) ---
    cns_e = np.array([s["e"] for s in cns_ok], dtype=float)
    broad_e = np.array([s["e"] for s in kept], dtype=float)
    report["cns_e_summary"] = {"n": len(cns_e), "median": float(np.median(cns_e)),
                               "mean": float(np.mean(cns_e)), "std": float(np.std(cns_e, ddof=1))}
    report["broad_e_summary"] = {"n": len(broad_e), "median": float(np.median(broad_e)),
                                 "mean": float(np.mean(broad_e)), "std": float(np.std(broad_e, ddof=1))}

    ks = ks_2samp(cns_e, broad_e)
    mwu = mannwhitneyu(cns_e, broad_e, alternative="two-sided")

    rng = np.random.default_rng(BOOT_SEED)
    diffs = np.empty(BOOT_N)
    for i in range(BOOT_N):
        bc = rng.choice(cns_e, size=len(cns_e), replace=True)
        bb = rng.choice(broad_e, size=len(broad_e), replace=True)
        diffs[i] = np.median(bb) - np.median(bc)
    ci_lo, ci_hi = float(np.percentile(diffs, 5)), float(np.percentile(diffs, 95))
    median_diff = float(np.median(broad_e) - np.median(cns_e))

    cond_ks = ks.pvalue >= ALPHA_GATE
    cond_mwu = mwu.pvalue >= ALPHA_GATE
    cond_equiv = (ci_lo >= -EQUIV_MARGIN) and (ci_hi <= EQUIV_MARGIN)
    licensed = bool(cond_ks and cond_mwu and cond_equiv)

    report["gate"] = {
        "ks_statistic": float(ks.statistic), "ks_p": float(ks.pvalue),
        "ks_pass": bool(cond_ks),
        "mannwhitney_u": float(mwu.statistic), "mannwhitney_p": float(mwu.pvalue),
        "mannwhitney_pass": bool(cond_mwu),
        "median_diff_log10": median_diff,
        "median_diff_ci90": [ci_lo, ci_hi],
        "equivalence_pass": bool(cond_equiv),
        "licensed": licensed,
    }

    # --- 5. if licensed: recompute pooled bands in-memory + grade CNS coverage ---
    if licensed:
        pooled_abs = sorted(list(cns_abs) + [abs(s["e"]) for s in kept])
        pooled_bands = {}
        for L in LEVELS:
            q = conformal.conformal_quantile(pooled_abs, L)
            if q is None:
                pooled_bands[str(L)] = {"quantile": None, "fold": None, "finite": False}
                continue
            k_cov = sum(1 for s in cns_ok if abs(s["e"]) <= q)
            lo, hi = clopper_pearson(k_cov, len(cns_ok))
            pooled_bands[str(L)] = {
                "quantile": q, "fold": 10 ** q, "finite": True,
                "cns_covered": k_cov, "cns_scored": len(cns_ok),
                "cns_coverage": k_cov / len(cns_ok),
                "cp95_lo": lo, "cp95_hi": hi,
                "calibrated_at_level": lo >= L,
            }
        report["pooled_n"] = len(pooled_abs)
        report["pooled_bands_in_memory"] = pooled_bands
        report["conclusion"] = (
            "LICENSED: broad set is exchangeable with CNS by the pre-committed "
            "gate; pooled bands recomputed in-memory and CNS coverage graded "
            "under P-37 section 5. conformal_bands.json NOT modified by this "
            "script; promoting the pooled bands is a separate sealed freeze step."
        )
    else:
        fails = [n for n, c in [("KS", cond_ks), ("Mann-Whitney", cond_mwu),
                                ("equivalence", cond_equiv)] if not c]
        report["conclusion"] = (
            "NOT LICENSED: the broad public IVIVE data is not exchangeable with "
            "the CNS clearance arm (failed: " + ", ".join(fails) + "). The CNS "
            "calibration set stays at n=15 and the honest-interval state stands. "
            "This negative is the result; the broad set is not pruned or retried."
        )

    json.dump(report, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
