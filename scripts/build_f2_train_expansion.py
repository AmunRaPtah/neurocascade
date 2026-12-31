"""Build the F2 expanded train-only human IVIVE CL dataset.

Extracts verified, QC-filtered human liver microsomal CLint, human plasma fu,
and human IV CL truth for v2-train drugs outside P29.6 (strictly excluding BOTH
P28.1 held-out and v2 held-out splits) from /root/datalake/lake.duckdb and
/tmp/drumap_named.json, paired with ChEMBL_37 ALogP and PubChem pKa.

Writes src/neurocascade/benchmark/v2/f2_train_clint_expansion.json so the test
suite and F2 calibration module run offline with zero database dependency.

Zero held-out drugs or held-out truth are ever read or written.
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import median

import duckdb

from neurocascade.benchmark import load_split
from neurocascade.benchmark.human_pk_translation import (
    CLINT_REF_OUTLIER_FOLD,
    _SINGLE_ENZYME,
    geometric_mean,
    score_train_binding_corrected,
)
from neurocascade.benchmark.v2 import load_v2_human_pk, v2_partition

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "src/neurocascade/benchmark/v2/f2_train_clint_expansion.json"
LAKE_PATH = Path("/root/datalake/lake.duckdb")
DRUMAP_PATH = Path("/tmp/drumap_named.json")

PER_PROTEIN_UNITS = {
    "ul.min-1.mg-1",
    "ul/min/mg",
    "ml.min-1.g-1",
    "ml/min/g",
    "ul/min/mg protein",
    "ml.min-1.(g protein)-1",
    "ul.min-1.(mg protein)-1",
}

# Same family of organ/pathway screens as human_pk_translation._liver_clint.
_BAD_MATRIX_RE = re.compile(
    r"\b(kidney|renal|intestin|brain|lung|skin|s9|cytosol|transporter|"
    r"oatp|pgp|mdr1|bcrp|rat|mouse|dog|monkey|cynomolgus|trout|"
    r"reactive metabolite|glucuronidation)\b",
    re.I,
)
_BAD_FU_RE = re.compile(
    r"\b(brain|cortex|homogenate|microsom|hepatocyt|intestin|kidney|liver|ugt|glucuronid|tissue|rat|mouse|albumin|hek293)\b",
    re.I,
)

# Verified ChEMBL_37 ALogP + PubChem experimental pKa (fetched 2026-12-31 via
# ChEMBL REST API + scripts/f2_physchem_fetch.py).
PHYSCHEM_VERIFIED: dict[str, dict] = {
    "caffeine": {
        "chembl_id": "CHEMBL113",
        "logp": -1.03,
        "logp_source": "ChEMBL_37 ALogP (CHEMBL113)",
        "pka": 0.7,
        "pka_source": "PubChem CID 2519 (HSDB: pKa = 0.7 caffeine cation; neutral at pH 7.4)",
        "ionization_class": "neutral",
        "rb": 1.0,
        "rb_basis": "default",
        "rb_source": "neutral default (Obach 1999, PMID 10534321)",
    },
    "carvedilol": {
        "chembl_id": "CHEMBL723",
        "logp": 3.74,
        "logp_source": "ChEMBL_37 ALogP (CHEMBL723)",
        "pka": 7.97,
        "pka_source": "PubChem CID 2585 (from ChEMBL: Basic pKa 7.97)",
        "ionization_class": "base",
        "rb": 1.0,
        "rb_basis": "default",
        "rb_source": "base default (Obach 1999, PMID 10534321)",
    },
    "ketamine": {
        "chembl_id": "CHEMBL742",
        "logp": 2.90,
        "logp_source": "ChEMBL_37 ALogP (CHEMBL742)",
        "pka": 7.5,
        "pka_source": "PubChem CID 3821 (DrugBank / HSDB: pKa = 7.5)",
        "ionization_class": "base",
        "rb": 1.0,
        "rb_basis": "default",
        "rb_source": "base default (Obach 1999, PMID 10534321)",
    },
    "midazolam": {
        "chembl_id": "CHEMBL655",
        "logp": 4.32,
        "logp_source": "ChEMBL_37 ALogP (CHEMBL655)",
        "pka": 5.5,
        "pka_source": "PubChem CID 4192 (HSDB: basic pKa ~5.5; un-ionized neutral at pH 7.4)",
        "ionization_class": "neutral",
        "rb": 1.0,
        "rb_basis": "default",
        "rb_source": "neutral default (Obach 1999, PMID 10534321)",
    },
    "propafenone": {
        "chembl_id": "CHEMBL631",
        "logp": 3.24,
        "logp_source": "ChEMBL_37 ALogP (CHEMBL631)",
        "pka": 9.0,
        "pka_source": "PubChem CID 4932 (from ChEMBL: Basic pKa 8.8-9.27, median 9.0)",
        "ionization_class": "base",
        "rb": 1.0,
        "rb_basis": "default",
        "rb_source": "base default (Obach 1999, PMID 10534321)",
    },
    "tacrine": {
        "chembl_id": "CHEMBL95",
        "logp": 2.70,
        "logp_source": "ChEMBL_37 ALogP (CHEMBL95)",
        "pka": 9.85,
        "pka_source": "PubChem CID 1935 (from ChEMBL: Basic pKa 9.8-9.85)",
        "ionization_class": "base",
        "rb": 1.0,
        "rb_basis": "default",
        "rb_source": "base default (Obach 1999, PMID 10534321)",
    },
    "tolterodine": {
        "chembl_id": "CHEMBL1382",
        "logp": 5.34,
        "logp_source": "ChEMBL_37 ALogP (CHEMBL1382)",
        "pka": 9.8,
        "pka_source": "PubChem CID 443879 (from ChEMBL: Basic pKa 9.8)",
        "ionization_class": "base",
        "rb": 1.0,
        "rb_basis": "default",
        "rb_source": "base default (Obach 1999, PMID 10534321)",
    },
    "verapamil": {
        "chembl_id": "CHEMBL6966",
        "logp": 5.09,
        "logp_source": "ChEMBL_37 ALogP (CHEMBL6966)",
        "pka": 8.92,
        "pka_source": "PubChem CID 2520 (ChEMBL / HSDB: Basic pKa 8.92)",
        "ionization_class": "base",
        "rb": 1.0,
        "rb_basis": "default",
        "rb_source": "base default (Obach 1999, PMID 10534321)",
    },
    "entacapone": {
        "chembl_id": "CHEMBL953",
        "logp": 1.78,
        "logp_source": "ChEMBL_37 ALogP (CHEMBL953)",
        "pka": 4.5,
        "pka_source": "PubChem CID 5281081 (HSDB: acidic pKa ~4.5)",
        "ionization_class": "acid",
        "rb": 0.55,
        "rb_basis": "default",
        "rb_source": "acid default Rb=0.55 (Obach 1999, PMID 10534321)",
    },
    "tolcapone": {
        "chembl_id": "CHEMBL1324",
        "logp": 2.55,
        "logp_source": "ChEMBL_37 ALogP (CHEMBL1324)",
        "pka": 4.5,
        "pka_source": "Nitrocatechol acidic pKa ~4.5 (anionic at pH 7.4; analog of entacapone)",
        "ionization_class": "acid",
        "rb": 0.55,
        "rb_basis": "default",
        "rb_source": "acid default Rb=0.55 (Obach 1999, PMID 10534321)",
    },
}

CHEMBL_V2_DRUGS = (
    "caffeine",
    "carvedilol",
    "ketamine",
    "midazolam",
    "propafenone",
    "tacrine",
    "tolterodine",
    "verapamil",
)
DRUMAP_V2_DRUGS = ("entacapone", "tolcapone")


def _extract_chembl_hlm_clint(con: duckdb.DuckDBPyConnection, cid: str) -> dict | None:
    rows = con.execute(
        """
        SELECT value, units, pubmed_id, assay_chembl_id, assay_description
        FROM core.pk_measurement
        WHERE molecule_chembl_id = ?
          AND (lower(coalesce(species,'')) LIKE '%human%' OR lower(coalesce(organism,'')) LIKE '%homo%')
          AND relation = '=' AND value IS NOT NULL AND value > 0
          AND (
            lower(coalesce(parameter,'')) LIKE '%clint%'
            OR lower(coalesce(standard_type,'')) LIKE '%clint%'
            OR (lower(coalesce(assay_description,'')) LIKE '%microsom%'
                AND lower(coalesce(standard_type,'')) IN ('cl','clint','cl_int'))
          )
        """,
        [cid],
    ).fetchall()
    by_ref: dict[str, list[float]] = defaultdict(list)
    for val, unit, pmid, acid, desc in rows:
        u = (unit or "").strip().lower()
        d = (desc or "").lower()
        if "microsom" not in d or ("liver" not in d and "hepat" not in d):
            continue
        if u not in PER_PROTEIN_UNITS:
            continue
        if _SINGLE_ENZYME.search(d) or _BAD_MATRIX_RE.search(d):
            continue
        if "unbound" in d:
            continue  # total apparent CLint only, matching P29.2 priority
        ref = f"PMID:{pmid}" if pmid else str(acid)
        by_ref[ref].append(float(val))
    if not by_ref:
        return None
    per_ref = {ref: geometric_mean(vals) for ref, vals in by_ref.items()}
    kept = {
        ref: v
        for ref, v in per_ref.items()
        if len(per_ref) < 3
        or max(v, mid := median(x for r, x in per_ref.items() if r != ref))
        / min(v, mid)
        <= CLINT_REF_OUTLIER_FOLD
    } or per_ref
    dropped = sorted(set(per_ref) - set(kept))
    return {
        "clint_ul_min_mg": round(median(kept.values()), 4),
        "units": "uL/min/mg",
        "protein_mg_mL": 0.5,
        "protein_basis": "declared default 0.5 mg/mL (Sloczynska 2019, PMID 31259741)",
        "provenance_class": "chembl_hlm",
        "n_refs_kept": len(kept),
        "n_refs_dropped_outlier": len(dropped),
        "refs": sorted(kept.keys()),
    }


def _extract_drumap_hlm_clint(dm: dict, inn: str) -> dict | None:
    entries = dm.get(inn, [])
    vals = []
    dijs = []
    for e in entries:
        if e.get("source") != "NIBIOHN":
            continue
        v = str(e.get("value", "")).strip()
        if not v or v.startswith(("<", ">")):
            continue
        fv = float(v)
        if fv > 0:
            vals.append(fv)
            dijs.append(str(e.get("dij", "DruMAP:NIBIOHN")))
    if not vals:
        return None
    return {
        "clint_ul_min_mg": round(median(vals), 4),
        "units": "uL/min/mg",
        "protein_mg_mL": 1.0,
        "protein_basis": "assay-reported 1.0 mg protein/mL (DruMAP v3.0 NIBIOHN HLM)",
        "provenance_class": "drumap_nibiohn_hlm",
        "n_refs_kept": len(set(dijs)),
        "n_refs_dropped_outlier": 0,
        "refs": sorted(set(dijs)),
    }


def _extract_human_fu(con: duckdb.DuckDBPyConnection, cid: str) -> dict | None:
    rows = con.execute(
        """
        SELECT standard_type, value, pubmed_id, assay_description
        FROM core.pk_measurement
        WHERE molecule_chembl_id = ?
          AND (lower(coalesce(species,'')) LIKE '%human%' OR lower(coalesce(organism,'')) LIKE '%homo%')
          AND relation = '=' AND value IS NOT NULL AND value > 0
          AND (lower(coalesce(parameter,'')) IN ('fu','ppb')
               OR lower(coalesce(standard_type,'')) IN ('fu','ppb','fup'))
        """,
        [cid],
    ).fetchall()
    by_ref: dict[str, list[float]] = defaultdict(list)
    for stype, val, pmid, desc in rows:
        d = (desc or "").lower()
        if _BAD_FU_RE.search(d):
            continue
        st = (stype or "").lower()
        fv = float(val)
        if st in ("fu", "fup") and 0 < fv <= 1.0:
            fu = fv
        elif st == "ppb" and 0 <= fv < 100.0:
            fu = (100.0 - fv) / 100.0
        else:
            continue
        ref = f"PMID:{pmid}" if pmid else "ChEMBL:no-pmid"
        by_ref[ref].append(fu)
    if not by_ref:
        return None
    per_ref = {ref: geometric_mean(vals) for ref, vals in by_ref.items()}
    return {
        "fu_plasma": round(median(per_ref.values()), 6),
        "n_refs": len(per_ref),
        "refs": sorted(per_ref.keys()),
    }


def main() -> None:
    split = load_split()
    p28_ho = set(split["heldout"])
    v2_train, v2_ho = v2_partition()
    v2_train_set, v2_ho_set = set(v2_train), set(v2_ho)
    p296_drugs = {p.drug for p in score_train_binding_corrected()["cl"].predictions}

    v2_pk = load_v2_human_pk()
    con = duckdb.connect(str(LAKE_PATH), read_only=True)
    dm = json.load(DRUMAP_PATH.open())

    records: dict[str, dict] = {}
    for inn in CHEMBL_V2_DRUGS + DRUMAP_V2_DRUGS:
        # Hard anti-leak assertions: never touch either held-out split.
        assert inn in v2_train_set, f"{inn} not in v2_train"
        assert inn not in v2_ho_set, f"{inn} is in v2_heldout!"
        assert inn not in p28_ho, f"{inn} is in P28.1 heldout!"
        assert inn not in p296_drugs, f"{inn} already in P29.6 train!"

        pk_rec = v2_pk[inn]
        cl_obj = pk_rec["clearance_iv"]
        cid = pk_rec["chembl_id"]
        if inn in CHEMBL_V2_DRUGS:
            clint = _extract_chembl_hlm_clint(con, cid)
        else:
            clint = _extract_drumap_hlm_clint(dm, inn)
        assert clint is not None, f"missing QC'd CLint for {inn}"
        fu = _extract_human_fu(con, cid)
        assert fu is not None, f"missing human fu for {inn}"

        ps = PHYSCHEM_VERIFIED[inn]
        assert ps["chembl_id"] == cid
        truth_refs = sorted(
            {
                f"PMID:{s['pmid']}" if s.get("pmid") else str(s.get("chembl_document_id", ""))
                for s in (cl_obj.get("sources") or [])
                if isinstance(s, dict)
            }
        )
        records[inn] = {
            "inn": inn,
            "chembl_id": cid,
            "split": "v2_train",
            "tier": "chembl" if inn in CHEMBL_V2_DRUGS else "drumap_nibiohn",
            "cl_truth_ml_min_kg": float(cl_obj["value"]),
            "cl_truth_refs": truth_refs,
            "clint": clint,
            "fu": fu,
            "physchem": ps,
        }

    payload = {
        "description": (
            "F2 train-only expansion of human IVIVE CL calibration drugs from "
            "v2_train (strictly excluding BOTH P28.1 held-out and v2 held-out "
            "splits). Built reproducibly by scripts/build_f2_train_expansion.py "
            "applying the P29.2 + 8bd4b8e unit, organ, single-enzyme, and 30-fold "
            "reference-outlier QC screens."
        ),
        "n_chembl_tier": len(CHEMBL_V2_DRUGS),
        "n_drumap_tier": len(DRUMAP_V2_DRUGS),
        "drugs": records,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {OUT_PATH} ({len(records)} train-only drugs)")
    for inn, r in records.items():
        print(
            f"  {inn:14s} [{r['tier']:14s}] CL_obs={r['cl_truth_ml_min_kg']:5.2f} "
            f"CLint={r['clint']['clint_ul_min_mg']:7.2f} (n_ref={r['clint']['n_refs_kept']}, drop={r['clint']['n_refs_dropped_outlier']}) "
            f"fu={r['fu']['fu_plasma']:.4f} logP={r['physchem']['logp']:5.2f} ({r['physchem']['ionization_class']})"
        )


if __name__ == "__main__":
    main()
