#!/usr/bin/env python3
"""P36.2: TRAIN-side build for the three-source liability label hierarchy and
the Ki n label n existing-Cmax universe, with the curation-needed report.

``python3 -I scripts/p36_2_build.py build``
    Offline over the read-only datalake (/root/datalake/lake.duckdb) plus the
    frozen v2 artifacts (binding.json, truth/human_cmax.json). Writes, under
    ``src/neurocascade/benchmark/v2/p36/``: ``labels_train.json`` (per drug x
    scored liability label AND the source that set it), ``label_provenance.json``
    (per liability per source, which train drugs each source labelled and how),
    ``pt_listing.json`` (per source, map terms matched over train drugs) and
    ``universe_train.json`` (per liability: the Ki n label n existing-Cmax
    members). Writes ``results/P36-curation-needed.json`` (the key output: per
    scored liability, the TRAIN drugs with Ki-at-receptor AND a label but
    MISSING an existing Cmax value) and ``results/P36.2.json`` (summary).

Governing spec: docs/prereg-p36-go.md (sealed at git ref f3bc913). Rules fixed
by the prereg and reproduced here:

* Universe (per liability) = a drug with (a) a measured Ki at >= 1 of that
  liability's receptors, (b) a label from the hierarchy, and (c) a therapeutic
  Cmax. For THIS build, (c) is ONLY an existing human_cmax.json status=="value"
  row. Nothing is fetched, estimated or fabricated.
* Liability receptor anchors: eps=DRD2, sedation=HRH1,
  anticholinergic=CHRM1/2/3/4/5, orthostatic_hypotension=ADRA1A/1B/1D.
  seizure is UNSCORED in P36. Scored = these four.
* Label hierarchy (first source with a record for (drug,liability) sets the
  label; later sources are not consulted): SIDER > trial-AE placebo-contrast >
  FAERS.
  - SIDER: positive iff a mapped PT has placebo-adjusted frequency_upper
    >= 0.01; negative iff a SIDER record exists with no qualifying PT. Built
    with sider_labels.build_train_labels / label_drug (reused verbatim).
  - trial-AE (core.trial_ae_placebo_contrast): positive iff some mapped term
    has rate_diff >= 0.05 AND act_rate >= 2*pl_rate; negative iff a record
    exists with no qualifying term. Rates are fractions 0-1.
  - FAERS (core.faers_signal): positive iff some mapped pt has prr >= 2 AND
    a >= 3; negative iff the compound appears with no qualifying mapped pt.
  - absent from all three = excluded (NOT negative).
* Split: held-out iff sider_labels.p35_heldout(inn) (sha256(inn) % 10 in
  {0,1}). This build is TRAIN-ONLY: every artifact contains only train INNs.
  A held-out-safety self-audit asserts this after the build.

Identity: the canonical join key is inn = lower(trim(core.compound.name)).
  - PDSP Ki rows map by SMILES -> InChIKey (aux.pdsp_smiles_inchikey) ->
    core.compound.inchikey -> inn, reusing v2_binding.pdsp_measurements.
  - SIDER maps by the STITCH flat id -> PubChem CID -> core.compound.pubchem_cid
    -> inn (flat-only; see the enantiomer caveat in provenance).
  - trial-AE / FAERS compound_id maps by 'CHEMBL:<id>' -> chembl_id, else by
    InChIKey -> core.compound.inchikey.

Binding-source limitation (reported honestly): anchor Ki for drugs beyond the
331 v2 drugs comes from the PDSP Ki database ONLY. The ChEMBL and GtoPdb tiers
of scripts/v2_binding.py are NOT re-run over the expanded ligand set (that
needs live network over thousands of ligands). v2 drugs additionally use their
frozen binding.json anchors. So a non-v2 candidate's universe/curation
membership rests on PDSP measured Ki alone.
"""
from __future__ import annotations

import collections
import json
import sys
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (dropped by -I)

import duckdb  # noqa: E402

from neurocascade.benchmark.v2 import (  # noqa: E402
    load_v2_binding, load_v2_human_cmax)
from neurocascade.benchmark.v2 import sider_labels as sl  # noqa: E402
import v2_binding as vb  # noqa: E402  (scripts/ on sys.path via __main__)

LAKE = Path("/root/datalake/lake.duckdb")
P36_DIR = ROOT / "src" / "neurocascade" / "benchmark" / "v2" / "p36"
RESULTS = ROOT / "results"

# Gene -> scored liability (the P36 universe inclusion anchors). seizure has no
# anchor and is unscored; HTR2C is a v2 anchor target but not for any scored
# liability here, so it is not a universe receptor.
GENE_LIABILITY = {
    "DRD2": "eps",
    "HRH1": "sedation",
    "CHRM1": "anticholinergic", "CHRM2": "anticholinergic", "CHRM3": "anticholinergic",
    "CHRM4": "anticholinergic", "CHRM5": "anticholinergic",
    "ADRA1A": "orthostatic_hypotension", "ADRA1B": "orthostatic_hypotension",
    "ADRA1D": "orthostatic_hypotension",
}
SCORED = ("eps", "sedation", "anticholinergic", "orthostatic_hypotension")
ANCHOR_GENES = set(GENE_LIABILITY)
# Scored-liability term map (the frozen P35/P36 map, scored liabilities only).
SCORED_PTS = {liab: sl.LIABILITY_PTS[liab] for liab in SCORED}

TRIAL_RATE_DIFF = 0.05
TRIAL_RATIO = 2.0
FAERS_PRR = 2.0
FAERS_A = 3.0
THRESHOLD = Decimal("0.01")


def _dump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False, sort_keys=False) + "\n")


def _liab_term_values() -> str:
    rows = [f"('{liab}','{term.casefold()}')" for liab, terms in SCORED_PTS.items()
            for term in terms]
    return "(VALUES " + ",".join(rows) + ") AS lt(liab, termcf)"


# --------------------------------------------------------------- binding (Ki)

def pdsp_anchor_binding(con) -> dict[str, set[str]]:
    """inn -> set of scored liabilities with a measured PDSP HUMAN Ki at an
    anchor gene. Reuses v2_binding.pdsp_measurements with an aux SMILES->InChIKey
    lookup (no RDKit) and core.compound InChIKey->inn keying."""
    # key_to_inn: standardized InChIKey -> inn, dropping InChIKeys shared by >1 inn.
    key_to_inn: dict[str, str] = {}
    clash: set[str] = set()
    for inchikey, name in con.execute(
            "select inchikey, lower(trim(name)) from core.compound "
            "where inchikey is not null and name is not null").fetchall():
        inn = key_to_inn.get(inchikey)
        if inn is not None and inn != name:
            clash.add(inchikey)
        key_to_inn[inchikey] = name
    for k in clash:
        del key_to_inn[k]
    aux_map = dict(con.execute(
        "select smiles, inchikey from aux.pdsp_smiles_inchikey "
        "where smiles is not null").fetchall())
    # PDSP rows for anchor genes, mapped to the CSV-style keys pdsp_measurements wants.
    rows = []
    for (gene, smiles, ki_nm, note, lig_name, lig_id, link, ref, hot) in con.execute(
            "select gene_symbol, smiles, ki_nm, ki_note, ligand_name, ligand_id, "
            "link, reference, hot_ligand from neuro.pdsp_ki_database "
            "where species='HUMAN' and gene_symbol in {} and smiles is not null"
            .format(tuple(sorted(ANCHOR_GENES)))).fetchall():
        rows.append({
            "species": "HUMAN", "Unigene": gene, "ki Note": "" if note is None else note,
            "ki Val": "" if ki_nm is None else repr(ki_nm), "SMILES": smiles,
            "Ligand Name": lig_name or "", "Ligand ID": lig_id or "",
            "Link": link or "", "Reference": ref or "", "Hotligand": hot or "",
        })
    measured, _censored, _n, _stats = vb.pdsp_measurements(
        rows, key_to_inn, ANCHOR_GENES, smiles_key=lambda s: aux_map.get(s))
    out: dict[str, set[str]] = collections.defaultdict(set)
    for (inn, gene) in measured:
        out[inn].add(GENE_LIABILITY[gene])
    return out


def v2_anchor_binding() -> dict[str, set[str]]:
    """inn -> set of scored liabilities with a measured Ki at an anchor gene in
    the frozen v2 binding.json (targets == measured Ki)."""
    out: dict[str, set[str]] = collections.defaultdict(set)
    for inn, row in load_v2_binding().items():
        for gene in row.get("targets", {}):
            if gene in GENE_LIABILITY:
                out[inn].add(GENE_LIABILITY[gene])
    return out


# ------------------------------------------------------------------ SIDER

def sider_labels_for(con, train_inns: set[str]):
    """Return (sider_labels, has_record, pt_hits, ambig_flats).

    sider_labels[inn][liab] from sl.build_train_labels over resolved train
    drugs; has_record[inn] bool; pt_hits[liab][pt] = #train drugs with a mapped
    frequency row for that PT."""
    # STITCH flat -> inn via PubChem CID -> core.compound.pubchem_cid (flat only).
    flat_inns: dict[str, set[str]] = collections.defaultdict(set)
    for flat, inn in con.execute(
            "with flats as (select distinct stitch_compound_flat f from clinical.sider_frequencies "
            "union select distinct stitch_compound_flat from clinical.sider_side_effects), "
            "pc as (select f, cast(cast(substr(f,5) as bigint) as varchar) cid from flats) "
            "select pc.f, lower(trim(c.name)) from pc "
            "join core.compound c on c.pubchem_cid=pc.cid").fetchall():
        flat_inns[flat].add(inn)
    ambig_flats = sorted(f for f, s in flat_inns.items() if len(s) > 1)
    flat_to_inn = {f: min(s) for f, s in flat_inns.items()}  # deterministic pick
    train_flats = {f: inn for f, inn in flat_to_inn.items()
                   if inn in train_inns and not sl.p35_heldout(inn)}

    rows = {inn: {"has_record": False, "n_freq_rows": 0, "mapped_rows": [],
                  "_seen": set(), "listed_pts": set()} for inn in set(train_flats.values())}
    # frequency rows
    for flat, placebo_flag, fdesc, fupper, sename in con.execute(
            "select stitch_compound_flat, placebo_flag, frequency_desc, frequency_upper, "
            "side_effect_name from clinical.sider_frequencies").fetchall():
        inn = train_flats.get(flat)
        if inn is None:
            continue
        e = rows[inn]
        e["has_record"] = True
        e["n_freq_rows"] += 1
        if sl.liability_of(sename) and fupper not in (None, ""):
            row = {"side_effect_name": sename, "placebo": placebo_flag == "placebo",
                   "frequency_upper": fupper, "frequency_desc": fdesc or ""}
            key = (sename, row["placebo"], fupper, row["frequency_desc"])
            if key not in e["_seen"]:
                e["_seen"].add(key)
                e["mapped_rows"].append(row)
    # side-effect (listed) rows
    for flat, sename in con.execute(
            "select stitch_compound_flat, side_effect_name from clinical.sider_side_effects").fetchall():
        inn = train_flats.get(flat)
        if inn is None:
            continue
        rows[inn]["has_record"] = True
        if sl.liability_of(sename):
            rows[inn]["listed_pts"].add(sename)
    drug_rows = {}
    for inn, e in rows.items():
        if not e["has_record"]:
            continue
        drug_rows[inn] = {"has_record": True, "mapped_rows": e["mapped_rows"],
                          "listed_pts": sorted(e["listed_pts"]),
                          "n_freq_rows": e["n_freq_rows"]}
    labels = sl.build_train_labels(drug_rows)  # raises on any held-out inn
    has_record = {inn: True for inn in drug_rows}
    pt_hits: dict[str, dict[str, int]] = {liab: collections.Counter() for liab in SCORED}
    for inn, e in drug_rows.items():
        seen_pt = {r["side_effect_name"].casefold() for r in e["mapped_rows"]}
        for liab, terms in SCORED_PTS.items():
            for pt in terms:
                if pt.casefold() in seen_pt:
                    pt_hits[liab][pt] += 1
    return labels, has_record, pt_hits, ambig_flats


# -------------------------------------------------- trial-AE and FAERS

_RESOLVE = (
    "case when {c} like 'CHEMBL:%' then "
    "(select lower(trim(k.name)) from core.compound k "
    " where k.chembl_id = replace({c},'CHEMBL:','') limit 1) "
    "else (select lower(trim(k.name)) from core.compound k "
    " where k.inchikey = {c} limit 1) end")


def source_labels(con, table: str, term_col: str, qualify_sql: str, train_inns: set[str]):
    """Return (record_inns, pos[(inn,liab)], term_hits, qual_hits) for a signal
    table resolved to inn. pos is 1 iff some qualifying mapped term; the record
    set makes absence of a qualifying term a negative."""
    res_cte = (f"res as (select t.compound_id, {_RESOLVE.format(c='t.compound_id')} inn "
               f"from (select distinct compound_id from {table} where compound_id is not null) t)")
    # record set (any resolved row)
    record_inns = {inn for (inn,) in con.execute(
        f"with {res_cte} select distinct inn from res where inn is not null").fetchall()
        if inn in train_inns and not sl.p35_heldout(inn)}
    # per (inn, liab): qualifying positive, and term-present counts
    rows = con.execute(
        f"with {res_cte} "
        f"select res.inn, lt.liab, "
        f"max(case when {qualify_sql} then 1 else 0 end) pos, "
        f"count(*) n_term_rows "
        f"from {table} t join res on res.compound_id=t.compound_id "
        f"join {_liab_term_values()} on lower(trim(t.{term_col}))=lt.termcf "
        f"where res.inn is not null group by 1,2").fetchall()
    pos: dict[tuple[str, str], int] = {}
    term_hits: dict[str, set[str]] = {liab: set() for liab in SCORED}
    qual_hits: dict[str, set[str]] = {liab: set() for liab in SCORED}
    for inn, liab, p, _n in rows:
        if inn not in train_inns or sl.p35_heldout(inn):
            continue
        pos[(inn, liab)] = int(p)
        term_hits[liab].add(inn)
        if p:
            qual_hits[liab].add(inn)
    return record_inns, pos, term_hits, qual_hits


# --------------------------------------------------------------------- build

def build(argv: list[str]) -> None:
    con = duckdb.connect(str(LAKE), read_only=True)
    P36_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    # (1) Binding at anchors (Ki) -> candidate drugs.
    pdsp_bind = pdsp_anchor_binding(con)
    v2_bind = v2_anchor_binding()
    binding: dict[str, set[str]] = collections.defaultdict(set)
    for src in (pdsp_bind, v2_bind):
        for inn, liabs in src.items():
            binding[inn] |= liabs
    train_candidates = {inn for inn in binding if not sl.p35_heldout(inn)}

    # (2) Labels from the three sources, train candidates only.
    sider_lab, sider_has, sider_pt_hits, ambig_flats = sider_labels_for(con, train_candidates)
    trial_rec, trial_pos, trial_term, trial_qual = source_labels(
        con, "core.trial_ae_placebo_contrast", "term",
        f"t.rate_diff >= {TRIAL_RATE_DIFF} and t.act_rate >= {TRIAL_RATIO}*t.pl_rate",
        train_candidates)
    faers_rec, faers_pos, faers_term, faers_qual = source_labels(
        con, "core.faers_signal", "pt",
        f"t.prr >= {FAERS_PRR} and t.a >= {FAERS_A}", train_candidates)

    # (3) Hierarchy resolver per (inn, liability): first source with a record.
    cmax = load_v2_human_cmax()

    def has_cmax(inn: str) -> bool:
        r = cmax.get(inn)
        return bool(r) and r.get("status") == "value"

    labels: dict[str, dict[str, dict]] = {}
    for inn in sorted(train_candidates):
        per = {}
        for liab in SCORED:
            if sider_has.get(inn):
                per[liab] = {"label": sider_lab[inn][liab]["label"], "source": "sider"}
            elif inn in trial_rec:
                per[liab] = {"label": trial_pos.get((inn, liab), 0), "source": "trial_ae"}
            elif inn in faers_rec:
                per[liab] = {"label": faers_pos.get((inn, liab), 0), "source": "faers"}
            else:
                per[liab] = {"label": "excluded", "source": None}
        labels[inn] = per

    # (4) Universe (Ki n label n existing-Cmax) and curation-needed, per liability.
    universe: dict[str, list[str]] = {liab: [] for liab in SCORED}
    ki_label: dict[str, list[str]] = {liab: [] for liab in SCORED}   # Ki n label (any Cmax)
    curation: dict[str, list[str]] = {liab: [] for liab in SCORED}   # Ki n label n NO existing Cmax
    for inn in sorted(train_candidates):
        for liab in SCORED:
            if liab not in binding[inn]:
                continue
            lab = labels[inn][liab]["label"]
            if lab not in (0, 1):
                continue
            ki_label[liab].append(inn)
            if has_cmax(inn):
                universe[liab].append(inn)
            else:
                curation[liab].append(inn)

    # ---- artifacts -------------------------------------------------------
    sider_prov = ("SIDER 4.1 via clinical.sider_frequencies/sider_side_effects; "
                  "STITCH flat id -> PubChem CID -> core.compound.pubchem_cid -> inn "
                  "(flat only: stereoisomers filed under one flat id may be conflated).")
    provenance = {
        "task": "P36.2",
        "prereg": "docs/prereg-p36-go.md (sealed at git ref f3bc913)",
        "datalake": str(LAKE),
        "join_key": "inn = lower(trim(core.compound.name))",
        "scored_liabilities": list(SCORED),
        "gene_to_liability": GENE_LIABILITY,
        "label_hierarchy": "SIDER > trial_ae_placebo_contrast > faers_signal "
                           "(first source with a record for (drug,liability) sets the label)",
        "thresholds": {
            "sider_positive": "placebo-adjusted frequency_upper >= 0.01",
            "trial_positive": "rate_diff >= 0.05 and act_rate >= 2*pl_rate (rates are fractions)",
            "faers_positive": "prr >= 2 and a >= 3",
            "cmax": "existing human_cmax.json status=='value' ONLY (nothing fetched/estimated)"},
        "sources": {
            "sider": sider_prov,
            "trial_ae": "core.trial_ae_placebo_contrast; compound_id 'CHEMBL:<id>'->chembl_id "
                        "else InChIKey->core.compound.inchikey.",
            "faers": "core.faers_signal; same compound_id resolution.",
            "binding": "anchor Ki from PDSP (neuro.pdsp_ki_database via v2_binding.pdsp_measurements, "
                       "aux.pdsp_smiles_inchikey SMILES->InChIKey) UNION frozen v2 binding.json "
                       "anchors for the 331 v2 drugs."},
        "binding_source_limitation": "ChEMBL and GtoPdb binding tiers were NOT re-run over the "
                                     "expanded (non-v2) ligand set; those need live network over "
                                     "thousands of ligands. Non-v2 candidates rest on PDSP measured "
                                     "Ki only.",
        "split": "TRAIN only; held-out iff sider_labels.p35_heldout(inn). No held-out INN appears "
                 "in any artifact (asserted by the self-audit).",
        "sider_ambiguous_flats": len(ambig_flats),
    }

    _dump(P36_DIR / "labels_train.json", {
        "description": "P36 train liability labels per scored liability, each with the hierarchy "
                       "source (sider|trial_ae|faers|null) that set it. Train candidates = drugs with "
                       "a measured anchor Ki (PDSP or v2 binding.json).",
        "provenance": provenance,
        "n_train_candidates": len(train_candidates),
        "drugs": labels})

    def _src_block(source):
        block = {liab: {"positive": [], "negative": []} for liab in SCORED}
        for inn in sorted(train_candidates):
            for liab in SCORED:
                if labels[inn][liab]["source"] != source:
                    continue
                lab = labels[inn][liab]["label"]
                if lab == 1:
                    block[liab]["positive"].append(inn)
                elif lab == 0:
                    block[liab]["negative"].append(inn)
        return block

    provenance_block = {src: _src_block(src) for src in ("sider", "trial_ae", "faers")}
    _dump(P36_DIR / "label_provenance.json", {
        "description": "Per scored liability per source: which train drugs that source labelled "
                       "positive/negative (only where that source is the one the hierarchy used).",
        "counts": {src: {liab: {"positive": len(b["positive"]), "negative": len(b["negative"])}
                         for liab, b in blocks.items()}
                   for src, blocks in provenance_block.items()},
        "drugs": provenance_block})

    _dump(P36_DIR / "pt_listing.json", {
        "description": "Map terms matched over train candidate drugs, per source. SIDER: #drugs with "
                       "a mapped frequency row for the PT. trial_ae/faers: #drugs with any record for "
                       "the term, and #drugs with a QUALIFYING record.",
        "sider": {liab: {pt: sider_pt_hits[liab].get(pt, 0) for pt in SCORED_PTS[liab]}
                  for liab in SCORED},
        "trial_ae": {liab: {"drugs_with_term": len(trial_term[liab]),
                            "drugs_with_qualifying_term": len(trial_qual[liab])} for liab in SCORED},
        "faers": {liab: {"drugs_with_term": len(faers_term[liab]),
                         "drugs_with_qualifying_term": len(faers_qual[liab])} for liab in SCORED}})

    _dump(P36_DIR / "universe_train.json", {
        "description": "P36 train universe per scored liability: measured anchor Ki AND a hierarchy "
                       "label AND an existing human_cmax.json value. Built TRAIN-only.",
        "provenance": provenance,
        "counts": {liab: {"universe_existing_cmax": len(universe[liab]),
                          "ki_and_label": len(ki_label[liab]),
                          "curation_would_add": len(curation[liab])} for liab in SCORED},
        "drugs": {liab: sorted(universe[liab]) for liab in SCORED}})

    distinct_curation = sorted({inn for liab in SCORED for inn in curation[liab]})
    _dump(RESULTS / "P36-curation-needed.json", {
        "description": "KEY OUTPUT. Per scored liability, TRAIN drugs that have a measured Ki at the "
                       "liability's receptor(s) AND a hierarchy label but are MISSING an existing "
                       "human_cmax.json value. Curating a therapeutic Cmax for these would add them to "
                       "the universe. TRAIN-only; no held-out drug, no fabricated value.",
        "provenance": provenance,
        "per_liability": {liab: {
            "universe_on_existing_cmax": len(universe[liab]),
            "ki_and_label": len(ki_label[liab]),
            "curation_needed_count": len(curation[liab]),
            "drugs": [{"inn": inn, "label": labels[inn][liab]["label"],
                       "label_source": labels[inn][liab]["source"],
                       "cmax_status": (cmax.get(inn) or {}).get("status", "absent")}
                      for inn in sorted(curation[liab])],
        } for liab in SCORED},
        "total_distinct_drugs_needing_curation": len(distinct_curation),
        "distinct_drugs": distinct_curation})

    # (5) Held-out-safety self-audit.
    written = set(labels) | {inn for liab in SCORED for inn in universe[liab]} \
        | {inn for liab in SCORED for inn in curation[liab]} \
        | set(sider_has) | trial_rec | faers_rec
    leaked = sorted(inn for inn in written if sl.p35_heldout(inn))
    audit_pass = not leaked
    assert audit_pass, f"HELD-OUT LEAK: {leaked}"

    summary = {
        "task": "P36.2", "prereg": "docs/prereg-p36-go.md",
        "n_train_candidates": len(train_candidates),
        "n_train_candidates_pdsp_only": len(train_candidates - set(v2_bind)),
        "n_train_candidates_v2": len(train_candidates & set(v2_bind)),
        "per_liability": {liab: {
            "universe_existing_cmax": len(universe[liab]),
            "ki_and_label": len(ki_label[liab]),
            "curation_would_add": len(curation[liab])} for liab in SCORED},
        "label_sources_used": {
            src: len({inn for inn in train_candidates
                      if any(labels[inn][l]["source"] == src for l in SCORED)})
            for src in ("sider", "trial_ae", "faers")},
        "n_excluded_all_liabilities": len([inn for inn in train_candidates
                                           if all(labels[inn][l]["source"] is None for l in SCORED)]),
        "total_distinct_drugs_needing_curation": len(distinct_curation),
        "heldout_safety_audit": "PASS" if audit_pass else "FAIL",
        "sider_ambiguous_flats": len(ambig_flats),
        "binding_source_limitation": provenance["binding_source_limitation"],
    }
    _dump(RESULTS / "P36.2.json", summary)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    {"build": build}[sys.argv[1]](sys.argv[1:])
