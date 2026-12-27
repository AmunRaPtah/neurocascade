"""F2 coverage: collect candidate physchem inputs (ALogP, pKa, ionisation) for
the split drugs that have human IV CL truth but no ``physchem.json`` record.

Reads the per-drug ChEMBL id from ``src/neurocascade/benchmark/adme/<inn>.json``
and writes a candidate table to stdout for manual curation into
``src/neurocascade/benchmark/physchem.json``. Nothing here is committed
automatically: every value still needs a provenance decision.

Sources are the same provenance classes the existing records use:
  * ChEMBL_37 molecule endpoint -> ALogP (``logp_source`` "ChEMBL_37 ALogP"),
    plus the calculated ChemAxon pKa/logD for cross-reference only.
  * PubChem PUG-View -> the experimental "Dissociation Constants" strings, which
    is where the existing records' pKa values come from.

Usage: PYTHONPATH=src python3 -I scripts/f2_physchem_fetch.py <inn> [inn ...]
"""
from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

CHEMBL = "https://www.ebi.ac.uk/chembl/api/data/molecule/{}.json"
PUG_CID = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{}/cids/JSON"
PUG_VIEW = (
    "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/{}/JSON"
    "?heading=Dissociation+Constants"
)
ADME_DIR = Path("src/neurocascade/benchmark/adme")


def _get(url, tries=3):
    for attempt in range(tries):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "neurocascade-f2/1.0"}
            )
            with urllib.request.urlopen(req, timeout=45) as fh:
                return json.load(fh)
        except Exception as exc:  # noqa: BLE001 - report and continue
            if attempt == tries - 1:
                print("    ! %s: %s" % (type(exc).__name__, exc), file=sys.stderr)
                return None
            time.sleep(2 + 3 * attempt)
    return None


def chembl_props(chembl_id):
    data = _get(CHEMBL.format(chembl_id)) or {}
    props = data.get("molecule_properties") or {}
    return {
        "pref_name": data.get("pref_name"),
        "alogp": props.get("alogp"),
        "cx_most_bpka": props.get("cx_most_bpka"),
        "cx_most_apka": props.get("cx_most_apka"),
        "cx_logd": props.get("cx_logd"),
        "cx_logp": props.get("cx_logp"),
    }


def pubchem_pka(name):
    cids = _get(PUG_CID.format(urllib.parse.quote(name)))
    cid = None
    if cids:
        ids = cids.get("IdentifierList", {}).get("CID") or []
        cid = ids[0] if ids else None
    if cid is None:
        return {"cid": None, "strings": []}
    view = _get(PUG_VIEW.format(cid)) or {}
    record = view.get("Record", {})
    sources = {}
    for ref in record.get("Reference", []) or []:
        sources[ref.get("ReferenceNumber")] = ref.get("SourceName")
    strings = []

    def walk(node):
        if isinstance(node, dict):
            info = node.get("Information")
            if isinstance(info, list):
                for item in info:
                    value = ((item or {}).get("Value") or {}).get("StringWithMarkup")
                    for sm in value or []:
                        strings.append(
                            {
                                "value": str((sm or {}).get("String")),
                                "source": sources.get(item.get("ReferenceNumber")),
                                "name": item.get("Name"),
                            }
                        )
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(record)
    seen = []
    for s in strings:
        if s not in seen:
            seen.append(s)
    return {"cid": cid, "strings": seen}


def main(argv):
    targets = argv[1:]
    if not targets:
        print("give one or more INNs", file=sys.stderr)
        return 2
    out = {}
    for inn in targets:
        path = ADME_DIR / (inn.replace(" ", "_") + ".json")
        if not path.exists():
            path = ADME_DIR / (inn + ".json")
        record = json.loads(path.read_text()) if path.exists() else {}
        chembl_id = record.get("chembl_query_id")
        print("== %s (%s)" % (inn, chembl_id), file=sys.stderr)
        entry = {"inn": inn, "chembl_id": chembl_id}
        if chembl_id:
            entry["chembl"] = chembl_props(chembl_id)
        entry["pubchem"] = pubchem_pka(inn)
        out[inn] = entry
        time.sleep(0.4)
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
