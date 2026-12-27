"""Merge curated F2 physchem records into src/neurocascade/benchmark/physchem.json.

Reads a curation table (JSON, drug -> record) from the path given as argv[1],
validates that every record carries the provenance fields the P29.6 arm and its
tests require, and splices the new records into the file as text, in the house
style (grouped key lines, long provenance strings on their own line). Splicing
text rather than re-dumping the JSON keeps the diff to the records actually
added: a re-dump reformats all 21 existing records and buries the change.

Refuses to restate a drug already in the file unless --force is given, so a
coverage pass cannot silently move a frozen input.
"""
import json
import sys
from pathlib import Path

TARGET = Path("src/neurocascade/benchmark/physchem.json")
REQUIRED = ("chembl_id", "logp", "logp_source", "pka_source",
            "ionization_class", "rb", "rb_basis", "rb_source")


def _check(inn, rec, present, force):
    missing = [f for f in REQUIRED if f not in rec or rec[f] in (None, "")]
    if missing:
        return f"missing {missing}"
    if rec["ionization_class"] not in {"base", "neutral", "acid"}:
        return "ionization_class must be base, neutral or acid"
    if rec["rb_basis"] not in {"measured", "default"}:
        return "rb_basis must be measured or default"
    if rec["rb_basis"] == "default":
        if "searched-and-empty" not in rec["rb_source"]:
            return "a default Rb must record the search that came up empty"
        if float(rec["rb"]) not in (1.0, 0.55):
            return "a default Rb must be the class default (1.0 or 0.55)"
    if rec["rb_basis"] == "measured" and not str(rec.get("rb_pmid", "")).isdigit():
        return "a measured Rb must cite a numeric PMID"
    if inn in present and not force:
        return "already present (use --force)"
    return None


def _render(inn, rec):
    """One record in the file's house style, indented to sit under "drugs"."""
    j = json.dumps
    lines = [f'    {j(inn)}: {{']
    lines.append(f'      "chembl_id": {j(rec["chembl_id"])}, "logp": {rec["logp"]}, '
                 f'"logp_source": {j(rec["logp_source"])},')
    pka = rec.get("pka")
    pka_part = f'"pka": {pka}, ' if pka is not None else ""
    lines.append(f'      {pka_part}"pka_source": {j(rec["pka_source"])}, '
                 f'"ionization_class": {j(rec["ionization_class"])},')
    lines.append(f'      "rb": {rec["rb"]}, "rb_basis": {j(rec["rb_basis"])},')
    lines.append(f'      "rb_source": {j(rec["rb_source"])}' +
                 ("," if rec.get("rb_pmid") or rec.get("note") else ""))
    if rec.get("rb_pmid"):
        lines.append(f'      "rb_pmid": {j(rec["rb_pmid"])}' +
                     ("," if rec.get("note") else ""))
    if rec.get("note"):
        lines.append(f'      "note": {j(rec["note"])}')
    lines.append("    }")
    return "\n".join(lines)


def main(argv):
    if len(argv) < 2:
        print("usage: f2_physchem_merge.py <curation.json> [--force]", file=sys.stderr)
        return 2
    force = "--force" in argv
    curation = json.loads(Path(argv[1]).read_text())
    text = TARGET.read_text()
    present = json.loads(text)["drugs"]

    for inn, rec in curation.items():
        problem = _check(inn, rec, present, force)
        if problem:
            print(f"REFUSED {inn}: {problem}", file=sys.stderr)
            return 1

    # splice before the closing brace of the "drugs" object, which is the last
    # "  }" line before the file's final "}"
    lines = text.rstrip("\n").split("\n")
    assert lines[-1] == "}" and lines[-2] == "  }", "unexpected file tail"
    body = ",\n".join(_render(inn, curation[inn]) for inn in sorted(curation))
    lines[-3] = lines[-3] + ","          # comma after the previous last record
    out = "\n".join(lines[:-2] + [body] + lines[-2:]) + "\n"

    merged = json.loads(out)             # refuse to write unparseable JSON
    assert set(merged["drugs"]) == set(present) | set(curation)
    for inn in present:
        assert merged["drugs"][inn] == present[inn], f"{inn} changed"
    TARGET.write_text(out)
    print("merged:", ", ".join(sorted(curation)))
    print("physchem records now:", len(merged["drugs"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
