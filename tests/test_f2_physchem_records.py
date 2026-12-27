"""F2 guard: every physchem record, not only the ones currently scored.

``tests/test_p29_6_fu_mic_rb.py`` checks the records of the drugs the train
IVIVE arm scores today. F2 adds records for drugs that are not scorable yet
(their CLint or human plasma fu is still missing), and those records become
scoring inputs the moment the missing input is sourced. So the provenance bar
has to hold for every record in the file from the day it is written, not from
the day the drug becomes scorable.
"""
import pytest

from neurocascade.benchmark import human_pk_translation as T

RECORDS = T.load_physchem()["drugs"]
CLASSES = {"base", "neutral", "acid"}


@pytest.mark.parametrize("inn", sorted(RECORDS))
def test_record_carries_its_provenance(inn):
    rec = RECORDS[inn]
    assert rec["chembl_id"].startswith("CHEMBL")
    assert float(rec["logp"]) == rec["logp"] or isinstance(rec["logp"], float)
    assert rec["logp_source"], "logP must name its source"
    assert rec["pka_source"], "pKa must name its source"
    assert rec["ionization_class"] in CLASSES
    assert float(rec["rb"]) > 0
    assert rec["rb_basis"] in {"measured", "default"}
    assert rec["rb_source"]


@pytest.mark.parametrize("inn", sorted(RECORDS))
def test_rb_is_either_cited_or_declared_empty(inn):
    """A default Rb must say it was searched for, and a measured one must cite.

    This is the rule that keeps an unsearched default from quietly becoming a
    model input: the only way to carry Rb = 1.0 is to record the search that
    came up empty.
    """
    rec = RECORDS[inn]
    if rec["rb_basis"] == "default":
        assert float(rec["rb"]) in {1.0, 0.55}, "default Rb is the class default"
        assert "searched-and-empty" in rec["rb_source"]
    else:
        assert rec["rb_pmid"].isdigit(), "a measured Rb cites a numeric PMID"


@pytest.mark.parametrize("inn", sorted(RECORDS))
def test_fu_mic_is_computable_and_bounded(inn):
    """The record's logP must produce a usable fu_mic, not a degenerate one."""
    cfg = T.load_physchem()["fu_mic"]
    value = T.fu_mic(float(RECORDS[inn]["logp"]), float(cfg["protein_mg_mL"]))
    assert 0.0 < value <= 1.0
