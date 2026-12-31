"""Tests for the F2 train-only IVIVE CL expansion, bounded 95% conformal bands,
and the P29.7 literature HLM CLint arm (with verified Correction PMID 39894900)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from neurocascade.benchmark import load_split
from neurocascade.benchmark.f2_ivive_expansion import (
    calibrate_f2_conformal,
    f2_train_rows,
    load_f2_train_expansion_asset,
    render_f2_train_report,
    score_f2_train_expansion,
)
from neurocascade.benchmark.human_pk_translation import (
    score_train,
    score_train_binding_corrected,
)
from neurocascade.benchmark.literature_clint_arm import (
    ARM_CITATION,
    literature_arm_status,
    score_train_literature,
)
from neurocascade.benchmark.v2 import v2_partition

ROOT = Path(__file__).resolve().parents[1]


def test_f2_expansion_contains_zero_heldout_drugs():
    """Hard anti-leak invariant: neither P28.1 held-out nor v2 held-out may
    appear in the F2 train expansion asset or calibration rows."""
    p28_ho = set(load_split()["heldout"])
    _, v2_ho = v2_partition()
    v2_ho_set = set(v2_ho)
    asset_drugs = set(load_f2_train_expansion_asset()["drugs"])
    assert not (asset_drugs & p28_ho)
    assert not (asset_drugs & v2_ho_set)
    for tier in ("chembl", "all"):
        row_drugs = {r.drug for r in f2_train_rows(tier)}
        assert not (row_drugs & p28_ho)
        assert not (row_drugs & v2_ho_set)


def test_frozen_p29_2_and_p29_6_train_numbers_unchanged():
    """The F2 expansion is strictly opt-in and must leave frozen arms bit-identical."""
    p292 = score_train()["cl"]
    p296 = score_train_binding_corrected()["cl"]
    assert p292.n == 15
    assert p292.geometric_mean_fold_error == pytest.approx(2.854830092083889, rel=1e-12)
    assert p296.n == 15
    assert p296.geometric_mean_fold_error == pytest.approx(1.911, abs=0.002)


def test_tier_a_chembl_clears_conformal_power_bar_and_bounds_95_percent():
    """Tier A (pure ChEMBL, n=22 >= 20) must produce finite 80% and 95%
    split-conformal bands with zero unbounded jackknife folds and beat both
    uncorrected IVIVE and the train-mean baseline."""
    res = score_f2_train_expansion("chembl")
    assert res["overall"]["n"] == 22
    bc = res["overall"]["binding_corrected"]
    un = res["overall"]["uncorrected"]
    tm = res["overall"]["train_mean_loo_gmfe"]
    assert bc["gmfe"] < un["gmfe"]
    assert bc["gmfe"] < tm
    assert bc["within_2_fold"] > un["within_2_fold"]

    # Base stratum specifically improves strongly; non-bases do not degrade.
    assert res["bases"]["n"] >= 15
    assert res["bases"]["binding_corrected"]["gmfe"] < res["bases"]["uncorrected"]["gmfe"]
    assert res["non_bases"]["binding_corrected"]["within_2_fold"] == 1.0
    assert res["non_bases"]["binding_corrected"]["gmfe"] < 1.5

    conf_bc = calibrate_f2_conformal("chembl", "binding_corrected")
    conf_un = calibrate_f2_conformal("chembl", "uncorrected")
    assert conf_bc["n_calibration"] == 22
    for level_key, target_rate in (("0.80", 0.78), ("0.95", 0.91)):
        b = conf_bc["bands"][level_key]
        assert b["bounded"] is True
        assert b["fold_factor"] is not None and b["fold_factor"] > 1.0
        assert b["lodo_coverage"]["n_unbounded"] == 0
        assert b["lodo_coverage"]["rate"] >= target_rate
    # Binding correction narrows both 80% and 95% conformal bands vs uncorrected.
    assert conf_bc["bands"]["0.80"]["fold_factor"] < conf_un["bands"]["0.80"]["fold_factor"]
    assert conf_bc["bands"]["0.95"]["fold_factor"] < conf_un["bands"]["0.95"]["fold_factor"]


def test_tier_b_all_sources_keeps_ugt_acids_transparently():
    """Tier B (n=26) retains the UGT-dominant DruMAP acids (entacapone, tolcapone)
    and the Palacharla net-new train drugs (aripiprazole, doxepin) without dropping."""
    res = score_f2_train_expansion("all")
    assert res["overall"]["n"] == 26
    drugs = {d["drug"] for d in res["drugs"]}
    assert {"aripiprazole", "doxepin", "entacapone", "tolcapone"}.issubset(drugs)
    conf = calibrate_f2_conformal("all", "binding_corrected")
    assert conf["bands"]["0.95"]["bounded"] is True
    assert conf["bands"]["0.95"]["lodo_coverage"]["n_unbounded"] == 0


def test_f2_train_report_matches_committed_file():
    """Programmatic results invariant: committed markdown matches code output."""
    committed = (ROOT / "results/F2-train-expansion-results.md").read_text()
    assert committed == render_f2_train_report()


def test_literature_clint_arm_and_verified_correction_metadata():
    """P29.7 Palacharla arm scores n=12 train drugs and carries verified
    Correction PMID 39894900 metadata (affiliation-only, no table changes)."""
    assert "39894900" in ARM_CITATION
    lit_json = json.loads(
        (ROOT / "src/neurocascade/benchmark/literature/hlm_clint_cns.json").read_text()
    )
    corr = lit_json["correction_verified"]
    assert corr["pmid"] == "39894900"
    assert corr["doi"] == "10.1007/s13318-025-00935-6"
    assert corr["table_values_changed"] is False

    m = score_train_literature()["cl"]
    assert m.n == 12
    assert m.geometric_mean_fold_error == pytest.approx(2.088, abs=0.005)
    status = literature_arm_status()
    assert len(status["splits"]["train"]["covered"]) == 24
    assert len(status["splits"]["heldout"]["covered"]) == 16
