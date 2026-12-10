"""Tests for the KMO metabolic-flux layer (P-KP.1).

These pin the two separations the layer exists to enforce, per Xinjian Zhu's
2026-12-10 review: flux is not concentration, and a metabolite concentration
may not cross to the receptor layer without a cited, human-relevant causal link.
The grounded KMO/KYNA/QUIN numbers live in the design doc; these tests use
illustrative, caller-supplied inputs on purpose, because they test the
STRUCTURE of the refusals, not any particular biology.
"""

import pytest

from neurocascade import kynurenine as kp
from neurocascade.translation import UnsourcedParameterError


def _human_conc(value, provenance="measured", source="design-doc table"):
    return kp.MetaboliteConcentration(
        value=value, unit="nM", species="human", provenance=provenance, source=source
    )


def _human_flux(value, provenance="illustrative"):
    return kp.EnzymeActivity(
        value=value, unit="fraction", species="human", provenance=provenance,
        source="" if provenance == "illustrative" else "design-doc table",
    )


# --- 1. flux is not concentration ------------------------------------------
def test_flux_and_concentration_are_distinct_types():
    flux = _human_flux(0.3)
    conc = _human_conc(30.0)
    assert isinstance(flux, kp.EnzymeActivity)
    assert isinstance(conc, kp.MetaboliteConcentration)
    assert not isinstance(flux, kp.MetaboliteConcentration)
    assert not isinstance(conc, kp.EnzymeActivity)


def test_cross_type_combination_is_refused():
    flux = _human_flux(0.3)
    conc = _human_conc(30.0)
    with pytest.raises(TypeError, match="concentration-is-not-flux"):
        kp._forbid_cross_type(flux, conc)


def test_run_rejects_a_concentration_where_a_flux_is_required():
    branch = kp.KMOBranchPoint()
    with pytest.raises(TypeError, match="must be an EnzymeActivity"):
        branch.run(
            kmo_activity=_human_conc(0.3),  # wrong type on purpose
            baseline_kyna=_human_conc(30.0),
            baseline_quin=_human_conc(100.0),
        )


# --- 2. the species gate still governs every value -------------------------
def test_non_human_value_without_translation_is_refused():
    with pytest.raises(UnsourcedParameterError):
        kp.MetaboliteConcentration(
            value=100.0, unit="nM", species="rat", provenance="measured",
            source="some rodent study",
        ).gated()


def test_human_value_passes_the_gate():
    assert _human_conc(30.0).gated() is None


# --- 3. the scenario stops at the metabolite level by default --------------
def test_scenario_stops_at_metabolite_level_without_a_link():
    branch = kp.KMOBranchPoint()
    scenario = branch.run(
        kmo_activity=_human_flux(0.3),
        baseline_kyna=_human_conc(30.0),
        baseline_quin=_human_conc(100.0),
    )
    assert "metabolite concentration" in scenario.stops_at
    with pytest.raises(kp.FluxGapError, match="flux gap"):
        scenario.receptor_handoff("KYNA", "NMDA-glycine-antagonism")


def test_an_inferred_or_nonhuman_link_does_not_open_the_gate():
    branch = kp.KMOBranchPoint()
    scenario = branch.run(
        kmo_activity=_human_flux(0.3),
        baseline_kyna=_human_conc(30.0),
        baseline_quin=_human_conc(100.0),
    )
    inferred = kp.CausalLink("KYNA", "NMDA-glycine-antagonism", "inferred", "human",
                             citation="some review")
    rodent = kp.CausalLink("KYNA", "NMDA-glycine-antagonism", "measured", "rat",
                           citation="some rat study")
    with pytest.raises(kp.FluxGapError):
        scenario.receptor_handoff("KYNA", "NMDA-glycine-antagonism",
                                  links=(inferred, rodent))


def test_a_measured_human_link_opens_the_gate_for_that_crossing_only():
    branch = kp.KMOBranchPoint()
    scenario = branch.run(
        kmo_activity=_human_flux(0.3),
        baseline_kyna=_human_conc(30.0),
        baseline_quin=_human_conc(100.0),
    )
    link = kp.CausalLink("KYNA", "NMDA-glycine-antagonism", "measured", "human",
                         citation="a human target-engagement study")
    low, high, unit = scenario.receptor_handoff("KYNA", "NMDA-glycine-antagonism",
                                                links=(link,))
    assert unit == "nM" and low <= high
    # the same link does not license a DIFFERENT crossing
    with pytest.raises(kp.FluxGapError):
        scenario.receptor_handoff("QUIN", "NMDA-agonism", links=(link,))


# --- 4. conditional ranges and provenance book-keeping ---------------------
def test_kmo_inhibition_lowers_quin_ceiling_and_raises_kyna_floor():
    branch = kp.KMOBranchPoint()
    scenario = branch.run(
        kmo_activity=_human_flux(0.3),  # 70% inhibition
        baseline_kyna=_human_conc(30.0),
        baseline_quin=_human_conc(100.0),
    )
    q_low, q_high, _ = scenario.metabolite_range("QUIN")
    k_low, k_high, _ = scenario.metabolite_range("KYNA")
    # QUIN can only fall or hold; its range sits at or below baseline.
    assert q_low == pytest.approx(30.0) and q_high == pytest.approx(100.0)
    # KYNA can only rise or hold; floor is baseline.
    assert k_low == pytest.approx(30.0) and k_high == pytest.approx(30.0 + 0.7 * 100.0)


def test_scenario_provenance_is_the_weakest_step():
    branch = kp.KMOBranchPoint()
    scenario = branch.run(
        kmo_activity=_human_flux(0.3, provenance="measured"),
        baseline_kyna=_human_conc(30.0),
        baseline_quin=_human_conc(100.0),
        shift_provenance="illustrative",  # the re-routing fraction is assumed
    )
    assert scenario.provenance == "illustrative"


def test_retained_flux_fraction_must_be_a_fraction():
    branch = kp.KMOBranchPoint()
    with pytest.raises(ValueError, match="retained KMO flux fraction"):
        branch.run(
            kmo_activity=_human_flux(1.5),
            baseline_kyna=_human_conc(30.0),
            baseline_quin=_human_conc(100.0),
        )
