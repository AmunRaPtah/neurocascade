"""Tests for the KP -> human-chain bridge (P-KP.2).

These pin the two disciplines the bridge carries: the flux gap is reported as a
named missing layer (never swallowed), and a licensed crossing enters the chain
at the SCENARIO's weakest provenance, never the licensing link's. Inputs are
illustrative, caller-supplied values on purpose: the tests check the STRUCTURE
of the refusal and the provenance book-keeping, not any particular biology.
"""

import pytest

from neurocascade import kynurenine as kp
from neurocascade.human import metabolic_flux as mf
from neurocascade.human.dose_to_occupancy import ChainLayer, PROVENANCE_LEVELS


def _conc(value, provenance="measured", source="design-doc table"):
    return kp.MetaboliteConcentration(
        value=value, unit="nM", species="human", provenance=provenance, source=source
    )


def _flux(value, provenance="measured", source="design-doc table"):
    return kp.EnzymeActivity(
        value=value, unit="fraction", species="human", provenance=provenance,
        source="" if provenance == "illustrative" else source,
    )


def _scenario(shift_provenance="illustrative", kmo_provenance="measured"):
    return kp.KMOBranchPoint().run(
        kmo_activity=_flux(0.3, provenance=kmo_provenance),
        baseline_kyna=_conc(30.0),
        baseline_quin=_conc(100.0),
        shift_provenance=shift_provenance,
    )


def _measured_human_link():
    return kp.CausalLink("KYNA", "NMDA-glycine-antagonism", "measured", "human",
                         citation="a human target-engagement study")


# --- 1. the gap is reported as a named missing layer -----------------------
def test_refusal_names_the_flux_gap_layer_when_unlicensed():
    scenario = _scenario()
    refusal = mf.metabolic_refusal(scenario, "KYNA", "NMDA-glycine-antagonism")
    assert refusal is not None
    layer, reason = refusal
    assert layer == mf.FLUX_GAP_LAYER
    assert "not licensed" in reason and "stops at" in reason


def test_refusal_is_none_when_licensed():
    scenario = _scenario()
    link = _measured_human_link()
    assert mf.metabolic_refusal(scenario, "KYNA", "NMDA-glycine-antagonism",
                                links=(link,)) is None


def test_inferred_or_nonhuman_link_is_still_refused():
    scenario = _scenario()
    inferred = kp.CausalLink("KYNA", "NMDA-glycine-antagonism", "inferred", "human",
                             citation="a review")
    rodent = kp.CausalLink("KYNA", "NMDA-glycine-antagonism", "measured", "rat",
                           citation="a rat study")
    assert mf.metabolic_refusal(scenario, "KYNA", "NMDA-glycine-antagonism",
                                links=(inferred, rodent)) is not None


# --- 2. a licensed crossing emits a ChainLayer ------------------------------
def test_licensed_crossing_emits_a_chain_layer_and_range():
    scenario = _scenario()
    link = _measured_human_link()
    layer, (low, high, unit) = mf.metabolic_flux_layer(
        scenario, "KYNA", "NMDA-glycine-antagonism", links=(link,))
    assert isinstance(layer, ChainLayer)
    assert layer.name == mf.FLUX_GAP_LAYER
    assert layer.provenance in PROVENANCE_LEVELS
    assert layer.citation == link.citation
    assert unit == "nM" and low <= high


def test_unlicensed_crossing_raises_not_returns():
    scenario = _scenario()
    with pytest.raises(kp.FluxGapError):
        mf.metabolic_flux_layer(scenario, "KYNA", "NMDA-glycine-antagonism")


# --- 3. provenance is the scenario's weakest step, not the link's ----------
def test_measured_link_on_illustrative_scenario_yields_illustrative_layer():
    # Every step measured EXCEPT the re-routing fraction, which is illustrative.
    scenario = _scenario(shift_provenance="illustrative", kmo_provenance="measured")
    assert scenario.provenance == "illustrative"
    link = _measured_human_link()  # the crossing itself is measured + human
    layer, _ = mf.metabolic_flux_layer(scenario, "KYNA", "NMDA-glycine-antagonism",
                                       links=(link,))
    # The link is measured, but the handed-off range rests on an illustrative
    # re-routing assumption, so the layer must read illustrative, not measured.
    assert layer.provenance == "illustrative"


def test_fully_measured_scenario_maps_to_measured_layer():
    scenario = _scenario(shift_provenance="measured", kmo_provenance="measured")
    assert scenario.provenance == "measured"
    link = _measured_human_link()
    layer, _ = mf.metabolic_flux_layer(scenario, "KYNA", "NMDA-glycine-antagonism",
                                       links=(link,))
    assert layer.provenance == "measured"


def test_inferred_scenario_maps_to_structural_layer():
    # A scenario whose weakest step is inferred (no illustrative step).
    scenario = kp.KMOBranchPoint().run(
        kmo_activity=_flux(0.3, provenance="measured"),
        baseline_kyna=_conc(30.0),
        baseline_quin=_conc(100.0),
        shift_provenance="inferred",
    )
    assert scenario.provenance == "inferred"
    link = _measured_human_link()
    layer, _ = mf.metabolic_flux_layer(scenario, "KYNA", "NMDA-glycine-antagonism",
                                       links=(link,))
    assert layer.provenance == "structural"


# --- 4. type discipline -----------------------------------------------------
def test_bridge_rejects_a_non_scenario():
    with pytest.raises(TypeError, match="kynurenine.Scenario"):
        mf.metabolic_refusal(object(), "KYNA", "NMDA-glycine-antagonism")
