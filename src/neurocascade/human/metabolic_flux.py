"""Bridge from the KP metabolic-flux layer to the human prediction chain (P-KP.2).

This is the ONE place the metabolic-flux layer
(:mod:`neurocascade.kynurenine`) is allowed to touch the human occupancy chain,
and it is written to carry both halves of Xinjian Zhu's 2026-12-10 red line:

    "the model should report the uncertainty or stop at the metabolite level
     rather than imply a behavioural consequence ... [it would be] a distraction
     ... if the tool presented such conditional outputs as established human
     predictions or advanced to behaviour without validated intermediate links."

Two deliberate design choices follow from that line.

**The flux gap is reported as a named missing layer, not swallowed.**
:func:`metabolic_refusal` returns the gap in the same ``(layer, reason)`` shape
:func:`~neurocascade.human.prediction_interface.refusal_layers` uses, so "the
human-relevant causal link does not exist" is listed beside a missing PK set or
EC50 rather than raised deep in a computation. A caller folding a KP scenario
into a prediction names the flux gap up front, exactly as every other missing
layer is named up front.

**A handed-off range is recorded at the SCENARIO's weakest provenance, never
the link's.** The species/flux gate (:meth:`Scenario.receptor_handoff`) only
opens for a measured, human-relevant :class:`~neurocascade.kynurenine.CausalLink`.
But a crossing being *licensed* does not make the handed-off concentration
*measured*: the re-routing fraction that produced that concentration may still
be illustrative. So :func:`metabolic_flux_layer` stamps the emitted
:class:`~neurocascade.human.dose_to_occupancy.ChainLayer` with
``scenario.provenance`` (the weakest step), mapped into the chain's provenance
vocabulary. A measured receptor link sitting on an illustrative re-routing
assumption yields an ``illustrative`` chain layer, which is the honest label.

Note on scope: this bridge does **not** graft the metabolic layer into
``engine.Simulation.rhs``. The ODE engine integrates a state vector and would
need point-estimate re-routing rate constants -- the very quantities the layer
refuses to invent, reporting them as a conditional range instead. Putting the
layer into the ODE would make it "a configuration of the occupancy engine",
which is exactly what the review said it must not be. The integration that
respects the design is this one: emit a provenance-tagged chain layer and a
named refusal, so a KP scenario can enter the human chain only as far as its
evidence licenses and no further.
"""
from __future__ import annotations

from ..kynurenine import FluxGapError, Scenario
from .dose_to_occupancy import ChainLayer

#: The layer name a KP crossing enters the human chain under, and the name its
#: refusal is reported with. Distinct from the occupancy chain's own layers
#: (``pk``, ``occupancy``, ``exposure`` ...) because it is upstream of them.
FLUX_GAP_LAYER = "metabolic-flux"

#: KP link provenance (``measured`` / ``inferred`` / ``illustrative``) mapped
#: into the chain's richer ``PROVENANCE_LEVELS``. The two end words coincide. An
#: ``inferred`` causal step -- reasoned from mechanism but not directly measured
#: in humans -- is the chain's ``structural``: a defensible structural
#: assumption, not a measured number and not a bare illustration. Nothing maps
#: to ``measured`` unless the scenario's every step was measured.
_PROVENANCE_MAP = {
    "measured": "measured",
    "inferred": "structural",
    "illustrative": "illustrative",
}


def metabolic_refusal(scenario, source_metabolite, effect, *, links=None):
    """Report the flux gap as a missing layer, or ``None`` if it is licensed.

    Returns ``(FLUX_GAP_LAYER, reason)`` -- the shape
    :func:`~neurocascade.human.prediction_interface.refusal_layers` returns --
    when no measured, human-relevant causal link licenses the
    ``source_metabolite -> effect`` crossing, so a caller can fold the metabolic
    layer into the same "name every missing layer before computing anything"
    discipline. Returns ``None`` when the crossing is licensed. It never raises
    for an unlicensed gap: an unlicensed gap is a reportable fact, not an error,
    exactly like a drug that has no EC50 on record.
    """
    _require_scenario(scenario)
    if scenario.licensing_link(source_metabolite, effect, links=links) is None:
        reason = (
            "flux gap %r -> %r is not licensed: a KP metabolite enters the "
            "receptor layer only with a measured, human-relevant causal link "
            "for this exact crossing. None supplied, so the scenario stops at "
            "%s." % (source_metabolite, effect, scenario.stops_at)
        )
        return (FLUX_GAP_LAYER, reason)
    return None


def metabolic_flux_layer(scenario, source_metabolite, effect, *, links=None):
    """A licensed KP crossing, as ``(ChainLayer, (low, high, unit))``.

    The :class:`~neurocascade.human.dose_to_occupancy.ChainLayer` records the
    crossing at ``scenario.provenance`` (the weakest step in the scenario),
    mapped by :data:`_PROVENANCE_MAP`, and cites the licensing link. The second
    element is the conditional metabolite-concentration range the receptor layer
    would consume.

    Raises :class:`~neurocascade.kynurenine.FluxGapError` if the crossing is not
    licensed. The gate is **not** bypassed here: this function calls straight
    through :meth:`Scenario.receptor_handoff`, so the only way to obtain a chain
    layer is to present the same measured, human-relevant link that opens the
    gap. Callers that want a refusal reported rather than raised use
    :func:`metabolic_refusal` first.
    """
    _require_scenario(scenario)
    low, high, unit = scenario.receptor_handoff(source_metabolite, effect, links=links)
    link = scenario.licensing_link(source_metabolite, effect, links=links)
    provenance = _PROVENANCE_MAP[scenario.provenance]
    detail = (
        "%s -> %s licensed by a measured, human-relevant causal link; "
        "handed-off %s range [%.4g, %.4g] %s carries the scenario's weakest "
        "provenance (%s), not the link's, because the re-routing that produced "
        "it may be weaker than the link."
        % (
            source_metabolite,
            effect,
            source_metabolite,
            low,
            high,
            unit,
            scenario.provenance,
        )
    )
    layer = ChainLayer(
        name=FLUX_GAP_LAYER,
        status="licensed crossing; conditional range, not a prediction",
        detail=detail,
        citation=link.citation,
        provenance=provenance,
    )
    return layer, (low, high, unit)


def _require_scenario(scenario):
    if not isinstance(scenario, Scenario):
        raise TypeError(
            "expected a kynurenine.Scenario from the metabolic-flux layer; got %r"
            % type(scenario).__name__
        )
