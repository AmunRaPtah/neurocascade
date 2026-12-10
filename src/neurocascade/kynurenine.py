"""Kynurenine-pathway metabolic-flux layer -- the KMO branch point (P-KP.1).

This module exists because of a specific piece of external review. Xinjian Zhu
(Dept. Pharmacology, Southeast University), reviewing neurocascade on
2026-12-10, drew a line this code is built to respect:

    "A receptor- and circuit-occupancy engine is not, by itself, the right
    substrate for translating KP interventions. A KP intervention first changes
    enzyme activity and metabolic flux; changes in metabolite concentrations
    then influence neural targets. A concentration change alone does not
    establish a change in flux, nor does it establish the downstream functional
    effect. [Build it] as conditional uncertainty propagation, rather than a
    human behavioural prediction ... the model should report the uncertainty or
    stop at the metabolite level rather than imply a behavioural consequence."

So this layer is NOT a configuration of the occupancy engine. It is a distinct
metabolic layer, and it enforces two separations the rest of the tool did not
previously need:

1.  Enzyme activity / flux and metabolite concentration are DIFFERENT TYPES
    (:class:`EnzymeActivity`, :class:`MetaboliteConcentration`). They do not
    add, compare, or substitute for one another. ``concentration-is-not-flux``
    is a type error here, not a footnote.

2.  Moving from a metabolite concentration to a downstream functional effect --
    or handing a metabolite to the receptor layer -- is a FLUX-GAP crossing. It
    is refused (:class:`FluxGapError`) unless a caller supplies a cited,
    human-relevant :class:`CausalLink`. With no such link the scenario stops at
    the metabolite level and reports its range; it never implies a behavioural
    consequence.

The headline output is therefore a :class:`Scenario`: a conditional range with
every link labelled ``measured`` / ``inferred`` / ``illustrative``, not an
occupancy number and not a :class:`~neurocascade.human.prediction_interface.Prediction`.

The KMO branch point modelled here is the one place in the pathway where the
KYNA/QUIN balance is literally a flux split rather than a single concentration
moving::

                         KMO                          (3-HK ... )
    L-kynurenine  --------------->  3-hydroxykynurenine  ----->  quinolinic acid (QUIN)
          |                                                         [NMDA agonist]
          |  KAT (I-IV)
          '-------------------->  kynurenic acid (KYNA)
                                     [NMDA glycine-site + alpha7-nAChR antagonist]

Inhibiting KMO shifts flux from the 3-HK/QUIN (neurotoxic) arm toward the KYNA
(neuroprotective) arm. The grounded kinetic/pharmacology constants and their
citations live in ``docs/kp-1-kmo-metabolic-layer.md`` and are supplied to this
module as explicit, provenance-tagged inputs rather than hard-coded, so an
illustrative run can never masquerade as a measured one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .translation import UnsourcedParameterError
from . import species_gate


# ---------------------------------------------------------------------------
# Provenance of a single link, in Zhu's three words.
# ---------------------------------------------------------------------------
#: What any one step of the propagation rests on. These are deliberately the
#: three words the review used -- "which links are measured, which are inferred,
#: and which remain illustrative" -- and are distinct from the richer
#: ``dose_to_occupancy.PROVENANCE_LEVELS``, because a metabolic link is a claim
#: about a *causal step* (does raising KYNA change NMDA signalling in humans?),
#: not about where a single number came from.
LINK_PROVENANCE = ("measured", "inferred", "illustrative")


def _check_link_provenance(provenance, where):
    if provenance not in LINK_PROVENANCE:
        raise ValueError(
            "%s: provenance %r is not one of %s"
            % (where, provenance, ", ".join(LINK_PROVENANCE))
        )


# ---------------------------------------------------------------------------
# The flux gap
# ---------------------------------------------------------------------------
class FluxGapError(UnsourcedParameterError):
    """Raised when the layer is asked to cross the flux gap without a license.

    Two crossings raise it:

    * promoting a metabolite CONCENTRATION to a downstream FUNCTIONAL EFFECT, or
    * handing a metabolite to the RECEPTOR LAYER,

    when no cited, human-relevant :class:`CausalLink` authorises that specific
    crossing. It subclasses the species gate's
    :class:`~neurocascade.translation.UnsourcedParameterError` for the same
    reason the species gate's refusals do: "this step does not exist for this
    use" is caught by one clause whether the missing thing is a human parameter
    or a human causal link.
    """


# ---------------------------------------------------------------------------
# Two distinct quantities that must never be confused
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _Quantity:
    """A provenance-tagged scalar. Base for the two metabolic quantities.

    Carries ``species`` so every value routes through the species gate exactly
    like a PK or binding parameter: a non-human number is refused at the human
    boundary unless it carries a translation tag.
    """

    value: float
    unit: str
    species: str | None
    provenance: str
    source: str = ""
    translation: object = None  # species_gate.TranslationTag, optional

    def __post_init__(self):
        _check_link_provenance(self.provenance, type(self).__name__)
        if not (self.value == self.value):  # NaN guard
            raise ValueError("%s.value must be a real number" % type(self).__name__)
        if self.provenance != "illustrative" and not self.source:
            raise ValueError(
                "%s: a %r value must cite a source" % (type(self).__name__, self.provenance)
            )

    def gated(self, *, allow_anchors=False):
        """Return any :class:`~neurocascade.translation.TranslatedInput` the
        species gate admits for this value, or ``None`` for a human / no-claim
        value. A non-human value with no translation tag raises here, so a
        rodent constant cannot silently enter a human scenario."""
        return species_gate.gate(
            self.species,
            layer="metabolic layer",
            label="%s %g %s" % (type(self).__name__, self.value, self.unit),
            source=self.source,
            allow_anchors=allow_anchors,
            translation=self.translation,
        )


class EnzymeActivity(_Quantity):
    """An enzyme activity / metabolic FLUX (e.g. a KMO turnover or a fractional
    change in flux). NOT a concentration. Deliberately shares no arithmetic with
    :class:`MetaboliteConcentration`."""


class MetaboliteConcentration(_Quantity):
    """A metabolite CONCENTRATION (e.g. CSF KYNA in nM). NOT a flux. A
    concentration change does not, on its own, establish a flux change; the two
    types do not interoperate, so that confusion cannot be written."""


def _forbid_cross_type(a, b):
    """The load-bearing refusal: flux and concentration do not combine."""
    types = {type(a).__name__, type(b).__name__}
    if types == {"EnzymeActivity", "MetaboliteConcentration"}:
        raise TypeError(
            "concentration-is-not-flux: EnzymeActivity and "
            "MetaboliteConcentration are different quantities and cannot be "
            "combined or compared. Relate them only through an explicit, "
            "provenance-tagged step on the KMO branch point."
        )


# ---------------------------------------------------------------------------
# A cited causal link -- the only thing that licenses a flux-gap crossing
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CausalLink:
    """A cited claim that a change in ``source_metabolite`` causes a change in
    ``effect`` in a given species.

    Only a link whose provenance is ``measured`` AND whose ``species`` is human
    (``human_relevant`` true) may license a flux-gap crossing. An ``inferred``
    or ``illustrative`` link, or a non-human one, can be attached for the record
    and shown in the scenario, but :meth:`licenses` is false for it, so the
    scenario still stops at the metabolite level.
    """

    source_metabolite: str
    effect: str
    provenance: str
    species: str | None
    citation: str = ""

    def __post_init__(self):
        _check_link_provenance(self.provenance, "CausalLink")
        if self.provenance != "illustrative" and not self.citation:
            raise ValueError("CausalLink %r->%r: a non-illustrative link must cite a source"
                             % (self.source_metabolite, self.effect))

    @property
    def human_relevant(self):
        return species_gate.normalize_species(self.species) == species_gate.HUMAN

    def licenses(self, source_metabolite, effect):
        """True iff this link is a measured, human-relevant link for exactly
        this crossing. Anything short of that does not open the gate."""
        return (
            self.provenance == "measured"
            and self.human_relevant
            and self.source_metabolite == source_metabolite
            and self.effect == effect
        )


# ---------------------------------------------------------------------------
# One propagated step, and the scenario it builds
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PropagationStep:
    """One labelled link in the conditional propagation: what went in, what came
    out, under which assumption, and on what evidence."""

    name: str
    provenance: str
    detail: str
    low: float
    high: float
    unit: str

    def __post_init__(self):
        _check_link_provenance(self.provenance, "PropagationStep %r" % self.name)
        if self.low > self.high:
            raise ValueError("PropagationStep %r: low %g > high %g" % (self.name, self.low, self.high))


@dataclass(frozen=True)
class Scenario:
    """The output of a metabolic-flux run: a conditional range, every step
    labelled, and an explicit statement of where it stops.

    This is not a prediction. :attr:`provenance` is the weakest link in the
    chain, mirroring ``OccupancyPrediction.provenance``: one illustrative step
    makes the whole scenario illustrative. :meth:`receptor_handoff` is the only
    door to the receptor layer and it is shut unless a measured, human-relevant
    :class:`CausalLink` is presented for the exact crossing asked for.
    """

    enzyme: str
    perturbation: str
    steps: tuple
    stops_at: str
    links: tuple = ()

    @property
    def provenance(self):
        if any(s.provenance == "illustrative" for s in self.steps):
            return "illustrative"
        if any(s.provenance == "inferred" for s in self.steps):
            return "inferred"
        return "measured"

    def metabolite_range(self, name):
        """The conditional ``(low, high, unit)`` for a named metabolite step."""
        for step in self.steps:
            if step.name == name:
                return (step.low, step.high, step.unit)
        raise KeyError("no step named %r in this scenario" % name)

    def licensing_link(self, source_metabolite, effect, *, links=None):
        """The one supplied :class:`CausalLink` that licenses the
        ``source_metabolite -> effect`` crossing (measured and human-relevant),
        or ``None`` if the gap is not licensed. The single place the gate
        decision is made, so :meth:`receptor_handoff` and the human-chain
        bridge cannot drift apart on what opens it."""
        candidate_links = tuple(links) if links is not None else self.links
        for link in candidate_links:
            if link.licenses(source_metabolite, effect):
                return link
        return None

    def receptor_handoff(self, source_metabolite, effect, *, links=None):
        """Attempt to cross the flux gap to the receptor layer.

        Returns the ``(low, high, unit)`` concentration range for
        ``source_metabolite`` ONLY if some supplied :class:`CausalLink`
        licenses the ``source_metabolite -> effect`` crossing (measured and
        human-relevant). Otherwise raises :class:`FluxGapError` naming the gap,
        so the caller cannot accidentally read a behavioural consequence off a
        metabolite concentration.
        """
        if self.licensing_link(source_metabolite, effect, links=links) is None:
            raise FluxGapError(
                "flux gap: %r -> %r is not licensed. A metabolite concentration "
                "may be handed to the receptor layer only with a measured, "
                "human-relevant CausalLink for this exact crossing; none was "
                "supplied, so the scenario stops at the metabolite level (%s). "
                "Report the metabolite range as a conditional scenario, not a "
                "behavioural consequence." % (source_metabolite, effect, self.stops_at)
            )
        return self.metabolite_range(source_metabolite)


# ---------------------------------------------------------------------------
# The KMO branch point
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class KMOBranchPoint:
    """The flux split at L-kynurenine: KMO (-> 3-HK -> QUIN) vs KAT (-> KYNA).

    A run takes a KMO-activity perturbation (as an :class:`EnzymeActivity`
    fold-change, e.g. 0.3 for 70% inhibition) and explicit, provenance-tagged
    assumptions, and propagates a CONDITIONAL RANGE onto the two arms. It makes
    no claim that the modelled fold-shift occurs in any particular human tissue;
    that is exactly the gap the scenario reports. Baseline metabolite
    concentrations are supplied by the caller (grounded, cited values live in
    the design doc), never hard-coded, so the module cannot invent biology.
    """

    enzyme: str = "KMO"

    def run(
        self,
        *,
        kmo_activity: "EnzymeActivity",
        baseline_kyna: "MetaboliteConcentration",
        baseline_quin: "MetaboliteConcentration",
        shift_provenance: str = "illustrative",
        shift_detail: str = "assumed fractional flux re-routing; not measured in target tissue",
        links=(),
    ):
        """Propagate a KMO-activity change onto KYNA and QUIN as a conditional
        range. ``kmo_activity.value`` is the retained fraction of KMO flux
        (1.0 = unperturbed, 0.0 = full inhibition). The re-routing of the
        spared flux toward KYNA is an assumption whose provenance the caller
        states; it defaults to ``illustrative`` so an un-sourced run is labelled
        as such and cannot pose as measured.
        """
        if not isinstance(kmo_activity, EnzymeActivity):
            raise TypeError("kmo_activity must be an EnzymeActivity (a flux), not %r"
                            % type(kmo_activity).__name__)
        for c in (baseline_kyna, baseline_quin):
            if not isinstance(c, MetaboliteConcentration):
                raise TypeError("baseline metabolites must be MetaboliteConcentration, got %r"
                                % type(c).__name__)
        _check_link_provenance(shift_provenance, "KMOBranchPoint.run shift")

        # Route every supplied value through the species gate first.
        kmo_activity.gated()
        baseline_kyna.gated()
        baseline_quin.gated()

        retained = float(kmo_activity.value)
        if not (0.0 <= retained <= 1.0):
            raise ValueError("kmo_activity.value (retained KMO flux fraction) must be in [0, 1]")
        inhibited = 1.0 - retained

        # QUIN arm: inhibiting KMO can only lower or hold flux toward QUIN, so
        # the conditional range runs from "full pass-through of the spared flux
        # to KYNA (QUIN down by the inhibited fraction)" to "no change". These
        # are bounds on a re-routing whose true fraction is unknown -- that
        # unknown IS the scenario's uncertainty, not a hidden point estimate.
        quin_low = baseline_quin.value * retained
        quin_high = baseline_quin.value
        # KYNA arm: spared flux may raise KYNA from no change up to a one-to-one
        # molar gain of the flux diverted from the QUIN arm. Expressed relative
        # to QUIN's baseline because that is the flux being re-routed.
        kyna_low = baseline_kyna.value
        kyna_high = baseline_kyna.value + inhibited * baseline_quin.value

        steps = (
            PropagationStep(
                name="KMO-flux",
                provenance=kmo_activity.provenance,
                detail="retained KMO flux fraction %.3f (%.0f%% inhibition)"
                % (retained, 100.0 * inhibited),
                low=retained, high=retained, unit="fraction",
            ),
            PropagationStep(
                name="QUIN",
                provenance=_weakest(kmo_activity.provenance, baseline_quin.provenance, shift_provenance),
                detail="QUIN arm under KMO inhibition; %s" % shift_detail,
                low=quin_low, high=quin_high, unit=baseline_quin.unit,
            ),
            PropagationStep(
                name="KYNA",
                provenance=_weakest(kmo_activity.provenance, baseline_kyna.provenance,
                                    baseline_quin.provenance, shift_provenance),
                detail="KYNA arm gains re-routed flux; %s" % shift_detail,
                low=kyna_low, high=kyna_high, unit=baseline_kyna.unit,
            ),
        )
        return Scenario(
            enzyme=self.enzyme,
            perturbation="retained KMO flux = %.3f" % retained,
            steps=steps,
            stops_at="metabolite concentration (KYNA, QUIN); no functional or "
                     "behavioural consequence asserted",
            links=tuple(links),
        )


def _weakest(*provenances):
    for level in LINK_PROVENANCE[::-1]:  # illustrative, inferred, measured
        if level in provenances:
            return level
    return "measured"
