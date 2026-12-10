# P-KP.1 - KMO metabolic-flux layer

## Why this layer exists

neurocascade models 23 receptors and transporters as a coupled-ODE engine:
PK → unbound-brain partition → receptor occupancy → circuit → network →
behaviour. It had **no** representation of enzyme flux, of the KYNA/QUIN
balance, of compartmentation, or of metabolite pools.

On 2026-12-10, Xinjian Zhu (Dept. Pharmacology, Medical School of Southeast
University), reviewing the tool against a kynurenine-pathway (KP) use case, drew
the design line this layer is built to respect:

> A receptor- and circuit-occupancy engine is not, by itself, the right
> substrate for translating KP interventions. A KP intervention first changes
> enzyme activity and metabolic flux; changes in metabolite concentrations then
> influence neural targets. A concentration change alone does not establish a
> change in flux, nor does it establish the downstream functional effect. ...
> Build it as conditional uncertainty propagation, rather than a human
> behavioural prediction ... the model should report the uncertainty or stop at
> the metabolite level rather than imply a behavioural consequence.

So this is **not a configuration of the occupancy engine**. It is a distinct
metabolic layer, scoped to **one enzyme** (KMO) at **one branch point**, and it
enforces two separations the rest of the tool did not previously need.

## The two separations

1. **Flux is not concentration.** `EnzymeActivity` and
 `MetaboliteConcentration` (`src/neurocascade/kynurenine.py`) are distinct
 types that refuse to add, compare, or substitute for one another.
 "concentration-is-not-flux" is a `TypeError`, enforced by `_forbid_cross_type`
 and by `KMOBranchPoint.run` rejecting a concentration where a flux is required.

2. **The flux gap.** Moving from a metabolite concentration to a downstream
 functional effect - or handing a metabolite to the receptor layer - is a gap
 crossing. `Scenario.receptor_handoff` raises `FluxGapError` (a subclass of
 the species gate's `UnsourcedParameterError`) unless the caller supplies a
 `CausalLink` that is **both `measured` and human-relevant** for that *exact*
 crossing. An `inferred` link, or a rodent one, does not open the gate: the
 scenario stops at the metabolite level and says so.

The headline output is a `Scenario` - a conditional range with every step
labelled `measured` / `inferred` / `illustrative` (Zhu's three words) - **not**
an occupancy number and not a `Prediction`. Scenario provenance is the weakest
step, mirroring `OccupancyPrediction.provenance`.

## The branch point

```
 KMO (3-HK → ... )
L-kynurenine ───────────────▶ 3-hydroxykynurenine ─────▶ quinolinic acid (QUIN)
 │ [weak NMDA agonist]
 │ KAT I-IV
 └──────────────────────▶ kynurenic acid (KYNA)
 [NMDA glycine-site antagonist; α7-nAChR antagonist (contested)]
```

Inhibiting KMO re-routes flux from the 3-HK/QUIN (neurotoxic) arm toward the
KYNA (neuroprotective) arm. This is the one place in the pathway where the
KYNA/QUIN balance is literally a *flux split*, which is why it is the first
module. `KMOBranchPoint.run` takes a KMO-activity perturbation (retained flux
fraction, 1.0 = unperturbed) plus caller-supplied, cited baseline metabolite
levels, and returns conditional ranges: under KMO inhibition QUIN can only fall
or hold, KYNA can only rise or hold. The *fraction* of spared flux that reaches
KYNA is unknown - that unknown is the scenario's uncertainty, reported as a
range, not hidden in a point estimate. Its provenance defaults to
`illustrative` so an un-sourced re-routing assumption cannot pose as measured.

## Grounded parameters and citations

All citations below were retrieved from the Europe PMC REST API
(`resultType=core`) on 2026-12-10. Topology and the periphery≠CNS guardrail are
well-supported; several endpoint-pharmacology numbers rest on rodent/recombinant
assays, and two numeric gaps are explicitly **unverified** pending full-text
pulls. Nothing marked unverified is wired into the code as a cited fact.

### Topology / enzymes (verified)
| Fact | Species | Citation |
|---|---|---|
| Kynurenine is the pivot: KMO → 3-HK → ... → QUIN → NAD⁺; KATs I-IV → KYNA (dead-end) | human + rodent | Schwarcz et al., Nat Rev Neurosci 2012, PMID 22678511, doi:10.1038/nrn3257 |
| Cellular enzyme distribution across the pathway | human + rodent | Pocivavsek, Schwarcz & Erhardt, Pharmacol Rev 2024, PMID 39304346, doi:10.1124/pharmrev.124.000239 |

### Endpoint-metabolite pharmacology (for the gated receptor handoff)
| Metabolite | Action | Value | Species / caveat | Citation |
|---|---|---|---|---|
| KYNA | NMDA glycine-site antagonist (preferential over glutamate site) | numeric IC50 **not full-text-verified** | rodent, in vitro | Kessler et al., J Neurochem 1989, PMID 2538568, doi:10.1111/j.1471-4159.1989.tb01881.x |
| KYNA | α7-nAChR antagonist | IC50 ≈ 7 µM, noncompetitive; detectable ≥100 nM | rodent patch-clamp; **contested - later groups failed to reproduce** | Hilmas et al., J Neurosci 2001, PMID 11567036, doi:10.1523/jneurosci.21-19-07463.2001 |
| QUIN | endogenous NMDA agonist; discriminates between NMDAR2 (GluN2) receptor subunits | weak (near-millimolar) | rodent/recombinant | de Carvalho LP, Bochet P, Rossier J. "The endogenous agonist quinolinic acid and the non endogenous homoquinolinic acid discriminate between NMDAR2 receptor subunits." Neurochem Int 1996, PMID 8740453, doi:10.1016/0197-0186(95)00091-7 |
| QUIN | neurotoxic below its agonist EC50 (non-receptor mechanisms) | thresholds in full text | review | Guillemin, FEBS J 2012, PMID 22248144, doi:10.1111/j.1742-4658.2012.08485.x |

Because endogenous brain KYNA is low-nM (below) and these IC50s are µM, receptor
relevance is mainly when KYNA **rises** (pathology or pharmacological loading).
This is precisely why the handoff is gated rather than automatic.

### KMO-inhibitor flux-shift evidence (all rodent)
| Inhibitor | Reported effect | Context | Citation |
|---|---|---|---|
| Ro 61-8048 | KMO inhibition, improved survival | mouse cerebral malaria | Clark et al., Infect Immun 2005, PMID 16041050, doi:10.1128/iai.73.8.5249-5251.2005 |
| JM6 (**prodrug identity later disputed**) | peripheral KMO inhibition → ↑plasma kynurenine → ↑brain KYNA, ↓extracellular glutamate | mouse AD (3xTg) / HD (R6/2) | Zwilling et al., Cell 2011, PMID 21640374, doi:10.1016/j.cell.2011.05.020 |
| GSK898 | ↓3-HK, rescued organ-failure phenotype; hepatocyte KMO drives 3-HK arm | mouse acute pancreatitis | Hayes et al., Cell Rep 2023, PMID 37478012, doi:10.1016/j.celrep.2023.112763 |
| KNS898 (oral) | kynurenine accumulation, diversion to KYNA, ablation of 3-HK | mouse endometriosis; **preprint, not peer-reviewed** | Higgins et al. 2024, doi:10.1101/2024.05.13.593856 |

> `GSK180` / Mole et al., Nat Med 2016 was named in design discussion but **not
> retrieved or verified this session** - do not cite it without a full-text pull.

### Periphery ≠ CNS - the guardrail behind the flux gap (strong; partly human)
| Fact | Species | Citation |
|---|---|---|
| L-kynurenine crosses the BBB via the large-neutral-amino-acid carrier (LAT1); KYNA, QUIN, 3-HK penetrate poorly | rodent, in vivo | Fukui et al., J Neurochem 1991, PMID 1827495, doi:10.1111/j.1471-4159.1991.tb03460.x |
| Within brain, QUIN production is myeloid/microglial (microglia ~438 nM, macrophages ~1410 nM under IFN-γ); astrocytes/neurons ≤2 nM | **human** cells, in vitro | Heyes et al., Biochem J 1996, PMID 8973572, doi:10.1042/bj3200595 |
| Peripheral QUIN production by macrophages | **human** | Heyes, Saito & Markey, Biochem J 1992, PMID 1534219, doi:10.1042/bj2830633 |

This pair - BBB asymmetry (Fukui 1991) + the peripheral-KMO → brain-KYNA
mechanism (Zwilling 2011) - is the mechanistic reason a peripheral metabolite
change does not equal a CNS change. It is the scientific content of the
`FluxGapError`.

### Human physiological concentrations - **numeric gap, unverified**
Anchor citation: Heyes et al., Brain 1992, PMID 1422788,
doi:10.1093/brain/115.5.1249 (human CSF + post-mortem brain across disease vs
control). The control reference values (kynurenine, KYNA, QUIN, 3-HK in nM) are
in that paper's **tables, not the abstract**, and were **not extracted this
session**. Commonly-reported orders of magnitude - CSF KYNA ~1-5 nM, CSF QUIN
~10-50 nM, CSF kynurenine ~15-50 nM, plasma kynurenine ~1-3 µM, serum QUIN
~250-500 nM - are **approximate and not yet verified here** and must not be
used as cited baselines until pulled from full text. Callers supply baselines
explicitly; the module ships none.

## Scope boundary (what this layer deliberately does *not* do)

- It is **not wired into** `engine.Simulation.rhs` or the human prediction chain
 (`human/dose_to_occupancy.py`, `prediction_interface.py`). It ships standalone
 with its own `Scenario` output first. Grafting it into the coupled ODE state
 vector, and emitting a `ChainLayer(name="metabolic-flux", ...)` with a refusal
 check in `refusal_layers()`, is a separate, later task.
- It makes **no claim** that a modelled KMO fold-shift occurs in any particular
 human tissue, and it asserts **no behavioural consequence**. It stops at the
 metabolite level unless a measured, human-relevant causal link is presented.
- Per Zhu's red line: a conditional scenario output must never be presented as
 an established human prediction. The type system and the flux gap are there to
 make that failure mode impossible to write by accident.

## Tests

`tests/test_kynurenine.py` (11 cases, all passing) pin: flux≠concentration
typing; the gate refusing an uncited, inferred, or non-human handoff; a measured
human link opening the gate for that crossing *only*; QUIN-ceiling-down /
KYNA-floor-up ranges under inhibition; and weakest-link provenance.

## Open items before this layer can claim more
1. Pull Heyes 1992 (Brain) full-text tables for human CSF reference ranges.
2. Pull KYNA glycine-site IC50 from full text.
3. Confirm or drop GSK180 / Mole 2016.
4. Decide whether α7-nAChR antagonism is admitted at all, given it is contested.
