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

All citations below were retrieved from the Europe PMC / PubMed REST APIs and
Unpaywall on 2026-12-10. Topology and the periphery≠CNS guardrail are
well-supported; several endpoint-pharmacology numbers rest on rodent/recombinant
assays. The four numeric/attribution gaps flagged in the first draft were closed
on 2026-12-10: where the original anchor paper was paywalled (Heyes 1992,
Kessler 1989), a fully open-access peer-reviewed source carrying the same value
was substituted and cited. No numeric value is wired into the code as a cited
fact; callers supply baselines explicitly.

### Topology / enzymes (verified)
| Fact | Species | Citation |
|---|---|---|
| Kynurenine is the pivot: KMO → 3-HK → ... → QUIN → NAD⁺; KATs I-IV → KYNA (dead-end) | human + rodent | Schwarcz et al., Nat Rev Neurosci 2012, PMID 22678511, doi:10.1038/nrn3257 |
| Cellular enzyme distribution across the pathway | human + rodent | Pocivavsek, Schwarcz & Erhardt, Pharmacol Rev 2024, PMID 39304346, doi:10.1124/pharmrev.124.000239 |

### Endpoint-metabolite pharmacology (for the gated receptor handoff)
| Metabolite | Action | Value | Species / caveat | Citation |
|---|---|---|---|---|
| KYNA | NMDA glycine-site antagonist (preferential over glutamate site) | IC50 ≈ 8-15 µM in the absence of glycine (≈ 50-200 µM with 10 µM glycine) | in vitro | Numeric from Ostapiuk & Urbanska, CNS Neurosci Ther 2022, PMID 34862742, PMCID PMC8673711, doi:10.1111/cns.13768 (OA review; cites Kessler et al., J Neurochem 1989, PMID 2538568, whose full text is paywalled and states no numeric IC50 in its abstract) |
| KYNA | α7-nAChR antagonist | original IC50 ≈ 7 µM claim; **largely refuted** | rodent patch-clamp; non-replication confirmed | Original: Hilmas et al., J Neurosci 2001, PMID 11567036, doi:10.1523/jneurosci.21-19-07463.2001. Non-replication: Mok et al., Neuropharmacology 2009, PMID 19523966, doi:10.1016/j.neuropharm.2009.06.003 ("no evidence for any effect of kynA at the α7 nAChR"). Review of the controversy: Stone, J Neurochem 2020, PMID 31693759, PMCID PMC7078985, doi:10.1111/jnc.14907 (five independent replication attempts failed) |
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
| GSK180 (oxazolidinone; **peripheral tool compound, not CNS**) | potent, specific KMO inhibitor; prevents multi-organ failure; active-site binding confirmed by X-ray at 3.2 Å | mouse acute pancreatitis | Mole et al., Nat Med 2016, PMID 26752518, doi:10.1038/nm.4020 (verified 2026-12-10) |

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

### Human CSF reference ranges (healthy controls, verified)
The original anchor (Heyes et al., Brain 1992, PMID 1422788,
doi:10.1093/brain/115.5.1249) is **paywalled** - not open-access, not in PMC or
Europe PMC full text - so its control-group table values could not be pulled.
A fully open-access, peer-reviewed source with exact healthy-control CSF values
(LC-MS/MS, n=26, mean ± SEM) was used instead:

| Metabolite | Healthy-control CSF | Source |
|---|---|---|
| Kynurenine | 37.3 ± 4.3 nM | Kegel et al., Int J Tryptophan Res 2014;7:1-7, PMID 25288889, PMCID PMC4179604, doi:10.4137/IJTR.S16800 (Table 1) |
| KYNA | 1.6 ± 0.1 nM | Kegel et al. 2014 (as above); corroborated by Atlas et al., Int J Tryptophan Res 2013;6:69-77, PMID 24324341, PMCID PMC3855257, doi:10.4137/IJTR.S13256 (healthy n=25, CSF KYNA median 1.45 nM) |
| QUIN | 18.2 ± 1.1 nM | Kegel et al. 2014 (as above) |
| Tryptophan | 1.8 ± 0.07 µM | Kegel et al. 2014 (as above) |

3-HK was not measured by Kegel 2014; no verified human CSF 3-HK baseline is
shipped. These values confirm the previously-stated orders of magnitude
(CSF KYNA ~1-5 nM, QUIN ~10-50 nM, kynurenine ~15-50 nM). Callers still supply
baselines explicitly; the module ships none - these are a verified reference
point, not a hard-coded default.

## Human-chain integration (P-KP.2)

The layer now connects to the human occupancy chain through **one** bridge
module, `human/metabolic_flux.py`, and *only* that module. The bridge carries
both halves of Zhu's red line:

- `metabolic_refusal(scenario, source_metabolite, effect)` reports the flux gap
 as a named missing layer in the same `(layer, reason)` shape
 `prediction_interface.refusal_layers()` uses, so "the human-relevant causal
 link does not exist" is listed beside a missing PK set or EC50 rather than
 raised deep in a computation. It returns `None` only when a measured,
 human-relevant link licenses the crossing.
- `metabolic_flux_layer(...)` emits a `ChainLayer(name="metabolic-flux", ...)`
 at `scenario.provenance` - the **weakest** step in the scenario - mapped into
 the chain's `PROVENANCE_LEVELS` (`measured`->`measured`, `inferred`->
 `structural`, `illustrative`->`illustrative`). A measured receptor link
 sitting on an illustrative re-routing assumption therefore yields an
 `illustrative` chain layer, not a measured one. The gate is not bypassed: the
 function calls straight through `Scenario.receptor_handoff`, so the only way to
 get a chain layer is to present the same link that opens the gap.

### Why it is *not* wired into `engine.Simulation.rhs`

Deliberately. The coupled-ODE engine integrates a state vector, which would
require point-estimate re-routing rate constants - the exact quantities this
layer refuses to invent, reporting them as a conditional range instead. Putting
the layer into the ODE would make it "a configuration of the occupancy engine",
which the review said it must not be. The integration that respects the design
is the chain-layer-plus-refusal bridge above, not a new block of ODE state.

## Scope boundary (what this layer deliberately does *not* do)

- It makes **no claim** that a modelled KMO fold-shift occurs in any particular
 human tissue, and it asserts **no behavioural consequence**. It stops at the
 metabolite level unless a measured, human-relevant causal link is presented.
- Per Zhu's red line: a conditional scenario output must never be presented as
 an established human prediction. The type system, the flux gap, and the
 weakest-step provenance on the emitted chain layer are there to make that
 failure mode impossible to write by accident.

## Tests

`tests/test_kynurenine.py` (11 cases, all passing) pin: flux≠concentration
typing; the gate refusing an uncited, inferred, or non-human handoff; a measured
human link opening the gate for that crossing *only*; QUIN-ceiling-down /
KYNA-floor-up ranges under inhibition; and weakest-link provenance.

`tests/test_metabolic_flux.py` (9 cases, all passing) pin the P-KP.2 bridge: the
flux gap is reported as a named missing layer when unlicensed (never swallowed);
a licensed crossing emits a `ChainLayer` plus a conditional range; an unlicensed
crossing raises rather than returns; and the emitted layer carries the scenario's
weakest provenance (measured link on an illustrative re-routing assumption →
illustrative layer), not the link's.

## Resolved citation items (closed 2026-12-10)
1. Human CSF reference ranges: Heyes 1992 is paywalled; substituted Kegel et al.
   2014 (OA, exact healthy-control CSF values) and Atlas et al. 2013 (corroborating
   CSF KYNA). **Done.**
2. KYNA glycine-site IC50: Kessler 1989 is paywalled with no abstract numeric;
   cited the ~8-15 µM figure to the OA review Ostapiuk & Urbanska 2022 (which cites
   Kessler for it). **Done.**
3. GSK180 / Mole 2016: confirmed real; GSK180 is an oxazolidinone KMO inhibitor,
   framed as a peripheral tool compound (acute pancreatitis), not a CNS agent.
   **Done.**
4. α7-nAChR antagonism: contested claim largely refuted; retained with the
   non-replication counter-evidence (Mok 2009, Stone 2020) cited beside the
   original Hilmas 2001. **Done.**

## Remaining open items
- Pull Heyes 1992 and Kessler 1989 primary full texts if institutional access
  becomes available, to confirm the substituted values against the originals.
- Human CSF 3-HK baseline: no verified value shipped (Kegel 2014 did not measure
  it).
