# Worked example: astemizole (external compound, not in the benchmark)

**What this is.** A first end-to-end run of `predict_compound` on a compound that is
*not* one of the benchmark drugs, assembled entirely from public data in the datalake
(ChEMBL37 aggregated human Ki; AstraZeneca TDC human-liver-microsome CLint and plasma
protein binding). It is the "can you actually point this at my molecule?" demonstration
that both NIM5 and the external reviewers asked for — the NIM5 package could not run the
clearance arm because its publication carried no ADME inputs; here the inputs exist, so
the arm runs.

**Inputs used (provenance-tracked):**
- Binding: 25 panel-receptor Ki (nM), ChEMBL37 median, molecule CHEMBL296419.
- CLint: 66 mL·min⁻¹·g⁻¹, human liver microsomes (AZ TDC `clearance_microsome_az`).
- Plasma fu: 0.0262 (97.38% bound; AZ TDC `PPBR_AZ`).

**What came back:**
- **Human clearance — compound-specific.** Well-stirred IVIVE from the drug's own CLint and
  fu gives CL_H ≈ **1.38 mL/min/kg** (80% band 0.18–10.4). `compound_specific: True`,
  no fallback. This is the one quantitatively compound-specific output, and the one the
  validation ledger supports out-of-class (V16/V17: the IVIVE arm beats train-mean, GMFE ~1.9).
  *Not yet scored against an observed human CL — that needs a held-out observed value under
  sciguard peek discipline; the point is the machinery and the honest band, not an accuracy claim.*
- **Liabilities — honestly declined.** Sedation / anticholinergic fall back to train prevalence
  (`compound_specific: False`, reason: no human unbound Cmax supplied). EPS and orthostatic
  hypotension return **underpowered / no verdict** (too few positives in the calibration cohort).
  Astemizole is a non-antipsychotic antihistamine, i.e. out of the layer's calibrated domain —
  so the model *refusing* to issue a compound-specific liability number here is the correct,
  and the differentiating, behaviour.
- **Vss, target-engagement dose, panel-occupancy-time — pending / train-mean.** The oral-exposure
  arm is not built, so these are explicitly not claimed.
- **Nearest benchmark neighbour:** clemastine (an antihistamine) — the fingerprinting places it sensibly.

**The honest one-liner.** On a real external compound with real ADME inputs, neurocascade
returns exactly one compound-specific quantitative prediction (human clearance, with a
calibrated band), and refuses — by name and with a stated reason — every output it cannot
ground. That selective refusal, not breadth, is the product.
