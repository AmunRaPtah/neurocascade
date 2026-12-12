# Input-Availability Screen for `predict_compound()`

**Goal.** Rank public-data compounds for which the *full input package* that
neurocascade's `predict_compound()` pipeline needs actually exists, so a held-out
external run does not die the way NIM5 did (missing ADME inputs).

**This is a data-availability screen only.** No pipeline code was read beyond the
confirmed input contract, and no pipeline code was modified. The frozen tool was
not run here; this says *which compounds could be run informatively*, not what it
would predict.

## Method

### Sources (all `/root/datalake/lake.duckdb`, opened read-only)
- `admet.tdc_clearance_microsome_az` (n=1102) and `admet.tdc_clearance_hepatocyte_az`
  (n=1213): human liver CLint, `Y` in mL·min⁻¹·g⁻¹ (range 3–150), units already
  matching the tool's `MICROSOME_CLINT_UNITS` - **no conversion applied**.
- `admet.tdc_ppbr_az` (n=1614): `Y` = **% plasma protein bound**; human plasma
  **fu = 1 − Y/100** (the only unit transform in this screen).
- `bioactivity.chembl37__activities`: binding source. Filtered
  `standard_type='Ki'`, `standard_units='nM'`, `target_organism='Homo sapiens'`,
  `assay_type='B'`, `confidence_score>=8`, non-null value.
- `bioactivity.chembl37__target_components`: gene→target mapping (accession join).
- `bioactivity.chembl37__molecule_dictionary`: `pref_name` for named-drug resolution.

### Target mapping
The 37 panel gene symbols were mapped to their canonical human UniProt accessions
(e.g. DRD2 P14416, HRH1 P35367, KCNH2 Q12809, SLC6A4 P31645, …) and joined to
ChEMBL targets via `target_components.accession` with `organism='Homo sapiens'`.
**All 37 genes resolved**, expanding to **87 ChEMBL single-protein target_chembl_ids**
(one accession can back several ChEMBL target records). Liability groups:
eps=DRD2, sedation=HRH1, anticholinergic=CHRM1–5, orthostatic=ADRA1A/1B/1D.

### Joins / gates
- 1440 compounds have *any* human CLint (microsome ∪ hepatocyte).
- Candidate **pool = CLint AND ≥1 panel-receptor Ki** (join on `molecule_chembl_id`):
  **170 compounds**.
- Of the pool: **103 have human fu** (from PPBR), **14 have a DRD2 Ki**.
- Benchmark drug set (185 INN names) read from
  `src/neurocascade/benchmark/truth/*.json` + `benchmark/split.json`; a candidate
  whose `pref_name` is absent from this set is flagged **novel** (held-out value).

### Tiers
- **Tier 1 (fully informative):** CLint + fu + DRD2 Ki + ≥1 liability group - **12**.
- **Tier 2:** CLint + fu + ≥1 panel Ki (compound-specific CL arm runs) - **91**.
- **Tier 3:** CLint but **no fu** ⇒ CL falls back to train-mean - **67**.

| Gate | Count |
|---|---|
| Any human CLint | 1440 |
| **Pool: CLint + ≥1 panel Ki** | **170** |
| …with human fu | 103 |
| …with DRD2 Ki | 14 |
| Tier 1 | 12 (all named, 6 novel) |
| Tier 2 | 91 (31 named) |
| Tier 3 | 67 |
| Named (pref_name) in pool | 63 / 170 |
| Novel (not a benchmark drug) | 160 / 170 |

## Top ~15 candidates

Ranked: Tier-1 named & novel first, then remaining Tier-1, then Tier-2, by
panel-Ki count.

| # | ChEMBL | Name | Tier | Novel | Panel Ki | DRD2 | fu | CLint (micro/hep) | Liability groups |
|---|---|---|---|---|---|---|---|---|---|
| 1 | CHEMBL296419 | Astemizole | 1 | yes | 25 | yes | 0.026 | 66 / – | anticholinergic, eps, orthostatic, sedation |
| 2 | CHEMBL1263 | Salmeterol | 1 | yes | 17 | yes | 0.066 | 58 / 85 | anticholinergic, eps, orthostatic |
| 3 | CHEMBL81 | Raloxifene | 1 | yes | 14 | yes | 0.005 | 21 / 30 | eps, orthostatic |
| 4 | CHEMBL17157 | Terfenadine | 1 | yes | 12 | yes | 0.008 | 95.5 / 87.1 | eps, sedation |
| 5 | CHEMBL51 | Ketanserin | 1 | yes | 8 | yes | 0.097 | – / 30.2 | eps |
| 6 | CHEMBL841 | Loperamide | 1 | yes | 7 | yes | 0.074 | 45.7 / 91.2 | eps |
| 7 | CHEMBL42 | Clozapine | 1 | no | 32 | yes | 0.052 | 15.1 / 150 | anticholinergic, eps, orthostatic, sedation |
| 8 | CHEMBL71 | Chlorpromazine | 1 | no | 26 | yes | 0.014 | 37.2 / 150 | anticholinergic, eps, orthostatic, sedation |
| 9 | CHEMBL479 | Thioridazine | 1 | no | 24 | yes | 0.004 | 50 / 114 | anticholinergic, eps, orthostatic, sedation |
| 10 | CHEMBL54 | Haloperidol | 1 | no | 23 | yes | 0.145 | 8 / 14.2 | anticholinergic, eps, orthostatic, sedation |
| 11 | CHEMBL49 | Buspirone | 1 | no | 8 | yes | 0.224 | 116 / 38.9 | eps, orthostatic |
| 12 | CHEMBL11 | Imipramine | 1 | no | 6 | yes | 0.121 | 13.5 / 150 | eps, sedation |
| 13 | CHEMBL445 | Nortriptyline | 2 | no | 20 | no | 0.132 | 3 / 144 | anticholinergic, orthostatic, sedation |
| 14 | CHEMBL2 | Prazosin | 2 | yes | 10 | no | 0.040 | – / 12.0 | orthostatic |
| 15 | CHEMBL787 | Montelukast | 2 | yes | 9 | yes(no)* | 0.0005 | 30 / 43.7 | anticholinergic |

\* Montelukast has a DRD2 Ki count of 0 in the conf≥8 filter (no DRD2 here); its
liability coverage is anticholinergic only.

**Best pilot: Astemizole (CHEMBL296419).** Named, marketed (withdrawn) antihistamine,
**not** in the benchmark set (novel held-out), the highest panel-Ki count among
novel Tier-1 (25 receptors), covers **all four** liability groups, has human fu
(0.026) and microsome CLint (66). Runners-up: Salmeterol, Raloxifene, Terfenadine,
Ketanserin, Loperamide - all novel Tier-1 with fu + DRD2 Ki.

## CAVEATS (read before claiming anything)

- **(a) Human Cmax,u is not in the lake.** The compound-specific *liability
  engagement percentile* needs an unbound human Cmax (nM) in addition to the Ki.
  No table here provides it, so for every candidate the liability number will fall
  back to train-prevalence *unless* a Cmax,u is supplied from a drug label /
  literature. This is why **named, marketed** Tier-1 compounds are the ideal pilots:
  their Cmax,u is retrievable. For a proprietary code it is effectively not.
- **(b) No end-to-end-to-behaviour claim.** `predict_compound()`'s CL and liability
  outputs do **not** feed the separately-validated dose→D2-occupancy chain. What an
  input-complete run demonstrably lights up is (i) compound-specific human clearance
  (the validated "V17" well-stirred IVIVE arm, needing CLint **and** fu together)
  and (ii) with a supplied Cmax,u, the liability percentile. Vss, half-life, oral
  exposure, target-engagement dose and occupancy-time remain train-mean regardless
  of inputs. Do not describe this as "running the behavioural cascade end-to-end".
- **(c) AZ-set calibration vs. running.** The AZ clearance set was rejected for band
  *calibration* under P-38's exchangeability gate. That bars using it to *calibrate*
  conformal bands; it does **not** bar *running* the frozen tool on these compounds.
  A pilot run here is an inference demonstration, not a recalibration.
- **(d) Units.** PPBR `Y` is % bound → fu = 1 − Y/100 (only transform). CLint units
  (mL·min⁻¹·g⁻¹, range 3–150) already match `MICROSOME_CLINT_UNITS`; no conversion.
  CLint without fu ⇒ CL falls to train-mean (these are Tier 3).
- **Data-quality note.** Of 170 pool compounds, 107 have no ChEMBL `pref_name`
  (proprietary AZ codes); but the DRD2+fu gate is self-selecting for marketed
  aminergic drugs - **all 12 Tier-1 compounds are named.** fu coverage is the real
  bottleneck: 103/170 have it, dropping 67 otherwise-eligible compounds to Tier 3.

## Outputs
- `results/input_availability_screen.csv` - 170 candidates, one row each, ranked.
- `docs/input-availability-screen.md` - this report.
