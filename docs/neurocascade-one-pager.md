# neurocascade: a translational CNS PK/occupancy model that knows what it doesn't know

**One line.** Give it a compound's preclinical package (receptor Ki, in-vitro ADME, plasma
binding) and it returns human consequences (clearance, receptor occupancy, liabilities),
each carried with a calibrated uncertainty band and full provenance. It refuses, by
name and with a stated reason, every output it cannot ground. Selective refusal, not
breadth, is the product.

---

## 1. It runs on a real, external compound

`predict_compound` on **astemizole**, a molecule that is *not* in our benchmark, assembled
entirely from public data (ChEMBL37 human Ki; AstraZeneca TDC human-liver-microsome CLint
and plasma protein binding). This is the case that broke on the NIM5 example, whose
publication carried no ADME inputs. Here the inputs exist, so the clearance arm runs.

| Output | Result |
|---|---|
| **Human clearance** | **1.38 mL/min/kg** (80% band 0.18 to 10.4), `compound_specific: True`, well-stirred IVIVE from its own CLint and fu |
| Sedation / anticholinergic | declined to train-prevalence fallback (reason logged: *no human unbound Cmax supplied*) |
| EPS / orthostatic hypotension | **underpowered / no verdict**, too few positives in the calibration cohort |
| Vss, target-engagement dose, panel-occupancy | pending (oral-exposure arm not built), not claimed |
| Nearest benchmark neighbour | clemastine (an antihistamine), fingerprint places it sensibly |

Astemizole is a non-antipsychotic antihistamine, i.e. outside the liability layer's calibrated
domain, so the model declining to score its liabilities is the *correct* behaviour.

---

## 2. The clearance arm, scored against observed human CL (n = 15 benchmark drugs, IV truth)

All numbers come from the module's own scorer, not from estimation:

| Arm | GMFE | within 2-fold | within 3-fold |
|---|---|---|---|
| **Shipped default** (well-stirred IVIVE, no binding correction) | 2.86 | 47% | 60% |
| **Binding-corrected** (adds microsomal binding fu_mic + blood:plasma Rb) | **1.91** | **73%** | **80%** |

- The default arm is **level with predicting the train mean** on point accuracy. Its value is
  the *honest band*, not a sharp point. Across 18 drugs run through `predict_compound`,
  **15 of 18 observed CLs fell inside the 80% band** (coverage near nominal; this cohort overlaps
  the band's calibration set, so treat it as indicative, not a held-out coverage estimate).
- The residual error in the default arm is a clean, understood signal: **systematic
  under-prediction of lipophilic bases**. Haloperidol is 18x low, chlorpromazine 7.6x,
  desipramine 8.7x. The binding correction fixes exactly these (haloperidol 18 to 5.3,
  chlorpromazine 7.6 to 1.9) and lifts the arm above the train-mean floor.
- **Clean default-path hit:** citalopram, predicted 4.75 vs observed 4.65 mL/min/kg (1.02x),
  observed inside the 80% band, no correction needed.

---

## 3. Modular components (each usable on its own)

- **Input contract:** the `compound_package` schema plus a hard refusal gate
  (`missing_core_inputs`) that rejects a package lacking a measured Ki or any clearance input.
- **Clearance module:** well-stirred-liver IVIVE (plus optional mechanistic binding correction),
  rat single-species allometry as an explicit fallback, each with cited physiological constants.
- **Conformal band layer:** split-conformal, leave-one-drug-out calibrated uncertainty on
  every numeric output.
- **Liability layer:** engagement-percentile with calibrated label sets, and a hard
  underpowered/no-verdict refusal when the calibration cohort cannot support a verdict.

## 4. Honest gaps (the roadmap, stated plainly)

1. The **binding-corrected clearance arm (GMFE 1.91) is not yet the `predict_compound`
   default.** It needs logP/pKa/Rb, computable from structure; wiring it in is the single
   highest-value accuracy upgrade.
2. The **oral-exposure arm is unbuilt**, so Vss, dose-to-target-engagement, and
   panel-occupancy-over-time are pending for all compounds.
3. The **liability layer is calibrated on an antipsychotic-class cohort.** It correctly
   refuses compound-specific liability calls outside that domain (as on astemizole).

*Artifacts: `results/astemizole_package.json`, `results/astemizole_prediction.json`,
`results/ivive_accuracy_panel.json`. Accuracy figures reproduce via
`human_pk_translation.score_train()` and `score_train_binding_corrected()`.*
