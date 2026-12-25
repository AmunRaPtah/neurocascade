# Numbers audit for manuscript.md

Every quantitative claim in the manuscript, mapped to its validation-ledger row
(or other repository source). Source of truth: `docs/validation-ledger.md`.
Held-out scores are regenerated under pre-registered, sealed protocols against a
frozen truth snapshot; each is flagged with the date it was regenerated and
verified (`sciguard prereg-check` VERDICT OK, seal precedes results).

## Section 4.1 (rows V1 to V4)

| Manuscript claim | Value | Ledger row | Host-pending? |
|---|---|---|---|
| Haloperidol plasma to D2 occupancy EC50 | 1.8849 nM | V1 | no |
| Held-out MAE, split B patient-disjoint LOSO | 0.0351 occupancy units | V1 | no |
| Measured source | Nyberg (PET) and Regenthal (SPECT) depot series | V1 | no |
| Free-basis unbound fraction | 0.09 | V2 | no |
| Free-basis MAE / bias, Videbaek n=4 split C | MAE 0.0620, bias +0.0601 | V2 | no |
| External EC50 Kapur 1997 / Fitzgerald 2000 | 1.3569 nM / 1.0642 nM | V3 | no |
| External-EC50 MAE / bias, split D | MAE 0.0939, bias +0.0939, all 8 positive | V3 | no |
| Kapur 1996 2 mg/day reported range | 0.53 to 0.74 | V4 | no |
| Single-dose peak / miss | 0.5253, misses low by 0.0047 | V4 | no |
| Regimen-matched steady-state mean | 0.5635 (contained) | V4 | no |
| Fitted points: 2 studies of 8 patients, 2 time points, tracer/region None | qualitative | standing caveats V1-V4 | no |

## Section 4.2 (row V8)

| Claim | Value | Row | Host-pending? |
|---|---|---|---|
| Dose-window test outcome | 2 pass / 2 scored / 8 | V8 | no |
| Haloperidol window vs label, log-error | 2.89-5.56 mg vs 1.0-15.0; e=+0.0149 | V8 | no |
| Olanzapine window vs label, log-error | 5.77-16.4 mg vs 10.0-20.0; e=-0.1625 | V8 | no |
| Occupancy window target | 0.65 to 0.78 | V8 | no |
| Six refused (4 pk, 2 active-metabolite) | paliperidone, quetiapine, ziprasidone, clozapine; risperidone, aripiprazole | V8 | no |

## Section 4.3 (rows V9 to V11)

| Claim | Value | Row | Host-pending? |
|---|---|---|---|
| Aripiprazole plasma EC50 (Kim 2012) | 11.1 ng/mL | V9 | no |
| Aripiprazole MAE / bias / n (Ito 2012) | MAE 0.0244, bias -0.0048, n=6 in 3 groups | V9 | no |
| Ziprasidone EC50 (Suzuki 2013) | 204 nM | V10 | no |
| Ziprasidone predicted vs observed, error, n | 0.346 vs 0.77, error -0.424, n=1 | V10 | no |
| Ziprasidone implied EC50 / fold below Suzuki | ~13 ng/mL, 6.3-fold below | V10 | no |
| Clozapine putamen EC50 (Gründer 2006) | 950 ng/mL | V11 | no |
| Clozapine 65% / 78% concentration | 1764 ng/mL / 3368 ng/mL | V11 | no |
| AGNP therapeutic range; fold above | 350-600 ng/mL; 2.94-fold | V11 | no |
| Predicted occupancy across effective range | 27 to 39 percent | V11 | no |

## Section 4.4 (row V12)

| Claim | Value | Row | Host-pending? |
|---|---|---|---|
| R-squared without / with ratio | 0.314 to 0.636 | V12 | no |
| Ratio coefficient | -0.396 (negative, hypothesized direction) | V12 | no |
| Nested F-test | F(1,4)=3.54, p=0.133 | V12 | no |
| Power to detect large effect | 0.20 | V12 | no |
| Drugs with usable formula / needed | 7-8 have formula; ~13 needed | V12 | no |

## Section 4.5 (row V18)

| Claim | Value | Row | Host-pending? |
|---|---|---|---|
| Withdrawn first table AUROC | 0.000 every effect (withdrawn) | V18 | no |
| In-sample AUROC of collapsed fit | 0.755 | V18 | no |
| Standardised refit train LOO AUROC | EPS 0.565, sedation 0.500, weight gain 0.497, sexual dysfunction 0.542 | V18 | no |
| Held-out point estimates described as noise-sized | qualitative (no external baseline yet) | V18 | no |

## Section 4.6 (rows V17, V17h)

| Claim | Value | Row | Host-pending? |
|---|---|---|---|
| Uncorrected CL train no-fit/LOO GMFE; within-fold | 2.855; 7/15 within 2-fold, 9/15 within 3-fold | V17 | no |
| Uncorrected train-mean baseline (15 drugs) | 2.751 | V17 | no |
| Binding-corrected train LOO GMFE; within-fold | 1.911; 11/15 within 2-fold, 12/15 within 3-fold | V17 (P29.6) | no |
| Binding-corrected train-mean baseline (15 drugs) | 2.817 | V17 (P29.6) | no |
| External baseline, all 15: standard well-stirred IVIVE (no fu_mic/Rb) | 2.855 (corrected arm 1.911 beats it) | V17 (P29.6) / `results/external-baselines-train-cl.md` | no |
| External baseline, 5 of 15 with rat IV CL: single-species allometry (exp 0.75) | 3.577 (corrected arm 1.974 on same 5; train-mean 3.316) | V17 (P29.6) / `results/external-baselines-train-cl.md` | no |
| Per-drug before to after: haloperidol | 18.36 to 5.32 | V17 | no |
| Per-drug before to after: desipramine | 8.71 to 5.95 | V17 | no |
| Per-drug before to after: chlorpromazine | 7.55 to 1.85 | V17 | no |
| Blood:plasma ratios | haloperidol 0.79, clozapine 0.88, risperidone 0.67 | V17 | no |
| Uncorrected held-out CL GMFE; train-bias-corrected; baseline | 3.420; 2.733; train-mean 4.983 | V17 | no |
| Binding-corrected held-out CL GMFE, n=5 | 3.033 (frozen arm 3.420; same-drugs LOO mean baseline 7.688) | V17h / F1 | no (regenerated 2026-12-16, sealed prereg) |

## Section 4.7 (rows V20, V20h)

| Claim | Value | Row | Host-pending? |
|---|---|---|---|
| Coverage at nominal (LODO jackknife) | 80-83% at 80%, 95-97% at 95% | V20 | no |
| IVIVE CL band (n=15), 80% / 95% | x/div 7.55 at 80%; unbounded at 95% | V20 | no |
| Calibration drugs needed for bounded 95% | >= 19 | V20 | no |
| Train-mean CL band 80% / 95% | x/div 5.89 / 23.85 | V20 | no |
| Train-mean Vss band 80% / 95% | x/div 7.48 / 12.32 | V20 | no |
| Held-out coverage of frozen bands, 80% / 95% | CL-IVIVE 4/5, 5/5 (95% trivial, unbounded); train-mean CL 18/24, 22/24; train-mean Vss 16/26, 22/26 (weakest, 0.615 at 80%); effects at/above nominal | V20h | no (regenerated 2026-12-17, sealed prereg) |

## Section 4.8 (rows V22, V22d, V22h)

| Claim | Value | Row | Host-pending? |
|---|---|---|---|
| Held-out product CL (IVIVE) GMFE, n=3 | 5.41 (alprazolam 2.96x, diazepam 4.51x, imipramine 11.9x) | V22d | no (session) |
| Train IVIVE product GMFE | 3.09 | V22 | no |
| Train refusals | 101 of 130 | V22 | no |
| 95% band unbounded for held-out CL | qualitative | V22d | no |
| Held-out product-path CL GMFE, n=5 out-of-sample | 3.420 (equals frozen uncorrected arm, V17h); 80% band 4/5, 95% 5/5; dose and occupancy return no number by construction | V22h | no (regenerated 2026-12-17, sealed prereg) |

## Section 2 and 5 (scope, qualitative)

| Claim | Source | Host-pending? |
|---|---|---|
| v1 validated path: oral dose to striatal D2 occupancy, haloperidol and olanzapine only | README.md; model-card.md | no |
| No behavioral readout validated anywhere | ledger "Untested and unvalidated": "Any behavioural endpoint: none" | no |
| Circuit parameters all illustrative; only fitted one rat-fitted and retired | ledger "Any circuit-layer parameter"; README | no |
| Occupancy to clinical outcome falsified as sole determinant (hal vs risp at ~87%) | ledger "Occupancy -> clinical outcome"; V12 | no |
| Partial-agonist transducer refused by construction | ledger "Occupancy -> effect (D2Effect)" | no |

## Physiological / physicochemical constant sources (Section 4.6, all cited by PMID)

Rowland 1973 (4764426), Obach 1999 (10534321), Barter 2007 (17266522),
Davies & Morris 1993 (8378254), Boxenbaum 1982 (7120049), Oie & Tozer 1979 (501558),
Hallifax & Houston 2006 (16552024), Austin 2002 (12433825), Słoczyńska 2019 (31259741),
Cheng 1987 (3108922), Flanagan 2003 (12848787), Mannens 1994 (7531854). All verified.

## Held-out values: regeneration status

All held-out scores cited in the manuscript have been regenerated under
pre-registered, sealed protocols against the frozen truth snapshot:

1. Binding-corrected **held-out** clearance (row V17h / F1, Section 4.6): GMFE
   3.033, n=5. Regenerated 2026-12-16 (`results/F1-binding-corrected-heldout-results.md`).
2. Held-out **conformal coverage** of the frozen bands (row V20h, Section 4.7).
   Regenerated 2026-12-17 (`results/V20-heldout-conformal-coverage-results.md`).
3. Held-out **product-path clearance** via the end-to-end product (row V22h,
   Section 4.8): GMFE 3.420, n=5 out-of-sample; dose and occupancy return no
   number by construction. Regenerated 2026-12-17
   (`results/V22-heldout-product-path-cl-results.md`).

Each regeneration's pre-registration was sealed before scoring and verified to
precede its results file by `sciguard prereg-check`. The held-out truth is
published in the repository as a frozen snapshot, so these are reproducible but
no longer blind; this is disclosed in the manuscript's limitations.

Not cited for any claim: held-out coverage of the P30.4 candidate/train-mean
bands (row V21h) remains host-pending in the repository and supports no
manuscript claim.
