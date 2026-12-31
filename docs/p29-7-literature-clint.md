# P29.7 (opt-in): literature HLM CLint arm for the CNS gap drugs

## Problem

The frozen P29.2/P29.6 IVIVE CL arm can only predict a drug when the strict
`_liver_clint` ChEMBL filter yields a usable human-liver-microsome CLint. Several
CNS benchmark drugs with human CL truth have no CLint that clears that filter, so
the frozen arm either falls back to rat allometry or returns nothing for them.
P29.6 also does not *measure* microsomal binding; it estimates fu_mic from logP
by the Hallifax-Houston quadratic. Two questions follow:

1. Can a published, single-paper CLint source extend coverage to the gap drugs?
2. Does a *measured* fu_mic beat the estimated one on the drugs already covered?

## Data source

The arm is built on one paper, cited in full here and referred to as "the source
paper" below: "Determination of Intrinsic Clearance and Fraction Unbound in Human
Liver Microsomes and In Vitro-In Vivo Extrapolation of Human Hepatic Clearance
for Marketed Central Nervous System Drugs", European Journal of Drug Metabolism
and Pharmacokinetics 2025 (PMID 39724218, DOI 10.1007/s13318-024-00931-2). It
reports measured HLM CLint,app and measured fu_mic for 86 marketed CNS drugs
(Table 2) and fu_plasma plus blood:plasma ratio Rb for a 34-drug subset (Table 3).

## What P29.7 adds

A separate, opt-in arm, wired exactly as P29.6 was bolted on: a data file plus a
scorer that imports the frozen primitives and edits none of them.

- Data: `src/neurocascade/benchmark/literature/hlm_clint_cns.json`, the source
  paper's measured CLint,app, fu_mic, fu_plasma and Rb for the 40 benchmark-split
  drugs it covers (24 train, 16 held-out).
- Scorer: `src/neurocascade/benchmark/literature_clint_arm.py`
  (`score_train_literature()`, `literature_arm_status()`). It runs the identical
  well-stirred liver model with the identical CONSTANTS, so the only thing that
  changes versus P29.2/P29.6 is the provenance of the CLint, fu_mic, fu_plasma
  and Rb inputs:

      clint_vivo = clint_app * MPPGL/1000 * liver_g_per_kg      [mL/min/kg]
      clint_u    = clint_vivo / fu_mic                          [measured fu_mic]
      fu_b       = fu_plasma / Rb
      CL_H       = Q_H * fu_b * clint_u / (Q_H + fu_b * clint_u)

  with MPPGL=40 mg/g, liver=21.4 g/kg, Q_H=20.7 mL/min/kg from CONSTANTS.

### Unit wiring (verified)

CLint,app is reported in uL/min/mg microsomal protein, numerically equal to the
module's `mL.min-1.g-1` convention, so it plugs straight through the frozen
microsome scaling. Spot check: aripiprazole CLint,app=9, fu_mic=0.02 gives
clint_u = 9 * 40/1000 * 21.4 / 0.02 = 385 mL/min/kg, matching the paper's own
scaled CLint,u of 370 (rounding and constant differences). Censored values
(`< x`, `> x`) and fu_mic > 1 are handled: a censored input yields no prediction,
and fu_mic is capped at 1.0.

## Disclosed circularity (this is a coverage extension, not a method validation)

The source paper itself performed well-stirred IVIVE on these same CNS drugs and
reported that it works. Feeding its CLint into this (also well-stirred) IVIVE and
scoring against our independently ChEMBL-sourced human CL truth is closer to
reproducing a published IVIVE than to an independent test. CLint is an input and
never the truth, so this is not leakage; but the result below must be read as a
coverage extension only.

## Result (train, no-fit / leave-one-drug-out)

Confirmed by `score_train_literature()` on 2026-11-20:

- **Literature arm train: n=12, GMFE 2.088, 5/12 within 2-fold, 8/12 within
  3-fold.** Same-drugs mean baseline on those 12 drugs: **2.208**. The arm beats
  its baseline, but only modestly (2.088 vs 2.208).
- **Net-new coverage: 2 train drugs** otherwise unpredictable by the frozen
  ChEMBL filter: aripiprazole (fold 3.81) and doxepin (fold 2.27), net-new GMFE
  2.94. Both are predicted at 2-to-4-fold error.
- **Measured vs estimated fu_mic on the 10 shared drugs** (chlorpromazine,
  citalopram, clomipramine, clozapine, desipramine, haloperidol, maprotiline,
  mirtazapine, risperidone, trazodone): literature measured-fu_mic GMFE **1.950**
  vs frozen P29.6 estimated-fu_mic GMFE **2.283** on the same 10. A modest
  improvement from replacing the Hallifax-Houston logP estimate with a measured
  microsomal binding value.

Of 24 covered train drugs, 15 have all inputs uncensored; 12 scored. Three
(brexpiprazole, duloxetine, lumateperone) have complete inputs but no human CL
truth in the benchmark. Nine covered train drugs lack the source paper's
fu_plasma (not in its Table 3 subset) and so are unscored: agomelatine,
bupropion, buspirone, fluvoxamine, mianserin, olanzapine, phenelzine,
protriptyline, sertraline.

## Honest reading

The source paper extends coverage of the CL arm by 2 train drugs and modestly
improves the shared drugs by supplying a measured fu_mic. It does not "fix" the
human PK layer: the net-new drugs sit at 2-to-4-fold error, the arm barely beats
its own same-drugs mean baseline, and the disclosed circularity keeps the
shared-drug improvement short of an independent-method claim. The arm earns its
place as an opt-in coverage asset, and that is the extent of the claim.

## Scope and freezing

- The frozen P29.2 uncorrected arm, the P29.6 binding-corrected arm, and the V20
  conformal bands calibrated on them are **unchanged**. This arm is a separate
  module and data file; it edits no frozen code.
- Development used TRAIN only. Held-out is **not** scored here: the one-look
  held-out budget is preserved, and held-out truth is absent in the dev sandbox.
  `literature_arm_status()` reports held-out coverage (16 drugs covered, 6 with
  complete inputs) without scoring it. This document also records the circularity
  framing in advance of any eventual held-out look.

## Provenance of the data

Retrieved 2026-11-20. The source paper is paywalled (Unpaywall is_oa false, no
PMC) and Cloudflare blocks curl and WebFetch, so values were read through
Springer's freely-rendered per-table HTML in a real browser and verified against
anchor rows (aripiprazole, haloperidol, clozapine, diazepam) before use. The
Table-2-vs-Table-3 CLint,scaled discrepancy the paper prints is preserved in the
data file rather than reconciled. Each row carries its source reference and a
`verified: true` flag.

## Supporting method citations (checked against PubMed 2026-11-20)

Rowland, Benet & Graham 1973, well-stirred model, PMID 4764426.
Barter et al. 2007, MPPGL scaling, PMID 17266522.
Davies & Morris 1993, hepatic blood flow Q_H, PMID 8378254.

## Correction verification (2026-12-31)

Checked the published Correction directly on Springer
(`https://link.springer.com/article/10.1007/s13318-025-00935-6`, PMID 39894900,
Eur J Drug Metab Pharmacokinet 2025;50(2):137). Verbatim body text:

> *"In this article the affiliation '3' for author Veera Raghava Chowdary Palacharla was missing which is now updated."*

No table entries, CLint values, or `fu,mic` measurements were altered.
