# External-method baselines for the binding-corrected train CL arm (P29.6)

Run 2026-12-25. Code path:
`human_pk_translation.score_external_baselines()`. All leave-one-drug-out /
no-fit on the frozen P28.1 TRAIN split; no held-out truth is read. Pinned by
`tests/test_p29_6_fu_mic_rb.py::test_binding_corrected_beats_published_external_baselines`.

## Why this exists

The P29.6 binding-corrected clearance arm was the one claim where the
mechanistic method beat a baseline, and that baseline was the internal
train-mean floor only (manuscript Section 5, fourth limitation). A reviewer
wants the claim measured against a published *method*, not just
mean-prediction. This scores two standard off-the-shelf competitors on exactly
the drugs the arm is claimed on, so the comparison is apples-to-apples.

## Method

- **Binding-corrected IVIVE (the method).** Well-stirred liver from human CLint
  and human fu, with the P29.6 fu_mic (Hallifax-Houston 2006, PMID 16552024) and
  blood:plasma-ratio corrections, no empirical bias factor.
- **Standard well-stirred IVIVE (published, all 15).** The same well-stirred
  equation with the fu_mic/Rb corrections switched off (fu_mic = Rb = 1) — the
  conventional textbook method (Rowland-Wilkinson; Obach 1999, PMID 10534321).
  This is the frozen P29.2 uncorrected arm.
- **Single-species rat allometry (published, overlap only).** Human CL scaled
  from rat in-vivo CL by the fixed exponent 0.75 (Boxenbaum 1982, PMID 7120049),
  an in-vivo-to-in-vivo method independent of the CLint path. Scorable only on
  the 5 of 15 train drugs that carry rat in-vivo CL.
- **Train-mean floor.** Leave-one-out geometric mean of observed CL over the
  same drugs.

## Results

### All 15 binding-corrected train drugs (geometric-mean fold error)

| method | gMFE | n |
|---|---|---|
| binding-corrected IVIVE (fu_mic + Rb) | **1.911** | 15 |
| standard well-stirred IVIVE (no fu_mic/Rb) | 2.855 | 15 |
| train-mean floor (LOO) | 2.817 | 15 |

The binding-corrected arm beats both the published textbook IVIVE and the
train-mean floor on the same 15 drugs. The gain over uncorrected IVIVE is the
fu_mic correction recovering the systematically under-predicted lipophilic
bases (haloperidol 18.4 → 5.3, desipramine 8.7 → 6.0, chlorpromazine 7.6 → 1.9).

### The 5 train drugs with rat in-vivo CL (geometric-mean fold error)

Drugs: chlorpromazine, citalopram, haloperidol, lorazepam, oxazepam.

| method | gMFE | n |
|---|---|---|
| binding-corrected IVIVE | **1.974** | 5 |
| single-species rat allometry (exp 0.75) | 3.577 | 5 |
| train-mean floor (LOO) | 3.316 | 5 |

On the overlap where an external allometric prediction exists, the
binding-corrected arm beats single-species allometry (1.974 vs 3.577). Only 5
of the 15 drugs carry rat in-vivo CL, so the allometric comparison is reported
on that subset with its own n rather than extrapolated to the full set.

## Scope and honesty notes

- These are TRAIN leave-one-drug-out comparisons, not held-out; no
  pre-registration seal is required and none is claimed.
- Allometry rests on n=5; it is a genuine external method but a thin sample, and
  is reported as such.
- The uncorrected well-stirred IVIVE is the project's own frozen P29.2 arm; it
  doubles as the standard published method because it *is* the textbook
  well-stirred model without the authors' refinement. It is labelled as an
  ablation-style comparator, not an independent third-party implementation.
