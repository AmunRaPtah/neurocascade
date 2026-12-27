# Pre-registration: V22 product-path held-out clearance

Sealed 2026-12-17, BEFORE any held-out product-path GMFE or coverage was computed.

## Question
Running the full product path end to end from each P28.1 HELD-OUT drug's
preclinical package only (`package_from_benchmark`: binding panel + ADME record,
no truth), what is the held-out clearance GMFE and the frozen-band coverage over
the held-out drugs this checkout holds CL truth for? This confirms the wired
product is "as good as its parts"; it is not a new model.

## Procedure (fixed)
Run `compound.score_clearance(load_split()['heldout'])` once. Nothing is refit
or retuned. CL bands are the frozen P30.3 bands.

## Held-out drugs scored (fixed before analysis)
Exactly the P28.1 held-out drugs with human IV CL truth present in this sandbox.
Drugs without CL truth are recorded as `missing_truth`; drugs refused for a
missing core input are recorded as refusals. n is whatever truth is present; it
is not chosen.

## Metrics (fixed)
1. n_scored out of sample, and GMFE of the product-path CL vs truth over them.
2. 80% and 95% frozen-band coverage over the scored drugs.
3. Per-drug path provenance: for each scored drug, whether its CL came from the
   P29.2 IVIVE/allometry arm or the v2 train-mean fallback, plus its band status.

## Leak control (verified before sealing, 2026-12-17)
The IVIVE arm is calibrated on P28.1 train, disjoint from the P28.1 held-out
drugs scored here, so IVIVE-path drugs are clean. RESIDUAL WATCH-POINT recorded
in advance: if a held-out drug that is also a v2-TRAIN member (alprazolam,
diazepam, imipramine are P28.1-held-out but v2-train) falls back to the v2
train-mean POINT, that point's mean includes the drug's own truth (1 of 267,
diluted), a mild train-on-test contamination. Per the pre-registered metric 3,
every such drug will be identified by path and FLAGGED; the headline held-out
GMFE will be reported for the IVIVE-path (clean) drugs, with the train-mean
fallback drugs reported separately and labelled contaminated, never merged
silently into the clean figure.

## Pre-registered expectation and what would be informative
The held-out product-path GMFE is expected to be comparable to the IVIVE train/
LODO GMFE already recorded (~3.09), since the IVIVE path fits nothing per drug.
A materially worse held-out GMFE, or band coverage far below nominal, would be
recorded honestly as a limit of the product. This is descriptive, directional
evidence of correct wiring and of how good the parts are; small n cannot
establish significance, which is stated as a limit.
