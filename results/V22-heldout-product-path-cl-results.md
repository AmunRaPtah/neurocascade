# Results: V22 product-path held-out clearance

Prereg: `docs/prereg/V22-heldout-product-path-cl.md` (sealed 2026-12-17
10:06:58Z, sha256 99b5bfc9cff36e15, BEFORE this scoring). Scored 2026-12-17.
Command: `compound.score_clearance(load_split()['heldout'])`. Nothing refit; CL
bands are the frozen P30.3 bands.

## Held-out product-path clearance, by band

| Band | n | GMFE | 80% covered | 95% covered | status |
|---|---|---|---|---|---|
| human_cl_ivive | 5 | 3.420 | 4/5 | 5/5 | OUT OF SAMPLE (clean) |
| human_cl_v2_train_mean | 2 | 1.556 | 2/2 | 2/2 | IN SAMPLE (contaminated, flagged) |

- IVIVE-path drugs (clean): alprazolam, diazepam, imipramine, nomifensine,
  venlafaxine.
- Train-mean-fallback drugs: nortriptyline, ziprasidone. BOTH are v2-train
  members, so their train-mean point includes their own CL. Flagged in_sample
  and reported separately per the pre-registered metric 3; NOT merged into the
  clean figure.
- n_scored 7, n_out_of_sample 5. missing_truth 0. no_cl_truth 7 (escitalopram,
  fluoxetine, fluphenazine, milnacipran, navacaprant, verucerfont, vilazodone).
  Refused for a missing core input: 41 of the 55 held-out drugs.

## Headline (clean)
The product path, run end to end from the preclinical package only, scores
held-out clearance via the IVIVE arm at **GMFE 3.420 over 5 out-of-sample
drugs**, with the frozen 80% band covering 4/5 and the 95% band 5/5. This value
equals the F1 frozen (uncorrected) IVIVE arm's GMFE of 3.420 over the same 5
drugs, confirming the product wiring reproduces the component and adds no new
fit. The two train-mean-fallback drugs (GMFE 1.556) are contaminated and are not
part of this figure.

## Reading
This confirms the product runs end to end and is exactly as good as its weakest
scored part (the P29.2 IVIVE arm, GMFE ~3.4 held-out). It is not a new model:
the IVIVE rows equal the no-fit component. 41 of 55 held-out drugs are refused
for a missing core input, which is the framework behaving as designed (it
abstains rather than guesses). Provenance on every output remains "not
validated: P34 returned no verdict".

## Caveats
- n=5 clean out-of-sample drugs cannot establish significance; descriptive only.
- Dose, occupancy-time, half-life and oral exposure return `pending` with no
  number by construction (P29.3 / P29.4 searched-and-empty), so CL is the only
  product-path held-out number that exists.
- Held-out truth is published in the public repo (see V20 results caveat); valid
  here because prereg preceded scoring and models were frozen first, but the set
  is not blind to a party retraining on the public repo. Disclosed.
