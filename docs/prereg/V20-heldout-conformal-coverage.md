# Pre-registration: V20 held-out conformal coverage (P30.3 frozen bands)

Sealed 2026-12-17, BEFORE any held-out coverage count was computed.

## Question
What is the empirical coverage of the FROZEN P30.3 split-conformal bands
(`src/neurocascade/benchmark/conformal_bands.json`) when evaluated on the
held-out drugs this checkout holds truth for, for each banded quantity the
product returns? This is the held-out counterpart of the LODO (train) coverage
already recorded in ledger row V20; it is an audit, not a model fit.

## Procedure (fixed)
Run `conformal.heldout_coverage()` once against the frozen bands. No band is
recalibrated, refit, or retuned. The bands were frozen on 2026-10-25 from
train/LODO residuals only (`calibrate()`: "Reads no held-out row").

## Quantities scored and their held-out partition (fixed before analysis)
- `human_cl_ivive`: P28.1 held-out drugs with human CL truth, against the band
  calibrated on P28.1 train (n_cal=15). Verified disjoint: P28.1 train and
  held-out share no drug.
- `human_cl_v2_train_mean`, `human_vss_v2_train_mean`: scored over the v2
  partition's OWN held-out set (`_heldout_v2_mean` reads `v2_partition()[1]`),
  against the band calibrated on v2 train. Verified disjoint: v2 train (n=267)
  and v2 held-out (n=67) share no drug.
- `effect_probability:{eps,sedation,weight_gain,sexual_dysfunction,
  anticholinergic,orthostasis,seizure}`: P28.1 held-out drugs with an openFDA/
  SIDER label and a computable occupancy profile, against bands calibrated on
  P28.1 train. Disjoint as above.

## Leak control (verified before sealing, 2026-12-17)
Each quantity's held-out evaluation uses the SAME partition its calibration
used, and both partitions are internally disjoint, so no scored drug appears in
its own band's calibration set. A cross-partition check (v2-train calibration
drugs vs the P28.1 held-out split) does show overlap (alprazolam, diazepam,
imipramine are P28.1-held-out but v2-train); this is NOT a path
`heldout_coverage()` takes, because the v2-mean coverage scores v2-held-out
drugs only. Those three drugs are therefore scored only by the IVIVE path, not
the v2-mean path.

## Metrics (fixed)
For each quantity, at the 80% and 95% nominal levels: covered / n, and the
coverage rate. For effect label sets, "covered" = observed label lies in the
conformal label set. n per quantity is whatever truth is present; it is not
chosen.

## Pre-registered expectation and what would be informative
Coverage is expected to approximate the nominal level (0.80, 0.95). Because the
bands are finite-sample conformal with small calibration sets, some are
unbounded at 95% (already recorded for human_cl_ivive). This is a calibration
audit: there is no pass/fail success gate. MATERIAL under-coverage on held-out
drugs (far below nominal) would be recorded as evidence the bands do not
generalise out of sample, and reported honestly as such. Small n (single digits
for several effects) cannot establish calibration and will be stated as a limit.
