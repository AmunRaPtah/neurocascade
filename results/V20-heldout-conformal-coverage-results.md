# Results: V20 held-out conformal coverage

Prereg: `docs/prereg/V20-heldout-conformal-coverage.md` (sealed 2026-12-17
10:06:45Z, sha256 14aca5710013adc4, BEFORE this scoring). Scored 2026-12-17.
Command: `conformal.heldout_coverage()` against the frozen
`conformal_bands.json`. No band recalibrated.

## Held-out coverage, covered / n (rate), at 80% and 95%

| Quantity | n | 80% | 95% | partition |
|---|---|---|---|---|
| human_cl_ivive | 5 | 4/5 (0.800) | 5/5 (1.000) | P28.1 held-out vs P28.1-train band |
| human_cl_v2_train_mean | 24 | 18/24 (0.750) | 22/24 (0.917) | v2 held-out vs v2-train band |
| human_vss_v2_train_mean | 26 | 16/26 (0.615) | 22/26 (0.846) | v2 held-out vs v2-train band |
| effect:eps | 14 | 13/14 (0.929) | 14/14 (1.000) | P28.1 held-out |
| effect:sedation | 17 | 15/17 (0.882) | 16/17 (0.941) | P28.1 held-out |
| effect:weight_gain | 15 | 13/15 (0.867) | 15/15 (1.000) | P28.1 held-out |
| effect:anticholinergic | 16 | 14/16 (0.875) | 16/16 (1.000) | P28.1 held-out |
| effect:orthostasis | 15 | 12/15 (0.800) | 15/15 (1.000) | P28.1 held-out |
| effect:sexual_dysfunction | 12 | 12/12 (1.000) | 12/12 (1.000) | P28.1 held-out |
| effect:seizure | 14 | 14/14 (1.000) | 14/14 (1.000) | P28.1 held-out |

Unbanded / pending (unchanged, as pre-registered): human_vss_ivive
searched-and-empty (P29.2 Vss n=0); target_engagement_dose pending (P29.3 n=0);
occupancy pending (P29.4 n=0).

## Reading

Held-out coverage sits at or above the nominal level for every quantity at 95%
except human_vss_v2_train_mean (0.846, 22/26). At 80% most quantities are at or
above nominal; the clear exception is human_vss_v2_train_mean (0.615, 16/26),
which materially UNDER-covers out of sample, and human_cl_v2_train_mean is
slightly below (0.750). Recorded honestly: the Vss train-mean band is the
weakest of the set out of sample. The CL IVIVE band (4/5, 5/5) and the effect
label sets track their nominal levels on held-out drugs.

## Leak control (verified before sealing)
Each quantity was scored on the SAME partition its band was calibrated on, and
both partitions are internally disjoint (P28.1 train 130 / held-out 55, no
overlap; v2 train 267 / held-out 67, no overlap). No scored drug appears in its
own band's calibration set. The three drugs that are P28.1-held-out but v2-train
(alprazolam, diazepam, imipramine) are scored only by the IVIVE path, never by
the v2-mean path.

## Caveats
- Small n on several effects (12 to 17) cannot establish calibration; these are
  descriptive.
- The held-out truth values are published in plaintext in the public repository
  (`src/neurocascade/benchmark/truth/*.json`, each held-out drug tagged
  `"split": "heldout"`). This evaluation is valid because the prereg was sealed
  before scoring and the bands were frozen 2026-10-25, independently of and
  before this scoring; but the set is no longer blind to any party that retrains
  on the public repo. Disclosed, not hidden.
