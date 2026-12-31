# F2 Train-Only IVIVE Expansion and Bounded 95% Conformal Calibration

_Generated programmatically by `neurocascade.benchmark.f2_ivive_expansion.render_f2_train_report()`. Strictly train-only: excludes both `P28.1 held-out` and `v2 held-out` splits. Frozen P29.2, P29.6, and V20 bands are untouched; no held-out drug is scored._

## Tier A — Pure ChEMBL HLM + ChEMBL fu (same provenance class as P29.2/P29.6, zero Palacharla circularity)

| Stratum | n | Uncorrected GMFE (w2 / med log10) | fu_mic-only GMFE (w2 / med log10) | Binding-corrected GMFE (w2 / med log10) | Train-mean LOO GMFE |
|---|---:|---|---|---|---:|
| All drugs | 22 | 2.641 (45% / -0.330) | 1.971 (73% / -0.172) | 1.911 (77% / -0.154) | 2.477 |
| Bases (lipophilic-base class) | 18 | 3.029 (33% / -0.392) | 2.111 (67% / -0.187) | 2.033 (72% / -0.166) | 1.813 |
| Non-bases (neutrals + acids) | 4 | 1.424 (100% / -0.150) | 1.446 (100% / -0.055) | 1.446 (100% / -0.055) | 2.717 |
| Within hepatic Q_H ceiling (CL_obs <= 20.7) | 21 | 2.439 (48% / -0.308) | 1.806 (76% / -0.161) | 1.749 (81% / -0.146) | 2.388 |

### Finite-sample split-conformal bands (Lei et al. 2018)

| Arm | n | 80% fold band (LODO cov / unbounded) | 95% fold band (LODO cov / unbounded) |
|---|---:|---|---|
| Uncorrected IVIVE | 22 | x/ 7.55 (18/22, 0 unb) | x/ 18.36 (21/22, 0 unb) |
| Binding-corrected IVIVE | 22 | x/ 3.85 (18/22, 0 unb) | x/ 12.24 (21/22, 0 unb) |

## Tier B — All-sources opt-in (ChEMBL + Palacharla 2025 P28-train + DruMAP NIBIOHN acids; circularity disclosed)

| Stratum | n | Uncorrected GMFE (w2 / med log10) | fu_mic-only GMFE (w2 / med log10) | Binding-corrected GMFE (w2 / med log10) | Train-mean LOO GMFE |
|---|---:|---|---|---|---:|
| All drugs | 26 | 3.935 (38% / -0.392) | 2.716 (65% / -0.184) | 2.583 (65% / -0.172) | 2.628 |
| Bases (lipophilic-base class) | 20 | 3.421 (30% / -0.441) | 2.121 (65% / -0.187) | 2.110 (65% / -0.166) | 1.997 |
| Non-bases (neutrals + acids) | 6 | 6.278 (67% / -0.274) | 6.191 (67% / -0.172) | 5.076 (67% / -0.172) | 3.023 |
| Within hepatic Q_H ceiling (CL_obs <= 20.7) | 25 | 3.740 (40% / -0.365) | 2.557 (68% / -0.182) | 2.428 (68% / -0.161) | 2.540 |

### Finite-sample split-conformal bands (Lei et al. 2018)

| Arm | n | 80% fold band (LODO cov / unbounded) | 95% fold band (LODO cov / unbounded) |
|---|---:|---|---|
| Uncorrected IVIVE | 26 | x/ 14.05 (21/26, 0 unb) | x/ 180.83 (25/26, 0 unb) |
| Binding-corrected IVIVE | 26 | x/ 5.32 (21/26, 0 unb) | x/ 92.58 (25/26, 0 unb) |

## Per-drug breakdown (Tier B, n=26, train-only)

| Drug | Source | Class | Obs CL | Uncorr CL (fold) | Binding-corr CL (fold) | Note |
|---|---|---|---:|---|---|---|
| aripiprazole | p29.7_palacharla | base | 0.83 | 0.05 (18.00x) | 3.16 (3.81x) |  |
| caffeine | v2_chembl | neutral | 1.40 | 1.52 (1.09x) | 1.58 (1.13x) |  |
| carvedilol | v2_chembl | base | 7.80 | 3.37 (2.32x) | 5.09 (1.53x) |  |
| chlordiazepoxide | p29.6_chembl | neutral | 0.37 | 0.20 (1.90x) | 0.24 (1.52x) |  |
| chlorpromazine | p29.6_chembl | base | 10.15 | 1.34 (7.55x) | 5.49 (1.85x) |  |
| citalopram | p29.6_chembl | base | 4.65 | 4.75 (1.02x) | 7.08 (1.52x) |  |
| clomipramine | p29.6_chembl | base | 8.20 | 6.97 (1.18x) | 12.90 (1.57x) |  |
| clozapine | p29.6_chembl | base | 2.50 | 0.69 (3.64x) | 1.26 (1.99x) |  |
| desipramine | p29.6_chembl | base | 11.00 | 1.26 (8.71x) | 1.85 (5.95x) |  |
| doxepin | p29.7_palacharla | base | 14.00 | 2.42 (5.79x) | 6.16 (2.27x) |  |
| entacapone | v2_drumap_nibiohn | acid | 11.85 | 0.07 (180.83x) | 0.13 (92.58x) |  |
| haloperidol | p29.6_chembl | base | 9.80 | 0.53 (18.36x) | 1.84 (5.32x) |  |
| ketamine | v2_chembl | base | 19.00 | 16.38 (1.16x) | 17.06 (1.11x) |  |
| lorazepam | p29.6_chembl | neutral | 1.00 | 0.54 (1.86x) | 0.69 (1.45x) |  |
| maprotiline | p29.6_chembl | base | 14.00 | 2.82 (4.96x) | 5.61 (2.50x) |  |
| midazolam | v2_chembl | neutral | 5.30 | 4.96 (1.07x) | 9.33 (1.76x) |  |
| mirtazapine | p29.6_chembl | base | 8.00 | 1.83 (4.38x) | 2.08 (3.85x) |  |
| promazine | p29.6_chembl | base | 14.00 | 6.23 (2.25x) | 10.56 (1.33x) |  |
| propafenone | v2_chembl | base | 12.40 | 6.60 (1.88x) | 8.02 (1.55x) |  |
| risperidone | p29.6_chembl | base | 5.40 | 1.86 (2.90x) | 3.86 (1.40x) |  |
| tacrine | v2_chembl | base | 56.00 | 3.98 (14.05x) | 4.57 (12.24x) | CL_obs > Q_H (20.7) |
| tolcapone | v2_drumap_nibiohn | acid | 1.90 | 0.02 (82.30x) | 0.04 (42.26x) |  |
| tolterodine | v2_chembl | base | 8.40 | 4.13 (2.03x) | 15.03 (1.79x) |  |
| trazodone | p29.6_chembl | base | 1.40 | 1.22 (1.15x) | 1.37 (1.02x) |  |
| trimipramine | p29.6_chembl | base | 16.00 | 11.26 (1.42x) | 14.95 (1.07x) |  |
| verapamil | v2_chembl | base | 18.00 | 6.86 (2.63x) | 16.08 (1.12x) |  |
