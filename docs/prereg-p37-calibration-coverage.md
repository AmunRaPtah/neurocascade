# P-37 pre-registration: calibration-coverage of the human-clearance conformal bands

Status: pre-registered. Written 2026-12-10, before any new held-out compound is
scored. Owner: neurocascade. Analysis code: `scripts/p37_calibration_coverage.py`.

## 0. Why this exists

Xinjian Zhu's review (2026-12-10) named the single sharpest credibility limit of
the human-clearance arm:

> "with only around 15 calibration drugs, I would regard the clearance intervals
> as an honest description of substantial uncertainty, not yet strong evidence
> that the uncertainty is reliably calibrated for other compounds or mechanisms."

He is correct, and the arm currently has no artifact that quantifies the gap. An
honest wide interval and a calibrated interval are different claims. This study
fixes, in advance, the metric and the decision rule that separate them, so that
no later result can be graded against a threshold chosen after the fact.

This pre-registration binds future scoring. The present coverage counts (section
3) are already-public validation outcomes, so quantifying them with a confidence
interval is deterministic post-hoc arithmetic and is reported now. What is
pre-registered is the rule for licensing any calibration CLAIM, and the handling
of any future held-out compound added to the set.

## 1. Question

For the split-conformal prediction bands reported by the human-clearance arm
(`benchmark/conformal.py`, levels 0.80 and 0.95), is the realised coverage on a
true held-out compound set statistically consistent with the nominal level, and
how many scored compounds are required before that question can be answered
rather than merely estimated?

## 2. Metric and estimator (fixed in advance)

- **Primary metric:** empirical coverage = (compounds whose measured human CL
  falls inside the reported band) / (compounds scored), computed separately at
  each nominal level and for each evaluation mode (true held-out; leave-one-
  drug-out).
- **Uncertainty estimator:** the exact Clopper-Pearson two-sided 95% confidence
  interval on that proportion. Clopper-Pearson is chosen over Wald or Wilson
  because the counts are tiny and at or near the boundary (k = n happens), where
  only an exact interval is honest. No continuity correction. Implemented via the
  Beta-quantile identity in `clopper_pearson()`.
- **A band counts as covering a compound** iff its measured truth value lies in
  the closed reported interval. A band that is unbounded above (section 4) counts
  as covering trivially and is therefore excluded from any coverage claim, not
  scored as a success.

## 3. Current state, quantified (post-hoc on public counts)

Computed by `scripts/p37_calibration_coverage.py` on the already-recorded counts
(ledger row V17 for held-out; the conformal LODO pass for leave-one-drug-out):

| mode | level | covered / scored | point | 95% CI (Clopper-Pearson) | lower bound clears nominal? |
|---|---|---|---|---|---|
| true held-out | 0.80 | 4 / 5 | 0.80 | [0.284, 0.995] | no |
| true held-out | 0.95 | 5 / 5 | 1.00 | [0.478, 1.000] | no |
| leave-one-drug-out | 0.80 | 12 / 15 | 0.80 | [0.519, 0.957] | no |

The point estimates look reassuring and the intervals are honest, but not one of
the three has a CI lower bound that reaches its nominal level. At n = 5 even a
perfect 5/5 is consistent with true coverage as low as 48%. This is exactly the
state Zhu described, now with a number on it.

## 4. The unbounded-band threshold (fixed fact, not a choice)

A split-conformal band at level L uses the residual at rank `ceil((n+1)*L)`. When
that rank exceeds n there is no finite calibration residual to use and the band
extends to +inf. Consequences, from `band_is_finite()`:

- The **0.80** band is finite for n >= 4.
- The **0.95** band is finite only for **n >= 19**. At the present n = 15 the 95%
  human-CL band is unbounded above, so the "5/5 covered at 95%" line in section 3
  reflects the LODO/ held-out arm's finite-band compounds only; a 95% claim on the
  IVIVE calibration set cannot be made at all until the set reaches n = 19.

This is reported, never hidden: a 95% interval that is honestly [x, +inf) is the
model refusing to invent an upper bound it has no data for.

## 5. Decision rule for any FUTURE held-out scoring (the pre-registered commitment)

Before a single new compound is scored, the following are fixed:

1. **Seal before scoring.** Any held-out or calibration-expansion set is frozen
   and hashed (the existing sha256 split-pin mechanism, `benchmark/split.json` /
   `benchmark/__init__.py`) before its truth values are read. Every scoring pass
   is a logged `peek` against that sealed set; the set is never silently grown
   after a result is seen.
2. **Claim-licensing thresholds (one-sided, from the CI lower bound):**
   - A band may be described as **"calibrated at >= L"** for a level L only if the
     Clopper-Pearson 95% CI lower bound on realised coverage is **>= L**.
   - A band may be described as **"consistent with its nominal level"** (the
     weaker claim) only if the nominal level lies inside the 95% CI AND the band
     is finite (section 4).
   - Below either bar, the only permitted description is **"honest interval under
     substantial uncertainty; coverage not yet demonstrated"**, which is the
     current state for all three rows in section 3.
3. **No threshold tuning.** The nominal levels stay (0.80, 0.95) as fixed in
   `benchmark/conformal.py`. We do not add a level, widen a band, or drop a
   compound after seeing where truth fell.
4. **Sample-size targets (pre-committed, from `n_all_covered()`):** to license a
   "calibrated at >= L" claim in the best case where every scored compound is
   covered (k = n), the scored count must reach:
   - >= 0.70: n = 11
   - >= 0.80: n = 17
   - >= 0.85: n = 23
   - >= 0.90: n = 36
   Any coverage miss raises these. These are the minimum scored-compound counts
   the calibration-set expansion (below) is aiming at, not a promise the data
   will clear them.

## 6. Calibration-set expansion: scope, not a result

The expansion that would move n from 15 toward 17-plus is scoped here and
executed separately, under the seal discipline of section 5. It is NOT run as
part of this pre-registration.

- **Headroom already in the benchmark:** 21 training drugs carry a CLint value;
  15 pass IVIVE input-eligibility today. The roughly 6 that are filtered are held
  out by matrix / enzyme-route constraints (for example aldehyde-oxidase
  substrates, non-hepatic-microsome matrices). Relaxing that filter is a
  scientific decision, not a data-entry one: it changes what the arm claims to
  model, so any relaxation is its own pre-registered change with its own gate.
- **Held-out headroom:** 17 held-out drugs have a human-CL truth value but only 5
  carry a CLint input compatible with the validated IVIVE arm. Closing that gap
  means sourcing compatible CLint inputs for drugs already in the split, which is
  input-sourcing under provenance discipline, not model change.
- **External path:** `/root/datalake/lake.duckdb` with `scripts/v3_dataset.py` is
  the v3 expansion route and stays behind the `go_verdict` gate; nothing from it
  enters the calibration set without a seal.

Success criterion for the expansion phase (pre-committed): reach a scored count
and coverage whose Clopper-Pearson lower bound clears at least the 0.70 bar
(n >= 11, the first honestly reportable "calibrated at >=" claim), with the
finite-band threshold (n >= 19) as the target for making any 95% claim at all.

## 7. What this study will and will not conclude

It will state, with a CI, how well-calibrated the bands are on whatever compounds
are honestly scored, and how many more are needed to say more. It will not
upgrade "honest" to "calibrated" on the strength of a point estimate, and it will
not present an unbounded band as a coverage success. If the data do not clear the
pre-registered bars, the reported conclusion is that they do not.
