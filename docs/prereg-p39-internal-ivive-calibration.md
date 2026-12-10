# P-39 pre-registration: the internal-lake IVIVE calibration reference set, gated by exchangeability

Status: pre-registered. Written 2026-12-10, BEFORE any IVIVE fold-error or truth
clearance is read for an internal-set compound. Owner: neurocascade. Executes the
follow-up that P-38 named and deferred (`docs/prereg-p38-broad-ivive-calibration.md`
section 6, "Follow-up not run here"). It inherits P-37 section 5's claim-licensing
rule verbatim and reuses the P-38 machinery, changing exactly one thing.

## 0. Why this exists, and what it may and may not conclude

P-38 reached an honest negative: a broad reference set whose in-vitro inputs came
from the single documented TDC AstraZeneca assay basis (microsome and hepatocyte
CLint, PPBR fu) was not exchangeable with the CNS clearance arm by the
pre-committed gate (the 90% bootstrap CI of the median fold-error difference ran
to -0.465, past the -0.30 margin), so the CNS set stayed at n=15.

P-38 deferred one lever: its in-vitro CLint and fu could instead be drawn from
the datalake's own internal `core.pk_measurement` in-vitro parameters
(`CLint_microsomal`, `CLint_hepatocyte`, `fu`), which are ChEMBL-aggregated across
many assays rather than a single documented source. That internal source co-keys
to a larger set (measured at 83 parent compounds on the same assay-range basis
P-38 used, versus P-38's 65), and it reaches compounds the TDC AZ sets do not. It
also replaces one documented assay basis with a heterogeneous aggregate, which is
precisely why P-38 held it back: it reopens the exchangeability question on a new
axis (assay heterogeneity) rather than settling it. This pre-registration runs
that lever under the identical gate, so the only variable that changes from P-38
is the in-vitro input source.

This study will conclude exactly one of two things, by a rule fixed below before
any result is seen:

- If the internal set's IVIVE log-fold-error distribution is statistically
  consistent with the CNS set's by the pre-committed gate, the internal
  additions are licensed to calibrate the CNS arm, bands are recomputed at the
  larger n, and coverage is graded under P-37 section 5.
- If it is not consistent, the reported conclusion is that the internal
  ChEMBL-aggregated IVIVE data cannot calibrate the CNS clearance arm, the CNS
  set stays at n=15, and the "honest interval under substantial uncertainty;
  coverage not yet demonstrated" state stands. That negative is a result, not a
  failure, and it is reported in full.

Nothing here edits the frozen CNS split (`benchmark/split.json`, sha256-pinned)
or the frozen CNS conformal set (n=15). The internal set is a separate,
separately sealed reference set.

## 1. Data source (fixed; the one change from P-38)

All three quantities come from `/root/datalake/lake.duckdb`, joined on ChEMBL
molecule ID (exact; no SMILES canonicalization).

- **Human systemic clearance (truth CL): identical to P-38.** `core.pk_measurement`
  rows with `species = 'human'`, `standard_type = 'CL'`, `parameter = 'CL'`,
  `in_vitro_or_predicted = false`, `assay_type = 'A'`, `plausible = true`,
  `relation = '='`, `value > 0`, units `mL.min-1.kg-1`. Multiple rows per compound
  are aggregated by geometric mean after salt/parent collapse (section 2).
- **In-vitro human liver CLint (the change):** `core.pk_measurement` rows with
  `species = 'human'`, `in_vitro_or_predicted = true`, and
  `parameter IN ('CLint_microsomal', 'CLint_hepatocyte')`, value in units
  `mL.min-1.g-1` (verified as the stored unit for these parameters; numerically
  the same basis as the TDC AZ microsomal input P-38 used). Microsomal and
  hepatocyte rows are carried separately per compound; the arm's existing
  per-matrix well-stirred path decides which it consumes.
- **Human plasma unbound fraction (fu) (the change):** `core.pk_measurement` rows
  with `species = 'human'` and `parameter = 'fu'`, value stored directly as a 0-1
  fraction (no percent-bound conversion, unlike the TDC PPBR route P-38 used).

The TDC AstraZeneca sets (`tdc_clearance_microsome_az`, `tdc_clearance_hepatocyte_az`,
`tdc_ppbr_az`) are NOT the in-vitro source in this pass; they were P-38's source
and P-38 is the comparison, not a component. `PPB` (the percent-bound internal
parameter) is not used; `fu` is taken directly to avoid a second conversion path.

## 2. Inclusion rule (outcome-independent, fixed before truth is read)

Identical in form to P-38 section 2, applied to the internal source. A parent
ChEMBL compound enters the internal reference set if and only if, after
canonicalization, it has ALL THREE:

1. a human systemic CL from the section-1 truth predicate, aggregated value
   **<= 1.5 x Q_h = 31.05 mL.min-1.kg-1** (Q_h = 20.7, `PKConstants.q_h_ml_min_kg`);
2. an in-vitro human liver CLint from at least one of `CLint_microsomal` or
   `CLint_hepatocyte`, with aggregated value strictly inside **3 < CLint < 150**
   (the same reporting-range window P-38 applied to the TDC Y values, which
   excludes near-zero and extreme ChEMBL-aggregated outliers on the same basis);
3. a human fu with 0 < fu < 1.

Canonicalization, applied identically to every compound and to both groups, and
identical to P-38:

- Salts and parents are collapsed to the parent ChEMBL ID via
  `core.compound` -> `core.compound_parent` -> `core.compound` before aggregation.
- CL rows aggregate by geometric mean of the `plausible = true`, `relation = '='`
  rows.
- CLint rows aggregate by arithmetic mean of the in-range rows per parent per
  matrix, and fu rows by arithmetic mean per parent, matching P-38's aggregation
  (`avg`) exactly so that only the data source differs.
- The permanent enzyme-route exclusions the arm already enforces are respected:
  ziprasidone (aldehyde-oxidase cleared) is excluded by identity, as in the P-37
  addendum, regardless of what the internal query returns for it.

**Disjoint comparison groups (the one deliberate design improvement over P-38).**
Eight of the internal compounds are also among the 15 CNS calibration drugs. A
compound cannot sit in both arms of a two-sample test, because the same molecule
scored two ways is not an independent observation. The internal comparison group
is therefore the internal reference set with the 15 CNS parent ChEMBL IDs removed.
This is decided by molecular identity, fixed here before any residual is read, and
cannot be steered by where a fold error lands. It also matches what a licence
would actually pool: the CNS incumbents plus the internal compounds that are not
already incumbents. Expected internal comparison group size, from the datalake
characterization (a prior, not a target): about 75 parents under the 3 < CLint < 150
filter. The final sealed count is whatever the frozen query returns.

The CNS set's existing n=15 members are re-passed through the identical cap and
estimator; any that fail the cap would be flagged (none are expected to).

## 3. The IVIVE estimator (reused unchanged, identical to P-38)

The internal set is scored through the arm's existing well-stirred implementation
(`benchmark/human_pk_translation.py::_ivive_cl`) with the same `PKConstants`, the
same per-matrix path, and no changed scaling constant, binding correction, or
well-stirred term. The internal compounds are supplied as in-memory ADME records
in the exact schema the arm reads; the CNS 15 are scored from their real records,
and the script re-checks that this reproduces the frozen CNS residual quantiles in
`conformal_bands.json` exactly, as in P-38, proving faithful reuse. This identity
of estimator is the precondition for the section-4 test to mean anything.

The per-compound IVIVE error metric is the signed log10 fold error
e = log10(CL_predicted / CL_observed).

## 4. The exchangeability gate (the pre-committed decision, identical to P-38)

Two groups of signed log10 fold errors are formed with the section-3 estimator:

- **CNS group:** the n=15 frozen CNS calibration drugs.
- **Internal group:** the sealed internal comparison set from section 2 (the
  internal reference set minus the 15 CNS parents).

Three statistics, each with its fixed threshold:

1. **Two-sample Kolmogorov-Smirnov**, alpha = 0.05.
2. **Mann-Whitney U** (two-sided), alpha = 0.05.
3. **Median shift with a bounded equivalence margin.** The difference in group
   medians of e, with a 90% bootstrap confidence interval (10,000 resamples,
   fixed seed 20261211). The pre-committed equivalence margin is +/- 0.30 log10
   units (a 2-fold band), the conventional IVIVE clearance accuracy bar, the same
   margin P-38 used.

**License rule, fixed before any statistic is computed:** the internal additions
are licensed to calibrate the CNS arm only if ALL THREE hold:

- KS p >= 0.05, AND
- Mann-Whitney p >= 0.05, AND
- the 90% bootstrap CI of the median fold-error difference lies entirely within
  +/- 0.30 log10.

The conjunction is deliberate and identical to P-38: two "absence of evidence of a
difference" tests, which have limited power, paired with a positive equivalence
condition that requires the observed central difference to be small, not merely
non-significant. Any one failing refuses the license. A refusal is reported as a
refusal; the internal set is not pruned, re-weighted, re-ranged, or re-tested to
try to pass.

## 5. If licensed: band recomputation and claim grading (inherits P-37 section 5)

Only if section 4 grants the license:

1. The pooled calibration set (CNS n=15 plus the internal comparison set) is
   sealed (sha256) before any band is recomputed. Because the internal values are
   machine-extracted deterministically from the pre-registered section-1 query
   rather than hand-sourced per compound, the reproducibility discipline is the
   fixed query plus the seal, and the P-38 legs were independently reproduced as a
   cross-check before this pass.
2. Split-conformal bands are recomputed at the arm's fixed levels (0.80, 0.95) on
   the pooled residuals via `benchmark/conformal.py`, unchanged. If the pooled n
   reaches 19 the 0.95 band becomes finite for the first time; reported as a
   consequence, not engineered.
3. Coverage on the CNS compounds is graded under the P-37 section-5
   claim-licensing rule verbatim: a band is "calibrated at >= L" only if the
   Clopper-Pearson 95% CI lower bound on realised CNS coverage is >= L; an
   unbounded band never counts as covering; below the bar the only permitted
   description is "honest interval under substantial uncertainty; coverage not yet
   demonstrated". No level is added, widened, or dropped after seeing truth.
4. The frozen CNS held-out set (P-37) is not re-scored here.

## 6. Stated limitations, recorded in advance

- **Heterogeneous in-vitro assay basis (the central new risk).** Unlike P-38's
  single documented TDC AZ source, the internal `CLint_microsomal` and
  `CLint_hepatocyte` values are aggregated across many ChEMBL in-vitro assays of
  mixed protocol and quality. This heterogeneity is a possible cause of a failed
  gate independent of the biology, and the exchangeability gate is the mechanism
  designed to catch it. If the gate fails, this assay-heterogeneity reading is
  reported alongside the biological one rather than assumed away.
- **Truth-provenance asymmetry, unchanged from P-38.** The CNS n=15 truths were
  hand-curated from primary IV literature; the internal-set truths are the same
  ChEMBL-aggregated `core.pk_measurement` CL values P-38 used. This asymmetry is a
  possible cause of a failed gate on its own.
- **CLint aggregation over wide-range ChEMBL values.** `CLint_microsomal` spans
  many orders of magnitude including non-physical negatives; the 3 < CLint < 150
  window excludes those on the same basis as P-38's TDC range filter, but the
  surviving values are still arithmetic means of heterogeneous assays and are
  reported as such.
- **Further follow-up.** If this gate also fails, the structural conclusion of the
  P-37/P-38/P-39 arc is that the CNS clearance arm cannot be calibrated to a
  demonstrated coverage level from currently available public and internal IVIVE
  data; any future attempt would need a different calibration target or
  prospectively generated matched data, which is out of scope here.

## 7. Analysis artifact

The extraction, sealing, IVIVE scoring, exchangeability statistics, and (if
licensed) band recomputation are implemented in
`scripts/p39_internal_ivive_calibration.py`, run with `python3 -I`, reading the
datalake read-only. The script writes the sealed set hash, the three gate
statistics with their thresholds, the license decision, and (if licensed) the
recomputed bands and CNS coverage with Clopper-Pearson intervals. It does not
modify `benchmark/split.json` or the frozen CNS conformal set, and never calls
`conformal.freeze()`. The reported outcome, positive or negative, is appended to
the validation ledger under a new row. Result: `results/P39.json`.
