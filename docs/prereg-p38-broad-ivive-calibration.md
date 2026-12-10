# P-38 pre-registration: a broad (non-CNS) IVIVE calibration reference set, gated by exchangeability

Status: pre-registered. Written 2026-12-10, BEFORE any IVIVE fold-error or
truth clearance is read for a broad-set compound. Owner: neurocascade. Follows
and does not supersede P-37 (`docs/prereg-p37-calibration-coverage.md` and its
addendum `docs/prereg-p37-addendum-expansion-set.md`); it inherits P-37 section
5's claim-licensing rule verbatim.

## 0. Why this exists, and what it may and may not conclude

P-37's addendum reached an honest negative result: the CNS drugs that carry a
valid in-vitro CLint input are overwhelmingly oral-only, so the human IV
systemic clearance the calibration truth requires does not exist in the public
literature for them. Literature sourcing alone cannot move the CNS calibration
set past n=15. The addendum named two forward routes; this pre-registration
executes route (b): widen the calibration set beyond the CNS oral-only class to
compounds that carry a measured human systemic clearance, an in-vitro human
liver CLint, and a human plasma unbound fraction, drawn from the local datalake.

Widening the calibration set trades the small-n problem for an **exchangeability**
problem, and that trade is the entire subject of this study. Split-conformal
coverage is only guaranteed when the calibration set is exchangeable with the
compounds the band scores. The human-clearance arm scores CNS drugs. A
calibration set of mostly non-CNS compounds may sit in a different IVIVE-error
regime (different enzyme routes, protein-binding ranges, lipophilicity, and a
different truth-value provenance), and if it does, a band calibrated on it is
miscalibrated for CNS no matter how large n becomes. A larger but
non-exchangeable set is worse than an honest small one, because it manufactures
false confidence. Reaching n >= 19 (the finite-95%-band threshold) is therefore
necessary but not sufficient.

This study will conclude exactly one of two things, by a rule fixed below before
any result is seen:

- If the broad set's IVIVE log-fold-error distribution is statistically
  consistent with the CNS set's by the pre-committed gate, the broad set is
  licensed to calibrate the CNS arm, bands are recomputed at the larger n, and
  coverage is graded under P-37 section 5.
- If it is not consistent, the reported conclusion is that the broad public
  IVIVE data cannot calibrate the CNS clearance arm, the CNS set stays at n=15,
  and the "honest interval under substantial uncertainty; coverage not yet
  demonstrated" state stands. That negative is a result, not a failure, and it
  is reported in full.

Nothing here edits the frozen CNS split (`benchmark/split.json`, sha256-pinned)
or the frozen CNS conformal set (n=15). The broad set is a separate, separately
sealed reference set.

## 1. Data source (fixed)

All three quantities come from `/root/datalake`, joined on ChEMBL molecule ID
(exact; no SMILES canonicalization). The sources and the exact selection
predicates are:

- **Human systemic clearance (truth CL):** `core.pk_measurement` in
  `lake.duckdb`, rows with `species = 'human'`, `standard_type = 'CL'`,
  `parameter = 'CL'`, `in_vitro_or_predicted = false`, `assay_type = 'A'`,
  `plausible = true`, `relation = '='`. Units are `mL.min-1.kg-1` (verified: the
  only unit present for this slice). Multiple rows per compound are aggregated by
  geometric mean after salt/parent collapse (see section 2).
- **In-vitro human liver CLint:** TDC AstraZeneca sets
  `tables/admet/tdc_clearance_microsome_az.parquet` (human liver microsomes) and
  `tables/admet/tdc_clearance_hepatocyte_az.parquet` (human hepatocytes), keyed
  on `Drug_ID` = ChEMBL ID, value in column `Y`. The microsomal unit is taken as
  uL.min-1.mg-1 (equivalently mL.min-1.g-1) and the hepatocyte unit as
  uL.min-1.(10^6 cells)-1, per the TDC/AstraZeneca source documentation. This
  unit assignment is NOT stored in the parquet files and is an external-document
  assumption; it is recorded here as a stated limitation (section 5) and
  re-checked against the AZ assay description before sealing.
- **Human plasma unbound fraction (fu):** `tables/admet/tdc_ppbr_az.parquet`,
  keyed on `Drug_ID` = ChEMBL ID, value `Y` = percent bound. Converted by
  fu = (100 - Y) / 100 to a 0-1 fraction.

Biogen Fang-2023 (`biogen_adme_fang2023.parquet`) is excluded: it carries no
human in-vivo CL, its HLM CLint is body-weight-scaled (mL.min-1.kg-1, not
per-mg-protein) and so is not on the same basis as the TDC microsomal input, its
human PPB is sparse (under 200 non-null), and it joins only by SMILES. Its
contribution to the 3-way intersection was measured at roughly eight compounds,
not worth the provenance mixing.

The lake's own internal `pk_measurement` CLint and fu parameters
(`CLint_microsomal`, `CLint_hepatocyte`, `fu`, `PPB`) are NOT used as the primary
CLint/fu source in this pass, to keep the broad set's in-vitro inputs on a single
documented assay basis (the TDC AZ sets). Whether the internal lake CLint/fu
would yield a larger co-keyed set is noted as a possible follow-up (section 6),
not run here.

## 2. Inclusion rule (outcome-independent, fixed before truth is read)

A ChEMBL compound enters the broad reference set if and only if, after the
canonicalization below, it has ALL THREE:

1. a human systemic CL from the section-1 predicate, with aggregated value
   **<= 1.5 x Q_h** where Q_h = 20.7 mL.min-1.kg-1 is the arm's human hepatic
   blood flow constant (`PKConstants.q_h_ml_min_kg`), i.e. CL <= 31.05
   mL.min-1.kg-1;
2. an in-vitro human liver CLint from at least one of the two TDC AZ sets, with
   `Y` strictly inside the assay's reporting range (3 < Y < 150) so that
   LOQ-clipped and ULOQ-clipped values are excluded;
3. a human fu derived from tdc_ppbr_az, with 0 < fu < 1.

Canonicalization, applied identically to every compound and to both groups:

- Salts and parents are collapsed to the parent ChEMBL ID via
  `core.compound_parent` before aggregation, so a drug and its salt are one row.
- Where a compound has multiple CL rows, the aggregate is the geometric mean of
  the `plausible = true`, `relation = '='` rows.
- Where both a microsomal and a hepatocyte CLint exist, each is carried and the
  arm's existing per-matrix well-stirred path decides which it consumes; no
  manual choice is made per compound.

The physiological cap in (1) is a property of the compound's clearance route,
not of the model's prediction: a systemic CL exceeding hepatic blood flow means
non-hepatic clearance dominates, which the hepatic well-stirred model
structurally cannot represent, so such a compound would contribute a large
fold-error that reflects route mismatch rather than calibration quality. The cap
is applied to the CNS set and the broad set by the same code, and it is fixed
here before any residual is computed, so it cannot be steered by where a
prediction lands. The CNS set's existing n=15 members are re-passed through the
identical cap; any that fail it would be flagged (none are expected to, since
the arm already predicts them), and the comparison is run on the capped CNS set.

Expected set size, from the datalake characterization (recorded as a prior, not
a target to hit): the raw 3-way intersection is 77 compounds, and roughly 63
survive the CL <= 1.5 x Q_h cap. The final sealed count is whatever the frozen
query returns; it is not tuned to a number.

## 3. The IVIVE estimator (reused unchanged, not reimplemented)

The broad set is scored through the arm's existing well-stirred implementation
(`benchmark/human_pk_translation.py`), with the broad compounds supplied as the
drug list and their ADME/truth records built into a parallel data root in the
exact schema the arm reads. The same `PKConstants` (human_bw_kg = 70.0,
q_h_ml_min_kg = 20.7, and the microsomal-protein and liver-weight scaling
factors the arm already uses) and the same `_fold_quantity` path are used for
both groups. No scaling constant, binding correction, or well-stirred term is
changed for the broad set. This identity of estimator is a precondition for the
exchangeability test in section 4 to mean anything: the two fold-error
distributions must be produced by one function, differing only in the compounds.

The per-compound IVIVE error metric is the signed log10 fold error
e = log10(CL_predicted / CL_observed), where CL_predicted is the arm's
well-stirred hepatic clearance and CL_observed is the aggregated truth CL.

## 4. The exchangeability gate (the pre-committed decision)

Two groups of signed log10 fold errors are formed with the section-3 estimator:

- **CNS group:** the n=15 frozen CNS calibration drugs.
- **Broad group:** the sealed broad reference set from section 2.

Three statistics are computed, each fixed here with its threshold:

1. **Two-sample Kolmogorov-Smirnov** on the two fold-error distributions. Fixed
   alpha = 0.05.
2. **Mann-Whitney U** (two-sided) for a location shift. Fixed alpha = 0.05.
3. **Median shift with a bounded equivalence margin.** The difference in group
   medians of e, with a 90% bootstrap confidence interval (10,000 resamples,
   fixed seed 20261210). The pre-committed equivalence margin is +/- 0.30 log10
   units (a 2-fold band), chosen because 2-fold is the conventional accuracy
   bar for IVIVE clearance prediction.

**License rule (the decision), fixed before any statistic is computed:** the
broad set is licensed to calibrate the CNS arm only if ALL THREE hold:

- KS p >= 0.05 (no detectable distributional difference), AND
- Mann-Whitney p >= 0.05 (no detectable location shift), AND
- the 90% bootstrap CI of the median fold-error difference lies entirely within
  +/- 0.30 log10.

The conjunction is deliberate. The KS and Mann-Whitney conditions are
"absence of evidence of a difference", which at n=15 has limited power, so they
are paired with a positive equivalence condition (condition 3) that requires the
observed central difference to be small, not merely non-significant. All three
must pass; any one failing refuses the license.

If the license is refused, the analysis stops at the honest-negative conclusion
in section 0: the broad public IVIVE data is not exchangeable with the CNS arm,
and the CNS calibration state is unchanged. The broad set is not pruned,
re-weighted, or re-tested to try to pass; a refusal is reported as a refusal.

## 5. If licensed: band recomputation and claim grading (inherits P-37 section 5)

Only if section 4 grants the license:

1. The pooled calibration set (CNS n=15 plus the broad set) is sealed (sha256)
   before any band is recomputed, under the P-37 section-5 seal discipline. The
   broad-set ADME/truth records are sourced and sealed before truth residuals
   are read, and each sourced value is checked by an independent second reader
   (the agent that builds a record is not its only reviewer).
2. Split-conformal bands are recomputed at the arm's fixed levels (0.80, 0.95)
   on the pooled residuals via `benchmark/conformal.py`, unchanged. If the
   pooled n reaches 19 the 0.95 band becomes finite for the first time; this is
   reported as a consequence, not engineered.
3. Coverage on the CNS compounds is graded under the P-37 section-5
   claim-licensing rule verbatim: a band is "calibrated at >= L" only if the
   Clopper-Pearson 95% CI lower bound on realised CNS coverage is >= L; an
   unbounded band never counts as covering; below the bar the only permitted
   description is "honest interval under substantial uncertainty; coverage not
   yet demonstrated". No level is added, widened, or dropped after seeing truth.
4. The frozen CNS held-out set (P-37) is not re-scored here; it is peeked only
   under its own logged pass.

## 6. Stated limitations, recorded in advance

- **TDC CLint units are an external-document assumption.** The parquet files
  carry no units column; microsomal = uL.min-1.mg-1 and hepatocyte =
  uL.min-1.(10^6 cells)-1 are from the TDC/AZ documentation. The value ranges
  are consistent with those units but this is inference, re-checked against the
  assay description before sealing and reported as a residual uncertainty.
- **Truth-provenance asymmetry.** The CNS n=15 truths were hand-curated from
  primary IV literature; the broad-set truths are ChEMBL-aggregated database
  values of mixed assay quality. This provenance difference is itself a possible
  cause of a failed exchangeability gate, independent of the biology, and if the
  gate fails this interpretation is reported alongside the biological one rather
  than assumed away.
- **LOQ/ULOQ clipping.** The TDC AZ CLint values are clipped at 3 and 150;
  compounds on the rails are excluded by the section-2 range filter, which
  shrinks the usable set but avoids feeding censored inputs to the model.
- **Follow-up not run here.** If the internal lake `pk_measurement` CLint/fu
  parameters were allowed as the in-vitro source, the co-keyed 3-way set would
  likely exceed 77; that is a separate pre-registered pass, out of scope for
  P-38, because it changes the in-vitro assay basis.

## 7. Analysis artifact

The sealing, IVIVE scoring, exchangeability statistics, and (if licensed) band
recomputation are implemented in `scripts/p38_broad_ivive_calibration.py`, run
with `python3 -I`, reading the datalake read-only. The script writes the sealed
set hash, the three gate statistics with their thresholds, the license decision,
and (if licensed) the recomputed bands and CNS coverage with Clopper-Pearson
intervals. It does not modify `benchmark/split.json` or the frozen CNS conformal
set. The reported outcome, positive or negative, is appended to the validation
ledger under a new row.
