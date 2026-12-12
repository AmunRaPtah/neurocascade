# Pre-registration: Phase 36 GO / NO-GO - universe + Cmax expansion

Drafted 2026-11-18. **Sciguard-sealed 2026-12-12** (recorded in the append-only
ledger at `/root/.local/share/sciguard/ledger.jsonl`; verify with
`sciguard verify docs/prereg-p36-go.md`), before any P36 held-out label or P36
Cmax value enters a session tree, and before the frozen candidate is scored on
the P36 held-out set. It follows the "one look" route set by
`docs/prereg-p33-4-go.md` and continued by `docs/prereg-p35-go.md`: after a
NO-GO, a new task, a new pre-registration, and a held-out set whose gating
labels and inputs have not been used to select anything.

P32.x and P30.4 remain gated; they now require **P36.4** (not P35.4).

## Why a Phase 36

P35.4 was NO-GO on 2026-10-30, but `eval_passed: True` and the frozen candidate
**beat every baseline on train leave-one-drug-out** (eps AUROC 0.74 vs best
baseline 0.675; sedation 0.76 vs 0.673). The NO-GO was a **held-out power
failure, not a model failure**: no liability reached the pre-registered 8-pos /
8-neg held-out floor. The limiter is a two-stage intersection -
`Ki-at-receptor ∩ Cmax ∩ label`:

| liability | held-out Ki-at-receptor | …also with Cmax | floor |
|---|---|---|---|
| eps | 14 | 9 | 16 |
| sedation | 16 | 10 | 16 |
| anticholinergic | 16 | 9 | 16 |
| orthostatic_hypotension | 16 | 12 | 16 |

Both gaps must close. Phase 36 widens the **universe** (PDSP CNS-Ki ligands ×
a label hierarchy) and fills the **Cmax** gap by literature curation. The
candidate is **not** re-selected; the already-frozen P35.3 candidate is reused.

## Candidate (frozen, not re-selected)

The P35.3 frozen candidate `rank_occupancy_knn10`
(`src/neurocascade/benchmark/v2/frozen/p35_candidate.json`, sha256
`430f8e9af81bb8779f10cdb1f28310a64372018442747826ad641888ccdaff15`; code
`p35_candidate.py` sha256 `62d4bb46d25b6581f4b000c003aa1982d6b7c0d66092807af66245b02576cf48`)
is scored unchanged. It was frozen 2026-10-28, before any held-out contact; no
parameter, weight, k, or receptor set may change in Phase 36. The kNN component
is re-fit on the **P36 train** split only (same code path), never on held-out.

## Label source and definition (fixed now)

Per-liability binary label, resolved by a fixed **hierarchy**; the first source
with a record for (drug, liability) sets the label, later sources are not
consulted for that pair:

1. **SIDER** - the P35 rule, unchanged: positive iff a mapped MedDRA PT has
   SIDER frequency ≥ 1% (placebo-subtracted where a placebo row exists, raw and
   flagged otherwise); negative iff a SIDER record exists with no qualifying PT.
2. **Trial-AE placebo-contrast** (`core.trial_ae_placebo_contrast`) - the v2/v3
   rule, unchanged: positive iff risk difference ≥ 5pp AND drug ≥ 2× placebo.
3. **FAERS** (`core.faers_signal`) - positive iff a mapped PT has `PRR ≥ 2 AND
   a ≥ 3` cases; negative iff the ingredient appears in `faers_signal` with no
   qualifying mapped PT for that liability. **Excluded (not negative):** a drug
   absent from all three sources.

The PT → liability MedDRA map is the P35 map, frozen verbatim and committed in
P36.2 before any label is built. The PRR ≥ 2 / a ≥ 3 FAERS thresholds and the
hierarchy order are judgements fixed here, not tuned.

## Cmax expansion (fixed now)

Therapeutic unbound Cmax is curated from drug labels and PK literature for every
universe drug currently missing it, one cited source per value, independently
reviewed (the P33.6 procedure; curation files under `/root/nc-v2-cache/cmax/`,
build reproduces the committed `human_cmax.json`). No Cmax value for a held-out
drug is built into any session tree; held-out Cmax is assembled host-side at
scoring time, with the same per-key hiding `guards` applies to held-out labels.
Dose-basis-unconfirmed rows are flagged, reported, not dropped.

## Drug universe and split

- **Universe:** a drug is in the universe iff it has (a) a measured Ki at ≥ 1
  of its liability's receptors (ChEMBL, GtoPdb, PDSP via `scripts/v2_binding.py`
  unchanged, now over the full PDSP CNS-Ki ligand set), (b) a label from the
  hierarchy above, and (c) a therapeutic Cmax (existing or P36-curated). Every
  member and its three input provenances are listed and frozen at P36.2.
- **Split:** deterministic `sha256(inn) mod 10 ∈ {0,1}` held-out (~20%),
  unchanged from P35; recomputed by `guards`, never stored. `guards.hide_heldout`
  strips held-out labels and held-out Cmax from every session tree; a test
  asserts the candidate path imports neither.

## Order (the anti-tuning rule)

1. **P36.2** builds the frozen universe, the committed PT→liability map, and the
   **train** labels + **train** Cmax. No held-out label or held-out Cmax is
   built into the session tree.
2. **P36.3** confirms the P35.3 candidate loads unchanged (sha256 match) and
   re-fits its kNN component on P36 train only. No freezing decision is made
   here; the candidate is already frozen.
3. **P36.4** builds the held-out labels and held-out Cmax and scores the frozen
   candidate **once**, host-side under `NC_HOST_EVAL`. The first `NC_GO_VERDICT`
   is written to `HOME/go/P36.4.json` and binds.

## Rule

- **Statistic and decision:** `pipeline/go_verdict.py`, **unchanged**. Candidate
  AUROC minus best-baseline AUROC on the common set; paired bootstrap of drugs
  (2000 resamples, seed 20261026, 95% percentile interval). **GO** iff the
  interval lies entirely above 0 for ≥ 1 liability whose held-out common set has
  ≥ 8 positives AND ≥ 8 negatives. **NO-GO** otherwise.
- **Baselines:** strongest-target Ki, 1-NN fingerprint (train-fit), ATC-class
  prevalence (train prevalence), plasma Cmax,u/Ki occupancy (occupancy_max).
  The candidate may not be any baseline.
- **Secondary, pre-committed:** the frozen P34.3 candidate
  (`candidate_rank_combined`, sha256 `d94aaecab870`) scored on the same held-out
  set, reported beside P35.3. Not gating.
- **NO-GO** holds P32.x and P30.4 for the human. No Phase 37 retry starts
  without them.

## Disclosed weaknesses

- FAERS labels are disproportionality signals, not placebo-controlled
  incidence: subject to indication and reporting confounding. They sit **last**
  in the hierarchy and only fill drugs absent from SIDER and trial-AE; the
  fraction of each liability's labels set by FAERS is reported in P36.4.
- Mixing three label sources risks a source-prevalence artifact; the per-source
  label provenance is reported per liability and per split.
- The FAERS thresholds, the hierarchy order, and the Cmax curation judgements
  are fixed in advance but are judgements, not optimised quantities.
- Universe drugs overlap prior phases in pharmacology; this tests transfer to a
  larger labelled, Cmax-covered set, not to new mechanisms.
