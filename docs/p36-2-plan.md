# P36.2 execution plan and open blockers

Companion to the sealed `docs/prereg-p36-go.md` (sciguard-sealed 2026-12-12).
This file is **process notes**, not a decision record; it does not change any
pre-registered rule. It records how P36.2 is built, which inputs are confirmed
present, and two issues that must be resolved **before P36.4** (the one-look
scoring). Written before any P36 held-out label or Cmax entered a session tree.

## Why P36 exists (one line)

P35.4 was NO-GO on **held-out power**, not model quality: the frozen P35.3
candidate beat every baseline on train leave-one-drug-out, but no liability
reached the pre-registered 8-positive / 8-negative held-out floor. P36 widens
the universe (full PDSP CNS-Ki ligand set × a 3-source label hierarchy) and
fills the Cmax gap, re-scoring the **unchanged** frozen candidate.

## Build order (the anti-tuning rule, from the prereg)

1. **P36.2** (held-out-free, this phase): frozen universe + committed
   PT→liability map + **train** labels + **train** Cmax. No held-out label or
   held-out Cmax is built into the session tree.
2. **P36.3**: confirm the P35.3 candidate loads unchanged (sha256 match) and
   re-fit its kNN on **P36 train** only.
3. **P36.4**: host-side, build held-out labels + held-out Cmax, score the frozen
   candidate **once** under `NC_HOST_EVAL`, write `HOME/go/P36.4.json`.

## P36.2 work items and status

| # | Item | Output | Status |
|---|------|--------|--------|
| a | Freeze PT→liability map | `src/neurocascade/benchmark/v2/p36/pt_liability_map.json` | **DONE**, verbatim match to `sider_labels.LIABILITY_PTS` asserted; sciguard-sealed 2026-12-12 |
| b | Viability sizing (label supply ceiling) | analysis only, see `results/P36-feasibility.json` when written | in progress (held-out-safe aggregate counts) |
| c | Widen universe to full PDSP CNS-Ki set | `v2_binding.py` over `neuro.pdsp_ki_database`, INN resolution | **NOT STARTED**, needs network (ChEMBL/PubChem) + name resolution of ~98k PDSP rows |
| d | 3-source train labels | SIDER > trial-AE > FAERS resolver (new code; P35 was SIDER-only) | **NOT STARTED** |
| e | Train Cmax expansion | reproduce/extend `truth/human_cmax.json` | **NOT STARTED**, needs cited curation (see Blocker 2) |

## Confirmed inputs (datalake `/root/datalake/lake.duckdb`, read-only; recon 2026-12-12)

- `core.trial_ae_placebo_contrast`: 2,074,350 rows ✓
- `core.faers_signal`: 2,192,568 rows ✓
- SIDER: `clinical.sider_frequencies` 291,632; `clinical.sider_side_effects` 309,849;
  `clinical.sider_meddra`, `clinical.sider_indications` ✓
- `neuro.pdsp_ki_database`: 98,678 rows (full PDSP CNS-Ki ligand set) ✓;
  `aux.pdsp_smiles_inchikey` 3,967 ✓
- Cmax cache `/root/nc-v2-cache/cmax/` exists (labels.jsonl.gz, 334 candidate
  files, curation/batch_00–09, pubmed searches); existing committed
  `src/neurocascade/benchmark/v2/truth/human_cmax.json` (434 KB, exported 2026-10-21).
- Frozen P35.3 candidate sha256s verified to match the prereg
  (`p35_candidate.json` `430f8e9a…`, `p35_candidate.py` `62d4bb46…`).

Reusable building blocks (unchanged): `scripts/v2_binding.py`,
`scripts/v2_universe.py`, `pipeline/guards.py` (`v2_heldout`, `hide_heldout`),
`pipeline/go_verdict.py`, `src/neurocascade/benchmark/v2/sider_labels.py`.

## Blocker 1: go_verdict floor: `MIN_CLASS = 5` vs prereg "8 pos AND 8 neg"

The sealed prereg's **Rule** says: *"GO iff the interval lies entirely above 0
for ≥ 1 liability whose held-out common set has ≥ 8 positives AND ≥ 8
negatives"*, and also says the statistic is *"`pipeline/go_verdict.py`,
**unchanged**."* But `pipeline/go_verdict.py` uses `MIN_CLASS = 5`, so running it
unchanged applies a **5/5** floor, not 8/8. A liability with 6 positives / 6
negatives would be scored (and could emit `GO`) under the code but is **below**
the prereg's stated gate.

- This did **not** affect P35.4 (held-out common-set sizes were < 16 total, so
  below either floor), but it **can** flip a P36.4 verdict if the widened
  universe yields a liability in the 5–7 per-class range.
- `pipeline/go_verdict.py` is **human-owned** ("lives under pipeline/, which
  architect sessions cannot edit"). This session has **not** edited it.
- **Resolution needed before P36.4** (owner decision), one of:
  (i) the 8/8 text governs → `MIN_CLASS` must be 8 for P36.4, applied as a
      human-made, logged change to the human-owned file (or enforced in the host
      dump that feeds it); or
  (ii) the "unchanged go_verdict.py" clause governs → the operative floor is
      5/5 and the prereg's "8" is superseded, recorded as a disclosed amendment.
  Either way it must be a pre-registered amendment fixed **before** held-out
  scores exist, not a choice made after seeing P36.4 numbers.

## Blocker 2: Cmax expansion requires cited curation (no fabrication)

The prereg requires therapeutic unbound Cmax "curated from drug labels and PK
literature … one cited source per value, independently reviewed." Under the
repo's error-discipline rule, Cmax values may not be written from model recall;
each needs a real, citable source (label section or paper). The existing
`human_cmax.json` + `/root/nc-v2-cache/cmax/` curation batches cover the prior
v2 drug set; **new** universe drugs (from the PDSP widening) that lack a Cmax
will need fresh curation. This step is therefore **not fully autonomous**: it
produces a list of universe drugs still missing a cited Cmax, which is handed
back for curation rather than filled by guess.

## Gating viability check (why item b runs first)

Before spending the full build (items c–e, which include a network-heavy PDSP
widening and human Cmax curation), item **b** answers the only question that
matters: *can the widened, 3-source labelled universe plausibly supply ≥ 8
positives AND ≥ 8 negatives held-out for any liability?* The Ki-at-receptor and
Cmax gates only shrink supply, so a liability that fails the label-supply
ceiling here cannot pass P36.4, and the build should stop (I-1-style) rather
than consume curation effort for a predetermined NO-GO.
