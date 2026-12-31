# F2 coverage extension - pre-registration (DRAFT, unsealed)

Status: DRAFT. Do not seal until the nortriptyline point CLint value + source
below is filled in and verified. Sealing must happen with `sciguard seal` on the
FINAL content, BEFORE any score is computed. This document states the method and
inputs only - it contains NO predicted values.

## Purpose
Extend held-out coverage of the P28.1 frozen drug-level split by scoring two
drugs whose human liver microsomal (HLM) intrinsic clearance (CLint) input was
previously missing or censored, now that a usable point CLint has been sourced.
This is a COVERAGE EXTENSION on the existing frozen split - the split is NOT
redrawn, and no train/held-out assignment changes. Both drugs are already
assigned `split: heldout`.

## Drugs and inputs

### Amitriptyline (held-out; stratum N06A)
- Prior state: no `clint` field present (`field_coverage.clint: false`).
- Added CLint input: 11 µL/min/mg microsomal protein (== 11 mL·min⁻¹·g⁻¹),
  human liver microsomes, substrate-depletion Clint,app.
  Source: Palacharla/Nirogi et al. 2025, DOI 10.1007/s13318-024-00931-2,
  Table 1 + SI. Reported as 11 ± 4 µL/min/mg; fu,mic 0.2 ± 0.039.
  Cross-check: Obach 1999 (fu,mic 0.2 vs 0.15 agree; scaled human CL spread ~3×).
- Human IV CL truth: 6.1 mL·min⁻¹·kg⁻¹ (n=1 doc, route iv; concordant
  unspecified-route docs). Vss truth 8.3–8.7 L·kg⁻¹; t½ 17 h.
- Human plasma fu: 0.06 (human, n=3 docs).

### Nortriptyline (held-out; stratum N06A)
- Prior state: `clint` present but the human HLM record is CENSORED
  (relation "<", value 3.0 µL/min/mg; AstraZeneca assay, experimental range
  "<3 to >150"; summary value null) - unusable as a point value for the
  frozen arm.
- Added CLint input: <<FILL: value µL/min/mg + exact source citation + table/SI
  location + assay conditions + whether total depletion CLint or pathway-specific;
  from the sourcing subagent, verified, NOT fabricated>>.
- Human IV CL truth: 10.0 mL·min⁻¹·kg⁻¹ (n=1 doc, route iv; concordant
  unspecified-route docs). Vss truth 19.1–22.0 L·kg⁻¹; t½ 30 h.
- Human plasma fu: 0.12 (human, n=3 docs).

## Prediction method (UNCHANGED from V17 - the frozen arm)
Human IV CL predicted by the P29.2 well-stirred liver IVIVE model, identical to
the frozen arm scored in ledger row V17:

    CL_H = Q_H · fu_b · CLint_u / (Q_H + fu_b · CLint_u)

- Q_H = 20.7 mL·min⁻¹·kg⁻¹ (Davies & Morris 1993, PMID 8378254).
- In-vitro CLint scaled with MPPGL ≈ 40 mg/g liver, liver ≈ 21.4 g/kg
  (Barter 2007, PMID 17266522).
- fu_b = fu_p / Rb, Rb = 1 (base/neutral default).
- fu_mic OMITTED in the frozen arm (fu_mic = 1) - consistent with V17.
- No fitted regressions. No per-drug tuning.

Optional secondary (report separately, do NOT substitute for the frozen arm):
the `binding_corrected` arm (P29.6) using a sourced ALogP through the
Hallifax–Houston 2006 quadratic (PMID 16552024), if physchem inputs are present.

## Metric (pre-committed)
Geometric mean fold error (GMFE) of predicted vs observed human IV CL, plus the
fraction within 2-fold and within 3-fold. Reported for the two newly-covered
held-out drugs, and as an updated held-out set alongside the existing n=5.
Truth values are frozen (ChEMBL_37 compilations already in the truth files).

## Ledger discipline
Results recorded as a NEW ledger row. V17 and V17h are NOT overwritten. The new
row logs: the two drugs added, their CLint sources, inter-lab spread, the
censored-vs-point distinction for nortriptyline, fu_mic omission, and n.

## Held-out access
Scoring these held-out drugs is logged with `sciguard peek` on the held-out set,
with a reason naming this pre-registration. One peek event covers both drugs.

---

## Status update 2026-12-27 (still DRAFT, still unsealed)

Three things changed since this draft was written, and all three change what it
can cover.

**1. The nortriptyline CLint line cannot be filled from the sources tried.** The
2026-12-17 pass recorded it as exhausted; a second independent pass on
2026-12-27 reached the same end by different routes (Europe PMC and PMC full
text, ChEMBL's full activity dump for CHEMBL445, DruMAP v3.0's 5,395-record
human CLint set, open PBPK parameter tables, FDA and SmPC labels). Nortriptyline
is absent from the Obach 1999 29-drug table (confirmed by reading the table, not
by assuming it), from DruMAP, and from the Palacharla 86-drug CNS panel. The
remaining candidate is the Wood 2017 supplementary (DMD 45:1178, PMID 28887366,
plus Correction PMID 29093009), whose green-OA copy sits on a host this
session's permission classifier refused.

**2. The amitriptyline CLint input in this draft must be re-read before
sealing.** Palacharla 2025 has a published **Correction (PMID 39894900, DOI
10.1007/s13318-025-00935-6)**. The 11 ± 4 µL/min/mg and fu,mic 0.2 ± 0.039 in
the section above were read from the ORIGINAL table on 2026-12-17. The seal must
cite the Correction and carry the corrected numbers, whatever they turn out to
be.

**3. The batch now also needs physchem records, and they are staged, not
merged.** Scoring either drug through the binding-corrected arm needs a physchem
record, and adding one for a held-out drug is itself a held-out-touching action:
`heldout_binding_corrected_status()` lists every held-out drug that has a
physchem record and `score_heldout_binding_corrected()` scores whichever has
truth. The curated records for amitriptyline, nortriptyline and paroxetine sit
unmerged at `docs/f2-staged/heldout-physchem-staged.json`; merging them is part
of the sealed batch, not a preliminary. Their Rb provenance, for the prereg to
quote:

- amitriptyline Rb 0.86, Obach 1999 (PMID 10534321) compound table, attributed
  there to Schulz 1983; an independent in-vitro value disagrees (Fisar 2006,
  PMID 16816836, plasma/whole-blood 1.45, i.e. Rb ~0.69), a ~1.25-fold spread
  that the ledger row must carry.
- nortriptyline Rb 1.16, the reciprocal of a primary plasma:whole-blood ratio of
  0.86 ± 0.06 (n=25) measured at 37 °C (Fisar 2006, PMID 16816836), needing no
  haematocrit assumption; the Mamada 2021 compilation says 1.5, also to be
  carried.
- paroxetine Rb 1.0, base default, with the search recorded: FDA's own paediatric
  Paxil review states "Blood/plasma ratio: NA".

**What this means for the choice the 2026-12-17 entry put to the owner.** Option
(b), "source nortriptyline elsewhere, then score both in one peek", is now
blocked twice over rather than once. Option (a), scoring amitriptyline solo, is
still available and is now better specified: its CLint cross-check is met, but
it needs the corrected Palacharla numbers, and the ledger row must log the
~3-fold inter-lab CLint spread, the local-truth CL confound (local 6.1 vs
Obach in-vivo 10-12 mL/min/kg) and the ~1.25-fold Rb spread. A third option has
appeared: **paroxetine is now the other candidate for the same peek** — its
physchem record is curated and its only measured CLint is censored (Toth 2018,
stable past the 5-hour hepatocyte incubation), so it could ride along as a
declared censored-input case rather than as a point prediction. That is a
scientific choice about what the batch is for, not a sourcing question, and it
is left to the owner.

Nothing is sealed, nothing is scored, no held-out peek has been taken, and no
value in this document is estimated.

---

## Status update 2026-12-31 (still DRAFT, still unsealed, zero held-out scored)

1. **Item 2 above is RESOLVED:** Palacharla et al. 2025 Correction
   (PMID 39894900, DOI `10.1007/s13318-025-00935-6`, Eur J Drug Metab
   Pharmacokinet 2025;50(2):137) was read directly on `link.springer.com` on
   2026-12-31. Its verbatim text is: *"In this article the affiliation '3' for
   author Veera Raghava Chowdary Palacharla was missing which is now updated."*
   No table numbers changed; amitriptyline's `11 ± 4 µL/min/mg` and `fu,mic =
   0.2 ± 0.039` stand as recorded.
2. **Additional held-out Palacharla inputs identified (NOT merged, NOT scored):**
   Reconciling `src/neurocascade/benchmark/literature/hlm_clint_cns.json` shows
   that `paroxetine` (`CLint,app = 45.0 µL/min/mg`, `fu,mic = 0.05`, `fu,p =
   0.06`, `Rb = 1.26`) and `moclobemide` (`CLint,app = 5.0 µL/min/mg`,
   `fu,mic = 0.97`) also have measured Palacharla HLM inputs alongside
   `amitriptyline`. If the owner chooses to widen this sealed batch beyond
   amitriptyline before running `sciguard seal`, `paroxetine` (physchem already
   staged in `docs/f2-staged/heldout-physchem-staged.json`) and `moclobemide`
   can join the same single peek event (with Palacharla circularity disclosed).
3. **Train-side conformal calibration ready:** `f2_ivive_expansion.py` (`Tier A`,
   pure ChEMBL, `n=22` (doubly-disjoint), strictly excluding both P28.1 and v2 held-out splits)
   now supplies a **bounded 95% split-conformal IVIVE band** (`×÷12.24`; 80%
   band `×÷3.85`). No held-out drug has been scored; this draft remains
   unsealed awaiting owner review and `sciguard seal`.
