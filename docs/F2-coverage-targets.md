# F2: expand the scored human-CL set (coverage targets)

_Drafted 2026-12-16. Reproducible map: `scripts/f2_coverage_map.py`
(`PYTHONPATH=src python3 -I scripts/f2_coverage_map.py`). This turns the
roadmap's "extend the held-out CNS set to 30 to 50 drugs" (see
`plan-get-to-useful.md`) into an explicit, prioritised sourcing list. It changes
no frozen split: every drug named here is already assigned to train or held-out
in `split.json` (drawn 2026-10-01), so filling its inputs is a coverage
extension, not a redraw, and carries no leakage, same pattern as the P33.1
plasma-fu and PR #51 binding-coverage extensions already in the ledger._

## Where the n is lost

185 drugs are in the frozen split. 46 have human IV CL truth (the ceiling of
what can ever be scored without redrawing the split). Only 20 score today
(15 train, 5 held-out). The gate, per drug, is the conjunction of:

- a human **liver CLint** input (microsome or hepatocyte, per-protein/per-cell
  units), or a rat CL for the allometric fallback;
- a human **plasma fu** tagged species "human";
- a human **IV CL truth** value;
- for the binding-corrected arm, a sourced **physchem** record (logP + ionisation
  for fu_mic, Rb).

Coverage across the 185: truth 46, liver CLint 33, human plasma fu 60, physchem
21. So the binding to a bigger scored set is **liver CLint and physchem**, in
that order, not truth and not fu.

## The 26 truth-drugs not yet scored, by what they need

**Tier 1, need only fu + physchem (no CLint sourcing, so lowest risk):**

- **benperidol** (train) and **prochlorperazine** (train). Both are
  butyrophenone/phenothiazine antipsychotic **bases**, the class F1 (V17h)
  showed the binding correction is meant to fix, so they add directly to the
  base-stratified evidence. benperidol has no plasma_fu at all; prochlorperazine
  has a plasma_fu of 0.003 but tagged species "unspecified", so `_plasma_fu`
  rejects it. Each needs: a human-tagged plasma fu, logP, pKa/ionisation class,
  and an Rb (base default 1.0 unless a primary whole-blood:plasma ratio is
  found). Values must be sourced with provenance (knowledge-base / paper-lookup),
  not recalled, and the plasma-fu provenance must be recorded as literature, not
  as a ChEMBL harvest row, since that is a different provenance class from the
  rest of the ADME file.

**Tier 2, need liver CLint + physchem (the real F2 work):**

- Held-out: amisulpride, amitriptyline, moclobemide, nordazepam, nortriptyline,
  paroxetine, reboxetine. (amitriptyline and nortriptyline are tricyclic bases,
  the same failure class as imipramine/desipramine; paroxetine and reboxetine
  add SSRIs/NRIs.)
- Train: adinazolam, bromazepam, doxepin, levomepromazine, nefazodone,
  perphenazine, remoxipride, sulpiride.

**Tier 3, need liver CLint + fu + physchem (all three):**

- Train: aripiprazole, imipramine oxide, melperone, meprobamate, potassium
  clorazepate, toloxatone, viloxazine.
- Held-out: aprepitant.

**Excluded, do not source:** ziprasidone needs only physchem but is already an
intentional exclusion (aldehyde-oxidase dominant: its microsomal CLint cannot
represent its clearance, same reason it is excluded in V17). Filling its
physchem would not make it a fair test of the IVIVE arm.

## Sourcing strategy for CLint (Tier 2 and 3)

Human liver microsomal CLint is the error-prone input: the imipramine 86-fold
miss (V17) was a mL/min/mg value stored under the uL/min/mg-equivalent unit. So
each sourced CLint must:

1. come from a primary assay report or a vetted compilation (Obach 1999/2008,
   Lombardo), with the unit stated explicitly in the source;
2. be cross-checked against at least one independent value where one exists; a
   value more than the code's `CLINT_REF_OUTLIER_FOLD` from the others' median
   is dropped as unit-suspect, exactly as `_liver_clint` already does for the
   harvested rows;
3. carry its own provenance string, distinguishing a literature-sourced value
   from a ChEMBL harvest row.

## What a scored set of ~30 to 46 unlocks

At 20 drugs every headline (train LOO n=15, held-out n=5) is underpowered: the
F1 directional result rested on 3 bases. Reaching the low-30s, with the base
class better represented (amitriptyline, nortriptyline, levomepromazine,
perphenazine, benperidol, prochlorperazine, aripiprazole all join it), is what
lets F1's two open questions actually be tested: (a) fu_mic alone versus
fu_mic + Rb, and (b) whether the correction helps or hurts an over-predicted
base, which at n=5 only alprazolam (a non-base) could show. It also moves the
conformal-band calibration toward the >=19 drugs it needs (V20 to V21).

## Tier 1 sourcing outcome (2026-12-16): blocked on primary human fu

A sourcing pass on the two Tier 1 bases did NOT yield committable inputs, and
the reason reshapes the plan:

- **benperidol**: human plasma fu is searched-and-empty. logP is solid (ChEMBL
  ALogP 3.77, cross-checked by PubChem XLogP3 3.7) and it is a confirmed base,
  but the only fraction-unbound value anywhere is a DrugCentral PK-AZ
  *prediction* (fu about 0.161), not a human study. The IVIVE CL step needs a
  real human fu, so benperidol cannot be scored honestly yet.
- **prochlorperazine**: logP solid (ChEMBL ALogP 4.58), base, basic pKa about
  8.1 (Sangster LOGKOW via PubChem). But human plasma binding is available only
  as a secondary-compendium range (about 91 to 99 percent bound, fu about 0.01
  to 0.09; ChemicalBook 96 percent, e-lactancia 91 to 99 percent), with no
  single primary human study, and it conflicts with the record's existing
  unspecified-species fu of 0.003. A roughly ten-fold fu uncertainty propagates
  about one-to-one into predicted CL, so this is too loose and too weakly
  sourced to commit as a validation input.
- Rb is absent from primary sources for both, so the base default 1.0
  would apply, consistent with the other drugs. The local Aqueduct knowledge
  base holds neither drug.

**Lesson for F2:** primary human plasma fu is a co-bottleneck with CLint, and it
is tighter than the raw map suggested. The map counts 60 drugs with a "human"
plasma fu, but several candidates (like prochlorperazine) carry only an
unspecified-species or compendium value that does not meet the ledger's
primary-source bar. So the fu column needs the same provenance audit the CLint
column needs. Compendium ranges and model predictions are not committed.

## Immediate next increment (revised)

Do NOT force the two Tier 1 bases in on weak fu. Instead choose the next batch
by the harder constraint: pick CNS drugs that have a PRIMARY human IV PK study
reporting CL, fu, and (ideally) human liver microsomal CLint together, so one
sourced reference supplies the whole chain at a single provenance class. The
Obach 2008 microsomal IVIVE set and the Lombardo IV-PK database are the natural
pools, intersected with the split's CNS drugs. Tier 2's well-studied tricyclic
bases (amitriptyline, nortriptyline) are the first candidates, since they extend
exactly the failure class the correction targets and are old enough to have
primary human fu. Each batch is pre-registered before it is scored, and the
train-LOO and held-out numbers it changes are logged as a new ledger row, not
written over the V17/V17h rows.

## Tier 2 sourcing outcome (2026-12-17): amitriptyline committable with caveats, nortriptyline blocked

A sourcing pass on the two tricyclic bases (full human CL + fu + HLM CLint chain,
primary sources only; cross-checked against the frozen records in
`src/neurocascade/benchmark/{truth,adme,binding}/`):

- **amitriptyline**: COMMITTABLE chain, but NOT committed yet, for two reasons.
  (1) Its only retrieved human HLM CLint is Obach 1999 (CL'int ~14 mL/min/kg
  scaled; in-vitro t1/2 ~92 min at 0.5 mg/mL HLM; fu_mic ~0.15; Rb 0.86; all one
  provenance class). The F2 rule requires a cross-check against a second
  independent CLint where one exists; the only candidate second source is the
  paywalled 86-CNS HLM paper (below), so the cross-check is currently unmet.
  (2) Obach's own human IV CL for amitriptyline is 10 to 12 mL/min/kg, while the
  frozen local truth is 6.1 mL/min/kg (ChEMBL CHEMBL1614632). Feeding Obach CLint
  and scoring the IVIVE prediction against a ~2x-lower local truth mixes an
  inter-lab CL offset into the held-out error. That is still an honest test (it
  would read as over-prediction of a base, the exact F1 failure class), but the
  confound must be logged in the ledger row, and the result read with it in mind.
  Physchem solid: logP 4.92 (exp, T3DB/DrugBank DB00321), basic pKa 9.4 (base),
  Rb 0.86 (Obach primary, overrides base default). fu 0.05 (Obach) consistent
  with local ChEMBL 0.06.

- **nortriptyline**: BLOCKED on human HLM CLint. The local ADME record holds only
  a censored `< 3 uL/min/mg` AstraZeneca detection-limit value (relation "<",
  ChEMBL harvest, Rapid Commun Mass Spectrom 2010) which cannot be used as a
  point input. Obach 1999 does not list it. Truth (CL 10 mL/min/kg, Obach 2008 /
  Lombardo, matches the frozen record exactly), fu 0.12 (human), logP 4.51, basic
  pKa ~9.7 (base) are all committable; Rb has no primary value so base default
  1.0 applies.

**Both unblock from one artifact.** The project's designated primary CLint source
for CNS drugs is Palacharla/Nirogi et al. 2025, Eur J Drug Metab Pharmacokinet
50(2):119-135, DOI 10.1007/s13318-024-00931-2 (the "86-CNS HLM" paper, noted in
MEMORY.md as the primary CLint+fu_mic source, previously browser-scraped). It is
paywalled and not in PMC; its per-drug SI is not retrievable through open APIs.
Its supplementary table would give nortriptyline's missing point CLint and
amitriptyline's independent cross-check, turning this into a clean cross-checked
two-drug batch. Retrieval path: authenticated browser via `via-pc` /
chrome-devtools (per the "browser-scraped" precedent), pull the amitriptyline and
nortriptyline rows (CLint,app uL/min/mg + fu,mic), then pre-register and score as
one batch (new ledger row, never overwriting V17/V17h).

**Decision (2026-12-17):** do NOT commit a single-drug amitriptyline batch on an
un-cross-checked CLint. Hold for the Palacharla SI so the batch is cross-checked
and includes nortriptyline; this keeps the same discipline bar the CLint column
has carried since the imipramine unit-error (V17). Pre-registration and scoring
follow retrieval.

## Retrieval outcome (2026-12-17, evening) — Palacharla SI obtained

The paywalled primary source was retrieved through authenticated institutional
access (Uni Potsdam campus-IP egress over the split-tunnel VPN; Springer's Fastly
JS challenge cleared in a real headless-Chrome session; "Download PDF" present =
licensed access). Main article (25 pp) + SI (18 pp) saved to /tmp
(palacharla_main.pdf, palacharla_SI.pdf). Table 1 (per-drug Clint,app + fu,mic
for all 86 drugs) extracted cleanly from the main PDF text layer.

**Amitriptyline** (printed "Amitryptylline", logP 5.0): Clint,app = **11 ± 4
uL/min/mg** (t1/2 63 min), **fu,mic = 0.2 ± 0.039**, Clint,u 55 uL/min/mg,
Clint,scaled 45 mL/min/kg. Units mL.min-1.g-1 == uL/min/mg, so the adme-json
schema takes 11 directly.
  - Cross-check vs Obach 1999: fu,mic 0.2 (Palacharla) vs ~0.15 (Obach) — agree.
    Scaled CLint 45 mL/min/kg (Palacharla) vs ~14 mL/min/kg (Obach) — ~3x apart
    (inter-lab spread; log in the ledger row). Independent cross-check **now met.**
  - Sanity vs the physchem arm: Hallifax-Houston predicts fu,mic = 0.164 for
    logP 5.0 base at 0.5 mg/mL; measured 0.2. Close — the predicted-fu,mic arm is
    not contradicted.

**Nortriptyline: NOT in the 86-drug panel.** This corrects the earlier assumption
that "both unblock from one artifact." The panel carries amitriptyline,
desipramine, imipramine, clomipramine, doxepin and mirtazapine, but no
nortriptyline. The primary CLint source cannot supply nortriptyline's missing
point value; a different source would be required. Nortriptyline therefore stays
blocked on human HLM CLint.

**Decision premise has changed — surfaced for owner, not acted on unilaterally.**
The prior hold ("do NOT commit a single-drug amitriptyline batch on an
un-cross-checked CLint; hold for the Palacharla SI so the batch is cross-checked
AND includes nortriptyline") had two goals: (1) cross-checked CLint — **now met**;
(2) include nortriptyline — **now proven impossible from this artifact**. So the
original clean two-held-out-drug batch cannot be formed from this source.

**amitriptyline is in the HELD-OUT split** (src/neurocascade/benchmark/split.json),
so scoring it burns one held-out score (sciguard peek) — a one-way, limited action
the hold exists to protect. Options for the owner:
  (a) Score amitriptyline solo now: cross-check is met and the point is
      committable; cost is burning one of the scarce held-out CL slots on a single
      drug, with the ~3x inter-lab CLint spread and the local-truth CL confound
      (local 6.1 mL/min/kg ChEMBL vs Obach in-vivo 10-12) logged in the row.
  (b) Keep holding and first source nortriptyline HLM CLint elsewhere (Obach 1999
      lacks it; local record is only a censored <3 uL/min/mg), then pre-register
      and score both held-out drugs in one peek event — cleaner, one burn for two.
Recommendation: (b) if a credible second-source nortriptyline CLint is reachable
soon; otherwise (a), since an indefinitely-held cross-checked point is worse than a
confound-logged held-out score. No frozen data or ledger changed pending this.

## Nortriptyline CLint sourcing (2026-12-17, late) - exhausted, NOT FOUND

Owner chose option (b): source nortriptyline HLM CLint from a credible second
source, then pre-register and score both held-out drugs in one peek. Sourcing was
pursued exhaustively (local corpus, OA literature APIs, institutional VPN, Internet
Archive) and the point value is NOT obtainable under current access. No value was
fabricated or estimated.

Routes tried and outcome:
- knowledge-base (Aqueduct local corpus): no nortriptyline PK/ADME; no Wood 2017.
- paper-lookup / Europe PMC / PMC OA: Wood 2017 (PMID 28887366) not in PMC, not OA;
  main-article PDF (via Wayback) has zero "nortriptyline" hits - the n=83 per-drug
  HLM depletion-CLint table lives only in the DC2 supplement. Stringer 2008
  (18853387), Hallifax 2010 (20661765), Tess 2023 (37052732), Sohlenius-Sternbeck
  2010, Ito and Houston 2004: all isOpenAccess=N, no PMCID, no OA mirror.
- Nortriptyline-specific: Venkatakrishnan 1999 (PMID 10354960) measures
  E-10-hydroxylation only (pathway-specific; Km 1.3 uM CYP2D6 / 24.4 uM CYP3A4,
  n=11 livers) - no Vmax, no per-protein CLint; a different quantity, not usable.
- Internet Archive: back online, but the Wood 2017 DC2 supplement was never
  captured and the archived landing page is "Restricted access"
  (display_supplements=0), so the supplement URL is not even exposed.
- ASPET/Manchester live: behind Cloudflare "Just a moment"; headless did not clear,
  headful-under-Xvfb would not bind its debug port. Abandoned per token discipline.

Local record remains a censored "<3 uL/min/mg" (AstraZeneca, Rapid Commun Mass
Spectrom 2010) with summary value null - unusable as a point input for the frozen
well-stirred arm.

**State: both held-out drugs HELD, nothing scored, nothing fabricated.**
- amitriptyline: ready (Palacharla 11 uL/min/mg, cross-checked) but not scored.
- nortriptyline: blocked on a reachable point CLint.
- Pre-registration drafted at docs/f2-ext-prereg-draft.md (method locked to the V17
  frozen arm; nortriptyline CLint line left as a placeholder; NOT sealed).

**The one external action that unblocks (b):** retrieve the Wood 2017 DC2 supplement
(DMD 45(11):1178, DOI 10.1124/dmd.117.077040) from a browser/network that passes
Cloudflare and has ASPET access (e.g. the owner's phone or PC), then read
nortriptyline's HLM substrate-depletion CLint (uL/min/mg) from the per-compound
table. With that value the seal + both-drug peek + new ledger row proceed as drafted.
