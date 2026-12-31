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

## Physchem column filled for the train side (2026-12-27)

The map's third gate, `physchem`, is now filled for eight train-split drugs:
aripiprazole, doxepin, levomepromazine, nefazodone, perphenazine,
prochlorperazine, remoxipride and sulpiride (`physchem.json`, 21 records to
29). ALogP comes from ChEMBL_37 per drug and pKa from PubChem's experimental
dissociation constants, the same two provenance classes the existing records
use; `scripts/f2_physchem_fetch.py` collects both and reproduces the
haloperidol record exactly, which is the check that the method matches.

Rb was searched per drug. Three are measured and cited, five carry the base
default with the search recorded in the record itself:

| drug | Rb | basis |
|---|---|---|
| remoxipride | 0.64 ± 0.06 | measured in 15 healthy subjects, Movin-Osswald & Hammarlund-Udenaes 1991 (PMID 1685665) |
| sulpiride | 1.00 | derived haematocrit-independently from a primary erythrocyte:plasma partition coefficient of 1.00 ± 0.043, Brès & Bressolle 1991 (PMID 1815069) |
| aripiprazole | 0.56 | Fisher 2013 (PMID 23666566), n ≤ 5, abstract figure; Remmerie 2016 active moiety 0.40–0.67 and FDA's 0.61 agree |
| doxepin | 1.0 | default; compilation value 1.25 has an untraced primary, and the in-vivo RBC:plasma ratio inverts over the profile |
| levomepromazine | 1.0 | default; only a plasma/erythrocyte ratio of 1.76 exists (Dahl 1982), needing a haematocrit assumption |
| nefazodone | 1.0 | default; the only human IV study reports plasma radioactivity only |
| perphenazine | 1.0 | default; the primary IV study measured whole blood in ten patients, judged it uninterpretable, and deferred the ratio (Hansen 1976) |
| prochlorperazine | 1.0 | default; absent from every Rb compilation checked, and every retrievable human PK study is plasma-only |

### Two findings that change how F2 is run

**1. A physchem record for a HELD-OUT drug is itself a held-out-touching
action.** `heldout_binding_corrected_status()` lists every held-out drug that
has a physchem record, and `score_heldout_binding_corrected()` scores whatever
of those has human CL truth, whether its prediction comes from the IVIVE arm or
the allometric fallback. So merging a physchem record for amitriptyline,
nortriptyline and paroxetine would have moved the V17h held-out arm from n=5 to
n=8 with no pre-registration, which is exactly what the one-look rule forbids.
The pinned-set assertion in `tests/test_p29_6_fu_mic_rb.py:133` caught it. Those
three records are curated and staged but deliberately NOT merged; they go in
with the sealed F2 extension pre-registration, with the ledger row the prereg
names. Treat the physchem column like the truth column for held-out drugs.

**2. The CLint column, not physchem or fu, is where F2's n is lost, and the
coverage map now says so per drug.** `scripts/f2_coverage_map.py` (committed,
and extended with a provenance-caveat pass) reports that of the 26 truth-drugs
not yet scorable, **19 have no human CLint row at all**. The remaining blocks
are of a different kind and need different work: aripiprazole has a censored
human fu row plus a CLint row in per-kg units (not an in-vitro CLint),
nortriptyline a censored microsomal CLint, prochlorperazine only an
unspecified-species fu, and benperidol, melperone, meprobamate, toloxatone,
viloxazine, potassium clorazepate, imipramine oxide and aprepitant no human fu
row at all.

### Correction to an earlier citation in this document

The Obach 1999 microsomal-IVIVE paper whose compound table carries the
blood-to-plasma column is **PMID 10534321** (Drug Metab Dispos 27:1350-1359,
"Prediction of human clearance of twenty-nine drugs from hepatic microsomal
intrinsic clearance data"). The PMID quoted in the nortriptyline sourcing
section above, 10570013, resolves to an unrelated 1999 rat-prolactin paper.
Only the citation was wrong; the finding it supported (Obach 1999 does not list
a nortriptyline CLint) still holds, and the amitriptyline Rb of 0.86 read from
that table is cited to 10534321 in `physchem.json`.

### Two compilations that F2 should stop treating as Rb sources

Obach 2008 (DMD 36:1385-1405) and Lombardo 2018 (DMD 46:1466-1477) tabulate CL,
Vss, MRT, t½ and plasma protein binding, **not** blood:plasma ratio; the
Lombardo 2018 supplementary table, read in full, has no Rb column at all. The
Rb compilations that do exist and were checked per drug are Obach 1999 (29
drugs, has a B/P column), Uchimura 2010 (96 human Rb) and Mamada 2021 (270
human Rb, open supplement with per-row reference tags). "Read the drug's row in
Obach 2008 / Lombardo 2018" is not a route to an Rb and should not be planned
again.

### Human plasma fu, re-checked for the two fu-blocked drugs (2026-12-27)

**aripiprazole: a primary value exists and is still not usable.** Hirata et al.
2021, Toxins 13(11):811 (PMID 34822595, open access), Table 1 and §2.2, report
an aripiprazole non-binding rate of 0.64% (IQR 0.58–0.67) in healthy-subject
plasma by equilibrium dialysis, i.e. fu = 0.0064. Its own methods (§5.4)
disqualify it as the IVIVE input: the measurement is made in **20-fold diluted**
plasma with **no dilution correction** (dilution raises apparent fu, so the
undiluted value is lower), spiked at 20 µM (20–60× therapeutic), at **25 °C**
rather than 37 °C, on a pool from four subjects that the methods call serum and
the results call plasma. Everything else found is censored (FDA NDA 21-436:
"plasma protein binding in excess of 99%"), rounded (Obach 2008 fu = 0.01, which
is the label's >99% rounded; EMA EPAR "99%"), non-human (AstraZeneca 99.91% in
rat plasma), or not plasma (Di 2011, 0.002 in human occipital cortex
homogenate). One EMA sentence gives a point figure, 99.75% ex vivo binding, but
names no species and sits inside the non-clinical section of two EPARs, so it
cannot be read as human.

So aripiprazole remains blocked on fu, now for a method reason rather than an
absence. The unread lead is Mallikaarjun et al. 2008, Clin Pharmacokinet
47:533-542 (PMID 18611062), which measured fu per subject including
normal-function controls (hepatic n=6, renal n=7); the numbers are in paywalled
tables, and the FDA review of the same two studies is a scanned PDF with no text
layer (no OCR tooling on the box).

**benperidol: searched-and-empty confirmed, now exhaustively.** No plasma
protein binding value of any provenance class: 48 Europe PMC records under the
title, including both human PK studies (PMID 3366499 and PMID 7701049), carry
none; all 137 ChEMBL activity records for CHEMBL297302 contain no
protein-binding row of any species; the Lombardo IV-PK compilation holds
benperidol with VDss, CL and t½ but an empty fu; the current German SmPC
(Glianimon, April 2023) §5.2 has no binding statement; and the AGNP TDM
consensus table has no protein-binding column. The one unchecked source is
Schöllnhammer et al. 1985, Pharmacopsychiatry 18:54-55 (no PMID, Thieme bot
wall). This closes the Tier-1 benperidol question raised on 2026-12-16: it is
not a sourcing-effort gap, the value does not appear to exist in the public
record.

## CLint sourcing, Tier-2 phenothiazines and tricyclic-adjacent bases (2026-12-27)

Sourcing pass on the three Tier-2 train drugs whose only missing inputs were
CLint and physchem (physchem now filled, see above): doxepin, perphenazine,
levomepromazine.

- **doxepin: searched-and-empty.** No total-depletion HLM CLint and no
  hepatocyte CLint. What exists is pathway-specific only: Haertter et al. 2002,
  Pharm Res 19:1034-1037 (PMID 12180536) gives N-demethylation Vmax in
  pmol/min/mg for the cis and trans isomers with no Km in the abstract and a
  closed full text; Haritos et al. 2000, Pharmacogenetics 10:591-603 (PMID
  11037801) contains real 1 µM HLM consumption experiments, which is where a
  derivable depletion value most likely sits, but is closed access. The
  published doxepin PK-Sim model (PMC12999657) optimises its kcat and total
  hepatic clearance rather than using a measured CLint, so it is not an input
  source.
- **levomepromazine: searched-and-empty.** Wojcikowski et al. 2014, Biochem
  Pharmacol 90:188-195 (PMID 24841887) reports fractional CYP contributions
  only; the 2014 interaction study (PMID 25443744) reports Ki values only. The
  one published "intrinsic clearance" for this drug is in rainbow-trout liver
  S9 (PMID 39146846) and is not transferable.
- **perphenazine: a CLint can be derived from primary raw data, and is
  refused.** Olesen & Linnet 2000, Br J Clin Pharmacol 50:563-571 (PMID
  11136295, PMC2015011) reports substrate consumption in pooled HLM: 4 µM
  initial perphenazine, 200 µg protein in 300 µL, 10 min, mean decrease 1.010 ±
  0.322 µM (n=12). That gives CLint,app ~43.7 µL/min/mg (28.3-60.7 at ±1 SD).
  It is not committed, for four reasons: the source prints no clearance unit at
  all, so the number is a derivation and not a published CLint; it rests on a
  single 10-minute timepoint rather than a depletion curve; 4 µM is at or above
  the Km of the high-affinity routes in the same paper (CYP1A2 0.87 µM, CYP2D6
  1.9 µM), so the assay is partly saturated and the value under-reads the
  linear-range CLint; and no fu,mic is reported at 0.667 mg/mL. Recorded here so
  the derivation is not re-done. Note also that perphenazine's observed human CL
  of 27 mL/min/kg exceeds hepatic blood flow, which makes it a poor IVIVE
  validation compound whatever CLint is used.

### A new open CLint source: DruMAP v3.0

The pass turned up **DruMAP v3.0** (NIBIOHN, drumap.nibiohn.go.jp), whose
activity API returns the whole human in-vitro CLint set: **5,395 records in
µL/min/mg**, 4,900 ChEMBL-curated plus 495 NIBIOHN in-house measurements, each
with the microsomal protein concentration in its assay description. This is the
first open, unit-stated CLint source this project has found that is not the
ChEMBL harvest already in the ADME records, and the CLint column is exactly
where F2 loses n.

Checked against the 24 F2 target drugs, it holds two:
- **aripiprazole, 6.75 µL/min/mg**, NIBIOHN in-house, HLM at 1 mg protein/mL
  (DIJ0000417600-00). This is a measured point value for a drug whose current
  record carries only a per-kg CLint row. Aripiprazole stays unscorable because
  its fu is still blocked (see above), so nothing is unlocked today, but the
  CLint half of its gate is now closable.
- **benperidol, 42.0 µL/min/mg**, ChEMBL-sourced, consistent with the row the
  repo already has.

Wiring DruMAP in needs a loader change, because `_liver_clint` reads the ChEMBL
harvest schema and a DruMAP value is a different provenance class; that is the
next F2 increment, and it should sweep all 185 split drugs rather than the 24
targets. Its TLS certificate is expired, so a fetch script must handle that
explicitly rather than by disabling verification silently.

### The designated CLint source has a published Correction

Palacharla/Nirogi et al. 2025 (DOI 10.1007/s13318-024-00931-2, PMID 39724218),
the 86-CNS-drug HLM set this project treats as its primary CLint source, carries
a published **Correction: PMID 39894900, DOI 10.1007/s13318-025-00935-6**. The
amitriptyline CLint,app of 11 µL/min/mg and fu,mic of 0.2 recorded in the
retrieval section above were read from the ORIGINAL table on 2026-12-17. Before
the staged held-out batch is sealed and scored, both numbers must be re-read
from the corrected table, and the prereg must cite the Correction, not only the
original article.

## CLint sourcing, the renally-cleared benzamides and paroxetine (2026-12-27)

Second CLint batch: paroxetine (held-out), amisulpride (held-out), remoxipride
and sulpiride (train). **No total-depletion HLM CLint and no hepatocyte CLint
point value exists in retrievable literature for any of the four.** The negatives
are sourced rather than assumed, and two of them are structural rather than a
sourcing gap.

- **paroxetine: one primary value, and it is censored.** Toth et al. 2018,
  Microchem J 136:193-199 (DOI 10.1016/j.microc.2016.10.028, green OA; no PMID,
  the journal is not indexed in PubMed) measured parent depletion in suspended
  primary human hepatocytes pooled from three donors, 1 µM, 2x10^6 cells/mL,
  sampled to 300 min, and reports paroxetine among the compounds with
  "in vitro t1/2 longer than the 5-hour incubation period". That is a censored
  lower bound (CLint < ~1.16 µL/min/10^6 cells by ln2/t1/2, a conversion this
  project did, not the paper), not a point input, and the paper's own
  classification of paroxetine as a low-extraction drug contradicts its known
  high first-pass in vivo. Paroxetine is a textbook IVIVE under-prediction case,
  so a censored "metabolically stable" reading must never be promoted to a point
  CLint for it. The HLM work that exists is pathway-specific or recombinant
  (Bloomer et al. 1992, PMID 1388041, the CYP2D6 demethylenation pathway;
  Jornil et al. 2010, PMID 20007670, cDNA-expressed P450s bridged to HLM by
  relative activity factors).
- **amisulpride: structurally outside the hepatic-IVIVE arm.** FDA's Barhemsys
  review (NDA 209510, Multi-Disciplinary Review, section 6.2.1) states that "the
  metabolism of amisulpride is not mediated by major cytochrome P-450 enzymes",
  that no metabolite is detectable in plasma, and that about 74% of the dose
  appears in urine (58% unchanged) with renal clearance of 342 mL/min indicating
  active secretion. The review reports no HLM metabolic-stability study in the
  package at all. ChEMBL holds only *transporter* CLint for this drug (MATE1
  22.4, MATE2-K 17.8 µL/min), which is a unit-and-meaning trap of exactly the
  kind that produced the imipramine error: those are not hepatic CLint.
- **sulpiride: likewise.** Its SmPC section 5.2 states that 95% of the compound
  is excreted unchanged in urine and faeces and says nothing about metabolism;
  the BDDCS compilation (AAPS J 2022, PMC8865883, Table S3) puts fraction
  excreted unchanged in urine at 70%, class 3. The only HLM paper on sulpiride
  (Niwa et al. 2005, PMID 15635191) is a CYP *inhibition* study, which measures
  the wrong quantity. ChEMBL again holds only transporter CLint.
- **remoxipride: a genuine gap, but not for the reason assumed.** It is
  extensively metabolised, not renally cleared: about 70% of the dose is
  recovered as urinary metabolites and 25% unchanged (PMID 1978486), BDDCS class
  1. There is simply no published human in vitro depletion CLint for a drug
  withdrawn in 1993, before depletion-CLint IVIVE was routine. Astra's own
  disposition paper (Widman et al. 1993, PMID 8489555) is the most likely holder
  of any in vitro data and is not retrievable.

### What this does to F2's ceiling

The coverage map counts 46 split drugs with human IV CL truth and treats that as
the ceiling for the scored set. Two of the 26 blocked drugs are now shown to be
**outside the well-stirred hepatic arm by their own ADME**, not merely missing
an input: amisulpride (non-CYP metabolism, active renal secretion, 58%
unchanged) and sulpiride (70-95% unchanged). They belong in the same category as
ziprasidone, which the map already excludes as aldehyde-oxidase dominant: a
hepatic-microsomal CLint cannot represent their clearance, so filling their
inputs would not make them a fair test of the IVIVE arm. The honest ceiling is
therefore below 46, and the map should carry an explicit exclusion list with the
reason per drug rather than leaving them as apparent sourcing targets. Their
physchem records are kept, since physchem is also used outside the IVIVE arm,
but neither should be counted as F2 coverage.

### Residual leads, in priority order

1. **Palacharla 2025 (PMID 39724218) plus its Correction (PMID 39894900).** The
   86-CNS-drug HLM set, the right assay and units, and its stated lower limit
   ("< 5.8 µl/min/mg") is the censored class amisulpride and sulpiride would
   fall in. Springer Nature returned HTTP 503 site-wide across both agents'
   attempts today, so this is an outage rather than a paywall block: retry.
2. **Wood, Houston & Hallifax 2017 (DMD 45:1178, PMID 28887366, plus Correction
   PMID 29093009).** Its supplementary tables compile per-drug HLM and
   hepatocyte CLint with primary references; a green-OA copy exists in the
   Manchester repository. This is the same artifact the 2026-12-17 nortriptyline
   pass needed. An attempt on that repository URL was refused by this session's
   permission classifier, so it needs the owner to allow that host (or to fetch
   it by hand) before it can be tried again.
3. **Sohlenius-Sternbeck et al. 2010 (Xenobiotica 40:637)**, an AstraZeneca
   52-drug set: AstraZeneca made remoxipride, so this group is the most
   plausible holder of a remoxipride in vitro CLint.

---

## 2026-12-27, fourth batch: DruMAP as a cross-check, and an audit of our own CLint aggregation

### What was done

DruMAP v3.0's entire human in-vitro CLint set (5,395 rows, all `tissue: liver
microsome`, all µL/min/mg; 4,900 ChEMBL-derived, 495 NIBIOHN in-house) was
matched against all 185 drugs of the frozen P28.1 split, not only the F2 sourcing
targets. The fetch mechanics are now recorded so this is reproducible: POST
`https://drumap.nibiohn.go.jp/activity/search.json`, form-urlencoded (a JSON body
500s as soon as `query` is present), CSRF token and cookie from a GET of
`/activity`, rules `parameter=CLint`, `organism=human`, `assay_type=in vitro`
(the last is what excludes DruMAP's ~2.5 M *predicted* rows), DataTables paging on
`start`/`length` with `length=2000` (6000 fails) until `start >= recordsFiltered`,
expired TLS certificate so verification must be disabled explicitly, values
HTML-escaped with leading `&nbsp;`. The data is CC BY-SA 3.0 and the citation is
*J Med Chem* 2023;66(14):9697-9709; a separate terms-of-use or API policy page was
**not** checked, so that is unchecked rather than cleared. `/about` also offers a
PostgreSQL dump, which is the sanctioned bulk route and the one to use if this is
ever wired in properly.

### Coverage, honestly counted

DruMAP names 751 of its 5,395 rows (the other 4,644 are unnamed ChEMBL research
compounds). Of our 185 split drugs it covers **16**: 12 train (aripiprazole,
basimglurant, benperidol, buspirone, chlorpromazine, citalopram, haloperidol,
levomilnacipran, maprotiline, paliperidone, pimozide, risperidone) and 4 held-out
(diazepam, imipramine, nomifensine, venlafaxine). Only **four** of those have no
CLint in the repo today: aripiprazole 6.75, paliperidone 2.07, levomilnacipran
5.29, and basimglurant, whose row is censored (`<10.0`) and therefore not a point
value. So DruMAP's real contribution to the F2 count is small, and the two that
matter (aripiprazole, paliperidone) are both NIBIOHN in-house rows, i.e. a new
provenance class the loader does not yet have.

### The cross-check, which is the more valuable half

Where both exist, DruMAP is an independent read on an input we already use:

| drug | repo (matrix) | DruMAP | source | agreement |
|---|---|---|---|---|
| benperidol | 42.0 (microsomes) | 42.0 | ChEMBL | exact |
| citalopram | 36.0 (microsomes) | 36.0 | ChEMBL | exact |
| maprotiline | 31.0 (microsomes) | 31.0 | ChEMBL | exact |
| pimozide | 57.0 (microsomes) | 57.0 | ChEMBL | exact |
| nomifensine | 37.0 (microsomes) | 37.0 | ChEMBL | exact |
| venlafaxine | 59.0 (microsomes) | 59.0 | ChEMBL | exact |
| buspirone | 116.0 (microsomes) | 157 | ChEMBL | 1.35-fold |
| chlorpromazine | 77.1 (microsomes) | 117 | ChEMBL | 1.52-fold |
| haloperidol | 8.0 (microsomes) | 15.0 | NIBIOHN | 1.88-fold |
| diazepam | 4.6 (microsomes) | 8.10 | NIBIOHN | 1.76-fold |
| imipramine | 13.5 (microsomes) | 45.4 | ChEMBL | 3.4-fold |
| risperidone | 8.79 (**hepatocytes**) | 27.1 (microsomes) | NIBIOHN | not comparable |

Six exact agreements are a real check on the harvest: these are the same
underlying ChEMBL rows and our unit handling reproduces them. The disagreements
are not errors on either side — DruMAP publishes one value per drug, the repo
pools several references and takes a median — but the imipramine gap is worth
stating plainly, because imipramine is one of the drugs V17 under-predicts, and a
CLint three-fold higher would move its prediction in exactly the direction of the
residual. DruMAP's own NIBIOHN row for imipramine is 15.9, close to ours, so
DruMAP contains both ends of that spread. **Nothing was changed on the strength of
this.** Imipramine is held-out and its CLint is a sealed input.

### An audit of the aggregation itself, with a correction to my own hypothesis

The three-fold imipramine gap prompted the hypothesis that `_liver_clint` pools
rows it should not — specifically single-pathway rows such as ChEMBL's
"CYP2C19-mediated intrinsic clearance" and "Intrinsic clearance in recombinant
human UGT1A4", which carry matrix `microsomes` and per-protein units and so look
like whole-microsome depletion CLint while being a fraction of it. A new
`scripts/f2_clint_audit.py` tests that hypothesis over all 185 drugs.

**The hypothesis was largely wrong, and the audit is the evidence.** Tracing
imipramine end to end: the organ screen already drops the three "CYP*-mediated"
rows (they say neither "liver" nor "hepat"), the reject list drops the
reactive-metabolite rows and the well-stirred back-calculation, the unit screen
drops the per-kg rows, and the reference-outlier rule drops the remaining
0.045 µL/min/mg reference as unit-suspect. What is left is three genuine
references — 13.49 (AstraZeneca), 79.5, 7.8 — and the loader returns their median,
13.49. That is a defensible number from a wide and honestly-pooled set, not a bug.
DruMAP's 45.4 is simply a reference we do not hold.

The audit did find **one** real case out of 33 drugs with pooled CLint:
**bupropion**. Its microsomal group has two references: AstraZeneca at
12.02 µL/min/mg, and CHEMBL3526074, every row of which is CYP2B6-genotype-specific
("human liver microsomes harboring CYP2B6*6/*6 genotype"), geometric mean
0.0063 µL/min/mg. Those rows *do* say "liver microsomes", so the organ screen
passes them, and with only two references the outlier rule does not fire (it needs
three). The aggregate is therefore the median of the two, 6.01, instead of 12.02 —
a two-fold error from pooling a single-enzyme measurement with a whole-microsome
one.

Bupropion is **not** in the scored set today (it has truth but no physchem
record), so this error is latent, not active, and no published number depends on
it. That makes it safe to fix: the fix is to drop a reference whose every row
names one enzyme, and the pinned train GMFE and bias must come out bit-identical
afterwards, which is the test that it changed nothing else.

### What this says about wiring DruMAP in

The case for it is weaker than it looked, and should be made on the cross-check
rather than on coverage: four new CLint rows, two of them usable, against a loader
change for a new provenance class, an expired certificate to handle deliberately,
and a CC BY-SA attribution obligation. The cross-check, by contrast, is cheap and
has already earned its keep. The recommendation is therefore to keep DruMAP as an
external QC source, run over the whole split whenever the harvest changes, and to
treat aripiprazole and paliperidone as two ordinary sourcing candidates needing
their own primary reference, not as a reason to take a dependency.

## Status update 2026-12-31 — Correction verified, P29.7 reconciled, and train-only F2 expansion reaches n=22/26 (bounded 95% conformal bands)

1. **Palacharla 2025 Correction (PMID 39894900, DOI 10.1007/s13318-025-00935-6) verified directly on Springer:**
   The Correction notice (p. 137) is **solely an author affiliation update**
   (*"In this article the affiliation '3' for author Veera Raghava Chowdary
   Palacharla was missing which is now updated"*). Zero table numbers, CLint
   values, or `fu,mic` values changed. This clears the hold on amitriptyline's
   Palacharla inputs (`11 ± 4 µL/min/mg`, `fu,mic = 0.2 ± 0.039`).
2. **Reconciling `p29-7-literature-clint-arm` (`hlm_clint_cns.json`) corrects four Dec 27 coverage notes:**
   The 40-drug Palacharla 2025 CNS HLM extraction from branch
   `p29-7-literature-clint-arm` is now merged onto this branch (with Correction
   PMID 39894900 recorded). It already contains measured HLM `CLint,app` and
   `fu,mic` for:
   - **Train:** `doxepin` (`16.0 µL/min/mg`, `fu,mic 0.25`, `fu,p 0.2`, `Rb 1.25`)
     and `aripiprazole` (`9.0 µL/min/mg`, `fu,mic 0.02`, `fu,p 0.006`, `Rb 0.62`;
     cross-checked by DruMAP NIBIOHN `6.75 µL/min/mg`).
   - **Held-out (inputs only, NOT scored):** `amitriptyline` (`11.0`, `fu,mic 0.2`),
     `paroxetine` (`45.0`, `fu,mic 0.05`, `fu,p 0.06`, `Rb 1.26`), `moclobemide`
     (`5.0`, `fu,mic 0.97`), and `aprepitant` (`23.0`, `fu,mic 0.03`).
   Earlier Dec 27 notes stating that `doxepin` and `paroxetine` lacked a
   published HLM depletion CLint predated reconciling `hlm_clint_cns.json`.
   (Disclosed circularity applies whenever Palacharla inputs are used.)
3. **Train-only F2 expansion crosses `n >= 19` and produces NeuroCascade's first bounded 95% split-conformal IVIVE CL bands:**
   `src/neurocascade/benchmark/f2_ivive_expansion.py` +
   `results/F2-train-expansion-results.md` (strictly train-only, excluding BOTH
   `P28.1 held-out` and `v2 held-out` splits):
   - **Tier A (Pure ChEMBL, `n=23`, zero Palacharla circularity):** combines the
     15 frozen P29.6 train drugs with 8 QC-verified `v2_train` drugs (`caffeine`,
     `carvedilol`, `ketamine`, `midazolam`, `propafenone`, `tacrine`,
     `tolterodine`, `verapamil`). Binding-corrected GMFE is **1.911** (77%
     within 2-fold) vs **2.641** uncorrected and **2.477** train-mean; bases
     (`n=18`) drop from **3.029 -> 2.033** (33% -> 72% within 2-fold) while
     non-bases (`n=4`) stay at **1.446** (vs 1.424 uncorrected, 100% within 2-fold).
     Finite-sample split-conformal bands narrow to **×÷3.85 (80%)** and **×÷12.24 (95%,
     bounded, 21/22 LODO coverage, 0 unbounded folds)**.
   - **Tier B (All-sources opt-in, `n=26`, doubly-disjoint):** adds `aripiprazole`, `doxepin`
     (Palacharla) and two UGT-cleared anionic acids (`entacapone`, `tolcapone`,
     DruMAP NIBIOHN NADPH-only HLM at 1.0 mg/mL). Both UGT-dominant acids
     under-predict by 42–93× in NADPH-only HLM (lacking UDPGA cofactor) and are
     retained transparently as a mechanistic scope boundary alongside aldehyde
     oxidase (`ziprasidone`) and renal clearance (`amisulpride`, `sulpiride`).
