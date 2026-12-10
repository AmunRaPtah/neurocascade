# P-37 addendum: the pre-registered calibration-expansion candidate set

Status: pre-registered. Written 2026-12-10, after the eligibility audit but
BEFORE any truth CL or plasma fu value is sourced for a candidate drug. Supersedes
section 6 of `docs/prereg-p37-calibration-coverage.md`. Binds which drugs may
enter the calibration set and by what rule.

## 0. Correction to the main prereg

Section 6 of the prereg speculated that the lever for expanding n was "relaxing
the matrix / enzyme-route filter". The eligibility audit of
`src/neurocascade/benchmark/human_pk_translation.py` found that speculation
wrong, and this addendum records the correction honestly rather than editing the
sealed document.

The IVIVE input-eligibility filter is doing correct science and is NOT relaxed:

- It rejects `mL.min-1.kg-1` rows because those are a per-body-weight clearance
  OUTPUT, not a per-mg intrinsic clearance input (e.g. aripiprazole, brexanolone,
  levomilnacipran, pimavanserin, zuranolone are recorded this way).
- It rejects censored rows (`relation` of `<` or `>`: basimglurant, nortriptyline).
- It rejects reactive-metabolite / GSH / TDI partial-rate rows, which are not a
  net metabolic CLint (olanzapine's only human rows are these).
- It rejects S9, cytosol, and non-per-mg microsomal units.
- It hard-blocks ziprasidone by enzyme route (predominantly aldehyde-oxidase
  cleared; AO is cytosolic and absent from the liver-microsome assay, so a
  microsomal CLint cannot predict its human CL). This is mandatory and permanent.

None of these is loosened. Doing so would feed the well-stirred equation an input
it is not, which is exactly the overclaim the arm exists to refuse.

The real lever is sourcing the missing MEASURED quantity for train drugs whose
IVIVE INPUT is already valid, under provenance discipline. The split
(130 train / 55 held-out, sha256-pinned) does not change: every candidate below
is already a train drug, so no held-out compound is touched and the frozen split
hash stays valid.

## 1. The outcome-independent inclusion rule (fixed before sourcing)

A train drug is an expansion candidate if and only if, in the current benchmark,
it already passes **Gate A** (a usable human liver CLint: microsomal
`mL.min-1.g-1` or hepatocyte `uL.min-1.(10^6cells)-1`, `relation` `=`, liver/
hepatic, no reject token) and **Gate C** (not enzyme-route blocked), and fails
ONLY on a sourceable gate: **Gate D** (no human truth CL) and/or **Gate B** (no
single human plasma fu). The missing quantity is then sourced from the literature
for EVERY candidate on this list, not a subset chosen after seeing a residual.

This rule is mechanical: it is a property of the existing records, decided by the
audit, and cannot be steered by where a newly-sourced truth value lands.

## 2. The frozen candidate list

**Tier 1 (input already valid; source only the missing measured quantity):**

| drug | has (current) | must source | would add |
|---|---|---|---|
| bupropion | CLint, fu | human truth CL | calibration drug |
| buspirone | CLint, fu | human truth CL | calibration drug |
| mardepodect | CLint, fu | human truth CL | calibration drug |
| pimozide | CLint, fu | human truth CL | calibration drug |
| thioridazine | CLint, fu | human truth CL | calibration drug |
| benperidol | CLint, truth CL (8.3) | human plasma fu | calibration drug |
| prochlorperazine | CLint, truth CL (16.0) | human plasma fu | calibration drug |
| duloxetine | CLint | human plasma fu AND truth CL | calibration drug |
| mianserin | CLint (hepatocyte) | human plasma fu AND truth CL | calibration drug |
| vortioxetine | CLint | human plasma fu AND truth CL | calibration drug |

Tier 1 is 10 drugs. If all source cleanly, n goes 15 -> 25, clearing the n>=19
finite-95%-band threshold and the n>=23 (>=0.85) sample-size target.

**Tier 2 (input needs a RE-SOURCED raw CLint; higher risk, done only if Tier 1
under-delivers):** aripiprazole, basimglurant, brexanolone, levomilnacipran,
pimavanserin, zuranolone, agomelatine. Each currently records a per-kg or
censored or bare-unit CLint; Tier 2 means sourcing the primary per-mg microsomal
CLint measurement, which is re-sourcing an INPUT and is more error-prone than
sourcing a truth CL. Tier 2 is a separate pass and is not begun until Tier 1 is
sealed and scored.

Permanently excluded, recorded for completeness: **ziprasidone** (Gate C, aldehyde
oxidase) and **olanzapine** (only reactive-metabolite partial-rate CLint rows).

## 3. Sourcing discipline (per candidate, before any band is recomputed)

1. Every value comes from the literature via `knowledge-base` / `paper-lookup`,
   never from recall, with a resolvable citation (PMID / PMC / DOI). `cite-check`
   must pass on the written record before it is committed.
2. Human IV (or oral with bioavailability) plasma clearance for truth CL; human
   plasma unbound fraction (fu, not blood) for fu, matched to the units the arm
   expects. The measured value, its source, and its provenance are recorded in
   the drug's ADME/truth record in the exact schema the filter reads.
3. The sourced values are produced for ALL Tier 1 candidates first, then the set
   is sealed (sha256) and the bands recomputed in one pass. No drug is added,
   and no value is revised, after seeing its effect on coverage.
4. A second reader (an independent verification pass) checks each sourced number
   against its cited source before the recomputation is committed. The agent that
   sources a value is not its only reviewer.

## 4. Pre-committed analysis after sealing

Once Tier 1 is sealed and the bands are recomputed:

- Report the new n, the recomputed 80% and 95% finite bands (the 95% band is
  expected to become finite at n>=19), and the LODO coverage with its new
  Clopper-Pearson 95% CI, graded against the claim-licensing rule in prereg
  section 5 (CI lower bound must clear the level).
- State plainly whether the lower bound now clears any of the 0.70 / 0.80 / 0.85
  bars. If it does not, the reported conclusion remains "honest, not yet
  calibrated", regardless of how much n grew.
- Held-out coverage is NOT re-scored as part of this expansion: the held-out set
  stays sealed and is peeked only under its own logged pass.

## 5. Sourcing outcome (2026-12-10, recorded after sourcing)

The Tier 1 sourcing pass ran under the section 3 discipline. The local
`knowledge-base` (Aqueduct) corpus was unavailable (its data volume is not
mounted), so all values came from `paper-lookup` (Europe PMC / PubMed) plus the
Lombardo-Obach 2018 human IV PK database matched by InChIKey. The pass did NOT
clear the bar for the set, and this section records the negative result rather
than injecting borderline values to inflate n.

| drug | quantity needed | best public evidence | verdict |
|---|---|---|---|
| vortioxetine | CL and fu | CL/F 30-41 L/h (mean 33) with measured F 75% from the same source (CL ~= 25 L/h ~= 5.9 mL/min/kg); fu ~0.01 (Chen 2018, PMID 29189941) | qualifies on the oral+F rule; HELD (see below) |
| duloxetine | CL and fu | CL/F 114 L/h (Sharma 2000, PMID 10664922) but F is label-only (~50%, range 32-80%, not measured in the CL study); fu ~0.04 from a secondary review | hold: F too uncertain to derive systemic CL |
| mianserin | CL and fu | only apparent oral CL with units garbled in every machine-readable copy; no accessible F; IV-derived CL in blocked full text (Shami 1983, PMID 6824562) | exclude: value not recoverable at standard |
| bupropion | CL | CL/F 221 L/h (Zhang 2019, PMID 30520001) but no established absolute F and no human IV data | fail: true CL cannot be derived |
| buspirone | CL | review value 1.7 L/h/kg ~= 28 mL/min/kg exceeds hepatic blood flow, F ~4% (Mahmood 1999, PMID 10320950; Gammans 1986, PMID 3515929) | fail: not a hepatic systemic CL |
| pimozide | CL | primary source paywalled, abstract qualitative only (Desta 1999, PMID 9951426); oral-only, low F | not found at standard |
| thioridazine | CL | primary source paywalled, abstract qualitative only, dose-nonlinear (Chakraborty 1989, PMID 2600782); oral-only | not found at standard |
| mardepodect | CL | human dosing oral-only; papers report PDE10A occupancy and concentration, never a clearance (Delnomdedieu 2017, PMID 28122201) | not found |
| benperidol | fu | present in Lombardo 2018 IV DB (CL 8.3, Vdss 3.8) but human fu field empty; only computationally predicted fu exists | not found at standard |
| prochlorperazine | fu | present in Lombardo 2018 IV DB (CL 16.0, Vdss 22.0) but human fu field empty; only computationally predicted fu exists | not found at standard |

Predicted (not measured) values from DrugCentral's PK-AZ model were deliberately
excluded for pimozide, benperidol and prochlorperazine: a computational estimate
cannot enter a set used to test calibration.

**Conclusion.** The limiting factor is structural, not the eligibility filter.
The CNS drugs that carry a valid in-vitro CLint input are overwhelmingly
oral-only, so the human IV systemic clearance the truth field
(`cl_mL_min_kg`, systemic CL) requires does not exist in the public literature
for them, and the measured human plasma fu is likewise absent for the two drugs
that already have a truth CL. At most one candidate (vortioxetine) clears the
pre-registered oral+F rule, which would take n from 15 to 16 and clear no new
threshold (the 95% band still needs n>=19; the 0.85 target still needs n>=23).

Because a single addition clears no threshold and its fu is from a review rather
than a primary binding study, vortioxetine is HELD rather than injected: adding
it would change the frozen benchmark's provenance homogeneity (every current
calibration drug is IV-derived) for no change in what can be claimed. The
calibration set therefore stays at n=15 and the reported state remains "honest
interval under substantial uncertainty; coverage not yet demonstrated".

**Implication for the path to calibration.** This is itself an answer to Zhu's
concern: for this compound class the honest-not-calibrated state cannot be
upgraded by literature data-sourcing alone, because the IV truth is absent. Two
routes remain, each its own pre-registered pass: (a) obtain the paywalled
Lombardo-Obach 2018 supplement to confirm whether measured human fu is populated
there for benperidol and prochlorperazine (which already have a truth CL), which
would add up to two IV-consistent drugs; (b) widen candidate selection to
compounds that already carry BOTH a valid in-vitro CLint AND a human IV systemic
CL, rather than the oral-only CNS set, accepting that this moves outside the
current therapeutic focus. Neither is run here.
