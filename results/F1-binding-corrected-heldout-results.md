# F1 results: binding-corrected clearance arm, held-out, stratified

Run 2026-12-16. Pre-registration:
`docs/prereg/F1-binding-corrected-heldout.md` (sha256
c6ca3f6147bc734e95f75c30f2501465f3245c613604fc7e8e3baa45672ea7d8, sealed before
scoring). Code path: `human_pk_translation.score(..., binding_corrected=True)`.

## Scope found at run time
The ledger called the held-out binding-corrected arm "host-pending/unscored".
That is now stale: 5 held-out drugs carry both a sourced physchem record and
human CL truth in-repo and ARE scorable here: alprazolam, diazepam, imipramine,
nomifensine, venlafaxine (n=5). fluphenazine has physchem but no truth; stays
host-pending. Rb = 1.0 for all five, so only the fu_mic (logP-driven) term is
active here; the blood:plasma term does nothing on this set.

## Per-drug (CL, L/h/kg; signed = log10(pred/obs), negative = under-predicts)
| drug | obs | frozen pred | frozen fold | frozen signed | corr pred | corr fold | corr signed |
|---|---|---|---|---|---|---|---|
| alprazolam (non-base) | 0.74 | 2.19 | 2.96 | +0.47 | 3.19 | 4.32 | +0.63 |
| diazepam (non-base) | 0.38 | 0.08 | 4.51 | -0.65 | 0.11 | 3.43 | -0.54 |
| imipramine (base) | 13.0 | 1.09 | 11.89 | -1.08 | 1.91 | 6.79 | -0.83 |
| nomifensine (base) | 22.0 | 7.86 | 2.80 | -0.45 | 8.86 | 2.48 | -0.39 |
| venlafaxine (base) | 14.0 | 13.26 | 1.06 | -0.02 | 14.38 | 1.03 | +0.01 |

## Aggregate (n=5)
- GMFE frozen: **3.420** (reproduces ledger V17 exactly).
- GMFE binding-corrected: **3.033**.
- Same-drugs leave-one-out mean baseline: **7.688** (both arms beat the mean).

## Stratified
- BASES (imipramine, nomifensine, venlafaxine, n=3): GMFE 3.275 -> **2.587**;
  median signed -0.447 -> **-0.395** (less under-prediction).
- NON-BASES (alprazolam, diazepam, n=2): GMFE 3.650 -> **3.848** (worse);
  median signed -0.092 -> +0.050.

## Verdict against the pre-registered criterion
PASS, modestly and with a caveat.
(a) Held-out GMFE does not worsen: 3.420 -> 3.033. PASS.
(b) Bases' median under-prediction moves toward 0: -0.447 -> -0.395. PASS.

## Honest reading
1. The correction is directionally right for bases but the effect is SMALL, and
   it does not solve the failure: imipramine is still ~6.8-fold low.
2. Mechanism caveat: with Rb=1 everywhere, fu_mic only inflates every drug's
   CLint uniformly (fu_mic < 1 raises CLint_u). It helps on this set only
   because the under-predicted drugs happen to be the bases; it WORSENS the one
   over-predicted non-base (alprazolam, +0.47 -> +0.63). This is not a
   base-specific mechanism, it is a uniform upward shift that happens to move
   the dominant (under-prediction) direction. On an expanded set with
   over-predicted bases, fu_mic alone could hurt. This is the key thing F2 must
   test.
3. Deviation disclosed: the prereg said class from physchem.json pKa, but
   physchem.json carries no pKa for nomifensine or alprazolam (None). imipramine
   (9.5) and venlafaxine (9.5) are bases and diazepam (3.4) non-base from the
   repo field; nomifensine (base) and alprazolam (non-base) rest on literature
   pKa. The base-improvement conclusion holds even restricted to the two
   repo-confirmed bases.
4. n=5 (3 bases) cannot establish significance. This is directional evidence
   that the correction is worth carrying into F2 (expanded held-out set), not a
   confirmatory result. It does NOT yet justify promoting the correction to the
   frozen arm.

## Next
F2: expand the held-out set so the fu_mic-only-vs-fu_mic+Rb question and the
over-predicted-base case can actually be tested. Investigate imipramine's
residual ~7-fold miss (non-CYP/extrahepatic clearance, not a binding term).
