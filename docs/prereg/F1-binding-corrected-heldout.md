# Pre-registration: F1 binding-corrected clearance arm, held-out, stratified by class

Sealed 2026-12-16, BEFORE any held-out fold-error or GMFE was computed.

## Question
Does the P29.6 binding correction (CLint_u = CLint / fu_mic; fu_b = fu_p / Rb)
reduce the frozen IVIVE arm's systematic UNDER-prediction of clearance for
lipophilic bases, on the frozen P28.1 held-out split?

## Held-out drugs scorable here (fixed before analysis)
Exactly the held-out drugs with BOTH a sourced physchem record (fu_mic/Rb) and
human CL truth present in this sandbox: alprazolam, diazepam, imipramine,
nomifensine, venlafaxine (n=5). fluphenazine has physchem but no truth here;
it stays host-pending and is NOT counted.

## Stratification (fixed before seeing errors)
- BASES (lipophilic bases, pKa_basic > 8 at pH 7.4): imipramine, nomifensine,
  venlafaxine (n=3).
- NON-BASES (neutral / non-ionised at pH 7.4): alprazolam, diazepam (n=2).
Class is assigned from the physchem.json pKa/ionisation already in the repo,
not chosen after seeing results.

## Metrics (fixed)
1. Held-out GMFE of the binding-corrected CL arm over the 5 drugs.
2. Same metric for the frozen (uncorrected, fu_mic=Rb=1) arm, same 5 drugs.
3. Leave-one-out same-drugs geometric-mean-of-observed baseline (the floor).
4. Per class: GMFE and the MEDIAN SIGNED log10(predicted/observed), where a
   negative value is under-prediction. Reported for bases and non-bases.

## Pre-registered success criterion
The correction PASSES F1's directional test iff, versus the frozen arm:
(a) held-out GMFE over the 5 drugs does not worsen, AND
(b) the median signed log10(pred/obs) for the 3 bases moves toward 0 (less
    under-prediction).
Explicitly acknowledged: n=5 (3 bases) cannot establish significance. This is
descriptive, directional evidence to decide whether the correction is worth
scoring on the expanded held-out set (F2), not a confirmatory result.

## What would FALSIFY the fix
If the correction leaves the bases' under-prediction unchanged, or over-corrects
them into over-prediction, or worsens overall GMFE, F1 records that as an
informative negative and the correction is not promoted.
