#!/usr/bin/env python3
"""P-37 calibration-coverage analysis (pre-registered; see docs/prereg-p37-calibration-coverage.md).

Answers one question with its uncertainty attached: how well-calibrated are the
split-conformal prediction bands the human-clearance arm reports, given the
compounds actually scored so far?

The split-conformal guarantee is distribution-free but *marginal and asymptotic*
in the calibration count n: a band built at nominal level L covers a fresh draw
with probability >= L in expectation, but a finite held-out sample can only
*estimate* the realised coverage, with a width set by the number of scored
compounds. With n_heldout = 5 that width is enormous. This script makes the
width explicit (Clopper-Pearson exact binomial CI) instead of letting a point
estimate like "5/5 covered" stand in for "calibrated".

It also reports two sample-size facts that bound what the arm can honestly claim:

  1. The conformal band at level L is *unbounded* until the calibration count n
     is large enough that ceil((n+1)*L) <= n. At L=0.95 that threshold is n=19.
     Below it the 95% band is literally [., +inf) and "coverage" is vacuous.
  2. How many held-out compounds must all be covered before the exact CI lower
     bound clears a target, i.e. before "calibrated at >= target" is defensible.

No model is run and no held-out truth is read here: the coverage COUNTS are the
already-public validation outcomes (ledger row V17 and the conformal LODO pass),
and a CI of a fixed count is deterministic. Nothing in this file scores a new
compound; expanding the calibration set is a separate, sealed step (see prereg
section 5). Run with: python3 -I scripts/p37_calibration_coverage.py
"""
from __future__ import annotations

import json
import math
import sys

try:
    from scipy.stats import beta
except Exception as exc:  # pragma: no cover - environment guard
    sys.stderr.write("scipy is required: %s\n" % exc)
    raise

# --- already-public coverage outcomes being quantified ----------------------
# (label, covered k, scored n, nominal level, arm). These are NOT recomputed
# here; they are the outcomes already recorded by the validation pipeline.
OUTCOMES = [
    ("heldout_cl_80", 4, 5, 0.80, "human-CL IVIVE, true held-out"),
    ("heldout_cl_95", 5, 5, 0.95, "human-CL IVIVE, true held-out"),
    ("lodo_cl_80", 12, 15, 0.80, "human-CL IVIVE, leave-one-drug-out"),
]

# Conformal levels the arm reports, per benchmark/conformal.py LEVELS.
LEVELS = (0.80, 0.95)


def clopper_pearson(k: int, n: int, alpha: float = 0.05):
    """Exact (Clopper-Pearson) two-sided CI for a binomial proportion.

    Uses the Beta-quantile identity; returns (lo, hi) with the degenerate
    endpoints handled exactly (lo=0 at k=0, hi=1 at k=n).
    """
    if not 0 <= k <= n or n <= 0:
        raise ValueError("need 0 <= k <= n and n > 0; got k=%r n=%r" % (k, n))
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def band_is_finite(n: int, level: float) -> bool:
    """A split-conformal band at `level` is finite iff ceil((n+1)*level) <= n.

    Mirrors conformal_quantile() in benchmark/conformal.py: the rank index is
    ceil((n+1)*level); when it exceeds n there is no finite calibration residual
    to use and the band extends to +inf.
    """
    return math.ceil((n + 1) * level) <= n


def min_n_for_finite_band(level: float, cap: int = 1000) -> int:
    for n in range(1, cap + 1):
        if band_is_finite(n, level):
            return n
    raise RuntimeError("no finite band below n=%d for level=%g" % (cap, level))


def min_n_all_covered(target_lb: float, alpha: float = 0.05, cap: int = 1000) -> int:
    """Smallest n such that an all-covered result (k=n) has CI lower bound >= target_lb."""
    for n in range(1, cap + 1):
        lo, _ = clopper_pearson(n, n, alpha=alpha)
        if lo >= target_lb:
            return n
    raise RuntimeError("target %g unreachable below n=%d" % (target_lb, cap))


def main() -> int:
    report = {"outcomes": [], "band_finite_threshold": {}, "n_all_covered": {},
              "width_vs_n_at_90pct": []}

    for label, k, n, nominal, arm in OUTCOMES:
        lo, hi = clopper_pearson(k, n)
        report["outcomes"].append({
            "label": label, "arm": arm, "covered": k, "scored": n,
            "point": k / n, "nominal": nominal,
            "ci95_lo": round(lo, 4), "ci95_hi": round(hi, 4),
            "ci95_width": round(hi - lo, 4),
            # A band only certifies its nominal level if the CI lower bound
            # clears it; a point estimate at or above nominal does not.
            "lower_bound_clears_nominal": lo >= nominal,
        })

    for level in LEVELS:
        report["band_finite_threshold"][str(level)] = min_n_for_finite_band(level)

    for target in (0.70, 0.80, 0.85, 0.90):
        report["n_all_covered"][str(target)] = min_n_all_covered(target)

    # Illustrative width shrinkage at a held observed coverage of ~90%.
    for n in (5, 10, 15, 20, 30, 40, 50, 75, 100):
        k = round(0.90 * n)
        lo, hi = clopper_pearson(k, n)
        report["width_vs_n_at_90pct"].append({
            "n": n, "k": k, "point": round(k / n, 3),
            "ci95_lo": round(lo, 3), "ci95_hi": round(hi, 3),
            "halfwidth": round((hi - lo) / 2, 3),
        })

    json.dump(report, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
