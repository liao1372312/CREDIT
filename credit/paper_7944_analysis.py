"""Table 4. Episode-weighted gains with paired source-group bootstrap SEs."""
from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal

import numpy as np

from .paper_7944_protocol import PAPER_7944

BOOTSTRAP_RESAMPLES = 10_000
NORMAL_95 = 1.96
DISPLAY_STEP_PP = Decimal("0.05")


def format_table4_interval(paired_difference: float, half_width_95: float) -> dict[str, str]:
    """Convert proportions to percentage points and round only the half-width.

    At 2,000 paired binary episodes the observed gain is already a multiple
    of 0.05 percentage points. Exact half-step ties round up.
    """
    gain = Decimal(str(paired_difference)) * 100
    steps = Decimal(str(half_width_95)) * 100 / DISPLAY_STEP_PP
    width = steps.to_integral_value(rounding=ROUND_HALF_UP) * DISPLAY_STEP_PP
    low, high = gain - width, gain + width
    return {"gain": f"{gain:+.2f}", "half_width_95": f"{width:.2f}",
            "lower_95": f"{low:.2f}", "upper_95": f"{high:.2f}",
            "ci_95": f"[{low:.2f}, {high:.2f}]"}


def paired_cluster_interval(incumbent, challenger, source_groups, *, workload: str,
                            seed: int) -> dict:
    """Compute the observed challenger-minus-incumbent gain and a normal 95% CI.

    For Table 4 pass Direct-Sandbox as incumbent and CREDIT as challenger.
    Raw estimates are proportions. Only display_pp uses rounded percentage points.
    """
    spec = next((row for row in PAPER_7944.workloads if row.name == workload), None)
    if spec is None:
        raise ValueError("unknown registered workload")
    baseline = np.asarray(incumbent, dtype=float)
    candidate = np.asarray(challenger, dtype=float)
    groups = np.asarray(source_groups, dtype=str)
    if (baseline.shape != candidate.shape or baseline.ndim != 1 or
            len(baseline) != spec.test_episodes or groups.shape != baseline.shape or
            not np.isfinite(baseline).all() or not np.isfinite(candidate).all() or
            np.any((baseline < 0) | (baseline > 1)) or
            np.any((candidate < 0) | (candidate > 1)) or
            np.any(groups == "")):
        raise ValueError("aligned binary paired final-test outcomes and groups are required")
    if not np.all(np.isin(baseline, (0, 1))) or not np.all(np.isin(candidate, (0, 1))):
        raise ValueError("final-test success outcomes must be binary")
    labels, inverse = np.unique(groups, return_inverse=True)
    if len(labels) != spec.test_source_groups:
        raise ValueError("source-group count differs from the registered final test")
    differences = candidate - baseline
    counts = np.bincount(inverse, minlength=len(labels))
    sums = np.bincount(inverse, weights=differences, minlength=len(labels))
    rng = np.random.default_rng(seed)
    # Draw whole groups with replacement. Repeated groups contribute all
    # their paired episodes each time, including to the replicate denominator.
    draws = rng.integers(0, len(labels), size=(BOOTSTRAP_RESAMPLES, len(labels)))
    replicated = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    gain = float(differences.mean())
    bootstrap_se = float(replicated.std(ddof=1))
    half_width = NORMAL_95 * bootstrap_se
    return {"paired_difference": gain, "bootstrap_se": bootstrap_se,
            "half_width_95": half_width, "interval_method": "normal_bootstrap_se",
            "lower_95": gain - half_width, "upper_95": gain + half_width,
            "display_pp": format_table4_interval(gain, half_width),
            "source_groups": len(labels), "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "episodes": len(differences)}
