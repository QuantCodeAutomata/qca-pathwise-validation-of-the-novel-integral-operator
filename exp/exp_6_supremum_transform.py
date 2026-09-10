"""Experiment 6: Sign-transformation validation for the supremum formulation.

The infimum formulation (X, I) is related to the supremum formulation (Y, S)
by the sign flip (Y, S) = (−X, −I).

This experiment verifies that the Diamond operator gives identical values in
both coordinate systems for all three jump scenarios and several test functions.

Test cases: scenarios (a), (b), (c) from Experiment 1.
Test functions: g = 1,  g = x,  g = i,  g = x+i,  g = x·i.

Results saved to results/exp6_results.json.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Make ``src`` importable when the file is run directly from any working dir.
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

from src.operators.supremum_transform import (
    inf_to_sup_state,
    sup_to_inf_state,
    verify_inf_sup_equivalence,
    transform_jump_scenario,
)
from src.operators.singular_control_integrals import (
    classify_jump_scenario,
    jump_post_state,
    diamond_jump_contribution,
)


# ---------------------------------------------------------------------------
# Scenarios and test functions
# ---------------------------------------------------------------------------

SCENARIOS = [
    dict(label="(a)", x_pre=3.0, i_pre=1.0, delta_d=1.0),
    dict(label="(b)", x_pre=2.0, i_pre=2.0, delta_d=1.5),
    dict(label="(c)", x_pre=3.0, i_pre=1.0, delta_d=3.0),
]

G_FUNCTIONS = [
    ("g=1",   lambda x, i: 1.0),
    ("g=x",   lambda x, i: x),
    ("g=i",   lambda x, i: i),
    ("g=x+i", lambda x, i: x + i),
    ("g=x*i", lambda x, i: x * i),
]


# ---------------------------------------------------------------------------
# Coordinate transform checks
# ---------------------------------------------------------------------------

def run_coordinate_checks(verbose: bool = True) -> list[dict]:
    """Verify round-trip consistency of the coordinate transforms."""
    results = []
    if verbose:
        print("\n=== Coordinate Transform Checks ===")

    test_states = [(3.0, 1.0), (2.0, 2.0), (1.5, 0.5), (0.0, 0.0)]
    for x, i in test_states:
        y, s = inf_to_sup_state(x, i)
        x2, i2 = sup_to_inf_state(y, s)
        err = max(abs(x - x2), abs(i - i2))
        entry = {"x": x, "i": i, "y": y, "s": s, "x_rec": x2, "i_rec": i2, "error": err}
        results.append(entry)
        if verbose:
            print(f"  ({x}, {i}) → ({y:.2f}, {s:.2f}) → ({x2:.2f}, {i2:.2f})  err={err:.2e}")
    return results


# ---------------------------------------------------------------------------
# Diamond equivalence checks
# ---------------------------------------------------------------------------

def run_equivalence_checks(verbose: bool = True) -> list[dict]:
    """Check that Diamond agrees in inf and sup formulations."""
    results = []
    if verbose:
        print("\n=== Inf–Sup Diamond Equivalence ===")
        header = (f"{'Scenario':>10}  {'g':>8}  "
                  f"{'Inf value':>13}  {'Sup value':>13}  {'Error':>10}  {'Pass':>5}")
        print(header)
        print("-" * len(header))

    for sc in SCENARIOS:
        x_pre, i_pre, delta_d = sc["x_pre"], sc["i_pre"], sc["delta_d"]
        for gname, g_inf in G_FUNCTIONS:
            res = verify_inf_sup_equivalence(x_pre, i_pre, delta_d, g_inf, atol=1e-10)
            entry = {
                "scenario": sc["label"],
                "g": gname,
                "inf_value": res["inf_value"],
                "sup_value": res["sup_value"],
                "error": res["error"],
                "passed": res["passed"],
            }
            results.append(entry)
            if verbose:
                print(f"{sc['label']:>10}  {gname:>8}  "
                      f"{res['inf_value']:>13.8f}  {res['sup_value']:>13.8f}  "
                      f"{res['error']:>10.2e}  {'OK' if res['passed'] else 'FAIL':>5}")
    return results


# ---------------------------------------------------------------------------
# Path geometry validation
# ---------------------------------------------------------------------------

def run_path_geometry_checks(verbose: bool = True) -> list[dict]:
    """Verify that scenario classification is symmetric under sign flip."""
    results = []
    if verbose:
        print("\n=== Path Geometry in Both Formulations ===")

    for sc in SCENARIOS:
        x_pre, i_pre, delta_d = sc["x_pre"], sc["i_pre"], sc["delta_d"]
        transform = transform_jump_scenario(x_pre, i_pre, delta_d)
        entry = {
            "scenario": sc["label"],
            "inf_pre": transform["inf_pre"],
            "inf_post": transform["inf_post"],
            "sup_pre": transform["sup_pre"],
            "sup_post": transform["sup_post"],
            "scenario_match": transform["scenario_inf"] == transform["scenario_sup"],
        }
        results.append(entry)
        if verbose:
            print(f"  {sc['label']}: inf_pre={transform['inf_pre']}  "
                  f"sup_pre={transform['sup_pre']}  "
                  f"scenario={transform['scenario_inf']}  "
                  f"match={entry['scenario_match']}")
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Run all validations and save results."""
    print("=" * 60)
    print("Experiment 6: Supremum Transform Validation")
    print("=" * 60)

    coord_results = run_coordinate_checks(verbose=True)
    equiv_results = run_equivalence_checks(verbose=True)
    geom_results = run_path_geometry_checks(verbose=True)

    n_failures = sum(1 for r in equiv_results if not r["passed"])
    max_error = max(r["error"] for r in equiv_results)
    print(f"\n{'='*60}")
    print(f"Summary: {len(equiv_results)} tests, {n_failures} failures")
    print(f"Max inf-sup equivalence error: {max_error:.2e}")

    output = {
        "coordinate_checks": coord_results,
        "equivalence_checks": equiv_results,
        "geometry_checks": geom_results,
        "summary": {
            "n_tests": len(equiv_results),
            "n_failures": n_failures,
            "max_error": max_error,
        },
    }

    os.makedirs("results", exist_ok=True)
    with open("results/exp6_results.json", "w") as f:
        json.dump(output, f, indent=2)
    print("\nResults saved to results/exp6_results.json")


if __name__ == "__main__":
    main()
