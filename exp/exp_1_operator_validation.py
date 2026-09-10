"""Experiment 1: Validate Diamond and Box integral operators.

Tests the novel pathwise integral operators against manually computed
analytical values for each of the three jump scenarios:

* (a) Horizontal only  – x_pre=3, i_pre=1, ΔD=1.
* (b) Diagonal only    – x_pre=2, i_pre=2, ΔD=1.5.
* (c) Hockey-stick     – x_pre=3, i_pre=1, ΔD=3.

For each scenario the following test functions are evaluated:
    g = 1,  g = x,  g = i,  g = x+i,  v = x²+i²,  v = exp(x+i).

Results are saved to results/exp1_results.json.
"""

import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

import json
import os
from typing import Callable

import numpy as np
from scipy import integrate

from src.operators.singular_control_integrals import (
    classify_jump_scenario,
    jump_post_state,
    diamond_jump_contribution,
    box_jump_contribution,
    verify_finite_difference_via_line_integral,
)


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------

SCENARIOS = [
    dict(label="(a)", x_pre=3.0, i_pre=1.0, delta_d=1.0),
    dict(label="(b)", x_pre=2.0, i_pre=2.0, delta_d=1.5),
    dict(label="(c)", x_pre=3.0, i_pre=1.0, delta_d=3.0),
]

TEST_FUNCTIONS: list[tuple[str, Callable, Callable | None, Callable | None]] = [
    # (name, g(x,i), dv_dx(x,i), dv_di(x,i))
    ("g=1",        lambda x, i: 1.0,                None,                          None),
    ("g=x",        lambda x, i: x,                  None,                          None),
    ("g=i",        lambda x, i: i,                  None,                          None),
    ("g=x+i",      lambda x, i: x + i,              None,                          None),
    ("v=x^2+i^2",  lambda x, i: x**2 + i**2,        lambda x, i: 2.0 * x,         lambda x, i: 2.0 * i),
    ("v=exp(x+i)", lambda x, i: np.exp(x + i),      lambda x, i: np.exp(x + i),   lambda x, i: np.exp(x + i)),
]


# ---------------------------------------------------------------------------
# Analytical Diamond values
# ---------------------------------------------------------------------------

def _analytical_diamond(
    x_pre: float, i_pre: float, delta_d: float, g: Callable
) -> float:
    """Compute the analytical Diamond integral for each scenario type."""
    gap = x_pre - i_pre
    if gap < 1e-14:
        # Scenario (b): ∫₀^ΔD g(x-u, i-u) du
        val, _ = integrate.quad(lambda u: g(x_pre - u, i_pre - u), 0.0, delta_d)
    elif delta_d <= gap + 1e-14:
        # Scenario (a): ∫₀^ΔD g(x-u, i) du
        val, _ = integrate.quad(lambda u: g(x_pre - u, i_pre), 0.0, delta_d)
    else:
        # Scenario (c): horizontal + diagonal
        h, _ = integrate.quad(lambda u: g(x_pre - u, i_pre), 0.0, gap)
        extra = delta_d - gap
        d, _ = integrate.quad(lambda u: g(i_pre - u, i_pre - u), 0.0, extra)
        val = h + d
    return float(val)


def _analytical_box(
    x_pre: float, i_pre: float, delta_d: float, g: Callable
) -> float:
    """Compute the analytical Box integral for scenario (c)."""
    gap = x_pre - i_pre
    if gap < 1e-14:
        # Scenario (b): same as Diamond
        val, _ = integrate.quad(lambda u: g(x_pre - u, i_pre - u), 0.0, delta_d)
        return float(val)
    if delta_d <= gap + 1e-14:
        return 0.0  # Scenario (a)
    # Scenario (c): ∫₀^{ΔD-(x-i)} g(i-u, i-u) du
    extra = delta_d - gap
    val, _ = integrate.quad(lambda u: g(i_pre - u, i_pre - u), 0.0, extra)
    return float(val)


# ---------------------------------------------------------------------------
# Run all comparisons
# ---------------------------------------------------------------------------

def run_diamond_comparison(verbose: bool = True) -> list[dict]:
    """Compare Diamond operator vs analytical for all scenarios and g functions."""
    results = []
    header = f"{'Scenario':>10}  {'g':>12}  {'Operator':>14}  {'Analytical':>14}  {'Error':>12}"
    if verbose:
        print("\n=== Diamond Operator Validation ===")
        print(header)
        print("-" * len(header))

    for sc in SCENARIOS:
        x_pre, i_pre, delta_d = sc["x_pre"], sc["i_pre"], sc["delta_d"]
        for fname, g, dv_dx, dv_di in TEST_FUNCTIONS:
            # Only use g (not v) functions for Diamond comparison
            if fname.startswith("v="):
                continue
            op_val = diamond_jump_contribution(x_pre, i_pre, delta_d, g)
            an_val = _analytical_diamond(x_pre, i_pre, delta_d, g)
            error = abs(op_val - an_val)
            entry = {
                "scenario": sc["label"],
                "function": fname,
                "operator": op_val,
                "analytical": an_val,
                "abs_error": error,
            }
            results.append(entry)
            if verbose:
                print(f"{sc['label']:>10}  {fname:>12}  {op_val:>14.8f}  "
                      f"{an_val:>14.8f}  {error:>12.2e}")
    return results


def run_box_comparison(verbose: bool = True) -> list[dict]:
    """Compare Box operator vs analytical (scenario c only)."""
    results = []
    if verbose:
        print("\n=== Box Operator Validation (scenario c) ===")
    sc = SCENARIOS[2]  # (c)
    x_pre, i_pre, delta_d = sc["x_pre"], sc["i_pre"], sc["delta_d"]
    for fname, g, _, _ in TEST_FUNCTIONS:
        if fname.startswith("v="):
            continue
        op_val = box_jump_contribution(x_pre, i_pre, delta_d, g)
        an_val = _analytical_box(x_pre, i_pre, delta_d, g)
        error = abs(op_val - an_val)
        entry = {
            "scenario": sc["label"],
            "function": fname,
            "operator": op_val,
            "analytical": an_val,
            "abs_error": error,
        }
        results.append(entry)
        if verbose:
            print(f"  {fname:>12}  op={op_val:.8f}  an={an_val:.8f}  err={error:.2e}")
    return results


def run_finite_difference_check(verbose: bool = True) -> list[dict]:
    """Test the finite-difference line-integral identity for v = x² + i²."""
    results = []
    if verbose:
        print("\n=== Finite-Difference Identity (v = x² + i²) ===")

    # v = x² + i², dv/dx = 2x, dv/di = 2i
    v = lambda x, i: x**2 + i**2
    dv_dx = lambda x, i: 2.0 * x
    dv_di = lambda x, i: 2.0 * i

    for sc in SCENARIOS:
        x_pre, i_pre, delta_d = sc["x_pre"], sc["i_pre"], sc["delta_d"]
        res = verify_finite_difference_via_line_integral(
            x_pre, i_pre, delta_d, v, dv_dx, dv_di
        )
        entry = {
            "scenario": sc["label"],
            "function": "v=x^2+i^2",
            "finite_diff": res["finite_diff"],
            "line_integral": res["line_integral"],
            "error": res["error"],
        }
        results.append(entry)
        if verbose:
            print(f"  {sc['label']}: FD={res['finite_diff']:.8f}  "
                  f"LI={res['line_integral']:.8f}  err={res['error']:.2e}")

    # Also for v = exp(x+i)
    v2 = lambda x, i: np.exp(x + i)
    dv2_dx = lambda x, i: np.exp(x + i)
    dv2_di = lambda x, i: np.exp(x + i)
    for sc in SCENARIOS:
        x_pre, i_pre, delta_d = sc["x_pre"], sc["i_pre"], sc["delta_d"]
        res = verify_finite_difference_via_line_integral(
            x_pre, i_pre, delta_d, v2, dv2_dx, dv2_di
        )
        entry = {
            "scenario": sc["label"],
            "function": "v=exp(x+i)",
            "finite_diff": res["finite_diff"],
            "line_integral": res["line_integral"],
            "error": res["error"],
        }
        results.append(entry)
        if verbose:
            print(f"  {sc['label']} exp: FD={res['finite_diff']:.8f}  "
                  f"LI={res['line_integral']:.8f}  err={res['error']:.2e}")
    return results


def run_additivity_check(verbose: bool = True) -> dict:
    """Test additivity: two sequential jumps = sum of contributions."""
    x0, i0 = 4.0, 1.0
    d1, d2 = 1.0, 1.5
    g = lambda x, i: x + i

    # Combined
    total_contrib = diamond_jump_contribution(x0, i0, d1, g)
    x1, i1 = jump_post_state(x0, i0, d1)
    total_contrib += diamond_jump_contribution(x1, i1, d2, g)

    # Single jump of d1 + d2
    single_contrib = diamond_jump_contribution(x0, i0, d1 + d2, g)

    error = abs(total_contrib - single_contrib)
    result = {
        "x0": x0, "i0": i0, "d1": d1, "d2": d2,
        "sequential": total_contrib,
        "single": single_contrib,
        "error": error,
    }
    if verbose:
        print(f"\n=== Additivity check: seq={total_contrib:.8f}  "
              f"single={single_contrib:.8f}  err={error:.2e}")
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Run all validations and save results to results/exp1_results.json."""
    print("=" * 60)
    print("Experiment 1: Diamond and Box Operator Validation")
    print("=" * 60)

    diamond_results = run_diamond_comparison(verbose=True)
    box_results = run_box_comparison(verbose=True)
    fd_results = run_finite_difference_check(verbose=True)
    additivity = run_additivity_check(verbose=True)

    # Summary table
    all_errors = [r["abs_error"] for r in diamond_results + box_results]
    fd_errors = [r["error"] for r in fd_results]
    print(f"\n{'='*60}")
    print(f"Summary: max Diamond/Box error = {max(all_errors):.2e}")
    print(f"         max FD identity error  = {max(fd_errors):.2e}")
    print(f"         additivity error       = {additivity['error']:.2e}")

    output = {
        "diamond": diamond_results,
        "box": box_results,
        "finite_difference": fd_results,
        "additivity": additivity,
    }

    os.makedirs("results", exist_ok=True)
    with open("results/exp1_results.json", "w") as f:
        json.dump(output, f, indent=2)
    print("\nResults saved to results/exp1_results.json")


if __name__ == "__main__":
    main()
