"""Experiment 3: Validate immediate payout optimality for μ ≤ 0, q > 0.

The value function V(x, i) = e^{−qi}(x − i) + (1 − e^{−qi})/q is verified
by three independent checks:

1. **Closed-form** evaluation via :func:`value_immediate_payout`.
2. **Diamond operator** decomposition via :func:`decompose_initial_jump`.
3. **Diamond operator** cross-check via :func:`diamond_jump_contribution` with
   the full payout jump ΔD = x.

Special edge cases and Monte Carlo optimality verification are also included.

Results saved to results/exp3_results.json.
"""

import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

import json
import os

import numpy as np

from src.models.dividends_mu_nonpos_qpos import (
    value_immediate_payout,
    decompose_initial_jump,
    verify_optimality_numerically,
)
from src.operators.singular_control_integrals import diamond_jump_contribution


# ---------------------------------------------------------------------------
# Test grid
# ---------------------------------------------------------------------------

X_VALS = [0.5, 1.0, 2.0, 3.0, 5.0]
I_VALS = [0.0, 0.3, 0.5, 1.0]
Q_VALS = [0.1, 0.5, 1.0, 2.0]


# ---------------------------------------------------------------------------
# Diamond operator integrand for immediate payout
# ---------------------------------------------------------------------------

def _make_g(q: float, i_pre: float) -> object:
    """Return g(x, i) = e^{-q·i} (the infimum-weighted density)."""
    def g(x: float, i: float) -> float:
        return np.exp(-q * i)
    return g


# ---------------------------------------------------------------------------
# Main validation loop
# ---------------------------------------------------------------------------

def run_grid_validation(verbose: bool = True) -> list[dict]:
    """Validate V(x, i, q) for all (x, i, q) triples in the test grid."""
    results = []
    if verbose:
        print("\n=== Grid Validation ===")
        header = f"{'x':>5} {'i':>5} {'q':>5}  {'Closed-form':>13}  {'Decomp':>13}  {'Match':>6}  {'DiamondOp':>13}  {'OpErr':>10}"
        print(header)
        print("-" * len(header))

    for x in X_VALS:
        for i in I_VALS:
            if i > x + 1e-12:
                continue
            for q in Q_VALS:
                v_closed = value_immediate_payout(x, i, q)
                decomp = decompose_initial_jump(x, i, q)
                v_decomp = decomp["total"]

                # Diamond operator with full jump ΔD = x, g = e^{-q·i}
                g = _make_g(q, i)
                v_diamond = diamond_jump_contribution(x, i, x, g)

                decomp_err = abs(v_closed - v_decomp)
                diamond_err = abs(v_closed - v_diamond)

                entry = {
                    "x": x, "i": i, "q": q,
                    "closed_form": v_closed,
                    "decomp": v_decomp,
                    "decomp_error": decomp_err,
                    "diamond_op": v_diamond,
                    "diamond_error": diamond_err,
                    "match": bool(decomp_err < 1e-10),
                }
                results.append(entry)

                if verbose:
                    print(f"{x:>5.1f} {i:>5.2f} {q:>5.2f}  "
                          f"{v_closed:>13.8f}  {v_decomp:>13.8f}  "
                          f"{'OK' if decomp_err < 1e-10 else 'FAIL':>6}  "
                          f"{v_diamond:>13.8f}  {diamond_err:>10.2e}")
    return results


def run_edge_cases(verbose: bool = True) -> list[dict]:
    """Test edge cases: x=i, i=0, origin, small q."""
    cases = [
        dict(name="x=i",   x=2.0, i=2.0, q=0.5,  expected=lambda x, i, q: (1 - np.exp(-q*x))/q),
        dict(name="i=0",   x=3.0, i=0.0, q=1.0,  expected=lambda x, i, q: x),
        dict(name="origin",x=0.0, i=0.0, q=0.5,  expected=lambda x, i, q: 0.0),
        dict(name="small_q",x=2.0, i=1.0, q=1e-6, expected=None),
    ]
    results = []
    if verbose:
        print("\n=== Edge Cases ===")
    for case in cases:
        x, i, q = case["x"], case["i"], case["q"]
        v = value_immediate_payout(x, i, q)
        expected = case["expected"](x, i, q) if case["expected"] else None
        err = abs(v - expected) if expected is not None else None
        stable = np.isfinite(v)
        entry = {
            "name": case["name"],
            "x": x, "i": i, "q": q,
            "value": v,
            "expected": expected,
            "error": err,
            "stable": stable,
        }
        results.append(entry)
        if verbose:
            if expected is not None:
                print(f"  {case['name']:>10}: V={v:.8f}  expected={expected:.8f}  "
                      f"err={err:.2e}")
            else:
                print(f"  {case['name']:>10}: V={v:.8f}  (stable={stable})")
    return results


def run_mc_optimality(verbose: bool = True) -> dict:
    """MC verification: immediate payout dominates delayed strategies."""
    mu, sigma, rho, q = -0.2, 0.5, 0.1, 0.5
    x, i = 2.0, 1.0
    if verbose:
        print(f"\n=== MC Optimality (x={x}, i={i}, μ={mu}, q={q}) ===")

    result = verify_optimality_numerically(
        x, i, mu, sigma, rho, q, n_paths=3_000, dt=0.01, T_max=50.0, seed=42
    )
    if verbose:
        print(f"  Analytical V = {result['analytical_value']:.6f}")
        print(f"  Delayed MC  = {result['delayed_mc']:.6f}")
        print(f"  Immediate wins: {result['immediate_wins']}")
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Run all validations and save results."""
    print("=" * 60)
    print("Experiment 3: Immediate Payout Optimality (μ ≤ 0, q > 0)")
    print("=" * 60)

    grid_results = run_grid_validation(verbose=True)
    edge_results = run_edge_cases(verbose=True)
    mc_result = run_mc_optimality(verbose=True)

    n_failures = sum(1 for r in grid_results if not r["match"])
    max_diamond_err = max(r["diamond_error"] for r in grid_results)
    print(f"\n{'='*60}")
    print(f"Grid summary: {len(grid_results)} tests, {n_failures} failures")
    print(f"Max Diamond operator error: {max_diamond_err:.2e}")

    output = {
        "grid": grid_results,
        "edge_cases": edge_results,
        "mc_optimality": mc_result,
    }

    os.makedirs("results", exist_ok=True)
    with open("results/exp3_results.json", "w") as f:
        json.dump(output, f, indent=2, default=lambda v: None if v is None else float(v))
    print("\nResults saved to results/exp3_results.json")


if __name__ == "__main__":
    main()
