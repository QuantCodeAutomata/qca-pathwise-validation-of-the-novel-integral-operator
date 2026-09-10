"""Experiment 5: Small-q convergence to the classical De Finetti benchmark.

As q → 0, the optimal barrier b(i; q) converges uniformly to the flat barrier
b∘, and the value function v_q converges to V₀ (the q = 0 De Finetti value).

Fixed parameters: μ = 0.3,  σ = 0.5,  ρ = 0.1.
Q values:  [0.5, 0.2, 0.1, 0.05, 0.02, 0.01].

For each q:
  (a) Solve ODE for b(i; q).
  (b) Compute sup_i |b(i; q) − b∘|.
  (c) Compute max slope of b'(i; q).
  (d) Locate i*(q).
  (e) Estimate convergence rate via log–log regression.

Results saved to results/exp5_results.json.
Plots saved to results/exp5_*.png.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Make ``src`` importable when the file is run directly from any working dir.
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

from src.models.de_finetti_q0 import (
    compute_characteristic_roots,
    compute_classical_barrier,
    value_function_q0,
)
from src.analysis.small_q_limit import (
    compute_convergence_study,
    compute_value_error_at_i_pos,
    estimate_convergence_rate,
    check_numerical_stability,
)
from src.analysis.plotting import plot_small_q_convergence


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

MU, SIGMA, RHO = 0.3, 0.5, 0.1
Q_VALUES = [0.5, 0.2, 0.1, 0.05, 0.02, 0.01]
I_GRID_SIZE = 200
X_GRID_SIZE = 100


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Run small-q convergence study and save results."""
    print("=" * 60)
    print("Experiment 5: Small-q Convergence to De Finetti Benchmark")
    print("=" * 60)

    alpha, beta = compute_characteristic_roots(MU, SIGMA, RHO)
    b_circ = compute_classical_barrier(alpha, beta)
    print(f"\nα={alpha:.4f}, β={beta:.4f}, b∘={b_circ:.4f}")

    # Build study
    print("\nSolving ODE for each q...")
    study = compute_convergence_study(
        MU, SIGMA, RHO, Q_VALUES, i_max=8.0, n_points=I_GRID_SIZE
    )

    q_arr = np.array(Q_VALUES)
    sup_errors = study["sup_errors"]
    max_slopes = study["max_slopes"]
    i_stars = study["i_stars"]

    print(f"\n{'q':>8}  {'sup_err':>12}  {'max_slope':>12}  {'i_star':>10}")
    print("-" * 50)
    for q, se, ms, ist in zip(Q_VALUES, sup_errors, max_slopes, i_stars):
        print(f"{q:>8.3f}  {se:>12.6f}  {ms:>12.6f}  {ist:>10.4f}")

    # Convergence rate
    rate = estimate_convergence_rate(q_arr, sup_errors)
    print(f"\nEstimated convergence rate (log-log slope): {rate:.3f}")

    # Value errors at i > 0
    i_fixed = 0.3
    x_grid = np.linspace(i_fixed, b_circ * 1.5, X_GRID_SIZE)
    print(f"\nValue errors at i={i_fixed}:")
    value_errors = {}
    for q, data in zip(Q_VALUES, study["boundary_data"]):
        errs = compute_value_error_at_i_pos(
            x_grid, i_fixed, q,
            data["i_grid"], data["b_values"],
            alpha, beta, b_circ, MU, RHO, data["i_star"],
        )
        if len(errs) > 0:
            max_err = float(np.max(errs))
        else:
            max_err = 0.0
        value_errors[str(q)] = max_err
        print(f"  q={q}: max |v_q(x,{i_fixed}) - V0(x)| = {max_err:.4f}")

    # Stability check
    stab = check_numerical_stability(MU, SIGMA, RHO, q_small=1e-6, i_max=3.0)
    print(f"\nStability at q=1e-6: stable={stab['stable']}, "
          f"sup_err={stab['sup_error']:.2e}")

    # Plot
    os.makedirs("results", exist_ok=True)
    i_ref = np.linspace(0, 3.0, 100)
    boundary_data_dict = {q: data for q, data in zip(Q_VALUES, study["boundary_data"])}
    plot_small_q_convergence(
        Q_VALUES, sup_errors, i_ref, boundary_data_dict, b_circ,
        save_path="results/exp5_convergence.png",
    )
    print("Plot saved to results/exp5_convergence.png")

    # Save results
    output = {
        "params": {"mu": MU, "sigma": SIGMA, "rho": RHO},
        "q_values": Q_VALUES,
        "b_circ": b_circ,
        "alpha": alpha,
        "beta": beta,
        "sup_errors": sup_errors.tolist(),
        "max_slopes": max_slopes.tolist(),
        "i_stars": i_stars.tolist(),
        "convergence_rate": float(rate),
        "value_errors_at_i0p3": value_errors,
        "stability": {
            "stable": bool(stab["stable"]),
            "sup_error": float(stab["sup_error"]),
            "max_slope": float(stab["max_slope"]),
        },
    }

    with open("results/exp5_results.json", "w") as f:
        json.dump(output, f, indent=2)
    print("Results saved to results/exp5_results.json")


if __name__ == "__main__":
    main()
