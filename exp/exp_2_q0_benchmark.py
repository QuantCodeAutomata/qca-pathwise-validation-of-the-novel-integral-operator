"""Experiment 2: Classical De Finetti q = 0 benchmark validation.

Validates the analytical q = 0 value function V₀(x) against Monte Carlo
simulation under the optimal fixed-barrier strategy for three parameter sets:

* Set A: μ = 0.2,  σ = 0.5,  ρ = 0.1  (μ > 0, barrier strategy)
* Set B: μ = −0.1, σ = 0.5,  ρ = 0.1  (μ ≤ 0, immediate payout)
* Set C: μ = 0.5,  σ = 1.0,  ρ = 0.2  (μ > 0, barrier strategy)

For each parameter set the analytical V₀ is compared to MC estimates and
standard boundary properties are verified.

Results are saved to results/exp2_results.json.
Plots are saved to results/exp2_*.png.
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

from src.models.de_finetti_q0 import (
    compute_characteristic_roots,
    compute_classical_barrier,
    value_function_q0,
    compute_params,
)
from src.sim.reflecting_barrier import simulate_grid
from src.analysis.plotting import plot_de_finetti_value


# ---------------------------------------------------------------------------
# Parameter sets
# ---------------------------------------------------------------------------

PARAM_SETS = [
    dict(label="A", mu=0.2,  sigma=0.5, rho=0.1),
    dict(label="B", mu=-0.1, sigma=0.5, rho=0.1),
    dict(label="C", mu=0.5,  sigma=1.0, rho=0.2),
]

MC_N_PATHS = 5_000
MC_DT = 0.005
MC_T_MAX = 100.0


# ---------------------------------------------------------------------------
# Verification helpers
# ---------------------------------------------------------------------------

def verify_boundary_properties(params: dict, b_circ: float,
                                alpha: float, beta: float) -> dict:
    """Check boundary conditions and monotonicity of V₀.

    Parameters
    ----------
    params : dict
        Model parameters with keys mu, sigma, rho.
    b_circ : float
        Classical barrier.
    alpha, beta : float
        Characteristic roots.

    Returns
    -------
    dict
        Verification results.
    """
    mu, rho = params["mu"], params["rho"]
    v0 = lambda x: value_function_q0(x, b_circ, alpha, beta, mu, rho)

    checks = {}
    checks["V0_at_zero"] = abs(v0(0.0))  # should be 0
    if mu > 0:
        checks["V0_at_barrier"] = abs(v0(b_circ) - mu / rho)  # should be 0
        above_x = b_circ + 1.0
        checks["V0_linear_above"] = abs(v0(above_x) - (above_x - b_circ + mu / rho))
        # Monotonicity
        x_test = np.linspace(0.01, b_circ * 2, 50)
        vals = np.array([v0(xi) for xi in x_test])
        checks["V0_increasing"] = bool(np.all(np.diff(vals) >= -1e-8))
    else:
        # V₀(x) = x for μ ≤ 0
        x_test = np.array([0.5, 1.0, 2.0])
        checks["V0_equals_x_for_mu_leq_0"] = float(
            max(abs(v0(xi) - xi) for xi in x_test)
        )
    return checks


def run_parameter_set(ps: dict, seed_offset: int = 0) -> dict:
    """Run the full validation for one parameter set.

    Parameters
    ----------
    ps : dict
        Parameter set with keys label, mu, sigma, rho.
    seed_offset : int
        Seed offset for reproducibility across parameter sets.

    Returns
    -------
    dict
        Results dictionary for this parameter set.
    """
    mu, sigma, rho = ps["mu"], ps["sigma"], ps["rho"]
    alpha, beta = compute_characteristic_roots(mu, sigma, rho)
    b_circ = compute_classical_barrier(alpha, beta)

    print(f"\n--- Parameter Set {ps['label']} ---")
    print(f"  μ={mu}, σ={sigma}, ρ={rho}")
    print(f"  α={alpha:.4f}, β={beta:.4f}, b∘={b_circ:.4f}")

    # Build x-grid
    if mu > 0:
        x_max = max(3.0 * b_circ, 3.0)
    else:
        x_max = 3.0
    x_grid = np.linspace(0.0, x_max, 50)

    # Analytical values
    analytical = np.array([
        value_function_q0(float(xi), b_circ, alpha, beta, mu, rho)
        for xi in x_grid
    ])

    # Monte Carlo
    mc_result = simulate_grid(
        x_grid, b_circ, mu, sigma, rho,
        n_paths=MC_N_PATHS, dt=MC_DT, T_max=MC_T_MAX,
        seed=42 + seed_offset,
    )
    mc_values = mc_result["means"]
    mc_se = mc_result["stds"] / np.sqrt(MC_N_PATHS)

    # Errors
    abs_errors = np.abs(analytical - mc_values)
    mae = float(np.mean(abs_errors[analytical > 0]))  # skip zero region
    max_err = float(np.max(abs_errors))

    print(f"  MC MAE = {mae:.4f},  max abs error = {max_err:.4f}")

    # Boundary checks
    checks = verify_boundary_properties({"mu": mu, "sigma": sigma, "rho": rho},
                                         b_circ, alpha, beta)
    for k, v in checks.items():
        print(f"  {k}: {v:.2e}")

    # Plot
    os.makedirs("results", exist_ok=True)
    save_path = f"results/exp2_set{ps['label']}.png"
    plot_de_finetti_value(
        x_grid, analytical,
        mc_values=mc_values, mc_errors=mc_se,
        b_circ=b_circ if mu > 0 else None,
        params={"mu": mu, "sigma": sigma, "rho": rho},
        save_path=save_path,
    )
    print(f"  Plot saved to {save_path}")

    return {
        "label": ps["label"],
        "params": {"mu": mu, "sigma": sigma, "rho": rho},
        "alpha": alpha,
        "beta": beta,
        "b_circ": b_circ,
        "x_grid": x_grid.tolist(),
        "analytical": analytical.tolist(),
        "mc_means": mc_values.tolist(),
        "mc_se": mc_se.tolist(),
        "mae": mae,
        "max_abs_error": max_err,
        "checks": {k: float(v) if not isinstance(v, bool) else v
                   for k, v in checks.items()},
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Run all parameter sets and save results."""
    print("=" * 60)
    print("Experiment 2: Classical De Finetti q=0 Benchmark")
    print("=" * 60)

    all_results = []
    for k, ps in enumerate(PARAM_SETS):
        res = run_parameter_set(ps, seed_offset=k * 100)
        all_results.append(res)

    print(f"\n{'='*60}")
    print("Summary:")
    for res in all_results:
        print(f"  Set {res['label']}: MAE={res['mae']:.4f}, "
              f"max_err={res['max_abs_error']:.4f}, b∘={res['b_circ']:.4f}")

    os.makedirs("results", exist_ok=True)
    with open("results/exp2_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print("\nResults saved to results/exp2_results.json")


if __name__ == "__main__":
    main()
