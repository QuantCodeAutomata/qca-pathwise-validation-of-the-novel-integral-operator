"""Experiment 4: Main replication – infimum-dependent optimal dividend policy.

For two parameter sets, solves the free-boundary ODE for b(i) and validates
all analytical properties of the optimal value function v(x, i).

Parameter sets:
* Primary:  μ = 0.3,  σ = 0.5,  ρ = 0.1,  q = 0.5
* Secondary: μ = 0.5, σ = 1.0,  ρ = 0.2,  q = 0.3

Validation steps:
1. Solve ODE for b(i) from i = 0 to i = 5 (or until b(i) = i).
2. Locate i*.
3. Verify PDE residual in C at sample points.
4. Verify smooth fit at x = b(i) for several i.
5. Verify diagonal BC vᵢ(i, i) = 0 for i < i*.
6. Run MC under the optimal moving-barrier policy.
7. Compare MC vs analytical v(x, i).
8. Compare vs fixed-barrier (b∘) benchmark.
9. Generate plots.

Results saved to results/exp4_results.json.
Plots saved to results/exp4_*.png.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Make ``src`` importable when the file is run directly from any working dir.
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from scipy.interpolate import interp1d

from src.models.de_finetti_q0 import compute_characteristic_roots, compute_classical_barrier
from src.models.dividend_qpos import (
    candidate_value,
    verify_pde_residual,
    verify_smooth_fit,
    verify_diagonal_bc,
)
from src.solvers.free_boundary import (
    solve_free_boundary_ode,
    build_barrier_interpolator,
    locate_critical_point,
)
from src.sim.moving_reflection import simulate_moving_barrier, simulate_fixed_barrier_with_infimum
from src.analysis.plotting import (
    plot_free_boundary,
    plot_state_partition,
    plot_sample_paths,
)


# ---------------------------------------------------------------------------
# Parameter sets
# ---------------------------------------------------------------------------

PARAM_SETS = [
    dict(label="primary",    mu=0.3, sigma=0.5, rho=0.1, q=0.5),
    dict(label="secondary",  mu=0.5, sigma=1.0, rho=0.2, q=0.3),
]

MC_N_PATHS = 1_000
MC_DT = 0.01
MC_T_MAX = 30.0


# ---------------------------------------------------------------------------
# Per-parameter-set analysis
# ---------------------------------------------------------------------------

def run_parameter_set(ps: dict, seed_offset: int = 0) -> dict:
    """Run the full analysis for one parameter set."""
    mu, sigma, rho, q = ps["mu"], ps["sigma"], ps["rho"], ps["q"]
    label = ps["label"]
    print(f"\n{'='*50}")
    print(f"Parameter Set: {label}  (μ={mu}, σ={sigma}, ρ={rho}, q={q})")

    # Step 1: Solve ODE
    sol = solve_free_boundary_ode(mu, sigma, rho, q, i_max=5.0, n_points=2_000)
    i_grid = sol["i_grid"]
    b_values = sol["b_values"]
    b_prime = sol["b_prime"]
    alpha, beta = sol["alpha"], sol["beta"]
    b_circ = sol["b_circ"]
    i_star = sol["i_star"]

    print(f"  α={alpha:.4f}, β={beta:.4f}, b∘={b_circ:.4f}, i*={i_star:.4f}")

    b_func = build_barrier_interpolator(i_grid, b_values)
    b_deriv = interp1d(i_grid, b_prime, kind="linear",
                        bounds_error=False, fill_value=(b_prime[0], b_prime[-1]))

    # Step 2: Validate ODE properties
    ode_checks = {
        "b_at_0_equals_bcirc": float(abs(b_values[0] - b_circ)),
        "b_monotone_decreasing": bool(np.all(np.diff(b_values) <= 1e-10)),
        "istar_in_range": bool(0 < i_star < b_circ),
    }
    print(f"  ODE checks: {ode_checks}")

    # Step 3: PDE residual in C
    sample_i = np.linspace(0.05, min(i_star * 0.9, 1.0), 6)
    pde_errors = []
    for ii in sample_i:
        b_i = float(b_func(ii))
        x_test = (ii + b_i) / 2.0  # midpoint of [i, b(i)]
        res = verify_pde_residual(
            x_test, ii, b_func, lambda i: float(b_deriv(i)),
            i_star, alpha, beta, mu, sigma, rho, q
        )
        pde_errors.append(res["pde_residual"])
    max_pde_err = float(max(pde_errors))
    print(f"  Max PDE residual in C: {max_pde_err:.2e}")

    # Step 4: Smooth fit at x = b(i)
    smooth_errors = []
    for ii in sample_i:
        res = verify_smooth_fit(
            ii, b_func, lambda i: float(b_deriv(i)),
            alpha, beta, mu, sigma, rho, q
        )
        smooth_errors.append(res["smooth_fit_error"])
    max_smooth_err = float(max(smooth_errors))
    print(f"  Max smooth-fit error: {max_smooth_err:.2e}")

    # Step 5: Diagonal BC
    diag_errors = []
    for ii in sample_i[1:]:  # skip i=0
        if ii < i_star - 0.1 and float(b_func(ii)) > ii + 0.1:
            res = verify_diagonal_bc(
                ii, b_func, i_star, alpha, beta, mu, sigma, rho, q
            )
            diag_errors.append(res["diagonal_bc_error"])
    max_diag_err = float(max(diag_errors)) if diag_errors else 0.0
    print(f"  Max diagonal BC error: {max_diag_err:.2e}")

    # Step 6–7: MC comparison
    test_states = [
        dict(name="C-interior", x=b_circ * 0.6, i=0.2),
        dict(name="D1-above",   x=b_circ * 1.2, i=0.3),
        dict(name="D2-critical", x=i_star * 1.1, i=i_star * 1.05),
    ]
    mc_results = []
    for ts in test_states:
        x0, i0 = float(ts["x"]), float(ts["i"])
        if x0 < i0:
            continue
        v_analytical = candidate_value(x0, i0, b_func, i_star, alpha, beta, mu, rho, q)
        mc = simulate_moving_barrier(
            x0, i0, b_func, mu, sigma, rho, q,
            n_paths=MC_N_PATHS, dt=MC_DT, T_max=MC_T_MAX,
            seed=42 + seed_offset,
        )
        mc_fixed = simulate_fixed_barrier_with_infimum(
            x0, i0, b_circ, mu, sigma, rho, q,
            n_paths=MC_N_PATHS, dt=MC_DT, T_max=MC_T_MAX,
            seed=43 + seed_offset,
        )
        entry = {
            "state": ts["name"],
            "x": x0, "i": i0,
            "analytical": float(v_analytical),
            "mc_moving": float(mc["mean"]),
            "mc_fixed": float(mc_fixed["mean"]),
            "mc_se": float(mc["se"]),
        }
        mc_results.append(entry)
        print(f"  {ts['name']}: analytical={v_analytical:.4f}  "
              f"MC-moving={mc['mean']:.4f}±{mc['se']:.4f}  "
              f"MC-fixed={mc_fixed['mean']:.4f}")

    # Step 8: Plots
    os.makedirs("results", exist_ok=True)
    plot_free_boundary(
        i_grid, b_values, i_star=i_star, b_circ=b_circ,
        save_path=f"results/exp4_{label}_boundary.png",
    )
    plot_state_partition(
        i_grid, b_values, i_star=i_star,
        save_path=f"results/exp4_{label}_partition.png",
    )
    from src.sim.moving_reflection import sample_paths
    paths = sample_paths(b_circ * 0.7, 0.1, b_func, mu, sigma,
                         n_sample=4, n_steps=1_500, dt=0.005, seed=10)
    plot_sample_paths(
        paths, b_circ=b_circ, b_func=b_func,
        save_path=f"results/exp4_{label}_paths.png",
    )
    print(f"  Plots saved to results/exp4_{label}_*.png")

    return {
        "label": label,
        "params": {"mu": mu, "sigma": sigma, "rho": rho, "q": q},
        "alpha": alpha, "beta": beta,
        "b_circ": b_circ, "i_star": i_star,
        "ode_checks": ode_checks,
        "max_pde_error": max_pde_err,
        "max_smooth_fit_error": max_smooth_err,
        "max_diagonal_bc_error": max_diag_err,
        "mc_comparison": mc_results,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Run both parameter sets and save results."""
    print("=" * 60)
    print("Experiment 4: Main Replication – Infimum-Dependent Policy")
    print("=" * 60)

    all_results = []
    for k, ps in enumerate(PARAM_SETS):
        res = run_parameter_set(ps, seed_offset=k * 200)
        all_results.append(res)

    print(f"\n{'='*60}")
    print("Summary:")
    for res in all_results:
        print(f"  {res['label']}: b∘={res['b_circ']:.3f}, i*={res['i_star']:.3f}, "
              f"PDE_err={res['max_pde_error']:.2e}, "
              f"smooth_err={res['max_smooth_fit_error']:.2e}")

    os.makedirs("results", exist_ok=True)
    with open("results/exp4_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print("\nResults saved to results/exp4_results.json")


if __name__ == "__main__":
    main()
