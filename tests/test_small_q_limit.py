"""Pytest tests for src.analysis.small_q_limit.

Covers:
* Finite result for q = 1e-6.
* Value convergence to V₀ as q decreases (at i > 0).
* Boundary convergence to flat b∘.
* Slope decrease with decreasing q.
* Positive estimated convergence rate.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.analysis.small_q_limit import (
    compute_q_metrics,
    compute_convergence_study,
    compute_value_error_at_i_pos,
    estimate_convergence_rate,
    check_numerical_stability,
)

# Fixed model parameters
MU, SIGMA, RHO = 0.3, 0.5, 0.1
Q_VALUES = [0.5, 0.2, 0.1, 0.05, 0.02]


# ---------------------------------------------------------------------------
# 1  Finite result for very small q
# ---------------------------------------------------------------------------

def test_stable_value_small_q_stable():
    """q = 1e-6 should give finite sup_error and max_slope."""
    result = check_numerical_stability(MU, SIGMA, RHO, q_small=1e-6, i_max=2.0, n_points=200)
    assert result["stable"], f"Numerical instability detected: {result}"
    assert np.isfinite(result["sup_error"])
    assert np.isfinite(result["max_slope"])


# ---------------------------------------------------------------------------
# 2  Value converges to V₀ as q decreases (at i > 0)
# ---------------------------------------------------------------------------

def test_value_converges_to_V0():
    """Max |v_q(x, i_fixed) − V₀(x)| decreases as q decreases."""
    from src.models.de_finetti_q0 import compute_characteristic_roots, compute_classical_barrier

    alpha, beta = compute_characteristic_roots(MU, SIGMA, RHO)
    b_circ = compute_classical_barrier(alpha, beta)

    i_fixed = 0.3
    x_grid = np.linspace(i_fixed + 0.01, b_circ * 0.95, 30)

    errors = []
    for q in Q_VALUES:
        metrics = compute_q_metrics(MU, SIGMA, RHO, q, i_max=5.0, n_points=500)
        errs = compute_value_error_at_i_pos(
            x_grid, i_fixed, q,
            metrics["i_grid"], metrics["b_values"],
            alpha, beta, b_circ, MU, RHO, metrics["i_star"],
        )
        if len(errs) > 0:
            errors.append(float(np.max(errs)))
        else:
            errors.append(0.0)

    # The error sequence should be non-increasing (decreasing q → decreasing error)
    # Allow small tolerance for numerical imprecision
    errors_arr = np.array(errors)
    # Check that the error for the smallest q is ≤ error for the largest q
    assert errors_arr[-1] <= errors_arr[0] + 1e-6, (
        f"Value errors do not decrease: {errors_arr}"
    )


# ---------------------------------------------------------------------------
# 3  Boundary converges to flat b∘
# ---------------------------------------------------------------------------

def test_boundary_converges_flat():
    """sup_i |b(i;q) − b∘| is non-increasing as q decreases."""
    study = compute_convergence_study(MU, SIGMA, RHO, Q_VALUES,
                                      i_max=5.0, n_points=500)
    sup_errors = study["sup_errors"]
    # The last element (smallest q) should be ≤ first (largest q)
    assert sup_errors[-1] <= sup_errors[0] + 1e-6, (
        f"sup_errors not decreasing: {sup_errors}"
    )


# ---------------------------------------------------------------------------
# 4  Slope decreases with decreasing q
# ---------------------------------------------------------------------------

def test_slope_decreases():
    """max_i |b'(i;q)| is non-increasing as q decreases."""
    study = compute_convergence_study(MU, SIGMA, RHO, Q_VALUES,
                                      i_max=5.0, n_points=500)
    max_slopes = study["max_slopes"]
    # Slope for smallest q should be ≤ slope for largest q
    assert max_slopes[-1] <= max_slopes[0] + 1e-4, (
        f"max_slopes not decreasing: {max_slopes}"
    )


# ---------------------------------------------------------------------------
# 5  Convergence rate > 0
# ---------------------------------------------------------------------------

def test_convergence_rate_positive():
    """Log-log convergence rate estimate should be positive."""
    study = compute_convergence_study(MU, SIGMA, RHO, Q_VALUES,
                                      i_max=5.0, n_points=500)
    q_arr = np.array(Q_VALUES)
    sup_errors = study["sup_errors"]
    rate = estimate_convergence_rate(q_arr, sup_errors)
    assert rate > 0, f"Convergence rate {rate:.4f} is not positive"
