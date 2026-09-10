"""Pytest tests for src.solvers.free_boundary and src.models.dividend_qpos.

Covers:
* ODE initial condition b(0) = b∘.
* Monotone decrease of b(i).
* Existence of i* in (0, b∘).
* Positive denominator in ODE.
* g(i*) = b(i*) − i* ≈ 0.
* Value continuity at x = b(i).
* Smooth-fit condition vₓ(b(i)⁻, i) = e^{−qi}.
* PDE residual in continuation region C.
* v(0, 0) ≈ 0.
* Positivity of v in C.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.interpolate import interp1d

from src.solvers.free_boundary import (
    solve_free_boundary_ode,
    build_barrier_interpolator,
    locate_critical_point,
)
from src.models.dividend_qpos import (
    candidate_value,
    verify_pde_residual,
    verify_smooth_fit,
    verify_diagonal_bc,
)

# Reference parameters
MU, SIGMA, RHO, Q = 0.3, 0.5, 0.1, 0.5

# Solve ODE once; reuse across tests
_SOL = solve_free_boundary_ode(MU, SIGMA, RHO, Q, i_max=5.0, n_points=2_000)
I_GRID = _SOL["i_grid"]
B_VALUES = _SOL["b_values"]
B_PRIME = _SOL["b_prime"]
ALPHA = _SOL["alpha"]
BETA = _SOL["beta"]
B_CIRC = _SOL["b_circ"]
I_STAR = _SOL["i_star"]
B_FUNC = build_barrier_interpolator(I_GRID, B_VALUES)
B_DERIV = interp1d(I_GRID, B_PRIME, kind="linear",
                    bounds_error=False, fill_value=(B_PRIME[0], B_PRIME[-1]))


# ---------------------------------------------------------------------------
# 1  b(0) = b∘
# ---------------------------------------------------------------------------

def test_ode_initial_condition():
    """b(0) must equal b∘ to within 1e-5."""
    assert abs(B_VALUES[0] - B_CIRC) < 1e-5


# ---------------------------------------------------------------------------
# 2  b is monotone decreasing
# ---------------------------------------------------------------------------

def test_ode_monotone_decrease():
    """b(i) is non-increasing on i_grid (b'(i) ≤ 0)."""
    # Clip the analysis to the valid interior (i < i*)
    mask = I_GRID < I_STAR - 1e-3
    b_interior = B_VALUES[mask]
    assert np.all(np.diff(b_interior) <= 1e-9), (
        "b(i) is not monotone decreasing"
    )


# ---------------------------------------------------------------------------
# 3  i* exists in (0, b∘)
# ---------------------------------------------------------------------------

def test_critical_point_exists():
    """i* must lie strictly in (0, b∘)."""
    assert I_STAR > 0
    assert I_STAR < B_CIRC


# ---------------------------------------------------------------------------
# 4  Denominator V₀ₓ(i; b) is positive in the valid region
# ---------------------------------------------------------------------------

def test_ode_denominator_positive():
    """The ODE denominator V₀ₓ(i; b(i)) must be positive for i < i*."""
    from src.solvers.free_boundary import _v0x_at, _coefficients
    c1, c2 = _coefficients(ALPHA, BETA)
    mask = I_GRID < I_STAR - 1e-3
    for ii, bi in zip(I_GRID[mask], B_VALUES[mask]):
        delta = ii - bi
        vx = _v0x_at(delta, c1, c2, ALPHA, BETA)
        assert vx > 0, f"V₀ₓ({ii:.4f}; {bi:.4f}) = {vx:.6g} ≤ 0"


# ---------------------------------------------------------------------------
# 5  g(i*) = b(i*) − i* ≈ 0
# ---------------------------------------------------------------------------

def test_g_function_zero_at_istar():
    """g(i) = b(i) − i crosses 0 at i*."""
    b_istar = float(B_FUNC(I_STAR))
    assert abs(b_istar - I_STAR) < 0.1  # within 0.1 at the critical point


# ---------------------------------------------------------------------------
# 6  Value continuity at x = b(i)
# ---------------------------------------------------------------------------

def test_value_continuity_at_boundary():
    """v(b(i)⁻, i) = v(b(i)⁺, i) for several i values."""
    test_i_vals = [0.1, 0.2, 0.3]
    for ii in test_i_vals:
        b_i = float(B_FUNC(ii))
        eps = 1e-5
        v_left = candidate_value(b_i - eps, ii, B_FUNC, I_STAR, ALPHA, BETA, MU, RHO, Q)
        v_right = candidate_value(b_i + eps, ii, B_FUNC, I_STAR, ALPHA, BETA, MU, RHO, Q)
        assert abs(v_left - v_right) < 1e-4, (
            f"Continuity error at i={ii}: |v_left-v_right|={abs(v_left-v_right):.2e}"
        )


# ---------------------------------------------------------------------------
# 7  Smooth fit: vₓ(b(i)⁻, i) = e^{−qi}
# ---------------------------------------------------------------------------

def test_smooth_fit():
    """vₓ(b(i)⁻, i) ≈ e^{−qi} for several i values."""
    test_i_vals = [0.1, 0.2, 0.3]
    for ii in test_i_vals:
        res = verify_smooth_fit(
            ii, B_FUNC, lambda i: float(B_DERIV(i)),
            ALPHA, BETA, MU, SIGMA, RHO, Q
        )
        assert res["smooth_fit_error"] < 1e-3, (
            f"Smooth-fit error at i={ii}: {res['smooth_fit_error']:.2e}"
        )


# ---------------------------------------------------------------------------
# 8  PDE residual in C
# ---------------------------------------------------------------------------

def test_pde_residual_in_C():
    """|(1/2)σ²vₓₓ + μvₓ − ρv| < 1e-4 at sample interior points."""
    test_i_vals = [0.1, 0.2, 0.3]
    for ii in test_i_vals:
        b_i = float(B_FUNC(ii))
        x_test = (ii + b_i) / 2.0  # midpoint of [i, b(i)]
        res = verify_pde_residual(
            x_test, ii, B_FUNC, lambda i: float(B_DERIV(i)),
            I_STAR, ALPHA, BETA, MU, SIGMA, RHO, Q
        )
        assert res["pde_residual"] < 1e-4, (
            f"PDE residual at (x={x_test:.3f}, i={ii}): {res['pde_residual']:.2e}"
        )


# ---------------------------------------------------------------------------
# 9  v(0, 0) = 0 or very small
# ---------------------------------------------------------------------------

def test_value_origin():
    """v(0, 0) should be 0 (boundary of the domain)."""
    v = candidate_value(0.0, 0.0, B_FUNC, I_STAR, ALPHA, BETA, MU, RHO, Q)
    assert abs(v) < 1e-4


# ---------------------------------------------------------------------------
# 10  v > 0 in C
# ---------------------------------------------------------------------------

def test_value_positive_in_C():
    """v(x, i) > 0 for interior points of C."""
    test_points = [(0.5, 0.1), (0.8, 0.2), (1.0, 0.3)]
    for x, i in test_points:
        b_i = float(B_FUNC(i))
        if x < i or x > b_i:
            continue
        v = candidate_value(x, i, B_FUNC, I_STAR, ALPHA, BETA, MU, RHO, Q)
        assert v > 0, f"v({x},{i}) = {v} ≤ 0"
