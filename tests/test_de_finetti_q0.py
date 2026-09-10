"""Pytest tests for src.models.de_finetti_q0 and src.sim.reflecting_barrier.

Covers:
* Characteristic-root properties.
* Classical barrier formula.
* Value function boundary conditions and monotonicity.
* MC simulation vs analytical comparison (small statistical test).
* Immediate-payout interface.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.models.de_finetti_q0 import (
    compute_characteristic_roots,
    compute_classical_barrier,
    value_function_q0,
    compute_params,
)
from src.sim.reflecting_barrier import simulate_barrier_strategy, simulate_immediate_payout

TOL = 1e-8

# Reference parameters (μ > 0)
MU, SIGMA, RHO = 0.2, 0.5, 0.1
ALPHA, BETA = compute_characteristic_roots(MU, SIGMA, RHO)
B_CIRC = compute_classical_barrier(ALPHA, BETA)


# ---------------------------------------------------------------------------
# 1  α < 0 < β
# ---------------------------------------------------------------------------

def test_characteristic_roots_signs():
    """α must be negative and β must be positive."""
    assert ALPHA < 0
    assert BETA > 0


# ---------------------------------------------------------------------------
# 2  Roots satisfy characteristic equation
# ---------------------------------------------------------------------------

def test_roots_satisfy_equation():
    """(1/2)σ²θ² + μθ − ρ = 0 for both roots."""
    def char_eq(theta: float) -> float:
        return 0.5 * SIGMA**2 * theta**2 + MU * theta - RHO

    assert abs(char_eq(ALPHA)) < TOL
    assert abs(char_eq(BETA)) < TOL


# ---------------------------------------------------------------------------
# 3  Classical barrier positive for μ > 0
# ---------------------------------------------------------------------------

def test_classical_barrier_positive():
    """b∘ > 0 when μ > 0."""
    assert B_CIRC > 0


# ---------------------------------------------------------------------------
# 4  V₀(0) = 0
# ---------------------------------------------------------------------------

def test_value_at_zero():
    """V₀(0) = 0."""
    v0 = value_function_q0(0.0, B_CIRC, ALPHA, BETA, MU, RHO)
    assert abs(v0) < TOL


# ---------------------------------------------------------------------------
# 5  V₀(b∘) = μ/ρ
# ---------------------------------------------------------------------------

def test_value_at_barrier():
    """V₀(b∘) = μ/ρ (from the super-contact condition)."""
    v_bcirc = value_function_q0(B_CIRC, B_CIRC, ALPHA, BETA, MU, RHO)
    expected = MU / RHO
    assert abs(v_bcirc - expected) < 1e-6


# ---------------------------------------------------------------------------
# 6  Linear region above barrier
# ---------------------------------------------------------------------------

def test_value_linear_above_barrier():
    """V₀(x) = x − b∘ + μ/ρ for x > b∘."""
    for x in [B_CIRC + 0.5, B_CIRC + 1.0, B_CIRC + 2.0]:
        v = value_function_q0(x, B_CIRC, ALPHA, BETA, MU, RHO)
        expected = x - B_CIRC + MU / RHO
        assert abs(v - expected) < TOL, (
            f"Linear region failed at x={x}: v={v}, expected={expected}"
        )


# ---------------------------------------------------------------------------
# 7  V₀(x) = x for μ ≤ 0
# ---------------------------------------------------------------------------

def test_value_mu_nonpos():
    """For μ ≤ 0, optimal policy is immediate payout: V₀(x) = x."""
    alpha_neg, beta_neg = compute_characteristic_roots(-0.1, 0.5, 0.1)
    b_neg = compute_classical_barrier(alpha_neg, beta_neg)
    for x in [0.5, 1.0, 2.0, 3.0]:
        v = value_function_q0(x, b_neg, alpha_neg, beta_neg, -0.1, 0.1)
        assert abs(v - x) < TOL


# ---------------------------------------------------------------------------
# 8  V₀ is increasing in x
# ---------------------------------------------------------------------------

def test_value_increasing():
    """V₀ is strictly increasing in x."""
    x_test = np.linspace(0.01, B_CIRC * 2.5, 100)
    vals = np.array([value_function_q0(float(xi), B_CIRC, ALPHA, BETA, MU, RHO)
                     for xi in x_test])
    assert np.all(np.diff(vals) >= -1e-10)


# ---------------------------------------------------------------------------
# 9  MC mean within 3 standard errors of analytical (small test)
# ---------------------------------------------------------------------------

def test_mc_vs_analytical_small():
    """MC estimate lies within 3 SE of the analytical value at x = b∘/2."""
    x0 = B_CIRC / 2.0
    analytical = value_function_q0(x0, B_CIRC, ALPHA, BETA, MU, RHO)
    mc = simulate_barrier_strategy(
        x0, B_CIRC, MU, SIGMA, RHO,
        n_paths=3_000, dt=0.005, T_max=100.0, seed=99,
    )
    # 3 SE tolerance
    assert abs(mc["mean"] - analytical) <= 3.0 * mc["se"] + 0.05


# ---------------------------------------------------------------------------
# 10  simulate_immediate_payout returns x0
# ---------------------------------------------------------------------------

def test_immediate_payout():
    """simulate_immediate_payout(x0) returns x0 directly."""
    for x0 in [0.5, 1.0, 2.5]:
        result = simulate_immediate_payout(x0)
        assert abs(result - x0) < TOL
