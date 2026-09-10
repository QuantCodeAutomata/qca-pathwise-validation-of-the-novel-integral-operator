"""Pytest tests for src.operators.singular_control_integrals.

Covers:
* Scenario classification (a), (b), (c).
* Post-jump state computation.
* Diamond operator against analytical integrals.
* Box operator for all scenarios.
* Finite-difference line-integral identity.
* Multiple-jump additivity.
* Edge cases: zero jump, state constraints, numerical stability, exponential g.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import integrate

from src.operators.singular_control_integrals import (
    classify_jump_scenario,
    jump_post_state,
    diamond_jump_contribution,
    box_jump_contribution,
    verify_finite_difference_via_line_integral,
)

TOL = 1e-8  # Absolute tolerance for all assertions


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _quad(f, a, b) -> float:
    val, _ = integrate.quad(f, a, b)
    return float(val)


# ---------------------------------------------------------------------------
# 1–3  Classify jump scenario
# ---------------------------------------------------------------------------

def test_classify_jump_scenario_a():
    """x=3, i=1, ΔD=1 → gap=2, ΔD ≤ gap → scenario 'a'."""
    assert classify_jump_scenario(3.0, 1.0, 1.0) == "a"


def test_classify_jump_scenario_b():
    """x=2, i=2, ΔD=1 → on diagonal → scenario 'b'."""
    assert classify_jump_scenario(2.0, 2.0, 1.0) == "b"


def test_classify_jump_scenario_c():
    """x=3, i=1, ΔD=3 → gap=2, ΔD > gap → scenario 'c'."""
    assert classify_jump_scenario(3.0, 1.0, 3.0) == "c"


# ---------------------------------------------------------------------------
# 4–6  Post-jump state
# ---------------------------------------------------------------------------

def test_post_state_scenario_a():
    """Horizontal jump: x_post = 3-1 = 2, i_post = 1."""
    x_post, i_post = jump_post_state(3.0, 1.0, 1.0)
    assert abs(x_post - 2.0) < TOL
    assert abs(i_post - 1.0) < TOL


def test_post_state_scenario_b():
    """Diagonal jump: x_post = 2-1 = 1, i_post = 2-1 = 1."""
    x_post, i_post = jump_post_state(2.0, 2.0, 1.0)
    assert abs(x_post - 1.0) < TOL
    assert abs(i_post - 1.0) < TOL


def test_post_state_scenario_c():
    """Hockey-stick: x_post = i_post = 3-3 = 0."""
    x_post, i_post = jump_post_state(3.0, 1.0, 3.0)
    assert abs(x_post - 0.0) < TOL
    assert abs(i_post - 0.0) < TOL


# ---------------------------------------------------------------------------
# 7–9  Diamond g=1
# ---------------------------------------------------------------------------

def test_diamond_g1_scenario_a():
    """∫₀¹ 1 du = 1.0 for scenario (a)."""
    g = lambda x, i: 1.0
    result = diamond_jump_contribution(3.0, 1.0, 1.0, g)
    assert abs(result - 1.0) < TOL


def test_diamond_g1_scenario_b():
    """∫₀^{1.5} 1 du = 1.5 for scenario (b)."""
    g = lambda x, i: 1.0
    result = diamond_jump_contribution(2.0, 2.0, 1.5, g)
    assert abs(result - 1.5) < TOL


def test_diamond_g1_scenario_c():
    """Total path length = delta_d = 3.0 for scenario (c)."""
    g = lambda x, i: 1.0
    result = diamond_jump_contribution(3.0, 1.0, 3.0, g)
    assert abs(result - 3.0) < TOL


# ---------------------------------------------------------------------------
# 10  Diamond g=x, scenario (a)
# ---------------------------------------------------------------------------

def test_diamond_gx_scenario_a():
    """∫₀¹ (3 − u) du = 3 − 0.5 = 2.5."""
    g = lambda x, i: x
    result = diamond_jump_contribution(3.0, 1.0, 1.0, g)
    analytical = _quad(lambda u: 3.0 - u, 0.0, 1.0)
    assert abs(result - analytical) < TOL
    assert abs(result - 2.5) < TOL


# ---------------------------------------------------------------------------
# 11  Diamond g=x+i, scenario (c)
# ---------------------------------------------------------------------------

def test_diamond_gxi_scenario_c():
    """Hockey-stick integral for g=x+i: verify analytically."""
    g = lambda x, i: x + i
    x_pre, i_pre, delta_d = 3.0, 1.0, 3.0
    gap = x_pre - i_pre  # 2.0
    extra = delta_d - gap  # 1.0

    # Horizontal: ∫₀² (3-u + 1) du = ∫₀² (4-u) du = 4×2 - 2 = 6
    horiz = _quad(lambda u: (x_pre - u) + i_pre, 0.0, gap)
    # Diagonal: ∫₀¹ (1-u + 1-u) du = ∫₀¹ (2-2u) du = 2 - 1 = 1
    diag = _quad(lambda u: 2.0 * (i_pre - u), 0.0, extra)
    analytical = horiz + diag

    result = diamond_jump_contribution(x_pre, i_pre, delta_d, g)
    assert abs(result - analytical) < TOL


# ---------------------------------------------------------------------------
# 12  Box = 0 for scenario (a)
# ---------------------------------------------------------------------------

def test_box_zero_scenario_a():
    """Box contribution is 0 for horizontal-only jump."""
    g = lambda x, i: x + i
    result = box_jump_contribution(3.0, 1.0, 1.0, g)
    assert abs(result - 0.0) < TOL


# ---------------------------------------------------------------------------
# 13  Box > 0 for scenario (c)
# ---------------------------------------------------------------------------

def test_box_nonzero_scenario_c():
    """Box contribution is positive for hockey-stick jump."""
    g = lambda x, i: 1.0
    result = box_jump_contribution(3.0, 1.0, 3.0, g)
    assert result > 0.0


# ---------------------------------------------------------------------------
# 14  Box = Diamond for scenario (b)
# ---------------------------------------------------------------------------

def test_box_diagonal_scenario_b():
    """Box = Diamond for scenario (b): ∫₀^{ΔD} g(x-u, i-u) du."""
    g = lambda x, i: x + i
    x_pre, i_pre, delta_d = 2.0, 2.0, 1.5
    box_val = box_jump_contribution(x_pre, i_pre, delta_d, g)
    expected = _quad(lambda u: (x_pre - u) + (i_pre - u), 0.0, delta_d)
    assert abs(box_val - expected) < TOL


# ---------------------------------------------------------------------------
# 15  Finite-difference identity
# ---------------------------------------------------------------------------

def test_finite_difference_identity():
    """For v = x² + i², line integral equals finite difference for all scenarios."""
    v = lambda x, i: x**2 + i**2
    dv_dx = lambda x, i: 2.0 * x
    dv_di = lambda x, i: 2.0 * i

    for x_pre, i_pre, delta_d in [(3.0, 1.0, 1.0), (2.0, 2.0, 1.5), (3.0, 1.0, 3.0)]:
        res = verify_finite_difference_via_line_integral(
            x_pre, i_pre, delta_d, v, dv_dx, dv_di
        )
        assert res["error"] < TOL, (
            f"FD identity failed for ({x_pre},{i_pre},{delta_d}): "
            f"error={res['error']:.2e}"
        )


# ---------------------------------------------------------------------------
# 16  Multiple-jump additivity
# ---------------------------------------------------------------------------

def test_multiple_jumps_additivity():
    """Two sequential jumps sum equals single combined jump of the same total size."""
    g = lambda x, i: x + i
    x0, i0 = 5.0, 1.0
    d1, d2 = 1.0, 1.5

    # Sequential
    c1 = diamond_jump_contribution(x0, i0, d1, g)
    x1, i1 = jump_post_state(x0, i0, d1)
    c2 = diamond_jump_contribution(x1, i1, d2, g)
    sequential = c1 + c2

    # Single equivalent jump
    single = diamond_jump_contribution(x0, i0, d1 + d2, g)

    assert abs(sequential - single) < TOL


# ---------------------------------------------------------------------------
# 17  Edge case: zero jump
# ---------------------------------------------------------------------------

def test_edge_case_zero_jump():
    """Delta_d = 0 yields zero contribution."""
    g = lambda x, i: x + i
    result = diamond_jump_contribution(3.0, 1.0, 0.0, g)
    assert abs(result - 0.0) < TOL


# ---------------------------------------------------------------------------
# 18  State constraint: x_pre >= i_pre
# ---------------------------------------------------------------------------

def test_state_constraint():
    """Assert that x_pre < i_pre raises an error."""
    g = lambda x, i: 1.0
    with pytest.raises((AssertionError, ValueError)):
        diamond_jump_contribution(1.0, 2.0, 0.5, g)


# ---------------------------------------------------------------------------
# 19  Numerical stability: large values
# ---------------------------------------------------------------------------

def test_numerical_stability():
    """Large x, i values do not produce NaN or overflow."""
    g = lambda x, i: 1.0
    result = diamond_jump_contribution(1e3, 1.0, 10.0, g)
    assert np.isfinite(result)
    assert abs(result - 10.0) < TOL


# ---------------------------------------------------------------------------
# 20  Exponential g
# ---------------------------------------------------------------------------

def test_exponential_g():
    """g = exp(x+i), scenario (a): compare operator to analytical."""
    g = lambda x, i: np.exp(x + i)
    x_pre, i_pre, delta_d = 3.0, 1.0, 1.0  # scenario (a)

    analytical = _quad(lambda u: np.exp((x_pre - u) + i_pre), 0.0, delta_d)
    result = diamond_jump_contribution(x_pre, i_pre, delta_d, g)
    assert abs(result - analytical) < TOL
