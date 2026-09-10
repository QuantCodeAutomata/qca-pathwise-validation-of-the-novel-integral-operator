"""Pytest tests for src.models.dividends_mu_nonpos_qpos.

Covers:
* V(0, 0, q) = 0.
* V(x, x, q) = (1 − e^{−qx})/q.
* V(x, 0, q) = x.
* Non-negativity.
* Decomposition matches closed form.
* Small-q limit.
* Numerical stability for very small q.
* Diamond operator agreement.
* Monotonicity in x and i.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.models.dividends_mu_nonpos_qpos import (
    value_immediate_payout,
    decompose_initial_jump,
)
from src.operators.singular_control_integrals import diamond_jump_contribution

TOL = 1e-8


# ---------------------------------------------------------------------------
# 1  V(0, 0, q) = 0
# ---------------------------------------------------------------------------

def test_value_at_origin():
    """V(0, 0, q) = 0 for any q > 0."""
    for q in [0.1, 0.5, 1.0, 2.0]:
        v = value_immediate_payout(0.0, 0.0, q)
        assert abs(v) < TOL, f"V(0,0,{q}) = {v}, expected 0"


# ---------------------------------------------------------------------------
# 2  V(x, x, q) = (1 − e^{−qx})/q
# ---------------------------------------------------------------------------

def test_value_x_equals_i():
    """When x = i, the entire dividend is paid diagonally: V = (1-e^{-qx})/q."""
    for x in [0.5, 1.0, 2.0, 3.0]:
        for q in [0.1, 0.5, 1.0]:
            v = value_immediate_payout(x, x, q)
            expected = (1.0 - np.exp(-q * x)) / q
            assert abs(v - expected) < TOL, (
                f"V({x},{x},{q}) = {v}, expected {expected}"
            )


# ---------------------------------------------------------------------------
# 3  V(x, 0, q) = x
# ---------------------------------------------------------------------------

def test_value_i_equals_0():
    """When i = 0, horizontal payment only: V(x, 0, q) = x."""
    for x in [0.5, 1.0, 2.0, 4.0]:
        for q in [0.1, 1.0, 2.0]:
            v = value_immediate_payout(x, 0.0, q)
            assert abs(v - x) < TOL, f"V({x}, 0, {q}) = {v}, expected {x}"


# ---------------------------------------------------------------------------
# 4  Non-negativity
# ---------------------------------------------------------------------------

def test_value_positive():
    """V(x, i, q) ≥ 0 for all valid (x, i) with x ≥ i ≥ 0."""
    for x in [0.5, 1.0, 3.0]:
        for i in [0.0, 0.3, x]:
            for q in [0.1, 1.0]:
                v = value_immediate_payout(x, i, q)
                assert v >= -TOL, f"V({x},{i},{q}) = {v} < 0"


# ---------------------------------------------------------------------------
# 5  Decomposition sums to value
# ---------------------------------------------------------------------------

def test_decomposition_sums_to_value():
    """Horizontal + diagonal = V(x, i, q) for all test cases."""
    for x in [0.5, 1.0, 2.0, 3.0]:
        for i in [0.0, 0.3, x]:
            for q in [0.1, 0.5, 1.0]:
                dec = decompose_initial_jump(x, i, q)
                assert dec["match"], (
                    f"Decomp mismatch at ({x},{i},{q}): "
                    f"total={dec['total']:.8f}, formula={dec['check_formula']:.8f}"
                )
                total = dec["horizontal_contribution"] + dec["diagonal_contribution"]
                assert abs(total - dec["check_formula"]) < TOL


# ---------------------------------------------------------------------------
# 6  Small-q limit: V(x, 0, q) → x as q → 0
# ---------------------------------------------------------------------------

def test_small_q_limit():
    """As q → 0, V(x, 0, q) → x for the i=0 case (immediately verified)."""
    x = 2.0
    for q in [0.1, 0.01, 0.001]:
        v = value_immediate_payout(x, 0.0, q)
        assert abs(v - x) < TOL


# ---------------------------------------------------------------------------
# 7  Numerical stability for very small q
# ---------------------------------------------------------------------------

def test_stable_formula_small_q():
    """V is finite and non-negative for q = 1e-6."""
    x, i, q = 2.0, 1.0, 1e-6
    v = value_immediate_payout(x, i, q)
    assert np.isfinite(v), f"V({x},{i},{q}) = {v} is not finite"
    assert v >= -TOL


# ---------------------------------------------------------------------------
# 8  Diamond operator matches
# ---------------------------------------------------------------------------

def test_diamond_operator_matches():
    """Diamond operator with g = e^{-q i} reproduces V(x, i, q)."""
    x, i, q = 3.0, 1.0, 0.5

    # The infimum-weighted density
    def g(xv: float, iv: float) -> float:
        return np.exp(-q * iv)

    v_formula = value_immediate_payout(x, i, q)
    v_diamond = diamond_jump_contribution(x, i, x, g)

    assert abs(v_diamond - v_formula) < 1e-6, (
        f"Diamond operator: {v_diamond:.8f}, formula: {v_formula:.8f}"
    )


# ---------------------------------------------------------------------------
# 9  V is increasing in x
# ---------------------------------------------------------------------------

def test_value_increasing_x():
    """V(x, i, q) is increasing in x for fixed i and q."""
    i, q = 0.5, 0.5
    x_vals = np.linspace(i, i + 3.0, 30)
    vals = np.array([value_immediate_payout(float(xi), i, q) for xi in x_vals])
    assert np.all(np.diff(vals) >= -TOL)


# ---------------------------------------------------------------------------
# 10  V is decreasing in i
# ---------------------------------------------------------------------------

def test_value_decreasing_i():
    """V(x, i, q) is decreasing in i for fixed x and q (higher I = worse)."""
    x, q = 3.0, 0.5
    i_vals = np.linspace(0.0, x, 30)
    vals = np.array([value_immediate_payout(x, float(iv), q) for iv in i_vals])
    assert np.all(np.diff(vals) <= TOL)
