"""
Sign transformation between infimum and supremum formulations.

The infimum formulation tracks a state (X, I) where I is the running
infimum of X.  Under the sign flip

    Y = −X,   S = −I,

the state (Y, S) lives in the **supremum** state space where S is the
running supremum of Y.

State-space correspondence
--------------------------
* Infimum:  {(x, i) : x ≥ i ≥ 0}.
* Supremum: {(y, s) : y ≤ s ≤ 0}.

Because D is non-decreasing and D_t reduces X_t, it increases Y_t = −X_t.
The running supremum S_t = −I_t therefore increases (equivalently, I_t
decreases) whenever Y_t reaches a new maximum.
"""

from __future__ import annotations

from typing import Callable

from .singular_control_integrals import (
    classify_jump_scenario,
    diamond_jump_contribution,
)

_EPS: float = 1e-12


# ---------------------------------------------------------------------------
# Coordinate transforms
# ---------------------------------------------------------------------------

def inf_to_sup_state(x: float, i: float) -> tuple[float, float]:
    """Map an infimum-formulation state to supremum coordinates.

    Parameters
    ----------
    x:
        Position value, x ≥ i ≥ 0.
    i:
        Running infimum value.

    Returns
    -------
    tuple[float, float]
        ``(y, s) = (−x, −i)`` with y ≤ s ≤ 0.
    """
    assert x >= i - _EPS, f"x={x:.6g} < i={i:.6g}"
    assert i >= -_EPS, f"i={i:.6g} < 0"
    return -x, -i


def sup_to_inf_state(y: float, s: float) -> tuple[float, float]:
    """Map a supremum-formulation state to infimum coordinates.

    Parameters
    ----------
    y:
        Position value, y ≤ s ≤ 0.
    s:
        Running supremum value.

    Returns
    -------
    tuple[float, float]
        ``(x, i) = (−y, −s)`` with x ≥ i ≥ 0.
    """
    assert y <= s + _EPS, f"y={y:.6g} > s={s:.6g}"
    assert s <= _EPS, f"s={s:.6g} > 0"
    return -y, -s


# ---------------------------------------------------------------------------
# Jump-scenario transformation
# ---------------------------------------------------------------------------

def transform_jump_scenario(
    x_pre: float, i_pre: float, delta_d: float
) -> dict:
    """Transform a jump and classify the scenario in both coordinate systems.

    Parameters
    ----------
    x_pre, i_pre:
        Pre-jump state in infimum coordinates.
    delta_d:
        Jump size ΔD ≥ 0 (same in both formulations).

    Returns
    -------
    dict
        Keys:

        * ``'inf_pre'``      – (x_pre, i_pre).
        * ``'inf_post'``     – post-jump state in infimum coords.
        * ``'sup_pre'``      – (y_pre, s_pre) = (−x_pre, −i_pre).
        * ``'sup_post'``     – post-jump state in supremum coords.
        * ``'scenario_inf'`` – scenario label ('a', 'b', or 'c') in inf.
        * ``'scenario_sup'`` – scenario label in sup (identical by symmetry).
        * ``'delta_d'``      – the common jump size ΔD.
    """
    from .singular_control_integrals import jump_post_state

    scenario = classify_jump_scenario(x_pre, i_pre, delta_d)
    x_post, i_post = jump_post_state(x_pre, i_pre, delta_d)

    y_pre, s_pre = inf_to_sup_state(x_pre, i_pre)
    y_post, s_post = inf_to_sup_state(x_post, i_post)

    return {
        "inf_pre": (x_pre, i_pre),
        "inf_post": (x_post, i_post),
        "sup_pre": (y_pre, s_pre),
        "sup_post": (y_post, s_post),
        "scenario_inf": scenario,
        "scenario_sup": scenario,  # geometry is symmetric under sign flip
        "delta_d": delta_d,
    }


# ---------------------------------------------------------------------------
# Supremum Diamond jump contribution
# ---------------------------------------------------------------------------

def supremum_diamond_jump_contribution(
    y_pre: float,
    s_pre: float,
    delta_d: float,
    g_sup: Callable[[float, float], float],
    discount: float = 1.0,
) -> float:
    """Compute the Diamond jump contribution in supremum coordinates.

    Internally maps to infimum coordinates and delegates to
    :func:`~singular_control_integrals.diamond_jump_contribution`.

    In supremum coordinates the reward density is ``g_sup(y, s)``.  The
    equivalent infimum density is ``g_inf(x, i) = g_sup(−x, −i)``.

    Parameters
    ----------
    y_pre:
        Pre-jump Y value; must satisfy ``y_pre ≤ s_pre ≤ 0``.
    s_pre:
        Pre-jump S (running supremum) value.
    delta_d:
        Jump size ΔD ≥ 0.
    g_sup:
        Reward-density function in supremum coordinates: g_sup(y, s).
    discount:
        Scalar discount factor at the jump time (default 1).

    Returns
    -------
    float
        Discounted Diamond jump contribution (supremum formulation).
    """
    x_pre, i_pre = sup_to_inf_state(y_pre, s_pre)

    # Define g in infimum coords via the sign map
    def g_inf(x: float, i: float) -> float:
        return g_sup(-x, -i)

    return diamond_jump_contribution(x_pre, i_pre, delta_d, g_inf, discount)


# ---------------------------------------------------------------------------
# Equivalence verification
# ---------------------------------------------------------------------------

def verify_inf_sup_equivalence(
    x_pre: float,
    i_pre: float,
    delta_d: float,
    g_inf: Callable[[float, float], float],
    atol: float = 1e-10,
) -> dict:
    """Verify that the Diamond contribution is the same in both formulations.

    Computes the Diamond jump contribution using:

    1. The infimum formulation directly with *g_inf*.
    2. The supremum formulation with ``g_sup(y, s) = g_inf(−y, −s)``,
       converting (x_pre, i_pre) → (y_pre, s_pre) = (−x_pre, −i_pre).

    Both must agree up to *atol*.

    Parameters
    ----------
    x_pre, i_pre:
        Pre-jump state in infimum coordinates.
    delta_d:
        Jump size ΔD ≥ 0.
    g_inf:
        Reward-density function in infimum coordinates.
    atol:
        Absolute tolerance for the equality check.

    Returns
    -------
    dict
        Keys: ``'inf_value'``, ``'sup_value'``, ``'error'``, ``'passed'``.
    """
    inf_value = diamond_jump_contribution(x_pre, i_pre, delta_d, g_inf)

    y_pre, s_pre = inf_to_sup_state(x_pre, i_pre)
    g_sup = lambda y, s: g_inf(-y, -s)
    sup_value = supremum_diamond_jump_contribution(y_pre, s_pre, delta_d, g_sup)

    error = abs(inf_value - sup_value)
    return {
        "inf_value": inf_value,
        "sup_value": sup_value,
        "error": error,
        "passed": error < atol,
    }
