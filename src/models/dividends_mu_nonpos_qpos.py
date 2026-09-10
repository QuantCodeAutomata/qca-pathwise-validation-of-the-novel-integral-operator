"""
Dividend model for μ ≤ 0, q > 0: immediate full-payout policy.

Model
-----
The controlled surplus process is

    X_t = x + μ t + σ W_t − D_t,
    I_t = i ∧ inf_{0 ≤ s ≤ t} X_s^D.

The objective includes a q-weighted running-infimum penalty:

    V(x, i) = sup_D E[∫₀^{τ₀} e^{−ρ t − q I_t} dD_t].

For μ ≤ 0 the optimal policy is D_t* = x at t = 0 (immediate full payout),
resulting in the closed-form value

    V(x, i) = e^{−qi}(x − i) + (1 − e^{−qi})/q,

which decomposes as:

* **Horizontal segment** of the initial jump (from (x, i) to (i, i)):
      e^{−qi} · (x − i).
* **Diagonal segment** (from (i, i) to (0, 0)):
      ∫₀^i e^{−q(i − u)} du = (1 − e^{−qi})/q.

Pathwise interpretation
-----------------------
The Diamond (⋄) integral of g(x, i) = e^{−qi} over the initial jump ΔD = x,
pre-state (x, i), reproduces V(x, i) exactly (see :func:`decompose_initial_jump`).
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Value function
# ---------------------------------------------------------------------------

def value_immediate_payout(x: float, i: float, q: float) -> float:
    """Evaluate V(x, i) for the immediate-payout policy (μ ≤ 0, q > 0).

    Uses the numerically stable form

        V(x, i) = e^{−qi}·(x − i) − expm1(−qi)/q,

    where ``expm1(z) = e^z − 1`` avoids cancellation for small *qi*.

    For very small *q* (< 1 × 10⁻¹⁰) a Taylor expansion is used to avoid
    division by near-zero:

        V(x, i) ≈ x − q·i·(x − i) + O(q²).

    Parameters
    ----------
    x:
        Current surplus; x ≥ i ≥ 0.
    i:
        Running infimum; i ≥ 0.
    q:
        Infimum-penalty rate; q > 0.

    Returns
    -------
    float
        V(x, i).

    Raises
    ------
    AssertionError
        If state constraints are violated.
    """
    assert x >= i - 1e-12, f"x={x:.6g} < i={i:.6g}"
    assert i >= -1e-12, f"i={i:.6g} < 0"
    assert q >= 0.0, f"q={q:.6g} must be non-negative"

    if q < 1e-10:
        # Series expansion: V ≈ x − q·i·(x−i) + q²·i²·(x−i)/2 + q²·i³/6 + ...
        # Leading terms: V = x − q·i·(x−i+i/2) + O(q²) = x − q·i·(x−i/2)
        # More precisely to O(q²):
        qi = q * i
        return float(x - qi * (x - i + 0.5 * i))

    exp_neg_qi = np.exp(-q * i)
    return float(exp_neg_qi * (x - i) + (-np.expm1(-q * i)) / q)


def value_immediate_payout_vectorized(
    x_arr: np.ndarray, i_arr: np.ndarray, q: float
) -> np.ndarray:
    """Vectorized evaluation of V(x, i) over arrays of (x, i) pairs.

    Parameters
    ----------
    x_arr:
        Array of surplus values; each entry must satisfy x ≥ i ≥ 0.
    i_arr:
        Array of running-infimum values; same shape as *x_arr*.
    q:
        Infimum-penalty rate; q > 0.

    Returns
    -------
    np.ndarray
        Array of V(x, i) values with the same shape as *x_arr*.
    """
    x_arr = np.asarray(x_arr, dtype=float)
    i_arr = np.asarray(i_arr, dtype=float)

    assert np.all(x_arr >= i_arr - 1e-12), "State constraint x ≥ i violated"
    assert np.all(i_arr >= -1e-12), "i must be non-negative"

    if q < 1e-10:
        qi = q * i_arr
        return x_arr - qi * (x_arr - i_arr + 0.5 * i_arr)

    exp_neg_qi = np.exp(-q * i_arr)
    return exp_neg_qi * (x_arr - i_arr) + (-np.expm1(-q * i_arr)) / q


# ---------------------------------------------------------------------------
# Pathwise decomposition
# ---------------------------------------------------------------------------

def decompose_initial_jump(x: float, i: float, q: float) -> dict:
    """Decompose V(x, i) into horizontal and diagonal Diamond-integral pieces.

    For the initial full payout ΔD = x at pre-state (x, i):

    * **Horizontal** (path segment from (x, i) to (i, i)):
          ∫₀^{x−i} e^{−qi} du = e^{−qi} · (x − i).

    * **Diagonal** (path segment from (i, i) to (0, 0)):
          ∫₀^i e^{−q(i−v)} dv = (1 − e^{−qi})/q.

    Parameters
    ----------
    x:
        Surplus x ≥ i ≥ 0.
    i:
        Running infimum i ≥ 0.
    q:
        Infimum-penalty rate q > 0.

    Returns
    -------
    dict
        Keys:

        * ``'horizontal_contribution'`` – e^{−qi} · (x − i).
        * ``'diagonal_contribution'``   – (1 − e^{−qi})/q.
        * ``'total'``                   – sum of the two pieces.
        * ``'check_formula'``           – V(x, i) from the closed form.
        * ``'match'``                   – True if |total − check_formula| < 1e-10.
    """
    assert x >= i - 1e-12
    assert i >= -1e-12
    assert q > 0.0, f"q must be positive, got {q}"

    if q < 1e-10:
        horiz = (x - i)                             # e^{-qi} ≈ 1
        diag = i                                    # (1 − e^{-qi})/q ≈ i
    else:
        exp_neg_qi = np.exp(-q * i)
        horiz = float(exp_neg_qi * (x - i))
        diag = float(-np.expm1(-q * i) / q)        # = (1 − e^{-qi})/q

    total = horiz + diag
    check = value_immediate_payout(x, i, q)

    return {
        "horizontal_contribution": horiz,
        "diagonal_contribution": diag,
        "total": total,
        "check_formula": check,
        "match": abs(total - check) < 1e-10,
    }


# ---------------------------------------------------------------------------
# Monte Carlo verification of optimality
# ---------------------------------------------------------------------------

def verify_optimality_numerically(
    x: float,
    i: float,
    mu: float,
    sigma: float,
    rho: float,
    q: float,
    n_paths: int = 5_000,
    dt: float = 0.01,
    T_max: float = 50.0,
    seed: int = 42,
) -> dict:
    """Verify that immediate payout dominates benchmark policies via simulation.

    Simulates two sub-optimal policies and compares their Monte Carlo values
    against the analytical V(x, i):

    1. **No-control** (D ≡ 0): no dividends are ever paid.  Expected
       discounted value = 0 (trivially).

    2. **Delayed payout** (wait until T_delay = min(5.0, T_max/2), then pay
       all): simulate X_t = x + μt + σW_t (no dividends), and at time
       T_delay pay ΔD = X_{T_delay} if the path has not already ruined.
       The value per path is

           e^{−ρ T_delay} · V(X_{T_delay}, I_{T_delay}, q)  · 1_{τ₀ > T_delay},

       where I_{T_delay} = i ∧ inf_{0 ≤ s ≤ T_delay} X_s.

    Because V is the optimal value for the immediate-payout policy, we
    expect ``analytical_value ≥ delayed_mc``.

    Parameters
    ----------
    x, i:
        Initial state (x ≥ i ≥ 0).
    mu:
        Drift (expected μ ≤ 0 for this module).
    sigma:
        Diffusion coefficient σ > 0.
    rho:
        Discount rate ρ > 0.
    q:
        Infimum-penalty rate q > 0.
    n_paths:
        Number of Monte Carlo paths.
    dt:
        Euler time step.
    T_max:
        Upper bound on simulation horizon.
    seed:
        Random seed for reproducibility.

    Returns
    -------
    dict
        Keys:

        * ``'analytical_value'`` – V(x, i) from closed form.
        * ``'no_control_mc'``   – 0.0 (trivial benchmark).
        * ``'delayed_mc'``      – MC estimate of delayed-payout value.
        * ``'immediate_wins'``  – True if analytical ≥ delayed_mc.
        * ``'delay_time'``      – T_delay used.
        * ``'n_paths'``         – number of paths simulated.
    """
    assert x >= i - 1e-12
    assert i >= -1e-12
    assert sigma > 0.0
    assert rho > 0.0
    assert q > 0.0

    analytical = value_immediate_payout(x, i, q)
    T_delay = min(5.0, T_max / 2.0)
    n_steps = max(1, int(round(T_delay / dt)))

    rng = np.random.default_rng(seed)

    # Generate all Brownian increments up front: shape (n_steps, n_paths)
    dW = rng.normal(loc=0.0, scale=np.sqrt(dt), size=(n_steps, n_paths))

    # Vectorised path simulation
    X = np.full(n_paths, x)          # current surplus
    I = np.full(n_paths, i)          # running infimum
    alive = np.ones(n_paths, dtype=bool)  # True = not yet ruined

    for k in range(n_steps):
        X = X + mu * dt + sigma * dW[k]
        I = np.minimum(I, X)
        alive &= X > 0.0

    # Delayed payout value: e^{-rho*T_delay} * V(X, I, q) for surviving paths
    discount = np.exp(-rho * T_delay)
    delayed_vals = np.where(
        alive,
        discount * value_immediate_payout_vectorized(
            np.maximum(X, 0.0), np.maximum(I, 0.0), q
        ),
        0.0,
    )
    delayed_mc = float(np.mean(delayed_vals))

    return {
        "analytical_value": analytical,
        "no_control_mc": 0.0,
        "delayed_mc": delayed_mc,
        "immediate_wins": analytical >= delayed_mc,
        "delay_time": T_delay,
        "n_paths": n_paths,
    }
