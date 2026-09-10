"""
Singular control integral operators: Diamond (⋄) and Box (□).

Implements the pathwise integration operators from the theory of singular control
with a running-infimum state variable.  The controlled process satisfies

    X_t^D = X_0 - D_t  (with additional drift / diffusion terms in full model),
    I_t   = I_0 ∧ inf_{0 ≤ s ≤ t} X_s^D,

where D is a non-decreasing, right-continuous control process.

State space:  M = {(x, i) : x ≥ i ≥ 0}.

References
----------
See Definition 3.1 (Diamond) and Definition 3.2 (Box) in the paper on singular
control with running infimum.

# Using scipy.integrate.quad for numerical integration — Context7 confirmed
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.integrate import quad

# Floating-point tolerance for classifying whether x_pre == i_pre (on diagonal).
_EPS: float = 1e-12


# ---------------------------------------------------------------------------
# Jump-scenario helpers
# ---------------------------------------------------------------------------

def classify_jump_scenario(x_pre: float, i_pre: float, delta_d: float) -> str:
    """Classify a control jump into one of three path scenarios.

    The three scenarios determine the geometry of the path traced by the
    state (X, I) during an instantaneous jump of size *delta_d* in the
    control D.

    Parameters
    ----------
    x_pre:
        Pre-jump value of X (position).  Must satisfy ``x_pre >= i_pre``.
    i_pre:
        Pre-jump value of I (running infimum).  Must satisfy ``i_pre >= 0``.
    delta_d:
        Jump size ΔD ≥ 0.

    Returns
    -------
    str
        ``'a'`` – pure horizontal move: x_pre > i_pre and ΔD ≤ x_pre − i_pre.
        ``'b'`` – pure diagonal move:   x_pre = i_pre (on diagonal).
        ``'c'`` – hockey-stick:          x_pre > i_pre and ΔD > x_pre − i_pre.

    Raises
    ------
    AssertionError
        If the state constraints or ΔD ≥ 0 are violated.
    """
    assert x_pre >= i_pre - _EPS, (
        f"State constraint violated: x_pre={x_pre:.6g} < i_pre={i_pre:.6g}"
    )
    assert i_pre >= -_EPS, f"i_pre must be non-negative, got {i_pre:.6g}"
    assert delta_d >= 0.0, f"delta_d must be non-negative, got {delta_d:.6g}"

    gap = x_pre - i_pre  # horizontal distance to diagonal

    if gap <= _EPS:
        # On (or numerically at) the diagonal → scenario (b)
        return "b"
    if delta_d <= gap + _EPS:
        # Jump does not reach the diagonal → scenario (a)
        return "a"
    # Jump crosses the diagonal → scenario (c)
    return "c"


def jump_post_state(
    x_pre: float, i_pre: float, delta_d: float
) -> tuple[float, float]:
    """Compute the post-jump state after a control jump of size *delta_d*.

    Parameters
    ----------
    x_pre, i_pre:
        Pre-jump state.  Must satisfy ``x_pre ≥ i_pre ≥ 0``.
    delta_d:
        Jump size ΔD ≥ 0.

    Returns
    -------
    tuple[float, float]
        ``(x_post, i_post)`` after the jump.

    Raises
    ------
    AssertionError
        If post-state constraint ``i_post ≥ 0`` is violated.
    """
    scenario = classify_jump_scenario(x_pre, i_pre, delta_d)

    if scenario == "a":
        x_post, i_post = x_pre - delta_d, i_pre
    elif scenario == "b":
        x_post, i_post = x_pre - delta_d, i_pre - delta_d
    else:  # "c"
        # Both coordinates end at x_pre - delta_d (on the diagonal)
        x_post = x_pre - delta_d
        i_post = x_pre - delta_d  # equals x_post

    assert i_post >= -_EPS, (
        f"Post-state infimum i_post={i_post:.6g} < 0; "
        f"jump ΔD={delta_d:.6g} exceeds x_pre={x_pre:.6g}"
    )
    return x_post, i_post


# ---------------------------------------------------------------------------
# Diamond operator — single-jump contribution
# ---------------------------------------------------------------------------

def diamond_jump_contribution(
    x_pre: float,
    i_pre: float,
    delta_d: float,
    g: Callable[[float, float], float],
    discount: float = 1.0,
    use_quad: bool = True,
) -> float:
    """Compute the single-jump contribution to the Diamond (⋄) integral.

    At a jump time with pre-jump state *(x_pre, i_pre)* and jump size *delta_d*,
    the Diamond integral accumulates

        discount × [∫₀^{min(gap, ΔD)} g(x_pre − u, i_pre) du          ← horizontal
                  + ∫₀^{max(ΔD − gap, 0)} g(i_pre − v, i_pre − v) dv] ← diagonal

    where ``gap = x_pre − i_pre``.

    Parameters
    ----------
    x_pre, i_pre:
        Pre-jump state with ``x_pre ≥ i_pre ≥ 0``.
    delta_d:
        Jump size ΔD ≥ 0.
    g:
        Reward-density function g(x, i).
    discount:
        Scalar discount factor e^{−∫r ds} at the jump time (default 1).
    use_quad:
        If ``True`` (default), use ``scipy.integrate.quad`` for high accuracy.
        If ``False``, use a 1 000-point trapezoidal rule as a cross-check.

    Returns
    -------
    float
        Discounted jump contribution to the Diamond integral.
    """
    assert x_pre >= i_pre - _EPS
    assert i_pre >= -_EPS
    assert delta_d >= 0.0

    if delta_d == 0.0:
        return 0.0

    gap = max(x_pre - i_pre, 0.0)  # horizontal distance to diagonal
    horiz_len = min(gap, delta_d)   # length of horizontal segment
    diag_len = max(delta_d - gap, 0.0)  # length of diagonal segment

    def _integrate(integrand: Callable[[float], float], a: float, b: float) -> float:
        """Integrate *integrand* over [a, b] using the selected method."""
        if b <= a + _EPS:
            return 0.0
        if use_quad:
            result, _ = quad(integrand, a, b)
            return float(result)
        # Trapezoidal cross-check
        u = np.linspace(a, b, 1_001)
        y = np.array([integrand(ui) for ui in u])
        return float(np.trapz(y, u))

    # Horizontal segment: u ∈ [0, horiz_len], position = (x_pre − u, i_pre)
    horiz_val = _integrate(lambda u: g(x_pre - u, i_pre), 0.0, horiz_len)

    # Diagonal segment: v ∈ [0, diag_len], position = (i_pre − v, i_pre − v)
    diag_val = _integrate(lambda v: g(i_pre - v, i_pre - v), 0.0, diag_len)

    return discount * (horiz_val + diag_val)


# ---------------------------------------------------------------------------
# Box operator — single-jump contribution
# ---------------------------------------------------------------------------

def box_jump_contribution(
    x_pre: float,
    i_pre: float,
    delta_d: float,
    g: Callable[[float, float], float],
    discount: float = 1.0,
    use_quad: bool = True,
) -> float:
    """Compute the single-jump contribution to the Box (□) integral.

    The Box integral tracks the running-infimum part of the control cost.
    Only the diagonal segment of a jump (where X and I decrease together)
    contributes:

    * Scenario (a): ΔI = 0 → contribution = 0.
    * Scenario (b): full diagonal, length ΔD.
      Contribution = discount × ∫₀^{ΔD} g(x_pre − v, x_pre − v) dv.
    * Scenario (c): diagonal segment has length ΔD − gap.
      Contribution = discount × ∫₀^{ΔD − gap} g(i_pre − v, i_pre − v) dv.

    Parameters
    ----------
    x_pre, i_pre:
        Pre-jump state with ``x_pre ≥ i_pre ≥ 0``.
    delta_d:
        Jump size ΔD ≥ 0.
    g:
        Reward-density function g(x, i).
    discount:
        Scalar discount factor e^{−∫r ds} at the jump time (default 1).
    use_quad:
        If ``True`` (default), use ``scipy.integrate.quad``; otherwise use
        a trapezoidal rule.

    Returns
    -------
    float
        Discounted jump contribution to the Box integral.
    """
    assert x_pre >= i_pre - _EPS
    assert i_pre >= -_EPS
    assert delta_d >= 0.0

    if delta_d == 0.0:
        return 0.0

    scenario = classify_jump_scenario(x_pre, i_pre, delta_d)

    if scenario == "a":
        return 0.0  # Infimum does not change; no Box contribution.

    gap = max(x_pre - i_pre, 0.0)

    if scenario == "b":
        # Diagonal starts at (x_pre, i_pre) = (x_pre, x_pre); length = delta_d
        diag_start = x_pre  # = i_pre
        diag_len = delta_d
    else:  # "c"
        # Diagonal starts at (i_pre, i_pre) after the horizontal segment; length = delta_d − gap
        diag_start = i_pre
        diag_len = delta_d - gap

    def _integrate(integrand: Callable[[float], float], length: float) -> float:
        if length <= _EPS:
            return 0.0
        if use_quad:
            result, _ = quad(integrand, 0.0, length)
            return float(result)
        v = np.linspace(0.0, length, 1_001)
        y = np.array([integrand(vi) for vi in v])
        return float(np.trapz(y, v))

    # Diagonal: position = (diag_start − v, diag_start − v) for v ∈ [0, diag_len]
    val = _integrate(lambda v: g(diag_start - v, diag_start - v), diag_len)
    return discount * val


# ---------------------------------------------------------------------------
# Diamond operator — full path
# ---------------------------------------------------------------------------

def diamond_operator(
    jumps: list[dict],
    g: Callable[[float, float], float],
    r: Callable[[float], float] | None = None,
    continuous_contribution: float = 0.0,
) -> float:
    """Compute the total Diamond (⋄) integral over a multi-jump path.

    The operator is defined as

        ∫ e^{−∫₀ᵗ r(s) ds} g(X_t, I_t) ⋄ dD_t

    which combines:
    * A sum of discounted jump contributions at each jump time.
    * A continuous-path part supplied externally.

    Parameters
    ----------
    jumps:
        List of jump descriptors.  Each dict must contain:

        * ``'x_pre'``  – pre-jump X value.
        * ``'i_pre'``  – pre-jump I value.
        * ``'delta_d'``– jump size ΔD.
        * ``'t'``      – jump time (used with *r* to compute discount).
        * ``'discount'``– (optional) precomputed discount factor; used when
          *r* is ``None``.  Defaults to 1.0.

    g:
        Reward-density function g(x, i).
    r:
        Discount-rate function r(t) ≥ 0.  If provided, the discount factor
        at time t is approximated as ``exp(−r(t) * t)`` (constant-rate
        approximation; replace with numerical quadrature for time-varying
        rates).  If ``None``, the ``'discount'`` key of each jump dict is
        used.
    continuous_contribution:
        Pre-computed value of the continuous-path integral
        ∫ e^{−∫r ds} g(X_t, I_t) dD_t^c.  Defaults to 0.

    Returns
    -------
    float
        Total Diamond integral value.
    """
    total = float(continuous_contribution)

    for jump in jumps:
        x_pre = float(jump["x_pre"])
        i_pre = float(jump["i_pre"])
        delta_d = float(jump["delta_d"])
        t = float(jump.get("t", 0.0))

        if r is not None:
            discount = float(np.exp(-r(t) * t))
        else:
            discount = float(jump.get("discount", 1.0))

        total += diamond_jump_contribution(x_pre, i_pre, delta_d, g, discount)

    return total


# ---------------------------------------------------------------------------
# Box operator — full path
# ---------------------------------------------------------------------------

def box_operator(
    jumps: list[dict],
    g: Callable[[float, float], float],
    r: Callable[[float], float] | None = None,
    continuous_contribution: float = 0.0,
) -> float:
    """Compute the total Box (□) integral over a multi-jump path.

    The operator is defined as

        ∫ e^{−∫₀ᵗ r(s) ds} g(X_t, I_t) □ dI_t^D

    which captures the running-infimum cost along diagonal path segments.

    Parameters
    ----------
    jumps:
        List of jump descriptors; same format as :func:`diamond_operator`.
    g:
        Reward-density function g(x, i).
    r:
        Discount-rate function r(t).  Same convention as
        :func:`diamond_operator`.
    continuous_contribution:
        Pre-computed value of the continuous-path part of the Box integral.

    Returns
    -------
    float
        Total Box integral value.
    """
    total = float(continuous_contribution)

    for jump in jumps:
        x_pre = float(jump["x_pre"])
        i_pre = float(jump["i_pre"])
        delta_d = float(jump["delta_d"])
        t = float(jump.get("t", 0.0))

        if r is not None:
            discount = float(np.exp(-r(t) * t))
        else:
            discount = float(jump.get("discount", 1.0))

        total += box_jump_contribution(x_pre, i_pre, delta_d, g, discount)

    return total


# ---------------------------------------------------------------------------
# Finite-difference helper
# ---------------------------------------------------------------------------

def compute_path_finite_difference(
    x_pre: float,
    i_pre: float,
    x_post: float,
    i_post: float,
    v: Callable[[float, float], float],
) -> float:
    """Return the finite difference v(x_post, i_post) − v(x_pre, i_pre).

    Parameters
    ----------
    x_pre, i_pre:
        Pre-jump state.
    x_post, i_post:
        Post-jump state.
    v:
        Smooth function v(x, i) defined on the state space.

    Returns
    -------
    float
        v(x_post, i_post) − v(x_pre, i_pre).
    """
    return float(v(x_post, i_post)) - float(v(x_pre, i_pre))


# ---------------------------------------------------------------------------
# Line-integral verification
# ---------------------------------------------------------------------------

def verify_finite_difference_via_line_integral(
    x_pre: float,
    i_pre: float,
    delta_d: float,
    v: Callable[[float, float], float],
    dv_dx: Callable[[float, float], float],
    dv_di: Callable[[float, float], float],
    use_quad: bool = True,
) -> dict:
    """Verify that v(x_post, i_post) − v(x_pre, i_pre) equals the line integral
    of ∇v along the horizontal-then-diagonal path traced by the jump.

    For a smooth function v, the fundamental theorem of calculus guarantees

        v(x_post, i_post) − v(x_pre, i_pre)
            = ∫_{path} (∂v/∂x dx + ∂v/∂i di),

    where the path follows the scenario geometry (horizontal then possibly
    diagonal).

    Path parameterisation
    ~~~~~~~~~~~~~~~~~~~~~
    * **Scenario (a)**: horizontal only.
      ``(x_pre − u, i_pre)``, u ∈ [0, ΔD].
      Integral = −∫₀^{ΔD} ∂v/∂x(x_pre − u, i_pre) du.

    * **Scenario (b)**: diagonal only (x_pre = i_pre).
      ``(x_pre − u, i_pre − u)``, u ∈ [0, ΔD].
      Integral = −∫₀^{ΔD} [∂v/∂x + ∂v/∂i](x_pre − u, i_pre − u) du.

    * **Scenario (c)**: horizontal leg then diagonal leg.
      Horizontal: u ∈ [0, gap] where gap = x_pre − i_pre.
      Diagonal: v ∈ [0, ΔD − gap], starting from (i_pre, i_pre).

    Parameters
    ----------
    x_pre, i_pre:
        Pre-jump state with ``x_pre ≥ i_pre ≥ 0``.
    delta_d:
        Jump size ΔD ≥ 0.
    v:
        Smooth value function v(x, i).
    dv_dx:
        Partial derivative ∂v/∂x(x, i).
    dv_di:
        Partial derivative ∂v/∂i(x, i).
    use_quad:
        If ``True``, use ``scipy.integrate.quad``; otherwise trapezoidal rule.

    Returns
    -------
    dict
        Keys: ``'finite_diff'``, ``'line_integral'``, ``'error'``.
    """
    assert x_pre >= i_pre - _EPS
    assert i_pre >= -_EPS
    assert delta_d >= 0.0

    x_post, i_post = jump_post_state(x_pre, i_pre, delta_d)
    finite_diff = compute_path_finite_difference(x_pre, i_pre, x_post, i_post, v)

    if delta_d == 0.0:
        return {"finite_diff": finite_diff, "line_integral": 0.0, "error": abs(finite_diff)}

    scenario = classify_jump_scenario(x_pre, i_pre, delta_d)
    gap = max(x_pre - i_pre, 0.0)

    def _integrate(integrand: Callable[[float], float], a: float, b: float) -> float:
        if b <= a + _EPS:
            return 0.0
        if use_quad:
            result, _ = quad(integrand, a, b)
            return float(result)
        u = np.linspace(a, b, 1_001)
        y = np.array([integrand(ui) for ui in u])
        return float(np.trapz(y, u))

    if scenario == "a":
        # Horizontal only: dx = −du, di = 0
        line_integral = _integrate(
            lambda u: -dv_dx(x_pre - u, i_pre),
            0.0, delta_d,
        )

    elif scenario == "b":
        # Diagonal only: dx = di = −du
        line_integral = _integrate(
            lambda u: -(dv_dx(x_pre - u, i_pre - u) + dv_di(x_pre - u, i_pre - u)),
            0.0, delta_d,
        )

    else:  # "c" — hockey-stick
        # Horizontal leg: length = gap
        horiz = _integrate(
            lambda u: -dv_dx(x_pre - u, i_pre),
            0.0, gap,
        )
        # Diagonal leg: length = delta_d − gap, starting from (i_pre, i_pre)
        diag_len = delta_d - gap
        diag = _integrate(
            lambda v_: -(dv_dx(i_pre - v_, i_pre - v_) + dv_di(i_pre - v_, i_pre - v_)),
            0.0, diag_len,
        )
        line_integral = horiz + diag

    error = abs(finite_diff - line_integral)
    return {
        "finite_diff": finite_diff,
        "line_integral": line_integral,
        "error": error,
    }
