"""Pytest tests for src.operators.supremum_transform.

Covers:
* inf_to_sup_state: (x, i) → (−x, −i).
* Round-trip: sup_to_inf(inf_to_sup(x, i)) == (x, i).
* Equivalence of Diamond contributions in inf and sup formulations for
  scenarios (a), (b), (c) and multiple g functions.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.operators.supremum_transform import (
    inf_to_sup_state,
    sup_to_inf_state,
    verify_inf_sup_equivalence,
)

TOL = 1e-8


# ---------------------------------------------------------------------------
# 1  inf_to_sup_state
# ---------------------------------------------------------------------------

def test_inf_to_sup_state():
    """(x, i) → (−x, −i)."""
    y, s = inf_to_sup_state(3.0, 1.0)
    assert abs(y - (-3.0)) < TOL
    assert abs(s - (-1.0)) < TOL


# ---------------------------------------------------------------------------
# 2  Round-trip
# ---------------------------------------------------------------------------

def test_round_trip():
    """sup_to_inf(inf_to_sup(x, i)) == (x, i)."""
    for x, i in [(3.0, 1.0), (2.0, 2.0), (1.5, 0.5), (0.0, 0.0)]:
        y, s = inf_to_sup_state(x, i)
        x2, i2 = sup_to_inf_state(y, s)
        assert abs(x2 - x) < TOL and abs(i2 - i) < TOL


# ---------------------------------------------------------------------------
# 3  Equivalence: scenario (a)
# ---------------------------------------------------------------------------

def test_equivalence_scenario_a():
    """Diamond contributions agree for scenario (a): x=3, i=1, ΔD=1."""
    g = lambda x, i: x + i
    res = verify_inf_sup_equivalence(3.0, 1.0, 1.0, g, atol=1e-10)
    assert res["passed"], f"Scenario (a) failed: error={res['error']:.2e}"
    assert res["error"] < TOL


# ---------------------------------------------------------------------------
# 4  Equivalence: scenario (b)
# ---------------------------------------------------------------------------

def test_equivalence_scenario_b():
    """Diamond contributions agree for scenario (b): x=2, i=2, ΔD=1.5."""
    g = lambda x, i: x * i + 1.0
    res = verify_inf_sup_equivalence(2.0, 2.0, 1.5, g, atol=1e-10)
    assert res["passed"], f"Scenario (b) failed: error={res['error']:.2e}"
    assert res["error"] < TOL


# ---------------------------------------------------------------------------
# 5  Equivalence: scenario (c)
# ---------------------------------------------------------------------------

def test_equivalence_scenario_c():
    """Diamond contributions agree for scenario (c): x=3, i=1, ΔD=3."""
    g = lambda x, i: 1.0 + x - i
    res = verify_inf_sup_equivalence(3.0, 1.0, 3.0, g, atol=1e-10)
    assert res["passed"], f"Scenario (c) failed: error={res['error']:.2e}"
    assert res["error"] < TOL


# ---------------------------------------------------------------------------
# 6  Equivalence for multiple g functions
# ---------------------------------------------------------------------------

def test_equivalence_multiple_g():
    """g = 1, x, i, x+i, x*i all give equal inf and sup contributions."""
    g_funcs = [
        ("g=1",   lambda x, i: 1.0),
        ("g=x",   lambda x, i: x),
        ("g=i",   lambda x, i: i),
        ("g=x+i", lambda x, i: x + i),
        ("g=x*i", lambda x, i: x * i),
    ]
    # Use scenario (c) as the most general case
    x_pre, i_pre, delta_d = 3.0, 1.0, 3.0
    for gname, g_inf in g_funcs:
        res = verify_inf_sup_equivalence(x_pre, i_pre, delta_d, g_inf, atol=1e-10)
        assert res["passed"], (
            f"{gname} failed: inf={res['inf_value']:.8f}, "
            f"sup={res['sup_value']:.8f}, error={res['error']:.2e}"
        )
        assert res["error"] < TOL, f"{gname}: error={res['error']:.2e} > {TOL}"
