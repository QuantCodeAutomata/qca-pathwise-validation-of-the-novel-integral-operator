# Project: Singular Control with Running Infimum

## Repository Overview
Numerical implementation of optimal dividend/singular control models where the state is
`(X, I)` with `I = running infimum of X`.  State space: `M = {(x, i) : x ≥ i ≥ 0}`.

## Key Source Files

### `src/operators/singular_control_integrals.py`
Core Diamond (⋄) and Box (□) integral operators.

**Jump scenarios** (classified by `classify_jump_scenario`):
- **(a)** `x > i` and `ΔD ≤ x − i`: pure horizontal, I unchanged.
- **(b)** `x = i` (on diagonal): pure diagonal, both X and I decrease.
- **(c)** `x > i` and `ΔD > x − i`: hockey-stick (horizontal then diagonal).

**Diamond contribution** = `discount × (horizontal_integral + diagonal_integral)`.
**Box contribution** = `discount × diagonal_integral` only (scenarios b and c).

Uses `scipy.integrate.quad` for numerical integration (`use_quad=True` default).
Cross-check available via trapezoidal rule (`use_quad=False`).

### `src/operators/supremum_transform.py`
Sign flip `Y = −X`, `S = −I` mapping infimum ↔ supremum formulations.
Supremum state space: `{(y, s) : y ≤ s ≤ 0}`.

### `src/models/de_finetti_q0.py`
Classical De Finetti dividend model, `q = 0`.

**Characteristic roots** of `(1/2)σ²θ² + μθ − ρ = 0`:
- `α = (−μ − √(μ²+2ρσ²))/σ²`  (negative)
- `β = (−μ + √(μ²+2ρσ²))/σ²`  (positive)

**Barrier formula** (corrected sign convention):
```
b∘ = log(β²/α²) / (α − β)   # NOT (β−α)!
   = 2·log(|α|/β) / (β − α)  # equivalent, numerically stable
```
For `μ > 0`: `|α| > β`, so `b∘ > 0`.
For `μ ≤ 0`: `b∘ ≤ 0` → immediate payout optimal, `V₀(x) = x`.

### `src/models/dividends_mu_nonpos_qpos.py`
Optimal immediate-payout model for `μ ≤ 0`, `q > 0`.

Value function (numerically stable via `np.expm1`):
```
V(x, i) = e^{−qi}·(x−i) + (1 − e^{−qi})/q
```
Pathwise decomposition verifies this equals the Diamond integral over the
initial full-payout jump `ΔD = x` at pre-state `(x, i)`.

### `src/models/dividend_qpos.py`
Candidate value function for `μ > 0`, `q > 0`.  Three regions:
- **C**: `v = e^{−qi}/(α−β) · [(α/β)·e^{β(x−b)} − (β/α)·e^{α(x−b)}]`
- **D1**: `v = e^{−qi}·(x − b(i) + μ/ρ)`
- **D2**: `v = e^{−qi}·(x − i − 1/q) + (1/q + μ/ρ)·e^{−q·i*}`

Free-boundary conditions verified numerically: smooth fit, continuity, PDE
residual, and diagonal Neumann BC `v_i(i, i) = 0`.

## Mathematical Notes
- Vieta's formulas: `α+β = −2μ/σ²`, `αβ = −2ρ/σ²`.
- From Vieta: `(α+β)/(αβ) = μ/ρ` (used in value-function checks).
- The diagonal BC `v_i(i,i) = 0` is the ODE that implicitly determines `b(i)`.
  For constant `b` it only holds when `q ≈ 0`.

## Experiment Files (`exp/`)

All six experiments carry this header block for portable imports:
```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
```
This makes `src` importable whether the script is executed from `exp/` or from
the project root.

### MC parameters in `exp_4_main_replication.py`
```python
MC_N_PATHS = 1_000   # reduced from 3_000 for practical runtime
MC_DT      = 0.01    # reduced from 0.005
MC_T_MAX   = 30.0    # reduced from 50.0
```
Increase these for publication-quality estimates; decrease for fast CI.

### exp_5 JSON serialisation fix
The `stability` dict stores plain Python scalars (`bool`, `float`).
NumPy scalar types (`np.bool_`, `np.float64`) must be cast explicitly before
`json.dump`.

## Testing
Run the full suite (61 tests, ~2 s):
```bash
cd /workspace/project
python -m pytest tests/ -v
```

Run a quick import smoke test:
```bash
cd /workspace/project
python -c "
import sys; sys.path.insert(0,'.')
from src.operators.singular_control_integrals import *
from src.operators.supremum_transform import *
from src.models.de_finetti_q0 import *
from src.models.dividends_mu_nonpos_qpos import *
from src.models.dividend_qpos import *
print('All imports OK')
"
```

## Test Files (`tests/`)
| File | Tests | Coverage |
|---|---|---|
| `test_operators.py` | 20 | Diamond/Box operators, scenarios a/b/c |
| `test_de_finetti_q0.py` | 10 | Char. roots, barrier, MC vs analytical |
| `test_dividends_mu_nonpos_qpos.py` | 10 | μ≤0 q>0 value function |
| `test_free_boundary.py` | 10 | ODE, smooth fit, PDE residual |
| `test_small_q_limit.py` | 5 | Convergence as q→0 |
| `test_supremum_transform.py` | 6 | Inf/sup equivalence |

## Dependencies
- `numpy`, `scipy` (for `scipy.integrate.quad`, `scipy.integrate.solve_ivp`,
  `scipy.interpolate`).
- `matplotlib` (experiments and `src/analysis/plotting.py` only).
- Python ≥ 3.10 (uses `X | Y` union types in annotations).
