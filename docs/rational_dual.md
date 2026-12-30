# Opt-in Exact-Rational Dual Bounds & Farkas Certification (`extremum.rational_dual`, v0.1.4)

`extremum.rational_dual` provides checked `i128` exact-rational LP dual bound
certification and Farkas infeasibility certification directly against linear
`extremum.Model` instances. It builds on `extremum.rational_basis` with zero
external dependencies, zero C ABI, and zero floating-point tolerances in any
proof check.

Its MILP integration is **opt-in** (`milp.Options.exact_dual_bound = false` by
default), preserving default v0.1.3 behavior bit-for-bit when disabled.

## Mathematical Contract

A linear `Model` defines the feasible set `P` of vectors `x in R^n` satisfying:

- Variable bounds: `l_j <= x_j <= u_j` (`l_j in R union {-inf}`, `u_j in R union {+inf}`)
- Row bounds: `L_r <= (A x)_r <= U_r` (`L_r in R union {-inf}`, `U_r in R union {+inf}`)
- Normalized minimization objective: `min c^T x + objective_offset`
- Source sense `objective_sense`:
  - `.minimize`: source objective is `+(c^T x + objective_offset)`
  - `.maximize`: source objective is `-(c^T x + objective_offset)`

Models containing quadratic entries (`quadratic.items.len != 0`), second-order
cones (`cones.items.len != 0`), non-finite coefficients/costs/offsets, or
invalid bounds (`NaN`, `lower == +inf`, `upper == -inf`) fail closed with
`error.NotLinear`, `error.NonFinite`, `error.InvalidBounds`, or
`error.InvalidTerm`.

### 1. Exact LP Dual Bound (`DualBound`)

Given source-coordinate exact rational constraint multipliers `y in Q^m`:

1. **Dual sign validity**:
   - `y_r > 0` requires finite `L_r` (charges `y_r * L_r`);
   - `y_r < 0` requires finite `U_r` (charges `y_r * U_r`).
   - Violation fails closed (`error.InvalidDualSign`).
2. **Exact rational reduced costs**:
   - `rc_j = c_j - sum_r y_r * A_{r, j}` computed in checked `i128` rationals.
3. **Reduced-cost endpoint validity**:
   - `rc_j > 0` requires finite `l_j` (charges `rc_j * l_j`);
   - `rc_j < 0` requires finite `u_j` (charges `rc_j * u_j`);
   - `rc_j == 0` requires no finite bound (supports free and one-sided variables).
   - Violation fails closed (`error.UnboundedReducedCost`).
4. **Exact dual bound and outward binary64 rounding**:
   ```
   exact_bound = y^T b_eff + sum_j (l_j * max(rc_j, 0) + u_j * min(rc_j, 0)) + objective_offset
   ```
   - Normalized minimization lower bound: `lower_bound = exact_bound.bounds().lower <= exact_bound`.
   - Source sense bound:
     - `.minimize`: `source_exact_bound = exact_bound`, `source_bound = exact_bound.bounds().lower` (outward lower bound).
     - `.maximize`: `source_exact_bound = -exact_bound`, `source_bound = (-exact_bound).bounds().upper` (outward upper bound).

When certifying from a basis (`certifyBasis`, `certifyLp`), the module constructs
the exact sparse CSR canonical matrix directly from the snapshotted source
`Model` and solves only the reduced `r x (r + 1)` structural transpose system
`B_S^T y_S = c_{B_S}` (`r <= options.max_structural`, default `128`) without
allocating an `m x m` basis matrix. Because exact rational duals satisfy
`rc_j == 0` identically for basic structural columns, non-dyadic optimal duals
(such as `1/3`, `1/5`, `1/7`, `1/9`) no longer suffer floating-point residual
sign flips on variables with infinite bounds.

### 2. Exact Rational Farkas Infeasibility Certificate (`FarkasCertificate`)

Three complete, allocation-free-replayable certificate kinds (`FarkasKind`)
cover every infeasible linear `Model` over `Q`:

- `.variable_bound`: finite `l_j > u_j`, exact contradiction `u_j - l_j < 0`.
- `.constraint_bound`: finite `L_r > U_r`, exact contradiction `U_r - L_r < 0`.
- `.linear`: exact `y in Q^m` with `y_r > 0 => U_r` finite, `y_r < 0 => L_r`
  finite, `a = y^T A` with `a_j > 0 => l_j` finite and `a_j < 0 => u_j` finite,
  and strict contradiction
  ```
  sum_{y_r > 0} y_r U_r + sum_{y_r < 0} y_r L_r
  - sum_{a_j > 0} a_j l_j - sum_{a_j < 0} a_j u_j < 0
  ```
  This includes pure equality contradictions `y^T A = 0, y^T b < 0` on free
  variables as well as bound-weighted contradictions on bounded models.

`certifyFarkasFromBasisRow` recovers an exact row `lambda = e_target^T B^-1`
(delegating structural targets `< n_can` to `rational_basis.recover` and
solving the reduced `r x (r + 1)` system for slack targets `>= n_can` with
`rational_basis.project` verification), maps `lambda` to source multipliers, and
verifies directly against the live `Model`.

## Public API

- `certifyDual(allocator, model, y, options, stats) !DualBound`
- `certifyDualF64(allocator, model, y_f64, options, stats) !DualBound`
- `certifyBasis(allocator, model, basis, options, stats) !DualBound`
- `certifyLp(allocator, model, lp, options, stats) !DualBound`
- `certifyFarkas(allocator, model, y, options, stats) !FarkasCertificate`
- `certifyFarkasF64(allocator, model, y_f64, options, stats) !FarkasCertificate`
- `certifyBoundInfeasibility(allocator, model, options, stats) !FarkasCertificate`
- `certifyFarkasFromBasisRow(allocator, model, basis, target_column, options, stats) !FarkasCertificate`
- `certifyInfeasibleLp(allocator, model, lp, options, stats) !FarkasCertificate`
- `DualBound.verify(live_model) !bool` / `DualBound.matches(live_model) bool`
- `FarkasCertificate.verify(live_model) !bool` / `FarkasCertificate.matches(live_model) bool`

## Snapshot, Callback, and Ownership Contract

- Every certification call clones an owned `source` snapshot of `m` **before**
  invoking any `Clock.now` callback, computes and verifies exclusively against
  that owned snapshot, and checks `result.matches(m)` **after** the final
  `Clock.now` observation. Any value-level mutation of `m` fails closed with
  `error.SourceMutated`.
- `DualBound.verify` and `FarkasCertificate.verify` are allocation-free and
  independently replay all linear-model checks, signs, reduced costs / combined
  columns, bounds, senses, and tight outward `f64` enclosures against the live
  `Model`.
- Returned `DualBound` and `FarkasCertificate` objects own all internal buffers
  and must be `deinit`ed.

## MILP Integration (`milp.Options.exact_dual_bound`)

When `exact_dual_bound = true`:

- Root and child node relaxations combine the floating box/Lagrangian lower
  bound with `rational_dual.certifyLp` (`@max(float_bound, exact.lower_bound)`),
  recovering exact tight outward lower bounds whenever non-dyadic duals on
  unbounded variables or large-bound floating residuals cause floating-point
  `relaxationBound` to return `-inf` or `error.UncertifiedRelaxationBound`.
- Infeasible node relaxations invoke `rational_dual.certifyInfeasibleLp` to
  record exact Farkas certification counts in `Solution.exact_dual_stats`.
- At an integral node (`chosen == null`) where every integer variable in
  `node.m` is already fixed to `rounded` (so the fixed-integer subproblem equals
  `node.m`), a failed floating repair that is proven infeasible via exact
  Farkas against `node.m`, or whose exact rational dual bound closes the gap to
  an already verified incumbent, closes the node cleanly without ever weakening
  zero-tolerance source feasibility or outward rounding.

## Known Limitations

- Checked `i128` arithmetic has no arbitrary-precision fallback and fails closed
  with `error.Overflow` or `error.UnrepresentableDyadic` on extreme exponents or
  large determinant growth (`max_structural` defaults to `128`).
- `exact_dual_bound = true` cannot manufacture an exact binary64 feasible
  incumbent when the **unique** optimal MILP solution itself has non-dyadic
  continuous coordinates on a tight equality constraint (e.g. `3z = 1`); those
  cases continue to fail closed with `error.IntegralRelaxationNumericalFailure`.
- These are per-node LP dual / Farkas certificates, not a complete replayable
  global branch-and-cut proof log.
