# Checked Exact-Rational Reduced-Cost Variable Fixing & 1-Row MIR / c-MIR Cuts (`extremum.exact_rc_fix`, `extremum.exact_mir`, v0.1.7)

Extremum v0.1.7 adds two provably sound, opt-in exact-rational (`i128` / `i256`)
MILP engines built on `extremum.rational_basis` and `extremum.rational_dual`:

1. **`extremum.exact_rc_fix` (`src/exact_rc_fix.zig`)**: checked exact-rational
   reduced-cost variable fixing (`milp.Options.exact_rc_fix: bool = false`).
2. **`extremum.exact_mir` (`src/exact_mir.zig`)**: checked exact-rational 1-row
   Mixed-Integer Rounding (MIR / c-MIR) cut separation
   (`milp.Options.exact_mir: bool = false`).

Both modules default to `false` in `milp.Options`, preserving 100% bit-for-bit
default-mode parity with published v0.1.6 (`f4fddaeeaca8bb3a86e9a20ef7ab66424f88cf8f`).

---

## 1. Checked Exact-Rational Reduced-Cost Variable Fixing (`extremum.exact_rc_fix`)

### Mathematical Contract & Equal-Optimum Tie Preservation

In Extremum's normalized minimization convention (`min c^T x + objective_offset`,
used internally for both `.minimize` and `.maximize` models), let:

- `dual: rational_dual.DualBound` be a verified LP dual certificate on linear
  model `m` (`y^T A + rc = c`), proving that every feasible `x` of `m` satisfies:
  `c^T x + objective_offset >= z_D + sum_{j: rc_j > 0} rc_j (x_j - l_j) + sum_{j: rc_j < 0} (-rc_j) (u_j - x_j)`
  where `z_D = dual.exact_bound` (`Rational`), `rc_j = dual.rc[j]` (`Rational`),
  and `DualBound.verify` guarantees `l_j` is finite whenever `rc_j > 0` and `u_j`
  is finite whenever `rc_j < 0`.
- `x_incumbent` be a zero-tolerance verified integer-feasible point on
  `incumbent_source` (where `m` is an equal-objective restriction of
  `incumbent_source`, i.e., `Feasible(m) subseteq Feasible(incumbent_source)`),
  with exact rational normalized objective `z_U = c^T x_incumbent + objective_offset`.

Then:

1. **Strict subtree cutoff (`Status.cutoff`)**:
   - If `z_D > z_U` strictly (`rationalLess(z_U, z_D)` in `i256`), every feasible
     point in `m` has objective strictly worse than `z_U` (`cutoff_variable == null`).
   - Otherwise `gap = z_U - z_D >= 0`.
2. **Inward integer/binary bound tightening (`Status.tightened`)**:
   For each integer or binary variable `x_j` (`kind != .continuous`) with effective
   integer domain `[dom.lo, dom.hi]` (`ceilInt(l_j)` / `floorInt(u_j)`, intersected
   with `[0, 1]` for `.binary`):
   - If `rc_j > 0` and `l_j` is finite:
     `u_cand = floorInt(l_j + (z_U - z_D) / rc_j)`.
     Every integer `k >= u_cand + 1` satisfies the **strict** excess inequality
     `z_D + rc_j * (k - l_j) > z_U`!
     - If `dom.has_lo` and `u_cand < dom.lo`: certifies `Status.cutoff`
       (`cutoff_variable = j`).
     - Else if `!dom.has_hi` (including half-infinite `[l_j, +inf)`) or
       `u_cand < dom.hi`: tightens `tightened_upper[j] = u_cand` (when exact in
       binary64 via `toF64Exact`).
   - Symmetrically, if `rc_j < 0` and `u_j` is finite:
     `l_cand = ceilInt(u_j - (z_U - z_D) / (-rc_j))`.
     Every integer `k <= l_cand - 1` satisfies the **strict** excess inequality
     `z_D + (-rc_j) * (u_j - k) > z_U`!
     - If `dom.has_hi` and `l_cand > dom.hi`: certifies `Status.cutoff`
       (`cutoff_variable = j`).
     - Else if `!dom.has_lo` (including half-infinite `(-inf, u_j]`) or
       `l_cand > dom.lo`: tightens `tightened_lower[j] = l_cand` (when exact in
       binary64).
3. **Equal-optimum tie invariant**:
   When `z_D + |rc_j| * step == z_U` (an exact objective tie with a known
   incumbent), `floorInt` / `ceilInt` retains that boundary integer (`u_cand` or
   `l_cand`), and `RcFixProof.verify` enforces strict `>` at the first excluded
   integer (`q_hi + 1` or `q_lo - 1`). Consequently, alternate global optimal
   solutions are **never** excluded when `z_D <= z_U`.
4. **MILP `best_bound` invariant (`rc_cutoff_cap`)**:
   When a subtree node in `milp.solve` is tightened or pruned via `.cutoff` using
   incumbent `z_U`, that node's pruned branch only proves `obj > z_U` (not `+inf`),
   so `Node.rc_cutoff_cap` caps that subtree's contribution to `best_bound` by an
   exact downward-rounded `incumbent_lower_bound <= z_U` (`z_U.bounds().lower`),
   preserving rigorous `best_bound <= z*` even on early `Status.node_limit` exits.

### Public API (`extremum.exact_rc_fix`)

- `Options`:
  - `dual_options: rational_dual.Options = .{}`
  - `clock: ?Clock = null`
  - `max_time_ns: ?u64 = null`
- `Status = enum { unchanged, tightened, cutoff }`
- `Stats`: `attempted`, `certified`, `tightened_calls`, `cutoff_calls`,
  `tightened_bounds`, `fixed_variables`, `skipped_domain`, `skipped_float`,
  `stopped_budget`, `rejected_source`, `rejected_incumbent`, `max_num_bits`,
  `max_den_bits`, `derive_ns`, `verify_ns`.
- `RcFixProof`: owns `source`, `incumbent_source`, `dual`, `x_incumbent`,
  `tightened_lower`, `tightened_upper`; exposes `deinit()`, `matches(m)`, and
  independent `verify(m) !bool`.
- Functions:
  - `derive(g, m, dual, x_incumbent, options, stats) !RcFixProof`
  - `deriveSubtree(g, m, incumbent_model, dual, x_incumbent, options, stats) !RcFixProof`
  - `deriveFromLp(g, m, lp, x_incumbent, options, stats, dual_stats) !RcFixProof`
  - `deriveSubtreeFromLp(g, m, incumbent_model, lp, x_incumbent, options, stats, dual_stats) !RcFixProof`
  - `tightenInPlace(m, dual, x_incumbent, options, stats) !Status` (for subtree nodes, derive via `deriveSubtree` / `deriveSubtreeFromLp` and commit verified bounds)
- `milp.Options`:
  - `exact_rc_fix: bool = false`
  - `exact_rc_fix_max_depth: usize = 4`
  - `exact_rc_fix_options: exact_rc_fix.Options = .{}`

---

## 2. Checked Exact-Rational 1-Row MIR / c-MIR Cuts (`extremum.exact_mir`)

### Mathematical Contract

Given a linear `Model`, row index `source_row`, and orientation `sign`
(`.upper` for `sum a_j x_j <= U`, or `.lower` for `-sum a_j x_j <= -L`):

1. **Non-negative bound shifting (`BoundShift`)**:
   - Every variable with `a_j != 0` must have at least one finite effective
     rational bound (`eff_lo_j` via `ceilInt` for integer/binary or exact `fromF64`
     for continuous; `eff_hi_j` via `floorInt` for integer/binary or exact `fromF64`
     for continuous; intersected with `[0, 1]` for `.binary`). If a nonzero-coeff
     variable is free `(-inf, +inf)`, derivation fails closed with
     `error.UnboundedVariable`. Rows with no active integer/binary variable fail
     closed with `error.NoIntegerVariables`.
   - Each active variable shifts either to its lower bound (`y_j = x_j - eff_lo_j >= 0`,
     `d_j = a_j`, `b_tilde -= a_j * eff_lo_j`) or its upper bound
     (`y_j = eff_hi_j - x_j >= 0`, `d_j = -a_j`, `b_tilde -= a_j * eff_hi_j`).
     `deriveRow` evaluates both Marchand-Wolsey closest-bound shifting
     (`x_lp[j] - lo <= hi - x_lp[j]`) and standard lower-preferred shifting.
2. **Positive rational c-MIR divisor scaling (`divisor = delta > 0`)**:
   - Evaluates `delta = 1` and (when `Options.cmir = true`) up to
     `Options.max_divisors` (`8`) distinct positive `|a_k|` of active integer/binary
     variables (prioritizing fractional LP variables first, then descending `|a_k|`,
     ties by lowest variable index).
   - Computes `beta = b_tilde / delta`, `mir_rhs = floorInt(beta)`, and
     `f_0 = beta - mir_rhs`. Requires `0 < f_0 < 1` (`f_0 == 0` skips cleanly via
     `error.IntegerRhs`).
3. **Exact Marchand-Wolsey MIR inequality**:
   For `alpha_j = d_j / delta`:
   - Integer/binary `j`: `a_fl = floorInt(alpha_j)`, `f_j = alpha_j - a_fl`,
     `mir_coeffs[j] = a_fl` if `f_j <= f_0`, else `a_fl + (f_j - f_0) / (1 - f_0)`.
   - Continuous `j`: `mir_coeffs[j] = 0` if `alpha_j >= 0`, else
     `alpha_j / (1 - f_0)`.
   - Valid inequality on `y >= 0`: `sum_j mir_coeffs[j] y_j <= mir_rhs`.
4. **Un-shifting, primitive integer clearing & exact binary64 check**:
   - Un-shifts `y_j` back to `x_j` in exact `Rational`:
     `sum_j source_coeffs[j] x_j <= source_rhs`.
   - Clears denominators via exact `LCM` and divides by `GCD` of all
     `(|int_rhs|, |int_coeffs[0]|, ...)` so `scale > 0` maps `(source_coeffs, source_rhs)`
     to primitive `i128` integers `(int_coeffs, int_rhs)` with `gcd == 1`.
   - Every nonzero `int_coeffs[j]` and `int_rhs` must convert losslessly to `f64`
     via `toF64Exact` and round-trip via `fromF64` (zero tiny-coefficient dropping!).
     When `max_coeff_mag` is set (default `max_separate_coeff = 1 << 16` inside
     `separate` to preserve floating-point LP conditioning), candidates exceeding
     the magnitude cap skip the **entire** candidate cut cleanly without ever
     dropping terms.
   - When all source lower bounds are finite, canonical shift `rhs - sum g_j l_j`
     is verified exact in `certificate.Sum`, and strict violation at `x_lp` is
     verified via `certificate.Sum`.
5. **Independent Proof Verification (`MirProof.verify`)**:
   - Re-checks `matches(m)`, `validateLinearModel(m)`, bound shifts, divisor `> 0`,
     `0 < f_0 < 1`, exact `mir_coeffs` and `mir_rhs`, un-shifted `source_coeffs`
     and `source_rhs`, positive `scale`, primitive `gcd == 1` of `(int_coeffs, int_rhs)`,
     lossless `f64` round-trip of `terms` and `rhs` with zero dropped terms, and
     canonical shift exactness.

### Public API (`extremum.exact_mir`)

- `Options`:
  - `cmir: bool = true`
  - `max_divisors: usize = 8`
  - `max_cuts_per_round: usize = 8`
  - `max_total_cuts: usize = 64`
  - `max_coeff_mag: ?u128 = null`
  - `max_separate_coeff: u128 = 1 << 16`
  - `clock: ?Clock = null`
  - `max_time_ns: ?u64 = null`
- `RowSign = enum { upper, lower }`
- `BoundShift = enum { none, lower, upper }`
- `MirProof`: owns `source`, `shifts`, `mir_coeffs`, `source_coeffs`, `int_coeffs`,
  `terms`; exposes `deinit()`, `matches(m)`, and `verify(m) !bool`.
- Functions:
  - `deriveWithDivisor(g, m, row_idx, sign, shifts_in, divisor, x_lp, options, stats) !MirProof`
  - `deriveRow(g, m, row_idx, sign, x_lp, options, stats) !MirProof`
  - `separate(m, lp, limit, options, stats) !usize`
- `milp.Options`:
  - `exact_mir: bool = false`
  - `exact_mir_max_rounds: usize = 2`
  - `exact_mir_node_max_depth: usize = 0`
  - `exact_mir_node_max_rounds: usize = 1`
  - `exact_mir_options: exact_mir.Options = .{}`

---

## 3. Callback Immutability, OOM Atomicity & Known Limitations

- **Snapshot & `Clock.now` immutability**: Both `exact_rc_fix` and `exact_mir`
  clone input `Model`(s) and vectors **before** any `Clock.now` callback and check
  `sameModel` / bit-identical vector equality **after** the final callback, failing
  closed with `error.SourceMutated` (or zero-cut atomic rejection in
  `exact_mir.separate`) with zero partial mutation on `tightenInPlace` / `separate`.
- **OOM atomicity**: `tightenInPlace` computes and verifies the full `RcFixProof`
  before updating variable bounds without allocating; `exact_mir.separate`
  pre-reserves `m.constraints` capacity before the final source-match check and
  commits via `appendSliceAssumeCapacity`.
- **Known limitations**:
  - `exact_mir` operates on single model rows (`1-row` MIR / c-MIR); multi-row
    Marchand-Wolsey constraint aggregation heuristics are not implemented in v0.1.7.
  - Rows containing active free `(-inf, +inf)` variables or overflowing `i128`
    intermediate arithmetic skip cleanly rather than emitting approximate cuts.
  - `exact_rc_fix` requires both a certified exact `DualBound` and a verified
    feasible MILP incumbent (`incumbent < inf`); before an incumbent is found,
    no reduced-cost fixing occurs.
