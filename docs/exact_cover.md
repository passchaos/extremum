# Checked Exact-Rational 0–1 Knapsack Cover Cuts & Sequential Lifting (`extremum.exact_cover`, v0.1.6)

`extremum.exact_cover` provides provably sound, checked exact-rational (`i128` /
`i256`) 0–1 knapsack cover cut separation, exact sequential cover lifting, and
independent certificate replay (`CoverProof.verify`) directly over linear
`extremum.Model` instances, wired opt-in via `milp.Options.exact_cover = false`.

Floating-point rounded cover cuts were retired in v0.1.1 after independent audit
found a scale-absorption soundness bug (`1e16 + 3 == 1e16 + 2` in IEEE 754
binary64). `extremum.exact_cover` performs every row transformation, cover excess
check, sequential lifting optimization, and binary64 storage check in exact
checked arithmetic with zero floating-point tolerances.

## Mathematical Contract

Given a linear `Model`, row index `source_row`, and orientation `sign`
(`.upper` for `sum a_j x_j <= U`, or `.lower` for `-sum a_j x_j <= -L`):

1. **Exact dyadic row extraction (`extractKnapsackRow`)**:
   - Finite row bound and nonzero coefficients convert losslessly via
     `Rational.fromF64` (checked `i128`).
   - Non-linear models (`quadratic.items.len != 0` or `cones.items.len != 0`),
     `NaN`, or invalid infinite bounds fail closed.
   - Active binary variables (`kind == .binary`, `lower <= 0`, `upper >= 1`):
     - If `a_j > 0`: `y_i = x_j`, weight `w_i = a_j > 0` (`complemented[i] = false`).
     - If `a_j < 0`: `y_i = 1 - x_j`, weight `w_i = -a_j > 0` (`complemented[i] = true`),
       adding `-a_j > 0` to `capacity`.
   - Non-active variables (continuous, general integer, or fixed binary):
     - Safely relaxed using exact finite domain endpoints (`@ceil(lower)` /
       `@floor(upper)` for integer/binary, intersected with `[0, 1]` for binary):
       subtracts `a_j * eff_lo` when `a_j > 0` or `a_j * eff_hi` when `a_j < 0`
       from `capacity`.
     - If the required bound is `±inf` or `i128` overflows, extraction fails
       closed (`error.UnboundedNonBinary` / `error.Overflow`) and skips cleanly.
   - Resulting exact 0–1 knapsack: `sum_{i=0}^{k-1} w_i y_i <= capacity` with
     `w_i > 0` and `capacity >= 0` (if `capacity < 0`, skips cleanly).

2. **Violated minimal cover separation**:
   - Items are ordered deterministically at `x_lp` by descending transformed LP
     value `y_i*` (ties by descending exact weight `w_i`, then ascending index `i`).
   - Greedy accumulation finds a cover `sum_{i in C} w_i > capacity` (checked via
     exact `i256` cross-multiplication `rationalLess(capacity, cover_sum)`), then
     minimalizes `C` so that for **every** `r in C`,
     `sum_{i in C \ {r}} w_i <= capacity`.

3. **Exact sequential cover lifting (`Options.lift = true`, `max_lift_items = 20`)**:
   - Base minimal cover inequality: `sum_{i in C} y_i <= |C| - 1`.
   - Non-cover variables `u notin C` (up to `min(max_lift_items, 24)`) are lifted
     sequentially in descending `y_u*` order:
     - If `w_u > capacity`: `y_u = 1` is impossible in any feasible 0–1 knapsack
       vector, so `alpha_u = |C| - 1`.
     - Otherwise `rem_cap = capacity - w_u >= 0`, and `exactMaxKnapsackValue`
       solves the exact 0–1 knapsack subproblem
       `z_u* = max { sum_{i in S} alpha_i : S subseteq C union L_{<u}, sum_{i in S} w_i <= rem_cap }`
       by branching over already-lifted items with `alpha > 0` and completing
       optimally on `C` (where all `alpha_i = 1`) via ascending exact weight order.
     - Sets `alpha_u = |C| - 1 - z_u* >= 0`.

4. **Source-coordinate un-complementation & exact binary64 barrier**:
   - Substituting `y_i = x_{vj}` (`!complemented[i]`) or `y_i = 1 - x_{vj}`
     (`complemented[i]`) yields exact integer inequality
     `sum_j source_coeffs[j] x_j <= exact_rhs` (`i128`).
   - Every nonzero `source_coeffs[j]` and `exact_rhs` must convert losslessly to
     `f64` via `Rational.toF64Exact` AND round-trip via `Rational.fromF64` (zero
     tiny-coefficient dropping!). When all source lower bounds are finite, the
     canonical shift `rhs - sum g_j l_j` must also be exact in `certificate.Sum`.
   - Strict violation at `x_lp` is checked via `certificate.Sum` (`sum g_j x_lp[j] - rhs > 0`).

5. **Independent Proof Verification (`CoverProof.verify`)**:
   - Re-checks `matches(m)` and `validateLinearModel(m)`, reconstructs the exact
     `Rational` knapsack from `source_row` and `sign`, verifies strict cover
     excess and minimality in `i256`, replays every sequential lifting step
     `alpha_u + max_{w(S) <= capacity - w_u} alpha(S) <= |C| - 1` independently,
     and checks exact integer un-complementation and lossless `f64` storage.

## Public API & Atomic Batch Contract

- `deriveRow(allocator, model, row_idx, sign, x_lp, options, stats) !CoverProof`
- `separate(model, lp_solution, limit, options, stats) !usize`
- `CoverProof.verify(live_model) !bool` / `CoverProof.matches(live_model) bool`

Callback & OOM guarantees:
- `deriveRow` and `separate` clone `Model` **before** any `Clock.now` callback
  and verify `sameModel` **after** the final callback (`error.SourceMutated` in
  `deriveRow`; zero-cut atomic rejection in `separate`).
- `separate` stages verified owned cut rows, reserves `m.constraints` capacity
  prior to the final `Clock.now` + `sameModel` check, and commits with
  `appendSliceAssumeCapacity` so OOM or source drift appends **zero** cuts.

## Known Limitations

- Sequential lifting caps active lifted non-cover items at `min(max_lift_items, 24)`
  per row so independent subset verification in `CoverProof.verify` stays fast
  and allocation-bounded; remaining non-cover items keep `alpha_i = 0` (always valid).
- Checked `i128` arithmetic skips rows whose exact dyadic denominators or sums
  overflow `i128`.
- Adding root cover cuts changes LP bases and dual degeneracy: on some dense
  multi-knapsack instances (`Knap18`, `Knap24` without reliability branching),
  extra root cuts can increase branch-and-bound nodes or simplex pivot time
  (documented with paired timings in `bench/V016_VERIFICATION.md`).
