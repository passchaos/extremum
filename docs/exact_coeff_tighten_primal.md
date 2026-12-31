# Checked Exact-Rational 0–1 Coefficient Tightening & Zero-Tolerance Certified Primal Heuristics (`extremum.exact_coeff_tighten`, `extremum.exact_heuristic`, v0.1.8)

Extremum v0.1.8 adds two opt-in (`default = false`), provably sound exact-rational
(`i128` / `i256`) MILP modules built on `extremum.rational_basis` and
`extremum.certificate`:

1. **`extremum.exact_coeff_tighten` (`src/exact_coeff_tighten.zig`)**: checked
   exact-rational 0–1 coefficient tightening (`milp.Options.exact_coeff_tighten: bool = false`).
2. **`extremum.exact_heuristic` (`src/exact_heuristic.zig`)**: deterministic
   zero-tolerance exact-certified primal heuristics (`milp.Options.exact_primal_heuristic: bool = false`).

Both modules default to `false` in `milp.Options`, preserving **100% bit-for-bit
default-off parity** with published v0.1.7 (`7aae97cb2a891c860925ddf9781941db624e9701`).

---

## 1. Checked Exact-Rational 0–1 Coefficient Tightening (`extremum.exact_coeff_tighten`)

### Mathematical Contract

Consider a finite linear row side of `Model` normalized into canonical `<=` form
`sum_i c_i x_i <= beta` (`RowSign.upper`: `c_i = row_coeff[i]`, `beta = row.upper`;
`RowSign.lower`: `c_i = -row_coeff[i]`, `beta = -row.lower`, with `beta` finite and
every `c_i` finite).

1. **Exact Finite Upper Activity (`U_row`)**:
   Every active variable `i` with `c_i != 0` must contribute a **finite** upper term:
   - If `c_i > 0`: effective upper bound `eff_hi_i` must be finite (`floorInt(u_i)`
     for integer/binary, intersected with `[0, 1]` for `.binary`; exact dyadic
     `R.fromF64(u_i)` for continuous). Contribution is `c_i * eff_hi_i`.
   - If `c_i < 0`: effective lower bound `eff_lo_i` must be finite (`ceilInt(l_i)`
     for integer/binary, intersected with `[0, 1]` for `.binary`; exact dyadic
     `R.fromF64(l_i)` for continuous). Contribution is `c_i * eff_lo_i`.
   - If any active variable lacks the required finite bound, bounds are inconsistent,
     or checked `i128` arithmetic overflows, derivation fails closed cleanly
     (`error.UnboundedActivity` / `error.InfeasibleBounds` / `error.Overflow`)
     without altering the row.
   - Note that a half-infinite continuous slack `s >= 0` with negative coefficient
     `c_s < 0` in a `<=` row **has** a finite upper contribution `c_s * 0 = 0`, so
     valid big-M rows with non-negative slacks are tightened cleanly, while free
     or positively unbounded variables fail closed.

2. **Sequential 0–1 Tightening Steps**:
   For each eligible unfixed `0–1` variable `x_j in {0, 1}` (`kind == .binary`, or
   `kind == .integer` with effective integer domain `[0, 1]` when
   `Options.include_zero_one_integers = true`) in deterministic ascending column
   order on a non-redundant row (`U_row > beta`, surplus `s = U_row - beta > 0`):
   - **Positive coefficient (`c_j > 0`)**:
     If `U_row - c_j < beta` strictly (in exact `i256` comparison), let
     `delta = beta - (U_row - c_j) > 0` (`0 < delta < c_j`), tightening:
     `c_j' = c_j - delta = U_row - beta > 0`, `beta' = beta - delta = U_row - c_j`,
     leaving `U_row' = U_row - delta`.
     - **Algebraic proof of equivalence on `{0, 1}`**:
       - On `x_j = 0`: `sum_{i != j} c_i x_i <= U_row - c_j = beta'`, satisfied by
         every box-feasible point (continuous or integer).
       - On `x_j = 1`: `c_j' + sum_{i != j} c_i x_i = (c_j + sum_{i != j} c_i x_i) - delta <= beta - delta = beta'`
         iff `c_j + sum_{i != j} c_i x_i <= beta`.
   - **Negative coefficient (`c_j < 0`)**:
     If `U_row < beta - c_j` strictly (equivalently `|c_j| > U_row - beta` in exact
     `i256` comparison), let `delta = (beta - c_j) - U_row > 0` (`0 < delta < -c_j`),
     tightening:
     `c_j' = c_j + delta = beta - U_row < 0`, `beta' = beta` (unchanged),
     leaving `U_row' = U_row` (since `c_j' < 0` still attains its maximum at `x_j = 0`).
     - **Algebraic proof of equivalence on `{0, 1}`**:
       - On `x_j = 0`: `sum_{i != j} c_i x_i <= beta` is unchanged.
       - On `x_j = 1`: `c_j' + sum_{i != j} c_i x_i <= (beta - U_row) + U_row = beta`,
         satisfied by every box-feasible point.

3. **Lossless Binary64 Conversion & Zero Dropped Terms**:
   Every tightened coefficient `c_j'` and RHS `beta'` must convert losslessly to
   `f64` via `R.toF64Exact` and round-trip identically via `R.fromF64` (failing
   closed with `error.InexactConversion` if non-representable in binary64, or
   skipping the candidate step cleanly in `deriveRow`). When `Options.max_coeff_mag`
   is set, candidates whose numerator or denominator exceeds the cap are skipped.
   When all model variable lower bounds are finite, canonical lower-bound shift
   exactness is verified in `certificate.Sum`. Coefficients are **never** rounded
   or dropped.

4. **In-Place Application (`tightenInPlace`)**:
   - One-sided `<=` (or `>=`) rows are replaced in-place with zero additional LP
     rows (`rows_replaced`).
   - Two-sided ranged or equality rows (`lower` and `upper` both finite) preserve
     the original row and append verified canonical `<=` tightened row(s)
     (`rows_appended`).
   - Pre-allocates every replacement/appended slice and reserves `m.constraints`
     capacity **before** the final `sameModel` check, then commits with zero
     allocations and zero callbacks so OOM or `error.SourceMutated` leaves `m`
     **100% untouched**.

### Public API (`extremum.exact_coeff_tighten`)

- `R = rational_basis.Rational`
- `Clock = struct { context: *anyopaque, now: *const fn (*anyopaque) i128 }`
- `RowSign = enum { upper, lower }`
- `Status = enum { unchanged, tightened }`
- `Options`:
  - `max_rows: usize = 0` (`0` = unlimited)
  - `include_zero_one_integers: bool = true`
  - `max_coeff_mag: ?u128 = null`
  - `clock: ?Clock = null`
  - `max_time_ns: ?u64 = null`
- `Stats`: tracks `attempted`, `rows_scanned`, `rows_tightened`, `rows_replaced`,
  `rows_appended`, `coefficients_tightened`, `positive_tightened`,
  `negative_tightened`, `redundant_rows_skipped`, `skipped_unbounded`,
  `skipped_domain`, `skipped_float`, `stopped_budget`, `rejected_source`,
  `max_num_bits`, `max_den_bits`, `derive_ns`, `verify_ns`.
- `TightenStep = struct { variable: usize, row_upper_activity: R, old_coeff: R, new_coeff: R, delta: R, old_rhs: R, new_rhs: R }`
- `CoeffTightenProof`: fields `allocator`, `source`, `source_row`, `sign`, `steps`,
  `source_coeffs`, `source_rhs`, `tightened_coeffs`, `tightened_rhs`, `terms`, `rhs`;
  methods `deinit()`, `matches(m) bool`, `verify(m) !bool`.
- `Result`: fields `allocator`, `source`, `tightened`, `proofs`, `status`,
  `rows_tightened`, `rows_replaced`, `rows_appended`, `coefficients_tightened`;
  methods `deinit()`, `matches(m) bool`, `verify(m) !bool`.
- Public functions:
  - `deriveRow(g: Allocator, m: *const model.Model, row_idx: usize, sign: RowSign, options: Options, stats: ?*Stats) !CoeffTightenProof`
  - `tighten(g: Allocator, m: *const model.Model, options: Options, stats: ?*Stats) !Result`
  - `tightenInPlace(m: *model.Model, options: Options, stats: ?*Stats) !Status`
- Key error returns: `error.NotLinear`, `error.NonFinite`, `error.InvalidBounds`,
  `error.InvalidTerm`, `error.DimensionMismatch`, `error.InfiniteRowBound`,
  `error.InfeasibleBounds`, `error.UnboundedActivity`, `error.NoTightening`,
  `error.InexactConversion`, `error.Overflow`, `error.InvalidCoeffTightenProof`,
  `error.SourceMutated`, `error.OutOfMemory`.
- `milp.Options` / `milp.Solution`:
  - `milp.Options.exact_coeff_tighten: bool = false`
  - `milp.Options.exact_coeff_tighten_options: exact_coeff_tighten.Options = .{}`
  - `milp.Solution.exact_coeff_tighten_stats: exact_coeff_tighten.Stats = .{}`

---

## 2. Zero-Tolerance Certified Primal Heuristics (`extremum.exact_heuristic`)

### Zero-Tolerance Admission Invariant (`PrimalProof`)

Every candidate point `x` produced by `certify`, `search`, or `searchModel` MUST
pass **dual zero-tolerance exact verification** via `PrimalProof.verify(m)` before
being returned or admitted as a MILP incumbent:

1. **Model & Finite Checks**: `validateLinearModel(m)`, `x.len == m.variables.items.len`,
   every `x[j]` is finite (`std.math.isFinite`), and `x_exact[j]` equals exact
   dyadic `R.fromF64(x[j])`.
2. **Exact Integrality & Variable Bounds (Dual Check)**:
   - Every `.integer` / `.binary` coordinate satisfies exact integer membership
     (`x[j] == @round(x[j])` and `x_exact[j].den == 1`; plus `x[j] in {0, 1}` and
     `x_exact[j].num in {0, 1}` for `.binary`).
   - Every coordinate satisfies `lower <= x[j] <= upper` with **zero tolerance**
     in **both** `certificate.Sum` (`tol = 0`) AND checked exact `Rational`
     (cross-multiplied in `i256`).
3. **Dual Exact Row Feasibility (Zero Tolerance)**:
   For EVERY constraint row `i` of `m`:
   - `certificate.Sum` exact binary-floating product accumulator verifies
     `row.lower <= dot <= row.upper` with **zero tolerance**.
   - Checked exact `Rational` (`i128` / `i256`) row sum independently verifies
     `row.lower <= sum_k a_{ik} x_k <= row.upper` with **zero tolerance**.
   If checked `i128` arithmetic overflows while verifying a candidate, `certify`
   **fails closed** with `error.Overflow` — a candidate is NEVER admitted without
   full dual exact confirmation.
4. **Exact Objective & Outward Binary64 Enclosure**:
   Computes the exact normalized minimization objective `c^T x + objective_offset`
   in checked exact `Rational` (`exact_objective`), storing its exact outward
   binary64 enclosure `[objective_lower_bound, objective]` via `obj_q.bounds()` so
   `objective_lower_bound <= exact_objective <= objective`.
5. **1-ULP Rejection Guarantee**:
   Any `1-ULP` violation of a row bound, variable bound, or integrality/binary
   constraint is deterministically rejected with `error.InvalidCandidate`. Non-finite
   (`NaN` / `Inf`) entries in `lp.x` passed to `search` / `searchModel` fail closed
   with `error.InvalidSourceLp`.

### Deterministic Heuristic Strategies

Executed in fixed deterministic order (`1T == 4T` bit-exact):

1. **Direct Check (`.direct`)**: tests the LP relaxation point `lp.x` directly
   when already integral (and used by standalone `certify`).
2. **Lock-Guided Exact Rounding + Repair + 1-Flip Polish (`.lock_rounding`)**:
   - Computes exact up-locks and down-locks for every integer/binary variable across
     all node constraints, tries deterministic rounding profiles, and runs bounded
     greedy row-violation repair (`max_repair_steps`) plus 1-flip cost polish
     (`max_polish_flips`).
   - On mixed-integer models, builds a **compact continuous-only residual LP** by
     substituting fixed integer coordinates into original row RHSs (exact
     `certificate.Sum`) and keeping only continuous columns, solves the residual LP,
     and verifies the reconstructed full vector via zero-tolerance `PrimalProof`
     (with optional bounded adjacent-`f64` micro-repair on at most **`4`**
     continuous coordinates (`axes: [4]usize`) — still requiring zero-tolerance
     `PrimalProof` admission).
3. **Lock-Guided Constraint-Repair Diving (`.repair_diving`)**:
   Runs when no fresh incumbent was found by lock rounding; iteratively fixes
   fractional integer variables with warm LP resolves (`max_dive_steps`) and bounded
   opposite-bound backtracking (`max_dive_backtracks`).
4. **Deterministic RINS Polish (`.rins_polish`)**:
   When an incumbent exists, fixes integer variables whose LP value agrees with the
   incumbent (`|x_lp[j] - inc_x[j]| <= 1e-6`), and if `1..=rins_max_free_vars`
   integer variables remain free, solves a tiny bounded single-threaded sub-MIP
   (`rins_max_nodes`) and re-certifies any improved point on `original_model`.
5. **Deterministic Local-Branching Polish (`.local_branching`)**:
   When an incumbent exists (and RINS did not already improve), adds a deterministic
   Fischetti–Lodi Hamming-distance `<= local_branching_k` neighborhood constraint
   over up to `local_branching_max_vars` binaries, solves a tiny bounded sub-MIP
   (`local_branching_max_nodes`), and re-certifies any improved point on
   `original_model`.

### Public API (`extremum.exact_heuristic`)

- `R = rational_basis.Rational`
- `Clock = struct { context: *anyopaque, now: *const fn (*anyopaque) i128 }`
- `Strategy = enum { direct, lock_rounding, repair_diving, rins_polish, local_branching }`
- `Options`:
  - `lock_rounding: bool = true`
  - `repair_diving: bool = true`
  - `rins: bool = true`
  - `local_branching: bool = true`
  - `max_repair_steps: usize = 24`
  - `max_polish_flips: usize = 12`
  - `max_dive_steps: usize = 16`
  - `max_dive_backtracks: usize = 4`
  - `rins_max_free_vars: usize = 12`
  - `rins_max_nodes: usize = 12`
  - `local_branching_k: usize = 4`
  - `local_branching_max_vars: usize = 12`
  - `local_branching_max_nodes: usize = 10`
  - `lp_tolerance: f64 = 1e-9` (internal residual/diving LP tolerance; final
    admission ALWAYS enforces zero-tolerance exact verification)
  - `clock: ?Clock = null`
  - `max_time_ns: ?u64 = null`
- `Stats`: tracks `calls`, `candidates_tested`, `certified`, `admitted`,
  `lock_rounding_hits`, `repair_diving_hits`, `rins_hits`, `local_branching_hits`,
  `rejected_infeasible`, `rejected_domain`, `rejected_source`, `skipped_numerical`,
  `stopped_budget`, `max_num_bits`, `max_den_bits`, `search_ns`, `verify_ns`.
- `PrimalProof`: fields `allocator`, `source`, `x`, `x_exact`, `exact_objective`,
  `objective`, `objective_lower_bound`, `strategy`; methods `deinit()`,
  `matches(m) bool`, `verify(m) !bool`.
- Public functions:
  - `certify(g: Allocator, m: *const model.Model, candidate: []const f64, options: Options, stats: ?*Stats) !PrimalProof`
  - `search(g: Allocator, original_model: *const model.Model, node_model: *const model.Model, lp: *const model.LpSolution, incumbent_x: ?[]const f64, options: Options, stats: ?*Stats) !?PrimalProof`
  - `searchModel(g: Allocator, m: *const model.Model, lp: *const model.LpSolution, incumbent_x: ?[]const f64, options: Options, stats: ?*Stats) !?PrimalProof`
- Key error returns: `error.NotLinear`, `error.NonFinite`, `error.InvalidBounds`,
  `error.InvalidTerm`, `error.DimensionMismatch`, `error.InvalidCandidate`,
  `error.InvalidSourceLp`, `error.InvalidPrimalProof`, `error.Overflow`,
  `error.SourceMutated`, `error.OutOfMemory`.
- `milp.Options` / `milp.Solution`:
  - `milp.Options.exact_primal_heuristic: bool = false`
  - `milp.Options.exact_heuristic_max_depth: usize = 1`
  - `milp.Options.exact_heuristic_options: exact_heuristic.Options = .{}`
  - `milp.Solution.exact_heuristic_stats: exact_heuristic.Stats = .{}`

---

## 3. Callback Immutability, OOM Atomicity & Known Limitations

- **Snapshot & `Clock.now` immutability**: Both `exact_coeff_tighten` and
  `exact_heuristic` clone input `Model`(s) and input slices **before** any
  `Clock.now` callback and verify `sameModel` / bit-exact slice equality **after**
  the final callback (including when `search` returns `null`), returning
  `error.SourceMutated` with zero partial mutation.
- **OOM atomicity**: `exact_coeff_tighten.tightenInPlace` stages and pre-allocates
  all updated rows/slices before mutating `m`; `exact_heuristic` never mutates
  caller models. Both modules are verified under exhaustive
  `std.testing.checkAllAllocationFailures` including `n = 65` (> 64 stack-buffer
  threshold) heap-allocation paths.
- **Known limitations**:
  - `exact_coeff_tighten` operates on single rows with finite upper activity and
    `0–1` variables; non-`0–1` general integer coefficients and rows with unbounded
    upper activity are skipped cleanly.
  - Tightening big-M rows in-place changes row coefficients before downstream cut
    separators; on some models (e.g., `DagSched16` combined with `pre+mir+rc+rel`),
    this can shift MIR cut tie-breaking slightly and increase node count despite
    tighter rows.
  - `exact_heuristic` is a bounded primal heuristic (not a complete solver); on
    tiny trees or models where no fast LP/repair feasible point exists, running
    root heuristics adds overhead (tunable via `exact_heuristic_max_depth = 0` or
    disabling `rins` / `local_branching`).
