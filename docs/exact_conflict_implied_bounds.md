# Checked Exact-Rational 0–1 Conflict Graph, Clique Cuts & Implied Bounds (`extremum.exact_conflict`, `extremum.exact_implied_bounds`, v0.1.9)

Extremum v0.1.9 adds two orthogonal, strictly opt-in (`default = false`), provably
sound exact-rational (`i128` / `i256`) MILP modules built on `extremum.rational_basis`
and `extremum.certificate`:

1. **`extremum.exact_conflict` (`src/exact_conflict.zig`)**: checked exact-rational
   0–1 conflict & implication graph, clique cut separation (`|Q| >= 3`), and
   zero-tolerance node implication propagation
   (`milp.Options.exact_conflict_clique: bool = false`).
2. **`extremum.exact_implied_bounds` (`src/exact_implied_bounds.zig`)**: checked
   exact-rational binary-conditional variable/implied bounds, disaggregated VUB/VLB
   cut separation, and global/node bound propagation
   (`milp.Options.exact_implied_bounds: bool = false`).

Both modules default to `false` in `milp.Options`, preserving **100% bit-for-bit
default-off parity** with published v0.1.8 (`306ecb002e4443b8e178e1956a95366acf6eb469`).

---

## 1. Checked Exact-Rational 0–1 Conflict Graph & Clique Cuts (`extremum.exact_conflict`)

### Mathematical Contract

Let a binary literal `l = Literal{ .variable = j, .negated = neg }` over an eligible
`0–1` variable `x_j in {0, 1}` (`kind == .binary`, or `kind == .integer` with
effective integer domain `[0, 1]` when `Options.include_zero_one_integers = true`)
denote `val(l, x) = x_j` when `!neg` and `val(l, x) = 1 - x_j` when `neg`.

1. **Exact Row Lower-Activity Conflicts (`EdgeOrigin.row`) & Unary Fixings**:
   On any finite canonical `<=` row side `sum_i c_i x_i <= beta` (`RowSign.upper`
   from `row.upper`, or `RowSign.lower` via `-sum a_i x_i <= -row.lower`):
   - Computes exact finite minimum activity `L_row = min sum_i c_i x_i` over
     effective variable bounds (`ceilInt`/`floorInt` for integers, `[0, 1]`
     intersection for `.binary`, exact dyadic `R.fromF64` for continuous). If any
     active variable lacks the required finite bound (`c_i > 0` without finite lower
     bound, or `c_i < 0` without finite upper bound) or checked `i128` arithmetic
     overflows, the row side skips cleanly (`error.UnboundedActivity` /
     `error.Overflow`).
   - For each unfixed `0–1` variable `x_j` with coalesced coefficient `c_j != 0`,
     define literal `l_j = (j, c_j < 0)` and positive penalty `w_j = |c_j| > 0`
     (increasing `val(l_j, x)` from `0` to `1` increases row activity by `+w_j`
     above its minimum contribution).
   - **Unary fixing (`UnaryFixProof`)**: If `L_row + w_j > beta` strictly (in `i256`),
     `val(l_j, x) = 0` holds for every feasible point.
   - **Pairwise conflict (`ConflictEdgeProof`, `origin = .row`)**: For `p != q`,
     if `L_row + w_p + w_q > beta` strictly (in `i256`), `val(l_p, x) + val(l_q, x) <= 1`
     holds for every feasible point.

2. **Exact Probing Implication Conflicts (`EdgeOrigin.probe`)**:
   When `Options.probe_implications = true`, probes up to `max_probe_vars` unfixed
   `0–1` variables by tentatively setting `val(src_lit, x) = 1` and propagating up
   to `max_probe_steps` exact FBBT single-row bound deductions (`ProbeStep`,
   inward `floorInt`/`ceilInt` on integers, exact `Rational` on continuous).
   Whenever `val(tgt_lit, x) = 1` is forced strictly outside `eb[tgt_lit.variable]`,
   records `ConflictEdgeProof` (`origin = .probe`, `probe_from_b` indicating
   direction, `probe_steps` storing the exact replayable chain) and verifies
   `edge.verify(g, source)` before insertion.

3. **Exact Clique Cut Separation & `CliqueProof`**:
   - Given an optimal LP relaxation `lp` (validating every `lp.x[j]` is finite via
     `std.math.isFinite`, failing closed with `error.InvalidSourceLp` on `NaN`/`Inf`),
     ranks fractional literals with `val(l, x_lp) > min_literal_value`, runs a
     deterministic bounded Bron-Kerbosch maximum-weight clique search (`max_bk_candidates`,
     `max_bk_nodes`) over fractional neighbors followed by greedy maximal extension,
     and emits violated cliques `Q` of size `|Q| >= 3`:
     `sum_{l in Q} val(l, x) <= 1`, stored in exact `f64` canonical `<=` form
     `sum_{l in Q: !l.negated} x_j - sum_{l in Q: l.negated} x_j <= 1 - #{negated}`.
   - `CliqueProof.verify(m)` independently re-verifies all `|Q|*(|Q|-1)/2` pairwise
     `ConflictEdgeProof`s directly against `m` in exact `Rational`, exact `+1.0 / -1.0`
     binary64 coefficients and integer `rhs`, and exact canonical lower-bound shift.

4. **Exact Node-Local Conflict Propagation (`propagateNode`)**:
   Inside B&B child creation (`milp.zig`) or standalone calls, propagates proven
   implications `val(cur) = 1 => val(nb) = 0` in deterministic queue order with
   zero tolerance, atomically tightening binary bounds (`.tightened`) or pruning
   contradictory subtrees without needing an LP solve (`.infeasible`).

### Public API (`extremum.exact_conflict`)

- `R = rational_basis.Rational`
- `Clock = struct { context: *anyopaque, now: *const fn (*anyopaque) i128 }`
- `RowSign = enum { upper, lower }`
- `Literal = struct { variable: usize, negated: bool = false }` with methods
  `complement()`, `eql(a, b)`, `less(a, b)`, `index()`, `evalF64(x)`.
- `EdgeOrigin = enum { row, probe }`
- `ProbeStep = struct { row_idx: usize, sign: RowSign, variable: usize, is_lower: bool, bound: R }`
- `PropagationStatus = enum { unchanged, tightened, infeasible }`
- `Options`:
  - `include_zero_one_integers: bool = true`
  - `probe_implications: bool = true`
  - `max_probe_vars: usize = 64`
  - `max_probe_steps: usize = 4`
  - `max_edges: usize = 8192`
  - `max_cuts_per_round: usize = 16`
  - `max_total_cuts: usize = 128`
  - `max_bk_candidates: usize = 24`
  - `max_bk_nodes: usize = 512`
  - `min_literal_value: f64 = 1e-4`
  - `min_violation: f64 = 1e-4`
  - `clock: ?Clock = null`
  - `max_time_ns: ?u64 = null`
- `Stats`: tracks `graph_builds`, `rows_scanned`, `row_edges`, `probe_edges`,
  `unary_fixings`, `rounds`, `attempted`, `admitted`, `propagations`,
  `propagated_fixings`, `propagated_cutoffs`, `skipped_unbounded`, `skipped_domain`,
  `stopped_budget`, `rejected_source`, `max_clique_size`, `build_ns`,
  `separate_ns`, `verify_ns`.
- Proof & graph types:
  - `UnaryFixProof`: fields `literal`, `row_idx`, `sign`, `row_lower_activity`,
    `row_rhs`, `weight`; method `verify(allocator, m) !bool`.
  - `ConflictEdgeProof`: fields `a`, `b`, `origin`, `row_idx`, `sign`,
    `row_lower_activity`, `row_rhs`, `weight_a`, `weight_b`, `probe_steps`,
    `probe_from_b`; methods `deinit(allocator)`, `clone(allocator) !ConflictEdgeProof`,
    `verify(allocator, m) !bool`.
  - `ConflictGraph`: fields `allocator`, `source`, `edges`, `unary_fixings`,
    `adj_offsets`, `adj_neighbors`, `adj_edge_idx`; methods `deinit()`,
    `matches(m) bool`, `neighbors(l) []const Literal`, `hasConflict(u, v) bool`,
    `edgeProof(u, v) ?*const ConflictEdgeProof`, `verify(m) !bool`.
  - `CliqueProof`: fields `allocator`, `source`, `literals`, `edge_proofs`, `terms`,
    `rhs`; methods `deinit()`, `matches(m) bool`, `verify(m) !bool`.
- Public functions:
  - `buildGraph(g: Allocator, m: *const model.Model, options: Options, stats: ?*Stats) !ConflictGraph`
  - `buildCliqueProof(g: Allocator, graph: *const ConflictGraph, m: *const model.Model, clique_literals: []const Literal, options: Options, stats: ?*Stats) !CliqueProof`
  - `separateWithGraph(m: *model.Model, graph: *const ConflictGraph, lp: *const model.LpSolution, limit: usize, options: Options, stats: ?*Stats) !usize`
  - `separate(m: *model.Model, lp: *const model.LpSolution, limit: usize, options: Options, stats: ?*Stats) !usize`
  - `applyUnaryFixings(graph: *const ConflictGraph, m: *model.Model, stats: ?*Stats) !PropagationStatus`
  - `propagateNode(graph: *const ConflictGraph, node_model: *model.Model, stats: ?*Stats) !PropagationStatus`
- Key error returns: `error.NotLinear`, `error.NonFinite`, `error.InvalidBounds`,
  `error.InvalidTerm`, `error.InfeasibleBounds`, `error.InfiniteRowBound`,
  `error.UnboundedActivity`, `error.NoTightening`, `error.InvalidClique`,
  `error.InvalidConflictProof`, `error.InvalidCliqueProof`, `error.InvalidSourceLp`,
  `error.Overflow`, `error.SourceMutated`, `error.OutOfMemory`.
- `milp.Options` / `milp.Solution`:
  - `milp.Options.exact_conflict_clique: bool = false`
  - `milp.Options.exact_conflict_max_rounds: usize = 2`
  - `milp.Options.exact_conflict_options: exact_conflict.Options = .{}`
  - `milp.Solution.exact_conflict_stats: exact_conflict.Stats = .{}`

---

## 2. Checked Exact-Rational Implied Bounds (`extremum.exact_implied_bounds`)

### Mathematical Contract

For an unfixed `0–1` variable `x_j in {0, 1}` (`binary_var`) and a distinct variable
`x_k` (`target_var != binary_var`, continuous, integer, or binary) on a finite
canonical `<=` row side `a_k x_k + a_j x_j + sum_{i not in {j,k}} a_i x_i <= beta`
with `a_k != 0` and `a_j != 0`:

1. **Exact Conditional Bounds (`bound_at_zero`, `bound_at_one`)**:
   - Computes exact finite rest lower activity `L_rest = min sum_{i not in {j,k}} a_i x_i`
     in checked `Rational`, failing closed with `error.UnboundedActivity` /
     `error.Overflow` if any remaining active variable lacks its required finite bound.
   - On `x_j = 0`: `a_k x_k <= beta - L_rest`; on `x_j = 1`:
     `a_k x_k <= beta - L_rest - a_j`.
   - When `a_k > 0` (`BoundDir.upper`):
     `b_0 = (beta - L_rest) / a_k`, `b_1 = (beta - L_rest - a_j) / a_k` (tightened
     inward via `floorInt` when `x_k` is integer/binary, and clamped to `min(b_s, u_k)`
     when `u_k` is finite). Yields exact valid inequality:
     `x_k + (b_0 - b_1) x_j <= b_0` (i.e. `x_k <= b_0 + (b_1 - b_0) x_j`).
   - Symmetrically when `a_k < 0` (`BoundDir.lower`):
     `b_0 = (beta - L_rest) / a_k`, `b_1 = (beta - L_rest - a_j) / a_k` (tightened
     inward via `ceilInt` when `x_k` is integer/binary, and clamped to `max(b_s, l_k)`
     when `l_k` is finite). Yields exact canonical `<=` inequality:
     `-x_k + (b_1 - b_0) x_j <= -b_0` (i.e. `x_k >= b_0 + (b_1 - b_0) x_j`).
   - Requires at least one of `(b_0, b_1)` to strictly improve `x_k`'s global bound
     and `b_0 != b_1` (otherwise `error.NoImpliedBound`).
   - Note that on multi-commodity aggregate rows `sum_{c=1..C} q_c - M y <= 0` where
     `M = sum_c u_c` is already tight as a single row (so 1-row `exact_coeff_tighten`
     does nothing!), `exact_implied_bounds` disaggregates all `C` individual facet
     VUBs `q_c - u_c y <= 0`!

2. **Primitive Integer Scaling & Lossless Binary64 Check**:
   Clears denominators of `(q_k, q_j, q_rhs)` via exact `LCM` and divides by `GCD`
   to primitive `i128` integers `(int_target_coeff, int_binary_coeff, int_rhs)` with
   `gcd == 1` (`scale > 0`), enforcing `max_coeff_mag` (when non-null) and lossless
   `toF64Exact` + `R.fromF64` round-trip (`error.InexactConversion` on failure —
   zero dropped or rounded terms).

3. **Global & Node Propagation (`applyGlobalBounds`, `propagateNode`)**:
   - Checks reverse contradictions: if `b_0` contradicts `x_k`'s current bounds,
     fixes `x_j = 1`; if `b_1` contradicts, fixes `x_j = 0`; if both contradict,
     certifies `.infeasible`.
   - Applies forward bounds when `x_j` is fixed (or `max(b_0, b_1)` / `min(b_0, b_1)`
     globally), using exact `toF64Exact` for integer targets and tight outward
     binary64 bounds (`q.bounds().upper` / `q.bounds().lower`) for continuous targets
     so **zero** feasible points (including non-dyadic rationals like `1/3`) are
     ever excluded.

### Public API (`extremum.exact_implied_bounds`)

- `R = rational_basis.Rational`
- `Clock = struct { context: *anyopaque, now: *const fn (*anyopaque) i128 }`
- `RowSign = enum { upper, lower }`
- `BoundDir = enum { upper, lower }`
- `PropagationStatus = enum { unchanged, tightened, infeasible }`
- `Options`:
  - `include_zero_one_integers: bool = true`
  - `max_relations: usize = 2048`
  - `max_cuts_per_round: usize = 16`
  - `max_total_cuts: usize = 128`
  - `max_coeff_mag: ?u128 = 1 << 20`
  - `min_violation: f64 = 1e-4`
  - `clock: ?Clock = null`
  - `max_time_ns: ?u64 = null`
- `Stats`: tracks `table_builds`, `rows_scanned`, `relations_derived`,
  `upper_relations`, `lower_relations`, `global_bounds_tightened`,
  `global_binaries_fixed`, `rounds`, `attempted`, `admitted`, `propagations`,
  `propagated_bounds`, `propagated_cutoffs`, `skipped_unbounded`, `skipped_domain`,
  `skipped_float`, `stopped_budget`, `rejected_source`, `max_num_bits`,
  `max_den_bits`, `build_ns`, `separate_ns`, `verify_ns`.
- Proof & table types:
  - `ImpliedBoundProof`: fields `allocator`, `source`, `source_row`, `sign`,
    `binary_var`, `target_var`, `dir`, `row_rest_lower_activity`, `bound_at_zero`,
    `bound_at_one`, `scale`, `int_target_coeff`, `int_binary_coeff`, `int_rhs`,
    `terms`, `rhs`; methods `deinit()`, `matches(m) bool`, `verify(m) !bool`.
  - `ImpliedBoundTable`: fields `allocator`, `source`, `proofs`; methods `deinit()`,
    `matches(m) bool`, `verify(m) !bool`.
- Public functions:
  - `deriveRelation(g: Allocator, m: *const model.Model, row_idx: usize, sign: RowSign, binary_var: usize, target_var: usize, options: Options, stats: ?*Stats) !ImpliedBoundProof`
  - `buildTable(g: Allocator, m: *const model.Model, options: Options, stats: ?*Stats) !ImpliedBoundTable`
  - `separateWithTable(m: *model.Model, tbl: *const ImpliedBoundTable, lp: *const model.LpSolution, limit: usize, options: Options, stats: ?*Stats) !usize`
  - `separate(m: *model.Model, lp: *const model.LpSolution, limit: usize, options: Options, stats: ?*Stats) !usize`
  - `applyGlobalBounds(tbl: *const ImpliedBoundTable, m: *model.Model, stats: ?*Stats) !PropagationStatus`
  - `propagateNode(tbl: *const ImpliedBoundTable, node_model: *model.Model, stats: ?*Stats) !PropagationStatus`
- Key error returns: `error.NotLinear`, `error.NonFinite`, `error.InvalidBounds`,
  `error.InvalidTerm`, `error.DimensionMismatch`, `error.InfeasibleBounds`,
  `error.InfiniteRowBound`, `error.UnboundedActivity`, `error.NoImpliedBound`,
  `error.InexactConversion`, `error.InvalidImpliedBoundProof`,
  `error.InvalidSourceLp`, `error.Overflow`, `error.SourceMutated`,
  `error.OutOfMemory`.
- `milp.Options` / `milp.Solution`:
  - `milp.Options.exact_implied_bounds: bool = false`
  - `milp.Options.exact_implied_bounds_max_rounds: usize = 2`
  - `milp.Options.exact_implied_bounds_options: exact_implied_bounds.Options = .{}`
  - `milp.Solution.exact_implied_bounds_stats: exact_implied_bounds.Stats = .{}`

---

## 3. Callback Immutability, OOM Safety & Known Limitations

- **Upfront finiteness & `Clock.now` immutability**: Both `separateWithGraph` /
  `separate` and `separateWithTable` / `separate` validate `std.math.isFinite` on
  every entry of `lp.x` (`error.InvalidSourceLp`), clone inputs before any
  `Clock.now` callback, and verify `sameModel` / bit-identical `lp.x` after the
  final callback (`error.SourceMutated`) with zero partial mutation.
- **OOM safety (`n = 65` verified)**: Every `errdefer` ownership transfer is
  guarded by explicit `*_owned` flags, and all cut/bound commits pre-reserve
  capacity before mutating `Model`, verified under exhaustive
  `std.testing.checkAllAllocationFailures` at `n = 65` (`> 64` stack threshold).
- **Known limitations**:
  - `exact_conflict` separates cliques of size `|Q| >= 3` over `0–1` literals; odd-hole
    (`C_5, C_7, ...`) lifted inequalities are not implemented in v0.1.9.
  - On models with hundreds of implied-bound relations where cuts enlarge the root LP
    without reducing branching (e.g., `K8` cyclic e-graph extraction), enabling
    `exact_implied_bounds` adds LP overhead (`374.5 -> 503.2 ms`), whereas
    `exact_conflict_clique` speeds up `K8` (`374.5 -> 313.2 ms`).
