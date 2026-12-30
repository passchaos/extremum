# Checked Exact-Rational FBBT Presolve & 0–1 Binary Probing (`extremum.rational_presolve`, v0.1.5–v0.1.6)

`extremum.rational_presolve` provides checked `i128` exact-rational
feasibility-based bound tightening (FBBT) and opt-in exact-rational 0–1 binary
probing (`Options.probe_binary = false`, `milp.Options.exact_probe = false`)
directly over linear `extremum.Model` instances, plus MILP integration
(`milp.Options.exact_presolve = false` by default). It builds on
`extremum.rational_basis` and `extremum.rational_dual` with zero external
dependencies, zero C ABI, and zero floating-point tolerances.

Also documented here are deterministic MILP branching rules
(`milp.BranchingRule`, including v0.1.6's pre-observation `.reliability` rule)
and opt-in bounded subtree node exact-GMI (`milp.Options.exact_gmi_node_max_depth`).

## Mathematical Contract (`extremum.rational_presolve`)

Given a linear `Model` with variable bounds `l_j <= x_j <= u_j` and constraint
rows `L_r <= sum_k a_{r,k} x_{j_k} <= U_r`:

1. **Exact dyadic input conversion**: finite binary64 bounds and coefficients
   convert losslessly via `Rational.fromF64` (checked `i128` numerator and
   positive `i128` denominator). Quadratic or conic models (`quadratic.items.len != 0`
   or `cones.items.len != 0`), `NaN`, or invalid infinite bounds (`lower == +inf`,
   `upper == -inf`) fail closed with `error.NotLinear`, `error.NonFinite`,
   `error.InvalidBounds`, or `error.InvalidTerm`.
2. **Initial domain tightening**:
   - `.binary` bounds intersect `[0, 1]`;
   - `.integer` / `.binary` finite bounds tighten inward to exact `@ceil(lower)`
     and `@floor(upper)`.
3. **Iterative exact-rational FBBT (`max_rounds`, default `32`)**:
   For each representable linear row and nonzero term `a_k x_j`:
   - Upper row bound `U_r < +inf` when all other terms have finite minimum
     activity `min_other` implies `(a_k x_j) <= U_r - min_other`:
     - `a_k > 0`: `x_j <= (U_r - min_other) / a_k`;
     - `a_k < 0`: `x_j >= (U_r - min_other) / a_k`.
   - Lower row bound `L_r > -inf` when all other terms have finite maximum
     activity `max_other` implies `(a_k x_j) >= L_r - max_other`:
     - `a_k > 0`: `x_j >= (L_r - max_other) / a_k`;
     - `a_k < 0`: `x_j <= (L_r - max_other) / a_k`.
   - Single-infinite-term propagation is supported: if only `x_j` itself lacks a
     finite bound in `min_act` or `max_act`, `min_other` / `max_other` is still
     finite and tightens `x_j` from `±inf` to a finite bound.
4. **Zero-exclusion rounding discipline (soundness over `P_I`)**:
   - **Integer / binary variables (`kind != .continuous`)**: tighten strictly
     **inward** via exact rational `ceilInt(lo_Q)` and `floorInt(hi_Q)` stored
     via `toF64Exact` + roundtrip verification.
   - **Continuous variables (`kind == .continuous`)**: tighten strictly
     **outward** via `lo_Q.bounds().lower <= lo_Q` and
     `hi_Q.bounds().upper >= hi_Q`. Non-dyadic feasible values (such as `1/3`,
     `1/5`, `2/7`) are **never** shaved off by binary64 rounding!
5. **Exact rational contradiction & Farkas attachment**:
   - Before rounding a candidate bound `cand` for `x_j`, exact cross-multiplied
     rational comparison (`i256`) checks `cand < var_lo[j]` (for upper updates)
     or `cand > var_hi[j]` (for lower updates), catching contradictions even
     when two distinct rationals share a 1-ULP binary64 boundary (e.g.
     `x_j >= fl_up(1/3)` with `3 x_j <= 1`).
   - Whole-row contradictions (`min_act > U_r`, `max_act < L_r`, infeasible
     0-term constant rows, or `L_r > U_r`) and variable contradictions
     (`l_j > u_j`) return `status = .infeasible` and attach a replayable
     `rational_dual.FarkasCertificate` (`Result.farkas`) whenever representable
     in `i128` against `Result.tightened`.
6. **Clean fail-closed / overflow-skip behavior**:
   - Intermediate `i128` overflow (`2^100 * x_0 + 2^-100 * x_1`), unrepresentable
     dyadics (`1e-40`), or unrepresentable `f64` integer endpoints increment
     `Stats.overflow_skips` (`Result.overflow_skips`) and skip only that
     step/row without corrupting any already-proved bound.

## Public API, Snapshot & Rollback Contract

- `presolve(allocator, model, options, stats) !Result`
- `tightenInPlace(model, options, stats) !Status`
- `ceilInt(q) !Rational` / `floorInt(q) !Rational`
- `Result.verify(live_model) !bool` / `Result.matches(live_model) bool`

Ownership and callback guarantees:

- `presolve` clones `source` **before** invoking any `Clock.now` callback,
  computes on an isolated `work` clone, records elapsed time saturatingly
  (`presolve_ns +|= dt`), and checks `sameModel(&source, m)` **after** the final
  `Clock.now` call. Any value-level source mutation fails closed with
  `error.SourceMutated`.
- `tightenInPlace` runs `presolve` on a separate clone and copies tightened
  bounds into `m.variables` **only** after `presolve` succeeds (`status == .tightened`),
  guaranteeing zero mutation of `m` on OOM, `error.SourceMutated`, or `.infeasible`.
- **Verification scope (`Result.verify`)**: `Result.verify(m)` checks structural
  source identity (`matches(m)`, identical costs/kinds/constraints/sense/offset),
  strict bound monotonicity (`tightened.lower >= source.lower`,
  `tightened.upper <= source.upper`), integer/binary domain validity, status
  consistency, and `farkas.verify(&tightened)` when a Farkas witness is attached.
  It is a structural/domain/monotonicity + Farkas verifier, **not** an
  independent step-by-step replay of multi-round FBBT or binary-probing
  derivations.

## Opt-In Exact-Rational 0–1 Binary Probing (`probe_binary`, v0.1.6)

When `Options.probe_binary = true` (or `milp.Options.exact_probe = true`,
both default `false`), `presolve` runs bounded exact-rational probing passes
(`max_probe_passes = 2`, `max_probe_vars = 64`, `probe_rounds = 8`) over
unfixed binary variables `[0, 1]`:

- Tentatively fixes `x_b = 0` and runs exact-rational FBBT (`probe_rounds`),
  then tentatively fixes `x_b = 1` and runs exact-rational FBBT:
  - If `x_b = 0` yields an exact rational contradiction (`lo > hi` or row
    infeasibility) and `x_b = 1` is feasible -> fixes `x_b = 1` (`probe_fixings += 1`)
    and adopts all tightened bounds proved on the `x_b = 1` branch;
  - If `x_b = 1` contradicts and `x_b = 0` is feasible -> fixes `x_b = 0` and
    adopts all tightened bounds proved on the `x_b = 0` branch;
  - If **both** `x_b = 0` and `x_b = 1` contradict -> certifies global
    `status = .infeasible` (`contradiction_kind = .binary_probe_conflict`,
    `probe_conflicts += 1`);
  - If both branches remain feasible -> intersects valid implications across both
    branches via the exact convex-hull union `[min(lo_0, lo_1), max(hi_0, hi_1)]`
    (`probe_bound_tightenings`), committed through inward integer (`ceilInt`/`floorInt`)
    and outward continuous (`bounds().lower`/`bounds().upper`) rounding so **zero**
    feasible points are ever excluded.

## Deterministic MILP Branching Rules (`milp.BranchingRule`)

`milp.Options.branching` selects among three deterministic branching rules:

- `.most_fractional` (**default**): preserves published v0.1.4/v0.1.5
  variable selection and symmetric probing bit-for-bit (`0` diffs when all
  opt-in flags are at their defaults).
- `.pseudocost`: tracks separate directional down (`x_j <= floor(v)`) and up
  (`x_j >= ceil(v)`) unit objective-gain histories `(down_costs, up_costs,
  down_obs, up_obs)`, initializes unobserved directions from the global average
  observed directional pseudocost (`1.0` prior when none observed), scores
  candidates with the standard product rule
  `max(f_down * psi_down, 1e-6) * max(f_up * psi_up, 1e-6) + 1e-9 * (min + 0.1 * max)`,
  and breaks ties deterministically by lowest variable index `j`. Performs zero
  extra strong-branching probes beyond the two actual children.
- `.reliability` (updated in v0.1.6): uses the same directional pseudocost
  product score, and checks **pre-observation** `@min(down_obs[j], up_obs[j]) < options.reliability`
  before updating observation counts at the current node (so `reliability = 1`
  performs 1 strong-branching probe on unobserved candidates rather than `0`).
  Even if the initially selected top candidate is already reliable
  (`min_obs >= options.reliability`), `.reliability` still scans and probes up to
  `options.strong_candidates` unreliable fractional candidates (`probes = 1` if
  `chosen_initial` was unreliable, else `0`) ordered deterministically by
  descending pre-probe pseudocost estimate (ties by lowest `j`), comparing
  actual child gain products on an apples-to-apples scale while strictly
  respecting `options.max_nodes`.

Queue ordering, probing order, and pseudocost updates are strictly serial after
worker join, so `threads = 1` and `threads = 4` produce identical status,
objective, bound, primal vector, node count, and cut count across all three
branching rules.

## Known Limitations

- `rational_presolve` tightens variable bounds and certifies row/bound
  infeasibility; it does **not** eliminate columns, aggregate multi-row
  substitutions, or perform LP dual postsolve reconstruction.
- Checked `i128` arithmetic skips rows/terms that overflow `i128` or lie outside
  the dyadic `i128` exponent range (`2^-126 .. 2^126`), leaving bounds sound
  but potentially untightened on extreme-scale inputs.
- Subtree node exact-GMI (`exact_gmi_node_max_depth > 0`) enlarges node LPs and
  can increase wall-clock solve time when node cuts do not prune enough search
  subtrees to amortize simplex re-solves (disclosed in `bench/V015_VERIFICATION.md`).
