# Opt-in Exact Root & Bounded Subtree Node GMI (`extremum.exact_gmi`, v0.1.3–v0.1.5)

`extremum.exact_gmi` compiles checked rational root Gomory mixed-integer (GMI)
cuts from a verified root LP basis and admits only exact, source-verified
primitive integer rows stored without binary64 rounding.

It is **opt-in** (`milp.Options.exact_gmi = false` by default). The default
MILP solver and CLI remain unchanged unless callers enable it through the Zig
API.

## Scope and Mathematical Contract

1. **Supported canonical domain**: finite lower bounds on all variables, integer
   lower bounds on integer/binary variables, and the corrective one-to-one
   `milp_cuts.canonicalExact` source-to-canonical transformation (`A x + s = b`,
   `x >= 0`, `s >= 0` after lower-bound shift). Models with quadratic terms,
   second-order cones, infinite lower bounds, non-optimal LPs, or stale bases
   fail closed or are skipped.
2. **Exact basis-row recovery**: `compile` delegates to
   `extremum.rational_basis.recover` over checked `i128` rationals
   (`max_structural` default `128`). Approximate floating-point tableau rows are
   never treated as exact identities.
3. **Conservative slack integrality**: every canonical slack is treated as
   continuous (`integer = false`). No slack is upgraded to integer.
4. **GMI normalization and substitution**: for fractional basic integer target
   row `x_target + sum_j a_j x_j = beta` with `f0 = beta - floor(beta) in (0,1)`,
   exact `gamma` coefficients are derived via `exact_gmi.coefficient`, slacks
   are substituted back into original source coordinates, variable lower-bound
   shifts are applied, and the row is scaled by a positive rational to a
   primitive integer inequality `sum_j c_j x_j >= d`.
5. **Exact binary64 storage and re-canonicalization**: every nonzero primitive
   coefficient and RHS must convert losslessly to binary64 (`toF64Exact` plus
   roundtrip equality), and the shifted canonical RHS under the source lower
   bounds must remain exactly representable in `certificate.Sum`. Any inexact
   conversion or checked `i128` overflow rejects/skips the cut rather than
   rounding, weakening, or dropping tiny coefficients.

## Public API and Verification Semantics

- `context(allocator, model, lp) !Context`: snapshots the authoritative source
  model, builds the checked rational canonical problem, validates the basis and
  LP point finiteness, and verifies the exact matrix/RHS against the owned
  source snapshot.
- `compile(ctx, target, options, stats) !Proof`: recovers the reduced structural
  basis row for basic integer column `target` and calls `derive`.
- `derive(ctx, row) !Proof`: takes ownership of `row` **on success only**; on
  error the caller retains ownership of `row`.
- `Proof.verify(ctx, authoritative_model) !bool`: the authoritative proof check.
  Authenticates `ctx` against `authoritative_model`, replays `Context.verify`,
  `rb.Row.verify`, all `gamma` entries, slack substitution, shift algebra,
  positive integer scaling, and stored binary64 row bytes.
- `Proof.verifyStored(ctx, terms, lower) !bool`: representation helper only;
  checks stored term ordering/uniqueness/exactness against `Proof`'s own fields
  and shifted RHS representability. It is **not** a substitute for
  `Proof.verify`.
- `separate(model, lp, limit, options, stats) !usize`: root-only batch
  separator. Stages owned verified rows into a pending buffer, reserves capacity
  on `model.constraints` before the final check, verifies `ctx.matches(model)`
  after all `Clock`/allocator callbacks, and commits the whole batch without
  allocating or invoking callbacks. On OOM or value-level source drift, **zero**
  cuts from the batch are appended.

## Ownership, Timing Observer, and Reentrancy Contract

- All returned `Context` and `Proof` objects own their memory and must be
  `deinit`ed. Stored model rows do not alias `Proof.terms`.
- `Clock` is an optional timing observer. It must preserve borrowed input
  lifetimes, allocator identity, and internal `Model` ownership invariants, and
  must not mutate `Context` or `LpSolution` storage. Value-level `Model` changes
  during observations are detected by `separate` and discard the whole batch.
- Concurrent mutation and reentrant allocator callbacks that mutate `Model` are
  unsupported, consistent with `Model` generally.

## Continuous-Neighbor Incumbent Heuristic (`exact_gmi = true`)

Adding valid exact cuts can shift a floating-point LP relaxation vertex by a few
ULPs near a tight source constraint, causing the numerical fixed-integer LP
repair at an integral-looking node to miss exact zero-tolerance source
feasibility.

When `exact_gmi = true` and `repaired.status == .optimal` fails exact
`record`, `milp.zig` tries `recordContinuousNeighbors`: a bounded search over
the immediate `{prev, cur, next}` binary64 lattice neighborhood of at most 8
continuous coordinates (`<= 3^8` trials) with integer coordinates held fixed.
Every trial passes the exact same zero-tolerance source feasibility check, exact
integrality check, and outward upper-bound objective check as any other
incumbent. This is a bounded heuristic, **not** a feasibility tolerance waiver
or an exact rational primal solver; it never weakens lower bounds or closes an
uncertified node. Default `exact_gmi = false` behavior is unchanged.

## Bounded Multi-Round Root Separation (v0.1.4)

`milp.Options.exact_gmi_max_rounds` (default `1`) allows up to
`exact_gmi_max_rounds` root cut-and-resolve rounds when `exact_gmi = true`
(keeping `exact_gmi = false` default-off and bit-identical to v0.1.3).

After each atomically verified cut batch is committed to `root`, the root LP is
re-solved from scratch. Each round's exact cuts are derived from the current
exact canonical matrix (whose prior exact GMI rows have verified exact shifted
RHS values) with every slack — including prior cut slacks — conservatively
treated as continuous, preserving strict validity for the original integer
feasible set `P_I` by induction. Every incumbent is still verified at zero
tolerance against the original source `Model`.

The root loop stops cleanly as soon as any of the following holds:

1. No further valid violated exact cut is admitted (`added == 0`);
2. The re-solved root LP is no longer `.optimal` (e.g. becomes `.infeasible`);
3. All integer/binary variables in the root LP solution are exact integers;
4. Any budget is hit: round cap (`exact_gmi_max_rounds`), cut cap
   (`exact_gmi.Options.max_total_cuts` / `max_cuts_per_round`), time cap
   (`exact_gmi.Options.max_time_ns` when `clock != null`), or node budget
   (`round >= max_nodes` for `round > 0`).

`Stats.rounds` records executed exact rounds, `Stats.stopped_budget` records
budget stops, and `Stats.peak_payload_bytes` accounts for staged rows
(`pending_bytes + pending.capacity * @sizeOf(model.Row)`) even when a later
proof hits `no_violation`.

## Bounded Subtree Node Separation (v0.1.5)

`milp.Options.exact_gmi_node_max_depth` (default `0` = root-only, preserving
exact v0.1.4 behavior) and `milp.Options.exact_gmi_node_max_rounds` (default `1`)
allow opt-in exact GMI cut generation at branch-and-bound nodes with
`1 <= depth <= exact_gmi_node_max_depth` when `exact_gmi = true`.

- **Subtree isolation**: `exact_gmi.separate` is invoked exclusively on the
  popped node's owned `node.m` model against `node.lp`. Admitted cuts are valid
  for `node.m`'s subtree variable bounds (inherited by `node`'s descendants via
  `clone`) and **never** mutate `original`, ancestor models, or sibling
  subtrees in `queue`.
- **Soundness & budgets**: every incumbent continues to pass zero-tolerance
  source feasibility (`milp.feasible(original, candidate, 0, true)`) and outward
  objective rounding against `original`. Node separation shares the global
  `exact_gmi.Options` cut (`max_total_cuts`, `max_cuts_per_round`), time
  (`max_time_ns`), and node (`max_nodes`) budgets, recording node-specific
  separation passes in `Stats.node_rounds` and `Stats.node_admitted`.

## Known Limitations

- Subtree cuts are local to each node's cloned `Model`; global lifted cut pools
  and tree-wide exact MILP proof traces are not implemented.
- Checked `i128` arithmetic may fail closed with `error.Overflow` on valid
  higher-precision instances; `max_structural = 128` bounds reduced-basis
  recovery dimension.
- Exact cuts do not make the underlying floating-point LP solver complete:
  explicit `IntegralRelaxationNumericalFailure` remains part of the fail-closed
  contract when no exact-feasible incumbent can be verified at an integral node.
- CLI (`extremum solve`) keeps `exact_gmi = false` by default and does not yet
  expose a CLI flag for exact root cuts.
