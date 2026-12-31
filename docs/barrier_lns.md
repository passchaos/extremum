# Certified barrier optimization and exact primal LNS (v0.2.0)

The opt-in `extremum.barrier` and `extremum.exact_lns` APIs extend the published
v0.1.9 baseline, commit `a030f0e02dbe87c81e919cb2de33c72ced1db005`.
The dependency-free Zig implementation does not change the trusted
329-line `src/certificate.zig`. Its SHA-256 remains
`e6a37190b574c90f1937bec2c232c621dd68ddba036995639c6d581a8064f27f`.

This is a numerical solver with independently verified bounds, **not an
industrial-scale or exact-symbolic optimizer**. The measured limitations,
including slower cases, are in [V020_VERIFICATION.md](../bench/V020_VERIFICATION.md).

## 1. Conventions and representation

`Model` already stores the **normalized minimization** objective
`f(x) = x'Qx/2 + c'x + objective_offset`. Both off-diagonal entries of a symmetric
Q must be supplied to `setQuadratic`. Maximization parsing normalizes the costs
and offset; `objective_sense` is metadata, not an instruction to negate them
again. A concave source maximization problem therefore supplies a PSD Q for
the normalized problem.

- `Solution.objective`, `dual_bound`, and certificate objective/bound fields
  are normalized. `source_objective` and `source_dual_bound` restore the source
  sign. The latter is a lower bound for source minimization, an upper bound for
  source maximization.
- Rows use `lower <= sum(a_j*x_j) <= upper`; bounds can be infinite.
- `Model.cones` stores 3D Coulomb cones
  `sqrt(tangent1²+tangent2²) <= mu*normal`. There is no separate `socp.zig`.
- Arbitrary affine, higher-dimensional, standard and rotated cones are supplied
  through `barrier.Options.conic_constraints`, **not** `Model.cones`.
- `Model.solveBarrier(options)` delegates to `barrier.solve`. Existing
  `solveLp`, `solveQp`, `solveSocp`, the linear CLI, and their defaults are
  unchanged. Barrier is explicitly selected; it never silently replaces ADMM.
- Like `solveLp`, barrier solves the **continuous relaxation** of integer-tagged
  variables. Use `solveMilp` for integrality; barrier is not a MISOCP solver.

## 2. Barrier API

In signatures below, `Allocator` means `std.mem.Allocator`.

### Cone descriptions

`ConeKind = enum { second_order, rotated_second_order }`:

- `second_order`: dimension at least 2, `u[0] >= ||u[1..]||₂`.
- `rotated_second_order`: dimension at least 3,
  `u[0],u[1] >= 0`, `2*u[0]*u[1] >= sum(u[2..]²)`.

`AffineExpr` contains `terms: []const model.Term = &.{}` and
`offset: f64 = 0`. Each coordinate is an affine expression in original variables.

| `ConicConstraint` field | Type | Default |
|---|---|---|
| `kind` | `ConeKind` | `.second_order` |
| `variables` | `[]const usize` | `&.{}` |
| `scales` | `[]const f64` | `&.{}` |
| `offsets` | `[]const f64` | `&.{}` |
| `coords` | `[]const AffineExpr` | `&.{}` |

Choose **either** `variables` or `coords`. With variables,
`u[k] = scales[k]*x[variables[k]] + offsets[k]`; empty scales/offsets mean 1/0.
Nonempty scales/offsets must have the full dimension. They cannot be supplied
with `coords`. Coefficients and offsets must be finite. Repeated affine terms
are summed exactly, sorted, and coalesced; nonrepresentable coefficient sums
fail closed rather than dropping terms.

### Options and statistics

| `barrier.Options` field | Type | Default |
|---|---|---|
| `tolerance` | `f64` | `1e-8` |
| `max_iterations` | `usize` | `100` |
| `conic_constraints` | `[]const ConicConstraint` | `&.{}` |
| `regularization` | `f64` | `1e-11` |
| `clock` | `?Clock` | `null` |
| `max_time_ns` | `?u64` | `null` |

Tolerance and regularization must be finite and positive. Regularization is a
numerical KKT aid, **never** a substitute for certifying PSD curvature of the
original Q.

`Clock` has exactly `context: *anyopaque` and
`now: *const fn (*anyopaque) i128`. Without a clock, timing counters are zero
and a time budget has no effect. With one, solve checks the budget between
Newton iterations. Callbacks must not mutate the model or cone descriptions.

`Stats` is cumulative, with all fields initially zero:

- `calls, iterations, kkt_factorizations, certified, rejected_source: usize`;
- `solve_ns, verify_ns: u64`.

Public entry points (error sets are inferred by Zig):

```zig
barrier.solve(m: *const model.Model, options: Options) !Solution
barrier.solveWithStats(g: std.mem.Allocator, m: *const model.Model,
                      options: Options, stats: ?*Stats) !Solution
Model.solveBarrier(m: *const Model, options: barrier.Options) !barrier.Solution
```

### Solution and certificate

`Status = enum { optimal, iteration_limit, time_limit, numerical_limit }`.

`Solution` owns these fields:

| Field(s) | Type |
|---|---|
| `allocator` | `std.mem.Allocator` |
| `status` | `Status` |
| `x, y` | `[]f64` |
| `objective, dual_bound, source_objective, source_dual_bound` | `f64` |
| `duality_gap, primal_residual, dual_residual` | `f64` |
| `iterations` | `usize` |
| `certificate` | `?BarrierCertificate = null` |

`y[row] = y_row_lower[row] - y_row_upper[row]`.
Non-optimal results have no certificate, normalized `dual_bound = -inf`,
`duality_gap = +inf`, and an uncertified objective/iterate estimate. No
infeasibility or unboundedness status is claimed by this solver.

`BarrierCertificate` owns:

| Field(s) | Type / meaning |
|---|---|
| `allocator` | `std.mem.Allocator` |
| `source` | owned `model.Model` |
| `extra_cones` | `[]OwnedCone`, owned original-coordinate affine cones |
| `x` | `[]f64` |
| `y_row_lower, y_row_upper` | `[]f64`, one nonnegative multiplier per source row/side |
| `z_lower, z_upper` | `[]f64`, one nonnegative multiplier per source bound/side |
| `cone_duals` | `[]ConeDual`, Model cones first, then extra cones |
| `primal_objective, certified_dual_bound` | `f64`, normalized estimate and rigorous lower bound |
| `source_objective, source_dual_bound` | `f64`, source-sign versions |
| `certified_duality_gap` | `f64`, outward upper bound on `max(0, f(x)-dual_bound)` |
| `max_primal_violation, max_dual_residual` | `f64`, outward upper bounds |
| `exact_rational_certified` | `bool`, **only** reports successful checked-Rational membership of every cone dual |

The last flag is vacuously true for LPs; it **does not** assert that every
certificate computation used Rational or that the primal is exactly feasible.
An overflow in the optional Rational cone check can leave this flag false
while exact product-sum verification still certifies the cone.

`OwnedCoord = struct { terms: []model.Term, offset: f64 }`;
`OwnedCone = struct { kind: ConeKind, coords: []OwnedCoord }`;
`ConeDual = struct { kind: ConeKind, s: []f64 }`.
`OwnedCone.deinit(c: *OwnedCone, g: Allocator)` frees its coordinates.

```zig
BarrierCertificate.deinit(c: *BarrierCertificate) void
BarrierCertificate.matches(c: *const BarrierCertificate, m: *const model.Model,
                           extra: []const ConicConstraint) bool
BarrierCertificate.verify(c: *const BarrierCertificate, m: *const model.Model,
                          extra: []const ConicConstraint, tol: f64) !bool
Solution.deinit(s: *Solution) void
Solution.verify(s: *const Solution, m: *const model.Model,
                extra: []const ConicConstraint, tol: f64) !bool
verifyDualConeExactOrOutward(kind: ConeKind, s: []const f64) bool
```

`matches` authenticates the source and affine cone coefficients, not validity
of the witness. Source Model fields are bit-authenticated; affine term order
may differ when exact coalesced coefficients agree. `verify` independently
validates dimensions, finite metadata, original curvature, signs, cones, bounds,
rows, diagnostics, and objective/gap claims. It rejects malformed public source
indices before indexing. `Solution.verify` additionally authenticates its
public x/y/objective/bound/residual fields against the owned certificate.

`R` is an alias of `rational_basis.Rational`.
`Interval = struct { lo: f64, hi: f64 }` exposes:

```zig
Interval.point(v: f64) Interval
Interval.add(a: Interval, b: Interval) Interval
Interval.sub(a: Interval, b: Interval) Interval
Interval.scalePos(a: Interval, c: f64) Interval
Interval.mulScalar(a: f64, b: f64) Interval
```

Despite its name, `scalePos` also handles negative c. These are outward bounds
for valid input intervals; they do not validate arbitrary caller-supplied
reversed intervals.

## 3. Algorithm and proof boundary

The solver uses infeasible-start Mehrotra affine predictor/corrector steps,
fraction-to-boundary line searches, and Nesterov–Todd scaling for Lorentz
blocks. Rotated cones are **numerically** mapped by
`((u0+u1)/sqrt(2), (u0-u1)/sqrt(2), u2, ...)`. The certificate never trusts
that rounded transform: it verifies the original rotated cone and dual
coordinates directly.

The augmented KKT system keeps cone-dual variables rather than forming
ill-conditioned inverse NT blocks. Minimum-degree `SparseLdlt` factors are
reused for predictor/corrector solves, with two iterative-refinement passes
and bounded regularization retries. **Factorization and symbolic workspaces
are dense**, though matrices/factors use the existing CSC/CSR abstractions.
There is no multifrontal implementation or general 2x2-pivot factorization.

To prove the bound, write the Lagrangian as
`L(v) = v'Qv/2 + ell'v + C`, using nonnegative bound/row multipliers and
dual-cone multipliers. Dual membership has **zero tolerance**:

- SOC: `s0 >= 0` and `s0² - sum(s_tail²) >= 0`;
- rotated SOC: `s0,s1 >= 0` and `2*s0*s1 - sum(s_tail²) >= 0`.

Exact `certificate.Sum` product sums (and optional checked i128/i256
Rational checks) decide these inequalities. Nonfinite data fails closed.
A rounded numerical cone dual may be moved inward before constructing the
certificate, then membership is independently rechecked.

PSD curvature gives the supporting bound at the stored x:

`L(v) >= C - x'Qx/2 + (Qx + ell)'v`.

Minimizing each residual term over the original box yields a rigorous lower
bound, even when floating-point stationarity is not exactly zero. A residual
pointing toward an infinite bound cannot be discarded. On supported
positive-curvature directions the verifier instead:

1. Forms a represented `Q_red`, certifies it PSD independently, and obtains
   **the exact represented difference** `delta_j = Q_jj - Q_red_jj > 0`.
   The requested floating subtraction is not used as the proof coefficient.
2. Bounds the support residual over finite sides, or uses
   `inf_t(delta_j*t²/2 + r_j*t) = -r_j²/(2*delta_j)` on an unbounded direction.

All objective/dual/gap arithmetic is exact-sum or outward-rounded IEEE-754
arithmetic. If curvature splitting cannot be certified, no finite bound is
claimed. In particular, not every degenerate free-variable QP/LP will certify.

**Meaning of `optimal`:** original primal violations and an outward gap upper
bound are at most the requested absolute tolerance. SOC primal violation is
`max(0, ||u_tail||-u0)`; rotated primal violation includes nonnegative-head
violations and the positive raw quadratic violation
`sum(u_tail²)-2*max(0,u0)*max(0,u1)`. Row/bound violations use original units.
This is a **tolerance-qualified primal certificate**, not an exactly feasible
MILP point or an exact symbolic minimizer. The lower bound itself is rigorous,
not tolerance-inflated. Stationarity residuals are independently bounded and
charged to the bound, rather than silently rounded to zero.

## 4. Exact LNS API

`exact_lns.R = rational_basis.Rational`,
`exact_lns.Clock = exact_heuristic.Clock`, and
`exact_lns.PrimalProof = exact_heuristic.PrimalProof`.

`Neighborhood = enum { rins, dins, local_branching, guided_diving }`.

| `exact_lns.Options` field | Type | Default |
|---|---|---|
| `rins, dins, local_branching, guided_diving` | `bool` | `true` |
| `rins_max_free_vars` | `usize` | `16` |
| `rins_max_nodes` | `usize` | `32` |
| `rins_agreement_tol` | `f64` | `1e-5` |
| `dins_max_free_vars` | `usize` | `18` |
| `dins_max_nodes` | `usize` | `32` |
| `dins_radius` | `usize` | `5` |
| `local_branching_k` | `usize` | `4` |
| `local_branching_max_vars` | `usize` | `20` |
| `local_branching_max_nodes` | `usize` | `28` |
| `max_dive_steps` | `usize` | `20` |
| `max_dive_backtracks` | `usize` | `4` |
| `lp_tolerance` | `f64` | `1e-9` |
| `clock` | `?Clock` | `null` |
| `max_time_ns` | `?u64` | `null` |

`lp_tolerance` must be finite/positive and agreement tolerance finite/nonnegative.
Agreement tolerances guide search **only**; they never weaken admission.

`Stats` has zero-initialized `usize` fields
`calls, submips_solved, candidates_tested, certified, admitted, rins_hits,
dins_hits, local_branching_hits, guided_diving_hits, rejected_infeasible,
rejected_source, skipped_numerical, stopped_budget`, and zero-initialized
`u64` fields `search_ns, verify_ns`. `certified` counts returned improvements;
`admitted` is incremented by MILP integration only when it updates the incumbent.
Hit counters describe the final returned neighborhood, not every internal trial.

`Result = struct { proof: PrimalProof, neighborhood: Neighborhood }`.
`Result.verify` certifies the point, not the mutable neighborhood-label metadata.

```zig
search(g: Allocator, original_model: *const model.Model,
       node_model: *const model.Model, lp: *const model.LpSolution,
       incumbent_x: []const f64, root_lp_x: ?[]const f64,
       options: Options, stats: ?*Stats) !?Result

searchModel(g: Allocator, m: *const model.Model, lp: *const model.LpSolution,
            incumbent_x: []const f64, options: Options, stats: ?*Stats) !?Result

Result.deinit(r: *Result) void
Result.matches(r: *const Result, m: *const model.Model) bool
Result.verify(r: *const Result, m: *const model.Model) !bool

exact_heuristic.certifyPrimalPoint(g: Allocator, m: *const model.Model,
    candidate: []const f64, options: exact_heuristic.Options,
    stats: ?*exact_heuristic.Stats) !exact_heuristic.PrimalProof
```

`certifyPrimalPoint` is a public alias of the existing `certify`, not a second
acceptance implementation. A proof owns its source, binary64 `x`, exact
`x_exact: []R`, exact normalized objective, objective enclosure fields, and
strategy. See [exact_coeff_tighten_primal.md](exact_coeff_tighten_primal.md)
for the unchanged complete `PrimalProof` API.

`searchModel` supplies the same original/node model and a null root LP vector.
`search` requires an optimal LP snapshot matching the node model, compatible
original/node costs/kinds/dimensions, and finite LP/incumbent/root vectors.
It certifies the initial incumbent on the **original unpresolved model** before
using its exact objective. `null` means no certified strict improvement was found.

### Neighborhoods and execution order

- RINS fixes agreeing integers, ranks disagreements by LP distance and objective
  magnitude, and leaves a bounded selection free. It skips a neighborhood that
  makes no integer fixing.
- DINS fixes integers when both root/node LP distances from the incumbent are
  **strictly below 0.45**, ranks the rest, and adds a Hamming ball over uncertain
  0–1 variables. It runs after RINS if there was no improvement or a root LP
  vector was supplied.
- Local branching ranks binary/0–1 variables by LP disagreement and potential
  objective gain, retains a selection, and imposes
  `sum_{inc=1}(1-x_j) + sum_{inc=0}x_j <= k`.
- Guided diving runs if the earlier neighborhoods have not improved. It first
  diversifies a fractional integer, subsequently follows the incumbent within
  distance **0.85** or rounds, warm-reoptimizes LPs, and uses bounded opposite
  fixing backtracks. Fixed-integer continuous repair is a numerical candidate
  generator, not a new acceptance rule.

Rank ties are broken by variable index. An incumbent value outside a node bound
is never fixed into that node; consequently selection caps are not an absolute
dimension guarantee in such nodes. Sub-MIP node limits remain enforced.
Sub-MIPs are serial, have recursive LNS and other exact features disabled, and
return only candidate points. Non-OOM numerical failures are skipped.

Every offered candidate must pass `certifyPrimalPoint` in **both**
`certificate.Sum` and checked Rational arithmetic on all original rows,
bounds, and integrality conditions, with **zero tolerance**, and must have a
strictly smaller exact objective. The final proof is reverified and all borrowed
source/LP/incumbent/root inputs are authenticated after timing observations.
No neighborhood failure can install an uncertified incumbent or alter a bound.

### MILP integration

| New `milp.Options` field | Default |
|---|---|
| `exact_rins_dins: bool` | `false` |
| `exact_rins_dins_max_depth: usize` | `4` |
| `exact_rins_dins_frequency: usize` | `8` |
| `exact_lns_options: exact_lns.Options` | `.{}` |

`milp.Solution.exact_lns_stats: exact_lns.Stats = .{}`.
When explicitly enabled, root LNS runs after rounding/legacy initial heuristics
and can use a lightweight certified repair dive if no incumbent exists.
Shallow-node runs respect depth/serial-frequency limits, cap RINS/DINS sub-MIPs
at 18 nodes, and disable local branching/diving there. The root LP snapshot is
owned only on the opt-in path. Admission is checked again against the original
model before updating the incumbent or making it available to exact RC fixing.
When an LNS clock is supplied, MILP also owns a stable original-model snapshot
around the entire solve: even its initial/global-budget timing observations
cannot silently change the problem. Mutations detected on any clock observation
or at return produce `SourceMutated`, including first/last-observation attacks.

## 5. Ownership, errors, and limits

All returned solutions/proofs own their storage and must be deinitialized once.
Model/cone/LP inputs and clock contexts must remain alive during calls; arbitrary
reentrant allocation and concurrent mutation are not supported. Borrowed data
is snapshotted **before the first clock observation**. Returning a proof or a
null result after callback mutation fails with `SourceMutated`.
All new ownership transfers use explicit ownership guards or move an optional
owner to null; exhaustive allocation-failure tests cover full cone certificates,
sub-MIP neighborhoods, and the n=65 heap search/construction path; `PrimalProof.verify` is allocation-free for all `n`.

The following **complete inferred error sets** were extracted by Zig type
reflection; verifiers can also return `false` for an invalid claim.

| Function | Error names (without the `error.` prefix) |
|---|---|
| `barrier.solve`, `solveWithStats`, `Model.solveBarrier` | `OutOfMemory, InvalidBounds, InvalidTerm, UnrepresentableCoefficient, DimensionMismatch, SourceMutated, InvalidOptions, NumericOverflow, DimensionOverflow, InvalidMatrix, UncertifiedSolution, InfeasibleBounds, NonConvex, NotSymmetric, UncertifiedCurvature, InvalidCone, InvalidObjective, DuplicateQuadraticEntry` |
| `BarrierCertificate.verify`, `barrier.Solution.verify` | `OutOfMemory` |
| `exact_lns.search`, `searchModel` | `OutOfMemory, Overflow, InvalidBounds, InvalidTerm, UnrepresentableCoefficient, NotLinear, NonFinite, DimensionMismatch, UnrepresentableDyadic, InvalidCandidate, InvalidRational, ZeroDenominator, UnrepresentableFloat, InvalidPrimalProof, SourceMutated, InvalidOptions, InvalidSourceLp` |
| `exact_lns.Result.verify` | `Overflow, InvalidRational, ZeroDenominator` |
| `exact_heuristic.certifyPrimalPoint` | `OutOfMemory, Overflow, InvalidBounds, InvalidTerm, UnrepresentableCoefficient, NotLinear, NonFinite, DimensionMismatch, UnrepresentableDyadic, InvalidCandidate, InvalidRational, ZeroDenominator, UnrepresentableFloat, InvalidPrimalProof, SourceMutated` |

In LNS, malformed LP/incumbent/root arrays use `InvalidSourceLp`; a finite but
infeasible incumbent uses `InvalidCandidate`. The returned error sets contain
errors propagated from owned Model/proof construction as well as direct input
guards. Important intentional fail-closed outcomes:

- malformed/nonfinite inputs, invalid options/bounds/cones, and nonconvex or
  uncertifiable Q are rejected, not silently regularized into a different model;
- checked Rational overflow can reject an otherwise mathematically feasible
  LNS incumbent/candidate; no arithmetic tolerance fallback admits it;
- barrier iteration/time/numerical limits do not carry certified bounds;
- there is no homogeneous self-dual embedding, infeasibility ray, general
  nonlinear constraint support, or MIQP/MISOCP branch-and-bound integration;
- neither these proofs nor earlier MILP proofs are complete global
  branch-and-cut traces; a primal LNS proof certifies a point, not optimality;
- wall-clock budgets are observation budgets and may overshoot inside a
  factorization/sub-MIP. Default deterministic decisions do not depend on time.

## 6. Reproduction

```sh
ZIG=/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig
$ZIG build example-barrier-lns -Doptimize=ReleaseSafe
$ZIG build bench-v020 -Doptimize=ReleaseFast
python3 bench/fraction_v020.py --zig "$ZIG"
```

The independent Python Fraction oracle and public emitter are versioned in
`bench/`. Their generated inputs, executables, and raw JSONL outputs go outside
the source tree. They check original coordinates and exact binary64 values,
not Zig's proof booleans alone; compare Debug/ReleaseSafe/ReleaseFast and the
same emitter compiled against frozen v0.1.9. See the release report for counts,
reproducible hashes, fresh-cache tests, performance data, and limitations.
