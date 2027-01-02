# extremum 0.2.6

**MILP safety erratum:** do not rely on v0.1.0 (`6fa047f`) MILP results.
Independent adversarial review found an invalid cover cut from rounded sums,
a fractional LP base misclassified as integer-unbounded, and a NaN feasibility
hole. The corrective release uses exact row/cost accumulation, exact integer
membership and checked source-coordinate bounds; see the correction report in
`bench/MILP_CORRECTION.md`. Earlier passing LP/QP audit corpora did not establish
MILP correctness.

A standalone, **pure Zig 0.16.0**, CPU mathematical-programming foundation for
`project-z`. No package dependencies, C ABI, C sources, headers, or libraries.
The exported module is `extremum`; the installed executable is
`zig-out/bin/extremum`. Nothing in this package imports or modifies sibling repos.

**Maturity:** a tested v0.2 numerical solver, not an industrial replacement for
HiGHS/CBC/OSQP/Clarabel. The limitations below are part of its API contract. No
head-to-head superiority or production-scale global-proof claim is made.

## Build and run

Use the working toolchain (the `~/.local/bin/zig` shim on this host is broken):

```sh
ZIG=/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig
$ZIG build test --summary all
$ZIG build test -Doptimize=ReleaseSafe --summary all
$ZIG build -Doptimize=ReleaseSafe
./zig-out/bin/extremum --version
./zig-out/bin/extremum solve examples/linear.mps
./zig-out/bin/extremum solve examples/knapsack.lp
$ZIG build bench -Doptimize=ReleaseFast
```

The default build installs only the pure Zig CLI, not a native library. Consumers
add this package as a Zig module and import `extremum`. `build.zig.zon` has an
empty `.dependencies = .{}`. The benchmark is opt-in and performs no GPU work.

## Model API

All storage belongs to the supplied allocator. Models and returned solutions
must be `deinit`ed. No result borrows parser input. Variable and constraint IDs
are zero-based. Bounds may be infinite; coefficients must be finite. Inconsistent
finite bounds are accepted as an infeasible optimization problem.

```zig
const ex = @import("extremum");
var m = ex.Model.init(allocator);
defer m.deinit();
const x = try m.addVar(0, ex.model.inf, -3);
const y = try m.addVar(0, ex.model.inf, -2);
_ = try m.addConstraint(&.{
    .{ .variable = x, .coefficient = 1 },
    .{ .variable = y, .coefficient = 1 },
}, -ex.model.inf, 4);
_ = try m.addConstraint(&.{.{ .variable = x, .coefficient = 1 }},
    -ex.model.inf, 2);
var solution = try m.solveLp(.{});
defer solution.deinit();
// status=optimal, objective=-10, x=(2,2).
if (!solution.verify(1e-7)) return error.UnverifiedSolution;
```

Other entry points:

- `addBinary(cost)`, `addInteger(lower, upper, cost)`;
- `setObjective(costs)` for minimization;
- `setQuadratic(entries)` for **symmetric** P in `0.5 x'Px + q'x`;
- `addSecondOrderCone(normal, tangent1, tangent2, mu)` for
  `sqrt(tangent1^2 + tangent2^2) <= mu * normal`;
- `solveMilp(options)`, `solveQp(options)`, `solveSocp(options)`;
- `solveBarrier(options)` for explicitly selected certified LP/QP/SOC optimization;
- `solveLpWarm(options, &previous.proof.basis.?)`, after incremental bound changes.

MPS/LP maximization objectives are normalized to minimization internally. The
model's `objective_sense` records the source sense; solver `objective`/`best_bound`
are normalized values. The CLI restores the source objective sign for display.

`LpSolution.x/y/rc` are in original coordinates. Its owned `canonical` and `proof`
retain the transformed problem, canonical primal/dual, Farkas multiplier, or ray
for independent verification. `verify` authenticates finite original x/y/rc and
objective fields against an owned source snapshot, then checks source feasibility,
source-coordinate bound duals/Farkas/ray conditions and the canonical witness.
`verify` is LP-only and rejects a source snapshot containing quadratic terms or
second-order cones, including nonlinear metadata added after the solve.
`verifyCanonical` is explicitly canonical-only: it does not prove source equivalence
or authenticate public original-coordinate fields. The model and simplex APIs
fail with `UncertifiedSolution` rather than return an unverified claimed status.
`rc` uses original row duals; bound dual effects
are implicit in its sign. Reconstruct an original recession direction with
`solution.canonical.reconstruct(allocator, solution.proof.ray, true)`.

## Standalone exact-rational row API (v0.1.2)

`extremum.rational_basis` is a public, std-only checked-i128 foundation for
`A x + s = b`, with structural columns `0..n` and identity slack `n+i`.
It supports dense/CSR authoritative inputs, exact represented-dyadic conversion,
reduced structural-basis recovery, owned row projections and independent identity
replay. Non-dyadic values such as `1/9` have tight outward binary64 bounds;
`toF64Exact` rejects them rather than silently rounding.

```sh
$ZIG build example-rational-basis -Doptimize=ReleaseSafe
$ZIG build bench-rational-basis -Doptimize=ReleaseFast
```

The ordinary consumer in `examples/rational_basis.zig` imports only `extremum`,
checks `lambda=(1,-1/9)`, RHS `2/9`, a nonbasic coefficient `19/9`, and the replay.
See [`docs/rational_basis.md`](docs/rational_basis.md) for ownership/conventions and
[`bench/RATIONAL_BASIS_VERIFICATION.md`](bench/RATIONAL_BASIS_VERIFICATION.md) for
independent validation and payload formulas.

The standalone row API still proves only the supplied identity, not feasibility,
integrality, source equivalence, a full inverse for an arbitrary forged row, or
a complete branch-and-cut trace. Checked arithmetic may reject a representable
result after intermediate overflow; `max_structural=128` is not a total-memory or
completeness guarantee.

## Opt-in exact root GMI (v0.1.3)

`solveMilp(.{ .exact_gmi = true })` can now recover a root basis row with checked
rational arithmetic, derive a source-bound Gomory mixed-integer cut, and verify
the **actual stored binary64 row**. The default is **false**; the CLI continues
to use the default numerical solver. No C ABI or external dependency is added.

```sh
$ZIG build example-exact-gmi -Doptimize=ReleaseSafe
$ZIG build bench-exact-gmi -Doptimize=ReleaseFast
```

The public `extremum.exact_gmi` module exposes owned `Context` and `Proof`,
`context`, `compile`, and atomic `separate`. Use
`proof.verify(&context, &authoritative_model)`; `verifyStored` alone only checks
representation and does not authenticate the mathematical source.

Cuts use an exact finite-lower, one-to-one canonical map and conservatively treat
every slack as continuous. A nonrepresentable primitive row, shifted RHS,
unsupported map, or checked overflow is rejected or skipped, never rounded into
a claimed exact cut. OOM or source changes during timing observations append
none of the staged batch. Model ownership and borrowed-input lifetime rules still
apply; arbitrary reentrant allocation or concurrent mutation is unsupported.

Exact mode also tries a bounded adjacent-f64 incumbent search after numerical
fixed-integer repair fails: at most eight continuous coordinates, each at its
predecessor/current/successor. This is a heuristic, **not** a feasibility tolerance
or an exact primal solver. All returned incumbents still pass zero-tolerance
source feasibility and exact integrality, and it never weakens lower bounds.

On the synthetic K8 instance, five paired process-isolated runs reduced
**91 nodes / 0 cuts to 1 node / 8 exact cuts**. Against published v0.1.2, measured
median time fell from **377.633 to 25.940 ms** (1T option, **14.56x**) and
**284.515 to 25.958 ms** (4T option, **10.96x**). This is not a general solver
speedup or four-thread scaling claim. Exact-disabled candidate medians were
383.673/288.043 ms: a measured **1.60%/1.24% slowdown**, not a zero-regression claim.
Requested-byte peak was 2,593,136 -> 363,616 B; this is not allocator RSS.

See [API, algebra and limits](docs/exact_gmi.md) and
[qualification and benchmark evidence](bench/EXACT_GMI_VERIFICATION.md).
Explicit numerical failures remain part of the supported fail-closed contract;
no industrial-completeness or exact MILP proof-trace claim is made.

## Opt-in exact-rational dual bounds, Farkas certification & multi-round GMI (v0.1.4)

`extremum.rational_dual` adds checked `i128` exact-rational LP dual lower-bound
and Farkas infeasibility certification directly against linear `Model` instances,
with exact sense handling for both `.minimize` and `.maximize` and tight outward
binary64 enclosures. Every certification call snapshots `Model` before any
`Clock.now` callback and verifies `matches(m)` after the final callback; `verify`
replays all checks allocation-free against the live `Model`. Non-linear,
non-finite, singular, overflowed, invalid-sign, or unbounded reduced-cost inputs
fail closed.

`milp.Options` adds two default-off / backwards-compatible knobs (default
`exact_gmi = false, exact_dual_bound = false` remains bit-for-bit identical to
published v0.1.3):

- `exact_dual_bound: bool = false`: combines node/root lower bounds with
  `rational_dual.certifyLp` (recovering exact bounds when non-dyadic duals like
  `1/5` or `1/9` on unbounded variables cause floating `relaxationBound` to return
  `-inf` / `UncertifiedRelaxationBound` or fail to prune an integral branch with
  `IntegralRelaxationNumericalFailure`), and certifies infeasible node relaxations
  via `rational_dual.certifyInfeasibleLp` without ever weakening zero-tolerance
  source feasibility.
- `exact_gmi_max_rounds: usize = 1`: when `exact_gmi = true`, allows bounded
  multi-round root cut-and-resolve loops stopping cleanly on no violated cuts,
  infeasibility, integrality, or round/cut/time/node budgets.

```sh
$ZIG build example-rational-dual -Doptimize=ReleaseSafe
$ZIG build bench-v014 -Doptimize=ReleaseFast
```

On the rank-2 steep triangle (`Tri14`), multi-round exact GMI (`4` max rounds)
closes the root in **2 rounds / 1 node / 0.232 ms** vs **1 round / 3 nodes /
0.378 ms** and **off / 7 nodes / 0.578 ms**. On K8 (5 process-isolated
alternating runs), default-off matches published v0.1.3 (`91` nodes, `0` cuts,
`2,593,136 B` requested peak; `379.029 ms` 1T / `285.896 ms` 4T vs v0.1.3
`384.457 ms` / `287.449 ms`), and `exact_gmi = true` (`exact_gmi_max_rounds = 1`)
runs in **19.830 ms (1T)** / **19.806 ms (4T)** (`1` node, `8` cuts). Honest overhead
disclosure: enabling `exact_dual_bound = true` or multi-round exact GMI is
**slower** when floating duals already suffice (`K8 exact_dual only`: `408.633 ms`
vs `371.551 ms`; `Sched4`: `22.719 ms` off -> `26.808 ms` exact dual, `31.195 ms`
1-round GMI, `40.021 ms` 3-round GMI).

See [`docs/rational_dual.md`](docs/rational_dual.md) and
[`bench/V014_VERIFICATION.md`](bench/V014_VERIFICATION.md).

## Checked exact-rational FBBT presolve, branching rules & subtree node GMI (v0.1.5)

`extremum.rational_presolve` adds checked `i128` iterative feasibility-based
bound tightening (FBBT) directly over linear `Model` instances:

- Integer/binary bounds tighten strictly inward (`ceilInt` / `floorInt` +
  `[0, 1]` intersection for `.binary`), while continuous bounds tighten strictly
  outward (`bounds().lower` / `bounds().upper`) so **zero** feasible points in
  `P` or `P_I` are ever excluded.
- Exact cross-multiplied (`i256`) bound contradictions (`lo > hi`) certify
  infeasibility early (attaching a replayable `rational_dual.FarkasCertificate`
  whenever representable in `i128`), while `i128` overflows or unrepresentable
  dyadics skip cleanly (`overflow_skips`) without corrupting proved bounds.
- Every call snapshots `Model` before `Clock.now` callbacks, verifies
  `matches(m)` after the final callback (`error.SourceMutated`), and rolls back
  with zero mutation on OOM in `tightenInPlace`.

`milp.Options` adds three backwards-compatible, default-unchanged capabilities
(default mode remains **100% bit-for-bit identical** to published v0.1.4
`750efdca`):

- `exact_presolve: bool = false`: runs checked exact-rational FBBT at the MILP
  root (certifying early infeasibility in `0` relaxation nodes or tightening
  root bounds before cover/LP/cut passes).
- `branching: milp.BranchingRule = .most_fractional`: adds deterministic
  directional `.pseudocost` and `.reliability` product-score branching with
  lowest-index tie-breaking and identical `threads = 1` / `threads = 4` outputs.
- `exact_gmi_node_max_depth: usize = 0` (`exact_gmi_node_max_rounds: usize = 1`):
  when `exact_gmi = true` and `exact_gmi_node_max_depth > 0`, separates bounded
  exact-GMI cuts on `node.m` up to `exact_gmi_node_max_depth`, strictly isolated
  to that node's subtree without ever leaking into sibling subtrees or weakening
  zero-tolerance source feasibility.

```sh
$ZIG build example-rational-presolve -Doptimize=ReleaseSafe
$ZIG build bench-v015 -Doptimize=ReleaseFast
```

On the 4–16-task binary DAG-scheduling MILPs (`DagSched4`..`DagSched16`),
`exact_presolve = true` tightens `24..150` bounds and speeds up `DagSched12` by
**4.30x** (`260.758 -> 60.592 ms`, `221 -> 55` nodes) and `DagSched16` by
**3.80x** (`874.200 -> 229.768 ms`, `377 -> 147` nodes), while `.pseudocost` /
`.reliability` speed up `DagSched16` by **8.66x / 6.29x** (`377 -> 23 / 43`
nodes) and `K8` (without exact GMI) by **2.19x / 1.76x** (`91 -> 23 / 39`
nodes). Honest disclosure: `exact_presolve` is neutral (`+0.17..+0.66 ms`) on
`K8` and `Sched4` where big-M constraints prevent FBBT propagation, and subtree
`exact_gmi_node_max_depth = 2` can be slower when node cuts enlarge LPs without
pruning (`Sched4 nodeGMI(d=2)`: `22.809 -> 60.228 ms`). See
[`docs/rational_presolve.md`](docs/rational_presolve.md) and
[`bench/V015_VERIFICATION.md`](bench/V015_VERIFICATION.md).

## Checked exact-rational 0–1 knapsack cover cuts & 0–1 binary probing (v0.1.6)

`extremum.exact_cover` replaces the retired v0.1.0 floating-point cover heuristic
with provably sound checked `i128` / `i256` exact-rational 0–1 knapsack cover cuts
and sequential cover lifting (`CoverProof.verify`), while `extremum.rational_presolve`
adds opt-in exact-rational 0–1 binary probing (`probe_binary = false` /
`milp.Options.exact_probe = false`). All new v0.1.6 flags default to `false`
(**100% bit-for-bit identical** default mode vs published v0.1.5 `fc205e56`):

- `exact_cover: bool = false` (`exact_cover_max_rounds: usize = 2`): converts
  bounded linear `<=` and `>=` rows (complementing negative-coefficient binaries
  `y_i = 1 - x_j` and relaxing bounded non-binary variables in exact `Rational`)
  into exact 0–1 knapsacks, separates minimal covers (`sum_{i in C} w_i > c` in
  `i256`), optionally lifts non-cover variables sequentially via exact 0–1
  knapsack optimization, and verifies every stored binary64 cut via
  `CoverProof.verify` before atomic batch admission.
- `exact_probe: bool = false` (`rational_presolve.Options.probe_binary: bool = false`):
  tentatively fixes binary variables to `0` and `1` and runs bounded exact-rational
  FBBT — fixing `x_j` on one-sided contradictions, certifying `.infeasible` when
  both branches contradict, and intersecting tightened bounds across both branches
  (`[min(lo_0, lo_1), max(hi_0, hi_1)]` with inward integer / outward continuous
  rounding so **zero** feasible points are ever excluded).
- v0.1.6 also widens `recordContinuousNeighbors` to cover `exact_presolve`,
  `exact_probe`, and `exact_cover` even when `exact_gmi = false`, and updates
  `.reliability` branching to check **pre-observation** `< options.reliability`
  (so `reliability = 1` probes unobserved candidates cleanly while preserving
  `1T == 4T` determinism).

```sh
$ZIG build example-exact-cover -Doptimize=ReleaseSafe
$ZIG build bench-v016 -Doptimize=ReleaseFast
```

On `ConfPack16`, `exact_probe` fixes 4 conflict binaries (`134.372 -> 50.639 ms`,
**2.65x**), and `exact_probe + exact_cover` closes the instance at the root node
(`134.372 -> 3.939 ms`, **34.11x**, `299 -> 1` node). On `GAP3x10`, lifted
`exact_cover` cuts nodes from `377 -> 195` (`557.222 -> 364.149 ms` vs no-cuts),
and `cov+probe+rel(1)` speeds up solve time by **2.75x** (`421.124 -> 153.007 ms`,
`285 -> 95` nodes); on `DagSched16`, `exact_probe` tightens `48` additional
branch-union bounds beyond plain FBBT (`230.569 -> 192.365 ms`, `147 -> 117`
nodes) and `probe+cov+rel(1)` reaches **8.16x** (`878.524 -> 107.678 ms`,
`377 -> 39` nodes). Honest disclosure: standalone `exact_cover` can increase LP
degeneracy and solve time on dense multi-knapsacks (`Knap18`: `375.054 -> 885.324 ms`;
`Knap24`: `144.916 -> 357.697 ms`, though `Knap24 cov+probe+rel(1)` improves to
`125.509 ms` / `93` nodes) and adds `+4.9%..+8.1%` root overhead on big-M `K8`.
See [`docs/exact_cover.md`](docs/exact_cover.md),
[`docs/rational_presolve.md`](docs/rational_presolve.md), and
[`bench/V016_VERIFICATION.md`](bench/V016_VERIFICATION.md).

## Checked exact-rational reduced-cost fixing & 1-row MIR / c-MIR cuts (v0.1.7)

`extremum.exact_rc_fix` and `extremum.exact_mir` add two complementary checked
`i128` / `i256` exact-rational MILP engines, both strictly opt-in (`default = false`)
so default mode stays **100% bit-for-bit identical** to published v0.1.6
(`f4fddaee`):

- **Checked exact-rational reduced-cost variable fixing (`extremum.exact_rc_fix`,
  `milp.Options.exact_rc_fix: bool = false`, `exact_rc_fix_max_depth: usize = 4`)**:
  combines a verified `rational_dual.DualBound` (`z_D`, exact reduced costs
  `r_j = rc[j]` in normalized minimization form) with a zero-tolerance verified
  integer-feasible incumbent `x_incumbent` (exact objective `z_U`). Whenever
  `r_j > 0`, `u_j` tightens inward to `min(u_j, floor(l_j + (z_U - z_D) / r_j))`;
  whenever `r_j < 0`, `l_j` tightens inward to `max(l_j, ceil(u_j - (z_U - z_D) / (-r_j)))`
  (including half-infinite integer bounds `[l_j, +inf)` and `(-inf, u_j]`).
  Uses **strict** `>` excess (`z_D + |r_j| * step > z_U` in `i256`), so equal-optimum
  ties (`== z_U`) are **never** excluded. Self-contained `RcFixProof.verify`
  re-checks `DualBound.verify`, zero-tolerance incumbent feasibility, subtree
  restriction, and every tightened bound independently.
- **Checked exact-rational 1-row MIR / c-MIR cuts (`extremum.exact_mir`,
  `milp.Options.exact_mir: bool = false`, `exact_mir_max_rounds: usize = 2`,
  `exact_mir_node_max_depth: usize = 0`)**: shifts bounded continuous, general
  integer, and binary variables on any finite `<=` or `>=` row to non-negative
  deviations (`x_j - eff_lo_j >= 0` or `eff_hi_j - x_j >= 0`, cleanly skipping rows
  with unbounded active variables), scales by positive rational c-MIR divisors
  `delta > 0` chosen from distinct `|a_k|` of integer variables, applies exact
  Marchand-Wolsey MIR in `Rational` (`floor(alpha_j) + max(0, (f_j - f_0)/(1 - f_0))`
  on integers, `0` on `alpha_j >= 0` continuous, `alpha_j / (1 - f_0)` on `alpha_j < 0`
  continuous, RHS `floor(beta)`), clears denominators via exact LCM/GCD to
  primitive `i128` / lossless `f64` form without ever dropping tiny coefficients,
  and verifies every step in `MirProof.verify`.

```sh
$ZIG build example-exact-mir -Doptimize=ReleaseSafe
$ZIG build bench-v017 -Doptimize=ReleaseFast
```

On `LotSize16` (where default `mixedCuts` generates `0` cuts due to continuous
inventory variables), root `exact_mir` cuts nodes from `351 -> 105` (`820.730 ->
501.084 ms`, **1.64x**) and `mir(d2)+rc_fix+rel` reaches **1.76x** (`820.730 ->
465.385 ms`, `351 -> 40` nodes, **8.78x** fewer nodes). On `GAP3x10`, standalone
`exact_rc_fix` fixes `29` binary variables and speeds up solve time by **1.69x**
(`422.573 -> 250.001 ms`, `285 -> 172` nodes); on `RcPack22`, `exact_rc_fix` fixes
`40` variables (`49.710 -> 45.651 ms`) and `rc_fix+cover+mir` cuts `111 -> 25`
nodes (`37.289 ms`, **1.33x**); on `DagSched16`, `pre+mir+rc_fix+rel` speeds up
solve time by **3.11x** (`883.071 -> 283.500 ms`, `377 -> 77` nodes). Honest
disclosure: standalone `exact_mir` without `exact_presolve` or pseudocost/reliability
branching can be slower when unpresolved big-M bounds or LP degeneracy shift
`.most_fractional` tie-breaking (`DagSched16 exact_mir`: `883.071 -> 1838.272 ms`;
`GAP3x10 exact_mir`: `422.573 -> 687.444 ms`; `K8 exact_mir`: `379.782 -> 510.224 ms`).
See [`docs/exact_mir_rc_fix.md`](docs/exact_mir_rc_fix.md) and
[`bench/V017_VERIFICATION.md`](bench/V017_VERIFICATION.md).

## Checked exact-rational 0–1 coefficient tightening & zero-tolerance certified primal heuristics (v0.1.8)

`extremum.exact_coeff_tighten` and `extremum.exact_heuristic` add two opt-in
(`default = false`) checked `i128` / `i256` exact-rational MILP engines closing
the two highest-leverage gaps surfaced by v0.1.7 benchmarks, while preserving
**100% bit-for-bit default-off parity** vs published v0.1.7 (`7aae97cb`):

- **Checked exact-rational 0–1 coefficient tightening (`extremum.exact_coeff_tighten`,
  `milp.Options.exact_coeff_tighten: bool = false`)**: computes the exact finite
  upper row activity `U_row` in checked `Rational` on `<=` / `>=` rows (failing
  closed on unbounded activities). For any binary or `0–1` integer variable
  `x_j in {0, 1}` with `a_j > 0` and `U_row - a_j < b`, tightens in-place to
  `a_j' = U_row - b` and `b' = U_row - a_j` (and symmetrically for `a_j < 0`
  when `U_row + a_j < b`, tightening `a_j' = a_j + (b - (U_row + a_j))` while
  keeping `b`). Every tightened row is backed by a self-contained
  `CoeffTightenProof` (`verify`, `matches`, `deinit`) proving algebraic validity
  on **both** `x_j = 0` and `x_j = 1` for all feasible continuous/integer values,
  lossless binary64 round-trip with zero dropped terms, pre-callback snapshot +
  `Clock.now` immutability (`error.SourceMutated`), and OOM-atomic rollback.
- **Zero-tolerance certified primal heuristics (`extremum.exact_heuristic`,
  `milp.Options.exact_primal_heuristic: bool = false`,
  `exact_heuristic_max_depth: usize = 1`)**: runs deterministic lock-guided
  exact rounding, constraint-repair diving (solving a compact continuous-only
  residual LP when integers are fixed on mixed-integer models), and bounded
  deterministic RINS / local-branching neighborhood polish. Every admitted
  candidate passes **dual zero-tolerance verification** (both exact
  `certificate.Sum` AND exact `Rational` feasibility on every original row, bound,
  and integrality condition) via a self-contained `PrimalProof` (`verify`,
  `matches`, `deinit`) before updating the incumbent or unlocking root
  `exact_rc_fix`. No candidate with even a `1-ULP` violation is ever admitted.

```sh
$ZIG build example-exact-primal -Doptimize=ReleaseSafe
$ZIG build bench-v018 -Doptimize=ReleaseFast
```

On loose big-M facility location (`BigMFac14`), standalone `exact_coeff_tighten`
tightens all `14/14` big-M rows in-place and cuts solve time by **7.29x**
(`376.666 -> 51.684 ms`, `595 -> 67` nodes; `ct+heur+rc_fix`: `66.330 ms`, `55`
nodes, `12` RC-fixed). On standard v0.1.7 `LotSize16`, `exact_coeff_tighten`
alone tightens `29` flow-cover rows (`39` coefficients) in-place with zero extra
LP rows (`817.951 -> 295.812 ms`, `351 -> 83` nodes, **2.77x**), `ct + heur`
reaches `239.156 ms` (`69` nodes, **3.42x**), and `ct+heur+rc+rel` reaches
**`150.243 ms` / `25` nodes** (**5.44x** vs default, **3.09x** faster than
v0.1.7's best `463.542 ms`, **14.04x** fewer nodes). On `GAP3x10`,
`heur + exact_rc_fix` improves on v0.1.7's `exact_rc_fix` (`249.372 -> 220.956 ms`,
**1.91x** vs default); on `K8`, `exact_primal_heuristic` improves `374.522 ->
337.161 ms` (**1.11x**). Honest disclosure: on `DagSched16`, adding
`exact_coeff_tighten` on top of `pre+mir+rc+rel` slightly increases solve time
(`281.451 -> 302.935 ms`, `77 -> 101` nodes) because tightening all `14` big-M
rows shifts 1 MIR cut; on tiny `CapExp14` (`13.782 ms` base), `heur+rc+mir`
reduces nodes `21 -> 10` and unlocks `6` RC fixes at a `36.447 ms` wall-time
cost. See [`docs/exact_coeff_tighten_primal.md`](docs/exact_coeff_tighten_primal.md)
and [`bench/V018_VERIFICATION.md`](bench/V018_VERIFICATION.md).

## Checked exact-rational 0–1 conflict graph, clique cuts & implied bounds (v0.1.9)

`extremum.exact_conflict` and `extremum.exact_implied_bounds` add two orthogonal,
opt-in (`default = false`) checked `i128` / `i256` exact-rational MILP engines,
preserving **100% bit-for-bit default-off parity** vs published v0.1.8 (`306ecb00`):

- **Checked exact-rational 0–1 conflict graph, clique cuts & node propagation
  (`extremum.exact_conflict`, `milp.Options.exact_conflict_clique: bool = false`,
  `exact_conflict_max_rounds: usize = 2`)**: deduces pairwise binary literal
  conflicts `val(a, x) + val(b, x) <= 1` (`l in {x_j, 1 - x_j}`) and unary fixings
  strictly from checked exact row lower activities (`EdgeOrigin.row`, failing closed
  on unbounded activities) and bounded exact FBBT probing chains (`EdgeOrigin.probe`),
  with every edge backed by a replayable `ConflictEdgeProof`. Separates violated
  conflict-clique cuts `sum_{l in Q} val(l, x) <= 1` (`|Q| >= 3`) via deterministic
  bounded Bron-Kerbosch + greedy search with self-contained `CliqueProof.verify`
  re-checking all `|Q|*(|Q|-1)/2` pairwise edges in exact `Rational`, and propagates
  proven implications inside B&B nodes with zero tolerance (`propagateNode`).
- **Checked exact-rational implied / variable bounds (`extremum.exact_implied_bounds`,
  `milp.Options.exact_implied_bounds: bool = false`,
  `exact_implied_bounds_max_rounds: usize = 2`)**: deduces binary-conditional
  upper/lower bounds `x_k <= b_0 + (b_1 - b_0) x_j` and `x_k >= b_0 + (b_1 - b_0) x_j`
  from finite model rows in exact `Rational`, clears denominators via exact LCM/GCD
  to primitive `i128` integers (`gcd == 1`) with lossless binary64 round-trip and
  self-contained `ImpliedBoundProof.verify`, tightens global/node bounds (inward
  exact integers / outward binary64 continuous bounds), and separates violated
  disaggregated VUB/VLB cuts on mixed-integer relaxations.

```sh
$ZIG build example-exact-conflict -Doptimize=ReleaseSafe
$ZIG build bench-v019 -Doptimize=ReleaseFast
```

On `MaxIndSet24`, `exact_conflict_clique` discovers `72` conflict edges, separates
`14` clique cuts, propagates `19` node fixings/cutoffs, and speeds up solve time by
**16.52x** (`1058.762 -> 64.107 ms`, `231 -> 7` nodes, **33.0x** fewer nodes); on
`ConfPack20`, `exact_conflict_clique` propagates `570` node fixings (`1124.772 ->
943.087 ms`, **1.19x**) and `cg+cover+rc_fix` reaches **2.82x** (`398.467 ms`, `195`
nodes); on `K8`, `exact_conflict_clique` speeds up solve time by **1.20x** (`374.530 ->
313.171 ms`, `87 -> 71` nodes). On multi-commodity network design (`NetDes24`),
where tight aggregate capacities `sum_c q_{i,c} <= (sum_c u_{i,c}) y_i` prevent 1-row
`exact_coeff_tighten` from tightening anything (`456.580 ms`, `243` nodes),
`exact_implied_bounds` disaggregates all `48` individual VUBs, adds `17` cuts, and
cuts nodes `243 -> 135` (`451.141 -> 343.688 ms`, **1.31x**); on standalone
`LotSize16` and `BigMFac14`, `exact_implied_bounds` reaches **3.75x** (`822.625 ->
219.329 ms`, `351 -> 51` nodes) and **4.03x** (`381.893 -> 94.801 ms`, `595 -> 95`
nodes). Honest disclosure: on `GAP3x10` (where SOS1 rows already encode 3-cliques),
standalone `exact_conflict_clique` (`429.580 ms`) and `exact_implied_bounds`
(`434.185 ms`) are `~1–2%` slower than default (`425.733 ms`); on `K8`,
`exact_implied_bounds` adds `7` topological cuts without reducing nodes (`374.530 ->
503.173 ms`, `0.74x`). See [`docs/exact_conflict_implied_bounds.md`](docs/exact_conflict_implied_bounds.md)
and [`bench/V019_VERIFICATION.md`](bench/V019_VERIFICATION.md).

## Certified barrier optimization & exact primal LNS (v0.2.0)

Two explicitly selected APIs extend the v0.1.9 baseline without changing the
trusted exact certificate kernel, legacy LP/ADMM defaults, or default-off MILP
decisions:

- **`extremum.barrier` / `Model.solveBarrier`**: infeasible-start Mehrotra
  predictor/corrector LP and convex QP optimization with Nesterov–Todd scaling
  for ordinary and rotated second-order cones. Box/ranged/equality constraints,
  sparse symmetric PSD Q, 3D Model cones, and arbitrary affine higher-dimensional
  `Options.conic_constraints` are supported. `optimal` requires an independently
  verified `BarrierCertificate`: original-Hessian PSD, outward primal feasibility,
  zero-tolerance exact dual-cone membership, and an outward Lagrangian lower bound
  and gap. Residuals are charged at finite bounds or certified retained curvature,
  not rounded to zero. Primal feasibility is **tolerance-qualified**; this is not
  a zero-tolerance MILP admission path.
- **`extremum.exact_lns` / `milp.Options.exact_rins_dins = true`** (default
  `false`): deterministic bounded RINS, distance-induced neighborhoods, binary
  local branching, and incumbent-guided LP diving. Every offered improvement
  passes `exact_heuristic.certifyPrimalPoint` on the original unpresolved model
  in both exact product-sum and checked Rational arithmetic, with **zero**
  feasibility/integrality tolerance. Owned proofs, callback authentication,
  shallow-node budgets, and serial sub-MIPs preserve deterministic admission.

Normalized objective/bound fields are minimization values; barrier's
`source_objective` / `source_dual_bound` restore maximization signs. Existing
`solveQp` / `solveSocp` remain ADMM; integer tags in barrier mean the continuous
relaxation, not MIQP/MISOCP solving.

```sh
$ZIG build example-barrier-lns -Doptimize=ReleaseSafe
$ZIG build bench-v020 -Doptimize=ReleaseFast
python3 bench/fraction_v020.py --zig "$ZIG"
```

**Performance limits are intentional disclosures:** factorization uses dense
workspaces and compressed sparse factors, not a multifrontal implementation.
The paired fixtures include certification overhead absent from legacy ADMM;
barrier can be slower despite fewer iterations. On the measured MILPs, LNS
increased runtime without reducing branch-and-bound nodes, even when it found
a certified incumbent. No industrial-solver superiority is claimed.
See [the exact API/proof contract](docs/barrier_lns.md) and
[qualification and paired timings](bench/V020_VERIFICATION.md).

## Sparse AMD/$LDL^T$ KKT & certified HSD infeasibility/unboundedness (v0.2.1)

Directly closes the two architectural limitations disclosed in v0.2.0 while preserving
`src/certificate.zig` strictly untouched (`329` lines) and identical public `barrier`
error sets:

- **Sparse fill-reducing ordering + sparse regularized $LDL^T$ (`extremum.sparse_ldl`,
  `barrier.Options.kkt_solver: enum { auto, dense, sparse_ldl } = .auto`)**:
  deterministic quotient-graph AMD ordering, single-shot symbolic elimination tree
  (`etree`) and CSC pattern analysis reused across all Mehrotra/NT/HSD iterations, and
  allocation-free up-looking sparse regularized $LDL^T$ factorization + iterative
  refinement with zero dense $O((n+m)^2)$ KKT workspaces.
- **Certified Homogeneous Self-Dual (HSD) embedding (`barrier.Options.hsd: enum { auto, always, off } = .auto`)**:
  automatically certifies **primal infeasibility** (`InfeasibilityCertificate`, zero-tolerance
  Farkas separator `sup_{x in [l,u]} (r_ray^T x + beta_ray) <= certified_separator < 0`
  with exact dual-cone membership) and **primal unboundedness** (`UnboundednessCertificate`,
  zero-tolerance `Q d = 0`, exact box/row/conic recession `A_c d in K_c`, strict
  `c^T d <= certified_slope < 0`, plus a Phase-I primal-feasible `witness_x` so
  primal+dual infeasible models are always certified `.infeasible`, never `.unbounded`).

```sh
$ZIG build example-sparse-barrier-hsd -Doptimize=ReleaseSafe
$ZIG build bench-v021 -Doptimize=ReleaseFast
python3 bench/fraction_v021.py --zig "$ZIG"
```

On paired interleaved ReleaseFast CPU benchmarks (including full certificate verification),
`sparse_ldl` speeds up `SparseQP64` by **1.30x** (`1.859 -> 1.432 ms`, 1 iter),
`SparseQP256` by **1.59x** (`9.145 -> 5.738 ms`, 1 iter), `SparseBoxQP256` by **3.50x**
(`28.761 -> 8.211 ms`, 6 iters), `SparseLP512` by **6.90x** (`119.413 -> 17.297 ms`,
9 iters), `FrictionSOC12` by **2.69x** (`2.635 -> 0.979 ms`, 6 iters), and
`FrictionSOC64` by **5.63x** (`30.055 -> 5.337 ms`, 6 iters). Independent Python
`Fraction` verification across 256 LP/QP/SOC/rotated-SOC models (`512` records/mode)
passed with **0** violations, **768/768 (100%)** 1-ULP forgery rejections, and bit-exact
canonical digests across Debug, ReleaseSafe, and ReleaseFast.
See [`docs/sparse_ldl_hsd.md`](docs/sparse_ldl_hsd.md) and
[`bench/V021_VERIFICATION.md`](bench/V021_VERIFICATION.md).

## Certified LP crossover & supernodal sparse $LDL^T$ optimization (v0.2.2)

Extends v0.2.1's sparse AMD/$LDL^T$ + HSD barrier solver with exact vertex recovery and
supernodal-fused sparse factorization while keeping `src/certificate.zig` strictly
untouched (`329` lines), `.dependencies = .{}`, zero C/FFI, and v0.2.1's `barrier.solve`
defaults and error sets unchanged:

- **Certified Interior-Point-to-Exact-Simplex LP Crossover (`extremum.crossover`,
  `crossover.crossoverFromBarrier`, `crossover.crossoverFromPoint`,
  `barrier.solveLpWithCrossover`)**:
  classifies canonical columns into `basic`, `nonbasic_at_bound`, and `superbasic` via
  primal-dual complementarity, builds a full-rank basis using a fully sparse
  threshold-Markowitz LU (`SparseFactor`, zero $O(m^2)$ dense factor storage), executes
  objective-preserving primal and dual push phases followed by sparse revised simplex
  cleanup, and emits a genuine full-rank basic vertex (`BasisCertificate`) + exact
  `model.LpSolution` independently verified by untouched `src/certificate.zig` with `0`
  violations. Strictly rejects quadratic/conic models (`error.NotLinear`), mismatched
  certificates (`error.ModelMismatch`), and transient `Clock.now` source mutations
  (`error.SourceMutated`).
- **Supernodal-Fused Sparse $LDL^T$ Numeric Optimization (`extremum.sparse_ldl`)**:
  adds iterative `etree` postordering for AMD, precomputed CSR row-wise reach
  (`l_row_ptr`, `l_row_col`), fundamental supernode detection (`sn_ptr`, `sn_end`),
  4-column/2-column fused panel updates, 4× unrolled scalar inner loops, and zero-copy
  buffer-swapping iterative refinement while preserving 100% of v0.2.1's subnormal-pivot
  `!isFinite(1.0 / d_k)` fail-closed guard and zero per-call heap allocations.

```sh
$ZIG build example-lp-crossover -Doptimize=ReleaseSafe
$ZIG build bench-v022 -Doptimize=ReleaseFast
python3 bench/fraction_v022.py --zig "$ZIG"
```

On paired interleaved ReleaseFast CPU benchmarks (including full certificate verification):
- **Sparse $LDL^T$ vs dense KKT**: `SparseBoxQP256` **3.47x**, `FrictionSOC64` **5.45x**,
  `SparseLP512` **6.71x**, and `SparseLP1024` **11.22x** (`400.359 -> 35.679 ms`).
- **Supernodal v0.2.2 vs v0.2.1 `sparse_ldl` numeric factor**: **1.53x** on `Grid40x40`
  (`6.577 -> 4.311 ms`), **1.39x** on `Grid64x64` (`15.766 -> 11.352 ms`), and **1.43x**
  on coupled `SQD(768+384)` (`5.319 -> 3.726 ms`), with **1.05x–1.12x** faster `solveRefined`.
- **Certified Barrier+Crossover vs Standalone Revised Simplex** (honest scaling):
  standalone simplex wins on tiny LPs (`SmallLP16`: `0.470 ms` vs `0.834 ms`, **0.56x**),
  while Barrier+Crossover wins from `n >= 64` onward: `SparseLP64` **1.13x**,
  `SparseLP128` **3.75x**, `SparseLP256` **11.39x**, and `SparseLP512` **38.66x**
  (`1713.420 -> 44.315 ms`, zero cold fallback, exact `certificate.zig` verified vertex).

Independent Python `Fraction` verification (`bench/fraction_v022.py`) across **220**
diverse LP models (standard/ranged, multiple-optima faces, degenerate, free/fixed/shifted,
infeasible, unbounded, primal+dual infeasible, and sparse `n=100..512`) passed with **0**
violations, **148/148** exact rational full-rank vertex proofs (`100%` warm crossover,
`0` cold fallbacks on optimal models), **44/44** zero-tolerance Farkas proofs, **28/28**
zero-tolerance unbounded ray proofs, **400/400** forgery rejections, and bit-exact
canonical digests across Debug, ReleaseSafe, and ReleaseFast.
See [`docs/crossover_sparse_opt.md`](docs/crossover_sparse_opt.md) and
[`bench/V022_VERIFICATION.md`](bench/V022_VERIFICATION.md).

## Certified sparse Dual Simplex (BFRT+DSE) & opt-in MILP warm re-optimization (v0.2.3)

Adds the core LP/MILP re-optimization engine directly in pure zero-dependency Zig
while keeping `src/certificate.zig` strictly untouched (`329` lines), `.dependencies = .{}`,
zero C/FFI, and default `milp.Options{}` unchanged:

- **Certified Sparse Dual Simplex with BFRT & Dual Steepest-Edge (`extremum.dual_simplex`,
  `dual_simplex.solveLp`, `dual_simplex.reoptimizeFromBasis`,
  `dual_simplex.reoptimizeWithAddedBoundsAndCuts`)**:
  solves general bounded LPs (`l_j <= x_j <= u_j`, free/fixed/ranged rows, degenerate,
  infeasible, unbounded, primal+dual infeasible) using sparse threshold-Markowitz LU
  with implicit logicals + product-form sparse eta updates (zero dense $O(m^2)$
  factor allocation), Harris two-pass + Bound-Flipping Ratio Test (BFRT), Dual
  Steepest-Edge (DSE) pricing with periodic Bland fallback, sticky per-`Clock.now`
  `ClockGuard` mutation rejection (`error.SourceMutated`), and `Solution.verify(&m, tol)`
  authenticating exact canonical equality, untouched `src/certificate.zig` LP
  verification, and full-rank `BasisCertificate` + `BoundedBasis` (plus exact Farkas /
  recession ray proofs). Frozen v5 replaces heuristic rank/contraction gates with a
  **Banach verified inverse** (`rho >= ||I - B_scaled R_scaled||_1`, `rho <= 0.5`),
  exact 4352-bit residuals, and rigorous worst-case true-dual/reduced-cost intervals.
  Rank is mathematically proved; optimality checks still use the specified numerical
  tolerance. Approximate inverse columns are streamed, not stored in a dense matrix.
- **Opt-In Warm-Start MILP Engine (`milp.Options.use_barrier_crossover_root = false`,
  `milp.Options.use_sparse_dual_reopt = false`)**:
  solves the root relaxation with v0.2.2 Barrier+Crossover and re-optimizes B&B child
  subproblems and post-cut relaxations from the parent `BoundedBasis` via warm sparse
  Dual Simplex with deterministic fail-closed fallback, preserving all exact-rational
  cuts, dual bounds, `ClockGuard`, and multi-threaded determinism.

```sh
$ZIG build example-dual-simplex-warmstart -Doptimize=ReleaseSafe
$ZIG build bench-v023 -Doptimize=ReleaseFast
python3 bench/fraction_v023.py --zig "$ZIG"
```

On paired interleaved ReleaseFast CPU benchmarks (5 repeats, full `certificate.zig` +
Banach verified inverse and rigorous dual/reduced-cost enclosures on every solve):
- **Cold Sparse Dual Simplex vs Primal Revised Simplex**: `SmallLP16` **0.63x**
  *(tiny-model verification overhead)*, `SparseLP64` **1.64x**, `SparseLP128` **5.33x**,
  `SparseLP256` **15.77x**, and `SparseLP512` **53.19x** (`1715.618 -> 32.256 ms`,
  `299` pivots, `202` BFRT flips, zero cold fallback).
- **Warm-Start Re-Optimization (+2 bound tightenings, +2 violated cuts from Crossover
  basis)**: solves `SparseLP128/256/512` in **5 dual pivots** (`dual_feas = 1`, `p1 = 0`)
  vs `82/168/338` cold dual pivots (**16.4x–67.6x** fewer pivots) and `129/258/516` cold
  primal iterations (**5.39x / 16.59x / 57.15x** faster than cold primal; **1.01x /
  1.04x / 1.08x** end-to-end wall speedup over cold dual, limited by the shared
  dense canonical certificate and verified-inverse floor).
- **Opt-In MILP vs Baseline MILP**: small models lose (`RootOnlyMILP6`:
  `1.663 -> 1.812 ms`, **0.92x**; `TinyMILP8`: `5.409 -> 6.365 ms`, **0.85x**;
  `SmallMILP16`: `32.560 -> 35.387 ms`, **0.92x**). Sparse wins scale from
  `SparseMILP80` **1.05x**, `SparseMILP160` **1.44x**, to `SparseMILP256` **2.02x**
  (`993.192 -> 492.074 ms`, 35 nodes, 39/39 warm dual-feasible, 67 dual pivots).

The new mathematical certificate is not free: relative to archived v4 medians,
512 cold/warm runs cost about **29%/34%** more and 256 MILP about **9%** more.
These are honest local CPU fixtures, not industrial-solver superiority claims.

Independent Python `Fraction` verification (`bench/fraction_v023.py`) passes **302**
cases: 189 cold LPs, 68 warm chains producing 124 bound/cut steps, 24 MILPs with
brute-force and `1T == 2T` checks, plus **21** explicit algebra attacks/live admissions.
It reports **0** violations/fallbacks, **2,153/2,153** forgery rejections, exact
Gaussian-elimination full-rank checks on both bases, numerical KKT checks evaluated
in exact `Fraction` arithmetic, strict Farkas/ray proofs, and bit-exact identical
Debug/ReleaseSafe/ReleaseFast records. The 18 forged algebra witnesses separately
prove exact singular rank or true rational dual-sign violations and require the
stronger verifier to reject; they are not misreported as successful cold solves.

## Forrest–Tomlin LU, incremental DSE & certified exact-rational presolve (v0.2.4)

Extends v0.2.3's certified sparse Dual Simplex and opt-in MILP pipeline while keeping
`src/certificate.zig` strictly untouched (`329` lines), `.dependencies = .{}`, zero C/FFI,
and all default solver options bit-compatible with v0.2.3:

- **Closure of `704f` numerical edge cases (`src/dual_simplex.zig`)**:
  guards `if (e.z[j] != 0.0)` before `std.math.ldexp(e.z[j], shift)` (avoiding Zig 0.16.0's
  `ldexp(0.0, shift >= 54) -> 2^(shift-1077)` artifact on `|c^T z| <= 2^-60` rays), adds
  exact power-of-two ray scaling for `m_orig == 0` tiny negative/positive unbounded costs,
  and initializes `runZeroCostFeasibility` at an exact dyadic all-logical corner with
  `primal_tol = 0.0`.
- **Sparse Forrest–Tomlin Rank-1 LU Updates & Incremental DSE (`extremum.dual_simplex`)**:
  flat-pool sparse Forrest–Tomlin updates (`use_forrest_tomlin: bool = true`) with atomic
  OOM-safe pool reservation, O(1) lazy row elimination, and multiplier/pivot-drift
  refactorization triggers; exact-formula incremental Dual Steepest-Edge weight updates
  with `1e-4` floor, drift tracking, and periodic `dse_refresh_interval` refresh. Every
  final termination and warm-basis admission refactorizes fresh (`lu.updateCount() == 0`)
  and passes through unchanged Banach `certifyBasisInverse` + unchanged `src/certificate.zig`.
- **Opt-In Certified Exact-Rational LP/MILP Structural Presolve & Postsolve
  (`extremum.exact_presolve`, `dual_simplex.Options.exact_presolve = false`,
  `milp.Options.exact_structural_presolve = false`)**:
  checked `i128` rational reductions (fixed variables, empty/redundant/forcing rows,
  singleton rows, doubleton equality substitution, parallel/duplicate rows, dual-implied
  forcing, pairwise dominated columns, implied-free substitution) with zero silent float
  rounding (`toF64Exact()` fail-closed on overflow/non-dyadic values). Exact primal, dual,
  reduced-cost, basis, Farkas, and recession-ray postsolve is independently certified on
  the **ORIGINAL unpresolved model** by unchanged `src/certificate.zig` + `certifyBasisInverse`
  (LP) and zero-tolerance `milp.feasible(original, x, 0.0, true)` (MILP), falling back
  cleanly to unpresolved solve if postsolve verification ever fails.

```sh
$ZIG build example-presolve-ft-dual -Doptimize=ReleaseSafe
$ZIG build bench-v024 -Doptimize=ReleaseFast
python3 bench/fraction_v024.py --zig "$ZIG"
```

On paired interleaved ReleaseFast CPU benchmarks (5 repeats, every solve certified):
- **Cross-version vs frozen `v0.2.3`**: `SparseLP64..1024` track within `0.98x–1.00x`
  (`SparseLP1024`: `88.966 -> 90.021 ms`, `608 -> 604` pivots; ~79% of wall time is the
  unchanged Banach + dense canonical certificate floor); LP `exact_presolve` cuts pivots
  **~4.95x** across `PresolveLP120..960` (`PresolveLP120`: **0.94x** small-LP overhead;
  `PresolveLP480`: **1.02x**; `PresolveLP960`: **1.09x**, `83.660 -> 76.600 ms`, `790 -> 160`
  pivots); MILP `exact_structural_presolve` speeds up `PresolveMILP100` by **6.28x**
  (`99.587 -> 15.861 ms`, `23 -> 11` nodes) and `PresolveMILP200` by **5.81x**
  (`199.118 -> 34.300 ms`, `21 -> 11` nodes) vs frozen `v0.2.3` (and **4.01x / 7.00x** vs
  baseline MILP; `SparseMILP256` remains **2.01x** vs baseline MILP).
- **Qualification**: **297/297** tests passing with **0 leaks** across Debug, ReleaseSafe,
  and ReleaseFast; **13/13** ReleaseSafe examples (`39/39` steps); static ReleaseSafe CLI
  (`0.2.4`, `NO_INTERP_NO_DYNAMIC`); **198/198** v0.2.4 Python `Fraction` oracle cases
  (`886/886` forgeries + `18/18` singular rejected, `0` violations, Debug == RS == RF
  bit-exact) plus full **302/302** v0.2.3 regression (`2,153/2,153` forgeries, `0` violations).
See [`docs/presolve_and_ft_updates.md`](docs/presolve_and_ft_updates.md) and
[`bench/V024_VERIFICATION.md`](bench/V024_VERIFICATION.md).

## Hyper-sparse Gilbert–Peierls LU & exact-rational 2-row aggregated MIR cuts (v0.2.5)

Upgrades the sparse Dual Simplex factorization/solve kernel and adds opt-in exact-rational
multi-row cutting planes in pure zero-dependency Zig while keeping `src/certificate.zig`
strictly untouched (`329` lines), `.dependencies = .{}`, zero C/FFI, and default MILP
options bit-compatible with v0.2.4:

- **Hyper-Sparse Gilbert–Peierls Topological DFS FTRAN/BTRAN & Markowitz Degree-Bucket
  Sparse LU (`extremum.dual_simplex`, `Options.use_hyper_sparse: bool = true`)**:
  replaces O(m) dense factor scans on sparse RHS inputs (`e_j`, single sparse column `A_j`,
  sparse pivot rows) with iterative stack-safe Gilbert–Peierls topological DFS reach
  (`ftranSparse`, `btranSparse`, `ftranScaledUnitSparse`) using O(1) monotonic timestamp
  scatter/gather resets (zero per-pivot heap allocations) and exact bit-identical `f64`
  accumulation order, paired with Markowitz minimum-degree bucket pivot selection and O(1)
  singleton elimination in `SparseFactor.factor`. Reports `lu_nnz`, `ftran_sparse_calls`,
  `btran_sparse_calls`, and dense fallback counters in `dual_simplex.Stats`. Every final
  termination and warm-basis admission still refactorizes fresh (`lu.updateCount() == 0`)
  and passes through unchanged Banach `certifyBasisInverse` + untouched `src/certificate.zig`.
- **Opt-In Exact-Rational 2-Row Aggregated MIR Cuts (`extremum.exact_aggr_cuts`,
  `milp.Options.exact_aggr_cuts: bool = false`, `exact_aggr_cuts_max_rounds: usize = 2`,
  `exact_aggr_cuts_node_max_depth: usize = 0`)**:
  combines distinct original rows (`m1 * row_i + m2 * row_j`, coprime positive integers
  `1 <= m1, m2 <= 64` (`max_multiplier = 64`)) in checked `i128` `Rational` arithmetic to cancel bounded or **free**
  continuous linking slacks (where 1-row `exact_mir` emits `0` cuts) and shared integer
  variables around fractional integers, applies exact Marchand–Wolsey c-MIR/MIR rounding
  and primitive lossless binary64 scaling, and independently replays every proof on the
  **ORIGINAL unrelaxed MILP** via `AggrMirProof.verify` with `ClockGuard` mutation
  rejection and single-`defer` OOM-atomic rollback.

```sh
$ZIG build example-hypersparse-aggr-cuts -Doptimize=ReleaseSafe
$ZIG build bench-v025 -Doptimize=ReleaseFast
python3 bench/fraction_v025.py --zig "$ZIG"
```

On paired interleaved ReleaseFast CPU benchmarks (5 repeats, every solve certified):
- **Cross-version vs frozen `v0.2.4`**: scales monotonically from `SmallLP16` **0.99x**
  (`1.007 -> 1.014 ms`, `+7 us` noise), `SparseLP256` **1.06x**, `SparseLP512` **1.11x**
  (`33.319 -> 30.036 ms`), `SparseLP1024` **1.15x** (`88.271 -> 77.028 ms`), to
  `SparseLP2048` **1.24x** (`280.071 -> 226.736 ms`, `100%` hyper-sparse FTRAN/BTRAN hit
  rate; untouched `certificate.zig` verification accounts for `195.4 ms` / `89%` of total
  time, so pure inner simplex+LU runtime drops from `~84.7 ms` to `~24.3–31.4 ms`), plus
  `PresolveLP960` **1.07x–1.10x** and `CoupledLP256..512` **1.02x–1.03x** (`87%–93%`
  certificate floor). `SparseMILP256` reaches **2.05x** vs baseline MILP (`997.319 -> 486.003 ms`).
- **Opt-In 2-Row Aggregated MIR Cuts**: on continuous-slack linking MILPs, `exact_aggr_cuts`
  speeds up `AggrCancelMILP6` by **3.63x** (`20.599 -> 5.682 ms`, `27 -> 1` root node),
  `AggrCancelMILP8` by **2.73x** (**3.80x** combined with `exact_mir`, `171 -> 11` nodes),
  `AggrCancelMILP10` by **7.86x** (`101.729 -> 12.947 ms`, `115 -> 1` root node),
  `AggrCancelMILP12` by **2.37x** (**2.43x** combined, `263 -> 39` nodes), and
  `FreeCancelMILP8` (free continuous slacks where 1-row `exact_mir` emits **0 cuts**) by
  **1.44x** (`177.750 -> 123.131 ms`, **`105 -> 1` root node**).
- **Qualification**: **306/306** tests passing with **0 leaks** across Debug, ReleaseSafe,
  and ReleaseFast; **14/14** ReleaseSafe examples (`42/42` steps); static ReleaseSafe CLI
  (`0.2.5`, `NO_INTERP_NO_DYNAMIC`); **162/162** v0.2.5 Python `Fraction` oracle cases
  (`1,152/1,152` forgeries + `18/18` singular rejected, `101` cuts / `569` integer points
  exhaustively verified, `0` violations, Debug == RS == RF bit-exact) plus full **198/198**
  v0.2.4 and **302/302** v0.2.3 regressions (**662** total oracle cases, **4,191/4,191**
  forgeries rejected, **0** violations).
See [`docs/hyper_sparse_and_aggr_cuts.md`](docs/hyper_sparse_and_aggr_cuts.md) and
[`bench/V025_VERIFICATION.md`](bench/V025_VERIFICATION.md).

## Koberstein long-step BFRT, dirty-row dual pricing & exact `{0, 1/2}`-CG cuts (v0.2.6)

**v1/v2 clock/deadline erratum:** independent reviews found clock architecture
blockers despite passing the mathematical, certificate, and OOM audits. V3 repairs
local-stop propagation, positive-budget sibling-stage freezing, non-deadline
presolve fallback, and distinct presolve-clock deadlines; see
[`bench/V026_V3_VERIFICATION.md`](bench/V026_V3_VERIFICATION.md). The frozen v1/v2
snapshots and their historical reports are preserved; their prior qualification
claims do not supersede the later independent contract gates.

Upgrades the sparse Dual Simplex ratio test and pricing queue and adds opt-in
exact-rational `{0, 1/2}` Chvátal–Gomory cutting planes in pure zero-dependency Zig
while keeping `src/certificate.zig` strictly untouched (`329` lines), `.dependencies = .{}`,
zero C/FFI, and default MILP options bit-compatible with v0.2.5:

- **Koberstein Two-Pass Harris Long-Step BFRT & Hyper-Sparse Dirty-Row Dual Pricing
  (`extremum.dual_simplex`, `Options.use_bfrt: bool = true`, `Options.use_hyper_sparse: bool = true`)**:
  replaces short-step candidate sorting with an O(K) zero-sort fast path plus an
  O(K + k_flip log K) in-place Floyd min-heap long-step Bound-Flipping Ratio Test across
  boxed variables (`l_j < u_j` finite), adds basis-free pure zero-cost bound-flipping steps
  (`Stats.bfrt_pure_flips`) updating `x_B` via sparse column updates without eta appends,
  and maintains an O(1)-indexed dirty-row max-heap (private `DualEngine` indexed heap, `Stats.sparse_pricing_picks`,
  `Stats.pricing_dirty_updates`) that refreshes only rows touched by each sparse primal update
  with bit-exact parity against dense DSE scan on the qualification corpus. Optimal
  certificates and warm-basis rank admission use fresh Banach `certifyBasisInverse`;
  Farkas/ray terminations pass untouched `src/certificate.zig` at zero tolerance.
  Linked `ObserverLatch` state separates shared source rejection from deadline
  identity. `stop()` is local-only: candidate skips and non-deadline fallbacks never
  freeze their caller. Identical `(context, now)` clocks share their deadline;
  distinct clocks retain independent stage budgets while polling outer deadlines.
  All exact stages check frozen upstream state before work/admission, and positive
  signed elapsed overflow saturates instead of defeating deadlines.
  Pure flips use numerical zero
  reduced costs (`d_mag <= dual_tolerance`); final certification is unchanged.
- **Opt-In Exact-Rational `{0, 1/2}` Chvátal–Gomory Cuts (`extremum.exact_zero_half`,
  `milp.Options.exact_zero_half_cuts: bool = false`, `exact_zero_half_cuts_max_rounds: usize = 2`,
  `exact_zero_half_cuts_node_max_depth: usize = 0`, `exact_zero_half_cuts_node_max_rounds: usize = 1`)**:
  clears per-row minimal positive denominators in checked `i128`, runs bit-packed (`u64`)
  GF(2) Gaussian elimination with minimum-support pivoting and even-nullspace/pairwise
  support reduction over tight/near-tight (`slack < 1`) pure-integer rows (`max_candidate_rows = 256`,
  `max_rows_in_cut = 32`, `max_row_scale = 64`, `max_cuts_per_round = 8`), applies exact
  integer bound parity adjustments (`.lower_half` / `.upper_half`), divides even coefficients
  by `2` and floors odd RHS, normalizes to primitive lossless binary64 cuts, and independently
  replays every proof on the **ORIGINAL unrelaxed MILP** via `ZeroHalfProof.verify` with
  sticky `ClockGuard` (zero post-check ticks) and single-`defer` OOM-atomic rollback.

```sh
$ZIG build example-bfrt-zero-half -Doptimize=ReleaseSafe
$ZIG build bench-v026 -Doptimize=ReleaseFast
python3 bench/fraction_v026.py --zig "$ZIG"
```

Historical **v2** five-repeat paired ReleaseFast measurements against frozen v0.2.5
(`bench/v026_pair.zig`, all 200 solves certified, all 20 case objectives bit-identical):
- **BFRT / dirty-row LP engine**: `BoxedSparseLP1024` **1.10x**;
  `BoxedSparseLP2048` **1.23x** (`339.919 -> 275.659 ms`, `1903 -> 1098` pivots,
  `32 -> 20` LU factorizations); `DegenerateBoxedLP512/1024` **1.09x / 1.14x**
  with `134 / 153` basis-free flips. `BoxedSparseLP256` is **1.02x** and
  `SparseLP1024/2048` **1.03x / 1.02x**. Measured regressions are not hidden:
  `BoxedSparseLP512` is **0.90x** (11.7% slower), `SparseMILP80` **0.89x**
  (12.4% slower); `SparseMILP160/256` are slightly slower (about 0.1%/0.4%),
  with unchanged 35-node trees. Shared-host ranges are in the v2 report;
  no universal speedup or zero-performance-regression claim is made.
- **Opt-in Zero-Half vs frozen v0.2.5 (`exact_aggr_cuts=true`)**: on the nine measured
  combinatorial MILPs, the old paired aggregated-MIR baseline emits **0 cuts**;
  Zero-Half closes the gap in **1 root node**. `OddCyclePackMILP4/6/8`:
  **18.57x / 44.92x / 125.17x** (`686.269 -> 5.483 ms`, `423 -> 1` nodes);
  `BlossomMatchMILP4/5/6`: **16.08x / 27.16x / 37.52x**;
  `Routing2MatchMILP3/4/5`: **6.39x / 8.64x / 11.47x**.
- **Exact oracle**: **162/162** v0.2.6 Python `Fraction` cases, **702/702** gross
  forgeries plus **109,572/109,572** two-direction **1-ULP source/cut/presentation
  forgeries rejected**. **48** full proof replays and **92** validated cuts over
  **1,538** feasible integer assignments (**3,060** cut-point checks), **0** violations,
  Debug == ReleaseSafe == ReleaseFast bit-exact in the fresh v2 run.
  Full v2 suites pass **337/337 tests in each of Debug, ReleaseSafe, and ReleaseFast**,
  including all four deterministic clock regressions and exhaustive large-heap OOM
  paths; **15/15** ReleaseSafe public examples pass. Historical v0.2.5/v0.2.4
  regression-oracle runs are recorded in the v1 report.
  Numerical LP witnesses retain their requested tolerance; the 1-ULP claim is about
  exact source authentication and stored cut/presentation fields, not arbitrary
  alternative primal/dual vectors within that tolerance.

Current **v3** qualification passes **345/345 tests in each mode**, the read-only
independent clock contract gate **4/4 in each mode**, and a fresh **252-case**
`Fraction` hull oracle (**4,625 vertices, 0 violations**, bit-identical across modes).
The in-tree 162-case oracle also passes again; the paired timings above remain historical v2 data.

See [`docs/bfrt_and_zero_half_cuts.md`](docs/bfrt_and_zero_half_cuts.md), current
[`bench/V026_V3_VERIFICATION.md`](bench/V026_V3_VERIFICATION.md), and historical
[`bench/V026_V2_VERIFICATION.md`](bench/V026_V2_VERIFICATION.md) /
[`bench/V026_VERIFICATION.md`](bench/V026_VERIFICATION.md). The additional external
verifier timing is disclosed separately; no subtractive “inner speedup” is claimed.

## Modules and implemented algorithms

| Module | Implementation |
|---|---|
| `sparse.zig` | CSC/CSR, coalesced triplets, linear-time transpose, SpMV, contiguous column/row slices; threshold Markowitz LU; product-form rank-one eta updates and automatic refactor; exact minimum-degree symbolic ordering and sparse-factor LDLᵀ |
| `simplex.zig`, `revised.zig` | Default two-phase sparse revised primal simplex; warm revised dual reoptimization; Devex reference-weight updates, optional recomputed primal steepest-edge pricing, Harris feasibility window, Bland mode/tie breaking; dense dictionary reference/fallback and snapshots |
| `presolve.zig` | Conservative FBBT/singleton propagation, integer bound rounding, fixed-variable substitution, constant redundant-row removal, isolated-column diagnostics, primal and row-provenance reconstruction |
| `rational_presolve.zig` | Opt-in checked-i128 exact-rational FBBT bound tightening & 0–1 binary probing (inward exact integer ceil/floor, outward binary64 continuous bounds, conflict fixing & branch-union tightening, exact Farkas attachment) |
| `exact_cover.zig` | Opt-in checked-i128/i256 exact-rational 0–1 knapsack cover cuts, exact sequential lifting, independent `CoverProof.verify` replay, and atomic batch admission |
| `exact_rc_fix.zig` | Opt-in checked-i128/i256 exact-rational reduced-cost variable fixing (strict `>` tie preservation, subtree restriction & cutoff certificates, `RcFixProof.verify`) |
| `exact_mir.zig` | Opt-in checked-i128/i256 exact-rational 1-row MIR / c-MIR cuts over bounded mixed continuous/integer/binary rows, primitive integer scaling, `MirProof.verify`, atomic batch admission |
| `exact_aggr_cuts.zig` | Opt-in checked-i128 exact-rational 2-row aggregated MIR / c-MIR cuts (coprime positive multipliers canceling bounded/free continuous slacks and shared integers), self-contained `AggrMirProof.verify` on the original unrelaxed MILP, `ClockGuard`, and OOM-atomic batch admission |
| `exact_zero_half.zig` | Opt-in checked-i128 exact-rational `{0, 1/2}` Chvátal–Gomory cuts via bit-packed GF(2) Gaussian elimination, minimum-support + pairwise reduction, exact integer bound parity adjustments, primitive lossless binary64 normalization, self-contained `ZeroHalfProof.verify` on the original unrelaxed MILP, `ClockGuard`, and OOM-atomic batch admission |
| `exact_coeff_tighten.zig` | Opt-in checked-i128/i256 exact-rational 0–1 big-M / row coefficient tightening on `<=` / `>=` rows, `CoeffTightenProof.verify`, `Clock.now` immutability, OOM-atomic rollback |
| `exact_conflict.zig` | Opt-in checked-i128/i256 exact-rational 0–1 conflict & probing implication graph (`ConflictEdgeProof`), Bron-Kerbosch clique cut separation (`CliqueProof.verify`), and zero-tolerance node propagation |
| `exact_implied_bounds.zig` | Opt-in checked-i128/i256 exact-rational binary-conditional implied/variable bounds, primitive integer disaggregated VUB/VLB cuts (`ImpliedBoundProof.verify`), and global/node propagation |
| `exact_heuristic.zig` | Opt-in deterministic zero-tolerance exact-certified primal heuristics (lock rounding, repair diving with compact residual continuous LP, RINS & local-branching polish), dual `certificate.Sum` + exact `Rational` `PrimalProof.verify` |
| `exact_lns.zig` | Opt-in deterministic RINS/DINS/local-branching/guided-diving neighborhoods; zero-tolerance original-model `PrimalProof` admission and callback authentication |
| `sparse_ldl.zig` | Deterministic quotient-graph AMD + iterative `etree` postordering, precomputed CSR row-wise reach, fundamental supernode detection, and allocation-free supernodal-fused regularized sparse $LDL^T$ factorization and zero-copy iterative refinement |
| `barrier.zig` | Mehrotra/Nesterov–Todd & Homogeneous Self-Dual (HSD) LP/QP/SOC/rotated-SOC solver with sparse AMD/$LDL^T$ KKT; original-coordinate `BarrierCertificate`, zero-tolerance `InfeasibilityCertificate` (Farkas) and `UnboundednessCertificate` (recession + witness); `solveLpWithCrossover` convenience wrapper |
| `crossover.zig` | Certified primal-dual interior-point-to-simplex LP crossover (`crossoverFromBarrier`, `crossoverFromPoint`, `solveLpWithCrossover`): sparse threshold-Markowitz LU (zero $O(m^2)$ dense buffers), primal/dual superbasic push, sparse revised simplex cleanup, full-rank `BasisCertificate`, and exact untouched `certificate.zig` LP proof verification |
| `dual_simplex.zig` | Certified hyper-sparse revised Dual Simplex (`solveLp`, `reoptimizeFromBasis`, `reoptimizeWithAddedBoundsAndCuts`) with Gilbert–Peierls topological DFS FTRAN/BTRAN, Markowitz minimum-degree bucket sparse LU, Forrest–Tomlin rank-1 updates, hyper-sparse dirty-row indexed-heap Dual Steepest-Edge (DSE) pricing within private `DualEngine` + periodic Bland fallback, Koberstein two-pass Harris long-step Bound-Flipping Ratio Test (BFRT) with Floyd min-heap and pure zero-cost flips, Banach verified-inverse `BasisCertificate` + `BoundedBasis`, exact Farkas / ray witnesses, and untouched `certificate.zig` authentication |
| `certificate.zig` | Standalone LP numerical verification and allocation-free checked i128 rational Farkas, optimality, and primal-ray proof verification |
| `rational_basis.zig` | Standalone checked-i128 dense/CSR reduced structural-basis recovery, owned projections, exact identity replay and outward binary64 enclosure |
| `exact_gmi.zig` | Opt-in source-bound root & bounded-subtree exact GMI compiler, multi-round cut loop, exact primitive stored rows, full proof replay, atomic batch admission |
| `rational_dual.zig` | Opt-in checked-i128 exact LP dual lower bounds (min/max outward rounding) and exact source Farkas infeasibility certification |
| `milp.zig` | Best-bound or depth-diving queue, deterministic most-fractional/pseudocost/reliability branching, warm child solves, root/subtree GMI/MIR/binary-cover separation, rounding/continuous repair, L1 feasibility pump, LP diving, deterministic sibling parallelism |
| `curvature.zig` | Original-Hessian PSD certification: outward-rounded diagonal dominance or exact dyadic, arbitrary-precision Bareiss elimination; no regularization/sign tolerance |
| `qp.zig` | Cached sparse-factor ADMM, adaptive rho, column equilibration, QP active-KKT polish, full Euclidean 3D Coulomb cone projection and coupled multi-contact SOCP |
| `model.zig`, `mps.zig`, `cli.zig` | Owned ergonomic model, MPS/linear CPLEX LP parsing, standalone file-solving CLI |

Factorizations use **dense numeric/symbolic workspaces** but store sparse factors;
triangular solves use factor nonzeros and eta vectors. This is not yet a fully
sparse-workspace multifrontal/supernodal implementation. The dense dictionary is
used for root GMI separation; sparse revised solving is the public default.

Warm snapshots include an A/c signature, dimensions, basis, and row orientation.
Only RHS/bounds may change; incompatible snapshots are ignored and solved cold.
Changing a bound from infinite to finite may change canonical dimensions and
therefore invalidate the snapshot. No aliased mutable model is shared by workers.

### MILP acceptance and cut admission

Incumbents require exact integer membership and zero-tolerance source feasibility;
`binary` variables remain in `{0,1}` even if their public bounds are widened.
Rows and costs use the checked product accumulator, not naive sums. Reported
incumbent costs round upward; source-coordinate box/Lagrangian lower bounds round
downward and charge reduced-cost residuals at the correct finite bound. A tolerant
LP objective alone never justifies pruning or closing an integral-looking node.
`optimal` uses the absolute objective-gap tolerance and retains the lower bound
rather than falsely setting it equal to the incumbent. `node_limit` retains all
unresolved frontier bounds and never exceeds the requested relaxation budget.

Binary covers require a strict exact coefficient-sum excess. Mixed cuts require
exact source-to-canonical equivalence; GMI additionally checks the dictionary row
identity, while MIR uses the original canonical rows. Coefficients/RHS are weakened
outward and every nonzero coefficient is retained. Approximate unverified tableau
rows are skipped, not certified. This can materially increase solve time; current
K8 and scheduling benchmarks admit zero mixed cuts on the default path.
The separate opt-in exact root compiler above can recover additional valid cuts;
default legacy admission and acceptance are unchanged.

Unbounded MILP results require an exact integer-feasible source base and verified
integer ray; fractional LP bases are branched instead. General rational-ray scaling
and exact non-dyadic continuous primal witnesses are not implemented. Extreme-scale
or otherwise uncertified instances fail closed. These internal checks do **not**
provide a complete independently replayable exact branch-and-cut proof trace.

### E-graph DAG extraction

`milp.DagExtractionMilp.encode/solve` accepts arbitrary cyclic eclass interaction
graphs, with no treewidth cap. It encodes active classes, exactly one enode per
active class, child closure, and big-M topological levels for acyclicity. Enode
costs must be finite and nonnegative. Inputs need not outlive the returned model.

Tests and benchmarks use a K8 interaction graph (treewidth **7 > 6**) and compare
against exhaustive leaf/cyclic choices. This proves those synthetic instances,
not arbitrary external e-graphs or an integration with the sibling `egraph` API.

### Determinism and parallelism

`threads=1` and `threads=4` have identical objective and relaxation-node counts in
actual branching tests and the no-cut cyclic-DAG benchmark. Queue/probing/pruning
order is serial and deterministic. `threads>1` currently enables **two concurrent
sibling relaxation workers**, not a four-worker work-stealing search. A
thread-safe allocator is required when parallelism is enabled. `nodes` counts
relaxation evaluations, including discarded strong probes. Node limits are hard
relaxation budgets and return `node_limit`, not a false optimal result.

### QP curvature guarantee

Before scaling or adding ADMM's numerical regularization, `curvature.zig`
certifies the **original assembled finite f64 Hessian** as a real PSD matrix.
The builder first coalesces duplicate Hessian entries exactly; cancellation
cannot erase negative curvature. Non-representable coalesced coefficients fail
closed instead of silently rounding the source Hessian.
There is no diagonal shift and no curvature sign tolerance. Exact symmetry is
required; tiny asymmetry is rejected, not silently symmetrized. A sufficient
Gershgorin test sums absolute off-diagonals with outward rounding in strict IEEE
mode. If that cannot certify PSD, the exact dyadic values are converted to
arbitrary-precision integers and symmetric fraction-free Bareiss elimination
classifies PSD, including singular/rank-deficient and zero-curvature matrices.
Negative pivots or a zero-diagonal/nonzero residual block are `NonConvex`; a
failed exact division is `UncertifiedCurvature`. OOM propagates rather than
returning an uncertified optimal result. Nonfinite ADMM iterates/residuals cannot
trigger convergence; nonrepresentable output/objective values are `NumericOverflow`. Exact elimination can be expensive for
large dense non-diagonally-dominant Hessians. This certifies curvature, not the
numerical ADMM solution or an exact QP optimality proof.

Adversarial tests reject tiny negative diagonals down to the smallest subnormal,
tiny off-diagonal indefinite matrices and one-ULP negative-curvature cases with
scaling both on and off. Legitimate PSD/zero-curvature problems, including
nontrivial linear and singular quadratic objectives, remain supported. Exact
curvature is cross-checked against exhaustive 2x2 and seeded 3x3 principal-minor
oracles, with separate exhaustive OOM tests for exact multi-word elimination.

## Trusted certificate kernel

`src/certificate.zig` is **329 lines**, imports only `std`, and has no dependency
on model construction, presolve, simplex, MILP, or QP. Its problem convention is:

```
minimize c'x    subject to Ax <= b, x >= 0
```

- Numerical optimality: primal feasibility, `y <= 0`, `A'y <= c`, and strong duality.
- Farkas: `y >= 0`, `A'y >= 0`, `b'y < 0`.
- Unboundedness: a feasible base point and `ray >= 0`, `A ray <= 0`, `c' ray < 0`.
- Exact checkers use reduced checked i128 rationals, no floating tolerance and no
  allocations. Invalid rationals, arithmetic overflow, and zero denominators
  fail closed. The supported domain excludes `minInt(i128)` and does **not** have
  arbitrary-precision fallback. `exactFarkas` is directly usable for lemma-style
  QF_LRA/QF_LIA replay after encoding free variables as positive/negative parts.

**Floating checks are numerical evidence, not formal proofs.** The numerical
kernel now uses an allocation-free exact binary product accumulator: dot signs
retain cancellation and underflow terms, recession/Farkas signs are never relaxed
by tolerance, an unbounded ray requires a zero-tolerance feasible base, and relative-gap
comparisons cannot accept Inf <= Inf. Optimality
still has the caller's numerical feasibility/gap tolerance. Solver multiplier
repair/reconstruction is accepted only after independent strict checks against
the unchanged problem; an uncertified warm claim is retried cold or rejected.
Exact certificates must be supplied/reconstructed by the client; no approximate
multiplier or changed input is silently presented as a rational source proof.
Every inequality,
including variable bounds, must be included in the canonical proof problem.
**Exact replay of canonical data also requires exact source-to-canonical
equivalence**; a proof of altered/coalesced/rounded canonical data is not a proof
of the original source. Duplicate row/objective/sparse/Hessian coefficients use
stable exact accumulation; if their exact sum cannot be represented in f64, the
builder/parser reports `UnrepresentableCoefficient`. Shifted RHS and objective
sums round once and reject nonfinite reconstruction; the full source verifier
independently checks the resulting original status rather than trusting that
rounding preserved the source problem. Its fixed source-bound accumulator can
fail closed on extreme triple-product exponents. Do not bypass builder validation
by directly mutating internal coefficient arrays. The kernel certifies LPs only,
not a complete branch-and-cut proof trace.

## Parsers

MPS accepts whitespace-separated free and common fixed-field records: ROWS,
COLUMNS, integer MARKERs, RHS, RANGES, OBJSENSE, and LO/UP/FX/FR/MI/PL/BV/LI/UI
bounds. The first RHS/range set is selected. LP accepts linear Minimize/Maximize,
named rows, equality/inequality/ranged rows, signed/exponent coefficients, Bounds,
free variables, Generals, Binaries, and backslash line comments.

These are **linear format subsets**, not all extensions of the commercial
formats. No quadratic/SOS/semi-continuous parser, MPS blank-name continuation,
compressed files, or CPLEX indicator constraints. Unsupported features are
rejected where recognized; do not feed unrestricted vendor dialects without
independent validation. Quadratic/conic models use the Zig builder.

## Validation

The v0.2.0 suite passes **221/221 tests** in fresh-cache Debug, ReleaseSafe, and
ReleaseFast builds, plus **9/9 public examples** and a static **0.2.0** CLI.
The independent **384-model Fraction corpus has 0 violations**, bit-identical
three-mode results, **1344/1344 thread pairs per mode**, and **2304/2304**
default-off comparisons against frozen v0.1.9. Full results and paired
ReleaseFast measurements are recorded in
[`bench/V020_VERIFICATION.md`](bench/V020_VERIFICATION.md). The earlier results
below are historical, not replacements for the current qualification.

The v0.1.5 solver passes **145/145 tests in Debug, ReleaseSafe and
ReleaseFast**, including exercised exhaustive OOM paths and 12-class `Clock.now`
source-mutation controls (see [`bench/V015_VERIFICATION.md`](bench/V015_VERIFICATION.md)
for the 120-model Python `fractions.Fraction` oracle and paired v0.1.4 comparison,
and [`bench/V014_VERIFICATION.md`](bench/V014_VERIFICATION.md) for historical v0.1.4 records).
Historical v0.1.3 corpus records (`113/113` tests) are retained in
[`bench/EXACT_GMI_VERIFICATION.md`](bench/EXACT_GMI_VERIFICATION.md). Independent rational
oracles check full basis equations, GMI coefficients and source integer-fiber
vertices, rather than treating the solver's own verifier as the oracle.

The parent corpus has 184 models and 1,499 MILP profiles per mode: 1,323 returned
results pass its independent checks and **176 calls fail explicitly** with
`IntegralRelaxationNumericalFailure`. The separately authored reviewer corpus,
replayed by the parent on the repaired candidate, has 134 models and 864 MILP
profiles: 805 checked results and **59 explicit numerical failures**. These
failures are not counted as solved cases.

The ordinary public consumer passes all three modes. The ReleaseSafe installed
CLI passes version, optimal MPS/MILP, infeasible/unbounded, and five usage/error
checks. Complete provenance, counts, limitations and release-packaging checks
are recorded in `bench/EXACT_GMI_VERIFICATION.md`.

Debug and ReleaseSafe tests use `std.testing.allocator` with leak checking. The
suite includes exact/f64 certificate tampering, sparse transpose/slices/LU eta/
LDL, fixed/bound/free/empty LPs, two-phase and warm dual feasibility, Beale cycling,
Klee–Minty, a sparse coupled degeneracy LP, **200 seeded LPs** versus exhaustive
vertex oracles for both engines, **80 seeded binary programs** versus brute force,
knapsack/set cover/scheduling/mixed MILP, K8 cyclic extraction, analytical convex
QP and 3D coupled-cone KKT oracles, adaptive rho, parsers, and actual parallel parity.

`std.testing.checkAllAllocationFailures` exhaustively injects OOM at every
allocation along LP parsing/canonicalization/warm/cold/presolve paths, artificial
phases, sparse factor/update/refactor paths, strong probing/queue/pump paths, root
cuts, DAG encoding, ADMM/KKT/cones, and adaptive-factor replacement. This is
exhaustive for these exercised paths, **not all possible solver inputs**.

Measured synthetic ReleaseFast timings and residuals are in
[`bench/RESULTS.md`](bench/RESULTS.md). Benchmarks abort if status, analytical
oracle, integrality, certificate, or required residual checks fail. Timings are
single-run solve-only wall times, not cross-solver performance comparisons.

## Remaining industrial work (not claimed complete)

- A genuine Forrest–Tomlin LU update (etas here are product-form), fully sparse
  factorization workspaces, AMD approximation, and 2x2 indefinite LDL pivots.
- Full bounded-variable dual steepest-edge pricing/BFRT, perturbation and advanced
  anti-degeneracy; current warm dual uses Devex-style weights, not full DSE.
- Singleton-column structural elimination and general redundant-row detection.
  `presolve.Result.dual` restores **row provenance only**. It does not undo the
  dual contribution of a newly tightened bound; full dual-exact FBBT postsolve is
  not implemented. The main LP solver intentionally bypasses this presolver, so
  its original canonical certificates do not depend on that incomplete feature.
- Node-level cut pools, sophisticated cut selection/lifting, four-worker parallel
  branch-and-cut, exact MILP proof logs, and unrestricted integer-unboundedness
  proof generation. Unsupported fractional integer recession cases return an
  error instead of a false unbounded claim.
- Full two-sided Ruiz scaling, conic KKT polishing, and independent QP/SOCP
  infeasible/unbounded certificates. ADMM may return `iteration_limit`; convexity
  is now certified on the original assembled Hessian without regularization;
  numerical ADMM/KKT residuals are still not exact optimality proofs. The new
  explicitly selected barrier does certify dual bounds but has no homogeneous
  self-dual infeasibility/unboundedness embedding or general nonlinear support.
- Broad Netlib/MIPLIB regression and reproducible HiGHS/CBC/OSQP/Clarabel comparisons.

The API, ownership discipline, trusted exact kernel, deterministic algorithms and
oracle/OOM suite provide an integration foundation. None of these remaining
items should be inferred from the aspirational goal of surpassing other solvers.
