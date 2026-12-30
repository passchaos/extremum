# Extremum v0.1.5 Qualification & Verification Record

Platform: Linux aarch64 (CPU-only; 0 GPU runs).
Toolchain: pure Zig `0.16.0` (`/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig`),
zero external dependencies, zero C ABI.
Baseline commit: published v0.1.4 (`750efdca78e95d9b0b37710d47925324d30e2581`).

## Scope Qualified in v0.1.5

1. **v0.1.4 independent-audit minor nits fixed**:
   - `src/rational_dual.zig`: `buildDualBound`, `buildLinearFarkas`, and both
     `findBoundInfeasibility` branches now run `result.verify(source)` /
     `cert.verify(source)` **before** transferring `source.*` ownership, keeping
     `source.*` genuinely untouched on any error path.
   - `src/rational_dual.zig` & `src/exact_gmi.zig`: timing counters
     (`certify_ns`, `context_ns`, `recovery_ns`, `derive_ns`, `verify_ns`) use
     saturating `+|= dt` against synthetic `maxInt(u64)` clocks.
   - `examples/rational_dual.zig`: removed redundant `or` clause on
     `max_cert.source_bound > 1.0 / 3.0`.
2. **Checked exact-rational FBBT bound-tightening presolve**
   (`src/rational_presolve.zig`, exported as `extremum.rational_presolve`, wired
   opt-in via `milp.Options.exact_presolve: bool = false`):
   - Iterative exact-rational bound propagation over linear source constraints
     using `rational_basis.Rational` checked `i128` arithmetic.
   - Integer/binary variables tighten strictly inward via exact `ceilInt` /
     `floorInt`; continuous variables tighten strictly outward via
     `bounds().lower` / `bounds().upper` so **no** feasible point in `P` or
     `P_I` is ever excluded.
   - Exact cross-multiplied (`i256`) bound contradiction detection (`lo > hi`)
     with optional replayable `rational_dual.FarkasCertificate` attachment,
     clean overflow/domain skips (`overflow_skips`), post-callback `Clock.now`
     source-snapshot matching (`error.SourceMutated`), and atomic zero-mutation
     rollback on OOM in `tightenInPlace`.
3. **Deterministic pseudocost & reliability branching**
   (`milp.BranchingRule = enum { most_fractional, pseudocost, reliability }`,
   default `.most_fractional`):
   - Default `.most_fractional` preserves 100% bit-for-bit identical behavior vs
     published v0.1.4 (`750efdca`).
   - `.pseudocost` and `.reliability` maintain directional down/up unit-gain
     histories with global-average initialization, standard product scoring,
     deterministic lowest-index tie-breaking, and identical `threads = 1` /
     `threads = 4` outputs.
4. **Opt-in bounded subtree node exact-GMI**
   (`milp.Options.exact_gmi_node_max_depth: usize = 0`,
   `milp.Options.exact_gmi_node_max_rounds: usize = 1`):
   - Default `0` = root-only (exact v0.1.4 behavior).
   - When `exact_gmi = true` and `exact_gmi_node_max_depth > 0`, separates
     verified exact-GMI cuts on `node.m` up to `exact_gmi_node_max_depth`,
     strictly isolated to that node's subtree without ever leaking into sibling
     subtrees or weakening zero-tolerance original-source feasibility.
5. **Trusted kernel invariance**: `src/certificate.zig` remains byte-identical
   to `750efdca` (`329` lines, `std`-only, SHA-256
   `e6a37190b574c90f1937bec2c232c621dd68ddba036995639c6d581a8064f27f`).

## Verification Gates Executed

### 1. Core Test Suite (Fresh Explicit Caches, Three Optimization Modes)

- `zig build test` in `Debug`, `ReleaseSafe`, and `ReleaseFast`:
  **145/145 passed** in all three modes (`std.testing.allocator`, zero leaks),
  covering:
  - Exhaustive `std.testing.checkAllAllocationFailures` OOM tests across
    `rational_presolve.presolve`, `rational_presolve.tightenInPlace`
    (verifying zero-mutation rollback on OOM), MILP `exact_presolve = true`
    (optimal and early-infeasible paths), `.pseudocost` and `.reliability`
    branching, and bounded subtree node exact-GMI (`exact_gmi_node_max_depth = 2`).
  - `Clock.now` source-mutation controls across all **12 `Model` mutation
    classes** (`var_lower`, `var_upper`, `var_cost`, `var_kind`, `row_lower`,
    `row_upper`, `row_coeff`, `row_add`, `obj_offset`, `obj_sense`, `add_quad`,
    `add_cone`) x 3 observation points (`0, 1, 2`) on `rational_presolve`, plus
    the existing 12-class dual/Farkas and 16-point exact-GMI mutation suites,
    and saturating `maxInt(u64)` clock jump tests.
  - Negative controls: tampered `Result` bounds/status/coefficients, nonlinear
    models, `i128` overflow (`2^100 * x_0 + 2^-100 * x_1`), unrepresentable
    dyadics (`1e-40`), 1-ULP continuous boundary contradictions (`fl_up(1/3)` on
    `3z <= 1`), 0-term constant rows, and cut/time/node budget stops on subtree
    node exact-GMI.
- `zig fmt --check build.zig src bench examples`: **PASS**.

### 2. Independent Python `fractions.Fraction` Oracle (120-Model MILP Corpus)

Compiled identical 120-model driver against published v0.1.4 (`750efdca`) and
candidate v0.1.5 across `Debug`, `ReleaseSafe`, and `ReleaseFast`, and verified
all raw binary64 hex bits and rational structures independently in Python
`fractions.Fraction`:

- Cross-mode byte identity (`Debug == ReleaseSafe == ReleaseFast`): **PASS**
  (JSONL SHA-256
  `99f57aae63c81ce12c1ba0d606f21ffe53788af0306c247b46619997481de72a`).
- Exact integer-fiber enumeration: **112/120** bounded models exhaustively
  enumerated (**806** exact rational vertices).
- **Exact FBBT presolve soundness**:
  - `39` models tightened, `69` proved infeasible early, `12` unchanged;
  - **806/806** exact integer-fiber vertex-inclusion checks passed (**0 excluded
    feasible vertices**, **0 false `infeasible` claims**).
- **Subtree node exact-GMI soundness**:
  - **28** subtree node-GMI cuts verified across **205** branch-feasible
    exact vertex checks (**0 invalid cuts**, **0 sibling leaks**).
- **Bit-for-bit parity vs published v0.1.4 (`750efdca`)**:
  - **600/600** shared profile runs (`off_1t_cuts`, `off_4t_cuts`,
    `off_1t_nocuts`, `v014_exact_1t`, `v014_exact_4t` x 120 models):
    **0 diffs** across status, objective bits, bound bits, primal vector bits,
    nodes, cuts, and exact GMI/dual stats (with all v0.1.5 opt-in stats strictly
    `0` when disabled).
- **Parallel `1T == 4T` parity across all v0.1.5 modes**:
  - **840/840** pairs (`7` parallel profile pairs x 120 models covering default,
    v0.1.4 exact, `exact_presolve`, `.pseudocost`, `.reliability`,
    `exact_gmi_node_max_depth = 2`, and combined `all_v015`): **0 mismatches**.
- **MILP profile verification (1,800 profile runs across 15 profiles)**:
  - **1,742** independently verified results, **58** explicit fail-closed errors
    (**0 soundness violations**):
  - `off_1t_nocuts`: `112/120` verified (`232` total nodes), `8` fail-closed
    (`7` `IntegralRelaxationNumericalFailure`, `1` `UncertifiedRelaxationBound`).
  - `off_1t_cuts`: `116/120` verified (`224` total nodes), `4` fail-closed.
  - `presolve_1t` (`exact_presolve = true, exact_dual_bound = true`):
    **`117/120` verified (`104` total nodes, -53.6% nodes vs `off_1t_cuts`)**,
    `3` fail-closed (`IntegralRelaxationNumericalFailure`).
  - `pseudocost_1t`: `114/120` verified (`212` total nodes), `6` fail-closed.
  - `reliability_1t`: `114/120` verified (`226` total nodes), `6` fail-closed.
  - `node_gmi_1t`: `117/120` verified (`144` total nodes), `3` fail-closed.
  - `v014_exact_1t`: `119/120` verified (`127` total nodes), `1` fail-closed
    (unavoidable non-dyadic equality).
  - `all_v015_1t`: `118/120` verified (**`59` total nodes**), `2` fail-closed
    (`1` unavoidable `IntegralRelaxationNumericalFailure`, `1` `UncertifiedSolution`
    on a single seeded model where tightened root + reliability + node cuts hit
    a strict simplex source-dual verification gate rather than returning an
    uncertified claim — disclosed honestly below).

### 3. Public Consumers & Static CLI Verification

- All **4** public examples (`example-rational-basis`, `example-exact-gmi`,
  `example-rational-dual`, `example-rational-presolve`) pass in `Debug`,
  `ReleaseSafe`, and `ReleaseFast`.
- Installed `ReleaseSafe` CLI (`zig-out/bin/extremum`): statically linked
  aarch64 ELF with **no dynamic section**; `--version` reports `0.1.5`;
  `solve` passes `linear.mps` (`-10`, verified), `knapsack.lp` (`9`, bound `9`),
  `infeasible.lp` (verified), `unbounded.lp` (verified), and all 5 usage/error
  negative controls.

### 4. Paired Performance Measurements (`ReleaseFast`, CPU-only)

#### Default-Mode Parity Timing: Published v0.1.4 (`750efdca`) vs Candidate v0.1.5

Five timed runs after warmup per benchmark (single-threaded default options,
shared host CPU):

| Benchmark | Published v0.1.4 p50 (min..max) | Candidate v0.1.5 p50 (min..max) | Nodes / Cuts (v0.1.4 -> v0.1.5) |
|---|---:|---:|---|
| `K8 default` | 381.265 ms (379.747..381.679) | 384.258 ms (381.505..388.394) | 91 / 0 -> 91 / 0 |
| `K8 exact_gmi=1r` | 19.639 ms (19.592..19.648) | 19.544 ms (19.495..19.692) | 1 / 8 -> 1 / 8 |
| `Tri14 default` | 0.577 ms (0.573..0.582) | 0.576 ms (0.571..0.585) | 7 / 0 -> 7 / 0 |
| `Tri14 exact_gmi=4r` | 0.234 ms (0.233..0.238) | 0.233 ms (0.232..0.235) | 1 / 2 -> 1 / 2 |
| `Sched4 default` | 22.833 ms (22.820..22.936) | 22.921 ms (22.796..22.935) | 69 / 0 -> 69 / 0 |
| `DagSched4 default` | 5.311 ms (5.287..5.405) | 5.358 ms (5.333..5.443) | 7 / 1 -> 7 / 1 |
| `DagSched8 default` | 21.561 ms (21.496..21.565) | 21.542 ms (21.388..22.012) | 17 / 0 -> 17 / 0 |
| `DagSched12 default` | 262.341 ms (261.354..262.497) | 262.222 ms (261.796..262.466) | 221 / 0 -> 221 / 0 |
| `DagSched16 default` | 879.704 ms (878.222..882.291) | 879.431 ms (879.017..881.823) | 377 / 0 -> 377 / 0 |

#### Paired v0.1.5 Suite (`zig build bench-v015 -Doptimize=ReleaseFast`, 5 repeats)

Includes improvements, neutral cases, and slower profiles honestly:

| Profile | p50 ms (min..max) | Nodes | Cuts (node GMI) | Presolve bounds / rounds / skips | Honest note |
|---|---:|---:|---:|---|--- |
| `K8 default (v0.1.4 mode)` | 371.743 (370.851..372.331) | 91 | 0 (0) | 0 / 0 / 0 | Baseline |
| `K8 pseudocost` | **169.844** (169.279..170.184) | **23** | 0 (0) | 0 / 0 / 0 | **2.19x faster** than default (91 -> 23 nodes, no strong-probe overhead) |
| `K8 reliability` | **211.689** (211.528..211.926) | **39** | 0 (0) | 0 / 0 / 0 | **1.76x faster** than default (91 -> 39 nodes) |
| `K8 exact_presolve only` | 372.399 (371.546..372.779) | 91 | 0 (0) | 0 / 1 / 0 | **Neutral (+0.66 ms)**: cyclic big-M bounds do not tighten by FBBT alone |
| `K8 pre+gmi1r` | **20.203** (20.169..20.314) | **1** | 8 (0) | 0 / 1 / 0 | 18.40x vs default (+0.66 ms presolve pass vs `gmi1r` alone) |
| `Tri14 default (off)` | 0.569 (0.568..0.639) | 7 | 0 (0) | 0 / 0 / 0 | Steep triangle baseline |
| `Tri14 pre+gmi4r` | **0.247** (0.245..0.264) | **1** | 2 (0) | 2 / 3 / 0 | Tightens 2 bounds + closes at root in 1 node |
| `SubTri default (no nodeGMI)` | 1.303 (1.298..1.327) | 11 | 0 (0) | 0 / 0 / 0 | Subtree showcase baseline (`exact_gmi_max_rounds=0`) |
| `SubTri nodeGMI(depth=2,3r)` | 1.345 (1.339..1.368) | **8** | 6 (6) | 0 / 0 / 0 | **11 -> 8 nodes** (`6` subtree cuts on `b=0`, sibling `b=1` untouched; **+0.042 ms** LP resolve cost) |
| `Sched4 default (off)` | 22.809 (22.774..23.030) | 69 | 0 (0) | 0 / 0 / 0 | 4-job disjunctive scheduling baseline |
| `Sched4 pseudocost` | **17.517** (17.442..17.560) | **49** | 0 (0) | 0 / 0 / 0 | **1.30x faster** (69 -> 49 nodes) |
| `Sched4 reliability` | **20.135** (20.091..20.192) | **59** | 0 (0) | 0 / 0 / 0 | **1.13x faster** (69 -> 59 nodes) |
| `Sched4 exact_presolve` | 22.978 (22.941..23.038) | 69 | 0 (0) | 6 / 3 / 0 | **Neutral (+0.17 ms)**: 6 tightened bounds do not change B&B tree |
| `Sched4 nodeGMI(d=2)` | 60.228 (59.965..60.592) | 71 | 21 (15) | 0 / 0 / 0 | **2.64x slower**: 21 cuts (15 subtree) enlarge node LPs without pruning |
| `DagSched4 default` | 5.283 (5.273..5.392) | 7 | 1 (0) | 0 / 0 / 0 | 4-task binary DAG scheduling (`oracle=22`) |
| `DagSched4 exact_presolve` | **4.070** (4.053..4.154) | **3** | 1 (0) | 24 / 5 / 0 | **1.30x faster** (7 -> 3 nodes, 24 bounds tightened) |
| `DagSched4 pseudocost` | **4.504** (4.501..4.544) | **3** | 1 (0) | 0 / 0 / 0 | 1.17x faster (7 -> 3 nodes) |
| `DagSched4 reliability` | **4.871** (4.866..4.882) | **5** | 1 (0) | 0 / 0 / 0 | 1.08x faster (7 -> 5 nodes) |
| `DagSched4 pre+rel+nodeGMI` | **4.095** (4.091..4.127) | **3** | 1 (0) | 24 / 5 / 0 | 1.29x faster |
| `DagSched8 default` | 21.235 (21.184..21.374) | 17 | 0 (0) | 0 / 0 / 0 | 8-task binary DAG scheduling (`oracle=32`) |
| `DagSched8 exact_presolve` | **15.005** (14.982..15.064) | **13** | 0 (0) | 61 / 7 / 0 | **1.42x faster** (17 -> 13 nodes, 61 bounds tightened) |
| `DagSched8 pseudocost` | **17.836** (17.824..17.918) | **9** | 0 (0) | 0 / 0 / 0 | 1.19x faster (17 -> 9 nodes) |
| `DagSched8 reliability` | **18.674** (18.657..18.714) | **11** | 0 (0) | 0 / 0 / 0 | 1.14x faster (17 -> 11 nodes) |
| `DagSched8 pre+rel+nodeGMI` | 21.695 (21.604..21.753) | **8** | 6 (3) | 61 / 7 / 0 | Fewest nodes (**17 -> 8**), **1.02x slower** than default due to node LP resolves |
| `DagSched12 default` | 260.758 (260.657..262.792) | 221 | 0 (0) | 0 / 0 / 0 | 12-task binary DAG scheduling (`oracle=45`) |
| `DagSched12 exact_presolve` | **60.592** (60.568..60.757) | **55** | 0 (0) | 105 / 9 / 0 | **4.30x faster** (221 -> 55 nodes, 105 bounds tightened) |
| `DagSched12 pseudocost` | **51.970** (51.943..52.069) | **21** | 0 (0) | 0 / 0 / 0 | **5.02x faster** (221 -> 21 nodes) |
| `DagSched12 reliability` | **72.782** (72.764..72.875) | **39** | 0 (0) | 0 / 0 / 0 | **3.58x faster** (221 -> 39 nodes) |
| `DagSched12 pre+rel+nodeGMI` | **85.885** (85.807..85.951) | **21** | 17 (12) | 105 / 9 / 0 | **3.04x faster** than default (slower than `exact_presolve` alone due to 17 cuts) |
| `DagSched16 default` | 874.200 (872.872..879.210) | 377 | 0 (0) | 0 / 0 / 0 | 16-task binary DAG scheduling (`oracle=56`) |
| `DagSched16 exact_presolve` | **229.768** (229.558..230.632) | **147** | 0 (0) | 150 / 10 / 0 | **3.80x faster** (377 -> 147 nodes, 150 bounds tightened) |
| `DagSched16 pseudocost` | **100.926** (100.809..107.489) | **23** | 0 (0) | 0 / 0 / 0 | **8.66x faster** (377 -> 23 nodes) |
| `DagSched16 reliability` | **139.041** (138.958..139.128) | **43** | 0 (0) | 0 / 0 / 0 | **6.29x faster** (377 -> 43 nodes) |
| `DagSched16 pre+rel+nodeGMI` | **210.299** (209.934..215.029) | **35** | 35 (28) | 150 / 10 / 0 | **4.16x faster** than default (377 -> 35 nodes; 28 subtree cuts) |

- Standalone `rational_presolve` micro-benchmark (`ReleaseFast`):
  - `1000x rational_presolve(DagSched16)`: **1,476.242 us/call** (`1.476 ms` per
    10-round exact rational tightening pass tightening `150` bounds per call).
- Explicit fail-closed / overflow-skip controls (`3` adversarial inputs:
  nonlinear quadratic, `2^100 * x_0 + 2^-100 * x_1` + `1e-40` mixed with valid
  row `3x_2 <= 7`, and cascading integer infeasibility):
  **`attempted=3, rej_source=1, overflow_skips=3, tightened_bounds=3,
  infeasible=1, farkas_ok=1`**.

## Known Limitations

- `rational_presolve` performs variable-bound FBBT and direct/row contradiction
  certification; column elimination, multi-row probing, and LP dual postsolve
  are not implemented, and big-M models without tight propagation chains (such
  as `K8` and `Sched4`) see neutral node counts (`+0.17..+0.66 ms` overhead).
- Checked `i128` arithmetic skips rows/terms that overflow `i128` or lie outside
  the dyadic `i128` exponent range (`overflow_skips`), leaving bounds sound but
  potentially untightened.
- Enabling `exact_gmi_node_max_depth > 0` re-solves node LPs with appended
  subtree cuts and can be slower when cuts do not prune enough nodes (`Sched4
  nodeGMI(d=2)`: `22.809 -> 60.228 ms`), and on 1/120 seeded models in the
  combined `all_v015` profile triggers a fail-closed `UncertifiedSolution` from
  simplex verification.
- Zero-tolerance source feasibility is never weakened; non-dyadic equality
  continuous optima still fail closed with `IntegralRelaxationNumericalFailure`,
  and per-node certificates/cuts are not a global replayable MILP proof log.
