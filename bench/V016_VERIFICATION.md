# Extremum v0.1.6 Qualification & Verification Record

Platform: Linux aarch64 (CPU-only; 0 GPU runs).
Toolchain: pure Zig `0.16.0` (`/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig`),
zero external dependencies, zero C ABI.
Baseline commit: published v0.1.5 (`fc205e56c806b43b5d8e5c7afdf80dc87a389e5e`).

## Scope Qualified in v0.1.6

1. **All 4 minor non-blocking v0.1.5 independent-audit observations resolved**:
   - `src/milp.zig`: widened `recordContinuousNeighbors` guard from `o.exact_gmi`
     to `o.exact_gmi or o.exact_presolve or o.exact_probe or o.exact_cover`, with
     dedicated 1T/4T regression test (`5z >= 1`, `exact_presolve = true, exact_gmi = false`)
     recovering exact `0.2` from outward `fl_down(1/5)` instead of failing closed.
   - `src/milp.zig` & `docs/rational_presolve.md`: `.reliability` probing count
     now checks **pre-observation** `@min(down_obs[j], up_obs[j]) < o.reliability`
     (so `reliability = 1` performs 1 strong-branching probe on unobserved
     candidates instead of 0) and scans non-top unreliable candidates up to
     `strong_candidates` even when `chosen_initial` is already reliable, while
     preserving deterministic `1T == 4T` parity and `.most_fractional` default-off
     bit identity.
   - `bench/v015.zig`: fixed swapped disjunctive `y_p` polarity comment (`y_p = 1 => s_b >= s_a + dur[a]`).
   - `src/rational_presolve.zig` & `docs/rational_presolve.md`: clarified
     `Result.verify` scope (structural source equivalence, inward/outward bound
     monotonicity, integrality/binary domain validity, and `farkas.verify` when
     attached — not a full step-by-step FBBT/probing derivation trace).
2. **Checked exact-rational 0–1 knapsack cover cuts + sequential lifting**
   (`src/exact_cover.zig`, exported as `extremum.exact_cover`, wired opt-in via
   `milp.Options.exact_cover: bool = false`):
   - Exact `Rational` (`i128` / `i256`) row conversion from `<=` (`.upper`) and
     `>=` (`.lower`) constraints with negative-binary complementation (`y_i = 1 - x_j`)
     and bounded continuous/integer relaxation (failing closed on unbounded
     non-binary terms or `i128` overflow).
   - Minimal cover separation (`sum_{i in C} w_i > c` and `sum_{i in C \ {r}} w_i <= c`
     in `i256`) + exact sequential lifting (`exactMaxKnapsackValue`) + self-contained
     `CoverProof.verify(source)` + `Clock.now` source-mutation guard + atomic
     batch staging.
3. **Exact-rational 0–1 binary probing** (`rational_presolve.Options.probe_binary = false`,
   `milp.Options.exact_probe = false`):
   - Tentatively fixes unfixed binary variables to `0` and `1` and runs bounded
     exact-rational FBBT: fixes `x_j = 1` on `0`-branch contradiction, fixes
     `x_j = 0` on `1`-branch contradiction, certifies global `.infeasible`
     (`binary_probe_conflict`) when both branches contradict, and intersects
     valid implications across both feasible branches (`[min(lo_0, lo_1), max(hi_0, hi_1)]`
     with inward integer / outward continuous binary64 rounding).
4. **Trusted kernel invariance**: `src/certificate.zig` remains byte-identical
   to `fc205e56` (`329` lines, `std`-only, SHA-256
   `e6a37190b574c90f1937bec2c232c621dd68ddba036995639c6d581a8064f27f`).

## Verification Gates Executed

### 1. Core Test Suite (Fresh Explicit Caches, Three Optimization Modes)

- `zig build test` in `Debug`, `ReleaseSafe`, and `ReleaseFast`:
  **157/157 passed** in all three modes (`std.testing.allocator`, zero leaks),
  including:
  - Regression tests for v0.1.1 extreme-scale `1e16 * x0 + 3 * x1 + 3 * x2 <= 1e16 + 4`
    (verifying `{0,1}` is not falsely treated as a cover and `{0,1,2}` is minimal)
    and `<= 1e16 + 6` (`error.NoCover`).
  - Singleton minimal cover (`|C| == 1`, `cover_rhs = 0`) regression tests across
    `.upper` (`5*x0 + 2*x1 <= 4`), `.lower` complemented (`5*x0 - 2*x1 >= 1`,
    `2*x1 + 2*x2 <= 3` with default `cuts = true` and `cuts = false`, `1T` & `4T`),
    `capacity == 0`, 32-round continuous presolve chains + `exact_cover = true`,
    and `CoverProof.verify` forged non-cover `lifted_coeffs[li] > cover_rhs` rejection.
  - Sequential cover lifting (`5x0 + 5x1 + 5x2 + 9x3 + 12x4 <= 12` lifting to
    `x0 + x1 + x2 + 2x3 + 2x4 <= 2`), negative binary complementation + `>=` lower
    row + continuous/integer relaxation, and `CoverProof.verify` negative controls
    (forged over-lifted `alpha`, tampered float `rhs`/coefficients, unbounded
    continuous `error.UnboundedNonBinary`).
  - Full **12-class `Model` mutation x 9 observation points (`0..8`)** `Clock.now`
    suite on `exact_cover.separate` (verifying 0 cuts admitted on any mid-solve mutation).
  - Exhaustive `std.testing.checkAllAllocationFailures` OOM suites on both
    `exact_cover` + MILP integration and `probe_binary = true` + `tightenInPlace`
    zero-mutation rollback.
  - Regression tests for `exact_presolve = true, exact_gmi = false` (`5z >= 1`
    recovering `0.2`), `reliability = 1` pre-observation probing (`1T == 4T`),
    and 0–1 binary probing forced fixings, global parity conflicts, and non-dyadic
    continuous branch-union bounds (`[fl_down(1/3), fl_up(4/5)]`).
- `zig fmt --check build.zig src bench examples` & `git diff --check`: **PASS**.

### 2. Independent Python `fractions.Fraction` Oracles (160-Model & 180-Model Corpora)

Compiled identical 160-model driver (**80 `.minimize` + 80 `.maximize`** across
curated edge cases, multi-dimensional 0–1 knapsacks with negative-binary
complementation and continuous slacks, generalized assignment `GAP`, binary set
packing with conflict implications, and disjunctive DAG scheduling) against
published v0.1.5 (`fc205e56c806b43b5d8e5c7afdf80dc87a389e5e`) and candidate
v0.1.6 across `Debug`, `ReleaseSafe`, and `ReleaseFast`:

- Cross-mode byte identity (`Debug == ReleaseSafe == ReleaseFast`): **PASS**
  (JSONL SHA-256 `4dc4fbb593131d289ef3eaf8044edd2f4faa56d91636429db5d61e44b864b0e2`).
- Exhaustive exact integer-fiber enumeration: **160/160** models completely
  enumerated (**4,432** exact rational integer-fiber vertices).
- **Exact-rational knapsack cover cut soundness**:
  - **619** admitted cover cuts (**257** with sequential lifting enabled) checked
    against every feasible integer-fiber vertex (**9,765** exact `Fraction`
    inequality evaluations): **0 invalid cuts**.
  - On the 160-model corpus (`cuts = false` baseline), sequential lifting
    (`cover_lifted_1t`) reduced total branch-and-bound nodes from **994**
    (`cover_unlifted_1t`, 264 cuts) and **1,343** (`nocuts_1t`) down to **360
    nodes** (216 cuts), solving **160/160** models vs **139/160** for `nocuts_1t`.
- **Exact 0–1 binary probing soundness**:
  - **74** models tightened, **4** proved infeasible early in `0` relaxation nodes,
    **27** binary variables fixed, **83** continuous/integer branch-union bound
    tightenings;
  - **4,432/4,432** exact vertex-inclusion checks passed (**0 excluded feasible
    vertices**, **0 false `infeasible` claims**).
- **Combined v0.1.6 profile (`all_v016_1t` / `all_v016_4t`)**:
  - Verified **160/160** models (`0` fail-closed errors) in **172 total nodes**
    (down **83.9%** from `default_1t`'s `1,072` nodes and **75.7%** from
    `v015_gmi_dual_1t`'s `708` nodes).
- **Bit-for-bit default-off parity vs published v0.1.5 (`fc205e56`)**:
  - **800/800** shared profile runs (`default_1t`, `default_4t`, `nocuts_1t`,
    `v015_gmi_dual_1t`, `v015_gmi_dual_4t` x 160 models): **0 diffs** across
    status, objective bits, bound bits, primal vector bits, nodes, cuts, and
    stats (with all v0.1.6 stats strictly `0` when disabled).
- **Parallel `1T == 4T` parity across all v0.1.6 modes**:
  - **1,120/1,120** pairs (`7` parallel pairs x 160 models): **0 mismatches**.
- Total 160-model MILP profile runs verified: **2,329** verified, **71** explicit
  fail-closed errors, **0 soundness violations**.
- **Independent Audit 180-Model Corpus Replay (`extremum_v016_verifier-c081`)**:
  - `Debug == ReleaseSafe` JSONL SHA-256 `84fcf4cd0836a1025babe5c561fa24783681d3c5c8444a8330492cd3eff52734`;
  - **180/180** models enumerated (**18,011** exact rational vertices), **259**
    admitted cover cuts (`124` unlifted + `135` lifted) across **16,216** `Fraction`
    evaluations (**0 invalid cuts**, **0 `InvalidCoverProof` errors**), **`0/18,011`**
    excluded probing vertices, **`0/900`** v0.1.5 parity diffs, **`0/1,800`**
    `1T == 4T` mismatches, and **3,669** verified MILP runs (**0 soundness violations**).

### 3. Paired Performance Measurements (`ReleaseFast`, CPU-only)

#### Default-Mode Parity Timing: Published v0.1.5 (`fc205e56`) vs Candidate v0.1.6

1 warmup + 5 timed runs (`ReleaseFast`, single-threaded default options):

| Benchmark | Published v0.1.5 p50 (min..max) | Candidate v0.1.6 p50 (min..max) | Nodes / Cuts (v0.1.5 -> v0.1.6) |
|---|---:|---:|---|
| `K8 default` | 382.530 ms (381.551..384.494) | 371.055 ms (370.198..372.411) | 91 / 0 -> 91 / 0 |
| `Knap18 default` | 373.810 ms (373.470..374.179) | 372.268 ms (371.665..372.994) | 705 / 3 -> 705 / 3 |
| `Knap24 default` | 145.020 ms (144.986..145.135) | 144.411 ms (144.342..144.488) | 185 / 3 -> 185 / 3 |

#### Paired v0.1.6 Suite (`zig build bench-v016 -Doptimize=ReleaseFast`, 5 repeats)

| Instance / Profile | p50 ms (min..max) | Nodes | Cuts | Exact Cover (Lifted Vars) | Presolve Tight (Probe Fix / Bnd) | Notes |
|---|---:|---:|---:|---:|---:|---|
| `ConfPack16 default (v0.1.5)` | 134.372 (134.221..134.650) | 299 | 2 | 0 (0) | 0 (0 / 0) | Baseline |
| `ConfPack16 exact_presolve` | 134.557 (134.455..134.657) | 299 | 2 | 0 (0) | 0 (0 / 0) | Neutral: plain FBBT misses two-row parity conflict |
| `ConfPack16 exact_probe` | **50.639** (50.620..50.725) | **115** | 2 | 0 (0) | 4 (4 / 0) | **2.65x faster** (fixes 4 conflict binaries at root) |
| `ConfPack16 probe + exact_cover` | **3.939** (3.932..4.067) | **1** | 4 | 2 (9) | 4 (4 / 0) | **34.11x faster** (closes at root node!) |
| `GAP3x10 default (v0.1.5)` | 421.124 (420.301..424.116) | 285 | 13 | 0 (0) | 0 (0 / 0) | Baseline |
| `GAP3x10 no-cuts baseline` | 557.222 (556.982..563.772) | 377 | 0 | 0 (0) | 0 (0 / 0) | Pure B&B without cuts |
| `GAP3x10 exact_cover (lifted)` | **364.149** (363.283..364.702) | **195** | 15 | 15 (32) | 0 (0 / 0) | **1.53x faster** vs no-cuts (`377 -> 195` nodes); **1.16x faster** vs default |
| `GAP3x10 default + exact_cover` | 431.252 (431.111..433.133) | 259 | 29 | 16 (34) | 0 (0 / 0) | Fewer nodes (`285 -> 259`), **+2.4% slower** from 29-cut LP size |
| `GAP3x10 cov+probe+rel(1)` | **153.007** (152.970..153.065) | **95** | 29 | 16 (34) | 0 (0 / 0) | **2.75x faster** (`285 -> 95` nodes) |
| `Knap24 default (v0.1.5)` | 144.916 (144.845..145.319) | 185 | 3 | 0 (0) | 0 (0 / 0) | Baseline |
| `Knap24 exact_cover (lifted)` | 357.697 (357.478..359.486) | 251 | 7 | 7 (45) | 0 (0 / 0) | **Slower** alone: lifted cuts shift fractional LP tie-breaking (`185 -> 251` nodes) |
| `Knap24 cov+probe+rel(1)` | **125.509** (125.485..125.547) | **93** | 9 | 6 (45) | 0 (0 / 0) | **1.15x faster**, **-49.7% nodes** (`185 -> 93`) |
| `Knap18 default (v0.1.5)` | 375.054 (373.997..378.418) | 705 | 3 | 0 (0) | 0 (0 / 0) | Baseline |
| `Knap18 exact_cover (no lift)` | 489.382 (489.205..490.203) | 609 | 5 | 5 (0) | 0 (0 / 0) | Fewer nodes (`705 -> 609`), **slower** per-LP dictionary cost |
| `Knap18 exact_cover (lifted)` | 885.324 (885.058..889.128) | 969 | 6 | 6 (30) | 0 (0 / 0) | **Slower**: degenerate LP tie shift increases most-fractional tree |
| `Knap18 cov+probe+rel(1)` | 437.735 (437.517..437.945) | 613 | 9 | 6 (30) | 0 (0 / 0) | Fewer nodes (`705 -> 613`), **1.17x slower** than default |
| `K8 default (v0.1.5)` | 374.652 (373.311..375.152) | 91 | 0 | 0 (0) | 0 (0 / 0) | Baseline |
| `K8 reliability(1)` | **192.350** (191.592..193.952) | **33** | 0 | 0 (0) | 0 (0 / 0) | **1.95x faster** (`91 -> 33` nodes; pre-obs `reliability=1` beats `reliability=2` `37` nodes / `203.815 ms`) |
| `K8 exact_cover` | 405.106 (404.853..405.408) | 91 | 0 | 0 (7) | 0 (0 / 0) | **+8.1% slower** (big-M DAG rows yield 0 violated cover cuts) |
| `K8 exact_probe` | 392.947 (392.825..394.819) | 91 | 0 | 0 (0) | 0 (0 / 0) | **+4.9% slower** (big-M topological vars do not fix at root) |
| `DagSched12 default (v0.1.5)` | 260.660 (260.556..262.049) | 221 | 0 | 0 (0) | 0 (0 / 0) | Baseline |
| `DagSched12 exact_presolve` | **60.520** (60.468..60.793) | 55 | 0 | 0 (0) | 105 (0 / 0) | **4.31x faster** |
| `DagSched12 exact_probe` | 79.451 (79.356..79.484) | 69 | 0 | 0 (0) | 131 (0 / 26) | Tightens +26 branch-union bounds, slightly slower than plain FBBT (`79.5` vs `60.5 ms`) |
| `DagSched12 reliability(1)` | **69.384** (69.345..69.470) | **39** | 0 | 0 (0) | 0 (0 / 0) | **3.76x faster** |
| `DagSched12 probe+cov+rel(1)` | **57.327** (57.315..57.419) | **33** | 0 | 0 (0) | 131 (0 / 26) | **4.55x faster** (`221 -> 33` nodes) |
| `DagSched16 default (v0.1.5)` | 878.524 (876.321..881.833) | 377 | 0 | 0 (0) | 0 (0 / 0) | Baseline |
| `DagSched16 exact_presolve` | 230.569 (230.059..230.844) | 147 | 0 | 0 (0) | 150 (0 / 0) | **3.81x faster** |
| `DagSched16 exact_probe` | **192.365** (191.865..195.598) | **117** | 0 | 0 (0) | 198 (0 / 48) | **4.57x faster** (+48 branch-union bounds beat plain FBBT `147 -> 117` nodes!) |
| `DagSched16 reliability(1)` | **159.887** (159.638..160.852) | **61** | 0 | 0 (0) | 0 (0 / 0) | **5.49x faster** |
| `DagSched16 probe+cov+rel(1)` | **107.678** (107.642..107.907) | **39** | 0 | 0 (0) | 198 (0 / 48) | **8.16x faster** (`377 -> 39` nodes) |

### Honest Tradeoff & Limitation Disclosure

1. **Multi-knapsack LP degeneracy (`Knap18` / `Knap24`)**: while `exact_cover`
   cuts solve `ConfPack16` at the root (`34.11x` speedup), cut `GAP3x10` nodes
   from `377 -> 195` (`1.53x` faster than no-cuts), and shrink the 160-model
   corpus from `1,343 -> 359` nodes, adding dense lifted cover rows on `Knap18`
   and `Knap24` under default `.most_fractional` branching shifts fractional LP
   tie-breaking onto a larger tree (`705 -> 969` and `185 -> 251` nodes) and
   increases per-node simplex solve cost. Pairing with `.reliability` (`Knap24 cov+probe+rel(1)`)
   cuts nodes in half (`185 -> 93`, `125.5 ms` vs `144.9 ms`), whereas `Knap18 cov+probe+rel(1)`
   still takes `437.7 ms` vs `375.1 ms` despite fewer nodes (`613` vs `705`).
2. **Non-knapsack / big-M overhead (`K8`, `DagSched12`)**: enabling `exact_cover`
   or `exact_probe` on `K8` adds `+8.1%` / `+4.9%` root overhead with `0` admitted
   cuts/fixings; on smaller `DagSched12`, `exact_probe` tightens `26` extra bounds
   beyond plain `exact_presolve` (`131` vs `105`) yet runs slightly slower (`79.5 ms`
   vs `60.5 ms`), whereas on larger `DagSched16` those `48` extra branch-union
   bounds pay off (`192.4 ms` / `117` nodes vs `230.6 ms` / `147` nodes). Both
   `exact_cover` and `exact_probe` therefore remain strictly **opt-in (`false` by default)**.
