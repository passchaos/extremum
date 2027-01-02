# Extremum v0.2.5 Qualification & Verification Report — frozen v2

## Scope & Provenance

Extremum v0.2.5 builds on base `HEAD == 39c7f2513ea33a1eab61706870b752ae3501c30d` (`v0.2.4`) with two pure-Zig, zero-dependency, CPU-only engineering pillars:

1. **Pillar 1 — Hyper-Sparse Gilbert–Peierls Topological DFS FTRAN/BTRAN & Markowitz Minimum-Degree Bucket Sparse LU (`src/dual_simplex.zig`)**:
   - Upgrades `SparseFactor` with genuine **Gilbert–Peierls iterative topological DFS reach** (`ftranSparse`, `btranSparse`, `ftranScaledUnitSparse`) for sparse RHS inputs (unit vectors `e_j`, single sparse matrix columns `A_j`, and sparse pivot rows), avoiding `O(m)` dense scans when `nnz(result) << m` while keeping exact bit-identical `f64` arithmetic, O(1) monotonic timestamp scatter/gather workspace reset, automatic density-threshold fallback, and **zero per-pivot heap allocations**.
   - Adds **Markowitz minimum-degree bucket pivot selection** (`(row_deg - 1) * (col_deg - 1)` with explicit row/column active incidence lists, O(1) singleton elimination, and threshold stability `|piv| >= thresh * col_max`) plus precomputed CSC/CSR transpose factor patterns (`lt_ptr`, `lt_idx`, `ut_ptr`, `ut_idx`, `l_ptr`, `u_ptr`).
   - Exposes `dual_simplex.Options.use_hyper_sparse: bool = true` and `dual_simplex.Stats` diagnostics (`lu_nnz`, `ftran_sparse_calls`, `btran_sparse_calls`, `ftran_dense_fallbacks`, `btran_dense_fallbacks`).
   - **Ironclad soundness contract preserved**: every final `.optimal`, `.infeasible`, or `.unbounded` termination and every warm-basis admission refactorizes fresh (`lu.updateCount() == 0`) and passes through unchanged Banach/Neumann `certifyBasisInverse` (`rho <= 0.5`, exact 4352-bit residuals, rigorous dual/reduced-cost enclosures) and strictly untouched `src/certificate.zig`.
2. **Pillar 2 — Opt-In Exact-Rational 2-Row Aggregated MIR Cuts (`src/exact_aggr_cuts.zig`, wired opt-in into `src/milp.zig`)**:
   - Implements checked `i128` (`rational_basis.Rational`) 2-row constraint aggregation (`m1 * row_i + m2 * row_j` with coprime positive multipliers `1 <= m1, m2 <= max_mult`) across 3 deterministic tiers: (1) continuous variable cancellation (prioritizing **free** continuous variables where 1-row MIR emits 0 cuts), (2) shared integer variable cancellation, and (3) unit `(1, 1)` tight-row aggregation around fractional integer variables.
   - Applies exact Marchand–Wolsey c-MIR/MIR rounding, clears denominators to primitive `i128` integers (`gcd == 1`), verifies lossless binary64 storage and strict LP violation via exact `certificate.Sum`, and independently replays every step on the **ORIGINAL unrelaxed MILP** via `AggrMirProof.verify`.
   - Strictly **opt-in** (`milp.Options.exact_aggr_cuts: bool = false`, keeping default MILP behavior bit-compatible with v0.2.4), guarded by pre-callback snapshots + sticky `ClockGuard` (`error.SourceMutated`) and single-`defer` OOM-atomic rollback (0 leaks under exhaustive `std.testing.checkAllAllocationFailures`).

### Provenance & Hard Constraints

- Base Git HEAD: `39c7f2513ea33a1eab61706870b752ae3501c30d` (**0 commits, 0 pushes**).
- Compiler: `/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig` (**Zig 0.16.0**).
- Host: Linux aarch64, **CPU-only (0 GPU runs)**, `.dependencies = .{}`, zero C ABI/FFI.
- Trusted `src/certificate.zig`: **strictly untouched, 329 lines**, SHA-256 `e6a37190b574c90f1937bec2c232c621dd68ddba036995639c6d581a8064f27f`.
- Baseline preserved intact (read-only): `/nav_env/Temp/extremum-v024-frozen-v3`.
- Sealed artifact: `/nav_env/Temp/extremum-v025-frozen-v2` with `SOURCE_MANIFEST.sha256` and `chmod -R a-w` (`0` writable files/dirs); obsolete `extremum-v025-frozen-v1` removed.
- **Independent-Audit Closure (`v2`)**:
  - Removed the function-scope `defer` recording `derive_ns` in `exact_aggr_cuts.derivePair` and recorded `derive_ns` explicitly before `verify_start` and before error-path `guard.check()`, ensuring **zero** `Clock.now` callbacks execute after the final `guard.check()` and eliminating double-counting of `verify_ns` inside `derive_ns`. Added an exhaustive tick-sweep regression test (`stats != null`, persistent & transient mutations on both `m` and `x_lp` across every tick `1..N`, plus overshoot check, error-path tick-sweep, and `separateVerifiedOnOriginal` tick-sweep).
  - Updated `SparseFactor` transpose/CSR field names in `bench/V025_VERIFICATION.md` and `docs/hyper_sparse_and_aggr_cuts.md` to match actual struct fields (`lt_ptr`, `lt_idx`, `ut_ptr`, `ut_idx`, `l_ptr`, `u_ptr`).
- Files added: `src/exact_aggr_cuts.zig`, `src/exact_aggr_cuts_test.zig`, `examples/hypersparse_aggr_cuts.zig`, `docs/hyper_sparse_and_aggr_cuts.md`, `bench/v025.zig`, `bench/v025_oracle.zig`, `bench/fraction_v025.py`, `bench/V025_VERIFICATION.md`.
- Files updated: `src/dual_simplex.zig`, `src/dual_simplex_test.zig`, `src/milp.zig`, `src/root.zig`, `build.zig`, `build.zig.zon`, `README.md`.

---

## Qualification Gates

Disk space verified prior to qualification: `/` **59 GiB** free, `/nav_env` **133 GiB** free (`>30 GiB` requirement met). Fresh, isolated `/tmp` local/global caches were used for every build mode.

| Gate | Result |
|---|---|
| Debug `zig build test --summary all` | **306/306 passed**, 3/3 steps, **0 leaks** (run 5m, MaxRSS 1G, total 379.85s) |
| ReleaseSafe `zig build test --summary all` | **306/306 passed**, 3/3 steps, **0 leaks** (run 42s, MaxRSS 1G, total 176.76s) |
| ReleaseFast `zig build test --summary all` | **306/306 passed**, 3/3 steps, **0 leaks** (run 33s, MaxRSS 1G, total 196.66s) |
| All public ReleaseSafe examples | **14/14 passed**, 42/42 steps (`example-hypersparse-aggr-cuts` + all 13 prior examples) |
| Static ReleaseSafe CLI (`extremum`) | **0.2.5**, static aarch64 ELF, **NO_INTERP_NO_DYNAMIC**, SHA-256 `1a5d63a16ed32f8832b3ddcfef665981e098c42d748a051671c2d648a5be678c` |
| CLI `solve examples/linear.mps` | optimal, objective `-10.000000000000`, 2 iterations, `certificate=verified` |
| CLI `solve examples/knapsack.lp` | optimal, objective `9.000000000000`, 1 node, bound `9.000000000000` |
| `zig fmt --check .` & `git diff --check` | **PASS** |
| `src/certificate.zig` integrity & zero deps | **PASS** (`329` lines, SHA-256 unchanged, `.dependencies = .{}`) |

Exhaustive `std.testing.checkAllAllocationFailures` covers Markowitz degree-bucket LU factorization, Gilbert–Peierls sparse FTRAN/BTRAN with Forrest–Tomlin updates, `exact_aggr_cuts.derivePair`, `exact_aggr_cuts.AggrMirProof.verify`, `exact_aggr_cuts.separateVerifiedOnOriginal`, and opt-in MILP `exact_aggr_cuts` integration — **0 leaks** across all allocation failure points.

---

## Independent Python `fractions.Fraction` Adversarial Oracles

### 1. New v0.2.5 Adversarial Oracle (`bench/fraction_v025.py`)

Covers **162 cases** across 5 families:
- **48** Hyper-Sparse Gilbert–Peierls DFS FTRAN/BTRAN & Markowitz LU cold LPs (`use_hyper_sparse = true` vs `false` bit-for-bit parity, banded `n = 16..256`, coupled `n = 32..128`, ill-scaled/ranged/fixed/free/maximize/offset, infeasible Farkas, unbounded rays, `allow_cold_fallback = false`, exact `Fraction` Gaussian elimination on both bases).
- **24** warm-start bound+cut reoptimization chains (**48** warm steps) under hyper-sparse Gilbert–Peierls + Forrest–Tomlin + DSE.
- **48** exact-rational 2-row aggregated MIR cut cases (`derivePair` + `separateVerifiedOnOriginal`): unit & non-unit continuous-slack cancellation (`mult` up to `5`), **12 FREE continuous variable** cancellation cases (`s in (-inf, +inf)`), lower/equality row orientations, and Tier-3 `(1, 1)` tight-row aggregations — verified by BOTH full step-by-step Python `Fraction` proof replay AND **exhaustive integer feasibility enumeration** across **101** admitted cuts and **569** feasible integer points (**0 invalid cuts**).
- **24** opt-in MILP `exact_aggr_cuts = true` (`threads = 1` vs `threads = 2` parity) vs default `exact_aggr_cuts = false` (exact Python `Fraction` brute-force integer optimum match, zero-tolerance original feasibility).
- **18** forged singular / dual-violating basis witnesses (100% rejected by unchanged Banach verifier under Markowitz LU + hyper-sparse `ftranScaledUnitSparse`).

| Oracle Suite | Cases | Forgeries Rejected | Cold Fallbacks | Violations | Cross-Mode Digest (`Debug == RS == RF`) |
|---|---:|---:|---:|---:|---|
| **`bench/fraction_v025.py`** (new) | **162** (`48` LP, `48` warm, `48` aggr / `101` cuts / `569` int pts, `24` MILP, `18` sing) | **1,152 / 1,152** | **0** | **0** | `40a9685b143711321527a8604ec73ef3dd6eb8d4d69086b116ae3b639b3fc42e` (corpus `aa29688a...`) |
| **`bench/fraction_v024.py`** (regression) | **198** (`124` LP, `64` warm, `24` MILP, `18` sing) | **886 / 886** | **0** | **0** | `25b502e241c421657494104af866fb9be0cddf4d204c67c82b4ad495a584fb49` (corpus `b8deed2d...`) |
| **`bench/fraction_v023.py`** (regression) | **302** (`189` LP, `124` warm, `24` MILP, `21` LA) | **2,153 / 2,153** | **0** | **0** | `1939da4844161a1c5832a8d281f9d97760ba26c3f46ee6e8f8dffa9894650f4e` (corpus `acb63091...`) |
| **Combined Total** | **662** | **4,191 / 4,191** | **0** | **0** | **100% Bit-Exact Across All 3 Modes** |

---

## Paired Interleaved ReleaseFast CPU Benchmarks

All benchmarks run on CPU only (`0` GPU work) with **5 strictly interleaved alternating repeats**; every LP solve passes untouched `src/certificate.zig` + Banach `certifyBasisInverse` verification, and every MILP solve passes zero-tolerance `milp.feasible(m, x, 0.0, true)`.

### 1. Cross-Version Paired Interleaved Comparison: Live `v0.2.5` vs Frozen `/nav_env/Temp/extremum-v024-frozen-v3`

Compiled from identical harness code against read-only frozen `v0.2.4` and live `v0.2.5` with `-OReleaseFast`, executed in alternating `(v0.2.4, v0.2.5) / (v0.2.5, v0.2.4)` order:

| Case | Frozen `v0.2.4` p50 (ms) | Live `v0.2.5` p50 (ms) | Speedup (`v0.2.4 / v0.2.5`) | `v0.2.4` `[min..max]` | `v0.2.5` `[min..max]` | Objective |
|---|---:|---:|---:|---:|---:|---|
| `SmallLP16` | 1.007 | 1.014 | **0.99x** | `[0.968..1.010]` | `[0.988..1.039]` | EXACT |
| `SparseLP128` | 6.432 | 6.357 | **1.01x** | `[6.403..7.656]` | `[6.241..7.489]` | EXACT |
| `SparseLP256` | 14.112 | 13.332 | **1.06x** | `[14.081..14.199]` | `[13.187..19.320]` | EXACT |
| `SparseLP512` | 33.319 | 30.036 | **1.11x** | `[33.153..33.331]` | `[29.722..31.846]` | EXACT |
| `SparseLP1024` | 88.271 | 77.028 | **1.15x** | `[87.936..88.829]` | `[74.056..83.194]` | EXACT |
| `SparseLP2048` | 280.071 | 226.736 | **1.24x** | `[277.869..286.806]` | `[221.080..234.261]` | EXACT |
| `CoupledLP256` | 34.854 | 34.179 | **1.02x** | `[34.657..34.914]` | `[33.891..34.315]` | EXACT |
| `CoupledLP512` | 107.453 | 104.751 | **1.03x** | `[107.130..107.857]` | `[104.417..105.300]` | EXACT |
| `PresolveLP960_raw` | 47.088 | 42.863 | **1.10x** | `[45.930..47.279]` | `[41.508..43.472]` | EXACT |
| `PresolveLP960_pre` | 49.344 | 46.288 | **1.07x** | `[47.953..51.047]` | `[45.095..46.812]` | EXACT |
| `SparseMILP80` | 120.198 | 117.754 | **1.02x** | `[118.797..120.566]` | `[116.660..118.495]` | EXACT |
| `SparseMILP160` | 266.010 | 260.977 | **1.02x** | `[262.347..267.217]` | `[257.897..270.047]` | EXACT |
| `SparseMILP256` | 508.688 | 491.640 | **1.03x** | `[497.444..523.675]` | `[482.127..493.679]` | EXACT |

### 2. In-Tree `bench-v025` ReleaseFast: Hyper-Sparse Gilbert–Peierls vs Dense FTRAN/BTRAN & Certificate Floor Breakdown

| Case | `n`, `rows` | `dense_lu` p50 (ms) | `hyper_gp` p50 (ms) | `dense / hyper` | External `sol.verify` p50 (ms) | `lu_nnz` | Sparse Hits (`f_sp / f_dn`, `b_sp / b_dn`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `SmallLP16` | 16, 9 | 0.754 | 0.741 | **1.02x** | 0.599 | 16 | `18/4`, `8/1` |
| `SparseLP64` | 64, 39 | 3.001 | 2.949 | **1.02x** | 2.294 | 66 | `86/0` (100%), `35/0` (100%) |
| `SparseLP128` | 128, 79 | 6.274 | 6.156 | **1.02x** | 4.857 | 207 | `178/0` (100%), `73/0` (100%) |
| `SparseLP256` | 256, 159 | 13.600 | 13.122 | **1.04x** | 10.452 | 500 | `364/0` (100%), `150/0` (100%) |
| `SparseLP512` | 512, 319 | 31.210 | 29.432 | **1.06x** | 24.427 | 1,314 | `726/0` (100%), `299/0` (100%) |
| `SparseLP1024` | 1024, 639 | 82.128 | 74.947 | **1.10x** | 64.714 | 4,359 | `1490/0` (100%), `604/0` (100%) |
| `SparseLP2048` | 2048, 1279 | 248.547 | 219.638 | **1.13x** | 195.364 | 14,428 | `2972/0` (100%), `1204/0` (100%) |
| `CoupledLP256` | 256, 171 | 33.743 | 33.442 | **1.01x** | 29.572 | 947 | `206/111` (65%), `110/16` (87%) |
| `CoupledLP512` | 512, 342 | 105.071 | 103.549 | **1.01x** | 96.132 | 2,591 | `534/81` (87%), `222/21` (91%) |

**Honest Certificate-Floor Disclosure**: On `SparseLP2048`, untouched dense canonical `src/certificate.zig` verification + `buildBasisCertificate` accounts for `195.4 ms` (`89%` of v0.2.5's `219.6 ms` total wall time). Subtracting that shared certification floor, the pure dual simplex + Markowitz LU solve drops from `~84.7 ms` (frozen `v0.2.4`) and `~53.2 ms` (`v0.2.5 dense_lu`) down to **`~24.3 ms`** (`v0.2.5 hyper_gp`) — a **~2.2x–3.5x** inner-engine acceleration! On `CoupledLP512`, `96.1 ms` (`93%`) is the certificate floor, leaving only `~7.4 ms` for the entire 243-pivot solve. On tiny `SmallLP16`, Markowitz + DFS overhead vs v0.2.4 is `+7 us` (`0.99x`, noise-level).

### 3. In-Tree `bench-v025` ReleaseFast: Opt-In Exact-Rational 2-Row Aggregated MIR Cuts & Sparse MILP Re-Optimization

| Case | `base_dual` p50 (nodes) | `exact_mir1` p50 (nodes, cuts) | `exact_aggr2` p50 (nodes, cuts) | `mir1+aggr2` p50 (nodes, cuts) | `base / aggr2` | `base / mir1+aggr2` |
|---|---:|---:|---:|---:|---:|---:|
| `AggrCancelMILP6` | 20.599 ms (27) | 15.054 ms (15, 2) | **5.682 ms (1, 7)** | 7.315 ms (1, 2+4) | **3.63x** | **2.82x** |
| `AggrCancelMILP8` | 127.137 ms (171) | 49.140 ms (45, 2) | 46.542 ms (11, 10) | **33.494 ms (11, 2+6)** | **2.73x** | **3.80x** |
| `AggrCancelMILP10` | 101.729 ms (115) | 47.358 ms (19, 5) | **12.947 ms (1, 12)** | 17.353 ms (1, 5+6) | **7.86x** | **5.86x** |
| `AggrCancelMILP12` | 277.404 ms (263) | 183.197 ms (129, 5) | 117.070 ms (39, 15) | **114.374 ms (43, 5+7)** | **2.37x** | **2.43x** |
| `FreeCancelMILP8` | 177.750 ms (105) | 178.395 ms (105, **0**) | **123.131 ms (1, 8)** | 123.611 ms (1, 0+8) | **1.44x** | **1.44x** |

- On `FreeCancelMILP8` (where every linking slack is a **FREE** continuous variable `s in (-inf, +inf)`), 1-row `exact_mir` is mathematically forced to skip every block row (`0` cuts, `105` nodes, `178.4 ms`), while 2-row `exact_aggr_cuts` cancels all 8 free variables, admits `8` exact cuts verified on the original unrelaxed MILP, and solves at the **root (`1` node, 105x fewer nodes, `123.1 ms`, 1.44x faster)**. (Honest note: exact rational pair-checking + free-variable split root cut-loop re-solves take `~120 ms` at the root, moderating wall speedup relative to the `105x` node reduction.)
- On `SparseMILP80 / 160 / 256` (`use_barrier_crossover_root + use_sparse_dual_reopt` vs baseline MILP): **1.07x** (`125.376 -> 117.590 ms`), **1.46x** (`373.400 -> 256.136 ms`), and **2.05x** (`997.319 -> 486.003 ms`, `35` nodes, `39` warm starts, `f_sp = 139`, `b_sp = 5065`).
