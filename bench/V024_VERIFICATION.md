# Extremum v0.2.4 Qualification & Verification Report — frozen v3

## Scope & Provenance

Extremum v0.2.4 builds on base `HEAD == 6955fe233659dec6ad5712a8389028537ea4a5a6` (`v0.2.3`) with three pure-Zig, zero-dependency, CPU-only engineering pillars:

1. **Closure of `704f`'s two numerical edge cases in `src/dual_simplex.zig`**:
   - Guards `if (e.z[j] != 0.0)` prior to `std.math.ldexp(e.z[j], shift)` in Phase-I recession-ray scaling (eliminating Zig 0.16.0's `ldexp(0.0, shift >= 54) -> 2^(shift - 1077)` artifact on rays with `|c^T z| <= 2^-60`).
   - Adds exact power-of-two ray scaling for `m_orig == 0` unconstrained models with tiny negative costs (and tiny positive costs on `lower = -inf` variables), plus exact 1-sparse coordinate ray detection and zero-tolerance (`primal_tol = 0.0`) all-logical corner initialization in `runZeroCostFeasibility`.
2. **Pillar 1 — Sparse Forrest–Tomlin Rank-1 LU Updates & Incremental Dual Steepest-Edge (DSE) Updates (`src/dual_simplex.zig`)**:
   - Flat-pool sparse Forrest–Tomlin updates (`applyForrestTomlin`) with upfront atomic OOM-safe capacity reservation, O(1) lazy row elimination (`row_elim_step` / `col_birth`), multiplier/pivot-growth drift checks, and bounded `lu_max_updates` refactorization.
   - Exact-formula incremental DSE weight updates (`gamma_i' = gamma_i - 2 (alpha_i / alpha_p) tau_i + (alpha_i / alpha_p)^2 gamma_p`) using a single extra FTRAN `v_dse = B^-1 rho_p`, with `1e-4` floor, drift detection, periodic `dse_refresh_interval` refresh, and O(m) initialization on all-logical starting bases.
   - **Soundness contract preserved**: FT updates are strictly an inner-loop speed optimization. Every final `.optimal` / `.infeasible` / `.unbounded` termination and every warm-basis admission refactorizes fresh (`lu.updateCount() == 0`) and passes through unchanged Banach/Neumann `certifyBasisInverse` (`rho <= 0.5`) and strictly untouched `src/certificate.zig`.
3. **Pillar 2 — Opt-In Certified Exact-Rational LP/MILP Structural Presolve & Postsolve (`src/exact_presolve.zig`, wired into `src/dual_simplex.zig` and `src/milp.zig`)**:
   - Checked `i128` rational arithmetic (`rational_basis.Rational`) with zero silent float rounding (`toF64Exact()` fail-closed on non-dyadic values and overflow).
   - Implements empty/redundant rows, fixed variables, singleton row tightening (with integer rounding disabled when `relax_integrality = true` for LP relaxations), forcing rows, doubleton equality substitution, parallel/duplicate row detection & tightening (with Farkas witness on conflict), dual-implied column fixing, pairwise dominated column fixing, and implied-free substitution.
   - Exact primal, dual, reduced-cost, basis, Farkas, and recession-ray postsolve verified on the **ORIGINAL unpresolved model** by unchanged `src/certificate.zig` + `certifyBasisInverse` (LP) and zero-tolerance `milp.feasible(original, x, 0.0, true)` (MILP), failing closed to unpresolved solve if postsolve verification ever fails.
   - Strictly **opt-in** (`exact_presolve: bool = false` in `dual_simplex.Options`, `exact_structural_presolve: bool = false` in `milp.Options`), keeping defaults 100% unchanged from v0.2.3.

### Provenance & Hard Constraints

- Base Git HEAD: `6955fe233659dec6ad5712a8389028537ea4a5a6` (**0 commits, 0 pushes**).
- Compiler: `/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig` (**Zig 0.16.0**).
- Host: Linux aarch64, **CPU-only (0 GPU runs)**, `.dependencies = .{}`, zero C ABI/FFI.
- Trusted `src/certificate.zig`: **strictly untouched, 329 lines**, SHA-256 `e6a37190b574c90f1937bec2c232c621dd68ddba036995639c6d581a8064f27f`.
- Baseline preserved intact (read-only): `/nav_env/Temp/extremum-v023-frozen-v5`.
- Sealed artifact: `/nav_env/Temp/extremum-v024-frozen-v3` with `SOURCE_MANIFEST.sha256` and `chmod -R a-w` (`0` writable files/dirs); obsolete `extremum-v024-frozen-v1` and `extremum-v024-frozen-v2` removed.
- Files added: `src/exact_presolve.zig`, `src/exact_presolve_test.zig`, `examples/presolve_ft_dual.zig`, `docs/presolve_and_ft_updates.md`, `bench/v024.zig`, `bench/v024_oracle.zig`, `bench/fraction_v024.py`, `bench/V024_VERIFICATION.md`.
- Files updated: `src/dual_simplex.zig`, `src/dual_simplex_test.zig`, `src/milp.zig`, `src/root.zig`, `build.zig`, `build.zig.zon`, `README.md`.

### Independent-Audit Closures (`v2` & `v3`)

1. **Binary/Integer Bound Clamping & Dominated-Column Guard (`src/exact_presolve.zig`)**: `WorkState.init` and `checkDirectContradictions` strictly clamp `.binary` bounds to `[max(lo, 0), min(hi, 1)]` and tighten `.integer` bounds via `tightenIntBound` into `var_lo`/`var_hi` when `!relax_integrality` (failing closed on overflow/inexact), `passDominatedColumns` explicitly skips `ws.var_kind[k] == .binary` dominators and out-of-`{0, 1}` binary fixings, and `eliminateFixedVar` guards binary/integer fixed values. Regression tests cover Counterexamples 1A & 1B via both `model.Model` and `mps.parse` (`BV + PL`).
2. **MILP Postsolve Optimality-Gap Closure (`src/milp.zig`)**: `solveInternal` enforces BOTH `red_sol.best_bound <= obj + o.tolerance * (1.0 + @abs(obj))` AND `closesGap(red_sol.best_bound, obj, o.tolerance)` (`obj - red_sol.best_bound <= o.tolerance` in exact `cert.Sum`), falling back cleanly to `solveCore(original, o)` whenever a postsolved binary64 point fails to close the gap (Counterexample 2 at `S = 2^40, 2^60, 2^80` tested).
3. **Secondary Hardening (`src/milp.zig`, `src/exact_presolve.zig`)**: `milp.solveInternal` forces `pre_opts.relax_integrality = false` regardless of caller options, and `recordRowFarkasInfeasible` marks MILP contradictions after integer/binary bound rounding as `.integer_only` with `infeas_farkas = null` (tested with exhaustive OOM).
4. **`eliminateFixedVar` Ownership & OOM Memory Safety (`src/exact_presolve.zig`)**: Replaced dual `errdefer` + `shrunk` slice in `WorkState.eliminateFixedVar` with a single `var entries` + `defer if (entries_owned) g.free(entries)` and in-place `entries = try g.realloc(entries, cnt)`, closing both the non-OOM `inexact_skips`/`overflow_skips` early-return leak and the post-`realloc` OOM double-free (verified by dedicated non-OOM `2^54 + 1` leak tests and `checkAllAllocationFailures` on `eliminateFixedVar`-first and Counterexample 1B across Debug, ReleaseSafe, and ReleaseFast).

## Qualification Gates

Disk space verified prior to qualification: `/` **60 GiB** free, `/nav_env` **147 GiB** free (`>30 GiB` requirement met). Fresh, distinct `/tmp` local/global caches were used for every build mode.

| Gate | Result |
|---|---|
| Debug `zig build test --summary all` | **297/297 passed**, 3/3 steps, **0 leaks** (3m, MaxRSS 707M) |
| ReleaseSafe `zig build test --summary all` | **297/297 passed**, 3/3 steps, **0 leaks** (33s, MaxRSS 1G) |
| ReleaseFast `zig build test --summary all` | **297/297 passed**, 3/3 steps, **0 leaks** (25s, MaxRSS 667M) |
| All public ReleaseSafe examples | **13/13 passed**, 39/39 steps (`example-presolve-ft-dual` + all 12 prior examples) |
| Static ReleaseSafe CLI (`extremum`) | **0.2.4**, static aarch64 ELF, **NO_INTERP_NO_DYNAMIC** |
| CLI `solve examples/linear.mps` | optimal, objective `-10.000000000000`, 2 iterations, `certificate=verified` |
| CLI `solve examples/knapsack.lp` | optimal, objective `9.000000000000`, 1 node, bound `9.000000000000` |
| `zig fmt --check .` & `git diff --check` | **PASS** |
| `src/certificate.zig` integrity & zero deps | **PASS** (`329` lines, SHA-256 unchanged, `.dependencies = .{}`) |

Exhaustive `std.testing.checkAllAllocationFailures` covers Forrest–Tomlin rank-1 updates & refactorization, incremental DSE updates & periodic refresh, `704f` ray scaling, `exact_presolve.presolve` (all passes including forcing rows and pairwise dominated columns), LP optimal/infeasible/unbounded exact postsolve, and MILP `exact_structural_presolve` — **0 leaks** across all allocation failure points.

## Independent Python `fractions.Fraction` Adversarial Oracles

### 1. New v0.2.4 Adversarial Oracle (`bench/fraction_v024.py`)

Covers **198 cases** across 6 families:
- 24 `704f` numerical edge cases (`|c^T z| <= 2^-60` zero-guard + `m_orig == 0` tiny costs, `allow_cold_fallback = false`),
- 36 cold LPs & Forrest–Tomlin/DSE spike/refactor stress cases (`lu_max_updates = 4..64`, `dse_refresh = 4..256`, ill-scaled columns, sparse `n = 64..512`, FT vs Eta parity),
- 32 warm-start bound/cut reoptimization chains (`64` warm steps under FT+DSE),
- 64 certified exact-rational LP presolve+postsolve cases (28 optimal across all rules, 14 infeasible Farkas unwind, 12 unbounded ray unwind, 10 fail-closed non-dyadic/overflow/LP-relaxation integrity),
- 24 exact-rational MILP structural presolve cases (optimal & integer-rounding infeasible, exact brute-force check, `1T == 2T` parity),
- 18 forged singular / dual-violating basis witnesses (100% rejected by unchanged Banach verifier).

| Check | Debug == ReleaseSafe == ReleaseFast |
|---|---:|
| Total cases (LP / warm steps / MILP / singular) | **198** (`124` LP, `64` warm steps, `24` MILP, `18/18` singular) |
| Forgeries rejected | **886 / 886 (100%)** + **18 / 18** singular |
| Cold fallbacks / Violations / Noncanonical `-0.0` | **0 / 0 / 0** |
| Corpus SHA-256 (`oracle_cases_v024.zig`) | `b8deed2db32623c25c245c08082391eb8cb97eb3ac044f8901ca954458762f98` |
| Identical record SHA-256 (Debug = RS = RF) | `39fbeaa7cfc9094eddd5eed7a83c322e3ba3dec3a563790cd1a73ff283268ef6` |

### 2. Full v0.2.3 Regression Oracle (`bench/fraction_v023.py`)

| Check | Debug == ReleaseSafe == ReleaseFast |
|---|---:|
| Total cases (cold LP / warm steps / MILP / algebra) | **302** (`189` / `124` / `24` / `21` + `3` live warm) |
| Forgeries rejected | **2,153 / 2,153 (100%)** |
| Cold fallbacks / Violations / Noncanonical `-0.0` | **0 / 0 / 0** |
| Corpus SHA-256 (`oracle_cases_v023.zig`) | `acb6309161d68e0bcbbcaf739ce542c95a20f40358d25240766e395b88559cc4` |
| Identical record SHA-256 (Debug = RS = RF) | `534d7b5c08bed8b6c7703704b90f6147aee4a03fbe4fa047dc5216a4662c8570` |

## Paired ReleaseFast CPU Benchmarks (5 Interleaved Repeats, Every Solve Certified)

### A. Cross-Version Paired Comparison: `v0.2.4` vs Frozen `v0.2.3` (`/nav_env/Temp/extremum-v023-frozen-v5`)

Compiled with `-OReleaseFast` into separate binaries and executed in 5 alternating `(v0.2.3, v0.2.4)` / `(v0.2.4, v0.2.3)` interleaved pairs. Every solve passes full original-model `sol.verify(&m, 1e-5)` (LP) or zero-tolerance `milp.feasible(&m, x, 0.0, true)` (MILP); `|obj_v023 - obj_v024| == 0.0e+00` on every fixture.

| Fixture (`n`, rows) | Frozen `v0.2.3` p50 [min..max] (ms) | `v0.2.4` p50 [min..max] (ms) | `v0.2.3 / v0.2.4` | Pivots or Nodes (`v0.2.3 -> v0.2.4`) |
|---|---:|---:|---:|---:|
| SmallLP16 (`16, 9`) | 0.991 [0.958..1.011] | 1.004 [0.996..1.044] | **0.99x** | `9 -> 9` pivots |
| SparseLP64 (`64, 39`) | 3.056 [3.045..3.070] | 3.059 [3.038..3.067] | **1.00x** | `35 -> 35` pivots |
| SparseLP128 (`128, 79`) | 6.250 [6.213..6.293] | 6.317 [6.266..6.342] | **0.99x** | `73 -> 73` pivots |
| SparseLP256 (`256, 159`) | 13.949 [13.806..14.458] | 14.242 [14.151..14.409] | **0.98x** | `150 -> 150` pivots |
| SparseLP512 (`512, 319`) | 32.892 [32.556..33.214] | 33.008 [32.618..33.295] | **1.00x** | `299 -> 299` pivots |
| SparseLP1024 (`1024, 639`) | 88.966 [87.842..90.258] | 90.021 [88.476..94.942] | **0.99x** | `608 -> 604` pivots |
| PresolveLP120 (`120, 100`) | 5.447 [5.441..5.497] | 5.799 [5.791..5.919] | **0.94x** | `99 -> 20` pivots (**4.95x fewer**) |
| PresolveLP240 (`240, 200`) | 11.996 [11.868..12.230] | 12.582 [12.466..12.963] | **0.95x** | `198 -> 40` pivots (**4.95x fewer**) |
| PresolveLP480 (`480, 400`) | 29.751 [29.600..30.282] | 29.308 [29.160..29.767] | **1.02x** | `395 -> 80` pivots (**4.94x fewer**) |
| PresolveLP960 (`960, 800`) | 83.660 [83.247..85.660] | 76.600 [75.854..77.553] | **1.09x** | `790 -> 160` pivots (**4.94x fewer**) |
| SparseMILP80 (`80, 40`) | 119.434 [119.005..120.938] | 118.757 [118.088..119.271] | **1.01x** | `35 -> 35` nodes |
| SparseMILP160 (`160, 80`) | 260.457 [260.046..264.593] | 267.937 [264.285..268.104] | **0.97x** | `35 -> 35` nodes |
| SparseMILP256 (`256, 128`) | 498.274 [493.123..503.529] | 505.995 [501.178..509.332] | **0.98x** | `35 -> 35` nodes |
| PresolveMILP100 (`100, 81`) | 99.587 [99.168..100.597] | 15.861 [15.802..15.998] | **6.28x** | `23 -> 11` nodes (`60` vars/`60` rows elim) |
| PresolveMILP200 (`200, 161`) | 199.118 [198.876..202.173] | 34.300 [34.114..34.429] | **5.81x** | `21 -> 11` nodes (`120` vars/`120` rows elim) |

### B. Standalone `zig build bench-v024 -Doptimize=ReleaseFast` Summary

- **Forrest–Tomlin+DSE vs Product-Form Eta+DSE** (`SmallLP16`, `SparseLP64..1024`, `CoupledLP256..512`): `1.00x–1.01x` parity (`SparseLP1024`: `87.315 ms` FT vs `87.299 ms` Eta, `604` pivots, `604` FT updates, `10` FT refactors, `604` DSE updates, `2` DSE refreshes; `CoupledLP512`: `106.030 ms` FT vs `106.010 ms` Eta, `243` pivots, `243` FT updates, `4` FT refactors).
- **LP `exact_presolve = true` vs `false`**:
  - `SmallLP16` (irreducible): `0.854 ms` vs `0.727 ms` (**0.85x**, small-LP overhead)
  - `PresolveLP120`: `5.579 ms` vs `5.122 ms` (**0.92x**, `80` vars/`80` rows eliminated, `99 -> 20` pivots, `0` fallbacks)
  - `PresolveLP240`: `12.160 ms` vs `11.697 ms` (**0.96x**, `160` vars/`160` rows eliminated, `198 -> 40` pivots, `0` fallbacks)
  - `PresolveLP480`: `29.013 ms` vs `29.524 ms` (**1.02x**, `320` vars/`320` rows eliminated, `395 -> 80` pivots, `0` fallbacks)
  - `PresolveLP960`: `75.746 ms` vs `84.372 ms` (**1.11x**, `640` vars/`640` rows eliminated, `792 -> 160` pivots, `0` fallbacks)
- **MILP vs Baseline MILP** (`.cuts = false, .branching = .pseudocost`):
  - `SparseMILP80`: `124.629 -> 118.011 ms` (**1.06x**, 35 nodes, 39 warm dual starts)
  - `SparseMILP160`: `370.636 -> 259.524 ms` (**1.43x**, 35 nodes, 39 warm dual starts)
  - `SparseMILP256`: `992.336 -> 494.872 ms` (**2.01x**, 35 nodes, 39 warm dual starts)
  - `PresolveMILP100`: `63.956 -> 15.956 ms` (**4.01x**, 11 nodes, `60` vars/`60` rows eliminated)
  - `PresolveMILP200`: `239.401 -> 34.177 ms` (**7.00x**, 11 nodes, `120` vars/`120` rows eliminated)

### Honest Overhead & Bottleneck Disclosure

1. **Certification floor on banded `SparseLP64..1024`**: On `SparseLP1024`, mandatory unchanged Banach/Neumann `certifyBasisInverse` + dense canonical `src/certificate.zig` verification takes `~69 ms` out of `87 ms` (~79% of total runtime), while the entire 604-pivot dual simplex solve takes only `~18 ms`. Consequently, replacing product-form eta updates with flat-pool Forrest–Tomlin updates and adding exact incremental DSE tracks frozen `v0.2.3` within `0.98x–1.01x` end-to-end on these banded fixtures (while cutting `SparseLP1024` pivots `608 -> 604` and eliminating per-pivot heap allocations).
2. **Small-LP exact presolve overhead**: On small or irreducible LPs (`SmallLP16`: **0.85x**, `PresolveLP120`: **0.92x**, `PresolveLP240`: **0.96x**), checked `i128` rational presolve + original-model postsolve adds `~0.1–0.5 ms` overhead that outweighs the simplex savings until `n >= 480` (`PresolveLP480`: **1.02x**, `PresolveLP960`: **1.11x**). In contrast, on structured MILPs where presolve shrinks EVERY branch-and-bound node relaxation while postsolve runs only once at completion, `exact_structural_presolve` delivers **4.01x–7.00x** speedups over baseline MILP and **5.81x–6.28x** speedups over frozen `v0.2.3` opt-in MILP.
3. All numbers are local single-host CPU fixtures, not industrial-solver superiority claims.
