# Extremum v0.2.2 qualification report

## Scope and provenance

This release adds two capabilities cleanly extending v0.2.1's sparse AMD/$LDL^T$ + HSD
barrier solver:

1. **Certified Interior-Point-to-Exact-Simplex LP Crossover**
   (`src/crossover.zig`, `src/crossover_test.zig`, wired into `src/barrier.zig` and
   `src/root.zig`):
   - Public API: `crossover.crossoverFromBarrier`, `crossover.crossoverFromPoint`,
     `crossover.solveLpWithCrossover`, and `barrier.solveLpWithCrossover` (preserving
     existing `barrier.solve` / `barrier.solveWithStats` defaults and error sets
     unchanged).
   - Classifies canonical columns into `basic`, `nonbasic_at_bound`, and `superbasic`
     via primal-dual complementarity, builds a full-rank basis using a fully sparse
     threshold-Markowitz LU (`SparseFactor`, zero $O(m^2)$ dense factor storage),
     executes objective-preserving primal/dual push phases and sparse revised simplex
     cleanup, and produces an independently authenticated `model.LpSolution` (verified by
     untouched `src/certificate.zig`) plus a full-rank `BasisCertificate`.
   - Strictly rejects quadratic/conic models (`error.NotLinear`), mismatched barrier
     certificates (`error.ModelMismatch`), and transient `Clock.now` source mutations
     (`error.SourceMutated`).
   - Zero `errdefer`-on-`?T` leak hazards: all optional-returning constructors use
     `defer if (*_owned)` cleanup, verified under exhaustive `checkAllAllocationFailures`.
2. **Supernodal-Fused Sparse $LDL^T$ Numeric Optimization** (`src/sparse_ldl.zig`,
   `src/sparse_ldl_test.zig`):
   - Adds deterministic iterative elimination-tree (`etree`) postordering for
     `Ordering.amd`, precomputed CSR row-wise reach (`l_row_ptr`, `l_row_col`),
     fundamental supernode detection (`sn_ptr`, `sn_end`), 4-column/2-column fused
     supernodal panel updates, 4× unrolled scalar inner loops, and zero-copy
     buffer-swapping iterative refinement (`solveRefined`), while preserving 100% of
     v0.2.1's subnormal-pivot `!isFinite(1.0 / d_k)` fail-closed guard, deterministic
     pivoting, and zero per-call heap allocations.
3. **Version Bump, Independent `Fraction` Oracle, Example & Docs**:
   - Bumped version to `0.2.2` in `build.zig.zon` and `src/root.zig`, added
     `docs/crossover_sparse_opt.md`, `examples/lp_crossover.zig`, `bench/v022.zig`,
     `bench/v022_oracle.zig`, `bench/fraction_v022.py`, `bench/V022_VERIFICATION.md`,
     and updated `build.zig` and `README.md`.

- Published baseline / unchanged Git HEAD:
  `8e87f5ed1b405821715a5da733e1fff842869139` (v0.2.1).
- Preserved frozen baseline: `/nav_env/Temp/extremum-v021-frozen-v2` (untouched).
- Compiler: `/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig`, **0.16.0**.
- Host: **Linux aarch64**; CPU-only, **0 GPU runs**, **0 commits/pushes**.
- `.dependencies = .{}`; zero `@cImport` / `@cInclude` / `extern fn` / `export fn` /
  C-linking constructs in Zig sources.
- Trusted `src/certificate.zig`: **strictly untouched, 329 lines**, SHA-256
  `e6a37190b574c90f1937bec2c232c621dd68ddba036995639c6d581a8064f27f`.
- API/proof contract: [docs/crossover_sparse_opt.md](../docs/crossover_sparse_opt.md).
- Final read-only source snapshot: `/nav_env/Temp/extremum-v022-frozen-v1`
  (`SOURCE_MANIFEST.sha256`, `chmod -R a-w`).

New files: `src/crossover.zig`, `src/crossover_test.zig`, `examples/lp_crossover.zig`,
`docs/crossover_sparse_opt.md`, `bench/v022.zig`, `bench/v022_oracle.zig`,
`bench/fraction_v022.py`, `bench/V022_VERIFICATION.md`.
Updated files: `src/sparse_ldl.zig`, `src/sparse_ldl_test.zig`, `src/barrier.zig`,
`src/root.zig`, `build.zig`, `build.zig.zon`, `README.md`.

## Qualification gates

All final formatted sources were qualified with distinct fresh **local and global**
caches per gate (and workspace `.zig-cache` plus scratch caches cleaned afterward):

| Gate | Result |
|---|---|
| `zig build test -Doptimize=Debug --summary all` | **246/246**, 3/3 build steps |
| `zig build test -Doptimize=ReleaseSafe --summary all` | **246/246**, 3/3 build steps |
| `zig build test -Doptimize=ReleaseFast --summary all` | **246/246**, 3/3 build steps |
| Public examples, ReleaseSafe | **11/11**, 33/33 build steps |
| Installed ReleaseSafe CLI | **0.2.2**, static aarch64 ELF (`NO_INTERP_NO_DYNAMIC`) |
| CLI `examples/linear.mps` | `optimal`, `objective=-10`, `iterations=2`, `certificate=verified` |
| CLI `examples/knapsack.lp` | `optimal`, `objective=9`, `nodes=1`, `bound=9` |
| `zig fmt --check .` | PASS |
| `git diff --check` | PASS |
| `src/certificate.zig` line count & SHA-256 | **329 lines**, `e6a37190b574c90f1937bec2c232c621dd68ddba036995639c6d581a8064f27f` |
| Zero C/FFI/export & `.dependencies = .{}` | PASS |

The 11 examples are `example-exact-gmi`, `example-rational-basis`,
`example-rational-dual`, `example-rational-presolve`, `example-exact-cover`,
`example-exact-mir`, `example-exact-primal`, `example-exact-conflict`,
`example-barrier-lns`, `example-sparse-barrier-hsd`, and `example-lp-crossover`.

Exhaustive `std.testing.checkAllAllocationFailures` OOM injection covers:
- `crossover.zig`: optimal multiple-optima + free-variable crossover, infeasible LP
  crossover, unbounded LP crossover, and end-to-end `solveLpWithCrossover` (including
  snapshot-lifetime protection for `ClockGuard`);
- `sparse_ldl.zig`: postordered AMD + CSR reach + fundamental supernode factorization and
  refinement on 2D grid and dense-hub arrowhead matrices (plus subnormal pivot guard);
- All retained v0.2.0 / v0.2.1 OOM tests and transient tick-1 mutate / tick-2 restore
  `ClockGuard` tests across `crossoverFromBarrier`, `solveLpWithCrossover`, and `barrier`.

## Independent Python `Fraction` oracle (`bench/fraction_v022.py`)

Standard-library-only `bench/fraction_v022.py` builds **220** diverse LP models across
8 families (standard/ranged min/max with offset, multiple-optima faces, degenerate
active-constraint / Beale LPs, free/fixed/shifted/upper-only variable LPs, primal
infeasible, primal unbounded, primal+dual infeasible, and large sparse `n=100..512`).
`bench/v022_oracle.zig` contains zero mathematical oracle logic and emits only public
binary64 bitstrings and canonical basis indices.

Python independently verifies every claim in exact `fractions.Fraction` arithmetic:
exact primal/dual feasibility and strong duality, exact `BasisCertificate` vertex check
(zero superbasics, exact `proof.x[j] == 0` for nonbasic structurals, active nonbasic
slacks, exact `||B x_B - b||_inf <= tol`), **exact rational full-rank Gaussian
elimination (`rank(B) == can_m`)**, zero-tolerance Farkas proofs (`farkas >= 0`,
`A^T farkas >= 0`, `b^T farkas < -tol`), and zero-tolerance unbounded base+ray proofs:

| Check | Debug = ReleaseSafe = ReleaseFast |
|---|---:|
| Corpus LP models | **220** |
| Certified optimal vertices (`certificate.zig` + exact `Fraction` `rank(B) == m`) | **148 / 148 (100%)** |
| Optimal models solved cleanly by warm crossover (zero cold fallback) | **148 / 148 (100%)** |
| Certified primal-infeasible records (zero-tolerance exact `Fraction` Farkas proofs) | **44 / 44 (100%)** |
| Certified primal-unbounded records (zero-tolerance exact `Fraction` base + ray proofs) | **28 / 28 (100%)** |
| Basis / Farkas / ray forgery attempts rejected | **400 / 400 (100%)** |
| Soundness / mathematical violations | **0** |

| Artifact / canonical-record digest | SHA-256 |
|---|---|
| Generated corpus source (`oracle_cases_v022.zig`) | `58fa3c2fdf7a4206e38b93fa974566ab970d9fe7e19aee9a9299f0cf11a3adc5` |
| Debug canonical records | `6e5d6208e0344ed9242b26cf303fb2945e85a4680be38b7d6faccd1e82b3a982` |
| ReleaseSafe canonical records | `6e5d6208e0344ed9242b26cf303fb2945e85a4680be38b7d6faccd1e82b3a982` |
| ReleaseFast canonical records | `6e5d6208e0344ed9242b26cf303fb2945e85a4680be38b7d6faccd1e82b3a982` |

All three optimization modes produce **bit-exact identical** canonical record digests.
Regression verification against `bench/fraction_v021.py` (256 LP/QP/SOC/RSOC models,
512 records/mode, 768 forgeries/mode) also passed with **0** violations and bit-exact
cross-mode digest `4d13abe4c6d600d628e588f4727e192a1050687b0077923fc287194b09810c2c`.

## Paired ReleaseFast CPU benchmarks (`bench/v022.zig`)

Command: `zig build bench-v022 -Doptimize=ReleaseFast --summary all` (fresh distinct
caches, 5 interleaved repetitions per pair, full certificate verification enabled, honest
uncontended run — no cherry-picking):

### 1. Dense vs Supernodal Sparse AMD/$LDL^T$ KKT (end-to-end verified barrier)

| Fixture | Dimensions (`n`, `rows`, `cones`) | Iterations | `dense` p50 `[min..max]`, ms | `sparse_ldl` p50 `[min..max]`, ms | Speedup (`dense / sparse_ldl`) | Symbolic / KKT facts |
|---|---|---:|---:|---:|---:|---:|
| `SparseBoxQP256` | 256, 64, 0 | 6 | 29.670 `[29.576..30.192]` | 8.544 `[8.471..8.606]` | **3.47x** | 1 / 6 |
| `SparseLP512` | 512, 319, 0 | 9 | 120.028 `[119.289..121.303]` | 17.882 `[17.821..17.932]` | **6.71x** | 1 / 9 |
| `SparseLP1024` | 1024, 639, 0 | 9 | 400.359 `[399.893..401.296]` | 35.679 `[35.563..36.022]` | **11.22x** | 1 / 9 |
| `FrictionSOC64` | 192, 0, 64 | 6 | 30.293 `[30.011..30.512]` | 5.557 `[5.483..5.587]` | **5.45x** | 1 / 6 |

### 2. Paired v0.2.2 vs v0.2.1 Standalone `sparse_ldl` Numeric Kernel (5 interleaved repeats)

Direct head-to-head comparison against frozen `/nav_env/Temp/extremum-v021-frozen-v2`
in the same ReleaseFast binary (exact `nnz_l` preserved, solutions verified within
`1e-12 * ||x||_inf`):

| Matrix | Dimensions (`n`, `nnz_l`, `max_sn`) | `factor` v0.2.1 -> v0.2.2 (speedup) | `solveRefined` v0.2.1 -> v0.2.2 (speedup) |
|---|---|---:|---:|
| `Grid40x40` (20× factor, 40× solveRef) | `n=1600`, `nnz_l=19719`, `max_sn=61` | `6.577 -> 4.311 ms` (**1.53x**) | `1.586 -> 1.478 ms` (**1.07x**) |
| `Grid64x64` (10× factor, 20× solveRef) | `n=4096`, `nnz_l=66965`, `max_sn=118` | `15.766 -> 11.352 ms` (**1.39x**) | `2.532 -> 2.405 ms` (**1.05x**) |
| `SQD(768+384)` (20× factor, 40× solveRef) | `n=1152`, `nnz_l=16679` | `5.319 -> 3.726 ms` (**1.43x**) | `3.916 -> 3.492 ms` (**1.12x**) |

### 3. Certified Barrier+Crossover vs Standalone Revised Simplex (Honest Scaling)

Both paths independently verify exact `certificate.zig` LP optimality (`Solution.verify`
and `LpSolution.verify`); Barrier+Crossover additionally proves full-rank basic vertex
structure (`BasisCertificate`) with **0** cold fallbacks across all 5 sizes:

| Fixture | Dimensions (`n`, `rows`) | Barrier+Crossover p50 `[min..max]`, ms (`bar` + `cx`) | Standalone Revised Simplex p50 `[min..max]`, ms (`iters`) | Ratio (`simplex / (bar+cx)`) | Crossover stats (`sb` / `push` / `piv` / `lu` / `cold`) |
|---|---|---:|---:|---:|---|
| `SmallLP16` | 16, 9 | 0.834 `[0.825..0.973]` (`0.392 + 0.443`) | **0.470** `[0.466..0.489]` (`18`) | **0.56x** *(simplex wins)* | `3 / 3 / 3 / 2 / false` |
| `SparseLP64` | 64, 39 | **4.228** `[4.173..4.255]` (`2.256 + 1.971`) | 4.784 `[4.775..4.850]` (`63`) | **1.13x** | `9 / 9 / 9 / 2 / false` |
| `SparseLP128` | 128, 79 | **8.769** `[8.610..8.982]` (`4.532 + 4.235`) | 32.888 `[32.692..33.129]` (`129`) | **3.75x** | `14 / 14 / 14 / 2 / false` |
| `SparseLP256` | 256, 159 | **18.933** `[18.753..19.314]` (`9.014 + 9.919`) | 215.694 `[215.648..218.444]` (`259`) | **11.39x** | `22 / 22 / 22 / 2 / false` |
| `SparseLP512` | 512, 319 | **44.315** `[44.103..44.430]` (`17.931 + 26.330`) | 1713.420 `[1709.663..1717.340]` (`516`) | **38.66x** | `42 / 42 / 42 / 2 / false` |

Honest performance notes:
- On small models (`SmallLP16`), standalone revised simplex is **1.78× faster** than
  Barrier+Crossover (`0.470 ms` vs `0.834 ms`) because barrier setup and exact 4352-bit
  `certificate.Sum` dual certification overhead dominate.
- As model dimension scales (`n = 64..512`), Barrier+Crossover shifts from **1.13×** to
  **38.66×** faster than standalone revised simplex while emitting the exact same
  `certificate.zig`-verified basic vertex (`lu=2` sparse factorizations, `cold=false`).
- On `SparseLP1024`, `sparse_ldl` barrier achieves **11.22×** speedup over dense KKT
  (`400.359 -> 35.679 ms`), and standalone supernodal `sparse_ldl` numeric factorization
  is **1.39×–1.53×** faster than v0.2.1 on large 2D grids and coupled SQD systems.
