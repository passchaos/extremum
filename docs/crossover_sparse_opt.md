# Extremum v0.2.2: Certified LP Crossover & Supernodal Sparse $LDL^T$ Numeric Optimization

This document specifies the public API, mathematical proof contracts, ownership rules,
complete compiler-inferred error sets, and intentional limits for the two v0.2.2 additions:

1. **Certified Interior-Point-to-Exact-Simplex LP Crossover (`extremum.crossover`,
   `src/crossover.zig`, wired into `src/barrier.zig` & `src/root.zig`)** — transforms
   converged interior-point barrier LP iterates `(x, y, s)` into exact, full-rank
   **basic vertices** with independently verified `model.LpSolution` proofs checked by
   untouched `src/certificate.zig` plus a full-rank `BasisCertificate`.
2. **Supernodal-Fused Sparse $LDL^T$ Numeric Optimization (`src/sparse_ldl.zig`)** —
   adds deterministic iterative elimination-tree (`etree`) postordering, precomputed CSR
   row-wise reach (`l_row_ptr`, `l_row_col`), fundamental supernode detection (`sn_ptr`,
   `sn_end`), 4-column/2-column fused supernodal panel updates, 4× unrolled scalar inner
   loops, and zero-copy buffer-swapping iterative refinement while preserving 100% of
   v0.2.1's subnormal-pivot `!isFinite(1.0 / d_k)` fail-closed guard, deterministic
   pivoting, and zero OOM leaks.

`src/certificate.zig` (**329 lines**, SHA-256
`e6a37190b574c90f1937bec2c232c621dd68ddba036995639c6d581a8064f27f`) remains strictly
untouched. No C/FFI or external package dependency is introduced (`.dependencies = .{}`).

---

## 1. Certified Primal-Dual LP Crossover (`extremum.crossover`)

### Motivation & Public Entry Points

Interior-point barrier solvers converge to the analytic center of the optimal face —
an interior point that is fast to compute on large sparse LPs (`6.71x–11.22x` faster than
dense KKT), but is **not** a basic vertex required for MILP warm-starting, sensitivity
analysis, and exact `certificate.zig` canonical LP proofs.

v0.2.2 exposes three public entry points (without altering `barrier.solve` or
`barrier.solveWithStats` default behavior or error sets):

- `crossover.crossoverFromBarrier(g, m, bar_sol, options, stats_out) !crossover.Solution`:
  validates that `m` is strictly linear (`error.NotLinear` on quadratic/conic models) and
  authenticates any embedded `BarrierCertificate` / `InfeasibilityCertificate` /
  `UnboundednessCertificate` against `m` bit-for-bit (`error.ModelMismatch`), then runs
  primal-dual crossover into an exact `model.LpSolution` + `BasisCertificate`.
- `crossover.crossoverFromPoint(g, m, x_init, y_row_lower, y_row_upper, z_lower, z_upper, options, stats_out) !crossover.Solution`:
  runs crossover from any caller-supplied original-coordinate primal/dual LP iterate.
- `crossover.solveLpWithCrossover(g, m, barrier_opts, crossover_opts, barrier_stats, crossover_stats) !crossover.Solution`
  (also re-exported as `barrier.solveLpWithCrossover`):
  runs sparse-KKT barrier + certified crossover end-to-end under a single sticky
  `ClockGuard`, rejecting non-LP models (`quadratic`, `Model.cones`, or
  `barrier_opts.conic_constraints`) with `error.NotLinear`.

### Algorithm Pipeline

1. **Strict Original-Model Validation & Sticky `ClockGuard`**:
   Rejects non-linear models, NaN/infinite costs or invalid bounds, mismatched dimensions,
   and any transient mutation of `m` observed on any `Clock.now` tick (`error.SourceMutated`).
   A dedicated `guard_snap` clone stays alive for the entire call duration so `ClockGuard`
   remains memory-safe even on OOM during final certificate assembly.
2. **Canonical Seed & Column Classification (`ColumnClass`)**:
   Maps original coordinates `(x, y_row_lower, y_row_upper, z_lower, z_upper)` into
   `model.Canonical` (`min c^T x_c`, `A x_c + s = b`, `x_c >= 0, s >= 0`) and scores all
   `n_c + m_c` columns by complementarity ratio `(x_j + 1e-14) / (rc_j + 1e-12)`.
   Fast-path structural matching attempts a single-shot sparse threshold-Markowitz LU
   factorization (`SparseFactor.factorFromBasis`, zero dense $O(m^2)$ buffers), falling
   back to incremental slack-replacement crash when needed, and classifies every column
   into `.basic`, `.nonbasic_at_bound`, or `.superbasic`.
3. **Primal Push Phase**:
   Drives every `.superbasic` column `j` (`x[j] > 0` outside the basis) either down to `0`
   (when `rc[j] >= -tol`) or upward (when `rc[j] < -tol`, strictly improving objective)
   without objective degradation until either `x[j]` hits `0` or a basic variable blocks
   first and swaps out via sparse eta update (`SparseFactor.appendEta`).
4. **Dual Push & Sparse Revised Simplex Cleanup**:
   Absorbs remaining dual violations on primal-feasible vertices, then finishes with sparse
   primal or dual revised simplex (Devex pricing with periodic Bland anti-cycling, Harris
   two-pass ratio test, periodic sparse Markowitz LU refactorization). If extreme numerical
   degeneracy or zero-tolerance Farkas/recession ray polishing requires it (and
   `options.allow_cold_fallback == true`), falls back deterministically to cold
   `simplex.solve` so no uncertified result is ever returned.
5. **Dual Independent Certification (`Solution.verify`)**:
   - **Original-model & canonical LP proof**: `s.lp.verify(tol)` calls untouched
     `src/certificate.zig` (`certificate.optimal`, `certificate.infeasible`,
     `certificate.unbounded` + exact `certificate.Sum` original-coordinate reconstruction).
   - **Full-rank Basic Vertex Proof (`BasisCertificate`)** when `status == .optimal`:
     verifies `basis.len == canonical_m`, distinct indices in `0..canonical_n + canonical_m`,
     zero `.superbasic` columns, exact `proof.x[j] == 0.0` for all nonbasic structural
     columns, active nonbasic slacks `|b_i - (A x_c)_i| <= tol`, exact `||B x_B - b||_inf <= tol`
     via `certificate.Sum`, and independent `SparseFactor` nonsingularity confirmation
     (`rank(B) == canonical_m`).

---

## 2. Supernodal-Fused Sparse $LDL^T$ Numeric Optimization (`extremum.sparse_ldl`)

Building on v0.2.1's deterministic quotient-graph AMD + symbolic reuse architecture:

- **Iterative `etree` Postordering (`postorderEtree`)**: for `Ordering.amd` (`n > 2`),
  postorders the elimination tree without recursion (zero stack-overflow risk) and
  re-permutes `A_p = P A P^T`. Preserves exact `nnz(L)` while placing subtrees
  contiguously to create large fundamental supernodes and improve L1 cache locality.
  `Ordering.natural` stays strictly identity-permuted.
- **Precomputed CSR Row-Wise Reach (`l_row_ptr`, `l_row_col`)**: computed once in
  `Symbolic.analyzeUpper`, eliminating per-iteration `etree` DFS reach walks and
  `flag`/`pattern` arrays from `Numeric.factor` (also reducing `Numeric` scratch memory!).
- **Fundamental Supernode Fusion (`sn_ptr`, `sn_end`, `num_supernodes`)**: detects
  maximal contiguous column runs satisfying `etree[j] == j + 1` and
  `struct(L[:, j]) \ {j + 1} == struct(L[:, j + 1])`. Both `Numeric.factor` and
  `solvePermutedInPlace` (`L` forward and `L^T` backward solves) fuse 4-column and
  2-column panels over shared row-index slices (amortizing indirect loads/stores by up
  to 4×) and use direct dense indexing inside intra-supernode triangles. Scalar columns
  use 4× unrolled loops.
- **Zero-Copy Buffer-Swapping Refinement (`solveRefined`)**: eliminates the per-step
  `O(n)` `@memcpy` by swapping `cur_res` / `next_res` slices while preserving exact
  revert-on-non-improvement semantics.
- **Fail-Closed Safety Preserved**: every pivot continues to enforce
  `!std.math.isFinite(d_k)` and `!std.math.isFinite(1.0 / d_k)` (including subnormal
  pivots and subnormal `dynamic_reg_delta`), with `Numeric.factor`, `solve`, and
  `solveRefined` remaining strictly allocation-free (`0` heap allocations per call).

---

## 3. Ownership, Memory-Safety Audit, and Complete Compiler-Inferred Error Sets

- **Zero `errdefer`-on-`?T` leak audit**: all optional-returning constructors in
  `src/crossover.zig` (`assembleVerifiedLpSolution`, `buildBasisCertificate`,
  `extractBasisFromSimplex`, `tryAssembleWarmOptimal`) use `defer if (*_owned)` guards
  so both error returns and `return null` paths free every local allocation identically.
- **Exhaustive OOM coverage**: `std.testing.checkAllAllocationFailures` tests
  `crossoverFromBarrier` (optimal multiple-optima + free variable, infeasible, unbounded),
  end-to-end `solveLpWithCrossover`, and `sparse_ldl` postordered AMD + supernodal
  factorization/refinement on 2D grid and dense-hub arrowhead matrices.
- **Exact compiler-inferred error sets** (extracted via Zig `@typeInfo` reflection):

| Function | Complete Error Set |
|---|---|
| `barrier.solve`, `barrier.solveWithStats` | *Identical to v0.2.0 / v0.2.1 (strictly unchanged)* |
| `crossover.Solution.verify` | `OutOfMemory` *(all malformed/forged proofs fail closed with `false`)* |
| `crossover.BasisCertificate.clone` | `OutOfMemory` |
| `crossover.crossoverFromPoint` | `OutOfMemory, DimensionMismatch, InvalidMatrix, Singular, DimensionOverflow, UnrepresentableCoefficient, InvalidBasis, NotLinear, InvalidOptions, InvalidObjective, InvalidBounds, InvalidTerm, SourceMutated, NumericOverflow, UncertifiedSolution, InvalidProblem` |
| `crossover.crossoverFromBarrier` | `crossoverFromPoint` error set + `ModelMismatch` |
| `crossover.solveLpWithCrossover`, `barrier.solveLpWithCrossover` | `barrier.solveWithStats` error set $\cup$ `crossoverFromBarrier` error set |
| `sparse_ldl.Symbolic.analyzeUpper` | `OutOfMemory, DimensionMismatch, InvalidMatrix, DimensionOverflow` *(unchanged)* |
| `sparse_ldl.Symbolic.analyzeCsc` | `OutOfMemory, DimensionMismatch, InvalidMatrix, DimensionOverflow, NotSymmetric` *(unchanged)* |
| `sparse_ldl.Numeric.init` | `OutOfMemory` *(unchanged)* |
| `sparse_ldl.Numeric.factor` | `DimensionMismatch, InvalidMatrix, Singular` *(allocation-free, unchanged)* |
| `sparse_ldl.Numeric.solve`, `solveRefined` | `DimensionMismatch` *(allocation-free, unchanged)* |

---

## 4. Intentional Disclosures & Limitations

- **Dense `model.Canonical` compatibility**: `model.LpSolution` and untouched
  `src/certificate.zig` take a dense row-major `Canonical.a` slice (`m * n` `f64`s).
  While `crossover.zig`'s LU factorization (`SparseFactor`), basis crash, primal/dual push,
  and revised simplex cleanup are fully sparse (zero $O(m^2)$ dense factor matrices),
  materializing `model.LpSolution` for untouched `certificate.zig` verification still
  allocates `Canonical.a` (`O(m_c * n_c)`). For very large sparse LPs (`n > ~2000`),
  a sparse-native certificate representation would be required in a future major version.
- **Small LP crossover overhead**: on tiny LPs (`SmallLP16`, `n=16`), standalone revised
  simplex (`0.470 ms`) is **1.78× faster** than barrier+crossover (`0.834 ms`, ratio
  `0.56x`) because barrier setup and dual certification dominate. Barrier+crossover pulls
  ahead around `n >= 64` (`1.13x`) and reaches **38.66×** faster than standalone revised
  simplex on `SparseLP512` (`44.315 ms` vs `1713.420 ms`).
- **Supernodal $LDL^T$ scope**: `sparse_ldl.zig` fuses fundamental supernodes in scalar
  4-column/2-column Zig loops (pure Zig, zero BLAS/C FFI), accelerating `Numeric.factor`
  by **1.39x–1.53x** on 2D grids (`Grid40x40`, `Grid64x64`) and coupled SQD systems
  (`SQD 768+384`), while adding a small one-time symbolic postordering cost (`~0.3–1.2 ms`)
  that amortizes over multi-iteration IPM/SQP solves. On very narrow-bandwidth LPs where
  exact 4352-bit `certificate.Sum` dual-bound certification dominates total wall time,
  end-to-end barrier time remains certification-bound.
