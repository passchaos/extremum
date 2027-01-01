# Certified Sparse Dual Simplex with BFRT, DSE & Warm-Start Re-Optimization (v0.2.3)

## Overview

`extremum.dual_simplex` implements a pure-Zig, zero-dependency, certified **sparse
revised Dual Simplex** engine for general bounded linear programs (`l_j <= x_j <= u_j`,
free/fixed/ranged rows, zero rows/columns, degenerate, infeasible, unbounded, and
primal+dual infeasible problems), together with basis-preserving warm-start
re-optimization for branch-and-bound and cutting-plane loops and opt-in MILP
integration in `extremum.milp`.

The trusted verification kernel `src/certificate.zig` (`329` lines, SHA-256
`e6a37190b574c90f1937bec2c232c621dd68ddba036995639c6d581a8064f27f`) is strictly
untouched. Existing `milp.Options{}` defaults, `barrier.solve` defaults, and existing
public error sets remain unchanged.

## Formulation & Sparse Algebra

Given an original linear `Model` with $n$ structural variables $x \in \mathbb{R}^n$
and $m$ linear constraints $L_i \le (A x)_i \le U_i$, `dual_simplex` operates directly
in compact bounded-variable standard form:
$$
A x - s = 0, \qquad l_j \le x_j \le u_j \ (0 \le j < n), \qquad L_i \le s_i \le U_i \ (0 \le i < m),
$$
with column indices $0 \dots n-1$ for structurals and $n \dots n+m-1$ for row logicals
$s_i = (A x)_i$. Every column carries a `VarStatus` (`basic`, `at_lower`, `at_upper`,
`fixed`, or `free_zero`).

- **Zero dense $O(m^2)$ factor/inverse allocation**: Basis factorization uses sparse
  threshold-Markowitz LU with implicit logicals (`SparseFactor.factorWithImplicitLogicals`
  in `src/dual_simplex.zig`, using `sparse.CscMatrix`) and product-form sparse eta updates.
  Exact power-of-two row equilibration, propagated cancellation scales, and column
  pivot thresholds avoid extreme-scale overflow. A separate Banach verified-inverse
  test, not a heuristic LU pivot threshold, authenticates nonsingularity.
- **Harris Two-Pass + Bound-Flipping Ratio Test (BFRT)**: Along the dual pivot row
  $\alpha_q = e_p^T B^{-1} N$, bounded nonbasic variables with finite $[l_j, u_j]$
  may flip across their bound interval in a single dual iteration whenever the primal
  infeasibility reduction $\Delta_j = (u_j - l_j) |\alpha_q|$ does not overshoot the
  leaving variable's infeasibility, before selecting the final entering column by
  Harris two-pass pivoting.
- **Dual Steepest-Edge (DSE) Pricing + Anti-Cycling**: Row weights
  $\gamma_i = \|B^{-T} e_i\|_2^2$ are updated in $O(\text{nnz})$ via Forrest–Goldfarb
  rank-1 formulas after each basis pivot, periodically refreshed on refactorization,
  and guarded by deterministic Bland fallback under stalling/degeneracy (e.g. Beale).
- **Phase-I Dual Feasibility Restoration**: If a cold start or modified warm basis has
  unbounded nonbasic variables with dual-infeasible reduced costs, Phase-I temporarily
  caps those variables to establish dual feasibility before Phase-II dual optimization.
  A missing entering column yields a candidate Farkas proof from the pivot row.
  Strict negative descent in the homogeneous auxiliary problem yields a candidate
  recession ray, followed by zero-cost primal-feasibility disambiguation. Tiny negative
  structural costs are not discarded before this check; descent is accumulated exactly
  and tiny rays are scaled by powers of two. Only the independently verified certificate
  authorizes `.infeasible` or `.unbounded`.

## Public API

### `extremum.dual_simplex`

- `solveLp(allocator, m, options, stats_out) -> Error!Solution`
  Cold-starts sparse Dual Simplex on a linear `Model`. Rejects quadratic or conic
  models with `error.NotLinear` and transient `Clock.now` source mutations with
  `error.SourceMutated`.
- `reoptimizeFromBasis(allocator, m, warm, options, stats_out) -> Error!Solution`
  Re-optimizes a modified linear `Model` (tightened variable bounds and/or appended
  rows) from a `WarmStart`:
  - `.bounded_basis` (`*const BoundedBasis`),
  - `.dual_solution` (`*const Solution`), or
  - `.basis_certificate` (`{ parent_model, certificate }` from `extremum.crossover`).
  Newly appended cut rows enter with their logical slack basic (`s_i` basic, zero
  dual price), preserving dual feasibility on all prior variables so Phase-I requires
  `0` pivots.
- `reoptimizeWithAddedBoundsAndCuts(allocator, base_model, warm, bound_changes, cuts, options, stats_out) -> Error!Solution`
  Atomically snapshots `base_model`, applies `BoundChange` tightenings and `CutRow`
  additions to an owned child model, and warm-reoptimizes from `warm` without mutating
  `base_model`.
- `boundedBasisFromCrossover(allocator, cx_sol) -> !BoundedBasis`
  Converts any optimal `crossover.Solution` (with a full-rank `BasisCertificate`) into
  an owned `BoundedBasis` reusable across multiple child B&B solves.
- `Solution.verify(self, m, tol) -> Allocator.Error!bool`
  Independently authenticates:
  1. Bit-exact `m.canonical()` equality against `self.lp.canonical` (exact sense,
     offset, linear-only checks, bit-exact `objective`/`source_objective` matching, and
     strict rejection of non-canonical IEEE-754 `-0.0` across all scalar/vector fields),
  2. Original numerical LP certificate via untouched `src/certificate.zig`
     (`self.lp.verify(tol)`, using exact product accumulation at the requested tolerance), and
  3. On `.optimal`: empty `farkas`/`ray`, authenticated `lp.proof.basis` (empty
     `tableau`/`nonbasic`, `row_sign == +1.0`, matching `bc.basis`, `n`, `m`,
     `signature`, and bit-exact `rhs`), full-rank dual-feasible complementary
     canonical `BasisCertificate` (`|basis| == can_m`, 0 superbasics, exact nonbasic
     zero values, non-negative canonical `max_basis_residual <= tol`, exact implicit
     basic slack feasibility without loose-slack rounding loss, Banach / Neumann-series
     exact nonsingularity proof `rho >= ||I - B_scaled R_scaled||_1`, `rho <= 0.5`,
     and two-pass exact `cert.Sum` residual refinement with rigorous true-dual
     `eps_y[i]` and structural `rc_err[j]` intervals, checking every worst-case sign
     against unscaled `tol` without any `f64` `y + delta` absorption),
     **and** full-rank dual-feasible complementary original `BoundedBasis` (`|basis| == m`,
     `.fixed` bound exclusivity, exact nonbasic bound values, the same rigorous inverse
     and true-dual/reduced-cost interval checks, and 1-to-1 structural equivalence with
     `BasisCertificate`);
     on `.infeasible` / `.unbounded`: finite canonical slices, strict unused-slice
     emptiness/zeroing, null `lp.proof.basis`, and exact Farkas / recession ray certificates.

### Opt-In MILP Integration (`extremum.milp`)

`milp.Options` adds two default-off fields (leaving `milp.Options{}` 100% unchanged):

- `use_barrier_crossover_root: bool = false`: solves the root LP relaxation via v0.2.2
  `crossover.solveLpWithCrossover` to obtain an exact full-rank vertex basis.
- `use_sparse_dual_reopt: bool = false`: re-optimizes B&B child subproblems and
  post-cut relaxations from the parent's `BoundedBasis` using `dual_simplex`
  warm-start, preserving dual feasibility across variable branching and appended
  exact cuts. Any numerical or tolerance failure falls back cleanly and
  deterministically to the baseline relaxation solver — an uncertified primal or dual
  bound is never emitted.

`milp.Solution` reports telemetry in `barrier_root_stats` (`crossover.Stats`) and
`dual_reopt_stats` (`dual_simplex.Stats`). All existing exact-rational safety options
(`exact_gmi`, `exact_mir`, `exact_cover`, `exact_rc_fix`, `exact_conflict`,
`exact_lns`, `exact_dual_bound`, `ClockGuard`, and `threads > 1` determinism) are
preserved.

## Verified inverse and true-dual enclosures

With exact positive power-of-two row scales $D=\operatorname{diag}(d_i)$, set
$B_s=D^{-1}B$. Approximate inverse columns $R_s[:,j]$ are produced from a fresh sparse
LU one at a time. A basic logical column gives an exact inverse column in $O(1)$.
For other columns, the raw residual $d_j e_j-BR_s[:,j]$ is accumulated in the unchanged
4352-bit `cert.Sum`, divided outward by each $d_i$, and summed outward in the 1-norm.
`rho <= 0.5 < 1` proves $\det(B)\ne0$ by the Banach / Neumann-series theorem and gives
$\|B_s^{-T}\|_\infty\le\|R_s\|_1/(1-\rho)$ with finite, outward-rounded bounds.
Error-free TwoSum/FMA compression still feeds every exact residual into `cert.Sum`;
unsupported exponents or overflow replay all original products. No dense inverse is stored.

The center $\widehat y=y+\delta_1+\delta_2$ is never rounded into a single binary64
number before verification. Its final residual $r=c_B-B^T\widehat y$ is exact in
`cert.Sum`. With outward component bounds $u_k\ge|r_k|$, the residual-aware bound
$$E\ge\frac{\max_j\sum_k |(R_s)_{kj}|u_k}{1-\rho}
\ge\|D(y^*-\widehat y)\|_\infty,\qquad y^*=B^{-T}c_B$$
gives $\varepsilon_i=E/d_i$. Dual signs and consistency with the reported dual use
worst-case interval sides in `cert.Sum`; structural reduced costs use outward
$\mathrm{rc\_err}_j\ge\sum_i |A_{ij}|\varepsilon_i$. This closes singular-rank,
rounded-BTRAN amplification, and unrelated-block residual masking without a
heuristic contraction gate or global cost scaling.

## Ownership, Immutability & Known Limitations

- Every returned `Solution` and `BoundedBasis` owns all of its heap memory and must be
  `deinit`ed by the caller. All optional-returning internal constructors use
  `defer if (*_owned)` cleanup with zero `errdefer`-on-`?T` leak hazards, verified
  under exhaustive `std.testing.checkAllAllocationFailures`.
- Sticky per-`Clock.now` `ClockGuard` snapshots the authoritative `Model` before any
  clock observation and rejects transient mutate-then-restore attacks with
  `error.SourceMutated`.
- Nonsingularity is mathematically exact. Optimal primal/dual/complementary/objective
  checks remain numerical at the caller's `tol`, not an exact-rational global-optimum
  theorem for arbitrary LPs. Unrepresentable tight binary64 certificates or inverse
  intervals that cannot be proved fail closed with `UncertifiedSolution`.
- **Honest performance disclosures**:
  - The unchanged dense canonical 4352-bit verifier and rigorous inverse construction
    create a shared certification floor. `SparseLP512` warm reoptimization takes
    `30.350 ms` (5 pivots), versus `32.781 ms` cold dual (338 pivots) and `1734.517 ms`
    cold primal: **1.08x / 57.15x** end-to-end, with **67.6x** fewer dual pivots.
  - Small models lose to their baseline: `SmallLP16` `0.758` versus `0.477 ms` (**0.63x**);
    `RootOnlyMILP6` `1.812` versus `1.663 ms` (**0.92x**); `TinyMILP8` `6.365` versus
    `5.409 ms` (**0.85x**); `SmallMILP16` `35.387` versus `32.560 ms` (**0.92x**).
    Sparse wins remain **53.19x** cold on `SparseLP512`, and **1.05x / 1.44x / 2.02x**
    on `SparseMILP80/160/256`. Compared with archived v4 p50s, the added mathematical
    proof raises 512 cold/warm times by about **29%/34%** and 256 MILP time by about **9%**.

Final v5 qualification: **281/281** tests in Debug/ReleaseSafe/ReleaseFast, **12/12**
ReleaseSafe examples, static CLI, **302** Fraction-oracle cases with **2,153/2,153**
forgery rejections, **0** violations/fallbacks, and bit-exact cross-mode records.
The ordinary solve corpus and the **21** explicit algebra attacks/live admissions
are reported separately; a singular interior witness is not counted as a solved
optimal vertex. See [the qualification report](../bench/V023_VERIFICATION.md).
