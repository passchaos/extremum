# Extremum v0.2.1: Sparse Fill-Reducing $LDL^T$ KKT & Certified HSD Infeasibility / Unboundedness

This document specifies the public API, mathematical proof contracts, ownership rules,
inferred error sets, and intentional limits for the two v0.2.1 additions:

1. **`extremum.sparse_ldl`** (`src/sparse_ldl.zig`) — deterministic quotient-graph AMD
   fill-reducing ordering, single-shot symbolic elimination tree (`etree`) & CSC pattern
   analysis, and allocation-free regularized numeric sparse $LDL^T$ factorization with
   iterative refinement, wired into `extremum.barrier`.
2. **Certified Homogeneous Self-Dual (HSD) Embedding** (`src/barrier.zig`) —
   independently verifiable `InfeasibilityCertificate` (zero-tolerance Farkas separator)
   and `UnboundednessCertificate` (zero-tolerance recession ray + primal witness) for LP,
   convex QP, 3D Coulomb `Model.cones`, arbitrary affine SOC, and rotated SOC models.

`src/certificate.zig` (**329 lines**, SHA-256
`e6a37190b574c90f1937bec2c232c621dd68ddba036995639c6d581a8064f27f`) remains strictly
untouched. No C/FFI or external package dependency is introduced (`.dependencies = .{}`).

---

## 1. Sparse Fill-Reducing Ordering & Sparse Regularized $LDL^T$ (`extremum.sparse_ldl`)

### Architecture

In v0.2.0, `barrier.zig` formed dense $(n + m_{\text{eq}} + m_{\text{soc}})^2$ augmented
KKT matrices and factored them in $O(d^3)$ per interior-point iteration. In v0.2.1,
`src/sparse_ldl.zig` implements a fully sparse symmetric quasi-definite (SQD) $P A P^T = L D L^T$
pipeline with zero dense $O(d^2)$ workspaces:

- **Deterministic Quotient-Graph AMD Ordering (`Ordering.amd`)**:
  Computes fill-reducing permutation `(perm, inv_perm)` using quotient-graph element
  absorption, external degree updates, and deterministic lowest-index tie breaking
  (with `Ordering.natural` also exposed for baseline comparison).
- **Single-Shot Symbolic Analysis (`Symbolic.analyzeUpper`, `Symbolic.analyzeCsc`)**:
  Computes the elimination tree (`parent`), exact CSC column counts, and compressed sparse
  row-index pattern of $L$ (`l_ptr`, `l_index`, `l_nnz`) **once** before the IPM loop,
  together with an `O(nnz)` original-to-permuted upper-triangle scatter map (`map_slot`).
  `barrier.zig` builds the augmented KKT sparsity pattern
  $$
  K = \begin{bmatrix}
  P + \delta_p I & A_{\text{eq}}^T & G_{\text{ineq}}^T & F_{\text{soc}}^T \\
  A_{\text{eq}} & -\delta_d I & 0 & 0 \\
  G_{\text{ineq}} & 0 & -D_{\text{ineq}}^{-1} - \delta_d I & 0 \\
  F_{\text{soc}} & 0 & 0 & -W^2 - \delta_d I
  \end{bmatrix}
  $$
  with explicit inequality slack blocks (eliminating dense-row $G^T D G$ clique fill-in!)
  and reuses a single `Symbolic` + preallocated `Numeric` workspace across **every**
  Mehrotra / Nesterov–Todd / HSD iteration.
- **Allocation-Free Regularized Numeric Factorization (`Numeric.factor`, `Numeric.solveRefined`)**:
  Up-looking sparse Gilbert–Peierls / QDLDL-style column factorization in $O(\text{nnz}(L))$
  space using only preallocated `O(d)` scratch vectors. Static diagonal regularization
  `static_reg * sign[j]` and dynamic pivot clamping (`|D_j| <= dynamic_eps` or non-finite
  `1 / D_j` `-> sign[j] * dynamic_reg`, or `error.Singular` when `dynamic_reg == 0`)
  preserve SQD inertia matching `barrier.zig`'s KKT sign pattern (`+1` for primal variables,
  `-1` for equality, inequality, and SOC dual blocks), followed by optional iterative
  refinement (`solveRefined`) against the statically regularized permuted matrix
  (`last_static_reg_eps`, eliminating dynamic pivot perturbations).

### Public `barrier.Options` & `barrier.Stats` extensions

- `Options.kkt_solver: KktSolver = .auto` (`enum { auto, dense, sparse_ldl }`):
  - `.auto`: selects `sparse_ldl` across all augmented KKT dimensions (matching
    `KktEngine.init` in `src/barrier.zig`), while `.dense` and `.sparse_ldl`
    explicitly force either backend.
  - `.sparse_ldl`: forces AMD + symbolic-reuse sparse $LDL^T$ for any dimension.
  - `.dense`: legacy dense augmented KKT factorization for baseline comparisons.
- `Stats.sparse_symbolic_analyses: usize` counts symbolic analyses performed (`1` per
  optimal sparse barrier solve; `1` or `2` when HSD invokes Phase-I feasibility).

`SparseKktWorkspace` only computes numerical search directions. Every returned optimal,
infeasible, or unbounded result is still independently verified on the **original**
unregularized model; numerical regularization never weakens any certificate.

---

## 2. Certified Homogeneous Self-Dual (HSD) Embedding (`extremum.barrier`)

### Motivation & Mode Selection

`Options.hsd: HsdMode = .auto` (`enum { auto, always, off }`):
- `.auto` (default): runs the primary infeasible-start Mehrotra/NT barrier solver first;
  if iterates diverge (`normInf(x)` or dual norm exceeds scaled threshold), hit numeric
  limits, or exhaust iterations without certifying optimality, automatically runs the
  Clarabel-style **Homogeneous Self-Dual (HSD)** embedding reusing the exact same
  `CompiledProblem`, `KktEngine` (no duplicate symbolic analysis!), `ClockGuard`, and
  wall-clock budget.
- `.always`: solves directly in the HSD embedding from iteration 0 (useful for models
  suspected of being infeasible/unbounded or for uniform HSD benchmarking).
- `.off`: preserves v0.2.0 behavior (infeasible/unbounded problems terminate with
  non-certified limit statuses).

`Stats.hsd_invocations`, `Stats.certified_infeasible`, and `Stats.certified_unbounded`
record HSD activity.

### `Status.infeasible` & `InfeasibilityCertificate` (Zero-Tolerance Farkas Proof)

When `sol.status == .infeasible`, `sol.infeasibility_certificate` is guaranteed non-null
and independently authenticated by `InfeasibilityCertificate.verify(m, extra)` and
`Solution.verify(m, extra, tol)`.

**Mathematical statement proven with zero slack:**
Given nonnegative linear multipliers $y_{\text{rl}}, y_{\text{ru}} \ge 0$,
$z_l, z_u \ge 0$ (forced zero wherever the corresponding bound is infinite) and dual cone
multipliers $s_c \in K_c^*$ for every 3D `Model.cones` and `Options.conic_constraints`
entry, define the exact Farkas linear functional:
$$
r_{\text{ray}} = A^T (y_{\text{rl}} - y_{\text{ru}}) + (z_l - z_u) + \sum_c A_c^T s_c,
\qquad
\beta_{\text{ray}} = -l_{\text{row}}^T y_{\text{rl}} + u_{\text{row}}^T y_{\text{ru}}
                     - l_{\text{var}}^T z_l + u_{\text{var}}^T z_u + \sum_c b_c^T s_c.
$$
For every primal-feasible $x$:
$$
0 \le y_{\text{rl}}^T(Ax - l_{\text{row}}) + y_{\text{ru}}^T(u_{\text{row}} - Ax)
      + z_l^T(x - l_{\text{var}}) + z_u^T(u_{\text{var}} - x)
      + \sum_c s_c^T(A_c x + b_c)
  = r_{\text{ray}}^T x + \beta_{\text{ray}}.
$$
`InfeasibilityCertificate.verify` proves via exact `certificate.Sum` accumulation and
outward IEEE-754 interval arithmetic (`nextAfter`):
1. Model source and affine-cone bit-exact authentication (`matches`), valid finite data,
   and symmetric PSD Hessian $Q$ (`ensurePsdSparse`).
2. Nonnegativity of all linear multipliers and zero-tolerance dual cone membership
   $s_c \in K_c^*$ in original coordinates (`s_0 >= 0`, $s_0^2 - \sum_{i\ge 1} s_i^2 \ge 0$
   for SOC; $s_0, s_1 \ge 0$, $2 s_0 s_1 - \sum_{i\ge 2} s_i^2 \ge 0$ for RSOC).
3. For every coordinate $j$, if $(r_{\text{ray}})_j$ has a nonzero interval endpoint that
   cannot be bounded by the corresponding finite variable bound $u_j$ (if $>0$) or $l_j$
   (if $<0$), verification fails closed (`return false`).
4. The outward upper bound on
   $\sup_{x \in [l_{\text{var}}, u_{\text{var}}]} (r_{\text{ray}}^T x + \beta_{\text{ray}})$
   satisfies `sep_hi <= certified_separator < 0`, yielding the contradiction
   $0 \le r_{\text{ray}}^T x + \beta_{\text{ray}} < 0$ for all feasible $x$.
5. `max_ray_residual` bounds $\|r_{\text{ray}}\|_\infty$ outward, and `exact_rational_certified`
   is audited against checked `Rational` dual-cone checks.

### `Status.unbounded` & `UnboundednessCertificate` (Zero-Tolerance Ray + Witness)

When `sol.status == .unbounded`, `sol.unboundedness_certificate` is guaranteed non-null
with a non-null primal-feasible `witness_x`, independently authenticated by
`UnboundednessCertificate.verify(m, extra, tol)` and `Solution.verify(m, extra, tol)`.

**Critical soundness rule (primal + dual infeasible models):**
A recession direction $d \ne 0$ with $Q d = 0$, $A d \in \text{rec}$, $A_c d \in K_c$,
and $c^T d < 0$ only proves *dual infeasibility*, **not** primal unboundedness unless the
primal feasible set is nonempty. Whenever HSD discovers a candidate recession direction,
`barrier.zig` executes a Phase-I feasibility HSD solve on $(Q = 0, c = 0)$ sharing the
same constraints, cones, `ClockGuard`, and wall-clock budget:
- If Phase-I finds a primal-feasible witness $x_0$ (within `options.tolerance`),
  `UnboundednessCertificate` attaches `witness_x = x_0` and certifies `Status.unbounded`
  (since $x_0 + t d$ remains feasible for all $t \ge 0$ and
  $f(x_0 + t d) = f(x_0) + t c^T d \to -\infty$).
- If Phase-I produces a Farkas `InfeasibilityCertificate`, `barrier.zig` returns
  `Status.infeasible` — **never** misclassifying a primal-infeasible + dual-infeasible
  model as unbounded!

**Mathematical statement proven by `UnboundednessCertificate.verify`:**
1. Source and cone authentication, symmetric PSD Hessian $Q$ (`ensurePsdSparse`).
2. `d != 0` finite and **exact zero** quadratic curvature `(Q d)_i == 0` for every $i$
   (checked via `certificate.Sum.zero()`, zero tolerance).
3. Exact box recession ($d_j \ge 0$ for finite $l_j$; $d_j \le 0$ for finite $u_j$) and
   exact linear row recession ($a_i^T d \ge 0$ for finite row lower; $a_i^T d \le 0$ for
   finite row upper; checked via `certificate.Sum.nonNegative` / `nonPositive`).
4. Zero-tolerance conic recession $A_c d \in K_c$ in original coordinates via exact
   `certificate.Sum` / outward IEEE-754 intervals (`verifyConeIntervalExactOrOutward`).
5. Strict improving slope `slope_hi <= certified_slope < 0` via exact `certificate.Sum`
   on $c^T d$, with bit-exact `source_slope` sign restoration for `.maximize`.
6. When `witness_x` is present (required by `Solution.verify` for `Status.unbounded`),
   outward primal feasibility violation `<= tol` and `max_witness_violation` authenticated.

---

## 3. Ownership, `ClockGuard`, OOM Safety, and Complete Inferred Error Sets

- **Ownership & `ClockGuard`**: All returned certificates and solutions own their storage
  and must be `deinit`ed once. `ClockGuard` latches any transient source or cone mutation
  observed on *any* clock tick (including across sparse KKT, HSD, Phase-I feasibility, and
  final certificate verification) and fails closed with `error.SourceMutated`.
- **Exhaustive OOM tests**: `std.testing.checkAllAllocationFailures` covers:
  - `sparse_ldl.zig`: AMD ordering, symbolic `etree`/pattern analysis, numeric init,
    factorization, and refinement on 2D grid and arrowhead SQD matrices;
  - `barrier.zig`: `.sparse_ldl` feasible SOC+RSOC, `.sparse_ldl` + HSD infeasible SOCP,
    and `.sparse_ldl` + HSD unbounded degenerate PSD QP (including Phase-I witness).
- **Exact compiler-inferred error sets** (extracted via Zig `@typeInfo` reflection):

| Function | Complete Error Set |
|---|---|
| `sparse_ldl.Symbolic.analyzeUpper` | `OutOfMemory, DimensionOverflow, DimensionMismatch, InvalidMatrix` |
| `sparse_ldl.Symbolic.analyzeCsc` | `OutOfMemory, DimensionOverflow, DimensionMismatch, InvalidMatrix, NotSymmetric` |
| `sparse_ldl.Numeric.init` | `OutOfMemory` |
| `sparse_ldl.Numeric.loadValues` | `DimensionMismatch, InvalidMatrix` |
| `sparse_ldl.Numeric.factor` | `DimensionMismatch, InvalidMatrix, Singular` *(allocation-free)* |
| `sparse_ldl.Numeric.solve`, `solveRefined` | `DimensionMismatch` *(allocation-free)* |
| `sparse_ldl.SparseLdlt.factor` | `OutOfMemory, DimensionOverflow, DimensionMismatch, InvalidMatrix, NotSymmetric, Singular` |
| `sparse_ldl.SparseLdlt.refactor` | `DimensionMismatch, InvalidMatrix, Singular` *(allocation-free)* |
| `barrier.solve`, `solveWithStats`, `Model.solveBarrier` | `OutOfMemory, DimensionOverflow, InvalidTerm, DuplicateQuadraticEntry, DimensionMismatch, InvalidMatrix, NonConvex, NotSymmetric, UncertifiedCurvature, InvalidOptions, InvalidBounds, UnrepresentableCoefficient, InvalidCone, InvalidObjective, InfeasibleBounds, SourceMutated, NumericOverflow, UncertifiedSolution` *(identical to v0.2.0)* |
| `BarrierCertificate.verify`, `InfeasibilityCertificate.verify`, `UnboundednessCertificate.verify`, `barrier.Solution.verify` | `OutOfMemory` |

---

## 4. Intentional Disclosures & Limitations

- `sparse_ldl.zig` is a scalar up-looking sparse $LDL^T$ solver with quotient-graph AMD
  and static/dynamic SQD diagonal regularization — **not** a supernodal/multifrontal BLAS-3
  or 2×2 Bunch–Kaufman pivoting solver. Highly dense matrices or poorly conditioned
  indefinite blocks without SQD sign separation may require extra regularization or
  fall back to `numerical_limit`.
- Single-iteration equality-only sparse QPs (`SparseQP64`, `SparseQP256`) spend most of
  their runtime in exact 4352-bit `certificate.Sum` dual-bound certification rather than
  KKT factorization; multi-iteration sparse LPs, constrained QPs, and multi-contact SOCPs
  (`SparseLP512`, `SparseBoxQP256`, `FrictionSOC12`, `FrictionSOC64`) realize large
  end-to-end speedups from symbolic reuse and $O(\text{nnz}(L))$ numeric solves.
- Exact nullspace polishing for recession rays with coupled equalities / degenerate $Q$
  uses bounded checked-`Rational` Gaussian elimination (`<= 64` active variables,
  `<= 48` rows) so large degenerate recession systems whose raw floating-point ray does
  not already satisfy exact `Q d = 0` fail closed to `iteration_limit`/`numerical_limit`
  rather than ever emitting an unverified unboundedness claim.
- Primal feasibility of `BarrierCertificate.x` and `UnboundednessCertificate.witness_x`
  is **tolerance-qualified** (`<= options.tolerance`), whereas dual-cone membership,
  Farkas separation, `Q d = 0`, and conic/linear recession are **zero-tolerance** exact
  / outward-rounded proofs.
