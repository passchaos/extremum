# Extremum v0.2.5 — Gilbert–Peierls Hyper-Sparse LU & Exact-Rational 2-Row Aggregated MIR Cuts

Extremum v0.2.5 adds two pure-Zig, zero-dependency, CPU-only mathematical programming upgrades on top of v0.2.4 while keeping `src/certificate.zig` strictly untouched (`329` lines), `.dependencies = .{}`, zero C ABI/FFI, and default MILP behavior bit-compatible with v0.2.4.

---

## Pillar 1 — Hyper-Sparse Gilbert–Peierls Topological DFS FTRAN/BTRAN & Markowitz Degree-Bucket LU (`extremum.dual_simplex`)

### Architecture

1. **Markowitz Minimum-Degree Bucket LU (`SparseFactor.factor`)**:
   - Replaces linear O(m) pivot scanning with explicit row/column active degree arrays (`work_rdeg`, `work_cdeg`), active row-incidence lists (`work_rhead`, `work_rnext`, `work_rcol`), and doubly-linked degree buckets (`work_bhead`, `work_bprev`, `work_bnext`) up to `max_bucket = m`.
   - Singleton columns (`col_deg == 1`) and singleton rows (`row_deg == 1`) are eliminated immediately in O(1) bucket pops before general `(row_deg - 1) * (col_deg - 1)` Markowitz search with threshold numerical stability `|piv| >= piv_thresh * col_max` (`piv_thresh = 0.1`, relaxing to `1e-3` only on near-singular fallback).
   - Dynamic fill-in maintenance updates row/column degrees and buckets incrementally, reducing sparse fill (`lu_nnz`) and factorization time on banded and coupled sparse LPs (`SparseLP512..2048`, `CoupledLP256..512`) and MILP node LP re-solves (`SparseMILP80..256`).
   - Auxiliary transpose/row CSR patterns (`lt_ptr`/`lt_idx` for `L^T` reach and `ut_ptr`/`ut_idx` for `U^T` reach, plus `l_ptr`/`u_ptr` CSC pointers) are precomputed once per refactorization so Gilbert–Peierls DFS reach requires zero per-solve allocations.

2. **Gilbert–Peierls Topological DFS Reach (`ftranSparse`, `btranSparse`, `ftranScaledUnitSparse`)**:
   - For sparse RHS inputs — unit vectors `e_j`, single sparse matrix columns `A_j`, and sparse pivot rows — computes the exact nonzero reach in `L` and `U` via iterative (non-recursive, stack-safe) DFS using O(1) monotonic timestamp arrays (`dfs_mark`, `dfs_stamp`, `acc_mark`, `acc_stamp`).
   - **Zero per-pivot heap allocations** and **O(1) scatter/gather workspace reset** (only the visited entries in `nz_out` are read/cleared; full `O(m)` array resets occur only on rare `u32` stamp wrap-around).
   - **Exact Bit-Identical `f64` Arithmetic**:
     - `L` forward solve (`ftranSparse`) and `U^T` forward solve (`btranSparse`) visit nodes in topological order; `U` backward solve (`ftranSparse`) and `L^T` backward solve (`btranSparse`) visit nodes in exact index order (identical floating-point accumulation order to dense `ftran`/`btran`).
     - Automatic density cutoff (`nnz > max(16, m / 5)`) seamlessly falls back to dense `ftran`/`btran` when intermediate fill becomes dense (tracked in `Stats.ftran_dense_fallbacks` / `Stats.btran_dense_fallbacks`), avoiding DFS overhead on dense subproblems.
   - Forrest–Tomlin rank-1 updates (`ft_v_col`, `ft_h_row`, `ft_u_row`) and eta fallback vectors integrate seamlessly into both sparse and dense solve paths, maintaining exact bit-for-bit parity (`use_hyper_sparse = true` vs `false`).

3. **Public Controls & Diagnostics (`dual_simplex.Options`, `dual_simplex.Stats`)**:
   - `Options.use_hyper_sparse: bool = true` (default enabled; set `false` to run dense FTRAN/BTRAN for exact A/B parity).
   - `Stats`:
     - `lu_nnz: usize` — total nonzeros across `L` and `U` factors.
     - `ftran_sparse_calls: usize`, `btran_sparse_calls: usize` — hyper-sparse DFS solve count.
     - `ftran_dense_fallbacks: usize`, `btran_dense_fallbacks: usize` — dense fallback count when intermediate reach exceeds the sparsity threshold.

4. **Unchanged Ironclad Soundness Contract**:
   - Hyper-sparse DFS, Markowitz ordering, and Forrest–Tomlin updates are strictly inner-loop speed optimizations.
   - Every final `.optimal`, `.infeasible`, or `.unbounded` termination and every warm-basis admission still refactorizes fresh (`lu.updateCount() == 0`) and passes through unchanged Banach/Neumann `certifyBasisInverse` (`rho <= 0.5`, exact 4352-bit residuals, rigorous true-dual/reduced-cost enclosures) and strictly untouched `src/certificate.zig` (`329` lines).

---

## Pillar 2 — Opt-In Exact-Rational 2-Row Aggregated MIR Cuts (`extremum.exact_aggr_cuts`)

### Mathematical Contract

Single-row MIR (`extremum.exact_mir`) cannot derive valid cuts when continuous linking variables — especially **free** continuous variables (`s in (-inf, +inf)`) or large-coefficient continuous slacks — appear in each constraint separately (e.g. `2*x0 - 3*s <= 3`, `4*x1 + 6*s <= 4`).

`extremum.exact_aggr_cuts` implements checked `i128` (`rational_basis.Rational`) exact-rational 2-row constraint aggregation followed by Marchand–Wolsey c-MIR / MIR rounding and full independent proof verification directly on the **ORIGINAL unrelaxed MILP**:

1. **Exact 2-Row Aggregation**:
   - Selects two distinct original rows `row_1 != row_2`, orientations `sign_1, sign_2 in { .upper, .lower }`, and coprime positive integer multipliers `mult_1, mult_2 > 0` (`gcd(mult_1, mult_2) == 1`, bounded by `max_multiplier = 64`).
   - Forms the exact `Rational` aggregated row:
     $$\sum_j a_j^{\text{agg}} x_j \le b^{\text{agg}}, \qquad a_j^{\text{agg}} = m_1 a_{1,j} + m_2 a_{2,j}, \quad b^{\text{agg}} = m_1 b_1 + m_2 b_2$$
   - Because `m_1, m_2 > 0`, any point satisfying the original constraints automatically satisfies the aggregated inequality over $\mathbb{Q}$.

2. **Three-Tier Deterministic Pair Selection (`separateVerifiedOnOriginal`)**:
   - **Tier 1 (Continuous Variable Cancellation — Highest Priority)**: For every continuous variable `c` (prioritizing **free** continuous variables where 1-row MIR is mathematically blocked!), pairs opposite-sign oriented rows (`a1[c] > 0`, `a2[c] < 0`) with exact coprime cancellation multipliers `m1 / m2 = |a2[c]| / |a1[c]|` (reduced via `gcd`, skipped if `max(m1, m2) > max_mult`) whenever at least one row touches a fractional integer variable at `x_lp`.
   - **Tier 2 (Integer Variable Cancellation)**: Pairs opposite-sign rows canceling shared integer variables to eliminate large-coefficient terms around fractional integers.
   - **Tier 3 (Unit `(1, 1)` Tight-Row Aggregation)**: Combines tight/nearly-tight oriented rows sharing a variable (fractional-shared first, then any shared variable where at least one row touches a fractional integer variable) with `(m1, m2) = (1, 1)`.

3. **Exact Bound Shifting, c-MIR Rounding & Primitive Lossless Storage**:
   - Every active variable `agg_a[j] != 0` must have a finite effective bound (`ceil(lo)`/`floor(hi)` for integers, `[0, 1]` clamped for binaries, exact finite `lo`/`hi` for continuous; any surviving unbounded/free active variable fails closed with `error.UnboundedVariable`).
   - Evaluates two shift policies (LP-closest bound & lower-preferred) and positive rational c-MIR divisors `delta > 0` drawn from distinct `|agg_a[j]|` of active integer variables (plus `1`).
   - Computes exact Marchand–Wolsey MIR coefficients in checked `Rational`:
     - Integer variables: $\lfloor \alpha_j \rfloor + \max\!\left(0, \frac{f_j - f_0}{1 - f_0}\right)$, where $\beta = \tilde{b}/\delta$, $f_0 = \beta - \lfloor\beta\rfloor \in (0, 1)$, $f_j = \alpha_j - \lfloor\alpha_j\rfloor$.
     - Continuous variables: $0$ if $\alpha_j \ge 0$, else $\alpha_j / (1 - f_0)$.
   - Unshifts back to source coordinates, clears denominators via exact LCM/GCD to primitive `i128` integers (`gcd(|int_c|, |int_rhs|) == 1`), checks `max_coeff_mag`, and requires **lossless** binary64 storage (`R.fromF64(f64) == R.fromInt(int_val)`) with zero dropped terms and strict violation at `x_lp` via exact `certificate.Sum`.

4. **Self-Contained Proof Replay (`AggrMirProof.verify`) & Memory/Mutation Safety**:
   - `AggrMirProof.verify(&original_model)` independently replays every step from `original_model` (model linearity & canonical `-0.0` check, `row_1 != row_2`, `mult_1, mult_2 > 0`, `gcd == 1`, `canceled_var` exact zero check, exact bound shifts, exact MIR formula, primitive integer scaling, lossless binary64 terms).
   - `separate` and `separateVerifiedOnOriginal` snapshot `original_m`, `target_m`, and `lp.x`, install a sticky `ClockGuard` rejecting any transient mutation during `Clock.now()` callbacks (`error.SourceMutated`), verify every staged cut on `orig_snap`, and commit atomically (zero partial cuts appended on OOM or mutation).
   - Single-`defer` owned buffers guarantee **0 memory leaks and 0 double-frees** under exhaustive `std.testing.checkAllAllocationFailures`.

### Opt-In MILP Integration (`milp.Options`)

- `exact_aggr_cuts: bool = false` — strictly opt-in; default `false` preserves bit-compatible v0.2.4 behavior.
- `exact_aggr_cuts_max_rounds: usize = 2` — root separation rounds.
- `exact_aggr_cuts_options.max_cuts_per_round: usize = 8` — max cuts admitted per round.
- `exact_aggr_cuts_node_max_depth: usize = 0` — optional bounded node separation depth.
- `exact_aggr_cuts_options: exact_aggr_cuts.Options = .{}` — fine-grained multiplier, pair, degree, coefficient-magnitude, and time budgets.
- `Solution.exact_aggr_cuts_stats: exact_aggr_cuts.Stats` — reports `rounds`, `cancel_pairs_tried`, `unit_pairs_tried`, `admitted`, `skipped_*`, `rejected_source`, and `max_coeff_mag`.

### Disclosure of Limits

- On LPs where untouched dense canonical `src/certificate.zig` verification dominates total wall time (`86%–92%` of total time on `SparseLP2048` and `CoupledLP512`), hyper-sparse FTRAN/BTRAN speeds up the inner simplex + LU engine by **~2.2x–2.7x**, yielding **1.10x–1.24x** end-to-end speedups on `SparseLP512..2048` and `1.01x–1.03x` on `CoupledLP256..512` (with ~7us negligible overhead on `SmallLP16`).
- On MILPs with no continuous-canceling or tight multi-row integrality structure, enabling `exact_aggr_cuts = true` incurs exact rational pair-checking overhead without reducing nodes; keep it opt-in for mixed-integer linking formulations (and combine with `exact_mir = true` when single-row knapsack cuts are also present).
- Checked `i128` arithmetic fails closed (`Overflow`, `UnrepresentableDyadic`, `CoeffTooLarge`) rather than silently rounding non-dyadic values or overflowing denominators.
