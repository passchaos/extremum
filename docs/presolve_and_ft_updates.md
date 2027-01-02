# Extremum v0.2.4 — Sparse Forrest–Tomlin LU, Incremental DSE & Certified Exact-Rational Presolve

Extremum v0.2.4 extends the pure-Zig, zero-dependency, CPU-only solver stack with:

1. **Closure of `704f`'s two numerical edge cases in `extremum.dual_simplex`**:
   - Guards `if (e.z[j] != 0.0)` before calling `std.math.ldexp(e.z[j], shift)` in Phase-I recession-ray scaling, avoiding Zig 0.16.0's `ldexp(0.0, shift >= 54) -> 2^(shift - 1077)` quirk on rays with `|c^T z| <= 2^-60`.
   - Applies exact power-of-two ray scaling for unconstrained `m_orig == 0` models with tiny negative costs (or tiny positive costs on variables with `lower = -inf`), certifying strict zero-tolerance recession rays even with `allow_cold_fallback = false`.
2. **Sparse Forrest–Tomlin (FT) Rank-1 Basis Updates & Incremental Exact-Formula Dual Steepest-Edge (DSE) Pricing (`extremum.dual_simplex`)**.
3. **Opt-In Certified Exact-Rational Structural Presolve & Postsolve (`extremum.exact_presolve`, wired into `dual_simplex` and `milp`)**.

## Non-Negotiable Soundness Contract

- **`src/certificate.zig` is strictly untouched** (`329` lines, SHA-256 `e6a37190b574c90f1937bec2c232c621dd68ddba036995639c6d581a8064f27f`).
- **Forrest–Tomlin updates are strictly an inner-loop speed optimization**: on every final `.optimal` / `.infeasible` / `.unbounded` termination and every warm-basis admission, `dual_simplex` ALWAYS refactorizes fresh (`lu.updateCount() == 0`), passes through the unchanged Banach/Neumann-series `certifyBasisInverse` (`rho <= 0.5`), computes rigorous worst-case dual/reduced-cost enclosures using exact 4352-bit `cert.Sum` residuals, and passes through unchanged `src/certificate.zig`.
- **Exact-rational presolve is strictly opt-in (`false` by default)** in both `dual_simplex.Options.exact_presolve` and `milp.Options.exact_structural_presolve`, keeping default behavior 100% bit-identical to v0.2.3 when disabled.
- **Postsolve NEVER returns an uncertified status**: every LP result recovered from presolve is verified on the **ORIGINAL unpresolved model** by unchanged `src/certificate.zig` + `certifyBasisInverse`, and every MILP incumbent recovered from presolve is verified with **zero tolerance** (`milp.feasible(original, x, 0.0, true)`). If postsolve or certification fails for any reason, the solver fails closed and falls back cleanly to solving the original unpresolved model.

## Pillar 1 — Sparse Forrest–Tomlin Rank-1 LU Updates & Incremental DSE

### Sparse Forrest–Tomlin (`SparseFactor.applyForrestTomlin`)

When basis column `basis_pos` (original U-column `p = inv_col[basis_pos]`) is replaced by entering column `a_q`:

- `btranUnit(leave_p, rho_buf, ut_buf)` already computes `ut_buf = U^{-T} e_p` as an intermediate vector at zero extra BTRAN cost.
- `ftranSparseCol(a_csc, j_enter, -1.0, d_col, spike_buf)` already computes `spike_buf = M_all P_0 D^{-1} a_q` prior to `U^{-1}` at zero extra FTRAN cost.
- Row elimination multipliers `mu_k = -u_{pp} * ut_buf[k]` for `u_rank[k] > u_rank[p]` eliminate row `p` from all subsequent U-columns; row `p` is lazily masked in O(1) via `row_elim_step[p]` and `col_birth[c]` while the sparse spike column replaces column `p` in flat pools and `p` shifts cyclically to the end of `u_order`.
- All pool capacities (`ft_rows`, `ft_idx_pool`, `ft_val_pool`, `spike_idx_pool`, `spike_val_pool`) are reserved upfront via `ensureUnusedCapacity` before any field mutation, guaranteeing atomic OOM rollback with zero leaks.
- **Automatic drift & growth guards**: if `|mu_k| > 1e8`, `|new_diag| <= piv_tol * (1 + ||spike||_inf)`, `|new_diag| < 1e-9 * min_pivot`, or `|new_diag - old_diag * piv| > 1e-4 * (1 + |old_diag * piv|)`, or when `ft_step >= lu_max_updates`, `dual_simplex` triggers an immediate fresh sparse threshold-Markowitz LU refactorization (`stats.ft_refactors += 1`).

### Incremental Dual Steepest-Edge (`DSE`)

Given leaving row `leave_p`, exact row weight `beta_p_exact = ||rho_p||_2^2` (recomputed directly from `rho_buf` on every pivot), pivot column `d_col = B^{-1} a_q`, and a single extra FTRAN `v_dse = B^{-1} rho_p`:

$$\gamma_i' = \gamma_i - 2 \frac{\alpha_i}{\alpha_p} \tau_i + \left(\frac{\alpha_i}{\alpha_p}\right)^2 \gamma_p, \qquad \gamma_p' = \frac{\gamma_p}{\alpha_p^2}$$

- Weights are floored at `1e-4` to prevent catastrophic cancellation.
- Drift between tracked `beta[leave_p]` and exact `beta_p_exact` (`< 0.25x` or `> 4.0x`) increments `dse_drift_count`; exceeding the drift threshold or `dse_refresh_interval` triggers `refreshDseWeights()` (`stats.dse_refreshes += 1`).
- On all-logical starting bases (`B = -I`), `initDseWeights()` initializes `beta[p] = 1.0` in `O(m)` instead of `O(m^2)` BTRANs.

### `dual_simplex.Options` & `dual_simplex.Stats` Additions

- `Options.use_forrest_tomlin: bool = true` (set `false` to select product-form sparse eta updates).
- `Options.dse_refresh_interval: usize = 256` (`0` disables periodic refresh).
- `Options.exact_presolve: bool = false` + `Options.exact_presolve_options: exact_presolve.Options = .{}`.
- `Stats`: `ft_updates`, `ft_refactors`, `dse_refreshes`, `presolve_applied`, `presolve_eliminated_vars`, `presolve_eliminated_rows`, `presolve_fallbacks`.

## Pillar 2 — Certified Exact-Rational Structural Presolve (`extremum.exact_presolve`)

All arithmetic uses checked `i128` rationals (`rational_basis.Rational`). Every value emitted into the reduced `model.Model` is verified bit-exact via `Rational.toF64Exact()`. Any `i128` overflow (`stats.overflow_skips`) or non-dyadic coefficient/bound (`stats.inexact_skips`) is skipped fail-closed without silent float rounding.

### Implemented Reductions

1. **Empty & redundant rows, fixed variables (`l_j == u_j`)**: exact objective offset accumulation, row RHS shifts, and exact infeasibility detection.
2. **Singleton rows**: exact variable bound tightening (with exact `ceil`/`floor` integer rounding on MILP models; strictly disabled when `relax_integrality = true` for LP relaxation solves).
3. **Forcing & redundant rows**: exact rational row activity bounds `[min_act, max_act]` detecting forcing rows (fixing every variable in the row to its extreme bound) and redundant rows.
4. **Doubleton equality substitution** (`a_1 x_1 + a_2 x_2 = b`): substitutes one variable out of the model, updating bounds, costs, objective offset, and all incident rows in checked `i128` rational arithmetic (only when all resulting reduced-model coefficients/bounds are bit-exact binary64 dyadics).
5. **Parallel / duplicate row detection & tightening**: normalized exact-rational row hashing and proportionality testing `a_r2 = lambda * a_r1`, tightening bounds on the retained row, eliminating the dominated row, or producing an exact Farkas infeasibility witness on conflict.
6. **Dual-implied variable fixing, pairwise dominated columns, and implied-free substitution**:
   - Dual-implied forcing (`passDualFixing`): fixes variables whose reduced cost has guaranteed sign under row dual signs.
   - Pairwise dominated columns (`passDominatedColumns`): hashes normalized column signatures and fixes strictly dominated parallel columns to their bound.
   - Implied-free singleton/doubleton substitution (`passImpliedFree`): detects variables whose bounds are implied by other rows and substitutes them out of equality rows without losing optimality.

### Exact Postsolve Reconstruction

`exact_presolve.Result` stores the owned step stack (`steps`) and index maps (`var_map`, `row_map`) to unwind in reverse order:

- **`postsolveOptimal(g, x_red, y_red, col_status_red)`**: reconstructs full original `x`, `y`, `rc`, `col_status`, and a full-rank original `basis`, then `dual_simplex` maps them to canonical form and certifies via `certifyBasisInverse` + unchanged `src/certificate.zig`.
- **`postsolveInfeasible(g, farkas_red)`** & **`buildCanonicalFarkasFromSigned(...)`**: unwinds signed row Farkas multipliers back through parallel merges, doubleton substitutions, and forcing/singleton rows, then verifies a strict Farkas proof on the original model via unchanged `src/certificate.zig`.
- **`postsolveUnbounded(g, x_red, ray_red)`**: unwinds both a feasible primal point `x` and a strict recession direction `ray` back to original coordinates, scales by an exact power of two if needed, and certifies via unchanged `src/certificate.zig`.
- **`postsolvePrimal(g, x_red)`**: reconstructs MILP primal solutions for `milp.Options.exact_structural_presolve = true`, followed by zero-tolerance verification `milp.feasible(original, x_orig, 0.0, true)`.

### Public API & Ownership

- `exact_presolve.presolve(allocator, src, options, stats_out) !Result`
- `Result.deinit()`, `Result.postsolveOptimal(...)`, `Result.postsolveInfeasible(...)`, `Result.postsolveUnbounded(...)`, `Result.postsolvePrimal(...)`
- All returned structs own their allocations and must be `deinit()`ed. Transient mutations to `src` during caller `Clock.now` callbacks are rejected with `error.SourceMutated`. Nonlinear models (quadratic/conic) are rejected with `error.NotLinear`.
