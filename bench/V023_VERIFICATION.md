# Extremum v0.2.3 qualification report — frozen v5

## Scope and provenance

Extremum v0.2.3 implements certified sparse revised Dual Simplex with Harris two-pass
BFRT, Dual Steepest-Edge pricing, periodic Bland fallback, sparse threshold-Markowitz
LU and product-form sparse eta updates. Public entry points are `solveLp`,
`reoptimizeFromBasis`, `reoptimizeWithAddedBoundsAndCuts`, `boundedBasisFromCrossover`,
and `Solution.verify`. It handles bounded/free/fixed/ranged LPs, degenerate faces,
infeasibility, recession rays, branch-bound tightenings, and appended cuts.

MILP integration remains **opt-in**: `use_barrier_crossover_root = false` and
`use_sparse_dual_reopt = false` preserve existing defaults. Enabled runs use certified
Barrier+Crossover roots and parent-basis dual reoptimization, with deterministic
fallback and the existing exact-rational cut/bound/heuristic safety checks intact.

- Unchanged Git HEAD: `8b6af57378f6d163de07aa589503a0694f6a45c9`; **0 commits/pushes**.
- Compiler: `/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig`, **Zig 0.16.0**.
- Host: Linux aarch64, **CPU-only, 0 GPU runs**; `.dependencies = .{}`; zero C/FFI.
- Trusted `src/certificate.zig`: **strictly untouched, 329 lines**, SHA-256
  `e6a37190b574c90f1937bec2c232c621dd68ddba036995639c6d581a8064f27f`.
- Preserved baseline: `/nav_env/Temp/extremum-v022-frozen-v2`, untouched/read-only.
- Final snapshot: `/nav_env/Temp/extremum-v023-frozen-v5`, with a verified
  `SOURCE_MANIFEST.sha256` and `chmod -R a-w`; obsolete v4 removed.
- API and ownership: [docs/dual_simplex_warmstart.md](../docs/dual_simplex_warmstart.md).

Files added for this release: `src/dual_simplex.zig`, `src/dual_simplex_test.zig`,
`examples/dual_simplex_warmstart.zig`, `docs/dual_simplex_warmstart.md`,
`bench/v023.zig`, `bench/v023_oracle.zig`, `bench/fraction_v023.py`, and this report.
Integration/version/docs changes: `src/milp.zig`, `src/root.zig`, `build.zig`,
`build.zig.zon`, and `README.md`.

## Permanent numerical-linear-algebra closure

### Banach / Neumann-series verified inverse, not a pivot heuristic

`verifyBasisCertificate`, `verifyBoundedBasis`, `buildBasisCertificate`, and live
warm-basis admission independently invoke `certifyBasisInverse`. Numerical LU pivot
thresholds may reject a difficult basis, but **cannot certify its rank**.

For a basis $B$, let $D=\operatorname{diag}(d_i)$ contain finite positive normal
powers of two and $B_s=D^{-1}B$. Row equilibration prevents extreme-scale elimination
overflow without changing the exact mathematical rank. The approximate inverse
$R_s$ is formed **one column at a time** using `lu.ftranScaledUnit`; a basic logical
$B[:,k]=\pm e_j$ supplies its exact inverse column $\pm d_j e_k$ in $O(1)$.
No dense $m\times m$ inverse/factor buffer is allocated.

For each inverse column, the raw, unscaled residual
$$q_{ij}=d_j\delta_{ij}-\sum_k B_{ik}(R_s)_{kj}$$
is accumulated in the unchanged **4352-bit `cert.Sum`**. Error-free TwoSum/FMA
compression is used only in a checked exponent range; every compressed expansion
still goes through `cert.Sum`. Underflow, overflow, or expansion exhaustion replays
**all raw products** in `cert.Sum`. No `gamma_K` approximation or residual-contraction
heuristic authenticates rank.

Outward-rounded additions/divisions give
$$\rho\ge\max_j\sum_i |q_{ij}|/d_i=\|I-B_sR_s\|_1,$$
and an outward-rounded, finite $\|R_s\|_1$ upper bound. Requiring **$\rho\le0.5<1$**
proves **$\det(B)\ne0$ over the rationals**, independently of any LU cancellation,
and bounds
$$\|B_s^{-T}\|_\infty\le\frac{\|R_s\|_1}{1-\rho}.$$
The denominator is rounded downward and division upward. All non-finite bounds fail
closed. A singular basis of any dimension cannot pass this norm test.

### Rigorous true-dual and reduced-cost intervals

Two optional binary64 BTRAN corrections improve accuracy, but are never trusted as
proofs. The three-term center $\widehat y=y+\delta_1+\delta_2$ is kept as **separate
terms** in `cert.Sum`; the exact final residual is
$$r=c_B-B^T y-B^T\delta_1-B^T\delta_2.$$
Let $u_k$ be outward-rounded bounds on $|r_k|$, with exact zero only when `Sum.zero()`
proves it. A tighter residual-aware Neumann bound is computed column-by-column:
$$E\ge\frac{\max_j\sum_k |(R_s)_{kj}|u_k}{1-\rho}
\ge\|D(y^*-\widehat y)\|_\infty,\qquad y^*=B^{-T}c_B.$$
Thus each row has the rigorous enclosure $|y_i^*-\widehat y_i|\le\varepsilon_i=E/d_i$.
This is at least as accurate as the requested norm-times-residual bound, and avoids
an unrelated row or global cost scale masking a bad block.

Every dual sign and reported-dual consistency check uses the **worst-case side** of
this interval in `cert.Sum`. Every structural reduced cost similarly uses
$$\mathrm{rc\_err}_j\ge\sum_i |A_{ij}|\varepsilon_i$$
with outward-rounded products/sums, checking `rc_hat - rc_err >= -tol` or
`rc_hat + rc_err <= tol` as appropriate. Exact basic/nonbasic values, complementary
slackness, `.fixed` exclusivity, source/canonical equality, and original/canonical
basis bijection are still authenticated. The old one-step `1e-3 * r_norm` contraction
gate has been removed completely.

### Audit replays and scale handling

- **V4-1:** exact rank-2 `3x3` interior witness at `tol=0`; live singular warm bases
  with zero/nonzero costs rejected and replaced by certified full-rank vertices.
- **V4-2:** scalar `B=[[3]]`, off-basis `-2^95`/`-2^122`/`-2^200`, both bounded and
  unbounded forgeries at `1e-8`/`1e-16`; integer `{0,1,3,8}` bidiagonals `m=34,44`.
  A tolerance-feasible `m=10` control remains accepted, rather than failing on
  artificially inflated pivot metadata.
- **V4-3:** `diag(1,B_3x3_pert)` cannot mask the true `+1024` row-dual violation.
- **M4-1:** power-of-two row equilibration, full pivot/multiplier cancellation-scale
  propagation, overflow-safe scale handling, and column-threshold Markowitz
  selection retain the extreme-scale full-rank `5x5` warm basis with **0** warm-basis
  fallbacks. Rank acceptance still depends on the exact Banach test, not these heuristics.
- Tiny negative costs on one-sided/free structural variables are not erased before
  phase I. Its homogeneous cone is solved without a relaxed primal tolerance;
  strict descent is accumulated in `cert.Sum` and tiny rays are scaled by exact
  powers of two. Live scalar unbounded replays emit strict, zero-tolerance verified
  recession rays, not `.optimal`.
- All earlier v1/v2/v3 regressions remain: fixed `d<0` box bases, `-0.0`/NaN/Inf
  rejection, empty unused slices, authenticated `proof.basis`/tableau/nonbasic,
  unrelated `BIG_C=1e308`, rank-1 scaled/prime matrices, absorbed dual corrections,
  Fibonacci bases, tiny contradictory Farkas multipliers, and loose `2^60` slacks.

**Contract boundary:** nonsingularity is mathematically exact; optimal LP primal,
dual, complementary, and objective checks remain numerical at the caller's `tol`.
This is not an exact-rational optimal-objective theorem for every ill-conditioned
LP. An unrepresentable tight binary64 vertex/dual or an unprovable inverse interval
may fail closed with `UncertifiedSolution`. Farkas and recession signs remain strict.

## Qualification gates

Fresh, distinct local/global `/tmp` caches were used. All workspace/scratch build
outputs were removed before sealing. Disk space was checked before qualification;
when unrelated `/nav_env` storage later fell below 30 GiB, the parent restored it
and the final benchmark gate was rebuilt cleanly at **153 GiB** available (`/`: 56 GiB).

| Gate | Result |
|---|---|
| Debug `zig build test --summary all` | **281/281**, 3/3 steps, **0 leaks** |
| ReleaseSafe `zig build test --summary all` | **281/281**, 3/3 steps, **0 leaks** |
| ReleaseFast `zig build test --summary all` | **281/281**, 3/3 steps, **0 leaks** |
| Public ReleaseSafe examples | **12/12**, 36/36 steps |
| ReleaseSafe CLI | **0.2.3**, static aarch64 ELF, **NO_INTERP_NO_DYNAMIC** |
| CLI `solve examples/linear.mps` | optimal, objective `-10`, 2 iterations, certificate verified |
| CLI `solve examples/knapsack.lp` | optimal, objective `9`, 1 node, bound `9` |
| `zig fmt --check .`, `git diff --check` | PASS |
| Certificate 329 lines / SHA-256, empty dependencies, zero C/FFI | PASS |

The public examples are exact-gmi, rational-basis, rational-dual, rational-presolve,
exact-cover, exact-mir, exact-primal, exact-conflict, barrier-lns, sparse-barrier-hsd,
lp-crossover, and dual-simplex-warmstart (each prefixed `example-`).

Exhaustive `checkAllAllocationFailures` covers cold optimal/infeasible/unbounded LPs,
warm bound/cut reoptimization, dual-clock pipelines, hardened verification, fixed
negative-cost boxes, maximize-zero canonicalization, opt-in MILP, two-pass refinement,
Banach inverse construction (including raw underflow replay and null-return rejection
with a deliberately wrong LU), and all associated ownership paths. Additional exact
compression tests compare **2,048** deterministic product batches limb-for-limb with
`cert.Sum`, plus subnormal/overflow and outward-rounding controls. ClockGuard,
non-LP rejection, and `threads=1` versus `threads=4` MILP tests pass.

## Independent Python `Fraction` oracle

`bench/fraction_v023.py` now separates honest solve cases from mathematically invalid
basis witnesses instead of treating an interior singular witness as a successful
cold vertex solve:

- **281 ordinary cases:** 189 cold LPs, 68 warm chains producing 124 bound/cut steps,
  and 24 opt-in MILPs with baseline/brute-force checks and `1T == 2T` parity.
- **21 explicit linear-algebra cases:** 18 forged basis witnesses with **41** rejection
  checks, plus 3 live singular/extreme-scale warm admissions. Python independently
  proves exact rank or solves $B^Ty^*=c_B$ over `Fraction`, confirms the true sign
  violation, confirms that the old numerical LP proof passes, and requires the
  strengthened public verifier to reject. Warm results receive the same exact
  source/canonical full-rank checks as ordinary LP records.
- **316 recorded LP results** (189 cold + 124 ordinary warm + 3 algebra warm),
  strict Farkas/ray checks, exact `Fraction` KKT arithmetic at the documented numerical
  tolerances, and Gaussian-elimination full-rank checks of both bases.

| Check | Debug = ReleaseSafe = ReleaseFast |
|---|---:|
| Total cases | **302** |
| Ordinary cold LP / warm steps / MILP results | **189 / 124 / 24** |
| Algebra cases / live algebra warm results | **21 / 3** |
| Generic plus algebra forgeries rejected | **2,153 / 2,153 (100%)** |
| Cold fallbacks / violations | **0 / 0** |
| Noncanonical `-0.0` records | **0** |

| Artifact | SHA-256 |
|---|---|
| Generated `oracle_cases_v023.zig` | `acb6309161d68e0bcbbcaf739ce542c95a20f40358d25240766e395b88559cc4` |
| Debug / ReleaseSafe / ReleaseFast records (identical) | `ffcc9c94246428a60317145f0f802e26bd4a4442cebbdac1d5e4a1c69b7521a7` |
| v0.2.2 regression corpus | `58fa3c2fdf7a4206e38b93fa974566ab970d9fe7e19aee9a9299f0cf11a3adc5` |
| v0.2.2 regression records (identical across modes) | `6e5d6208e0344ed9242b26cf303fb2945e85a4680be38b7d6faccd1e82b3a982` |

The v0.2.2 regression also passes **220** models (148 optimal exact-rank vertices,
44 Farkas, 28 rays), **400/400** forgeries, and **0** violations.

## Paired ReleaseFast CPU benchmarks

`zig build bench-v023 -Doptimize=ReleaseFast`, rebuilt with fresh local/global caches
and >30 GiB available on both filesystems. **Five interleaved repeats**, with every
solve verified; times include the unchanged dense canonical LP verifier and the new
rigorous inverse/dual enclosures. No uncertified or verification-skipped timing is used.

### Cold sparse Dual Simplex versus primal revised Simplex

| Fixture (`n`, rows) | Dual p50 [min..max], ms | Primal p50 [min..max], ms | Dual `p2 / BFRT / LU` | Primal iterations | Primal / dual |
|---|---:|---:|---|---:|---:|
| SmallLP16 (16, 9) | 0.758 [0.737..0.978] | 0.477 [0.471..0.501] | 9 / 6 / 3 | 18 | **0.63x** |
| SparseLP64 (64, 39) | 2.950 [2.907..4.315] | 4.846 [4.830..4.955] | 35 / 25 / 3 | 63 | **1.64x** |
| SparseLP128 (128, 79) | 6.210 [6.145..6.250] | 33.113 [33.003..33.209] | 73 / 50 / 4 | 129 | **5.33x** |
| SparseLP256 (256, 159) | 13.850 [13.722..13.894] | 218.470 [217.827..220.865] | 150 / 100 / 5 | 259 | **15.77x** |
| SparseLP512 (512, 319) | 32.256 [32.015..32.532] | 1715.618 [1714.358..1717.937] | 299 / 202 / 7 | 516 | **53.19x** |

All cold dual rows have `p1=0` and `used_cold_fallback=false`.

### Warm reoptimization: +2 bound tightenings, +2 violated cuts

| Fixture | Warm p50 [min..max], ms | Cold dual p50 [min..max], ms | Cold primal p50 [min..max], ms | Warm / cold-dual pivots | Speedup vs cold dual / primal |
|---|---:|---:|---:|---|---:|
| SparseLP128 | 6.156 [6.045..6.160] | 6.220 [6.193..6.308] | 33.183 [33.078..33.251] | 5 / 82 | **1.01x / 5.39x** |
| SparseLP256 | 13.221 [13.113..13.300] | 13.759 [13.721..13.922] | 219.286 [219.055..219.808] | 5 / 168 | **1.04x / 16.59x** |
| SparseLP512 | 30.350 [30.276..30.403] | 32.781 [32.582..33.149] | 1734.517 [1732.058..1741.304] | 5 / 338 | **1.08x / 57.15x** |

Each warm run retains dual feasibility (`dual_feas=1`, `p1=0`); cold primal iterations
are 129/258/516. The 512 case has **67.6x fewer dual pivots**, but its shared canonical
certification/inverse-proof floor limits the end-to-end advantage over cold dual.

### Opt-in MILP versus unchanged baseline MILP

Both configurations use `.cuts=false, .branching=.pseudocost`, match objectives and
node counts, and verify zero-tolerance primal feasibility.

| Fixture (nodes) | Baseline p50 [min..max], ms | Opt-in p50 [min..max], ms | Warm / dual-feasible / p2 | Baseline / opt-in |
|---|---:|---:|---|---:|
| RootOnlyMILP6 (5) | 1.663 [1.659..1.827] | 1.812 [1.802..1.960] | 8 / 8 / 6 | **0.92x** |
| TinyMILP8 (15) | 5.409 [5.381..5.471] | 6.365 [6.250..6.485] | 20 / 20 / 24 | **0.85x** |
| SmallMILP16 (63) | 32.560 [32.448..32.866] | 35.387 [35.293..35.858] | 67 / 67 / 102 | **0.92x** |
| SparseMILP80 (35) | 125.449 [125.332..125.603] | 119.508 [118.870..119.837] | 39 / 39 / 66 | **1.05x** |
| SparseMILP160 (35) | 377.611 [373.227..378.621] | 262.384 [258.618..262.565] | 39 / 39 / 67 | **1.44x** |
| SparseMILP256 (35) | 993.192 [990.817..994.273] | 492.074 [491.744..496.849] | 39 / 39 / 67 | **2.02x** |

**Honest overhead disclosure:** small LP/MILP models lose to their baseline because
mandatory verification and root setup dominate. Relative to archived v4 p50s,
SparseLP512 cold/warm are about **29%/34%** slower and SparseMILP256 about **9%** slower
end-to-end; the new mathematical certificate is not free. Pivot/node counts remain
unchanged, and strong **53.19x cold / 57.15x warm / 2.02x MILP** wins are retained.
These are local CPU fixtures, not industrial-solver superiority claims.
