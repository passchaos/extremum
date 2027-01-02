# Koberstein Long-Step BFRT, Dirty-Row Dual Pricing & Exact `{0, 1/2}`-CG Cuts (`v0.2.6`)

Extremum `v0.2.6` advances both the certified sparse Dual Simplex LP engine and the
exact-rational MILP cutting-plane suite in **pure zero-dependency Zig 0.16.0**
(`.dependencies = .{}`, zero C ABI / FFI / libc, static ELF `NO_INTERP_NO_DYNAMIC`)
while keeping `src/certificate.zig` (`329` lines) **100% untouched** and preserving
strict opt-in bit-compatibility for default MILP options.

---

## Pillar 1 — Koberstein Long-Step BFRT & Hyper-Sparse Dirty-Row Dual Pricing (`src/dual_simplex.zig`)

### 1.1 Algorithm & Complexity

1. **Koberstein Two-Pass Harris Long-Step BFRT (`Options.use_bfrt: bool = true`)**:
   - **O(K) zero-sort fast path**: scans the sparse pivot-row candidates (`alpha_j` from
     hyper-sparse `btranSparse` + CSC/CSR dot product), computes the relaxed Harris dual
     step limit `theta_max = min_j (d_mag_j + dual_tol) / |alpha_j|` without sorting, and
     when the best candidate cannot flip (or flipping it would immediately eliminate the
     leaving basic residual `delta_p`), selects the entering column directly in a single
     linear pass.
   - **O(K + k_flip log K) in-place Floyd min-heap long step**: when multiple boxed
     entering variables (`l_j < u_j` finite) can flip across their opposite bound while
     respecting the Harris dual tolerance and reducing `|delta_p|`, builds an in-place
     min-heap (`O(K)`) ordered by relaxed dual ratio with zero-reduced-cost flippable
     candidates (`can_flip and d_mag == 0.0`) prioritized first, pops only the `k_flip`
     flippable breakpoints up to the Harris window, and compacts tentative flips safely
     at the tail of `cands` (`flip_start..cands_len`) with `ratio_strict <= theta_enter`.
   - **Pure zero-cost bound-flipping steps (`Stats.bfrt_pure_flips`)**: when flipping
     boxed variables with a numerically zero reduced cost (`d_mag <= dual_tolerance`) completely resolves the leaving
     row's primal infeasibility (`|delta_p| <= tol`) without changing the basis, `x_B` is
     updated directly via a sparse column update (`A_j * delta_x_j`) with zero Forrest–Tomlin
     eta append and zero basis factorization cost.
2. **Hyper-Sparse Dirty-Row Indexed-Heap Dual Pricing (private `DualEngine` indexed heap)**:
   - Maintains an O(1)-indexed binary max-heap over primal-infeasible basic rows keyed by
     DSE score `infeas^2 / w_i` (with deterministic smallest-index tie breaking matching
     dense DSE scan bit-for-bit!).
   - After each basis pivot or pure bound flip, only the rows touched by the sparse primal
     update (`x_B` dirty list from hyper-sparse FTRAN) have their infeasibility/DSE score
     re-pushed (`Stats.pricing_dirty_updates`), reducing per-pivot leaving-row selection
     from `O(m)` dense scan to `O(nnz(update) log m)` (`Stats.sparse_pricing_picks`),
     while remaining **bit-for-bit identical** (`use_hyper_sparse = true` vs `false`).

### 1.2 Options & Statistics

- `dual_simplex.Options`:
  - `use_bfrt: bool = true` (opt-outable for parity testing against short-step dual simplex)
  - `use_hyper_sparse: bool = true` (controls both Gilbert–Peierls DFS FTRAN/BTRAN and dirty-row private `DualEngine` indexed heap dual pricing)
  - `use_forrest_tomlin: bool = true`, `lu_max_updates: usize = 64`, `dse_refresh_interval: usize = 256`
- `dual_simplex.Stats` (new v0.2.6 counters):
  - `bfrt_flips: usize` — total boxed variable bound flips executed during long steps
  - `bfrt_pure_flips: usize` — basis-free zero-cost bound-flipping steps
  - `sparse_pricing_picks: usize` — leaving rows selected via dirty-row private `DualEngine` indexed heap
  - `pricing_dirty_updates: usize` — individual dirty-row heap refreshes

### 1.3 Soundness, `ClockGuard`, and OOM Contract

- **Ironclad certification**: optimal certificates and warm-basis rank admission use a
  fresh factorization (`lu.updateCount() == 0`) and unchanged Banach/Neumann
  `certifyBasisInverse` (`rho <= 0.5`, exact residuals and outward dual enclosures).
  Infeasibility and unboundedness require independently verified **zero-tolerance**
  Farkas/recession witnesses through untouched `src/certificate.zig`; direct
  contradictions and zero-row LPs do not pretend to need an inverse certificate.
- **v3 `ClockGuard` discipline**: recognizable `GuardedClock` adapters separately
  link `ObserverLatch.source_parent` (shared source rejection) and `deadline_parent`
  (the same caller-clock identity only). `stop()` is **local-only**: ignorable
  candidate skips and non-deadline reduced-solve errors do not poison the separator
  or the unpresolved fallback's clock. `rejectSource()` propagates upward
  unconditionally; `expire()` propagates only along shared deadline links.
  All elapsed helpers use saturating `clock_guard.elapsedNs`; every exact stage
  checks upstream expiry/rejection, so frozen `last - last == 0` cannot restart a
  positive budget. Shared guard cleanup uses cached timing, with **ZERO** caller
  callbacks after its latch freezes, including `defer`/`errdefer`.
  All 13 exact MILP option clocks plus structural presolve share original-source
  authentication; identical `(context, now)` clocks share the tightest supplied
  budget. Distinct clocks retain independent stage deadlines. A distinct presolve
  clock polls the outer deadline separately: its own expiry stops presolve without
  expiring the outer solver, while outer expiry still returns
  `error.UncertifiedSolution` before nested solves or fallback construction.
- **OOM safety**: exhaustive `std.testing.checkAllAllocationFailures` covers the BFRT
  candidate buffers, dirty-row heap, and certificate heap paths at `n = m = 66`.
  The Zero-Half suite additionally covers `n = 65` with two-word GF(2) workspaces.
- The `dse_refresh_interval` periodic refresh is applied to `m <= 256`; larger bases
  use drift-triggered refresh. Pure flips use the configured numerical dual tolerance;
  they do not weaken the final independent certificate.

---

## Pillar 2 — Opt-In Exact-Rational `{0, 1/2}` Chvátal–Gomory Cuts (`src/exact_zero_half.zig`)

### 2.1 Motivation & Mathematical Formulation

Single-row MIR (`exact_mir`) and 2-row aggregated MIR (`exact_aggr_cuts`) emit **0 cuts**
on pure-integer combinatorial graph, matching, set-packing, and 2-matching routing MILPs
where every constraint has unit integer coefficients and integer RHS (e.g., odd cycles
$C_5, C_7, C_9$, non-bipartite Edmonds blossoms, and 6-row 2-matching handle+tooth facets).

A `{0, 1/2}` Chvátal–Gomory cut combines a subset $S$ of $k \ge 1$ distinct oriented
original rows $(r_t, \text{sign}_t)$ with per-row minimal positive denominator-clearing
integer scale $\sigma_t = \text{lcm}_j(\text{den}(a_{r_t, j}), \text{den}(b_{r_t})) \in \mathbb{Z}_{>0}$:
$$
\sum_{t \in S} \sigma_t \bigl( s_t A_{r_t} x \le s_t b_{r_t} \bigr)
\quad\Longrightarrow\quad
\sum_{j} c_j x_j \le \beta, \qquad c_j, \beta \in \mathbb{Z}.
$$
Adding exact integer/binary bound parity adjustments (`BoundAdjust`):
- `.lower_half`: add $(-x_j \le -\lceil l_j \rceil)$ when $c_j$ is odd ($c_j \mapsto c_j - 1$ even, $\beta \mapsto \beta - \lceil l_j \rceil$),
- `.upper_half`: add $(+x_j \le \lfloor u_j \rfloor)$ when $c_j$ is odd ($c_j \mapsto c_j + 1$ even, $\beta \mapsto \beta + \lfloor u_j \rfloor$),
- `.none`: requires $c_j$ even (integer/binary) or $c_j = 0$ (continuous variables must cancel exactly across $S$),

yields strictly even integer coefficients $\tilde{c}_j = 2 \hat{c}_j$ and a strictly odd
integer right-hand side $\tilde{\beta}$ (`isOdd(adj_rhs)`). Dividing by 2 and taking the
Euclidean floor gives the exact integer-valid `{0, 1/2}`-CG inequality:
$$
\sum_{j} \hat{c}_j x_j \le \Bigl\lfloor \frac{\tilde{\beta}}{2} \Bigr\rfloor = \frac{\tilde{\beta} - 1}{2},
$$
normalized by $g = \gcd(|\hat{c}|, |\lfloor \tilde{\beta}/2 \rfloor|) \ge 1$ into a
primitive integer cut verified for lossless binary64 representation, canonical non-`-0.0`
encoding, exact shift representability via `certificate.Sum`, and strict LP violation at
$x_{\text{LP}}$.

### 2.2 GF(2) Separation Engine

1. Collects tight / near-tight (`slack < 1`) pure-integer oriented original rows (up to
   `max_candidate_rows = 256` with per-row minimal scale $\le$ `max_row_scale = 64`).
2. Computes each row's mod-2 variable parity bitvector (over fractional variables
   $l_j < x_j < u_j$) and effective mod-2 RHS parity incorporating tight integer bounds
   (`x_j == eff_lo` or `eff_hi`).
3. Runs bit-packed (`u64`) **GF(2) Gaussian elimination** with minimum-support pivot
   selection, followed by greedy even-nullspace and pairwise XOR support reduction to
   extract small-support odd-RHS subsets ($|S| \le$ `max_rows_in_cut = 32`).
4. Compiles each candidate subset through `deriveSubset` in checked `i128` arithmetic,
   independently replays `ZeroHalfProof.verify(original_m)` on the **ORIGINAL unrelaxed
   MILP**, evaluates exact violation (with binary64 efficacy used only for ranking),
   deduplicates, and commits up to `limit` cuts atomically via a single `defer`
   OOM-rollback guard. Source/target snapshots, current `lp.x`, `lp.status`, and
   `lp.source` are rechecked after the final callback and capacity reservation.
   LP slice rebinding is checked as well as mutations of the old allocation.

### 2.3 Public API & Exact Defaults

Exported as `extremum.exact_zero_half`:
- `RowSign` (`.upper`, `.lower`), `RowRef`, `BoundAdjust` (`.none`, `.lower_half`, `.upper_half`)
- `ZeroHalfProof` (with `deinit`, `matches`, and independent checked-`i128` `verify(&original_m)`)
- `deriveSubset(g, m, rows, x_lp, options, stats) !ZeroHalfProof`
- `separate(m, lp, limit, options, stats) !usize`
- `separateVerifiedOnOriginal(target_m, original_m, lp, limit, options, stats) !usize`

Exact defaults of `exact_zero_half.Options`:
- `max_candidate_rows: usize = 256`
- `max_rows_in_cut: usize = 32`
- `max_row_scale: u128 = 64`
- `max_cuts_per_round: usize = 8`
- `max_total_cuts: usize = 64`
- `max_coeff_mag: ?u128 = null`
- `max_separate_coeff: u128 = 1 << 16`
- `clock: ?Clock = null`, `max_time_ns: ?u64 = null`

Exact defaults in `milp.Options` (strictly opt-in; default `false` keeps v0.2.5 behavior bit-identical):
- `exact_zero_half_cuts: bool = false`
- `exact_zero_half_cuts_max_rounds: usize = 2`
- `exact_zero_half_cuts_node_max_depth: usize = 0`
- `exact_zero_half_cuts_node_max_rounds: usize = 1`
- `exact_zero_half_cuts_options: exact_zero_half.Options = .{}`

Results are reported in `milp.Solution.exact_zero_half_cuts_stats: exact_zero_half.Stats`.

---

## Historical v1 Paired ReleaseFast Benchmarks (CPU-only, 5 alternating repeats)

These are preserved v1 measurements. Historical v2 paired measurements are in
[`../bench/V026_V2_VERIFICATION.md`](../bench/V026_V2_VERIFICATION.md); current v3
clock-contract qualification is in
[`../bench/V026_V3_VERIFICATION.md`](../bench/V026_V3_VERIFICATION.md).

The identical `bench/v026_pair.zig` harness was compiled against read-only
`/nav_env/Temp/extremum-v025-frozen-v2` and live v0.2.6. Each case alternates
`(v0.2.5, v0.2.6)` / `(v0.2.6, v0.2.5)` five times. Every solve is certified,
and **all 20 cases have bit-identical objective values across all ten solves**.
Times below are solve p50 milliseconds, with `[min..max]` from those same five
samples; model construction and the additional external LP verifier are excluded.
This was a shared aarch64 host, not an isolated-frequency laboratory.

### BFRT / dirty-row LP engine and default-off sparse MILP controls

| Case | Frozen v0.2.5 ms | Live v0.2.6 ms | Speedup | Deterministic counters |
|---|---:|---:|---:|---|
| `BoxedSparseLP256` | 23.225 [22.918..23.917] | 23.359 [22.474..29.638] | **0.99x** | pivots `165 -> 154`; flips `229`, pure `0`, LU `5 -> 5` |
| `BoxedSparseLP512` | 53.682 [53.099..65.817] | 53.101 [52.757..53.508] | **1.01x** | pivots `296 -> 278`; flips `479`, pure `1`, LU `7 -> 7` |
| `BoxedSparseLP1024` | 113.452 [111.495..114.242] | 107.079 [106.152..111.030] | **1.06x** | pivots `737 -> 585`; flips `1017`, pure `11`, LU `14 -> 12` |
| `BoxedSparseLP2048` | 324.288 [315.254..326.322] | 271.190 [270.430..277.691] | **1.20x** | pivots `1903 -> 1098`; flips `1950`, pure `27`, LU `32 -> 20` |
| `DegenerateBoxedLP512` | 46.501 [43.842..49.871] | 44.228 [39.300..50.851] | **1.05x** | pivots `241 -> 192`; flips `453`, pure `134`, LU `6 -> 5` |
| `DegenerateBoxedLP1024` | 100.484 [99.164..101.458] | 96.449 [95.164..100.433] | **1.04x** | pivots `519 -> 379`; flips `788`, pure `153`, LU `11 -> 8` |
| `SparseLP1024` | 75.861 [74.764..81.081] | 75.862 [75.341..76.409] | **1.00x** | pivots `604 -> 600`; flips `419`, pure `16`, LU `12 -> 12` |
| `SparseLP2048` | 231.202 [224.213..239.131] | 226.221 [221.560..230.746] | **1.02x** | pivots `1204 -> 1201`; flips `840`, pure `32`, LU `21 -> 21` |
| `SparseMILP80` | 117.953 [117.834..118.284] | 118.159 [117.511..119.136] | **1.00x** | nodes `35 -> 35`; warm `39`; Zero-Half off |
| `SparseMILP160` | 259.298 [256.150..260.906] | 261.002 [258.214..261.812] | **0.99x** | nodes `35 -> 35`; warm `39`; Zero-Half off |
| `SparseMILP256` | 492.424 [491.804..492.822] | 494.908 [487.370..495.963] | **0.99x** | nodes `35 -> 35`; warm `39`; Zero-Half off |

The large boxed LP reduces pivots **42.3%** (`1903 -> 1098`) and LU
factorizations **37.5%** (`32 -> 20`). Tiny/control cases are near neutral;
`BoxedSparseLP256` and `SparseMILP160/256` show approximately 1% median
slowdowns in this run. They are not advertised as universal speedups.

### Opt-in combinatorial MILPs: v0.2.5 aggregated MIR vs v0.2.6 Zero-Half

On these **nine measured instances**, both live single-row MIR and two-row
aggregated MIR emit zero cuts. The old paired baseline enables aggregated MIR;
the new paired case instead enables Zero-Half (at most 16 cuts per round).

| Case | v0.2.5 ms [min..max] / nodes | v0.2.6 ms [min..max] / nodes / cuts | Speedup |
|---|---:|---:|---:|
| `OddCyclePackMILP4` | 39.475 [39.385..39.558] / 31 | 2.596 [2.543..2.620] / 1 / 4 | **15.21x** |
| `OddCyclePackMILP6` | 157.020 [156.854..157.532] / 113 | 3.831 [3.812..3.842] / 1 / 6 | **40.99x** |
| `OddCyclePackMILP8` | 684.012 [677.742..684.972] / 423 | 5.201 [5.177..5.247] / 1 / 8 | **131.52x** |
| `BlossomMatchMILP4` | 44.983 [44.801..45.142] / 31 | 2.921 [2.868..2.926] / 1 / 4 | **15.40x** |
| `BlossomMatchMILP5` | 93.178 [92.884..93.263] / 63 | 3.509 [3.458..3.550] / 1 / 5 | **26.55x** |
| `BlossomMatchMILP6` | 154.747 [154.697..154.905] / 91 | 4.329 [4.254..4.383] / 1 / 6 | **35.74x** |
| `Routing2MatchMILP3` | 31.952 [31.894..32.139] / 15 | 5.315 [5.267..5.387] / 1 / 16 | **6.01x** |
| `Routing2MatchMILP4` | 68.478 [68.342..68.868] / 31 | 8.850 [8.798..8.892] / 1 / 16 | **7.74x** |
| `Routing2MatchMILP5` | 142.912 [142.243..144.930] / 61 | 12.994 [12.822..13.061] / 1 / 16 | **11.00x** |

### In-tree `bench/v026.zig` control experiment

This separate live-v0.2.6 harness also runs five interleaved repeats. Do not
mix its timings with the cross-version table above:

- `BoxedSparseLP2048`: no-BFRT **307.818 ms**, BFRT + sparse heap **277.404 ms**
  (**1.11x**); BFRT + dense pricing **286.926 ms** (**1.03x** dense/sparse).
  The additional external verifier takes **230.769 ms**.
- `OddCyclePackMILP8`: live base **663.341 ms**, live Zero-Half **4.659 ms**
  (**142.37x**, `423 -> 1` nodes, 8 cuts).
- `BlossomMatchMILP6`: **150.832 -> 3.836 ms** (**39.32x**, `91 -> 1` nodes).
- `Routing2MatchMILP5`: **137.074 -> 12.174 ms** (**11.26x**, `61 -> 1` nodes).

Historical v1 qualification, exact-oracle counts, and control medians are
recorded in [`../bench/V026_VERIFICATION.md`](../bench/V026_VERIFICATION.md).
Historical v2 qualification and paired measurements are in
[`../bench/V026_V2_VERIFICATION.md`](../bench/V026_V2_VERIFICATION.md).
The independent v2 re-audit found four second-order clock defects; current corrected
v3 contract and oracle results are in
[`../bench/V026_V3_VERIFICATION.md`](../bench/V026_V3_VERIFICATION.md).

---

## Commands

```sh
ZIG=/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig
$ZIG build example-bfrt-zero-half -Doptimize=ReleaseSafe
$ZIG build bench-v026 -Doptimize=ReleaseFast
python3 bench/fraction_v026.py --zig "$ZIG"
```

## Honest Disclosures & Limitations

- The independently timed external verifier is about **77%–89%** of live LP solve
  time in the in-tree harness. It illustrates the certification cost; subtracting it
  from solve time is **not** an instrumented inner-engine benchmark, so no derived
  “inner speedup” is claimed here.
- GF(2) support reduction is a bounded heuristic, not complete Zero-Half separation.
  Checked overflow, unsupported domains, zero-coefficient cuts, and inexact binary64
  storage fail closed. GCD normalization explicitly handles zero RHS/zero entries.
- `max_time_ns` requires a clock. `deriveSubset` reports `error.TimeLimit` after expiry;
  a separator rolls back an expired batch. The MILP option budgets the cut stage,
  not the subsequent ordinary branch-and-bound solve; its observer remains frozen.
  Identical supplied option clocks use the tightest registered budget from their first
  observation, including clocks supplied for disabled options. Deadline enforcement
  is cooperative at observations, not hard real-time preemption of numerical kernels.
- `separate()` enters only pure-integer tight/near-tight rows (`slack < 1`, minimal row scale
  $\le$ `max_row_scale = 64`) into GF(2) elimination (continuous-variable cancellation across
  3+ rows is supported directly via `deriveSubset`).
- Enabling `exact_zero_half_cuts = true` on MILPs without odd-RHS parity structure incurs
  modest GF(2) root overhead without reducing nodes; it remains strictly opt-in (`false`).
