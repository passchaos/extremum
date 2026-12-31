# Extremum v0.2.1 qualification report

## Scope and provenance

This release closes the two primary architectural gaps disclosed in v0.2.0
(`docs/barrier_lns.md` and `bench/V020_VERIFICATION.md`):

1. **Sparse fill-reducing ordering + sparse regularized $LDL^T$ KKT solver**
   (`src/sparse_ldl.zig`, wired into `src/barrier.zig` via
   `Options.kkt_solver: enum { auto, dense, sparse_ldl } = .auto`), eliminating
   dense $O((n+m)^3)$ augmented KKT workspaces with single-shot AMD + `etree`
   symbolic analysis reused across all IPM/HSD iterations.
2. **Certified Homogeneous Self-Dual (HSD) infeasibility & unboundedness detection**
   (`src/barrier.zig`, `Options.hsd: enum { auto, always, off } = .auto`), emitting
   independently verifiable `InfeasibilityCertificate` (zero-tolerance Farkas ray) and
   `UnboundednessCertificate` (zero-tolerance recession ray + Phase-I primal witness)
   while rejecting 1-ULP forgeries and never misclassifying primal+dual infeasible
   models as unbounded.
3. **Minor doc polish**: clarified `docs/barrier_lns.md:372`
   (`n=65 heap search/construction path; PrimalProof.verify is allocation-free for all n`),
   bumped version to `0.2.1`, added `docs/sparse_ldl_hsd.md`,
   `examples/sparse_barrier_hsd.zig`, `bench/v021.zig`, `bench/v021_oracle.zig`,
   and `bench/fraction_v021.py`.

- Published baseline / unchanged Git HEAD:
  `67441412c28ea1b83a2d2d9d16763e0ce55858d1` (v0.2.0).
- Preserved frozen baseline: `/nav_env/Temp/extremum-v020-v2-frozen-20261231` (untouched).
- Compiler: `/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig`, **0.16.0**.
- Host: **Linux aarch64**; CPU-only, **0 GPU runs**, **0 commits/pushes**.
- `.dependencies = .{}`; zero `@cImport` / `@cInclude` / `extern fn` / `export fn` /
  C-linking constructs in Zig sources.
- Trusted `src/certificate.zig`: **strictly untouched, 329 lines**, SHA-256
  `e6a37190b574c90f1937bec2c232c621dd68ddba036995639c6d581a8064f27f`.
- API/proof contract: [docs/sparse_ldl_hsd.md](../docs/sparse_ldl_hsd.md).
- Final read-only source snapshot: `/nav_env/Temp/extremum-v021-frozen-v2`
  (`SOURCE_MANIFEST.sha256`, `chmod -R a-w`; prior `/nav_env/Temp/extremum-v021-frozen-v1`
  preserved untouched). v2 closes all 3 independent-audit findings: `defer` ownership
  cleanup on optional returns in `src/barrier.zig` (`tryBuildRecessionDirection` and
  `tryBuildCertificate`), subnormal pivot `1.0 / d_k` non-finite overflow guard in
  `src/sparse_ldl.zig`, and `docs/sparse_ldl_hsd.md` contract alignment.

New files: `src/sparse_ldl.zig`, `src/sparse_ldl_test.zig`,
`examples/sparse_barrier_hsd.zig`, `docs/sparse_ldl_hsd.md`, `bench/v021.zig`,
`bench/v021_oracle.zig`, `bench/fraction_v021.py`, `bench/V021_VERIFICATION.md`.
Updated files: `src/barrier.zig`, `src/barrier_test.zig`, `src/root.zig`,
`docs/barrier_lns.md`, `build.zig`, `build.zig.zon`, `README.md`.

## Qualification gates

All final formatted sources were qualified with distinct fresh **local and global**
caches per gate (and workspace `.zig-cache` plus scratch caches cleaned afterward):

| Gate | Result |
|---|---|
| `zig build test -Doptimize=Debug --summary all` | **238/238**, 3/3 build steps |
| `zig build test -Doptimize=ReleaseSafe --summary all` | **238/238**, 3/3 build steps |
| `zig build test -Doptimize=ReleaseFast --summary all` | **238/238**, 3/3 build steps |
| Public examples, ReleaseSafe | **10/10**, 30/30 build steps |
| Installed ReleaseSafe CLI | **0.2.1**, static aarch64 ELF (`no dynamic section`, `NO_INTERP_NO_DYNAMIC`) |
| CLI `examples/linear.mps` | `optimal`, `objective=-10`, `iterations=2`, `certificate=verified` |
| CLI `examples/knapsack.lp` | `optimal`, `objective=9`, `nodes=1`, `bound=9` |
| `zig fmt --check .` | PASS |
| `git diff --check` | PASS |
| `src/certificate.zig` line count & SHA-256 | **329 lines**, `e6a37190b574c90f1937bec2c232c621dd68ddba036995639c6d581a8064f27f` |
| Zero C/FFI/export & `.dependencies = .{}` | PASS |

The 10 examples are `example-exact-gmi`, `example-rational-basis`,
`example-rational-dual`, `example-rational-presolve`, `example-exact-cover`,
`example-exact-mir`, `example-exact-primal`, `example-exact-conflict`,
`example-barrier-lns`, and `example-sparse-barrier-hsd`.

Exhaustive `std.testing.checkAllAllocationFailures` OOM injection covers:
- `sparse_ldl.zig`: AMD ordering, symbolic `etree`/pattern analysis, numeric init,
  factorization, and iterative refinement on 2D grid and arrowhead SQD matrices;
- `barrier.zig`: `.sparse_ldl` feasible SOC+RSOC, `.sparse_ldl` + HSD infeasible SOCP,
  and `.sparse_ldl` + HSD unbounded degenerate PSD QP (including Phase-I feasibility
  witness), in addition to all retained v0.2.0 OOM tests;
- Transient `ClockGuard` tick-1 mutate / tick-2 restore tests across `.sparse_ldl`
  optimal, infeasible, and unbounded HSD paths (`error.SourceMutated`).

## Independent Python `Fraction` oracle (`bench/fraction_v021.py`)

Standard-library-only `bench/fraction_v021.py` builds **256** models across 8 families
(feasible LP, feasible coupled/free/PSD QP, feasible 3D Coulomb/SOC/RSOC, primal-infeasible
LP/QP, primal-infeasible Coulomb/SOC/RSOC, primal-unbounded LP/degenerate PSD QP,
primal-unbounded Coulomb/SOC/RSOC, plus 16 primal+dual infeasible and 16 degenerate
unbounded-domain optimal adversarial edge cases). `bench/v021_oracle.zig` contains zero
mathematical oracle logic and emits only public binary64 bitstrings for both
`(.sparse_ldl, .auto)` and `(.dense, .always)` runs.

Python independently replays every claim in exact `fractions.Fraction` arithmetic with
**zero mathematical slack** on dual bounds, dual-cone membership, Farkas separators,
exact `Q d == 0`, exact linear/conic recession, and strict improving slope `c^T d < 0`:

| Check | Debug = ReleaseSafe = ReleaseFast |
|---|---:|
| Corpus models | **256** |
| Total emitted solve records (`sparse_ldl/.auto` + `dense/.always`) | **512** |
| Certified optimal records (zero-slack exact opt bound checks) | **224 / 224** |
| Certified primal-infeasible records (zero-slack exact Farkas proofs) | **160 / 160** |
| Certified primal-unbounded records (zero-slack exact `Q d = 0` + recession + witness) | **128 / 128** |
| Exact `Fraction` dual-cone checks (optimal + Farkas) | **128** |
| Exact `Fraction` conic recession checks (`A_c d in K_c`) | **64** |
| Dense vs `sparse_ldl` optimal objective agreements | **112 / 112** |
| 1-ULP forgery attempts rejected (optimal / infeasible / unbounded) | **768 / 768 (100%)** |
| False infeasibility / false unboundedness / soundness violations | **0** |

| Artifact / canonical-record digest | SHA-256 |
|---|---|
| Generated corpus source (`oracle_cases_v021.zig`) | `f8b55baab4b9ebbae4f0fd1fd6b46d99dc67447514a150834855c9e2d7fa349a` |
| Debug canonical records | `5797d07887c5c9ab7471485510c2b8bcb2451fac7618f5ccc29d30c4425c5003` |
| ReleaseSafe canonical records | `5797d07887c5c9ab7471485510c2b8bcb2451fac7618f5ccc29d30c4425c5003` |
| ReleaseFast canonical records | `5797d07887c5c9ab7471485510c2b8bcb2451fac7618f5ccc29d30c4425c5003` |

All three optimization modes produce **bit-exact identical** canonical record digests.

## Paired ReleaseFast CPU benchmarks (`bench/v021.zig`)

Command: `zig build bench-v021 -Doptimize=ReleaseFast --summary all` (fresh distinct
caches, 5 interleaved dense/sparse repetitions per fixture, full certificate verification
enabled, honest final uncontended run — no cherry-picking):

| Fixture | Dimensions (`n`, `rows`, `cones`) | Iterations | `dense` p50 `[min..max]`, ms | `sparse_ldl` p50 `[min..max]`, ms | Speedup (`dense / sparse_ldl`) | Symbolic / KKT facts |
|---|---|---:|---:|---:|---:|---:|
| `SparseQP64` | 64, 16, 0 | 1 | 1.859 `[1.831..2.024]` | 1.432 `[1.419..1.440]` | **1.30x** | 1 / 1 |
| `SparseQP256` | 256, 64, 0 | 1 | 9.145 `[9.112..9.429]` | 5.738 `[5.714..5.795]` | **1.59x** | 1 / 1 |
| `SparseBoxQP256` | 256, 64, 0 | 6 | 28.761 `[28.565..30.060]` | 8.211 `[8.178..8.246]` | **3.50x** | 1 / 6 |
| `SparseLP512` | 512, 319, 0 | 9 | 119.413 `[118.832..120.282]` | 17.297 `[17.222..17.398]` | **6.90x** | 1 / 9 |
| `FrictionSOC12` | 36, 0, 12 | 6 | 2.635 `[2.633..2.718]` | 0.979 `[0.979..1.001]` | **2.69x** | 1 / 6 |
| `FrictionSOC64` | 192, 0, 64 | 6 | 30.055 `[29.838..30.307]` | 5.337 `[5.316..5.396]` | **5.63x** | 1 / 6 |

Honest performance notes:
- `SparseQP64` and `SparseQP256` (unbounded equality-only tridiagonal QPs matching v0.2.0's
  fixture) converge in **1** KKT step, so the dominant runtime cost is exact 4352-bit
  `certificate.Sum` dual-bound certification (`~1.4 ms` / `~5.7 ms`) rather than KKT
  factorization. Compared to v0.2.0's published `SparseQP64` (`3.685 ms`) and
  `FrictionSOC12` (`3.324 ms`), v0.2.1 reduces wall time by **2.57x** and **3.40x**
  respectively thanks to both sparse $LDL^T$ and cached `sumToInterval` evaluation.
- On multi-iteration sparse models (`SparseBoxQP256`, `SparseLP512`, `FrictionSOC12`,
  `FrictionSOC64`), reusing a single AMD + `etree` symbolic analysis across all numeric
  $LDL^T$ factorizations delivers **2.69x–6.90x** end-to-end speedups including full
  exact certificate verification.

### Certified HSD timings (`sparse_ldl`, `hsd = .always`, ReleaseFast, 5 repeats)

| Fixture | Dimensions | Status | Iterations | p50 `[min..max]`, ms | Certified witness |
|---|---|---|---:|---:|---|
| `InfeasibleFrictionSOC32` | `n=96, cones=32` | `infeasible` | 5 | **1.151** `[1.149..1.199]` | `certified_separator = -3.4656e-3` |
| `UnboundedSparseQP64` | `n=64, rows=31` | `unbounded` | 2 | **11.640** `[11.620..11.785]` | `certified_slope = -2.0` + feasible `witness_x` |
