# Extremum v0.2.0 qualification report

## Scope and provenance

This release adds explicitly selected certified continuous barrier optimization
and opt-in zero-tolerance MILP primal LNS. It does **not** replace the simplex,
ADMM, or default MILP paths.

- Published baseline / unchanged Git HEAD:
  `a030f0e02dbe87c81e919cb2de33c72ced1db005` (v0.1.9).
- Compiler: `/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig`, **0.16.0**.
- Host: **Linux aarch64**; CPU-only, **0 GPU runs**, **0 commits/pushes**.
- `.dependencies = .{}`; no C/FFI/export constructs in Zig sources.
- Trusted `src/certificate.zig`: **unchanged, 329 lines**, SHA-256
  `e6a37190b574c90f1937bec2c232c621dd68ddba036995639c6d581a8064f27f`.
- API/proof contract: [docs/barrier_lns.md](../docs/barrier_lns.md).
- Final source snapshot:
  `/nav_env/Temp/extremum-v020-frozen-20261231`, with
  `SOURCE_MANIFEST.sha256` and no write bits. The manifest's hash is reported
  separately at handoff, not embedded into a file it hashes.

New files: `src/barrier.zig`, `src/barrier_test.zig`,
`src/exact_lns.zig`, `src/exact_lns_test.zig`,
`examples/barrier_lns.zig`, `docs/barrier_lns.md`,
`bench/v020.zig`, `bench/v020_oracle.zig`, and
`bench/fraction_v020.py`. Integration/version changes are in
`src/model.zig`, `src/exact_heuristic.zig`, `src/milp.zig`,
`src/root.zig`, `build.zig`, `build.zig.zon`, and `README.md`.

## Implemented mathematical boundary

### Barrier

Infeasible-start Mehrotra predictor/corrector steps and Nesterov–Todd scaling
support LPs, symmetric PSD diagonal/coupled QPs, Model Coulomb cones, and
arbitrary affine standard/rotated SOCs. Augmented KKT systems retain cone duals
rather than explicitly invert the NT blocks. The existing minimum-degree LDLᵀ
uses compressed factors **with dense symbolic/numeric workspaces**.

A returned `optimal` result has a self-contained `BarrierCertificate`.
Verification checks the original Hessian, source and affine-cone authentication,
finite witnesses/diagnostics, nonnegative multipliers, original-coordinate cone
membership, outward primal violations, rigorous dual lower bound, and outward
gap. Numerical regularization is never used as an original-Q convexity proof.

The bound compensates stationarity residuals over the original box. Supported
unbounded coordinates can use exact-PSD curvature splitting: the removed
diagonal is the **exact represented difference** between Q and Q_red, not a
rounded request. Rotated cone certificates are checked in original coordinates,
not by treating the rounded numerical transformation as exact.

Primal feasibility and gap are **absolute-tolerance qualified**. The lower bound
and dual-cone membership are rigorous; the primal point is not promised to be
exactly feasible. A small gap at a slightly infeasible point is not a standalone
exact upper bound on the true optimum. The optional `exact_rational_certified`
flag concerns checked-Rational **cone-dual membership only**.

### Exact LNS

Deterministic RINS, distance-induced neighborhoods, binary local branching, and
incumbent-guided diving offer candidates through the public
`exact_heuristic.certifyPrimalPoint` alias. All original rows, bounds, integrality,
and strict objective improvement are checked using exact product sums **and**
checked i128/i256 Rational arithmetic. No acceptance tolerance is added.

`milp.Options.exact_rins_dins = false` by default. When enabled, neighborhoods
are bounded and sub-MIPs are serial/nonrecursive; root and selected shallow nodes
can admit independently verified improvements. A supplied LNS clock wraps the
whole MILP solve in a stable source snapshot, covering observations made outside
the direct LNS call as well as its first/last timing observations.

Owned transfers, nullable certificate cleanup, n=65 allocation-failure paths,
nonfinite inputs, public-field/certificate tampering, and callback mutation are
covered by tests. This is a primal-point certificate, not a complete global
branch-and-cut proof log.

## Qualification

All final functional sources were qualified with distinct fresh **local and
global** caches in `/nav_env/Temp/extremum-v020-release2`.

| Gate | Result |
|---|---|
| `zig build test -Doptimize=Debug` | **221/221**, 3/3 build steps |
| `zig build test -Doptimize=ReleaseSafe` | **221/221**, 3/3 build steps |
| `zig build test -Doptimize=ReleaseFast` | **221/221**, 3/3 build steps |
| Public examples, ReleaseSafe | **9/9**, 27/27 build steps |
| Installed ReleaseSafe CLI | **0.2.0**, static aarch64 ELF |
| CLI linear MPS | optimal, objective -10, certificate verified |
| CLI knapsack LP/MILP | optimal, objective 9, 1 node, bound 9 |
| `zig fmt --check` | PASS |
| `git diff --check` | PASS |
| Full 40-character commit references in Markdown/Zig | all **8** unique SHAs resolve as commits |
| Kernel hash/line count and C/FFI/dependency checks | PASS |

The examples are `example-exact-gmi`, `example-rational-basis`,
`example-rational-dual`, `example-rational-presolve`, `example-exact-cover`,
`example-exact-mir`, `example-exact-primal`, `example-exact-conflict`, and
`example-barrier-lns`. The new example had also passed ReleaseFast.
`file` identifies the CLI as statically linked; `readelf` reports no dynamic
section and no interpreter segment.

Debug/ReleaseSafe testing uses the leak-checking testing allocator. Exhaustive
OOM injection covers the exercised full SOC/rotated-SOC certificates, fully free
n=65 QP, LNS sub-MIP/n=65 heap paths, and n=65 MILP-clock wrapper ownership.
This is exhaustive **for those fixtures**, not all possible solver inputs.

Raw gate logs: `test-Debug.log`, `test-ReleaseSafe.log`,
`test-ReleaseFast.log`, `examples.log`, and `cli-build.log` in the directory
above. The checked CLI is at `cli/bin/extremum`.

## Independent Python Fraction oracle

The standard-library-only `bench/fraction_v020.py` generates the models and
independently checks public binary64 bit patterns emitted by
`bench/v020_oracle.zig`. It does not accept Zig's verifier boolean as a
mathematical oracle. It enumerates integer assignments and residual continuous
vertices, exact small LP/QP active sets, original affine cone coordinates, dual
cone inequalities, exact Lagrangian minima, source-sign reporting, and diagnostic
bounds. Barrier and MILP lower-bound comparisons have **zero mathematical slack**.

The corpus has **384 models**: **192 LP/QP/SOC/rotated-SOC** and **192 mixed or
general-integer MILPs**, including min/max senses and noninteger continuous
points. Exact MILP enumeration visits **10,728 feasible points**, of which
**8,741** have fractional continuous coordinates.

### Counts per optimization mode

| Check | Debug = ReleaseSafe = ReleaseFast |
|---|---:|
| Total emitted records | **4,032** |
| Verified barrier certificates | **192** |
| Exact dual cone checks | **96** |
| Barrier claim counter | **1,800** |
| One-ULP barrier bound/gap/public-point tamper rejections | **576** |
| Standalone LNS searches | **960** |
| Certified strict improvements | **823** |
| Searches without a certified improvement | **137** |
| RINS / DINS / local-branching / guided-diving results | **296 / 152 / 214 / 161** |
| LNS certificates with noninteger continuous coordinates | **512** |
| MILP optimal results independently checked | **2,654** |
| Explicit MILP numerical failures | **34** |
| One-ULP invalid MILP primal-point rejections | **192** |
| Bit-exact 1T/4T pairs | **1,344 / 1,344** |
| Soundness violations | **0** |

The **34** `IntegralRelaxationNumericalFailure` records per mode are fail-closed
outcomes, **not solved cases**. No barrier case in this corpus failed to certify.
The 576 barrier attacks are: upward one-ULP bound alteration, downward one-ULP
gap alteration, and inconsistent public Solution.x alteration. They do not
assert that every one-ULP primal infeasibility violates the barrier tolerance.
MILP candidate admission, in contrast, is zero tolerance.

Default-off parity against the **same emitter** built on frozen v0.1.9:
**2,304 / 2,304** equal comparisons (192 MILPs × 4 old-feature profiles × 3 modes).
All optimization-mode records are bit-identical, including failures and recorded
decision counters. Elapsed wall-clock timings are not part of these records.

| Artifact / canonical-record digest | SHA-256 |
|---|---|
| Generated corpus source | `740eee45ecfd5bb8be96c659daab46a614ad76f0d0550f374e903f9e208264a3` |
| Debug / ReleaseSafe / ReleaseFast records | `67ece42c5f432303f1a6180a8af55920785ffbea8be376aeb603923bba3b3d7a` |
| Frozen-v0.1.9 baseline records | `fd68493bdae4327c0577b40270c1df509291afa39d77ef3716823b4fe417a8cb` |

These record hashes use the harness's sorted canonical JSON, not raw JSONL
file bytes. Full output is at
`/nav_env/Temp/extremum-v020-release2/oracle/REPORT.json`;
raw JSONL and compile/run logs are beside it. After fresh builds/runs in all
three modes and the baseline, the same records were also rechecked with the
stricter zero-slack MILP lower-bound assertion; all **2,654** finite returned
bounds per mode pass and hashes are unchanged. See `oracle-strict-recheck.log`.

This is a small constructed corpus, not Netlib/MIPLIB coverage or a general
formal proof of implementation correctness. Checked Rational overflow and lack
of exactly representable witnesses can still cause fail-closed outcomes.

## Paired ReleaseFast CPU benchmarks

Command: `zig build bench-v020 -Doptimize=ReleaseFast --summary all`.
Five interleaved old/new repetitions per fixture, median and observed range;
all benchmark status, objective-agreement, feasibility, and barrier verification
gates passed. Final run: **3/3 build steps**, 32 seconds benchmark execution.
Raw output: `/nav_env/Temp/extremum-v020-release2/bench.log`.

The host is shared; several ranges show scheduling noise. Reported values are
the final run, **not selected best timings**. Legacy ADMM uses numerical
tolerance 1e-7 and does not emit the new rigorous certificate; barrier's measured
time includes certificate construction and internal verification. Extra explicit
post-solve verification and destruction lie outside the timed region.

### Continuous optimization

| Fixture | Legacy median [min..max], ms | Barrier median [min..max], ms | Legacy → barrier iterations | Barrier gap upper bound |
|---|---:|---:|---:|---:|
| BoxLP48 | 1.719 [1.656..1.980] | 5.663 [4.460..9.806] | not recorded → 9 | 4.535e-9 |
| TinyQP2 | 0.023 [0.022..0.049] | 0.080 [0.080..0.099] | 13 → 1 | 1.665e-15 |
| SparseQP64 | 1.639 [1.635..1.765] | 3.685 [2.929..6.155] | 20 → 1 | 0 |
| StiffQP48 | 0.629 [0.616..2.030] | 2.947 [2.890..4.176] | 48 → 7 | 4.170e-9 |
| FrictionSOC12 | 0.211 [0.210..0.239] | 3.324 [3.217..4.218] | 40 → 6 | 8.802e-10 |

Normalized objectives, respectively: -299.5, -0.51398601, -15.37879,
-28.70720643, and -4.8. The LP legacy path is revised simplex; the QP/SOC
legacy path is ADMM. A printed legacy gap of zero in raw output is a placeholder,
**not a legacy certificate**. Fewer barrier iterations did **not** translate
into a runtime win on these fixtures.

### MILP LNS off/on

“H+RC” means the pre-existing exact primal heuristic at root plus exact
reduced-cost fixing. Nodes below count outer B&B nodes, not sub-MIP work.

| Fixture / profile | Off median [min..max], ms | On median [min..max], ms | Off → on nodes | LNS admissions / sub-MIPs |
|---|---:|---:|---:|---:|
| MixedKnapsack24 | 33.725 [33.686..34.142] | 49.935 [49.917..50.034] | 29 → 29 | 0 / 3 |
| MixedKnapsack24, H+RC | 19.814 [19.666..20.930] | 36.550 [36.489..36.633] | 25 → 25 | 0 / 3 |
| LotSize16 | 1065.010 [820.748..1312.764] | 1791.463 [1322.686..1833.422] | 351 → 351 | 1 / 3 |
| LotSize16, H+RC | 774.423 [772.997..1047.914] | 1316.684 [1313.956..1432.500] | 351 → 351 | 0 / 3 |
| GAP3x10 | 420.751 [420.556..423.172] | 526.852 [525.960..526.931] | 285 → 285 | 0 / 3 |
| GAP3x10, H+RC | 202.314 [201.785..203.066] | 348.482 [347.392..348.806] | 168 → 168 | 0 / 5 |

Objectives remain -114.25, 1517, and 200. **All six measured LNS pairs are
slower, with unchanged node counts**, despite one certified LotSize16 admission.
The release provides a checked neighborhood mechanism, not demonstrated MILP
speed superiority. Keep it opt-in and benchmark application-specific workloads.

## Reproduction and remaining limits

```sh
ZIG=/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig
for mode in Debug ReleaseSafe ReleaseFast; do
  $ZIG build test -Doptimize=$mode --summary all \
    --cache-dir /tmp/extremum-v020-$mode-local \
    --global-cache-dir /tmp/extremum-v020-$mode-global
done
$ZIG build example-barrier-lns -Doptimize=ReleaseSafe
$ZIG build bench-v020 -Doptimize=ReleaseFast
python3 bench/fraction_v020.py --zig "$ZIG" \
  --work /nav_env/Temp/extremum-v020-independent-rerun
```

Use nonexistent cache/output directories for a fresh qualification. `--reuse`
is for rechecking already emitted records, not a substitute for fresh builds.

Limitations remain: dense factor workspaces and 1x1 pivots, no homogeneous
self-dual infeasibility/unboundedness embedding, no general nonlinear or
MIQP/MISOCP integration, no complete global MILP proof log, and no industrial
solver comparison. Not every degenerate free-variable model can certify;
wall-clock budgets can overshoot within a factorization/sub-MIP. Primal proof
verification never relaxes acceptance to compensate for those limits.

The available frozen-v0.1.9 baseline was checked read-only with its complete
manifest unchanged:
`856358bbb44b3d3f49e8a509652429d3b3d30df99a6a4d7d1cc2a61789eec5f4`.
Older v0.1.7/v0.1.8/v0.1.9-v1 snapshot directories are not visible on this host;
no writes or deletions were issued to those paths. The workspace scratch
`.zig-cache` and Python `__pycache__` are removed at sealing. Generated caches,
executables, and raw oracle data are excluded from the source snapshot.
