# Extremum v0.2.6 Historical Qualification and Soundness Audit — frozen v1

> **Superseded for clock/deadline readiness.** The independent non-author audit
> subsequently passed the mathematical/certificate/OOM checks but found four
> clock architecture blockers in v1. Its 252-case Fraction hull oracle checked
> 4,625 vertices with zero violations. The v1 snapshot remains unchanged and
> read-only; the corrected v2 sources and fresh qualification are documented in
> [`V026_V2_VERIFICATION.md`](V026_V2_VERIFICATION.md). The measurements below
> are historical v1 evidence, not a claim that v1 satisfied the later clock audit.

## Provenance and hard invariants

- Base `HEAD`: `ec080f5da9f6586a4d7700f7c5cdfca765f68ee6` (v0.2.5). The supplied 15-path in-progress candidate was preserved and completed; **no commit or push**.
- Compiler: `/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig` (**0.16.0**, Linux aarch64, CPU-only).
- Pure Zig solver, `.dependencies = .{}`, zero external dependencies, zero solver C ABI exports/FFI/libc linkage.
- **`src/certificate.zig` is untouched**, 329 lines, `git diff src/certificate.zig` empty; SHA-256 `e6a37190b574c90f1937bec2c232c621dd68ddba036995639c6d581a8064f27f`.
- Read-only paired baseline: `/nav_env/Temp/extremum-v025-frozen-v2` (all 132 manifest entries authenticated; 0 writable paths).
- Release snapshot: `/nav_env/Temp/extremum-v026-frozen-v1`, with `SOURCE_MANIFEST.sha256`, no `.git`, no caches/binaries, and `chmod -R a-w`.
- Full execution evidence: `/nav_env/Temp/extremum-v026-validation-v1/` (final logs use `sealed` or `seal` names).

## Audit and corrections

### BFRT, basis updates and final certificates

- Audited the Harris two-pass limit, zero-sort fast path, Floyd breakpoint heap, tentative-flip tail compaction, and `ratio_strict <= theta_enter` admission. Candidate/pricing buffers are allocated at engine initialization, not per ratio test.
- Audited aggregate sparse flip FTRAN, basis-free numerically zero-cost flips, delayed `syncBasicZ`, entering/leaving status updates, FT/eta updates, dirty-row DSE updates, and fresh-refactor singularity retries. The indexed heap is embedded in private `DualEngine` fields (`infeas_heap`, `infeas_pos`, scores and dirty marks), not an exported `InfeasHeap` type.
- Optimal certificates and warm-basis rank admission still factorize fresh (`updateCount() == 0`) and pass unchanged Banach/Neumann `certifyBasisInverse`: exact 4352-bit residuals, `rho <= 0.5`, outward dual/reduced-cost enclosures. Infeasible/unbounded terminations require independent zero-tolerance Farkas/recession certificates; direct contradictions and zero-row LPs do not need an inverse witness.
- Numerical pure flips use `d_mag <= dual_tolerance`; final independent certification is not weakened. Dense/sparse parity, no-BFRT controls, singular witnesses, adversarial high-scale residuals, and FT/eta allocation failures are covered by the full suite.

### Exact Zero-Half arithmetic and batch soundness

- Checked minimal positive row-denominator LCM, oriented aggregation, exact integer/binary bound rounding and parity adjustments, continuous cancellation, even coefficient division, negative odd-RHS floor, and primitive normalization.
- All `i128` aggregation/bound operations are checked; rational cross-comparisons use safe `i256`. GCD is never called with two zero arguments. Zero-RHS/nonzero-coefficient cuts normalize safely; all-zero coefficients fail closed with `error.ZeroCut`. Forged nonpositive/huge GCDs are rejected before any division.
- Every compiled proof independently replays against the original unrelaxed source. The final batch callback runs after capacity reservation, followed by original/target/LP source and current LP point/status authentication. LP slice rebinding is checked, not merely the captured old allocation.
- Single-defer ownership transfers ensure zero appended rows on OOM or mutation (OOM propagates as an error); the staged tail is freed and committing cannot allocate.

### ClockGuard discipline

- Found that sticky mutation flags alone still permitted additional caller callbacks after latching, including a final error-timing observation; a separator deadline could similarly be followed by its final timestamp.
- Added internal `src/clock_guard.zig::ObserverLatch` for local BFRT, Zero-Half and outer MILP Zero-Half/LNS callback freezing. The independent audit subsequently found that v1 did not inherit nested stop/deadline state or deduplicate sibling clocks. Cached observer elapsed arithmetic saturated, but the other required elapsed helpers still returned zero on positive signed overflow; v2 corrects these gaps.
- Local direct-derivation deadlines and batch rollback were added in v1. The later independent audit found inherited-deadline bypasses and an exact-presolve nested-solve/cold-fallback bypass; the complete corrections are in v2. MILP cut-stage budgets do not terminate the subsequent ordinary branch-and-bound solve.
- Updated the pre-existing outer LNS regression which expected a forbidden second restoring callback; it now verifies exactly one mutation tick and restores explicitly in the caller. Direct legacy LNS mutation-rejection coverage remains in place.
- Exhaustive callback tick sweeps cover derivation success/error, original/target/LP-source/LP-point mutation, LP status and slice rebinding, whole MILP scheduling, warm starts, zero/positive deadlines and cleanup.

## Fresh-cache three-mode qualification

Each final mode used its own new local **and** global cache (`test-sealed-local-*`, `test-sealed-global-*`). Timings reflect a shared host and concurrent qualification, not benchmark timings.

| Mode | Tests | Build steps | Exit | Total wall seconds |
|---|---:|---:|---:|---:|
| Debug | **322/322** | 3/3 | 0 | 661.603 |
| ReleaseSafe | **322/322** | 3/3 | 0 | 223.398 |
| ReleaseFast | **322/322** | 3/3 | 0 | 234.672 |

- Unit, integration, adversarial and exhaustive `std.testing.checkAllAllocationFailures` tests all pass, with zero reported leaks.
- Large-heap OOM regressions include `n = 65` two-word GF(2) derivation/verification/batch separation and `n = m = 66` BFRT candidate/dirty-row/canonical-certificate paths with **both FT and eta updates**. Prior n65 LNS/presolve/certificate tests also run.
- Public ReleaseSafe examples: **15/15**, **45/45 build steps** (`examples-ReleaseSafe-sealed.log`).
- Public ReleaseFast BFRT/Zero-Half consumer: boxed LP objective `-1353.829080`, 278 pivots, 479 flips, 1 pure flip; C5 proof RHS 2; blossom MILP objective `-8.25`, **1 node / 5 cuts**, zero-tolerance feasible.
- Static ReleaseSafe CLI: aarch64 ELF, no interpreter/dynamic dependency; SHA-256 `2132454fdb26a79180c7a405eb73f267d16582653fc3508513fa4bb5efa53a3c`.
- CLI smoke: `linear.mps` optimal `-10`, 2 iterations, certificate verified; `knapsack.lp` optimal `9`, 1 node, bound `9`.
- `zig fmt --check .`, `git diff --check`, trusted-kernel integrity and zero-dependency/C-export scans: **PASS**.

## Exact Python Fraction oracles

All counters below are **per optimization mode**, not inflated totals across repeated modes. Debug, ReleaseSafe and ReleaseFast have identical record digests. Every original integer assignment is enumerated for the Zero-Half cut cases; testing the entire feasible finite set also validates every integer-hull vertex. Continuous coefficients cancel exactly, so the mixed cases cover every feasible continuous completion.

| Suite | Cases | Gross forgeries rejected | 1-ULP forgeries rejected | Violations / cold fallbacks | Record SHA-256 |
|---|---:|---:|---:|---:|---|
| v0.2.6 | 162 | 702/702 | **109,572/109,572** | 0 / 0 | `9b78b97622476159f718f4765a5f4baf78fd2b47d3d2a2fcd9c53abc43fb6c10` |
| v0.2.5 regression | 162 | 1,152/1,152 | — | 0 / 0 | `5e7f30071fda3d44d655130877f0bdb3c289ae6dae36e940e92e2b7ee1b91801` |
| v0.2.4 regression | 198 | 886/886 | — | 0 / 0 | `bb6200cffbcf71f6f2fe6461cdc96089e8a78fb5587e6a2efb570566a19ee059` |

- New suite: **48 full proof replays**, **92 checked cuts**, **1,538 feasible integer assignments**, **3,060 cut-point checks**, **0 invalid cuts**.
- New suite checks 192 emitted LP/warm records (optimal, infeasible and unbounded) plus 72 MILP variant solves: **0 false terminations / invalid optimality bounds** on this corpus.
- 1-ULP trials perturb exact source data, stored cut coefficients/RHS and presentation objectives in **both directions**. Numerical LP witnesses retain their advertised requested tolerance; arbitrary alternative primal/dual vectors within tolerance are not mislabeled as forgeries.
- BFRT diagnostics in the new oracle: 1,544 flips, 174 pure flips, 1,292 sparse-pricing picks; exact 1T/2T MILP parity.
- New corpus SHA-256: `0f8fda18755ea5ac5cabc9cfebc31ac8f6e06bb1a128b74f34f1eeecdeae5ca7`. Raw JSONL and `summary.json` are retained in `oracle-sealed-v026/`.
- Combined regression corpus: **522 cases**, **2,740/2,740** gross forgeries rejected per mode, plus the new suite's 109,572 exact 1-ULP trials.

## Paired ReleaseFast cross-version measurements

Identical `bench/v026_pair.zig` compiled against manifest-authenticated frozen v0.2.5 and live v0.2.6. Five strictly alternating repeats **per case**, every solve verified, all 20 objective bitstrings identical across all ten samples. Values are p50 **ms [min..max]**. The shared aarch64 host had uncontrolled load/frequency; small overlapping differences are not claimed as universal improvements. No benchmark ran concurrently with this worker's compilation/test jobs.

| Case | Frozen v0.2.5 | Live v0.2.6 | Speedup | Counters |
|---|---:|---:|---:|---|
| `BoxedSparseLP256` | 23.225 [22.918..23.917] | 23.359 [22.474..29.638] | **0.99x** | pivots 165 -> 154; flips 229; pure 0; LU 5 -> 5 |
| `BoxedSparseLP512` | 53.682 [53.099..65.817] | 53.101 [52.757..53.508] | **1.01x** | pivots 296 -> 278; flips 479; pure 1; LU 7 -> 7 |
| `BoxedSparseLP1024` | 113.452 [111.495..114.242] | 107.079 [106.152..111.030] | **1.06x** | pivots 737 -> 585; flips 1017; pure 11; LU 14 -> 12 |
| `BoxedSparseLP2048` | 324.288 [315.254..326.322] | 271.190 [270.430..277.691] | **1.20x** | pivots 1903 -> 1098; flips 1950; pure 27; LU 32 -> 20 |
| `DegenerateBoxedLP512` | 46.501 [43.842..49.871] | 44.228 [39.300..50.851] | **1.05x** | pivots 241 -> 192; flips 453; pure 134; LU 6 -> 5 |
| `DegenerateBoxedLP1024` | 100.484 [99.164..101.458] | 96.449 [95.164..100.433] | **1.04x** | pivots 519 -> 379; flips 788; pure 153; LU 11 -> 8 |
| `SparseLP1024` | 75.861 [74.764..81.081] | 75.862 [75.341..76.409] | **1.00x** | pivots 604 -> 600; flips 419; pure 16; LU 12 -> 12 |
| `SparseLP2048` | 231.202 [224.213..239.131] | 226.221 [221.560..230.746] | **1.02x** | pivots 1204 -> 1201; flips 840; pure 32; LU 21 -> 21 |
| `SparseMILP80` | 117.953 [117.834..118.284] | 118.159 [117.511..119.136] | **1.00x** | nodes 35 -> 35; aggr 0; Zero-Half 0; warm 39 |
| `SparseMILP160` | 259.298 [256.150..260.906] | 261.002 [258.214..261.812] | **0.99x** | nodes 35 -> 35; aggr 0; Zero-Half 0; warm 39 |
| `SparseMILP256` | 492.424 [491.804..492.822] | 494.908 [487.370..495.963] | **0.99x** | nodes 35 -> 35; aggr 0; Zero-Half 0; warm 39 |
| `OddCyclePackMILP4` | 39.475 [39.385..39.558] | 2.596 [2.543..2.620] | **15.21x** | nodes 31 -> 1; aggr 0; Zero-Half 4; warm 1 |
| `OddCyclePackMILP6` | 157.020 [156.854..157.532] | 3.831 [3.812..3.842] | **40.99x** | nodes 113 -> 1; aggr 0; Zero-Half 6; warm 1 |
| `OddCyclePackMILP8` | 684.012 [677.742..684.972] | 5.201 [5.177..5.247] | **131.52x** | nodes 423 -> 1; aggr 0; Zero-Half 8; warm 1 |
| `BlossomMatchMILP4` | 44.983 [44.801..45.142] | 2.921 [2.868..2.926] | **15.40x** | nodes 31 -> 1; aggr 0; Zero-Half 4; warm 1 |
| `BlossomMatchMILP5` | 93.178 [92.884..93.263] | 3.509 [3.458..3.550] | **26.55x** | nodes 63 -> 1; aggr 0; Zero-Half 5; warm 1 |
| `BlossomMatchMILP6` | 154.747 [154.697..154.905] | 4.329 [4.254..4.383] | **35.74x** | nodes 91 -> 1; aggr 0; Zero-Half 6; warm 1 |
| `Routing2MatchMILP3` | 31.952 [31.894..32.139] | 5.315 [5.267..5.387] | **6.01x** | nodes 15 -> 1; aggr 0; Zero-Half 16; warm 1 |
| `Routing2MatchMILP4` | 68.478 [68.342..68.868] | 8.850 [8.798..8.892] | **7.74x** | nodes 31 -> 1; aggr 0; Zero-Half 16; warm 1 |
| `Routing2MatchMILP5` | 142.912 [142.243..144.930] | 12.994 [12.822..13.061] | **11.00x** | nodes 61 -> 1; aggr 0; Zero-Half 16; warm 1 |

- Boxed LP2048: **42.3% fewer pivots**, **37.5% fewer LU factorizations**. Tiny/control cases include approximately 1% slowdowns and are disclosed above.
- All nine combinatorial cases solve at the root with Zero-Half; the old paired aggregated-MIR baseline emits 0 cuts. Live single-row and aggregated-MIR controls also emit 0 cuts on these measured instances.
- Raw samples and summaries: `paired-ReleaseFast-seal.jsonl`, `paired-ReleaseFast-seal-summary.json`; reproducer `run_pairs_seal.py` in the validation artifact directory.

## In-tree ReleaseFast control measurements

These are separate five-repeat live `bench/v026.zig` measurements; do not mix them with the paired cross-version medians. Extra LP verification is measured independently, not subtracted to manufacture an “inner-engine speedup”.

| LP | BFRT + sparse heap ms | No-BFRT ms | BFRT + dense ms | External verify ms |
|---|---:|---:|---:|---:|
| `BoxedSparseLP256` | 22.134 | 23.807 | 22.105 | 17.015 |
| `BoxedSparseLP512` | 52.157 | 56.511 | 52.377 | 41.595 |
| `BoxedSparseLP1024` | 104.783 | 119.197 | 107.085 | 82.514 |
| `BoxedSparseLP2048` | 277.404 | 307.818 | 286.926 | 230.769 |
| `DegenerateBoxedLP512` | 38.768 | 38.955 | 39.902 | 33.014 |
| `DegenerateBoxedLP1024` | 94.358 | 94.908 | 98.446 | 83.794 |

| MILP | Base ms / nodes | MIR ms / cuts | Aggregated MIR ms / cuts | Zero-Half ms / nodes / cuts |
|---|---:|---:|---:|---:|
| `OddCyclePackMILP4` | 36.967 / 31 | 37.584 / 0 | 37.873 / 0 | 2.086 / 1 / 4 |
| `OddCyclePackMILP6` | 152.380 / 113 | 153.678 / 0 | 153.807 / 0 | 3.360 / 1 / 6 |
| `OddCyclePackMILP8` | 663.341 / 423 | 665.300 / 0 | 665.707 / 0 | 4.659 / 1 / 8 |
| `BlossomMatchMILP4` | 42.633 / 31 | 43.408 / 0 | 43.710 / 0 | 2.362 / 1 / 4 |
| `BlossomMatchMILP5` | 89.460 / 63 | 90.622 / 0 | 91.044 / 0 | 3.085 / 1 / 5 |
| `BlossomMatchMILP6` | 150.832 / 91 | 152.242 / 0 | 153.132 / 0 | 3.836 / 1 / 6 |
| `Routing2MatchMILP3` | 30.113 / 15 | 30.762 / 0 | 30.990 / 0 | 4.897 / 1 / 16 |
| `Routing2MatchMILP4` | 66.080 / 31 | 67.266 / 0 | 67.570 / 0 | 8.368 / 1 / 16 |
| `Routing2MatchMILP5` | 137.074 / 61 | 138.836 / 0 | 140.055 / 0 | 12.174 / 1 / 16 |

## Reproduction

```sh
ZIG=/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig
for MODE in Debug ReleaseSafe ReleaseFast; do
  "$ZIG" build test -Doptimize="$MODE" --summary all \
    --cache-dir "/tmp/extremum-v026-$MODE-local" \
    --global-cache-dir "/tmp/extremum-v026-$MODE-global"
done
python3 bench/fraction_v026.py --zig "$ZIG" --tmp-dir /tmp/extremum-v026-fraction-new
"$ZIG" build example-bfrt-zero-half -Doptimize=ReleaseSafe
"$ZIG" build bench-v026 -Doptimize=ReleaseFast
# Compile identical paired root against each version; alternate binaries per case:
"$ZIG" build-exe -OReleaseFast --dep extremum -Mroot=bench/v026_pair.zig \
  -OReleaseFast -Mextremum=/nav_env/Temp/extremum-v025-frozen-v2/src/root.zig \
  -femit-bin=/tmp/extremum-v026-pair-old
"$ZIG" build-exe -OReleaseFast --dep extremum -Mroot=bench/v026_pair.zig \
  -OReleaseFast -Mextremum=src/root.zig -femit-bin=/tmp/extremum-v026-pair-new
/tmp/extremum-v026-pair-old BoxedSparseLP2048
/tmp/extremum-v026-pair-new BoxedSparseLP2048
```

Use new empty cache directories for qualification; the sample commands do not automatically delete existing caches.

## Scope and limitations

- **v1 did not close the later independent clock audit:** four nested-deadline, elapsed-overflow, presolve-fallback, and sibling-clock blockers remained, despite the recorded 322/322 full tests. These are corrected and requalified in v2. The earlier outer-LNS restoring-tick expectation was also corrected in v1; interrupted v1 runs were not counted as qualification evidence.
- Exact cut verification is sound independently of separation completeness. GF(2) support reduction and row/scale/coefficient budgets are bounded heuristics; unsupported/overflow/inexact candidates fail closed.
- LP optimum verification remains numerical at the requested tolerance (with the solver's documented optimal-certificate tolerance scaling); Farkas/ray witnesses and exact cut validity are checked over exact arithmetic. No universal zero-tolerance optimal LP guarantee or universal speedup is claimed.
- Callback mutation guarantees concern value-level borrowed inputs, not callers freeing their storage or creating data races. No C ABI/dependency or trusted-kernel change was introduced.
- Documentation corrects 92 “proof replays” to **48 proof replays / 92 validated cuts**, and 3,060 “unique points” to **3,060 cut-point checks / 1,538 feasible assignments**. Historical v0.2.5 sections retain their earlier recorded measurements; this report's v0.2.6 numbers are historical v1 measurements. Current v2 qualification and paired numbers are reported separately.

## Relevant source artifacts

- New: `src/exact_zero_half.zig`, `src/exact_zero_half_test.zig`, `src/clock_guard.zig`, `bench/v026.zig`, `bench/v026_oracle.zig`, `bench/v026_pair.zig`, `bench/fraction_v026.py`, `examples/bfrt_zero_half.zig`, `docs/bfrt_and_zero_half_cuts.md`, this report.
- Updated: `src/dual_simplex.zig`, `src/dual_simplex_test.zig`, `src/milp.zig`, `src/root.zig`, `src/exact_lns_test.zig`, `build.zig`, `build.zig.zon`, `README.md`, and two pre-existing aggregated-MIR documentation defaults.
- The release manifest is generated only after all final source/documentation edits, then checked against live bytes and the read-only snapshot.
