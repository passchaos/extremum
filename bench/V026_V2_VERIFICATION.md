# Extremum v0.2.6 v2 — Clock/Deadline Corrections and Fresh Qualification

## Scope and provenance

- Base `HEAD`: `ec080f5da9f6586a4d7700f7c5cdfca765f68ee6`. Only `extremum/` was changed; no commit or push.
- Compiler: `/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig` (Zig **0.16.0**, Linux aarch64, CPU-only).
- Pure Zig, `.dependencies = .{}`, no solver C ABI exports, C imports, or external libraries. The freshly compiled paired v2 executable is static aarch64 ELF, with no `INTERP` or dynamic section.
- **`src/certificate.zig` is untouched:** 329 lines, empty Git diff, SHA-256 `e6a37190b574c90f1937bec2c232c621dd68ddba036995639c6d581a8064f27f`.
- The read-only v1 snapshot `/nav_env/Temp/extremum-v026-frozen-v1` is preserved byte-for-byte: all 142 payload hashes still match, zero writable paths, manifest SHA-256 `8505982478d5f39270bd1d055f9800dddc6f9b21b6ac722c1c6da74da69c12d5`.
- No file in `/nav_env/Temp/extremum-v026-v1-independent-audit/` was modified. Its original adversarial harness SHA-256 remains `47a4f09720369ae5a6a795018408792e54914916696a1041e146780eb3a2ce5c`.
- Clean release snapshot: `/nav_env/Temp/extremum-v026-frozen-v2`, with its manifest **only inside that snapshot**, no `.git`, caches, or binaries, and `chmod -R a-w` after final byte verification.
- Execution evidence and launchers: `/nav_env/Temp/extremum-v026-validation-v2/`. `qualification-final-results.json` aggregates the completed results; `qualified-source-hashes.json` authenticates the exact tested core sources.

The independent v1 review passed BFRT, exact cuts, Banach/Neumann and Farkas/ray certificates, large-heap OOM, and its 252-case three-mode Fraction hull corpus (4,625 vertices, zero violations). It nevertheless correctly blocked v1 on four clock architecture defects. This follow-up changes clock propagation and tests, not those mathematical algorithms or the trusted certificate kernel. Historical v1 measurements remain separately labeled in `V026_VERIFICATION.md` and the API documentation.

## Four corrections

### 1. Nested deadlines and stop/source latches

`src/clock_guard.zig` now supplies a recognizable `GuardedClock` callback/context and linked `ObserverLatch` state. Children synchronize their parent's `expired`, `stopped`, and source-rejection state both before and after observations. Child deadlines/errors propagate upward; parent deadlines propagate downward. A child cannot infer a new budget window from a parent's frozen timestamp.

Thus an outer start of 0 ns, inner start of 60 ns, and outer expiry at 110 ns under a 100 ns budget cannot admit an expired batch. The inherited deadline bounds the inner window by the outer remaining budget, even when the inner's own budget is longer or absent. Already stopped parents are checked before nested Zero-Half derivation/separation and dual-solver setup allocate snapshots.

Expired `deriveSubset` calls return `error.TimeLimit`; expired separator batches append **zero rows**. Source rejection is distinct and propagates as `error.SourceMutated` or separator rejection. Error cleanup and subsequent sibling observations reuse cached timestamps without invoking the caller clock.

### 2. Positive signed elapsed overflow

A shared `clock_guard.elapsedNs(now, start)` returns zero for nonpositive intervals and saturates positive signed `i128` subtraction overflow, or a positive interval above `u64`, to `maxInt(u64)`.

All eight MILP scheduling elapsed helpers and the required Zero-Half/dual-simplex elapsed helpers use it. Deterministic tests check every MILP helper and the `minInt(i128) -> maxInt(i128)` clock sequence: two ticks, no admitted cuts, budget stopping reported.

### 3. Exact-presolve deadline bypasses

Dual simplex checks the linked outer latch immediately after reduced fast-path engine execution, before nested `solveLp`, and before constructing an unpresolved fallback `DualEngine`. A latched deadline returns `error.UncertifiedSolution`, not an unbudgeted fallback.

`exact_presolve_options.clock` is also source-authenticated and guarded. Identical outer/presolve clocks share the same observer and tightest budget. A distinct presolve clock polls the outer guarded clock separately, so unrelated timestamp epochs cannot hide an outer deadline. Presolve-only clock mutation, presolve-only zero budget, and distinct-clock deadline routing are covered.

### 4. All MILP option clocks and sibling deduplication

`milp.solve` snapshots the original source once whenever any supplied option clock is non-null. All 13 requested exact-stage clocks **plus structural presolve** use one sticky source-authentication state. Nested observer source rejection joins that shared state even if the original model itself still matches.

Stable stack slots deduplicate observers by **both `(clock.context, clock.now)`**. Identical caller clocks share the tightest registered budget and first observation; any deadline/stop on that observer prevents subsequent caller ticks across siblings. Distinct identities retain separate deadlines but share source rejection. Errors escaping the solve stop every registered observer before outer error handling.

Regression matrices exercise each of the fourteen option clocks alone, each sharing a zero-deadline Zero-Half clock, and each with a distinct sibling mutation clock. Separate tests distinguish equal contexts with different callbacks and equal callbacks with different contexts.

## Fresh-cache full tests and public examples

Every completed full test mode used new, separate local **and** global caches. There are **15 additional deterministic tests** beyond the 322-test v1 suite. These include the four exact independent reproducers, nested derivation/separation, source/error cleanup, all option-clock matrices, clock identity, all eight elapsed helpers, and presolve clock routing.

| Mode | Passed | Build steps | Exit | Wall seconds |
|---|---:|---:|---:|---:|
| Debug | **337/337** | 3/3 | 0 | 630.914 |
| ReleaseSafe | **337/337** | 3/3 | 0 | 231.779 |
| ReleaseFast | **337/337** | 3/3 | 0 | 240.792 |

- Exhaustive `std.testing.checkAllAllocationFailures`, including Zero-Half `n=65` GF(2) and BFRT/dirty-row/certificate `n=m=66` heap paths, pass in all modes with no reported leaks.
- All **15/15 public ReleaseSafe examples** pass, **45/45 build steps**, fresh caches, exit 0, wall 487.437 s.
- The public BFRT/Zero-Half example reports LP512 objective `-1353.829080`, 278 pivots, 479 flips, one pure flip, 278 sparse picks, 19,867 dirty updates; C5 cut RHS 2; blossom objective `-8.25`, one node, five cuts, zero-tolerance feasible.
- `zig fmt --check` and `git diff --check` pass. Source/dependency/C ABI checks and the trusted-kernel hash/diff checks pass.
- The first combined launcher hit the execution tool's 600 s process-tree limit while Debug was still running. Its incomplete Debug run is **not counted**. Debug was rerun to completion with another fresh local/global cache under a detached, redirected launcher; only `test-final-Debug.log` is final Debug evidence.

## Read-only independent harness: interpretation matters

The original independent file's test 4 deliberately **asserts the four v1 bugs**, rather than asserting corrected behavior. It cannot pass after correction without changing those assertions, and the supplied file was kept untouched.

| Mode | Original tests 1–3 | Original bug-asserting test 4 | Owned corrected copy, all four inputs |
|---|---|---|---|
| Debug | PASS, including `n=67/68` OOM | Expected rejection: admitted expected 1, found 0 | PASS |
| ReleaseSafe | PASS, including `n=67/68` OOM | Expected rejection: admitted expected 1, found 0 | PASS |
| ReleaseFast | PASS, including `n=67/68` OOM | Expected rejection: admitted expected 1, found 0 | PASS |

Original full harness logs correctly have exit 1, **3 passed / 1 expected failed bug assertion**. This is not reported as a four-test pass. A copy solely in the owned v2 validation directory changes the bug-confirming assertions to their corrected expectations: admitted 0/budget stop, no deadline cold fallback, and one shared deadline/mutation tick. Its test 4 passes in all modes, as do four separately named equivalent live unit tests. The independent source inputs were not changed.

Evidence: `independent-readonly-*.log/json`, `independent-fixed-*.log/json`, and `independent_adversarial_fixed_tests.zig` in the v2 validation directory.

## Fresh v026 exact Python Fraction oracle

`bench/v026_oracle.zig` and the stdlib-only `bench/fraction_v026.py` were rebuilt/run against the final live sources in new per-mode local/global caches. Each mode passes:

- **162/162 cases**, **0 violations**, **0 invalid cuts / false certified statuses / unexpected cold fallbacks** in the tested corpus.
- **48 proof replays**, **92 validated cuts**, **1,538 feasible integer assignments**, **3,060 cut-point checks**.
- **702/702 gross forgeries rejected** and **109,572/109,572 two-direction 1-ULP source/cut/presentation forgeries rejected**.
- 1,544 BFRT flips, 174 pure flips, 1,292 sparse pricing picks.
- Bit-identical record SHA-256 in all modes: `9b78b97622476159f718f4765a5f4baf78fd2b47d3d2a2fcd9c53abc43fb6c10` (also identical to v1).
- Corpus SHA-256: `0f8fda18755ea5ac5cabc9cfebc31ac8f6e06bb1a128b74f34f1eeecdeae5ca7`.

The combined three-mode oracle exits 0, wall 252.631 s. Evidence: `fraction-v026.log`, `oracle-v026/summary.json`, and per-mode JSONL records. The independent 252-case v1 hull count is historical, not claimed as another v2 oracle run.

## Fresh paired ReleaseFast benchmarks

The unchanged identical `bench/v026_pair.zig` root was freshly compiled against authenticated read-only `/nav_env/Temp/extremum-v025-frozen-v2` and the final live v2 source. Five repetitions alternate old/new ordering per case. All **200 solves**, all **20 cases**, are certified and have bit-identical objective values. Deterministic counters are stable across repeats.

Measurements started after our full Debug test completed. This remains a shared aarch64 host, not an isolated-frequency experiment. Times exclude model construction and the additional external LP verifier; they include the solver's own certification. No external-verifier time is subtracted to manufacture an inner speedup.

| Case | Frozen v0.2.5 p50 [min..max] ms | Live v2 p50 [min..max] ms | Speedup | Stable counters |
|---|---:|---:|---:|---|
| `BoxedSparseLP256` | 22.981 [22.735..26.485] | 22.538 [22.447..22.754] | **1.02x** | pivots 165 -> 154; LU 5 -> 5; flips 229; pure 0 |
| `BoxedSparseLP512` | 59.245 [53.016..68.818] | 66.165 [52.641..69.042] | **0.90x** | pivots 296 -> 278; LU 7 -> 7; flips 479; pure 1 |
| `BoxedSparseLP1024` | 126.544 [114.455..138.377] | 115.186 [110.310..126.617] | **1.10x** | pivots 737 -> 585; LU 14 -> 12; flips 1017; pure 11 |
| `BoxedSparseLP2048` | 339.919 [324.753..361.887] | 275.659 [268.517..291.657] | **1.23x** | pivots 1903 -> 1098; LU 32 -> 20; flips 1950; pure 27 |
| `DegenerateBoxedLP512` | 43.578 [43.274..52.652] | 40.119 [39.505..45.221] | **1.09x** | pivots 241 -> 192; LU 6 -> 5; flips 453; pure 134 |
| `DegenerateBoxedLP1024` | 109.458 [107.180..118.236] | 96.249 [94.822..102.347] | **1.14x** | pivots 519 -> 379; LU 11 -> 8; flips 788; pure 153 |
| `SparseLP1024` | 77.173 [75.349..78.080] | 75.266 [74.787..78.301] | **1.03x** | pivots 604 -> 600; LU 12 -> 12; flips 419; pure 16 |
| `SparseLP2048` | 227.538 [220.197..256.462] | 224.015 [218.786..242.450] | **1.02x** | pivots 1204 -> 1201; LU 21 -> 21; flips 840; pure 32 |
| `SparseMILP80` | 118.617 [117.621..125.148] | 133.280 [121.347..147.606] | **0.89x** | nodes 35 -> 35; old aggr 0; Zero-Half 0; warm 39 |
| `SparseMILP160` | 263.042 [257.762..274.385] | 263.328 [258.814..271.602] | **1.00x** | nodes 35 -> 35; old aggr 0; Zero-Half 0; warm 39 |
| `SparseMILP256` | 492.563 [487.619..595.899] | 494.428 [487.443..515.279] | **1.00x** | nodes 35 -> 35; old aggr 0; Zero-Half 0; warm 39 |
| `OddCyclePackMILP4` | 48.781 [41.849..52.089] | 2.627 [2.527..3.947] | **18.57x** | nodes 31 -> 1; old aggr 0; Zero-Half 4; warm 1 |
| `OddCyclePackMILP6` | 172.696 [165.727..184.791] | 3.844 [3.791..5.598] | **44.92x** | nodes 113 -> 1; old aggr 0; Zero-Half 6; warm 1 |
| `OddCyclePackMILP8` | 686.269 [684.876..700.228] | 5.483 [5.119..5.674] | **125.17x** | nodes 423 -> 1; old aggr 0; Zero-Half 8; warm 1 |
| `BlossomMatchMILP4` | 45.093 [45.019..53.176] | 2.804 [2.766..2.852] | **16.08x** | nodes 31 -> 1; old aggr 0; Zero-Half 4; warm 1 |
| `BlossomMatchMILP5` | 95.684 [93.626..100.752] | 3.522 [3.507..3.574] | **27.16x** | nodes 63 -> 1; old aggr 0; Zero-Half 5; warm 1 |
| `BlossomMatchMILP6` | 163.212 [161.863..169.250] | 4.351 [4.312..5.046] | **37.52x** | nodes 91 -> 1; old aggr 0; Zero-Half 6; warm 1 |
| `Routing2MatchMILP3` | 34.859 [34.090..39.227] | 5.454 [5.418..6.017] | **6.39x** | nodes 15 -> 1; old aggr 0; Zero-Half 16; warm 1 |
| `Routing2MatchMILP4` | 78.432 [71.429..84.258] | 9.078 [9.029..9.251] | **8.64x** | nodes 31 -> 1; old aggr 0; Zero-Half 16; warm 1 |
| `Routing2MatchMILP5` | 156.807 [145.962..182.529] | 13.675 [12.983..16.737] | **11.47x** | nodes 61 -> 1; old aggr 0; Zero-Half 16; warm 1 |

- Box2048 reduces pivots **42.3%** (`1903 -> 1098`) and LU factorizations **37.5%** (`32 -> 20`).
- All nine combinatorial cases solve at one root node with Zero-Half; the old paired aggregated-MIR baseline emits zero cuts. Cut counts are 4/6/8 (odd cycles), 4/5/6 (blossoms), and 16 (routing).
- **Measured regressions are disclosed:** Box512 median is **11.7% slower**, and SparseMILP80 median **12.4% slower**, despite unchanged certified objectives/counters. SparseMILP160/256 are also slightly slower (about 0.1%/0.4%). The shared-host ranges are shown, not used to excuse or erase these results. No universal speedup or zero-performance-regression claim is made.
- Fresh paired run wall: 34.892 s, excluding compilation. Evidence: `paired-ReleaseFast-v2.jsonl`, `paired-ReleaseFast-v2-summary.json`, `paired-ReleaseFast-v2.log`, `run_pairs_v2.py`.
- Separate in-tree `bench/v026.zig` control medians in the older report are explicitly historical v1 measurements, not mislabeled as this v2 run.

## Reproduction and seal hygiene

```sh
ZIG=/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig
for MODE in Debug ReleaseSafe ReleaseFast; do
  "$ZIG" build test -Doptimize="$MODE" --summary all \
    --cache-dir "/tmp/extremum-v026-v2-new-$MODE-local" \
    --global-cache-dir "/tmp/extremum-v026-v2-new-$MODE-global"
done
python3 bench/fraction_v026.py --zig "$ZIG" \
  --tmp-dir /tmp/extremum-v026-v2-oracle-new
```

Use empty cache paths. The original independent harness is compiled read-only against live `src/root.zig` with `-Mroot=<independent file> -Mextremum=<live root>`, separate owned caches, and the expected test-4 interpretation above. The supplied launchers record complete commands.

The stray untracked live `extremum/SOURCE_MANIFEST.sha256` was removed before freezing. The v2 manifest covers the clean source/documentation payload and is written only at `/nav_env/Temp/extremum-v026-frozen-v2/SOURCE_MANIFEST.sha256`. Final seal metadata and its manifest digest are recorded outside the payload in the validation directory, avoiding self-referential manifest hashes. No trusted-kernel or sibling-repository change, commit, or push was made.

## Limitations

No unresolved implementation or required qualification blocker remains. The original harness's intentionally obsolete bug assertion is explicitly accounted for, not hidden or labeled PASS.

Deadlines are cooperative at observations, not hard real-time preemption of factorization/certificate kernels. Identical supplied option clocks use the tightest registered budget from their first observation, including clocks supplied for disabled options. MILP cut-stage expiry does not terminate ordinary subsequent branch-and-bound; the stopped clock stays frozen. Distinct timestamp domains are not compared as though they shared an epoch.

Borrowed-input guarantees assume preserved storage lifetimes/ownership and no data races. LP optimum certification remains numerical at documented tolerances; Farkas/ray and exact cut validity checks retain their exact arithmetic. GF(2) separation remains a bounded heuristic, not complete enumeration of all cuts. The 1-ULP rejection claim applies to the tested exact authenticated source/cut/presentation fields, not arbitrary alternative LP vectors within tolerance.
