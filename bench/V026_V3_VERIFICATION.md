# Extremum v0.2.6 v3 — Second-Order Clock Contracts and Immutable Seal

## Scope and provenance

- Base `HEAD`: `ec080f5da9f6586a4d7700f7c5cdfca765f68ee6`. Only `extremum/` was changed; existing v2 work was preserved. No commit or push.
- Compiler: `/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig` (Zig **0.16.0**, Linux aarch64, CPU-only).
- **`src/certificate.zig` is untouched:** 329 lines, empty Git diff, SHA-256 `e6a37190b574c90f1937bec2c232c621dd68ddba036995639c6d581a8064f27f`.
- The final three-mode independent oracle executables are statically linked aarch64 ELF: no `INTERP`, dynamic segment, or `NEEDED` libraries.
- Protected frozen-v1 and frozen-v2 remain byte-identical: **142 / 144** payload hashes verified, zero writable paths, no `.git`. Their manifest hashes remain `8505982478d5f39270bd1d055f9800dddc6f9b21b6ac722c1c6da74da69c12d5` / `2daf72bb9e6501f9cece07bce9ae35530c321d689a09bbe75782a7a71c6386a5`.
- All supplied v2 independent gate, audit, emitter, and Python verifier inputs were used read-only and their hashes rechecked unchanged.
- Release snapshot: **`/nav_env/Temp/extremum-v026-frozen-v3`**. Its `SOURCE_MANIFEST.sha256` covers the clean live source/documentation payload, excludes itself, and exists only inside the snapshot. Git metadata, caches, and binaries are excluded; all snapshot paths have write bits removed with `chmod -R a-w`.
- Final execution evidence and fresh caches: **`/nav_env/Temp/extremum-v026-v3-validation/final/`**. `qualified-source-hashes.json` pins all **54** tested Zig source files. The aggregate result and seal metadata are in `qualification-final-results.json` and `seal-verification.json`.

Independent v2 re-audit passed the mathematical and trusted-kernel checks but correctly blocked v2 on four second-order clock defects. This release repairs those contracts without changing the mathematical algorithms or trusted certificate kernel. Earlier v1/v2 reports and paired timings are historical, not current v3 qualification.

## All four corrected contracts

1. **Local candidate stop, shared source rejection.** `ObserverLatch.stop()` is local-only. `rejectSource()` still unconditionally rejects/stops source ancestors. Ignorable `deriveSubset` failures no longer stop the enclosing Zero-Half separator or MILP observer: the passive-clock and generous-clock regressions retain **4 cuts, 1 node, `stopped_budget = 0`**.
2. **Frozen positive deadlines and saturating elapsed arithmetic.** All fifteen remaining requested elapsed-helper modules use `clock_guard.elapsedNs`. Nonpositive intervals return zero; positive `i128` subtraction overflow or a positive interval above `u64` saturates to `maxInt(u64)`. All fourteen exact MILP option-clock paths check recognized upstream rejection/expiry rather than accepting frozen `last - last == 0` as a fresh budget. Expired constructors skip exact conversion/inference kernels and return verified empty/no-op results with a budget-stop count. Unsupported dyadic structural presolve and exhaustive allocation-failure coverage are permanent regressions. Remaining `subWithOverflow` sites are the saturating helper, legitimate cover arithmetic, and untouched certificate limb arithmetic: no positive-overflow elapsed path returns zero.
3. **Live non-deadline presolve fallback.** A nested reduced LP's local cleanup stop no longer poisons the outer observer. Non-deadline fallback keeps polling and enforcing the caller's `options.max_time_ns`; source rejection remains sticky and propagates. Regressions check both deadline enforcement and a mutation observed only after fallback begins.
4. **Distinct presolve deadlines.** `source_parent` is always shared for mutation rejection; `deadline_parent` is linked only for the same canonical `(context, now)` deadline identity, including recognized wrappers. A distinct zero-budget presolve clock stops that stage once without expiring the outer 10-second clock. Distinct timestamp domains are polled separately, so an actual outer deadline remains enforceable.

Permanent coverage resides in `src/clock_guard_test.zig`, `src/exact_zero_half_test.zig`, and `src/dual_simplex_test.zig`. The focused final Debug ClockGuard run passes **29/29**. There are **8 additional permanent tests** beyond the 337-test v2 suite, plus corrected assertions for the former upward-stop behavior.

Budgets remain cooperative caller-clock budgets, not process preemption. Shared exact-stage expiry suppresses subsequent exact work/admission; it is not a new global MILP branch-and-bound time-limit API. Mandatory source validation, owned result construction, and basic domain normalization still preserve API invariants.

## Final fresh-cache full tests

Each mode used new, separate local **and** global caches under the final evidence directory. These results are after the final constructor/fallback corrections and permanent regression additions.

| Mode | Full tests | Build steps | Exit | Wall seconds |
|---|---:|---:|---:|---:|
| Debug | **345/345** | 3/3 | 0 | 663 |
| ReleaseSafe | **345/345** | 3/3 | 0 | 250 |
| ReleaseFast | **345/345** | 3/3 | 0 | 247 |

`full-{Mode}.log` and `full-{Mode}.exit` are the final evidence. Exhaustive in-tree allocation-failure tests pass without reported leaks. `zig fmt --check` and `git diff --check` pass; the trusted-kernel hash/diff and live-manifest hygiene checks pass.

## Read-only independent gate and audit

The unmodified `/nav_env/Temp/extremum-v026-v2-independent-audit/independent_v2_contract_gate.zig` was compiled against live `src/root.zig`, using owned per-mode caches and optimization flags before **every** `-M` module flag.

| Mode | Four corrected contracts | Original audit tests 1–3, including n=67/68 OOM |
|---|---:|---:|
| Debug | **4/4**, exit 0 | **3/3**, exit 0 |
| ReleaseSafe | **4/4**, exit 0 | **3/3**, exit 0 |
| ReleaseFast | **4/4**, exit 0 | **3/3**, exit 0 |

The audit's original test 4 intentionally asserts the v2 defects themselves; it was **not run or changed** and is not reported as passing. The independent four-test corrected contract gate above supplies the required v3 assertions. Audit tests 1–3 also retain the four original v1 reproducers, three-level nesting/identity/source-latch checks, and exhaustive `n=67` multi-word Zero-Half / `n=68` BFRT OOM sweeps.

Evidence: `contract-gate-{Mode}.log`, `readonly-audit-{Mode}.log`, their zero exit markers, and the owned launchers in the final evidence directory.

## Fresh independent 252-case Python Fraction hull oracle

The unmodified independent emitter and stdlib-only Python verifier were rebuilt/run against the final sources. Output and caches were redirected to the owned `fraction-independent/` directory; the verifier's output-directory global was overridden in memory, without editing its source or writing bytecode to the protected audit directory.

Each mode emits the same **252 adversarial records**, and exact verification reports:

- **120 LP cases:** 88 optimal, 12 infeasible, 20 unbounded; **568 LP certificates** verified.
- **132 MILP cases:** 109 feasible, 23 infeasible; **528 variant solves** and **132 1T == 2T parity checks** verified.
- **28 ZeroHalfProof replays**, **116 hull-checked cuts**, **4,625 exact hull vertices**, **3,579 cut × vertex checks**.
- **0 cut-off feasible points / false certificates / errors**.
- Primary BFRT diagnostics: **743 flips**, **264 pure flips**, **987 sparse picks**.

All-mode record SHA-256: **`2b948a561ba420925d284334be58e1f5ee98a88e0e42403c6f92535363598ab6`**.

Debug == ReleaseSafe == ReleaseFast bit-exact; the combined verifier exits 0. These are unique corpus counts, not three-mode inflated totals. Evidence: `independent_fraction.log`, `fraction-independent/oracle_{Mode}.jsonl`, and `fraction-independent.exit`.

## Fresh in-tree v026 Python Fraction oracle

`bench/fraction_v026.py` and `bench/v026_oracle.zig` were rebuilt/run with fresh per-mode caches under `fraction-in-tree/`. Each mode passes:

- **162 cases**, **0 violations**.
- **48 proof replays**, **92 cuts**, **1,538 integer assignments**, **3,060 cut-point checks**.
- **702/702 gross forgeries rejected**, **109,572/109,572 two-direction 1-ULP forgeries rejected**.
- **1,544 BFRT flips**, **174 pure flips**, **1,292 sparse picks**.
- Record SHA-256 **`9b78b97622476159f718f4765a5f4baf78fd2b47d3d2a2fcd9c53abc43fb6c10`** in all three modes.

Combined result: `PASS=True`, `bit_exact=True`, `total_violations=0`, exit 0. Evidence: `in_tree_fraction.log`, `fraction-in-tree/summary.json`, and `fraction-in-tree.exit`.

## Qualification history and limitations

- Early full-suite attempts hit execution time caps and are not passes. An intermediate ReleaseSafe/ReleaseFast run exposed a quadratic-model rejection-order regression; linear-model validation was restored before observer authentication, then all modes were rerun successfully.
- An earlier 344-test qualification passed but a subsequent targeted expired/unrepresentable structural-presolve reproducer correctly exposed a missing budget-stop count. Constructor short circuits, shared no-op ownership handling, and a permanent OOM regression were added. The reproducer now passes; **only the final 345-test runs above qualify the seal**.
- The v2 bug-asserting audit test is deliberately excluded, as explained above. The required corrected independent gate is fully passing in every mode.
- No v3 paired performance experiment or separate public-example sweep is claimed. Existing v1/v2 timing/example records remain explicitly historical. No unresolved qualification blocker remains.

## Reproduction

Use the valid Zig 0.16 compiler and a new writable temporary cache location:

```sh
ZIG=/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig
for MODE in Debug ReleaseSafe ReleaseFast; do
  "$ZIG" build test -j1 -Doptimize="$MODE" --summary all \
    --cache-dir "$NEW_TMP/full-$MODE-local" \
    --global-cache-dir "$NEW_TMP/full-$MODE-global"
  "$ZIG" test --dep extremum -O"$MODE" \
    -Mroot=/nav_env/Temp/extremum-v026-v2-independent-audit/independent_v2_contract_gate.zig \
    -O"$MODE" -Mextremum="$PWD/src/root.zig" \
    --cache-dir "$NEW_TMP/gate-$MODE-local" \
    --global-cache-dir "$NEW_TMP/gate-$MODE-global"
done
"$ZIG" fmt --check build.zig build.zig.zon src bench examples
python3 -B bench/fraction_v026.py --zig "$ZIG" --tmp-dir "$NEW_TMP/fraction-in-tree"
```

Run from the live or sealed repository root, with `NEW_TMP` set to a new writable directory. The final owned independent-fraction launcher records the exact read-only 252-case command sequence; copy it and select a new output root for a rerun rather than overwriting qualification evidence. Verify the seal with `sha256sum -c SOURCE_MANIFEST.sha256` from its root, and compare each listed payload file with live `extremum/`.
