# Exact Root GMI Qualification & Verification Record (v0.1.3)

Platform: Linux aarch64 (NVIDIA Thor host, CPU-only; no GPU execution).
Toolchain: pure Zig `0.16.0` (`/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig`),
zero external dependencies, zero C ABI.

## Summary of Defects Found and Repaired Before Release

1. **Ordinary zero-RHS / leading-zero `gcd(0, 0)` abort** (reproduced in
   independent review on original freeze): `derive` seeded `divisor` with `0`
   and called `std.math.gcd(0, 0)` on a valid row with zero RHS and leading zero
   coefficient, aborting in `Debug` and `ReleaseSafe`. Fixed in v2 by skipping
   zero magnitudes and seeding from the first nonzero magnitude (fallback `1`).
2. **Clock-callback source drift during `separate`** (reproduced in independent
   review on v2): a `Clock.now` callback relaxing live `Model` bounds after
   `Context` creation could admit a cut invalid for the mutated source. Fixed in
   v3 by staging owned verified rows, reserving `model.constraints` capacity
   before the final check, re-verifying `c.matches(m)` after all callbacks, and
   appending allocation-free as an atomic batch (with exhaustive OOM and
   per-observation mutation tests).
3. **Paired numerical-incumbent regressions after valid exact cuts** (found in
   parent paired corpus on v2: models 45, 63, 81): redundant/valid exact cuts
   shifted floating LP vertices by ULPs off a tight source constraint during
   fixed-integer repair. Fixed in v3 via opt-in `recordContinuousNeighbors`
   (<=8 continuous coordinates, `{prev, cur, next}` binary64 lattice, strict
   zero-tolerance source feasibility retained; never weakens lower bounds).

## Verification Gates Executed

### 1. Core Test Suite (Fresh Explicit Caches, Three Optimization Modes)

- `zig build test` in `Debug`, `ReleaseSafe`, and `ReleaseFast`:
  **113/113 passed** in all three modes, including exhaustive
  `std.testing.checkAllAllocationFailures` tests covering zero-prefix `gcd`,
  atomic staging/OOM, continuous-neighbor repair, and existing LP/MILP/QP/SOCP
  and `rational_basis` paths.
- `zig fmt --check build.zig src bench examples`: **PASS**.
- `src/certificate.zig`: unchanged trusted kernel (**329 lines**, `std`-only).

### 2. Independent Exact-Rational Mathematical & Vertex Oracles

All oracles use exact Python `fractions.Fraction`, full `B` / `B^T` matrix
inversion (distinct from the solver's reduced structural Gauss-Jordan recovery),
and exhaustive bounded mixed-polytope vertex enumeration over integer fibers.

- **Parent 184-model corpus** (`Debug`, `ReleaseSafe`, `ReleaseFast`; all 5,784
  JSONL records byte-identical across all three modes, SHA-256
  `b5cd3ae824e6995fd985f33514210fb1018f761c11208e4ee26e80033a6cd67b` on v3):
  - 184 models (170 feasible, 866 exact vertices), 288 full-basis inversions,
    294 proof checks, 294 stored-cut checks, **949,488** exact vertex-cut
    comparisons (**0 invalid cuts**).
  - 1,499 MILP profiles/mode: **1,323** verified results, **176** explicit
    `IntegralRelaxationNumericalFailure` errors (retained as fail-closed
    limitations, not counted as solved), **649** parallel `1T`/`4T` pairs with
    0 mismatches.
  - All 736 exact-disabled profiles match v2 bit-for-bit; 28 v2 numerical
    failures became verified results in v3; 0 v2-success -> v3-error and 0
    off-success -> on-error regressions in this corpus.
- **Separately authored 134-model reviewer corpus** (authored by independent
  reviewer on v2, replayed by parent across all three modes on v3; 3,176 AUDIT
  records byte-identical across all three modes, SHA-256
  `378a3be85fb9d501ddd6db2d1f841636703a1bde38d1723d9ee8d6872fa379db`):
  - Unit/oracle/adversarial suites: `audit` 6/6, `extra` 4/4, `gcd_zero_repro`
    1/1, `helper_boundary` 1/1 in all three modes.
  - 1,132 isolated driver calls/mode, 0 crashes: 476 LP solves, 286 proofs and
    286 actual admitted cuts, 576 proof + 576 cut vertex evaluations (**0
    invalid cuts**).
  - 864 MILP profiles/mode: **805** verified results (616 optimal, 176
    infeasible, 13 `node_limit`, 618 verified incumbents), **59** explicit
    `IntegralRelaxationNumericalFailure` errors (down from 79 in v2; 20 fixed,
    0 regressions), 268 `1T`/`4T` parallel pairs with 0 mismatches, and 268
    default-disabled profiles matching published v0.1.2 `BASE.tar` with 0
    mismatches.

### 3. Public Module Consumer, CLI & Static Binary Checks

- Ordinary public consumer (`examples/exact_gmi.zig`, importing only
  `extremum`): passes in `Debug`, `ReleaseSafe`, and `ReleaseFast`.
- Installed `ReleaseSafe` CLI (`zig-out/bin/extremum`): statically linked
  aarch64 ELF with no dynamic section; `--version` reports `0.1.3`; `solve`
  passes `linear.mps` (`-10`, verified), `knapsack.lp` (`9`, bound `9`),
  `infeasible.lp` (verified), `unbounded.lp` (verified), and 5 usage/error
  negative controls.

### 4. Paired K8 Synthetic Performance (Published v0.1.2 vs v0.1.3 Off/On)

Exhaustive exact enumeration of K8 (33,800 vertices) confirms optimum `15/2 = 7.5`.
Five alternating-order, process-isolated `ReleaseFast` triples per thread option
(CPU-only, warmups excluded; shared host CPU, no exclusivity claim):

| Thread option | Published v0.1.2 p50 (min..max) | v0.1.3 `exact_gmi=false` p50 (min..max) | v0.1.3 `exact_gmi=true` p50 (min..max) | `published / on` | `off / on` | Nodes / Cuts (off -> on) |
|---|---:|---:|---:|---:|---:|---|
| `threads=1` | 377.633 ms (375.325..378.044) | 383.673 ms (381.412..384.372) | **25.940 ms** (25.829..26.006) | **14.56x** | **14.79x** | 91 / 0 -> **1 / 8** |
| `threads=4` (2 sibling workers) | 284.515 ms (282.955..286.657) | 288.043 ms (286.592..290.390) | **25.958 ms** (25.768..26.116) | **10.96x** | **11.10x** | 91 / 0 -> **1 / 8** |

- Counted live requested heap peak (`Tracker`): `2,593,136 B` -> `363,616 B`
  (`max_rss_kib`: `4,160..4,400` -> `1,444 KiB`). Requested bytes are not
  allocator RSS.
- Disclosed default-off delta: v0.1.3 `exact_gmi=false` measured `1.60%` (`1T`)
  and `1.24%` (`4T`) slower than published v0.1.2 in this run; no zero-regression
  claim is made.
- These are single-instance synthetic measurements, not general solver speedups
  or external-solver comparisons.

## Review Provenance Disclosure

- Independent reviewer `extremum_certificate_reviewer-42b5` audited v2
  (identifying the `gcd(0,0)` fix and the v2 `Clock` source-drift
  counterexample) and subsequently completed a full independent v3 re-review
  (`15/15` unit/oracle/OOM/mutation checks across all three modes + `134`-model
  `1,132`-call/mode corpus, `0` invalid cuts, `268/268` default-off bit-exact,
  `0` blockers).
- Clean-context release verifier `extremum_v013_verifier-3e80` completed final
  independent verification of the frozen v0.1.3 release candidate (`40/40`
  manifest files, `19` `Model` mutation classes x `21` `Clock.now` observation
  points = `399` atomic-rejection scenarios, exact-capacity exhaustive OOM,
  `7/7` `recordContinuousNeighbors` adversarial tests, `5/5` edge cases, and an
  independent `54`-model Python `fractions.Fraction` oracle covering `88`
  `separate` runs / `97` cuts / `565` vertex checks / `432` default-off pairs /
  `864` MILP profiles / `432` `1T`/`4T` pairs / `432` `Debug`/`ReleaseSafe`
  pairs: `0` mismatches, `0` soundness failures, `0` blockers).
