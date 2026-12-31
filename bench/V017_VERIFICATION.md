# Extremum v0.1.7 Qualification & Benchmark Report

## 1. Scope Verified

- **Baseline**: Published Extremum v0.1.6 commit `f4fddaeeaca8bb3a86e9a20ef7ab66424f88cf8f`
  (with prior frozen snapshots `/nav_env/Temp/extremum-v015-frozen-20261231`,
  `/nav_env/Temp/extremum-v016-frozen-20261231`, and
  `/nav_env/Temp/extremum-v016-v2-frozen-20261231` preserved untouched).
- **Toolchain & Dependency Discipline**: Pure Zig `0.16.0`
  (`/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig`), `.dependencies = .{}` in
  `build.zig.zon`, zero `@cImport` / `linkLibC` / `extern` / `export fn`, CPU-only
  (`0` GPU runs), and trusted kernel `src/certificate.zig` byte-identical at `329`
  lines (`SHA-256 e6a37190b574c90f1937bec2c232c621dd68ddba036995639c6d581a8064f27f`).
- **v0.1.7 Modules Qualified**:
  - `src/exact_rc_fix.zig` (`extremum.exact_rc_fix`, `milp.Options.exact_rc_fix = false`):
    checked `i128`/`i256` reduced-cost variable fixing with strict `>` tie
    preservation, half-infinite integer domain support, subtree restriction &
    `rc_cutoff_cap` bound soundness, `RcFixProof.verify`, 18-class `Clock.now`
    immutability, and OOM-atomic `tightenInPlace`.
  - `src/exact_mir.zig` (`extremum.exact_mir`, `milp.Options.exact_mir = false`):
    checked `i128`/`i256` 1-row MIR / c-MIR cut separation over bounded continuous,
    general integer, and binary variables, closest-bound + lower-bound shifting,
    multi-divisor c-MIR scaling, primitive integer clearing (`gcd == 1`), lossless
    binary64 conversion, `MirProof.verify`, 18-class `Clock.now` immutability, and
    atomic `separate`.

## 2. Unit, Tamper, `Clock.now` & Exhaustive OOM Test Suite

Fresh-cache `zig build test --summary all` across all three optimization modes:

| Build Mode | Result | Notes |
|---|---|---|
| `Debug` | `170/170` passed | `0` leaks (`std.testing.allocator`), exhaustive `checkAllAllocationFailures` OOM |
| `ReleaseSafe` | `170/170` passed | Full safety checks enabled |
| `ReleaseFast` | `170/170` passed | Strict IEEE-754 `@setFloatMode(.strict)` in proof/derivation paths |

Dedicated v0.1.7 test coverage in `src/exact_rc_fix_test.zig` and `src/exact_mir_test.zig`:
- Binary, bounded integer, wide-bound binary, and half-infinite `[0, +inf)` integer
  reduced-cost fixing across `.minimize` and `.maximize`.
- Explicit **equal-optimum tie preservation** (`z_D + |r_j|*k == z_U` leaves tied
  optimum unfixed; forged tie-excluding bounds fail `RcFixProof.verify`).
- Subtree `Status.cutoff` (`z_D > z_U` and `u_cand < dom.lo`), `node_limit`
  `best_bound <= z*` soundness, and full field-by-field `RcFixProof.verify` and
  `MirProof.verify` tamper negative controls.
- Full **18-class `Model` + point `Clock.now` mutation matrix** (`0..7` on
  `tightenInPlace`, `0..10` on `exact_mir.separate`) verifying `error.SourceMutated`
  and zero partial admission/mutation.
- Exhaustive `std.testing.checkAllAllocationFailures` OOM across both standalone
  derivation and end-to-end `solveMilp`.

## 3. Independent 192-Model Python `fractions.Fraction` Oracle

An independent pure-`fractions.Fraction` oracle (`96` `.minimize` + `96` `.maximize`
MILPs across `6` families: `lotsizing`, `bigm_mixed`, `cap_expansion`,
`equal_tie_rc`, `knapsack_gap`, `dag_sched`, including `48` multi-optima tied
instances and `8` infeasible instances, enumerating all **`58,836` exact rational
integer-fiber extreme vertices**) verified:

| Oracle Check | Measured Result |
|---|---|
| `Debug == ReleaseSafe == ReleaseFast` SHA-256 | **`e85cc59d787881d96174c837659cf30a56c3200d6ae540eaf52ecc334b635c26`** (bit-identical across all 3 modes) |
| Default-off parity vs published `v0.1.6` (`f4fddaee`) | **`1,152 / 1,152` exact (`0` diffs)** across `default`, `presolve`, `probe`, `cover`, `pseudocost`, `reliability` |
| Standalone `exact_mir` cut soundness | **`1,288` cuts**, **`271,587` exact `Fraction` vertex evaluations**, **`0` invalid cuts** |
| Standalone `exact_rc_fix` soundness & tie check | **`410` root + `320` subtree = `730` proofs**, **`197,904` exact `Fraction` vertex checks**, **`0` strictly-better excluded**, **`0` equal-tie exclusions**, **`0` false cutoffs** |
| `1T == 4T` parallel determinism | **`1,152 / 1,152` exact (`0` mismatches)** |
| End-to-end MILP soundness (`3` build modes × `2,304` runs) | **`6,888` solved + `24` explicit numerical fail-closed**, **`0` soundness violations** |

Aggregate `1T` node/cut/fixing totals across all `192` oracle models:
- `default`: `191/192` solved (`1` fail-closed), `2,935` total nodes
- `exact_mir`: `191/192` solved (`1` fail-closed), **`1,299` total nodes (`2.26x` fewer)**, `701` MIR cuts admitted
- `exact_mir_node` (`depth <= 2`): `191/192` solved, **`1,110` total nodes (`2.64x` fewer)**, `908` MIR cuts admitted
- `exact_rc_fix`: **`192/192` solved (`0` fail-closed)**, `2,853` total nodes, **`311` variables fixed**
- `mir_plus_rc_fix`: **`192/192` solved (`0` fail-closed)**, **`1,314` total nodes**, `703` MIR cuts + `78` variables fixed
- `all_v017`: `191/192` solved, **`696` total nodes (`4.22x` fewer than `default`)**, `717` MIR cuts + `17` variables fixed

## 4. Paired `ReleaseFast` Benchmarks (`zig build bench-v017 -Doptimize=ReleaseFast`)

CPU-only, `aarch64-linux`, 5 repeats per profile (`p50` median + `min..max` range),
every run verified against an independent exact DP/combinatorial oracle and
zero-tolerance `milp.feasible(m, x, 0, true)`:

### Cross-Binary Default-Off Baseline Check (`v0.1.6` `f4fddaee` vs `v0.1.7` default)

| Instance | Published `v0.1.6` (`f4fddaee`) `p50` | `v0.1.7` Default `p50` | Nodes (`v0.1.6` / `v0.1.7`) | Cuts (`v0.1.6` / `v0.1.7`) |
|---|---:|---:|---:|---:|
| `LotSize12` | `213.337 ms` | `215.492 ms` | `131 / 131` | `0 / 0` |
| `LotSize16` | `816.469 ms` | `820.730 ms` | `351 / 351` | `0 / 0` |
| `CapExp14` | `13.886 ms` | `13.887 ms` | `21 / 21` | `0 / 0` |
| `RcPack22` | `49.629 ms` | `49.710 ms` | `111 / 111` | `2 / 2` |
| `GAP3x10` | `420.936 ms` | `422.573 ms` | `285 / 285` | `13 / 13` |
| `K8` | `374.679 ms` | `379.782 ms` | `91 / 91` | `0 / 0` |
| `DagSched16` | `878.474 ms` | `883.071 ms` | `377 / 377` | `0 / 0` |

### Full Paired `bench-v017` Profile Matrix (`ReleaseFast`, 5 Repeats)

| Profile | `p50` (ms) | `min..max` (ms) | Nodes | Cuts | MIR (Node) | RC Fixed / Bounds | Speedup vs Default |
|---|---:|---:|---:|---:|---:|---:|---:|
| `LotSize12 default (v0.1.6)` | `215.492` | `215.141..219.031` | `131` | `0` | `0 (0)` | `0 / 0` | `1.00x` |
| `LotSize12 no-cuts baseline` | `254.211` | `254.050..255.104` | `131` | `0` | `0 (0)` | `0 / 0` | `0.85x` |
| `LotSize12 exact_mir (root)` | `211.733` | `211.195..212.361` | `47` | `16` | `16 (0)` | `0 / 0` | `1.02x` (`2.79x` fewer nodes) |
| `LotSize12 exact_rc_fix` | `224.349` | `224.226..224.892` | `131` | `0` | `0 (0)` | `0 / 0` | `0.96x` (slower: no early incumbent) |
| `LotSize12 default + mir + rc_fix` | `209.723` | `209.464..210.567` | `73` | `16` | `16 (0)` | `0 / 0` | `1.03x` |
| `LotSize12 mir(d2)+rc_fix+rel` | **`201.578`** | `201.474..201.656` | **`28`** | `30` | `30 (14)` | `0 / 0` | **`1.07x`** (`4.68x` fewer nodes) |
| `LotSize16 default (v0.1.6)` | `820.730` | `820.083..823.416` | `351` | `0` | `0 (0)` | `0 / 0` | `1.00x` |
| `LotSize16 no-cuts baseline` | `896.829` | `895.910..899.428` | `351` | `0` | `0 (0)` | `0 / 0` | `0.92x` |
| `LotSize16 exact_mir (root)` | **`501.084`** | `500.567..504.697` | **`105`** | `16` | `16 (0)` | `0 / 0` | **`1.64x`** (`3.34x` fewer nodes) |
| `LotSize16 exact_rc_fix` | `837.457` | `836.829..839.191` | `351` | `0` | `0 (0)` | `0 / 0` | `0.98x` (slower: no early incumbent) |
| `LotSize16 default + mir + rc_fix` | `618.989` | `617.182..620.199` | `179` | `16` | `16 (0)` | `0 / 0` | `1.33x` |
| `LotSize16 mir(d2)+rc_fix+rel` | **`465.385`** | `464.417..467.264` | **`40`** | `54` | `54 (38)` | `0 / 0` | **`1.76x`** (**`8.78x`** fewer nodes) |
| `CapExp14 default (v0.1.6)` | `13.887` | `13.841..14.004` | `21` | `0` | `0 (0)` | `0 / 0` | `1.00x` |
| `CapExp14 no-cuts baseline` | `16.941` | `16.924..16.969` | `21` | `0` | `0 (0)` | `0 / 0` | `0.82x` |
| `CapExp14 exact_mir (root)` | **`13.460`** | `13.449..13.682` | **`13`** | `3` | `3 (0)` | `0 / 0` | **`1.03x`** (`1.62x` fewer nodes) |
| `CapExp14 exact_rc_fix` | `16.967` | `16.948..17.079` | `21` | `0` | `0 (0)` | `0 / 0` | `0.82x` (small-tree certification overhead) |
| `CapExp14 mir + rc_fix` | `20.725` | `20.685..20.824` | `9` | `5` | `5 (0)` | `0 / 0` | `0.67x` (`2.33x` fewer nodes, tiny base time) |
| `CapExp14 mir(d2)+rc_fix+rel` | `22.732` | `22.689..22.768` | **`6`** | `9` | `9 (4)` | `0 / 0` | `0.61x` (`3.50x` fewer nodes, tiny base time) |
| `RcPack22 default (v0.1.6)` | `49.710` | `49.660..50.288` | `111` | `2` | `0 (0)` | `0 / 0` | `1.00x` |
| `RcPack22 exact_rc_fix` | **`45.651`** | `45.645..45.753` | **`93`** | `2` | `0 (0)` | **`40 / 40`** | **`1.09x`** |
| `RcPack22 exact_mir` | `82.827` | `82.760..82.847` | `73` | `8` | `6 (0)` | `0 / 0` | `0.60x` (fewer nodes, larger LP rows) |
| `RcPack22 rc_fix + cover + mir` | **`37.289`** | `37.232..37.375` | **`25`** | `10` | `5 (0)` | **`15 / 15`** | **`1.33x`** (**`4.44x`** fewer nodes) |
| `GAP3x10 default (v0.1.6)` | `422.573` | `421.307..423.742` | `285` | `13` | `0 (0)` | `0 / 0` | `1.00x` |
| `GAP3x10 exact_rc_fix` | **`250.001`** | `249.788..250.805` | **`172`** | `13` | `0 (0)` | **`29 / 29`** | **`1.69x`** |
| `GAP3x10 exact_mir` | `687.444` | `687.144..689.786` | `327` | `20` | `7 (0)` | `0 / 0` | `0.61x` (slower: LP degeneracy under `.most_fractional`) |
| `GAP3x10 mir+rc_fix+cov+rel` | **`307.983`** | `307.544..308.369` | **`115`** | `35` | `6 (0)` | **`39 / 39`** | **`1.37x`** (`2.48x` fewer nodes) |
| `K8 default (v0.1.6)` | `379.782` | `377.896..382.150` | `91` | `0` | `0 (0)` | `0 / 0` | `1.00x` |
| `K8 exact_mir` | `510.224` | `505.386..530.409` | `57` | `7` | `7 (0)` | `0 / 0` | `0.74x` (`37%` fewer nodes, larger LPs) |
| `K8 exact_rc_fix` | `379.159` | `376.302..388.117` | `91` | `0` | `0 (0)` | `0 / 0` | `1.00x` (neutral) |
| `K8 mir + rc_fix + pseudocost` | **`319.232`** | `318.400..325.307` | **`23`** | `7` | `7 (0)` | `0 / 0` | **`1.19x`** (`3.96x` fewer nodes) |
| `DagSched16 default (v0.1.6)` | `883.071` | `880.902..901.112` | `377` | `0` | `0 (0)` | `0 / 0` | `1.00x` |
| `DagSched16 exact_mir` | `1838.272` | `1835.742..1860.783` | `843` | `1` | `1 (0)` | `0 / 0` | `0.48x` (slower without presolve on loose `2*H` big-M) |
| `DagSched16 exact_rc_fix` | `929.899` | `923.323..988.646` | `390` | `0` | `0 (0)` | `0 / 13` | `0.95x` |
| `DagSched16 pre+mir+rc_fix+rel` | **`283.500`** | `282.014..326.647` | **`77`** | `14` | `14 (0)` | `0 / 0` | **`3.11x`** (**`4.90x`** fewer nodes) |

### Honest Analysis of Tradeoffs

- **Where `exact_mir` wins strongly**: Mixed continuous-integer lot-sizing and
  flow-cover formulations (`LotSize16`: `820.730 -> 501.084 ms` root-only /
  `465.385 ms` with depth-2 node MIR + reliability, `351 -> 40` nodes) where
  default `mixedCuts` cannot fire (`canonicalExact` requires non-negative integer
  basic rows without continuous slack ambiguity), and presolved disjunctive
  scheduling (`DagSched16 pre+mir+rc_fix+rel`: `883.071 -> 283.500 ms`, `14` tight
  MIR cuts).
- **Where `exact_rc_fix` wins strongly**: Combinatorial assignment and binary
  packing models once an incumbent is available (`GAP3x10`: `422.573 -> 250.001 ms`,
  **`1.69x`**, `29` variables fixed; `RcPack22`: `40` variables fixed, `111 -> 25`
  nodes when combined with `exact_cover + exact_mir`), and eliminating unbounded
  reduced-cost numerical failures on half-infinite integer models (`192/192`
  oracle completion).
- **Where standalone modes are neutral or slower**:
  - Without `exact_presolve`, `DagSched16` has loose `2*H` box bounds on start
    times, so `exact_mir` derives only `1` weak big-M cut that perturbs
    `.most_fractional` tie-breaking (`377 -> 843` nodes); running `exact_presolve`
    first tightens task windows and yields `14` strong MIR cuts (`77` nodes, `3.11x`
    faster).
  - On small-tree instances (`CapExp14`, `13.9 ms` / `21` nodes), exact `i128`
    dual certification + c-MIR divisor scanning cuts nodes (`21 -> 6`) but costs
    `+6..+9 ms` wall-time overhead.
  - Before a primal incumbent is found (`LotSize12`/`LotSize16` root),
    `exact_rc_fix` cannot fix variables (`~2..4%` overhead).
