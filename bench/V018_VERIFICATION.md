# Extremum v0.1.8 Qualification & Benchmark Report

## 1. Scope Verified

- **Baseline**: Published Extremum v0.1.7 commit `7aae97cb2a891c860925ddf9781941db624e9701`
  (with prior frozen snapshot `/nav_env/Temp/extremum-v017-frozen-20261231` preserved
  100% untouched).
- **Toolchain & Dependency Discipline**: Pure Zig `0.16.0`
  (`/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig`), `.dependencies = .{}` in
  `build.zig.zon`, zero `@cImport` / `linkLibC` / `extern` / `export fn`, CPU-only
  (`0` GPU runs), and trusted kernel `src/certificate.zig` byte-identical at `329`
  lines (`SHA-256 e6a37190b574c90f1937bec2c232c621dd68ddba036995639c6d581a8064f27f`).
- **v0.1.7 Doc Fix**: Fixed `docs/exact_mir_rc_fix.md:96` (`tightenSubtreeInPlace` ->
  `deriveSubtree` / `deriveSubtreeFromLp` & `tightenInPlace`).
- **v0.1.8 Modules Qualified**:
  - `src/exact_coeff_tighten.zig` (`extremum.exact_coeff_tighten`,
    `milp.Options.exact_coeff_tighten = false`): checked `i128`/`i256` exact-rational
    0–1 coefficient tightening on `<=`/`>=` rows (positive and negative binary
    coefficients, multi-variable sequential tightening, ranged rows, finite-activity
    fail-closed guard), self-contained `CoeffTightenProof.verify`, `Clock.now`
    immutability, and OOM-atomic `tightenInPlace`.
  - `src/exact_heuristic.zig` (`extremum.exact_heuristic`,
    `milp.Options.exact_primal_heuristic = false`, `exact_heuristic_max_depth = 1`):
    deterministic lock-guided exact rounding, constraint-repair diving (with compact
    continuous-only residual LP), deterministic RINS & local-branching polish, dual
    zero-tolerance (`certificate.Sum` + exact `Rational`) `PrimalProof.verify`,
    `Clock.now` immutability, and `1T == 4T` determinism.

## 2. Unit, Tamper, `Clock.now` & Exhaustive OOM Test Suite

Fresh-cache `zig build test --summary all` across all three optimization modes:

| Build Mode | Result | Notes |
|---|---|---|
| `Debug` | `186/186` passed | `0` leaks (`std.testing.allocator`), exhaustive `checkAllAllocationFailures` OOM incl. `n = 65` heap paths |
| `ReleaseSafe` | `186/186` passed | Full safety checks enabled |
| `ReleaseFast` | `186/186` passed | Strict IEEE-754 `@setFloatMode(.strict)` in proof/derivation paths |

Dedicated v0.1.8 test coverage in `src/exact_coeff_tighten_test.zig` (`7` tests) and
`src/exact_heuristic_test.zig` (`9` tests):
- Positive (`a_j > 0`) and negative (`a_j < 0`) 0–1 tightening, `>=` mirrored rows,
  multi-variable sequential tightening, 0–1 general integers, ranged two-sided rows,
  unbounded-activity fail-closed rejection, and redundant-row skip.
- Full field-by-field `CoeffTightenProof.verify` and `PrimalProof.verify` tamper
  negative controls (`rhs`, `terms`, `steps`, `x`, `exact_objective`, `objective`,
  `objective_lower_bound`, source-model mismatch).
- Explicit **1-ULP infeasibility rejection** (1-ULP row violation, 1-ULP bound
  violation, 1-ULP non-integrality, binary out-of-`{0,1}`, non-linear/non-finite
  rejection).
- `Clock.now` mutation matrix (`error.SourceMutated`) verifying zero partial mutation
  on `tightenInPlace` and `exact_heuristic.certify` / `search`.
- Exhaustive `std.testing.checkAllAllocationFailures` OOM across standalone proofs,
  `deriveRow`, `tighten`, `tightenInPlace`, `certify`, `searchModel`, and
  end-to-end `solveMilp` — including `n = 65` (> 64 stack-buffer threshold)
  heap-allocation OOM regression tests verifying zero leaks and zero double-frees.
- Fail-closed `error.InvalidSourceLp` verification for `NaN` / `+Inf` / `-Inf`
  entries in `lp.x` (with and without incumbent), plus `1T == 4T` determinism tests.

## 3. Independent 192-Model Python `fractions.Fraction` Oracle

An independent pure-`fractions.Fraction` oracle (`96` `.minimize` + `96` `.maximize`
MILPs across `6` families: `bigm_vub_mixed`, `lotsizing_mixed`, `mixed_sign_ranged`,
`disj_sched_cont`, `pure_int_comb`, `cap_exp_ulp` — including non-dyadic `3*s >= 1`
1-ULP stress rows, half-infinite continuous slacks, equal-optimum ties, and `4`
infeasible models) verified:

| Oracle Check | Measured Result |
|---|---|
| `Debug == ReleaseSafe == ReleaseFast` SHA-256 | **`b28613f6432479cbcb49d622db40d7f5b5b9be8ad45d6619315a3b2e094d2808`** (bit-identical across all 3 modes) |
| Default-off parity vs frozen `v0.1.7` (`7aae97cb`) | **`1,152 / 1,152` exact (`0` diffs)** across `default`, `presolve`, `cover`, `mir`, `rc_fix`, `mir+rc+rel` |
| Standalone `exact_coeff_tighten` soundness | **`646` proofs**, **`32,008` exact `Fraction` evaluations** (incl. **`23,628` fractional non-integer continuous points** + exact equality-boundary continuous points), **`0` invalid rows** |
| Standalone `exact_heuristic` soundness | **`188` `PrimalProof`s** certified & verified in exact `Fraction` (`direct`: 32, `lock_rounding`: 131, `rins_polish`: 10, `local_branching`: 15), **`0` infeasible points**, `188/188` adversarial `1-ULP` perturbations rejected |
| `1T == 4T` parallel determinism | **`960 / 960` exact (`0` mismatches)** across all 5 v0.1.8 profiles |
| End-to-end exact `Fraction` MILP soundness (`1T`) | **`2,097` solved + `15` explicit fail-closed**, `4` infeasible models, **`0` soundness violations** |

Aggregate `1T` node/stat totals across all `192` oracle models:
- `v017_default`: `189/192` solved (`3` explicit numerical fail-closed), `2,103` nodes
- `v018_heur`: **`192/192` solved (`0` fail-closed)**, `2,178` nodes, `139` heuristic incumbents
- `v018_ct`: `189/192` solved, **`1,731` nodes**, `636` rows tightened
- `v018_ct_heur`: `189/192` solved, **`1,693` nodes**, `636` rows tightened, `131` heuristic incumbents
- `v017_mir_rc_rel`: `190/192` solved, `971` nodes, `94` RC-fixed, `491` MIR cuts
- `v018_all`: **`192/192` solved (`0` fail-closed)**, **`753` nodes (`-64.2%` vs default, `-22.5%` vs `v017_mir_rc_rel`)**, `546` rows tightened, `93` heuristic incumbents, `108` RC-fixed, `353` MIR cuts

## 4. Paired `ReleaseFast` Benchmarks (`zig build bench-v018 -Doptimize=ReleaseFast`)

CPU-only, `aarch64-linux`, 5 repeats per profile (`p50` median + `min..max` range),
every run verified against exact zero-tolerance `milp.feasible(m, x, 0, true)` and
known exact optimum:

| Profile | `p50` (ms) | `min..max` (ms) | Nodes | CT Rows/Steps | Heur | RC Fixed | MIR | Speedup vs Default |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `BigMFac14 default (v0.1.7)` | `376.666` | `376.177..381.257` | `595` | `0/0` | `0` | `0` | `0` | `1.00x` |
| `BigMFac14 exact_coeff_tighten` | **`51.684`** | `51.664..51.768` | **`67`** | **`14/14`** | `0` | `0` | `0` | **`7.29x`** (**`8.88x`** fewer nodes) |
| `BigMFac14 ct + heur` | `69.989` | `69.945..70.070` | `67` | `14/14` | `2` | `0` | `0` | `5.38x` |
| `BigMFac14 ct + heur + rc_fix` | `66.330` | `66.269..66.461` | **`55`** | `14/14` | `2` | **`12`** | `0` | **`5.68x`** (`10.82x` fewer nodes) |
| `BigMLot14 default (v0.1.7)` | `442.453` | `442.067..443.205` | `233` | `0/0` | `0` | `0` | `0` | `1.00x` |
| `BigMLot14 exact_coeff_tighten` | `140.588` | `140.178..140.809` | `43` | **`39/47`** | `0` | `0` | `0` | **`3.15x`** |
| `BigMLot14 ct + heur` | `170.468` | `170.292..170.712` | `37` | `39/47` | `1` | `0` | `0` | `2.60x` |
| `BigMLot14 ct+heur+mir(d2)+rc+rel` | **`124.064`** | `123.918..124.155` | **`19`** | `39/47` | `1` | `0` | `0` | **`3.57x`** (**`12.26x`** fewer nodes) |
| `LotSize16 default (v0.1.7)` | `817.951` | `817.537..819.486` | `351` | `0/0` | `0` | `0` | `0` | `1.00x` |
| `LotSize16 exact_primal_heuristic` | `753.229` | `752.248..753.578` | `351` | `0/0` | `1` | `0` | `0` | `1.09x` |
| `LotSize16 exact_coeff_tighten` | **`295.812`** | `295.423..296.041` | **`83`** | **`29/39`** | `0` | `0` | `0` | **`2.77x`** (`4.23x` fewer nodes) |
| `LotSize16 ct + heur` | **`239.156`** | `238.057..239.556` | **`69`** | `29/39` | `1` | `0` | `0` | **`3.42x`** (`5.09x` fewer nodes) |
| `LotSize16 mir(d2)+rc+rel (v0.1.7)` | `463.542` | `463.428..464.537` | `40` | `0/0` | `0` | `0` | `54` | `1.76x` (v0.1.7 best) |
| `LotSize16 heur+mir(d2)+rc+rel` | `452.993` | `452.739..455.018` | `42` | `0/0` | `1` | **`4`** | `54` | `1.81x` (unlocks root RC fix!) |
| `LotSize16 ct+heur+rc+rel` | **`150.243`** | `150.130..151.339` | **`25`** | `29/39` | `1` | `0` | `0` | **`5.44x`** (**`3.09x`** vs v0.1.7 best, **`14.04x`** fewer nodes) |
| `GAP3x10 default (v0.1.7)` | `421.591` | `421.094..423.584` | `285` | `0/0` | `0` | `0` | `0` | `1.00x` |
| `GAP3x10 exact_rc_fix (v0.1.7)` | `249.372` | `249.107..249.408` | `172` | `0/0` | `0` | `29` | `0` | `1.69x` |
| `GAP3x10 exact_primal_heuristic` | `407.675` | `407.308..407.801` | `285` | `0/0` | `1` | `0` | `0` | `1.03x` |
| `GAP3x10 heur + exact_rc_fix` | **`220.956`** | `220.805..221.060` | **`168`** | `0/0` | `1` | `13` | `0` | **`1.91x`** (beats v0.1.7 `rc_fix`) |
| `ContDag16 default (4*H big-M)` | `83.139` | `83.117..83.959` | `45` | `0/0` | `0` | `0` | `0` | `1.00x` |
| `ContDag16 exact_coeff_tighten` | `81.994` | `81.940..82.067` | `43` | `14/14` | `0` | `0` | `0` | `1.01x` (mild win) |
| `ContDag16 pre+ct+mir+rel` | `95.589` | `95.553..95.773` | `29` | `14/14` | `0` | `0` | `13` | `0.87x` (fewer nodes, LP/cut overhead) |
| `DagSched16 default (v0.1.7)` | `879.757` | `879.259..885.913` | `377` | `0/0` | `0` | `0` | `0` | `1.00x` |
| `DagSched16 pre+mir+rc+rel (v0.1.7)` | **`281.451`** | `280.998..281.822` | **`77`** | `0/0` | `0` | `0` | `14` | `3.13x` (v0.1.7 best) |
| `DagSched16 pre+ct+mir+rc+rel` | `302.935` | `301.825..302.999` | `101` | `14/14` | `0` | `0` | `13` | `2.90x` (**slower than v0.1.7 best**: 1 fewer MIR cut) |
| `DagSched16 pre+ct+heur+mir+rc+rel` | `314.786` | `314.706..315.204` | `104` | `14/14` | `1` | `0` | `13` | `2.79x` (honest slower case) |
| `RcPack22 default (v0.1.7)` | `49.824` | `49.820..50.162` | `111` | `0/0` | `0` | `0` | `0` | `1.00x` |
| `RcPack22 heur+rc+cover+mir` | **`45.670`** | `45.557..45.978` | **`17`** | `0/0` | `1` | **`15`** | `5` | **`1.09x`** (**`6.53x`** fewer nodes) |
| `CapExp14 default (v0.1.7)` | `13.782` | `13.773..13.947` | `21` | `0/0` | `0` | `0` | `0` | `1.00x` |
| `CapExp14 heur + rc_fix + mir` | `36.447` | `36.422..36.574` | `10` | `0/0` | `1` | **`6`** | `5` | `0.38x` (**slower**: tiny base time, despite `2.10x` fewer nodes + 6 RC fixes) |
| `K8 default (v0.1.7)` | `374.522` | `374.233..377.544` | `91` | `0/0` | `0` | `0` | `0` | `1.00x` |
| `K8 exact_coeff_tighten` | `381.012` | `380.485..381.563` | `91` | `0/0` | `0` | `0` | `0` | `0.98x` (neutral: no loose 0–1 rows) |
| `K8 exact_primal_heuristic` | **`337.161`** | `334.023..339.399` | `91` | `0/0` | `1` | `0` | `0` | **`1.11x`** |

### Honest Analysis of Wins & Tradeoffs

- **Where `exact_coeff_tighten` shines**: Loose big-M and flow-cover mixed-integer
  formulations (`BigMFac14`: **7.29x**, `595 -> 67` nodes; `BigMLot14`: **3.15x**
  standalone / **3.57x** combined; standard v0.1.7 `LotSize16`: **2.77x** standalone
  and **5.44x** combined `ct+heur+rc+rel`, beating v0.1.7's best `mir(d2)+rc+rel`
  by **3.09x** while adding **zero** extra LP rows!).
- **Where `exact_primal_heuristic` shines**: Unlocking root `exact_rc_fix` on
  incumbent-absent models (`LotSize16 heur+mir+rc+rel`: `0 -> 4` RC fixes;
  `CapExp14`: `0 -> 6` RC fixes; `BigMFac14 ct+heur+rc_fix`: `12` RC fixes, `55`
  nodes), improving `GAP3x10` beyond v0.1.7's `exact_rc_fix` (`249.372 ->
  220.956 ms`), speeding up `LotSize16 ct -> ct+heur` (`295.812 -> 239.156 ms`,
  `83 -> 69` nodes), and improving `K8` (`374.522 -> 337.161 ms`).
- **Honest neutral / slower cases**:
  - On `DagSched16`, adding `exact_coeff_tighten` on top of `pre+mir+rc+rel`
    tightens all `14` disjunctive big-M rows, which changes one downstream MIR cut
    (`14 -> 13` MIR cuts) and shifts `.reliability` tie-breaking (`77 -> 101`
    nodes, `281.451 -> 302.935 ms`).
  - On tiny-tree models (`CapExp14`, `13.782 ms` baseline), root heuristic + exact
    RC-fix + MIR cuts nodes in half (`21 -> 10`) and unlocks `6` RC fixes, but the
    fixed root work costs `+22.7 ms`.
  - On `K8`, `exact_coeff_tighten` finds `0` loose 0–1 rows (`+1.7%` neutral
    inspection overhead).
