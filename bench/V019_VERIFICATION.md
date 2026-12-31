# Extremum v0.1.9 Qualification & Benchmark Report

## 1. Scope Verified

- **Baseline**: Published Extremum v0.1.8 commit `306ecb002e4443b8e178e1956a95366acf6eb469`
  (with prior frozen snapshots `/nav_env/Temp/extremum-v017-frozen-20261231` and
  `/nav_env/Temp/extremum-v018-v2-frozen-20261231` preserved 100% untouched).
- **Toolchain & Dependency Discipline**: Pure Zig `0.16.0`
  (`/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig`), `.dependencies = .{}` in
  `build.zig.zon`, zero `@cImport` / `linkLibC` / `extern` / `export fn`, CPU-only
  (`0` GPU runs), and trusted kernel `src/certificate.zig` byte-identical at `329`
  lines (`SHA-256 e6a37190b574c90f1937bec2c232c621dd68ddba036995639c6d581a8064f27f`).
- **v0.1.9 Modules Qualified**:
  - `src/exact_conflict.zig` (`extremum.exact_conflict`,
    `milp.Options.exact_conflict_clique = false`): checked `i128`/`i256` exact-rational
    0–1 conflict & implication graph (`EdgeOrigin.row` + `EdgeOrigin.probe`),
    self-contained `UnaryFixProof`, `ConflictEdgeProof`, `ConflictGraph`, and
    `CliqueProof` (`|Q| >= 3`), deterministic Bron-Kerbosch + greedy clique cut
    separation, and zero-tolerance node implication propagation (`propagateNode`).
  - `src/exact_implied_bounds.zig` (`extremum.exact_implied_bounds`,
    `milp.Options.exact_implied_bounds = false`): checked `i128`/`i256` exact-rational
    binary-conditional variable/implied bounds (`BoundDir.upper` & `BoundDir.lower`),
    primitive integer LCM/GCD clearing (`gcd == 1`) with lossless binary64 round-trip,
    self-contained `ImpliedBoundProof` & `ImpliedBoundTable`, disaggregated VUB/VLB
    cut separation, and global/node bound propagation (`applyGlobalBounds`,
    `propagateNode`).

## 2. Unit, Tamper, `n = 65` OOM, `NaN` LP & `Clock.now` Test Suite

Fresh-cache `zig build test --summary all` across all three optimization modes:

| Build Mode | Result | Notes |
|---|---|---|
| `Debug` | `200/200` passed | `0` leaks (`std.testing.allocator`), exhaustive `n = 65` `checkAllAllocationFailures` OOM |
| `ReleaseSafe` | `200/200` passed | Full safety checks enabled |
| `ReleaseFast` | `200/200` passed | Strict IEEE-754 `@setFloatMode(.strict)` in proof/derivation paths |

Dedicated v0.1.9 test coverage in `src/exact_conflict_test.zig` (`7` tests) and
`src/exact_implied_bounds_test.zig` (`7` tests):
- Row lower-activity conflicts, complemented literals, unary fixings, multi-row
  FBBT probing implication edges (`origin = .probe`) with exact step-by-step replay,
  disaggregated multi-commodity VUBs, VLBs, non-dyadic `1/3` primitive integer
  scaling (`3*s - 2*y <= 1`), outward continuous node rounding, and unbounded-activity
  fail-closed rejection.
- Comprehensive tamper negative controls on `CliqueProof.verify`,
  `ConflictEdgeProof.verify`, and `ImpliedBoundProof.verify`.
- Upfront `NaN` / `+Inf` / `-Inf` `lp.x` rejection (`error.InvalidSourceLp`) and
  `Clock.now` source-mutation rejection (`error.SourceMutated`) with zero partial
  mutation.
- Upfront **`n = 65` (`> 64` stack threshold) `std.testing.checkAllAllocationFailures`
  OOM tests** in both `exact_conflict_test.zig` and `exact_implied_bounds_test.zig`
  exercising `buildGraph`, `buildCliqueProof`, `deriveRelation`, `buildTable`,
  `separateWithGraph`, `separateWithTable`, and `propagateNode`.

## 3. Independent 192-Model Python `fractions.Fraction` Oracle

An independent pure-`fractions.Fraction` oracle (`96` `.minimize` + `96` `.maximize`
MILPs across `6` families: `conflict_clique_mixed`, `probe_implication`,
`net_design_vub`, `nondyadic_implied`, `lotsizing_v019`, `gap_sos1_conflict` —
including non-dyadic continuous rationals, multi-row probing chains, half-infinite
slacks, and `4` infeasible models) verified:

| Oracle Check | Measured Result |
|---|---|
| `Debug == ReleaseSafe == ReleaseFast` SHA-256 | **`a2cb930af46848ac9629a831f9d007d0e54f282058ae87a16a3337819da289a3`** (bit-identical across all 3 modes) |
| Default-off parity vs frozen `v0.1.8-v2` (`306ecb00`) | **`1,152 / 1,152` exact (`0` diffs)** across `default`, `presolve`, `ct`, `heur`, `ct+heur+rc`, `mir+rc+rel` |
| `1T == 4T` parallel determinism | **`960 / 960` exact (`0` mismatches)** across all 5 v0.1.9 profiles |
| Standalone `exact_conflict` soundness | **`1,203` edges** (`1,002` `.row` + `201` `.probe`), **`4` unaries**, **`140` clique cuts**, **`55,699` exact `Fraction` evaluations**, **`0` violations** |
| Standalone `exact_implied_bounds` soundness | **`2,974` proofs**, **`107,236` exact `Fraction` evaluations** (incl. **`71,737` fractional non-integer continuous points**), **`0` violations** |
| End-to-end exact `Fraction` MILP soundness (`1T`) | **`2,099` solved + `13` explicit fail-closed**, `4` infeasible models, **`0` soundness violations** |

Aggregate `1T` node/stat totals across all `192` oracle models:
- `v018_default`: `183/192` solved (`9` explicit numerical fail-closed), `1,389` nodes
- `v018_ct`: `191/192` solved, `1,265` nodes
- `v019_ib`: **`192/192` solved (`0` fail-closed)**, **`904` nodes**, `176` IB cuts, `1,087` propagated bounds/cutoffs
- `v018_mir_rc_rel`: `191/192` solved, `760` nodes
- `v019_cg`: `191/192` solved, **`697` nodes (`2.0x` fewer than default)**, `86` clique cuts, `153` propagated fixings/cutoffs
- `v019_cg_ib`: **`192/192` solved (`0` fail-closed)**, **`592` nodes**
- `v019_all`: **`192/192` solved (`0` fail-closed)**, **`406` nodes (`3.42x` fewer than default, `1.87x` fewer than `v018_mir_rc_rel`)**

## 4. Paired `ReleaseFast` Benchmarks (`zig build bench-v019 -Doptimize=ReleaseFast`)

CPU-only, `aarch64-linux`, 5 repeats per profile (`p50` median + `min..max` range),
every run verified against zero-tolerance `milp.feasible(m, x, 0, true)` and exact
optimum agreement:

| Profile | `p50` (ms) | `min..max` (ms) | Nodes | `cg` (edges/cuts/prop) | `ib` (rels/cuts/prop) | Speedup vs Default |
|---|---:|---:|---:|---:|---:|---:|
| `MaxIndSet24 default (v0.1.8)` | `1058.762` | `1016.007..1149.502` | `231` | `0/0/0` | `0/0/0` | `1.00x` |
| `MaxIndSet24 exact_conflict_clique` | **`64.107`** | `62.404..75.549` | **`7`** | **`72/14/19`** | `0/0/0` | **`16.52x`** (**`33.0x`** fewer nodes) |
| `MaxIndSet24 cg + heur + rc_fix` | `73.449` | `70.742..78.917` | `8` | `72/14/16` | `0/0/0` | **`14.41x`** |
| `ConfPack20 default (v0.1.8)` | `1124.772` | `1124.307..1214.428` | `755` | `0/0/0` | `0/0/0` | `1.00x` |
| `ConfPack20 exact_conflict_clique` | `943.087` | `942.536..948.287` | `639` | `46/0/570` | `0/0/0` | **`1.19x`** (`570` node propagations) |
| `ConfPack20 cg + cover + rc_fix` | **`398.467`** | `397.740..399.276` | **`195`** | `46/0/243` | `0/0/0` | **`2.82x`** (`3.87x` fewer nodes) |
| `NetDes24 default (v0.1.8)` | `451.141` | `443.751..463.930` | `243` | `0/0/0` | `0/0/0` | `1.00x` |
| `NetDes24 exact_coeff_tighten (v0.1.8)` | `456.580` | `452.463..460.223` | `243` | `0/0/0` | `0/0/0` | `0.99x` (`ct` cannot tighten aggregate rows!) |
| `NetDes24 exact_implied_bounds` | **`343.688`** | `342.646..343.867` | **`135`** | `0/0/0` | **`48/17/268`** | **`1.31x`** (**`1.80x`** fewer nodes vs `ct`!) |
| `NetDes24 ib + cg + ct` | `349.823` | `344.394..356.533` | `135` | `0/0/0` | `48/17/268` | **`1.29x`** |
| `BigMFac14 default (v0.1.8)` | `381.893` | `379.816..385.658` | `595` | `0/0/0` | `0/0/0` | `1.00x` |
| `BigMFac14 exact_coeff_tighten (v0.1.8)` | **`51.780`** | `51.716..51.991` | `67` | `0/0/0` | `0/0/0` | `7.38x` (v0.1.8 best) |
| `BigMFac14 exact_implied_bounds` | **`94.801`** | `94.508..95.296` | **`95`** | `0/0/0` | **`14/12/47`** | **`4.03x`** (`6.26x` fewer nodes) |
| `BigMFac14 ct + exact_implied_bounds` | `52.642` | `52.475..52.677` | `67` | `0/0/0` | `14/0/33` | **`7.25x`** |
| `LotSize16 default (v0.1.8)` | `822.625` | `818.222..823.011` | `351` | `0/0/0` | `0/0/0` | `1.00x` |
| `LotSize16 exact_implied_bounds` | **`219.329`** | `218.434..220.455` | **`51`** | `0/0/0` | **`32/16/51`** | **`3.75x`** (**`6.88x`** fewer nodes standalone!) |
| `LotSize16 ct+heur+rc+rel (v0.1.8)` | **`150.931`** | `150.325..152.295` | `25` | `0/0/0` | `0/0/0` | `5.45x` |
| `LotSize16 ib+ct+heur+rc+rel` | `155.684` | `155.534..155.996` | `25` | `0/0/0` | `32/0/24` | **`5.28x`** |
| `GAP3x10 default (v0.1.8)` | `425.733` | `422.708..429.368` | `285` | `0/0/0` | `0/0/0` | `1.00x` |
| `GAP3x10 exact_conflict_clique` | `429.580` | `429.076..557.625` | `347` | `30/0/307` | `0/0/0` | `0.99x` (neutral/slower: SOS1 already in LP) |
| `GAP3x10 cg + exact_rc_fix` | **`274.211`** | `269.676..389.557` | `196` | `30/0/152` | `0/0/0` | **`1.55x`** |
| `GAP3x10 exact_implied_bounds` | `434.185` | `433.348..440.787` | `347` | `0/0/0` | `60/0/307` | `0.98x` (honest neutral/slower) |
| `K8 default (v0.1.8)` | `374.530` | `373.238..377.197` | `87` | `0/0/0` | `0/0/0` | `1.00x` |
| `K8 exact_conflict_clique` | **`313.171`** | `310.039..453.094` | **`71`** | **`73/0/161`** | `0/0/0` | **`1.20x`** (`161` node propagations) |
| `K8 exact_implied_bounds` | `503.173` | `500.694..504.359` | `89` | `0/0/0` | `208/7/424` | `0.74x` (**honest slower case**: `208` topological relations + `7` cuts enlarge LPs) |

### Honest Analysis of Wins & Tradeoffs

- **Where `exact_conflict_clique` wins strongly**:
  - Pairwise conflict / independent-set / set-packing formulations (`MaxIndSet24`:
    **`16.52x`**, `1058.762 -> 64.107 ms`, `231 -> 7` nodes via `14` conflict-clique
    cuts + `19` node propagations; `ConfPack20`: **`1.19x`** standalone via `570`
    node propagations, **`2.82x`** combined `cg+cover+rc_fix`; `K8`: **`1.20x`**,
    `374.530 -> 313.171 ms`, `87 -> 71` nodes via `73` conflict edges & `161` node
    propagations).
- **Where `exact_implied_bounds` wins strongly (beyond v0.1.8 `exact_coeff_tighten`!)**:
  - Multi-commodity network design (`NetDes24`), where aggregate capacity rows
    `sum_c q_{i,c} <= (sum_c u_{i,c}) * y_i` are already row-tight so v0.1.8
    `exact_coeff_tighten` tightens **`0` rows** (`456.580 ms`, `243` nodes), whereas
    `exact_implied_bounds` disaggregates all **`48` exact VUB relations**, separates
    `17` violated VUB cuts, propagates `268` node bounds, and cuts nodes `243 -> 135`
    (`451.141 -> 343.688 ms`, **`1.31x`**).
  - Standard `LotSize16` standalone (`822.625 -> 219.329 ms`, **`3.75x`**, `351 -> 51`
    nodes — faster than standalone `exact_coeff_tighten` in v0.1.8!) and `BigMFac14`
    (`381.893 -> 94.801 ms`, **`4.03x`**, `595 -> 95` nodes).
- **Honest neutral / slower cases**:
  - On `GAP3x10`, the 3-agent SOS1 assignment rows (`x_{0,j} + x_{1,j} + x_{2,j} = 1`)
    already express the full 3-cliques in the LP, so `exact_conflict_clique` (`429.580 ms`)
    and `exact_implied_bounds` (`434.185 ms`) add `0` cuts while node propagation
    slightly shifts `.most_fractional` strong-branching order (`285 -> 347` nodes,
    `~1-2%` slower than `425.733 ms` default).
  - On `K8`, `exact_implied_bounds` derives `208` topological level relations and
    adds `7` root cuts without reducing tree size (`87 -> 89` nodes, `374.530 ->
    503.173 ms`, `0.74x`), whereas `exact_conflict_clique` improves `K8` by `1.20x`.
