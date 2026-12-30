# Extremum v0.1.4 Qualification & Verification Record

Platform: Linux aarch64 (CPU-only; no GPU execution).
Toolchain: pure Zig `0.16.0` (`/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig`),
zero external dependencies, zero C ABI.
Baseline commit: published v0.1.3 (`806b7d6b6008d1d065a22e534aad3531ecf524bb`).

## Scope Qualified in v0.1.4

1. **Checked exact-rational LP dual bound & Farkas infeasibility certification**
   (`src/rational_dual.zig`, exported as `extremum.rational_dual`), built directly
   on `src/rational_basis.zig` with opt-in MILP integration
   (`milp.Options.exact_dual_bound: bool = false`).
2. **Bounded multi-round root exact-GMI** (`milp.Options.exact_gmi_max_rounds:
   usize = 1`, keeping `exact_gmi: bool = false` default-off), stopping cleanly
   on no violated cuts, LP infeasibility, integrality, or round/cut/time/node
   budgets while preserving strict original-`P_I` validity, atomic staging,
   post-callback `c.matches(m)`, and zero-tolerance original-source incumbents.
3. **v0.1.3 non-blocking nit repairs**:
   - `src/exact_gmi.zig`: `Stats.peak_payload_bytes` now accounts for
     `pending_bytes + pending.capacity * @sizeOf(model.Row)` immediately after
     `compile` returns (including proofs that subsequently hit `no_violation`).
   - `docs/rational_basis.md`: updated historical provenance paragraph to
     reflect `exact_gmi` (v0.1.3+) and `rational_dual` (v0.1.4+).
4. **Trusted kernel invariance**: `src/certificate.zig` remains byte-identical
   to `806b7d6b` (`329` lines, `std`-only, SHA-256
   `e6a37190b574c90f1937bec2c232c621dd68ddba036995639c6d581a8064f27f`).

## Verification Gates Executed

### 1. Core Test Suite (Fresh Explicit Caches, Three Optimization Modes)

- `zig build test` in `Debug`, `ReleaseSafe`, and `ReleaseFast`:
  **131/131 passed** in all three modes (`std.testing.allocator`, zero leaks),
  covering:
  - Exhaustive `std.testing.checkAllAllocationFailures` OOM tests across all
    public `rational_dual` dual-bound and Farkas entry points, MILP
    `exact_dual_bound = true`, bounded multi-round `exact_gmi_max_rounds = 3`,
    and all existing v0.1.3 OOM paths.
  - `Clock.now` source-mutation controls across all 12 `Model` mutation classes
    (`var_lower`, `var_upper`, `var_cost`, `var_kind`, `row_lower`, `row_upper`,
    `row_coeff`, `row_add`, `obj_offset`, `obj_sense`, `add_quad`, `add_cone`)
    x 2 modes (dual/Farkas) x 3 observation points (0, 1, 2), plus mutation
    checks on `certifyBasis`, `certifyLp`, `certifyBoundInfeasibility`,
    `certifyFarkasFromBasisRow`, and `certifyInfeasibleLp`.
  - Negative controls: forged dual signs, unbounded nonzero reduced costs,
    tampered `DualBound` / `FarkasCertificate` fields (including 1-ULP inward
    rounding), `i128` overflow and `minInt(i128)`, unrepresentable dyadics
    (`1e-40`), `NaN`/`Inf`, singular/stale/dimension-limited bases, quadratic
    and SOCP models (pre- and post-certification), and unbounded `.lp`/`.mps`
    models.
  - `Stats.peak_payload_bytes` staged-row `no_violation` regression test.
- `zig fmt --check build.zig src bench examples`: **PASS**.

### 2. Independent Python `fractions.Fraction` Oracle (200-Model Corpus)

Compiled identical 200-model driver (100 mixed-bound LPs + 100 mixed-integer
MILPs) against both published v0.1.3 (`806b7d6b`) and candidate v0.1.4 across
`Debug`, `ReleaseSafe`, and `ReleaseFast`, and verified every raw binary64 hex
and `i128` rational output independently in Python `fractions.Fraction`:

- Cross-mode byte identity (`Debug == ReleaseSafe == ReleaseFast`): **PASS**
  (JSONL SHA-256
  `2bb4c96a55623f49de8b1eebe505e1357a124caf0876701ad46f218b3d5ff958`).
- Exact LP `DualBound` certificates independently verified: **29/29**
  (fail-closed: `0`; tight outward rounding verified for both `.minimize` and
  `.maximize` senses).
- Exact LP `FarkasCertificate` proofs independently verified: **59/59**
  (fail-closed: `0`; covers `.linear`, `.variable_bound`, and
  `.constraint_bound`).
- Multi-round root exact-GMI cuts independently verified across **all 4 rounds**
  `[1, 2, 3, 4]`: **48** cuts checked against **100/100** exhaustively
  enumerated bounded integer-fiber models (**520** exact vertices, **313**
  vertex-cut checks, **0 invalid cuts**).
- Default-off bit-for-bit parity vs published v0.1.3 (`806b7d6b`):
  **300/300** profile runs (`off_1t_cuts`, `off_4t_cuts`, `off_1t_nocuts`),
  **0 diffs** across status, objective bits, bound bits, primal vector bits,
  nodes, and cuts.
- Parallel `1T`/`4T` parity on v0.1.4: **400/400** pairs, **0 mismatches**.
- MILP profile verification (1,000 profile runs total across 10 profiles):
  **953** independently verified results, **47** explicit fail-closed errors
  (retained honestly as fail-closed limitations, not counted as solved):
  - `off_1t_nocuts`: 88/100 verified, 12 explicit fail-closed (`9`
    `IntegralRelaxationNumericalFailure`, `3` `UncertifiedRelaxationBound`).
  - `dual_1t_nocuts` (`exact_dual_bound = true`): **94/100** verified, 6
    explicit fail-closed (`6` `IntegralRelaxationNumericalFailure`, **0**
    `UncertifiedRelaxationBound`) — **6 recoveries, 0 regressions**.
  - `both_1t_cuts` / `both_4t_cuts` (`exact_gmi = true, exact_gmi_max_rounds = 4,
    exact_dual_bound = true`): **100/100** verified, **0 failures**.
  - Multi-round GMI (`gmi1` -> `gmi4` on 95 solved models): total relaxation
    nodes **121 -> 99**, **0 regressions**.

### 3. Public Consumers & Static CLI Verification

- All three public examples (`example-rational-basis`, `example-exact-gmi`,
  `example-rational-dual`) pass in `Debug`, `ReleaseSafe`, and `ReleaseFast`.
- Installed `ReleaseSafe` CLI (`zig-out/bin/extremum`): statically linked
  aarch64 ELF with **no dynamic section**; `--version` reports `0.1.4`;
  `solve` passes `linear.mps` (`-10`, verified), `knapsack.lp` (`9`, bound `9`),
  `infeasible.lp` (verified), `unbounded.lp` (verified), and all 5 usage/error
  negative controls.

### 4. Paired Performance Measurements (`ReleaseFast`, CPU-only)

#### Process-Isolated K8 Comparison: Published v0.1.3 (`806b7d6b`) vs v0.1.4

Five alternating-order process-isolated runs per thread option (warmups
excluded; shared host CPU, no exclusivity claim):

| Thread option | Published v0.1.3 off p50 (min..max) | v0.1.4 off p50 (min..max) | Published v0.1.3 on p50 (min..max) | v0.1.4 on (`1r`) p50 (min..max) | Nodes / Cuts (off -> on) | Requested heap peak (off -> on) |
|---|---:|---:|---:|---:|---|---|
| `threads=1` | 384.457 ms (380.891..386.389) | 379.029 ms (375.750..385.866) | 25.857 ms (25.815..26.036) | **19.830 ms** (19.796..19.890) | 91 / 0 -> 1 / 8 | 2,593,136 B -> 359,552 B |
| `threads=4` | 287.449 ms (286.965..288.930) | 285.896 ms (285.371..290.862) | 25.917 ms (25.867..26.053) | **19.806 ms** (19.791..19.829) | 91 / 0 -> 1 / 8 | 2,593,136 B -> 359,552 B |

Note: v0.1.4 `exact_gmi = true` runs `exact_gmi_max_rounds = 1` by default,
avoiding v0.1.3's redundant second root separation pass (`25.857 -> 19.830 ms`
on K8).

#### Paired v0.1.4 Suite (`zig build bench-v014 -Doptimize=ReleaseFast`, 5 repeats)

Includes improvements, neutral/slower profiles, and explicit fail-closed counts:

| Profile | p50 ms (min..max) | Nodes | Cuts (GMI rounds/admitted) | Exact dual / Farkas ok | Dual fail-closed | Honest note |
|---|---:|---:|---|---:|---:|---|
| `K8 default (off)` | 371.551 (371.240..372.501) | 91 | 0 (0 / 0) | 0 / 0 | 0 | Baseline |
| `K8 exact_gmi=1r` | 19.491 (19.469..19.594) | 1 | 8 (1 / 8) | 0 / 0 | 0 | 19.06x faster than off |
| `K8 exact_gmi=3r` | 25.225 (25.150..25.326) | 1 | 8 (2 / 8) | 0 / 0 | 0 | Slower than 1r (2nd round checks & finds 0 cuts) |
| `K8 exact_dual only` | 408.633 (408.355..409.407) | 91 | 0 (0 / 0) | 64 / 27 | 0 | **1.10x slower** than off (neutral bound, per-node exact cert cost) |
| `K8 exact_gmi=1r+dual` | 19.978 (19.928..20.124) | 1 | 8 (1 / 8) | 1 / 0 | 0 | +0.49 ms overhead over `1r` |
| `Tri14 default (off)` | 0.578 (0.571..0.633) | 7 | 0 (0 / 0) | 0 / 0 | 0 | Rank-2 steep triangle baseline |
| `Tri14 exact_gmi=1r` | 0.378 (0.376..0.392) | 3 | 1 (1 / 1) | 0 / 0 | 0 | Partial root tightening |
| `Tri14 exact_gmi=4r` | **0.232** (0.231..0.236) | **1** | 2 (2 / 2) | 0 / 0 | 0 | Closed at root in 2 exact rounds (2.49x vs off) |
| `Tri14 gmi=4r+dual` | 0.240 (0.239..0.255) | 1 | 2 (2 / 2) | 1 / 0 | 0 | Verified exact dual + multi-round GMI |
| `Sched4 default (off)` | 22.719 (22.688..23.003) | 69 | 0 (0 / 0) | 0 / 0 | 0 | Scheduling baseline |
| `Sched4 exact_gmi=1r` | 31.195 (31.169..31.345) | 67 | 6 (1 / 6) | 0 / 0 | 0 | **1.37x slower** (cut LP cost > 2-node savings) |
| `Sched4 exact_gmi=3r` | 40.021 (40.010..40.125) | 63 | 15 (3 / 15) | 0 / 0 | 0 | **1.76x slower** (15 cuts enlarge node LPs) |
| `Sched4 exact_dual only` | 26.808 (26.792..27.071) | 69 | 0 (0 / 0) | 67 / 2 | 0 | **1.18x slower** (all 69 nodes certified) |
| `RecoveryBranch` | off: `IntegralRelaxationNumericalFailure` -> `exact_dual`: **0.289 ms** | 3 | 0 | 3 / 0 | 0 | Exact `11/5` dual prunes non-dyadic equality branch |

- Micro-benchmark (`ReleaseFast`):
  - `1000x certifyLp(1/9)`: **3.284 us/call** (`1000/1000` certified)
  - `1000x certifyFarkas(eq)`: **4.858 us/call** (`1000/1000` certified)
- Explicit fail-closed negative-control suite (`5` adversarial inputs: `i128`
  overflow, unrepresentable dyadic `1e-40`, unbounded reduced cost, invalid dual
  sign, quadratic model): **`attempted=5, certified=0`** (`rej_source=1,
  rej_domain=2, rej_unbounded=1, rej_invalid=1`).

## Known Limitations

- Checked `i128` arithmetic has no arbitrary-precision fallback and fails closed
  on extreme exponents or determinant overflow (`max_structural` defaults to 128).
- Enabling `exact_dual_bound = true` or multi-round root `exact_gmi` adds
  per-node / per-round CPU overhead and can be slower on instances where
  floating duals or 1-round cuts already suffice (e.g. `Sched4`, `K8 exact_dual only`).
- Zero-tolerance source feasibility is never weakened: MILP instances whose
  unique optimal point requires a non-dyadic continuous value on a tight
  equality constraint still fail closed with `IntegralRelaxationNumericalFailure`.
- Per-node exact certificates do not constitute a complete replayable global
  branch-and-cut proof trace.
