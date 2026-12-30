# Final independent MILP audit: frozen corrective v0.1.1

## Assessment

**No remaining accepted wrong status, incumbent, objective bound, or optimality gap was found in the frozen corrective source.** The original published MILP defects were independently reproduced first, then independently rechecked against the frozen correction. Within the examined scope there is no concrete safety blocker to publishing this frozen patch. This is a bounded empirical/mathematical audit, not a complete solver proof or release decision.

Frozen source: `/nav_env/Temp/extremum-v011-frozen-parent-20261230`.
All 27 manifest entries verified before and after testing. `SOURCE_MANIFEST.sha256` hash remained:
`e502be4a117bcb58b4732a6aae08aa1955aedf9bc17e9e90c0a1bc4657541cac`.

No live in-flight extremum source was inspected for the corrective review. No repository edits, commits, pushes, or GPU use. All audit artifacts are in `/nav_env/Temp/extremum-certificate-audit`.

## Independent corpus and validation

The oracle generator (`generate_milp_corpus.py`) uses exact Python Fraction arithmetic and integer enumeration, not the library's feasibility checker:

- 60 six-variable binary programs.
- 40 four-variable bounded-integer programs, including negative bounds and ranged/equality rows.
- 20 mixed programs: enumerate three bounded integers and solve the remaining continuous variable's exact feasible interval and endpoint objective.
- 16 dyadic near-integer row/bound cases.
- 8 crafted cancellation, near-integer equality, NaN, and termination cases.

Total: **144 models**, evaluated in **1,116 calls per build mode**. Full searches cover cuts on/off, threads 1/4, strong branching and pump defaults. Additional runs cover node budgets 1/3/5/9, depth-diving queue order, and a dedicated limit case with budgets 1/3/5/7/9.

Results in **Debug, ReleaseSafe, and ReleaseFast**, identical across modes:

- 1,098 results: 774 optimal, 74 infeasible, 250 node_limit.
- 18 explicit fail-closed errors.
- **Zero exact-oracle safety violations.**
- All 892 finite incumbents in each mode have exact integer membership and zero-tolerance source feasibility; reported objective upper bounds never fall below exact source cost.
- Every accepted optimal result has a finite rigorous bound no greater than the independently recomputed exact optimum and an exact reported upper-minus-lower gap <= the supplied 1e-7 tolerance.
- Every node-limit bound is <= the exact optimum where finite and <= the incumbent; budgets are not exceeded.
- **538 paired 1T/4T profiles per mode**, including errors, have zero differences in status/objective/bound/nodes/cuts/point or error category.

Driver execution itself passes 2/2 tests; the external Fraction checker supplies the result validation. Files: `milp_cases.json`, `milp_cases.zig`, `milp_corpus_driver.zig`, `check_milp_v011.py`; logs and checked JSON use the `v011-corpus-{debug,safe,fast}` prefix.

### Explicit fail-closed limitations

The 18 errors per mode are not claimed as successful solves:

- `IntegralRelaxationNumericalFailure`: mixed-6 (2 profiles), mixed-16 (4), mixed-19 (4), near-row-3--1 (2).
- `UncertifiedSolution`: row-cancellation-infeasible (4).
- `NumericOverflow`: extreme NaN-row model with cuts enabled (2).

The mixed/near-row examples require stricter source-primal representation/certification than their floating relaxation provides. The cancellation/overflow examples exercise severe scaling. These are documented fail-closed limitations, not accepted wrong statuses. In particular, the extreme NaN-row model solves correctly with cuts disabled and explicitly fails NumericOverflow with cuts enabled.

## Original published defects and corrective checks

The immutable v0.1.0 archive is `milp-published`, commit `6fa047f7bb2f32d6e5ee071d77255ca11f1a1b48`. Published corpus results had concrete errors, not merely tolerance-close differences:

1. **Invalid binary cover:** x0 fixed 1, binary x1/x2, costs [0,-1,-1], row 1e16*x0+3*x1+3*x2<=10000000000000006. Exact optimum -2 at [1,1,1]; published cuts enabled returned optimal -1 after rounding the cover sum upward to ...008. Frozen cuts on/off both return -2.
2. **NaN-masked row:** bounded integers [x0,x1,x2]=[2,0..1,2], costs [0,1,0], row 1e308*x0+2^27*x1-1e308*x2>=1. Exact optimum 1; published cuts disabled accepted [2,0,2], objective 0, because Inf-Inf became NaN. Frozen strict feasibility rejects this point and cuts disabled returns 1; cuts enabled fails explicitly.
3. **Objective cancellation:** fixed integer x=[1,1,1], costs [1e16,1,-1e16], exact objective 1. Published reported 0. Frozen reports 1. Two fixed integers [2,2] with costs [1e308,-1e308] have exact objective 0; published NaN objective led to false infeasible. Frozen returns optimal 0.
4. **False integer unboundedness:** integer x in [0,1], continuous z>=0, objective -z, equality 2^27*x=1. The integer problem is infeasible; published returned unbounded with x=2^-27. Frozen returns infeasible for cuts on/off and threads 1/4. A genuinely integer-unbounded one-variable model still returns unbounded with an exact integer base.
5. **Dropped tiny cut coefficients:** integer x in [0,1], z in [0,2^41], objective -x+(3*2^-43)z, row x-2^-42*z<=1/2. Exact optimum -1/4 at [1,2^41]; published cuts returned 0 by dropping the z coefficients from valid GMI/MIR inequalities. Frozen both cuts settings return -1/4. Independent positive-continuous analogue, objective x+(3*2^-43)z and row x+2^-42*z>=1/2, has optimum 3/4 at [0,2^41]; frozen retains it.
6. **Node-limit bound excludes incumbent:** binary costs [-1,-2], row x+2y<=2.25, cuts off/diving on/max_nodes=5/strong_candidates=0/pump_iterations=0. Published returned node_limit with incumbent -2 but bound -1. Frozen closes the search or reports a valid bound <=-2, and never exceeds the budget.

`v011_minimal_driver.zig`: 3/3 independent grouped tests pass in all three modes. It includes all the critical cases above and both signs/types of tiny cut coefficients. Original published repro files and logs remain available; their expected-rejection/expected-optimum tests intentionally fail on v0.1.0.

## Mathematical inspection of the corrections

### Strict feasibility, objectives, and unboundedness

`src/milp.zig:25-58,372-379` uses exact product sums, exact integer/binary membership and zero-tolerance incumbent feasibility. Objective values are outward upper bounds rather than sequential floating sums. This eliminates NaN-masked acceptance and cancellation-corrupted incumbents.

`milp.zig:478-504` partitions fractional unbounded LP bases instead of declaring the integer model unbounded. A reported unbounded result requires an exact integer-feasible source base, zero-tolerance LP/source verification and exact integer ray coordinates. Those conditions imply an infinite integer-feasible sequence with strictly decreasing cost.

### Rigorous box/Lagrangian lower bounds and gaps

`milp.zig:88-121` chooses row multiplier signs consistent with actual lower/upper bounds, computes exact residual cost coefficients, and minimizes each residual over its source box. A negative residual is charged at the upper endpoint; it is not discarded by an unweighted tolerance. This is a valid lower bound even if the LP dual is numerically imperfect. `model.zig:45-82` exact scaling rejects lost low bits or fixed-domain overflow rather than rounding them away.

`milp.zig:80-87,506-537,541-594` compares the exact upper/lower gap and retains the current node, queued-node and incumbent bounds when stopping. Closed-node bounds are retained. Integer children partition the source integer domain and both strictly shrink it. Probe budgets are checked before extra relaxations.

Two additional explicit bound tests pass: a tiny negative cost on [0,2^41] is charged to give bound/objective -1/2; a minimum-subnormal negative cost on [0,2^52] retains the exact -2^-1022 box contribution even if LP pricing misses it. Requesting a gap of one subnormal fails closed instead of claiming the unclosed gap optimal.

### Outward GMI/MIR arithmetic and exact admission

`milp_cuts.zig:7-105` directs GMI coefficients upward for >= cuts and MIR coefficients downward for <= cuts, using exact residual tests for division and rounding. Projection/translation at `milp.zig:186-264` retains every nonzero coefficient and weakens the RHS in the appropriate direction. Because shifted variables are nonnegative, these changes weaken valid cuts, not strengthen them.

`milp_cuts.zig:107-179` checks source/canonical affine equivalence and exact source/tableau row identities, including basic structural columns. One-ulp source/RHS perturbations and a changed basic-column coefficient are independently rejected.

`v011_cut_driver.zig` independently validates:
- **520 exact Fraction directed-sum cases**, bitwise expected lower/upper rounding, including underflow, ties, floatMax products cancelling, and long sums.
- **800 GMI/MIR inputs** against independent exact Fraction formulas: 1,538 non-null returned coefficients all have the correct directed inequality; 28 extreme requests fail closed.
- Exact admission perturbation tests.

3/3 tests and the external coefficient checker pass in all three modes. Generator/checker: `generate_v011_cut_oracles.py`, `check_v011_cuts.py`.

## Retained exact kernel checks and limits

The checked-rational kernel's manifest hash is unchanged. The original independent 13-test certificate/rational corpus was also rerun against the frozen source in Debug, including 3,025 cross-multiplied rational pairs, 343 exhaustive one-variable LPs, malformed inputs and every exact-verifier overflow path: 13/13 passed.

No complete exact MILP proof trace or machine-checked implementation proof is claimed. The final optimal status carries the requested numerical objective gap, not necessarily exact zero gap. Some valid problems fail closed due to scaling or nonrepresentable/uncertified primal recovery. Time-limit options are absent from the current API, so no time-limit behavior was tested. DAG encoding, unrestricted large-dimensional search, future live LP/rational-basis work and broad performance comparisons remain outside this review.

## Reproduction commands

```sh
ZIG=/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig
D=/nav_env/Temp/extremum-certificate-audit
F=/nav_env/Temp/extremum-v011-frozen-parent-20261230
MODE=ReleaseSafe
$ZIG test --dep extremum -O "$MODE" -Mroot="$D/milp_corpus_driver.zig" \
  -O "$MODE" -Mextremum="$F/src/root.zig" --test-filter audit \
  --cache-dir "$D/repro-v011-cache" --global-cache-dir "$D/global-cache" \
  -femit-bin="$D/repro-v011" > "$D/repro-v011.log" 2>&1
python3 "$D/check_milp_v011.py" "$D/repro-v011.log"
```

For directed arithmetic, use `--dep cuts`, root `v011_cut_driver.zig`, module `-Mcuts="$F/src/milp_cuts.zig"`, then run `check_v011_cuts.py` on its log. For critical regressions, use `v011_minimal_driver.zig`; for residual/gap checks, use `v011_bound_driver.zig`.
