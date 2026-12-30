# Historical verification record — extremum 0.1.0

**WITHDRAWN AS MILP RELEASE SIGNOFF:** later independent MILP adversarial tests
found false optimal/unbounded results. The checks below remain historical LP/QP
and smoke evidence, not validation of the whole MILP solver. Do not consume
v0.1.0 (`6fa047f`) for MILP. See `MILP_CORRECTION.md` and current `RESULTS.md`.

Verified on Linux aarch64 (NVIDIA Thor host, CPU-only), Zig 0.16.0, 2026-12-30.
No external solver performance comparison was run.

## Release gates

- Debug and ReleaseSafe: **61/61 tests passed** in each mode, including exercised exhaustive OOM paths.
- Independent adversarial certificate corpus: **13/13 passed** in ReleaseSafe.
- Independent additional corpus: **7/7 passed**, including 520 Python Fraction product-sum/rounding cases and 431 exact principal-minor curvature cases.
- Pure-Zig CLI build/version and optimal MPS, binary knapsack, infeasible LP and unbounded LP smoke checks passed.
- Formatting and diff checks passed. Trusted `certificate.zig`: **329 lines**, std-only.

The original overflow, cancellation, strict sign, source-coalescing, nonfinite-result and negative-curvature counterexamples now reject or produce the correct supported result. The final LP verifier guard also rejects quadratic/conic metadata added to its public owned source snapshot; `verifyCanonical` intentionally remains canonical-only.

## Selected parent-run ReleaseFast measurements

Single-run synthetic solve-only timings; not a robust scaling or cross-solver claim.

| Workload | Time | Independent numerical/oracle check |
|---|---:|---|
| K8 cyclic DAG, treewidth 7, cuts | 3.743 ms (1T), 3.643 ms (`threads=4` option) | objective = bound = exhaustive oracle 7.5; 8 cuts |
| Same DAG, actual branching without cuts | 134.488 ms / 90.339 ms | 25 relaxations each; objective = bound = 7.5 |
| Scheduling MILP, 4 jobs / 11 variables | 75.757 ms | objective = bound = analytic oracle 10 |
| Coupled Coulomb SOCP, 64 contacts | 8.425 ms | KKT 8.285e-10; cone violation 5.881e-10 |
| Coupled Coulomb SOCP, 128 contacts | 32.646 ms | KKT 7.835e-10; cone violation 5.436e-10 |
| Coupled Coulomb SOCP, 256 contacts | 138.063 ms | KKT 9.993e-10; cone violation 1.156e-9 |
| Exact rational Farkas, 32 variables / 2 rows | 8,677.863 ns/check | checked i128 rationals, 20,000 checks, zero allocations |

The complete benchmark command passed its status, integrality, certificate and oracle assertions, including the 1,200-variable LP with objective -12,000 and zero reported primal/dual/gap residuals.

## Limits

This is a foundation release, not completion of the industrial roadmap. `threads=4` currently enables at most two sibling workers. Factorization workspaces remain dense, basis updates are product-form eta rather than Forrest–Tomlin, cuts are root-only, and there is no exact MILP proof trace or conic infeasibility certificate. Positive-tolerance numerical optimality is not a formal theorem. Exact canonical replay also requires independently justified source-to-canonical equivalence. No machine-checked proof of the Zig implementation or superiority over HiGHS/CBC/OSQP/Clarabel is claimed.
