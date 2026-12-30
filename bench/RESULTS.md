# ReleaseFast measurements

Toolchain: pure Zig **0.16.0**, native **aarch64 Linux**, CPU only.
Command: `zig build bench -Doptimize=ReleaseFast --summary all` using
`/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig`.
Single-run solve-only wall times; synthetic instances; no external solver comparison.
These updated measurements include exact coefficient coalescing, full original-source
LP verification/snapshots, and the hardened original-Hessian curvature check.

| Instance | Solve ms | Relaxations / iterations | Objective | Verification |
|---|---:|---:|---:|---|
| sparse LP: 1,200 vars, 200 rows, 1,200 nnz | 87.300 | 205 simplex pivots | -12,000 | primal=0, dual=0, strong-duality gap=0; independent certificate verified |
| K8 egraph DAG, tw=7, cuts, 1T | 3.714 | 1 relaxation, 8 cuts | 7.5 | bound=7.5, exhaustive oracle=7.5 |
| K8 egraph DAG, tw=7, cuts, 4T option | 3.651 | 1 relaxation, 8 cuts | 7.5 | bound=7.5, exhaustive oracle=7.5 |
| K8 DAG, no cuts, actual branching, 1T | 136.258 | 25 relaxations | 7.5 | bound=7.5, exhaustive oracle=7.5 |
| K8 DAG, no cuts, actual branching, 4T option | 92.341 | 25 relaxations | 7.5 | bound=7.5, exhaustive oracle=7.5; exact 1T parity |
| scheduling MILP: 4 jobs, 11 vars | 75.647 | 115 relaxations, 14 cuts | 10 | bound=10, analytical oracle=10 |
| coupled Coulomb SOCP: 64 contacts, 192 vars | 8.540 | 50 ADMM, 1 factor | -29.995731112 | see residual table |
| coupled Coulomb SOCP: 128 contacts, 384 vars | 32.902 | 50 ADMM, 1 factor | -59.991462219 | see residual table |
| coupled Coulomb SOCP: 256 contacts, 768 vars | 139.423 | 49 ADMM, 1 factor | -119.982924591 | see residual table |

| Contacts | Primal residual | Stationarity KKT | Cone violation | Max analytical primal error |
|---:|---:|---:|---:|---:|
| 64 | 4.102e-10 | 8.285e-10 | 5.881e-10 | 5.595e-10 |
| 128 | 3.792e-10 | 7.835e-10 | 5.436e-10 | 5.164e-10 |
| 256 | 8.065e-10 | 9.993e-10 | 1.156e-9 | 1.098e-9 |

Exact i128 rational Farkas verification: **20,000** checks, **32** variables,
**2** rows; **172.603 ms total**, **8,630.147 ns/check**, exact verified,
**zero allocations**. Multipliers vary deterministically across checks.

All benchmark assertions passed. The 4T option currently runs at most two sibling
workers; the root cut solve does not branch or spawn workers. The additional no-cut
DAG measurement explicitly exercises real parallel branching. Relaxation counts
include strong probes. Synthetic timings are neither industry-scale coverage nor
a claim of superiority over another solver.
