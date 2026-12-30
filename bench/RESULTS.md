# Historical corrective-release ReleaseFast measurements

These default-path v0.1.1/v0.1.2 results remain historical. For the opt-in v0.1.3
exact root GMI candidate and paired published-baseline measurements, see
[EXACT_GMI_VERIFICATION.md](EXACT_GMI_VERIFICATION.md).

Toolchain: pure Zig **0.16.0**, native **aarch64 Linux**, CPU only.
Command: `zig build bench -Doptimize=ReleaseFast --summary all`, using
`/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig`.
Single-run solve-only wall times; synthetic instances; no external solver comparison.

These measurements include hardened MILP source feasibility, outward source-box
dual bounds and guarded mixed-cut admission. Previous v0.1.0 MILP measurements
must not be interpreted as evidence of a sound general cut generator or solver.

| Instance | Solve ms | Relaxations / iterations | Objective | Verification |
|---|---:|---:|---:|---|
| sparse LP: 1,200 vars, 200 rows, 1,200 nnz | 86.627 | 205 simplex pivots | -12,000 | primal=0, dual=0, strong-duality gap=0; certificate verified |
| K8 DAG, cuts enabled, 1T | 375.570 | 91 relaxations, **0 admitted cuts** | 7.5 | exhaustive oracle=7.5 |
| K8 DAG, cuts enabled, 4T option | 280.664 | 91 relaxations, **0 admitted cuts** | 7.5 | exhaustive oracle=7.5 |
| K8 DAG, cuts disabled, 1T | 217.424 | 49 relaxations | 7.5 | exhaustive oracle=7.5 |
| K8 DAG, cuts disabled, 4T option | 142.601 | 49 relaxations | 7.5 | exhaustive oracle=7.5; identical relaxation count |
| scheduling MILP: 4 jobs, 11 vars | 54.967 | 155 relaxations, **0 admitted cuts** | 10 | analytical oracle=10 |
| coupled Coulomb SOCP: 64 contacts, 192 vars | 8.692 | 50 ADMM, 1 factor | -29.995731112 | see residual table |
| coupled Coulomb SOCP: 128 contacts, 384 vars | 34.122 | 50 ADMM, 1 factor | -59.991462219 | see residual table |
| coupled Coulomb SOCP: 256 contacts, 768 vars | 140.146 | 49 ADMM, 1 factor | -119.982924591 | see residual table |

The K8 cuts-enabled path is **slower**, not an optimization promotion: strict
admission no longer treats approximate tableau rows as exact identities. The old
~3.7 ms / 8-cut / 1-relaxation measurement is withdrawn as release-quality
correctness evidence. Exact rational basis recovery is the next work item; it is
not implemented here. Cuts-enabled uses a dictionary root, while cuts-disabled
uses a revised root, so different search counts are expected even with zero cuts.

| Contacts | Primal residual | Stationarity KKT | Cone violation | Max analytical primal error |
|---:|---:|---:|---:|---:|
| 64 | 4.102e-10 | 8.285e-10 | 5.881e-10 | 5.595e-10 |
| 128 | 3.792e-10 | 7.835e-10 | 5.436e-10 | 5.164e-10 |
| 256 | 8.065e-10 | 9.993e-10 | 1.156e-9 | 1.098e-9 |

Exact i128 rational Farkas: **20,000** checks, **32** variables / **2** rows;
**173.135 ms**, **8,656.727 ns/check**, zero allocations. Every benchmark status,
source certificate, integrality and oracle assertion passed.

The 4T option runs at most two sibling workers; relaxation counts include strong
probes. Numerical optimality is not a complete exact MILP proof trace. These
synthetic timings do not establish industry-scale coverage or external-solver superiority.
