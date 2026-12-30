# Exact-rational basis-row foundation

This std-only module is publicly exported as `extremum.rational_basis` since
v0.1.2. Its row-identity contract is unchanged. V0.1.3's separate, opt-in
`exact_gmi` compiler consumes it and adds source/integrality/cut verification;
those properties do not follow from a standalone row replay.

Files:

- `src/rational_basis.zig`: checked i128 rational arithmetic, exact binary64 input
  conversion, tight outward binary64 enclosures, dense/CSR canonical input,
  projection, and reduced basis-row recovery.
- `src/rational_basis_test.zig`: included by the package's test root.
- `bench/rational_basis.zig`: `zig build bench-rational-basis`.
- `examples/rational_basis.zig`: `zig build example-rational-basis`.

No cross-repository integration or fully sparse-LP milestone is claimed.

## Algebra and API

The authoritative input is the exact rational canonical equality

```
A x + s = b
```

Structural column IDs are `0..n-1`; slack ID `n+i` is identity column `e_i`.
Provide exactly `m` distinct basis IDs and a target **basic structural** column.
Artificial columns, bounded-variable orientation/status transformations, source
model reconstruction, integrality, feasibility and cut validity are out of scope.

`recover(allocator, problem, basis_ids, target_column, options)` returns an owned
`Row`. Its exact multiplier `lambda` satisfies

```
lambda * B = e_target_slot
coefficients = lambda * [A I]
rhs = lambda * b
```

Every other basic coefficient is zero and the target coefficient is one. Thus the
recovered row is an exact implied tableau equation, not an approximate floating
row. `Row.verify` independently recomputes all structural coefficients, RHS,
slack coefficients and the basis-selector identity. Its inverse map checks the
supplied distinct basis IDs without allocating. `recover` checks nonsingularity;
replay proves the row identity, not a complete inverse, solver optimality, or a
machine-checked proof of the implementation.

Every basic slack forces its multiplier to zero. With `r` structural basic
columns, only `r` multiplier entries remain unknown. The module solves the dense
`r x (r+1)` augmented system for those entries using checked rational
Gauss–Jordan elimination with exact nonzero pivoting. It does **not** allocate an
`m x m` basis matrix. CSR input stays CSR; no dense canonical matrix is hidden in
that path. The returned support lists the non-basic-slack rows (including entries
whose recovered multiplier happens to be zero).

`project` separately computes exact `lambda*[A I]` and `lambda*b` for arbitrary
valid multipliers; `Projection.verify` replays those identities. Generic
projection replay scans all rows per structural column. `Row.verify` instead
uses the checked reduced support, requiring approximately `O(r*n)` projections
plus input/shape validation (CSR lookups use binary search).

The result owns its multiplier, coefficients, reduced support and inverse map;
call `row.deinit()`. It does not borrow the input inside the result, but replay
requires the original authoritative matrix, RHS and basis IDs. `fromF64` returns
an `OwnedProblem` with owned rational matrix/RHS buffers; deinit that separately.
Inputs must remain authoritative and immutable when used for verification.

## Arithmetic and conversion domain

- Rationals use reduced checked `i128` numerators and positive `i128`
  denominators. The domain excludes `minInt(i128)` and zero/negative literal
  denominators. Arithmetic overflow propagates; there is no wrapping,
  arbitrary-precision fallback, or floating replacement row.
- Cross-cancellation reduces multiplication/division growth. Intermediate
  arithmetic can still overflow even when a mathematical final result would
  fit. This is a conservative failure, not an approximate answer.
- `Options.max_structural` defaults to **128**. It is a workspace bound, not a
  guarantee that all such bases fit the arithmetic domain. Singular matrices,
  duplicate/out-of-range IDs, non-basic targets and dimension limits are errors.
- `Rational.fromF64` converts the **represented binary64 dyadic exactly**.
  It does not infer decimal text or replace a rounded `1/9` by exact `1/9`.
  Values whose reduced numerator/denominator cannot fit the domain fail with
  `UnrepresentableDyadic`; NaN/Inf fail. In particular, `2^126` and `2^-126`
  fit, while `2^127` and `2^-127` do not. Subnormal nonzero inputs do not fit.
- `bounds` uses integer long division to return the tight adjacent binary64
  lower/upper enclosure. It never relies on a rounded floating quotient or
  unchecked cross-product comparison. A negative rational swaps and negates the
  positive bounds. `toF64Exact` rejects if those endpoints differ.
- An outward endpoint itself need not fit the reverse i128 dyadic domain:
  e.g. the upper endpoint of `maxInt(i128)` is finite `2^127`. Endpoints are
  finite, directed enclosures, **not exact rational tableau coefficients**.

Exact input provenance still matters. Replaying an exact row of already rounded
canonical data is not proof of equivalence to an original source model. The
separate opt-in modules `extremum.exact_gmi` (v0.1.3+), `extremum.rational_dual`
(v0.1.4+), and `extremum.rational_presolve` (v0.1.5+) build on this foundation to establish source/canonical equivalence,
integrality assumptions, exact stored cuts, outward-rounded source dual bounds,
and exact Farkas infeasibility certificates. None of that source-level
integration is performed inside `rational_basis` itself, and no general MILP
performance or global-proof claim is implied by standalone row replay.

## Standalone validation

Use the working Zig **0.16.0** toolchain:

```sh
ZIG=/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig
$ZIG test src/rational_basis_test.zig
$ZIG test src/rational_basis_test.zig -OReleaseSafe
$ZIG test src/rational_basis_test.zig -OReleaseFast
$ZIG fmt --check src/rational_basis.zig src/rational_basis_test.zig bench/rational_basis.zig
$ZIG run -OReleaseFast --dep rational_basis \
  -Mroot=bench/rational_basis.zig -Mrational_basis=src/rational_basis.zig
```

**17/17 tests pass** in Debug, ReleaseSafe and ReleaseFast with
`std.testing.allocator`; no reported leaks. Coverage includes:

- 252 one-dimensional rational matrix/RHS cases;
- all **1,296** two-dimensional matrices over `{-1,0,1,1/2,-1/2,2}`, both
  target rows and both dense/CSR formats, versus an independent i512 adjugate
  oracle (singular cases must reject);
- 625 one-row/two-column matrix/multiplier/RHS projection combinations in both
  dense/CSR forms (1,250 projections), checked against independent i512 products;
- 8,256 small signed rational enclosures plus 2,000 full-domain seeded cases,
  checked against independent i512 endpoint comparisons and adjacent-float tests;
- exact conversion boundaries, invalid rationals, singularity, arithmetic and
  projection overflow, malformed CSR, empty dimensions, basis permutations,
  target/domain limits, and tampered lambda/RHS/coefficients/support/basis maps;
- denominator 3/7/9/11 rows, and a K8-like determinant-nine basis with **128**
  rows but only **two** structural basic columns;
- exhaustive `checkAllAllocationFailures` for dense dyadic conversion/recovery/
  projection, CSR recovery, singular cleanup, dyadic-domain rejection cleanup,
  and arithmetic-overflow cleanup.

## Measured isolated ReleaseFast evidence

Single-run CPU wall times; every recovered row is independently replayed and
checked against `lambda_i=(-1)^i/9^i` for the structural upper-bidiagonal family.
This is an exact-row benchmark, not a MILP solver benchmark.

| Rows m | Structural r | Columns n | CSR nnz | Repeats | Total ms | us/row | Reduced workspace bytes | Retained result bytes | Full augmented-basis comparison bytes |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 2 | 4 | 195 | 1,000 | 15.927 | 15.927 | 192 | 9,392 | 528,384 |
| 256 | 8 | 10 | 399 | 200 | 12.851 | 64.257 | 2,304 | 18,896 | 2,105,344 |
| 512 | 16 | 18 | 799 | 50 | 9.361 | 187.226 | 8,704 | 37,712 | 8,404,992 |
| 512 | 32 | 34 | 831 | 5 | 3.024 | 604.815 | 33,792 | 38,480 | 8,404,992 |

Workspace is the exact allocated reduced augmented-matrix payload
`r*(r+1)*sizeof(Rational)`. Retained payload is the owned result buffers; these
are not RSS or allocator-overhead measurements. Input storage is caller-owned.
The full-basis number is a comparison formula, **not** an allocation performed
by this module. The basis family at structural dimension **42** hits checked
`Overflow` from denominator growth and returns no approximate row.

The exact multiplier `1/9` yields enclosure
`[0.11111111111111110, 0.11111111111111112]`; exact f64 conversion rejects it.
The 128-row determinant-nine unit case recovers `lambda=(1,-1/9,0,...)`,
nonbasic coefficient `19/9`, and RHS `2/9`, with a **192-byte** reduced system.
