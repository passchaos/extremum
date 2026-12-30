# v0.1.2 standalone exact-rational basis foundation

This release exports `extremum.rational_basis` through the ordinary pure-Zig
module. It does **not** change the v0.1.1 MILP implementation or replace its cut
admission. `certificate.zig` remains the unchanged 329-line trusted LP kernel.

## Independent frozen mathematical and executable review

The independent reviewer copied only the four foundation files, verified their
hashes before/after testing, and ran both its own corpus and the supplied suite:

- **8/8 independent tests in Debug, ReleaseSafe and ReleaseFast**.
- **17/17 supplied standalone tests in all three modes**, actually rerun with
  leak-checked allocation-failure paths, not inferred from worker claims.
- 422 full-basis Python Fraction/adjugate cases: 381 nonsingular and 41 singular,
  each dense and CSR, giving 762 exact recoveries and 82 singular rejections per
  mode. Full-B cofactors differ from the implementation's reduced Gauss-Jordan.
- 1,177 bitwise Fraction-directed outward-bound cases; 715 binary64 conversions
  (390 supported in the checked-i128 domain); 160 arbitrary projections in both
  formats; 3,025 independently cross-multiplied arithmetic pairs.
- Malformed schemas/bases/targets, tampered lambda/coefficient/RHS/support/inverse
  maps, destroyed owned source input and independent exhaustive OOM paths pass.
- The determinant-nine example has lambda=(1,-1/9,0,...), RHS2/9, nonbasic
  coefficient19/9 and 192-byte reduced workspace. Parent independently recomputed
  adjacent binary64 bounds for1/9,2/9,19/9 and the checked-i128 recurrence limit.

The independent benchmark ran in CPU ReleaseFast and replayed every exact row:

| m | r | n | CSR nnz | repeats | us/row | reduced bytes | retained bytes | full comparison bytes |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|128|2|4|195|1000|15.909|192|9392|528384|
|256|8|10|399|200|62.989|2304|18896|2105344|
|512|16|18|799|50|187.777|8704|37712|8404992|
|512|32|34|831|5|669.297|33792|38480|8404992|

Payload formulas: CSR nnz=2r-1+m+floor(m/2), reduced=32r(r+1),
retained=32(2m+n)+8(r+n+m), full comparison=32m(m+1). Full comparison is
analytical, not an allocation or measured peak RSS. Timings are single-run,
environment-dependent foundation observations, **not MILP speedups**. Structural42
fails Overflow because9^41 exceeds maxInt(i128); no approximate row is returned.

Frozen SHA256s:

- `src/rational_basis.zig`: `029be7cea78a4f58a5958d14675519fca61abb35cde612616d5ebc2f970419ab`
- `src/rational_basis_test.zig`: `7c1c8d46963e01c99da27c8682700dc3802e3bb23586e2735f220fb7e37c86d8`
- `bench/rational_basis.zig`: `cb8f5440a01894c1785c5b225a9ab4d6aa92a5bd83a8012b6af204296f4504c1`
- `docs/rational_basis.md`: `dad2bb09d294543540474d845ce3537f0993f6de5f193957e0054a12329e3653`

## Parent package/public-surface gates

The parent adds the public root export, integrates the 17 existing tests into the
normal package suite, packages `docs/`, and supplies a real ordinary consumer in
`examples/rational_basis.zig`. Build entry points are `example-rational-basis`
and `bench-rational-basis`. No C ABI, dependencies, GPU code or sibling imports.
Parent release gates: **89/89 Debug, ReleaseSafe and ReleaseFast**, formatting,
installed CLI version0.1.2 and solver smokes, ordinary public consumer, optional
standalone benchmark, unchanged reviewed hashes and unchanged solver/kernel bytes.

## Scope and next integration gate

Inputs must remain authoritative for identity replay. `recover` establishes
nonsingularity in its supported complete-basis convention; `Row.verify` verifies
the supplied row identity, not a full inverse for an arbitrary supplied Row.
Intermediate checked-i128 overflow may reject a representable final value.
`max_structural=128` caps the reduced workspace, not total storage/arithmetic.
No arbitrary precision, artificial columns, bound-status/orientation transforms,
source equivalence, feasibility/integrality or cut-validity proof is provided.

MILP integration remains separate: prove current source/canonical equality,
variable shifts/status/integer tags, exact GMI disjunction and slack substitution,
source-coordinate normalization/weakening, immutable context and actual stored
cut admission. Existing strict incumbent/bound/ray checks must not be weakened.
A complete exact branch-and-cut trace or industrial/global supremacy is not
claimed. The corrective K8 zero-cut safety cost remains disclosed in RESULTS.md.

Raw independent report/corpora/logs:
`/nav_env/Temp/extremum-certificate-audit/rational-foundation/REPORT.md`.
Parent package gates:
`/nav_env/Temp/extremum-v012-parent-verification-20261230/`.
