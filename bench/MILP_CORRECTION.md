# extremum 0.1.1 — MILP safety correction

## Withdrawn v0.1.0 assumptions

Published `6fa047f` passed the initial LP/certificate/curvature corpora, but those
checks did not qualify general MILP behavior. Do not use that commit as a MILP
solver pin. The corrective implementation is parent-verified and has passed final
independent MILP re-review within the disclosed scope.

Independently recomputed counterexamples:

1. Fixed binary x0=1, binary x1/x2, costs(0,-1,-1), row
   `1e16*x0 + 3*x1 + 3*x2 <= 10000000000000006`.
   The exact optimum is **-2**, but naive floating summation generated an invalid
   cover and returned **-1**. Without cuts, the same summation rejected the actual
   feasible point. Corrected cuts-on/off runs return -2 with no invalid cover.
2. Integer x in[0,1], continuous z>=0, minimize-z, equality`2^27*x=1`.
   The integer model is **infeasible**; v0.1.0 classified its fractional LP base
   x=2^-27 as integer-unbounded. Corrected runs branch and return infeasible with
   cuts on/off and 1T/4T options.
3. Integer x0=x2=2, integer x1 in[0,1], minimize x1, row
   `1e308*x0 + 2^27*x1 - 1e308*x2 >=1`.
   Exact cancellation requires x1=1. `Inf-Inf=NaN` formerly accepted x1=0 and
   returned optimum0. Corrected feasibility rejects x1=0; cuts-off returns1,
   while the extreme-scale cuts-on path explicitly fails with NumericOverflow.
4. Integer x in[0,1], continuous y in[0,2^49], minimize`x+3*2^-51*y`,
   row`x+2^-50*y>=1/2`. Dropping tiny cut coefficients returned **1** instead of
   **3/4**. Corrected cuts-on/off runs return3/4, preserving all coefficients.
5. Fixed binary values with costs(1e16,1,-1e16) have exact objective1, not the
   naive sum0. Corrected cost reporting and bound calculation return1.
6. Integers x in[0,1], z in[0,2^41], minimize`-x+3*2^-43*z`, row
   `x-2^-42*z<=1/2`. Discarded negative integer cut coefficients returned0 instead
   of the true optimum-1/4. Corrected cuts-on/off runs return-1/4, including1T/4T.

## Corrective mechanisms and acceptance contract

- Checked exact product sums for source rows, covers and costs; exact integer and
  binary membership; zero-tolerance feasible incumbents and unbounded source bases.
- Integer-unbounded status additionally requires a verified integer ray. A
  fractional unbounded LP base is partitioned, never used as an integer proof.
- Source-coordinate box/Lagrangian lower bounds charge residuals at the correct
  finite endpoint. Costs round upward, lower bounds downward, and gap comparisons
  use exact accumulation. Unweighted tolerant LP objective values cannot prune or
  close an integral-looking node.
- Exact source/canonical and GMI tableau identities, outward-weakened GMI/MIR
  coefficients/RHS, no discarded nonzero coefficients. Unverifiable rows are not
  admitted. These checks are not a complete transferable MILP proof trace.
- Branches must strictly shrink both integer domains; tolerance-infeasible LP
  values outside bounds cannot regenerate an identical child forever. Node limits
  retain the entire unresolved frontier lower bound and respect the hard budget.
- An explicit verified dictionary fallback handles rejected sparse pivots. Extreme
  arithmetic/scaling and nonrepresentable exact primal witnesses can fail closed.

## Parent validation

**72/72 Debug and ReleaseSafe** tests pass, including all61 prior tests and11 new
MILP adversarial/rounding/tableau/node-budget tests. The exercised exhaustive OOM
paths, CLI version/MPS/knapsack/infeasible/unbounded smoke checks and ReleaseFast
benchmark status/integrality/certificate/oracle assertions pass. Trusted
`certificate.zig` is unchanged at329 lines.

Current raw evidence is under `/nav_env/Temp/extremum-milp-correction-review/`.
The old ~3.7ms K8 cut measurement is withdrawn as sound-cut evidence: the corrected
path admits0 cuts and takes about376ms/281ms (1T/4T option), with91 relaxations.
This is a disclosed safety regression. Exact rational basis recovery is future
work; `threads=4` still enables at most two sibling workers. See `RESULTS.md`.

Final independent re-review: **144 exact-oracle models,1,116 calls per mode** in
Debug/ReleaseSafe/ReleaseFast; each mode returned1,098 results and18 explicit
fail-closed errors, with **zero oracle safety violations**. All892 finite
incumbents were strictly source-feasible, and538 paired1T/4T profiles matched.
The mathematical review also checked520 directed-sum cases and800 exact GMI/MIR
formula inputs. The independently reviewed frozen implementation is unchanged;
the parent additionally added the negative-integer-cut regression and passed72/72.
See `INDEPENDENT_MILP_AUDIT.md` for scope and unsupported mixed/scaled cases.
No external-solver superiority, complete exact MILP proof trace, or industrial
completion is claimed.
