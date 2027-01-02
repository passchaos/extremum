#!/usr/bin/env python3
"""Independent stdlib-only fractions.Fraction adversarial oracle for Extremum v0.2.5.

Covers all v0.2.5 engineering pillars across 5 families:
  0: 48 Hyper-Sparse Gilbert-Peierls DFS FTRAN/BTRAN & Markowitz Degree-Bucket LU Cold LPs
        (use_hyper_sparse=true vs false bit-for-bit parity, banded n=16..256, coupled n=32..128,
         ill-scaled, ranged/fixed/free/maximize/offset, infeasible Farkas, unbounded rays,
         allow_cold_fallback=false, exact Fraction Gaussian elimination on BOTH bases).
  1: 24 Warm-Start Bound & Cut Re-Optimization Chains (48 warm steps) under hyper-sparse
        Gilbert-Peierls + Forrest-Tomlin + DSE (optimal & infeasible branches).
  2: 48 Exact-Rational 2-Row Aggregated MIR Cuts (derivePair + separateVerifiedOnOriginal):
        - Continuous-slack cancellation (unit & non-unit multipliers 1..12)
        - FREE continuous variable cancellation (s in (-inf, +inf) where 1-row MIR skips!)
        - Lower/equality row orientations, non-dyadic & fractional multipliers
        - Tier-3 unit (1, 1) shared-integer aggregation
        - Independent Python Fraction replay of EVERY step of AggrMirProof
        - EXHAUSTIVE Python Fraction enumeration of EVERY feasible integer solution of the
          ORIGINAL unrelaxed MILP confirming 0 invalid cuts (100% soundness!)
        - Adversarial AggrMirProof forgeries (100% rejected!)
  3: 24 Opt-In MILP exact_aggr_cuts=true (1T == 2T parity) vs default exact_aggr_cuts=false
        (exact Python Fraction brute-force integer optimum match, zero-tolerance feasibility).
  4: 18 Forged Singular / Dual-Violating Basis Witnesses (100% rejected by unchanged Banach
        verifier under Markowitz LU + hyper-sparse ftranScaledUnitSparse).

Verifies bit-exact identical canonical record digests across Debug == ReleaseSafe == ReleaseFast
with 0 violations, 0 cold fallbacks, 0 invalid cuts, 0 noncanonical -0.0, and 100% forgery rejections.
"""
from __future__ import annotations

import argparse
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path
import random
import struct
import subprocess

ROOT = Path(__file__).resolve().parents[1]
ZIG_DEFAULT = "/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig"


def rat(x) -> F:
    return x if isinstance(x, F) else F(x)


def hex_to_f64(h: str) -> float:
    return struct.unpack(">d", bytes.fromhex(h))[0]


def hex_to_rat(h: str) -> F:
    v = hex_to_f64(h)
    if not math.isfinite(v):
        raise ValueError(f"non-finite f64 bitstring: {h}")
    return F(v)


def is_neg_zero_hex(h: str) -> bool:
    return h == "8000000000000000"


def dot(a, b) -> F:
    return sum((x * y for x, y in zip(a, b)), F(0))


def floor_rat(q: F) -> F:
    return F(math.floor(q))


def ceil_rat(q: F) -> F:
    return F(math.ceil(q))


def is_full_rank_fraction(mat_rows) -> bool:
    m = len(mat_rows)
    if m == 0:
        return True
    A = [list(r) for r in mat_rows]
    for col in range(m):
        piv = None
        for r in range(col, m):
            if A[r][col] != 0:
                piv = r
                break
        if piv is None:
            return False
        if piv != col:
            A[col], A[piv] = A[piv], A[col]
        pv = A[col][col]
        for r in range(col + 1, m):
            if A[r][col] != 0:
                factor = A[r][col] / pv
                for c in range(col, m):
                    A[r][c] -= factor * A[col][c]
    return True


def build_canonical_python(vars_m, rows_m):
    shift, first, second, sign = [], [], [], []
    n = 0
    for lo, hi, _, _ in vars_m:
        first.append(n)
        n += 1
        if math.isfinite(lo):
            shift.append(rat(lo))
            sign.append(F(1))
            second.append(None)
        elif math.isfinite(hi):
            shift.append(rat(hi))
            sign.append(F(-1))
            second.append(None)
        else:
            shift.append(F(0))
            sign.append(F(1))
            second.append(n)
            n += 1

    c = [F(0)] * n
    for j, (_, _, cost, _) in enumerate(vars_m):
        c[first[j]] = rat(cost) * sign[j]
        if second[j] is not None:
            c[second[j]] = -rat(cost)

    a_rows = []
    b = []
    for lo, hi, terms in rows_m:
        agg = {}
        for j, a in terms:
            agg[j] = agg.get(j, F(0)) + rat(a)
        row_u = [F(0)] * n
        shift_sum = F(0)
        for j, a in agg.items():
            shift_sum += a * shift[j]
            row_u[first[j]] += a * sign[j]
            if second[j] is not None:
                row_u[second[j]] -= a
        if math.isfinite(hi):
            a_rows.append(list(row_u))
            b.append(rat(hi) - shift_sum)
        if math.isfinite(lo):
            a_rows.append([-v for v in row_u])
            b.append(-(rat(lo) - shift_sum))

    for j, (lo, hi, _, _) in enumerate(vars_m):
        if math.isfinite(lo) and math.isfinite(hi):
            row = [F(0)] * n
            row[first[j]] = F(1)
            a_rows.append(row)
            b.append(rat(hi) - rat(lo))
    return n, len(a_rows), a_rows, b, c


def verify_lp_record(rec, vars_m, rows_m, maximize, offset, tol, expect_status=None):
    errs = []
    if not rec["ver"]:
        errs.append("Zig sol.verify() returned false")
    if rec["cold"]:
        errs.append("unexpected cold_fallback")
    if rec["ft"] != rec["fr"]:
        errs.append(f"LP forgery accepted: {rec['fr']}/{rec['ft']}")

    st = rec["st"]
    if expect_status is not None and st != expect_status:
        errs.append(f"status mismatch: got {st}, expected {expect_status}")

    for field in ("obj", "sobj"):
        if is_neg_zero_hex(rec[field]):
            errs.append(f"noncanonical -0.0 in {field}")
    for field in ("x", "y", "rc", "cx", "cy", "crc", "farkas", "ray"):
        for k, h in enumerate(rec[field]):
            if is_neg_zero_hex(h):
                errs.append(f"noncanonical -0.0 in {field}[{k}]")

    n_orig = len(vars_m)
    m_orig = len(rows_m)
    n_can, m_can, A_can, b_can, c_can = build_canonical_python(vars_m, rows_m)
    vtol = F(100) * rat(tol) if st == "optimal" else rat(tol)

    if st == "optimal":
        x = [hex_to_rat(h) for h in rec["x"]]
        cx = [hex_to_rat(h) for h in rec["cx"]]
        cy = [hex_to_rat(h) for h in rec["cy"]]
        crc = [hex_to_rat(h) for h in rec["crc"]]
        obj = hex_to_rat(rec["obj"])
        sobj = hex_to_rat(rec["sobj"])
        if len(x) != n_orig or len(cx) != n_can or len(cy) != m_can or len(crc) != n_can:
            errs.append("dimension mismatch on optimal vectors")
            return errs

        for j, (lo, hi, _, _) in enumerate(vars_m):
            if math.isfinite(lo) and x[j] < rat(lo) - vtol:
                errs.append(f"primal lower bound viol x[{j}]")
            if math.isfinite(hi) and x[j] > rat(hi) + vtol:
                errs.append(f"primal upper bound viol x[{j}]")
        for i, (lo, hi, terms) in enumerate(rows_m):
            act = sum((rat(a) * x[j] for j, a in terms), F(0))
            if math.isfinite(lo) and act < rat(lo) - vtol:
                errs.append(f"row lower viol i={i}")
            if math.isfinite(hi) and act > rat(hi) + vtol:
                errs.append(f"row upper viol i={i}")

        for j, xv in enumerate(cx):
            if xv < -vtol:
                errs.append(f"can primal neg cx[{j}]")
        for i, yv in enumerate(cy):
            if yv > vtol:
                errs.append(f"can dual pos cy[{i}]")
        for i in range(m_can):
            if dot(A_can[i], cx) > b_can[i] + vtol:
                errs.append(f"can row viol i={i}")
        for j in range(n_can):
            rc_exact = c_can[j] - sum((A_can[i][j] * cy[i] for i in range(m_can)), F(0))
            if abs(rc_exact - crc[j]) > vtol * (F(1) + abs(c_can[j])):
                errs.append(f"can rc mismatch j={j}")
            if rc_exact < -vtol * (F(1) + abs(c_can[j])):
                errs.append(f"can dual infeas j={j}")

        p_obj = dot(c_can, cx)
        d_obj = dot(b_can, cy)
        if abs(p_obj - d_obj) > vtol * (F(1) + abs(p_obj) + abs(d_obj)):
            errs.append(f"strong duality gap: {float(p_obj - d_obj)}")

        orig_obj = rat(offset) + sum((rat(vars_m[j][2]) * x[j] for j in range(n_orig)), F(0))
        if abs(orig_obj - obj) > vtol * (F(1) + abs(orig_obj)):
            errs.append("orig obj mismatch")
        exp_sobj = -obj if maximize else obj
        if sobj != exp_sobj:
            errs.append("source_objective sign mismatch")

        # Exact Fraction Gaussian elimination full-rank check on BOTH bases (for moderate m).
        bb = rec.get("bb", [])
        if len(bb) != m_orig:
            errs.append("missing/wrong bounded_basis len")
        elif m_orig <= 96:
            B_orig = [[F(0)] * m_orig for _ in range(m_orig)]
            for k, col in enumerate(bb):
                if col < n_orig:
                    for i, (_, _, terms) in enumerate(rows_m):
                        for j, a in terms:
                            if j == col:
                                B_orig[i][k] += rat(a)
                else:
                    B_orig[col - n_orig][k] = F(-1)
            if not is_full_rank_fraction(B_orig):
                errs.append("bounded_basis is RANK-DEFICIENT over Q!")

        cb = rec.get("cb", [])
        if len(cb) != m_can:
            errs.append("missing/wrong canonical basis len")
        elif m_can <= 96:
            B_can = [[F(0)] * m_can for _ in range(m_can)]
            for k, col in enumerate(cb):
                if col < n_can:
                    for i in range(m_can):
                        B_can[i][k] = A_can[i][col]
                else:
                    B_can[col - n_can][k] = F(1)
            if not is_full_rank_fraction(B_can):
                errs.append("canonical basis is RANK-DEFICIENT over Q!")

    elif st == "infeasible":
        f = [hex_to_rat(h) for h in rec["farkas"]]
        if len(f) != m_can:
            errs.append("farkas len mismatch")
            return errs
        if any(v < 0 for v in f):
            errs.append("negative farkas multiplier")
        for j in range(n_can):
            col_dot = sum((A_can[i][j] * f[i] for i in range(m_can)), F(0))
            if col_dot < -vtol:
                errs.append(f"farkas A^T f < 0 at j={j}")
        if dot(b_can, f) >= -vtol:
            errs.append(f"farkas b^T f >= -tol: {float(dot(b_can, f))}")

    elif st == "unbounded":
        r = [hex_to_rat(h) for h in rec["ray"]]
        cx = [hex_to_rat(h) for h in rec["cx"]]
        if len(r) != n_can or len(cx) != n_can:
            errs.append("ray/cx len mismatch")
            return errs
        if any(v < 0 for v in r):
            errs.append("negative ray entry")
        for i in range(m_can):
            if dot(A_can[i], r) > vtol:
                errs.append(f"ray A r > 0 at i={i}")
            if dot(A_can[i], cx) > b_can[i] + vtol:
                errs.append(f"unbounded feasible point viol i={i}")
        if dot(c_can, r) >= -vtol:
            errs.append("ray c^T r >= -tol")
    else:
        errs.append(f"unexpected status {st}")
    return errs


def effective_bounds_py(lo, hi, kind):
    if kind == 0:  # continuous
        hlo = math.isfinite(lo)
        hhi = math.isfinite(hi)
        return hlo, (rat(lo) if hlo else F(0)), hhi, (rat(hi) if hhi else F(0))
    hlo = math.isfinite(lo)
    hhi = math.isfinite(hi)
    qlo = ceil_rat(rat(lo)) if hlo else F(0)
    qhi = floor_rat(rat(hi)) if hhi else F(0)
    if kind == 1:  # binary
        if not hlo or qlo < 0:
            hlo, qlo = True, F(0)
        if not hhi or qhi > 1:
            hhi, qhi = True, F(1)
    return hlo, qlo, hhi, qhi


def verify_aggr_pair_record(rec, vars_m, rows_m):
    """Independent exact Python Fraction replay of EVERY step of AggrMirProof."""
    errs = []
    if not rec["ok"]:
        errs.append(f"expected valid pair proof, got error={rec.get('err')}")
        return errs
    if not rec["ver"]:
        errs.append("Zig proof.verify() returned false")
    if rec["ft"] != rec["fr"]:
        errs.append(f"AggrMirProof forgery accepted: {rec['fr']}/{rec['ft']}")

    n = len(vars_m)
    r1, s1, m1 = rec["r1"], rec["s1"], int(rec["m1"])
    r2, s2, m2 = rec["r2"], rec["s2"], int(rec["m2"])
    if r1 == r2 or m1 <= 0 or m2 <= 0 or math.gcd(m1, m2) != 1:
        errs.append("invalid row pair or multipliers")
        return errs

    def extract_row(r_idx, sgn):
        lo, hi, terms = rows_m[r_idx]
        a = [F(0)] * n
        for j, coeff in terms:
            q = rat(coeff)
            a[j] += (-q if sgn == "lower" else q)
        b = -(rat(lo)) if sgn == "lower" else rat(hi)
        return a, b

    a1, b1 = extract_row(r1, s1)
    a2, b2 = extract_row(r2, s2)
    agg_a = [F(m1) * a1[j] + F(m2) * a2[j] for j in range(n)]
    agg_b = F(m1) * b1 + F(m2) * b2

    cvar = rec["cvar"]
    if cvar is not None:
        if a1[cvar] == 0 or a2[cvar] == 0 or agg_a[cvar] != 0:
            errs.append(f"canceled_var={cvar} not actually canceled")

    shifts = rec["shifts"]
    shift_bnd = [F(0)] * n
    b_tilde = agg_b
    for j in range(n):
        hlo, qlo, hhi, qhi = effective_bounds_py(vars_m[j][0], vars_m[j][1], vars_m[j][3])
        if agg_a[j] == 0:
            if shifts[j] != "none":
                errs.append(f"non-none shift on zero coeff j={j}")
        elif shifts[j] == "lower":
            if not hlo:
                errs.append(f"lower shift on unbounded var j={j}")
            shift_bnd[j] = qlo
            b_tilde -= agg_a[j] * qlo
        elif shifts[j] == "upper":
            if not hhi:
                errs.append(f"upper shift on unbounded var j={j}")
            shift_bnd[j] = qhi
            b_tilde -= agg_a[j] * qhi
        else:
            errs.append(f"missing shift on active var j={j}")

    div_q = F(int(rec["div"][0]), int(rec["div"][1]))
    beta = b_tilde / div_q
    b_fl = floor_rat(beta)
    f0 = beta - b_fl
    if not (F(0) < f0 < F(1)):
        errs.append("f0 not strictly in (0, 1)")
    mir_rhs = F(int(rec["mir_rhs"][0]), int(rec["mir_rhs"][1]))
    if mir_rhs != b_fl:
        errs.append("mir_rhs mismatch")

    exp_src_rhs = b_fl
    for j in range(n):
        if agg_a[j] == 0:
            exp_mir = F(0)
        else:
            dj = agg_a[j] if shifts[j] == "lower" else -agg_a[j]
            alpha = dj / div_q
            if vars_m[j][3] != 0:
                afl = floor_rat(alpha)
                fj = alpha - afl
                exp_mir = afl if fj <= f0 else afl + (fj - f0) / (F(1) - f0)
            else:
                exp_mir = F(0) if alpha >= 0 else alpha / (F(1) - f0)
        got_mir = F(int(rec["mir_c"][j][0]), int(rec["mir_c"][j][1]))
        if got_mir != exp_mir:
            errs.append(f"mir_c[{j}] mismatch: {got_mir} != {exp_mir}")

        if shifts[j] == "lower":
            exp_src = exp_mir
            exp_src_rhs += exp_mir * shift_bnd[j]
        elif shifts[j] == "upper":
            exp_src = -exp_mir
            exp_src_rhs -= exp_mir * shift_bnd[j]
        else:
            exp_src = F(0)
        got_src = F(int(rec["src_c"][j][0]), int(rec["src_c"][j][1]))
        if got_src != exp_src:
            errs.append(f"src_c[{j}] mismatch")

    got_src_rhs = F(int(rec["src_rhs"][0]), int(rec["src_rhs"][1]))
    if got_src_rhs != exp_src_rhs:
        errs.append("src_rhs mismatch")

    scale_q = F(int(rec["scale"][0]), int(rec["scale"][1]))
    int_c = [int(v) for v in rec["int_c"]]
    int_rhs = int(rec["int_rhs"])
    if exp_src_rhs * scale_q != F(int_rhs):
        errs.append("scaled int_rhs mismatch")
    g_all = abs(int_rhs)
    for j in range(n):
        sc_j = F(int(rec["src_c"][j][0]), int(rec["src_c"][j][1]))
        if sc_j * scale_q != F(int_c[j]):
            errs.append(f"scaled int_c[{j}] mismatch")
        if int_c[j] != 0:
            g_all = math.gcd(g_all, abs(int_c[j])) if g_all != 0 else abs(int_c[j])
    if g_all != 1:
        errs.append(f"non-primitive integer cut gcd={g_all}")

    # Lossless binary64 terms & strict LP violation check.
    rhs_f = hex_to_rat(rec["rhs"])
    if rhs_f != F(int_rhs):
        errs.append("lossy f64 rhs")
    term_map = {}
    for j, ch in rec["terms"]:
        cq = hex_to_rat(ch)
        if cq != F(int_c[j]):
            errs.append(f"lossy f64 term[{j}]")
        term_map[j] = cq
    for j in range(n):
        if int_c[j] != 0 and j not in term_map:
            errs.append(f"dropped nonzero term j={j}")

    xlp = [hex_to_rat(h) for h in rec["xlp"]]
    lhs_lp = sum((term_map.get(j, F(0)) * xlp[j] for j in range(n)), F(0))
    if lhs_lp <= rhs_f:
        errs.append(f"cut not violated at x_lp: {float(lhs_lp)} <= {float(rhs_f)}")
    return errs


def feasible_with_continuous_1d(int_vals, vars_m, rows_m):
    """Exact Fraction feasibility check for models with 0 or 1 continuous variable (any bounds, incl. free!)."""
    cont_idxs = [j for j, v in enumerate(vars_m) if v[3] == 0]
    if len(cont_idxs) == 0:
        for lo, hi, terms in rows_m:
            act = sum((rat(a) * int_vals[j] for j, a in terms), F(0))
            if math.isfinite(lo) and act < rat(lo):
                return None
            if math.isfinite(hi) and act > rat(hi):
                return None
        return (None, None)

    assert len(cont_idxs) == 1
    c_idx = cont_idxs[0]
    c_lo = rat(vars_m[c_idx][0]) if math.isfinite(vars_m[c_idx][0]) else None
    c_hi = rat(vars_m[c_idx][1]) if math.isfinite(vars_m[c_idx][1]) else None

    for lo, hi, terms in rows_m:
        a_c = F(0)
        rest = F(0)
        for j, a in terms:
            if j == c_idx:
                a_c += rat(a)
            else:
                rest += rat(a) * int_vals[j]
        if a_c == 0:
            if math.isfinite(lo) and rest < rat(lo):
                return None
            if math.isfinite(hi) and rest > rat(hi):
                return None
        else:
            # lo <= rest + a_c * s <= hi
            if math.isfinite(hi):
                rhs = rat(hi) - rest
                if a_c > 0:
                    ub = rhs / a_c
                    c_hi = ub if c_hi is None else min(c_hi, ub)
                else:
                    lb = rhs / a_c
                    c_lo = lb if c_lo is None else max(c_lo, lb)
            if math.isfinite(lo):
                rhs = rat(lo) - rest
                if a_c > 0:
                    lb = rhs / a_c
                    c_lo = lb if c_lo is None else max(c_lo, lb)
                else:
                    ub = rhs / a_c
                    c_hi = ub if c_hi is None else min(c_hi, ub)
    if c_lo is not None and c_hi is not None and c_lo > c_hi:
        return None
    return (c_lo, c_hi)


def enumerate_and_check_cut(vars_m, rows_m, cut_terms, cut_rhs):
    """Exhaustively enumerates ALL feasible integer points of the ORIGINAL unrelaxed MILP
    over exact fractions.Fraction and proves `sum cut_terms * x <= cut_rhs` holds everywhere!"""
    int_idxs = [j for j, v in enumerate(vars_m) if v[3] != 0]
    cont_idxs = [j for j, v in enumerate(vars_m) if v[3] == 0]
    assert len(cont_idxs) <= 1

    ranges = []
    for j in int_idxs:
        hlo, qlo, hhi, qhi = effective_bounds_py(vars_m[j][0], vars_m[j][1], vars_m[j][3])
        assert hlo and hhi
        ranges.append((j, int(qlo), int(qhi)))

    tmap = {j: c for j, c in cut_terms}
    c_idx = cont_idxs[0] if cont_idxs else None
    c_coeff = tmap.get(c_idx, F(0)) if c_idx is not None else F(0)

    checked_pts = 0
    vals = [F(0)] * len(vars_m)

    def rec_enum(pos):
        nonlocal checked_pts
        if pos == len(ranges):
            itv = feasible_with_continuous_1d(vals, vars_m, rows_m)
            if itv is None:
                return None
            checked_pts += 1
            base_lhs = sum((tmap.get(j, F(0)) * vals[j] for j in int_idxs), F(0))
            if c_idx is None or c_coeff == 0:
                if base_lhs > cut_rhs:
                    return f"INVALID CUT! Feasible int point {vals} violates {float(base_lhs)} > {float(cut_rhs)}"
            else:
                c_lo, c_hi = itv
                # Max of base_lhs + c_coeff * s over s in [c_lo, c_hi]
                if c_coeff > 0:
                    if c_hi is None or base_lhs + c_coeff * c_hi > cut_rhs:
                        return f"INVALID CUT! Continuous upper s={c_hi} violates cut at {vals}"
                else:
                    if c_lo is None or base_lhs + c_coeff * c_lo > cut_rhs:
                        return f"INVALID CUT! Continuous lower s={c_lo} violates cut at {vals}"
            return None
        j, lo_i, hi_i = ranges[pos]
        for v in range(lo_i, hi_i + 1):
            vals[j] = F(v)
            err = rec_enum(pos + 1)
            if err is not None:
                return err
        return None

    err = rec_enum(0)
    return err, checked_pts


def brute_force_milp_exact(vars_m, rows_m, offset):
    """Exact Fraction brute-force MILP optimum for models with <= 1 continuous variable per block."""
    # General exact enumeration for models with <= 6 bounded integer variables and <= 2 independent continuous slacks.
    int_idxs = [j for j, v in enumerate(vars_m) if v[3] != 0]
    cont_idxs = [j for j, v in enumerate(vars_m) if v[3] == 0]
    ranges = []
    for j in int_idxs:
        hlo, qlo, hhi, qhi = effective_bounds_py(vars_m[j][0], vars_m[j][1], vars_m[j][3])
        ranges.append((j, int(qlo), int(qhi)))

    vals = [F(0)] * len(vars_m)
    best = None

    def check_cont():
        # Each continuous variable in our Family 3 corpus only appears in disjoint rows (no cross-continuous coupling)
        # and has zero objective cost! Check exact 1D interval feasibility independently per continuous variable.
        for c_idx in cont_idxs:
            c_lo = rat(vars_m[c_idx][0]) if math.isfinite(vars_m[c_idx][0]) else None
            c_hi = rat(vars_m[c_idx][1]) if math.isfinite(vars_m[c_idx][1]) else None
            for lo, hi, terms in rows_m:
                a_c = F(0)
                rest = F(0)
                other_c = False
                for j, a in terms:
                    if j == c_idx:
                        a_c += rat(a)
                    elif vars_m[j][3] == 0:
                        other_c = True
                    else:
                        rest += rat(a) * vals[j]
                if a_c == 0:
                    continue
                assert not other_c
                if math.isfinite(hi):
                    rhs = rat(hi) - rest
                    if a_c > 0:
                        ub = rhs / a_c
                        c_hi = ub if c_hi is None else min(c_hi, ub)
                    else:
                        lb = rhs / a_c
                        c_lo = lb if c_lo is None else max(c_lo, lb)
                if math.isfinite(lo):
                    rhs = rat(lo) - rest
                    if a_c > 0:
                        lb = rhs / a_c
                        c_lo = lb if c_lo is None else max(c_lo, lb)
                    else:
                        ub = rhs / a_c
                        c_hi = ub if c_hi is None else min(c_hi, ub)
            if c_lo is not None and c_hi is not None and c_lo > c_hi:
                return False
        # Also verify pure-integer rows!
        for lo, hi, terms in rows_m:
            if any(vars_m[j][3] == 0 for j, _ in terms):
                continue
            act = sum((rat(a) * vals[j] for j, a in terms), F(0))
            if math.isfinite(lo) and act < rat(lo):
                return False
            if math.isfinite(hi) and act > rat(hi):
                return False
        return True

    def rec(pos):
        nonlocal best
        if pos == len(ranges):
            if check_cont():
                obj = rat(offset) + sum((rat(vars_m[j][2]) * vals[j] for j in int_idxs), F(0))
                if best is None or obj < best:
                    best = obj
            return
        j, lo_i, hi_i = ranges[pos]
        for v in range(lo_i, hi_i + 1):
            vals[j] = F(v)
            rec(pos + 1)

    rec(0)
    return best


def generate_corpus():
    rng = random.Random(0x20250205)
    lp_cases = []
    warm_cases = []
    aggr_cases = []
    milp_cases = []
    singular_cases = []
    cid = 1

    # --- Family 0: 48 Hyper-Sparse Gilbert-Peierls & Markowitz LU Cold LPs ---
    # 16 banded sparse LPs (n = 16..256)
    for k, n in enumerate([16, 24, 32, 48, 64, 80, 96, 128, 160, 192, 224, 256, 32, 64, 128, 256]):
        vars_m = [(0.0, 2.0 + (k % 3), -float((j * (11 + k) + 3) % 19 + 1) / 4.0, 0) for j in range(n)]
        rows_m = []
        for i in range(n // 2):
            p = 2 * i
            if p + 3 < n:
                rows_m.append((-math.inf, 4.5 + 0.25 * (k % 4), [(p, 1.0), (p + 1, 2.0), (p + 2, 1.0), (p + 3, 1.5)]))
            if i % 4 == 0 and p + 1 < n:
                rows_m.append((1.0, 1.0, [(p, 1.0), (p + 1, 1.0)]))
        lp_cases.append({
            "id": cid, "family": 0, "vars": vars_m, "rows": rows_m,
            "maximize": (k % 5 == 0), "offset": float(k - 3) * 0.5, "tol": 1e-8,
            "lu_max_updates": [4, 8, 16, 64][k % 4], "dse_refresh": [8, 32, 128, 256][k % 4],
            "run_dense_parity": True, "expect_status": "optimal",
        })
        cid += 1

    # 12 coupled multi-band LPs (heavy fill-in, stresses Markowitz degree buckets & FT+GP parity)
    for k, n in enumerate([32, 40, 48, 56, 64, 72, 80, 96, 112, 128, 64, 96]):
        vars_m = [(0.0, 3.0, -float((j * (17 + k) + 5) % 29 + 1) / 4.0, 0) for j in range(n)]
        rows_m = []
        for i in range(n // 2):
            p = 2 * i
            terms = [
                (p % n, 1.0), ((p + 1) % n, 2.0), ((p + 7) % n, 1.5),
                ((p + 19) % n, 0.5), ((p + 37) % n, 1.0),
            ]
            # Merge duplicate indices if n is small
            agg = {}
            for j, a in terms:
                agg[j] = agg.get(j, 0.0) + a
            rows_m.append((-math.inf, 6.0, sorted(agg.items())))
            if i % 3 == 0:
                agg2 = {}
                for j, a in [(p % n, 1.0), ((p + 3) % n, -0.5), ((p + 13) % n, 1.0)]:
                    agg2[j] = agg2.get(j, 0.0) + a
                rows_m.append((1.0, 4.0, sorted(agg2.items())))
        lp_cases.append({
            "id": cid, "family": 0, "vars": vars_m, "rows": rows_m,
            "maximize": False, "offset": 0.0, "tol": 1e-8,
            "lu_max_updates": [4, 8, 16, 64][k % 4], "dse_refresh": [4, 16, 64, 256][k % 4],
            "run_dense_parity": True, "expect_status": "optimal",
        })
        cid += 1

    # 8 ill-scaled / mixed-bound (ranged/free/fixed/upper-only) LPs
    for k in range(8):
        scale = float(2 ** (8 * (k % 3)))
        vars_m = [
            (0.0, 5.0, -3.0, 0),
            (-math.inf, 4.0, 1.5, 0),
            (-math.inf, math.inf, 0.5, 0),
            (1.0, 1.0, 2.0, 0),
            (0.0, 6.0, -2.5, 0),
            (-2.0, 3.0, -1.0, 0),
        ]
        rows_m = [
            (-math.inf, 8.0 * scale, [(0, 1.0 * scale), (2, 1.0 * scale), (4, 1.0 * scale)]),
            (2.0, 7.0, [(0, 1.0), (1, -1.0), (2, 1.0), (5, 0.5)]),
            (1.0, 1.0, [(2, 1.0), (3, 1.0), (5, -1.0)]),
            (-math.inf, 5.0, [(4, 1.0), (5, 1.0)]),
        ]
        lp_cases.append({
            "id": cid, "family": 0, "vars": vars_m, "rows": rows_m,
            "maximize": (k % 2 == 1), "offset": float(k) * 0.25, "tol": 1e-8,
            "lu_max_updates": 4, "dse_refresh": 8,
            "run_dense_parity": True, "expect_status": "optimal",
        })
        cid += 1

    # 6 infeasible LPs (Farkas certificate under hyper-sparse clear_rho=false!)
    for k in range(6):
        n = 8 + 2 * k
        vars_m = [(0.0, 4.0, -float(j + 1), 0) for j in range(n)]
        rows_m = [
            (-math.inf, 2.0, [(0, 1.0), (1, 1.0)]),
            (3.0 + 0.5 * k, math.inf, [(0, 1.0), (1, 1.0)]),
            (-math.inf, 5.0, [(2, 1.0), (3, 1.0)]),
        ]
        lp_cases.append({
            "id": cid, "family": 0, "vars": vars_m, "rows": rows_m,
            "maximize": False, "offset": 0.0, "tol": 1e-8,
            "lu_max_updates": 8, "dse_refresh": 16,
            "run_dense_parity": True, "expect_status": "infeasible",
        })
        cid += 1

    # 6 unbounded LPs (recession ray under hyper-sparse!)
    for k in range(6):
        n = 6 + k
        vars_m = [(0.0, math.inf, -float(j + 1) / 2.0, 0) for j in range(n)]
        rows_m = [
            (-math.inf, 10.0, [(0, 1.0), (1, -2.0), (2, 1.0)]),
            (-math.inf, 8.0, [(1, -1.0), (2, 1.0), (3, 1.0)]),
        ]
        lp_cases.append({
            "id": cid, "family": 0, "vars": vars_m, "rows": rows_m,
            "maximize": False, "offset": 0.0, "tol": 1e-8,
            "lu_max_updates": 8, "dse_refresh": 16,
            "run_dense_parity": True, "expect_status": "unbounded",
        })
        cid += 1

    # --- Family 1: 24 Warm-Start Bound + Cut Reoptimization Chains (48 warm steps) ---
    for k in range(24):
        n = 16 + 4 * (k % 6)
        vars_m = [(0.0, 3.0, -float((j * 7 + k + 2) % 13 + 1) / 4.0, 0) for j in range(n)]
        rows_m = []
        for i in range(n // 2):
            p = 2 * i
            if p + 3 < n:
                rows_m.append((-math.inf, 5.0, [(p, 1.0), (p + 1, 1.5), (p + 2, 1.0), (p + 3, 1.0)]))
        step1_bounds = [(0, False, 0.0, True, 1.0), (1, True, 0.5, False, 0.0)]
        step1_cuts = [(-math.inf, 2.5, [(0, 1.0), (2, 1.0), (3, 1.0)])]
        if k % 4 == 3:
            # Step 2 induces infeasibility cleanly
            step2_bounds = [(0, True, 0.5, True, 0.5)]
            step2_cuts = [(10.0, math.inf, [(0, 1.0), (1, 1.0)])]
            exp2 = "infeasible"
        else:
            step2_bounds = [(2, False, 0.0, True, 1.25)]
            step2_cuts = [(-math.inf, 3.0, [(1, 1.0), (3, 1.5), (4, 1.0)])]
            exp2 = "optimal"
        warm_cases.append({
            "id": cid, "family": 1, "vars": vars_m, "rows": rows_m,
            "maximize": False, "offset": 0.0, "tol": 1e-8,
            "lu_max_updates": [4, 8, 16, 64][k % 4], "dse_refresh": 16,
            "steps": [
                {"bounds": step1_bounds, "cuts": step1_cuts, "expect_status": "optimal"},
                {"bounds": step2_bounds, "cuts": step2_cuts, "expect_status": exp2},
            ],
        })
        cid += 1

    # --- Family 2: 48 Exact-Rational 2-Row Aggregated MIR Cut Cases ---
    # 2A: 16 Continuous-slack cancellation cases (unit & non-unit multipliers, bounded s >= 0)
    mult_pairs = [(1, 1), (1, 2), (2, 1), (1, 3), (3, 1), (2, 3), (3, 2), (3, 4),
                  (4, 3), (2, 5), (5, 2), (1, 4), (4, 1), (3, 5), (5, 3), (1, 5)]
    for k, (w1, w2) in enumerate(mult_pairs):
        # Construct 2 rows where w1*row0 + w2*row1 cancels s with exact rational coefficients!
        # Row 0: a0*x0 - w2*s <= b0, Row 1: a1*x1 + w1*s <= b1
        # Sum: (w1*a0)*x0 + (w2*a1)*x1 <= w1*b0 + w2*b1.
        # Choose a0 = 2*w2, a1 = 2*w1 => aggregated coeff = 2*w1*w2 on both x0 and x1!
        # Choose w1*b0 + w2*b1 = 2*w1*w2*K + w1*w2 (half-integer after div by 2*w1*w2!)
        # Wait: ensure w1*b0 + w2*b1 = (2*K + 1)*w1*w2 by setting b0 = w2*(K + 0.5) => dyadic!
        # Wait: 0.5 is exact binary64!
        # Check: w1*b0 + w2*b1 = w1*w2*(K + 0.5) + w2*w1*K = w1*w2*(2K + 0.5) => beta = K + 0.25 (fractional!)
        # Even cleaner: set b0 = w2 * 1.5, b1 = w1 * 1.0 => sum = 2.5 * w1 * w2 => div by (2*w1*w2) => beta = 1.25 or 2.5!
        # Wait: let's set a0 = 2*w2, a1 = 2*w1, b0 = 3.0*w2, b1 = 2.0*w1:
        # w1*row0 + w2*row1: 2*w1*w2*x0 + 2*w1*w2*x1 <= 5*w1*w2 => div 2*w1*w2 => x0 + x1 <= 2.5 => x0 + x1 <= 2!
        # At x0=2, s = (2*w2*2 - 3*w2)/w2 = 1 => x1 = (2*w1 - w1*1)/(2*w1) = 0.5 => x0+x1 = 2.5 > 2 (violated by 0.5!).
        vars_m = [
            (0.0, 2.0, -2.0 - 0.25 * (k % 3), 2),  # x0 integer in [0, 2]
            (0.0, 2.0, -1.0, 2),                    # x1 integer in [0, 2]
            (0.0, 10.0, 0.0, 0),                    # s >= 0 continuous
        ]
        rows_m = [
            (-math.inf, 3.0 * w2, [(0, 2.0 * w2), (2, -float(w2))]),
            (-math.inf, 2.0 * w1, [(1, 2.0 * w1), (2, float(w1))]),
        ]
        aggr_cases.append({
            "id": cid, "vars": vars_m, "rows": rows_m, "maximize": False, "offset": 0.0,
            "check_pair": True, "row_1": 0, "sign_1": 0, "row_2": 1, "sign_2": 0,
            "mult_1": w1, "mult_2": w2, "has_cvar": True, "cvar": 2,
            "expect_added": 1,
        })
        cid += 1

    # 2B: 12 FREE continuous variable cancellation cases (s in (-inf, +inf)!)
    for k, (w1, w2) in enumerate([(1, 1), (2, 1), (1, 2), (3, 2), (2, 3), (3, 1),
                                  (1, 3), (4, 3), (3, 4), (5, 2), (2, 5), (5, 4)]):
        # Row 0: 2*w2*x0 - (1.5*w2)*s <= 3*w2, Row 1: 2*w1*x1 + (1.5*w1)*s <= 2*w1 (dyadic 1.5!)
        # Exact cancel: w1*row0 + w2*row1 => 2*w1*w2*(x0 + x1) <= 5*w1*w2 => x0 + x1 <= 2!
        vars_m = [
            (0.0, 3.0, -2.5, 2),
            (0.0, 3.0, -1.0, 2),
            (-math.inf, math.inf, 0.0, 0),  # FREE continuous variable!
        ]
        rows_m = [
            (-math.inf, 3.0 * w2, [(0, 2.0 * w2), (2, -1.5 * w2)]),
            (-math.inf, 2.0 * w1, [(1, 2.0 * w1), (2, 1.5 * w1)]),
        ]
        aggr_cases.append({
            "id": cid, "vars": vars_m, "rows": rows_m, "maximize": False, "offset": 0.0,
            "check_pair": True, "row_1": 0, "sign_1": 0, "row_2": 1, "sign_2": 0,
            "mult_1": w1, "mult_2": w2, "has_cvar": True, "cvar": 2,
            "expect_added": 1,
        })
        cid += 1

    # 2C: 10 Lower-oriented (`>=` / equality) cancellation cases (tests sign_1 == .lower / sign_2 == .lower!)
    for k in range(10):
        w1, w2 = [(1, 1), (2, 1), (1, 2), (3, 2), (2, 3)][k % 5]
        # Row 0 (`>=`): -2*w2*x0 + w2*s >= -3*w2  <=>  2*w2*x0 - w2*s <= 3*w2 (sign_1 = .lower!)
        # Row 1 (`<=`):  2*w1*x1 + w1*s <=  2*w1  (sign_2 = .upper!)
        vars_m = [
            (0.0, 2.0, -2.0, 2),
            (0.0, 2.0, -1.0, 2),
            (0.0, 10.0, 0.0, 0),
        ]
        if k % 2 == 0:
            rows_m = [
                (-3.0 * w2, math.inf, [(0, -2.0 * w2), (2, float(w2))]),
                (-math.inf, 2.0 * w1, [(1, 2.0 * w1), (2, float(w1))]),
            ]
            s1, s2 = 1, 0
        else:
            # Equality row 0 & lower row 1
            rows_m = [
                (-math.inf, 3.0 * w2, [(0, 2.0 * w2), (2, -float(w2))]),
                (-2.0 * w1, math.inf, [(1, -2.0 * w1), (2, -float(w1))]),
            ]
            s1, s2 = 0, 1
        aggr_cases.append({
            "id": cid, "vars": vars_m, "rows": rows_m, "maximize": False, "offset": 0.0,
            "check_pair": True, "row_1": 0, "sign_1": s1, "row_2": 1, "sign_2": s2,
            "mult_1": w1, "mult_2": w2, "has_cvar": True, "cvar": 2,
            "expect_added": 1,
        })
        cid += 1

    # 2D: 10 Tier-3 (1, 1) shared-integer & multi-integer-variable 2-row aggregations (incl. binaries!)
    for k in range(10):
        # Row 0: 2*x0 + x1 <= 3, Row 1: x1 + 2*x2 <= 2, x0,x1,x2 integer in [0, 2]
        # LP optimum for min -1.5*x0 - 1.25*x1 - 1.5*x2: (0.75, 1.5, 0.25) -> 2*x0+2*x1+2*x2 <= 5 -> x0+x1+x2 <= 2!
        # Vary costs slightly to keep (0.75, 1.5, 0.25) or similar fractional vertex optimal!
        c0 = -1.5 - 0.125 * (k % 3)
        c1 = -1.25 - 0.0625 * (k % 2)
        c2 = -1.5
        vars_m = [
            (0.0, 2.0, c0, 2),
            (0.0, 2.0, c1, 2),
            (0.0, 2.0, c2, 2),
        ]
        rows_m = [
            (-math.inf, 3.0, [(0, 2.0), (1, 1.0)]),
            (-math.inf, 2.0, [(1, 1.0), (2, 2.0)]),
            # Extra row making (1, 1, 0.5) or (0.75, 1.5, 0.25) unique vertex: x0 + x2 <= 1.0 + 0.125*(k%2)?
            # Wait: without extra row, at min -1.5*x0 - 1.25*x1 - 1.5*x2:
            # x1=0 => x0=1.5, x2=1 => obj = -3.75 (x0+x1+x2 = 2.5 > 2!).
            # x1=1 => x0=1, x2=0.5 => obj = -3.50.
            # x1=2 => x0=0.5, x2=0 => obj = -3.25.
            # So with c0=-1.5, c1=-1.25, c2=-1.5, LP opt is (1.5, 0, 1.0) where x0+x1+x2=2.5 > 2 AND BOTH rows are tight!
        ]
        aggr_cases.append({
            "id": cid, "vars": vars_m, "rows": rows_m, "maximize": False, "offset": 0.0,
            "check_pair": True, "row_1": 0, "sign_1": 0, "row_2": 1, "sign_2": 0,
            "mult_1": 1, "mult_2": 1, "has_cvar": False, "cvar": 0,
            "expect_added": 1,
        })
        cid += 1

    # --- Family 3: 24 Opt-In MILP exact_aggr_cuts=true (1T == 2T) vs false ---
    for k in range(24):
        # 2-block continuous-canceling MILP (4 integer vars in [0, 3], 2 continuous slacks)
        # Small enough for EXACT Python Fraction brute-force optimality check!
        free_s = (k % 3 == 0)
        w1 = 2 if (k % 4 == 1) else 1
        w2 = 1
        vars_m = [
            (0.0, 2.0, -float(3 + (k % 4)) / 2.0, 2),
            (0.0, 2.0, -float(1 + (k % 3)) / 2.0, 2),
            (-math.inf if free_s else 0.0, math.inf if free_s else 8.0, 0.0, 0),
            (0.0, 2.0, -float(2 + ((k + 1) % 4)) / 2.0, 2),
            (0.0, 2.0, -float(1 + ((k + 2) % 3)) / 2.0, 2),
            (-math.inf if free_s else 0.0, math.inf if free_s else 8.0, 0.0, 0),
        ]
        rows_m = [
            (-math.inf, 3.0 * w2, [(0, 2.0 * w2), (2, -float(w2))]),
            (-math.inf, 2.0 * w1, [(1, 2.0 * w1), (2, float(w1))]),
            (-math.inf, 3.0 * w2, [(3, 2.0 * w2), (5, -float(w2))]),
            (-math.inf, 2.0 * w1, [(4, 2.0 * w1), (5, float(w1))]),
            (-math.inf, 4.5 if k % 2 == 0 else 4.75, [(0, 1.0), (1, 1.0), (3, 1.0), (4, 1.0)]),
        ]
        milp_cases.append({
            "id": cid, "family": 3, "vars": vars_m, "rows": rows_m,
            "maximize": False, "offset": float(k % 5) * 0.25,
        })
        cid += 1

    # --- Family 4: 18 Forged Singular / Dual-Violating Basis Witnesses ---
    for k in range(18):
        M = float([3, 7, 13, 49, 784, 65536][k % 6])
        if k < 9:
            # Rank-1 singular 2x2 basis forged onto well-posed LP
            vars_m = [(0.0, 5.0, -1.0, 0), (0.0, 5.0, -1.0, 0), (0.0, 5.0, -0.5, 0)]
            rows_m = [
                (-math.inf, 4.0, [(0, M), (1, M), (2, 1.0)]),
                (-math.inf, 4.0, [(0, M), (1, M), (2, 2.0)]),
            ]
            singular_cases.append({
                "id": cid, "vars": vars_m, "rows": rows_m,
                "basis": [0, 1], "col_status": [0, 0, 1, 2, 2],
                "x": [0.0, 0.0, 0.0], "y": [0.0, 0.0], "rc": [0.0, 0.0, 0.0],
            })
        else:
            # Duplicate column basis forgery
            vars_m = [(0.0, 5.0, -2.0, 0), (0.0, 5.0, -3.0, 0)]
            rows_m = [
                (-math.inf, 4.0, [(0, 1.0), (1, 2.0)]),
                (-math.inf, 5.0, [(0, 2.0), (1, 1.0)]),
            ]
            singular_cases.append({
                "id": cid, "vars": vars_m, "rows": rows_m,
                "basis": [0, 0], "col_status": [0, 1, 2, 2],
                "x": [1.0, 1.0], "y": [-1.0, -1.0], "rc": [0.0, 0.0],
            })
        cid += 1

    return lp_cases, warm_cases, aggr_cases, milp_cases, singular_cases


def zig_f64(v: float) -> str:
    if math.isinf(v):
        return "inf" if v > 0 else "-inf"
    return f"@as(f64, @bitCast(@as(u64, 0x{struct.unpack('>Q', struct.pack('>d', v))[0]:016x})))"


def fmt_vars(vars_m) -> str:
    return "&.{" + ",".join(
        f".{{.lo={zig_f64(lo)},.hi={zig_f64(hi)},.cost={zig_f64(c)},.kind={k}}}"
        for lo, hi, c, k in vars_m
    ) + "}"


def fmt_rows(rows_m) -> str:
    out = []
    for lo, hi, terms in rows_m:
        tstr = "&.{" + ",".join(f".{{.j={j},.a={zig_f64(a)}}}" for j, a in terms) + "}"
        out.append(f".{{.lo={zig_f64(lo)},.hi={zig_f64(hi)},.terms={tstr}}}")
    return "&.{" + ",".join(out) + "}"


def emit_zig_corpus(path: Path, lp_cases, warm_cases, aggr_cases, milp_cases, singular_cases):
    lines = [
        'const inf = @import("std").math.inf(f64);',
        "pub const VarSpec = struct { lo: f64, hi: f64, cost: f64, kind: u8 };",
        "pub const TermSpec = struct { j: usize, a: f64 };",
        "pub const RowSpec = struct { lo: f64, hi: f64, terms: []const TermSpec };",
        "pub const BoundSpec = struct { j: usize, set_lo: bool, lo: f64, set_hi: bool, hi: f64 };",
        "pub const StepSpec = struct { bounds: []const BoundSpec, cuts: []const RowSpec };",
        "pub const LpCase = struct { id: usize, family: usize, vars: []const VarSpec, rows: []const RowSpec, maximize: bool, offset: f64, tol: f64, lu_max_updates: usize, dse_refresh: usize, run_dense_parity: bool };",
        "pub const WarmCase = struct { id: usize, family: usize, vars: []const VarSpec, rows: []const RowSpec, maximize: bool, offset: f64, tol: f64, lu_max_updates: usize, dse_refresh: usize, steps: []const StepSpec };",
        "pub const AggrCase = struct { id: usize, vars: []const VarSpec, rows: []const RowSpec, maximize: bool, offset: f64, check_pair: bool, row_1: usize, sign_1: u8, row_2: usize, sign_2: u8, mult_1: i128, mult_2: i128, has_cvar: bool, cvar: usize };",
        "pub const MilpCase = struct { id: usize, family: usize, vars: []const VarSpec, rows: []const RowSpec, maximize: bool, offset: f64 };",
        "pub const SingularCase = struct { id: usize, vars: []const VarSpec, rows: []const RowSpec, basis: []const usize, col_status: []const u8, x: []const f64, y: []const f64, rc: []const f64 };",
        "pub const lp_cases = [_]LpCase{",
    ]
    for c in lp_cases:
        lines.append(
            f"  .{{.id={c['id']},.family={c['family']},.vars={fmt_vars(c['vars'])},.rows={fmt_rows(c['rows'])},"
            f".maximize={'true' if c['maximize'] else 'false'},.offset={zig_f64(c['offset'])},.tol={zig_f64(c['tol'])},"
            f".lu_max_updates={c['lu_max_updates']},.dse_refresh={c['dse_refresh']},"
            f".run_dense_parity={'true' if c['run_dense_parity'] else 'false'}}},"
        )
    lines.append("};")

    lines.append("pub const warm_cases = [_]WarmCase{")
    for c in warm_cases:
        s_items = []
        for st in c["steps"]:
            bstr = "&.{" + ",".join(
                f".{{.j={j},.set_lo={'true' if sl else 'false'},.lo={zig_f64(lo)},.set_hi={'true' if sh else 'false'},.hi={zig_f64(hi)}}}"
                for j, sl, lo, sh, hi in st["bounds"]
            ) + "}"
            s_items.append(f".{{.bounds={bstr},.cuts={fmt_rows(st['cuts'])}}}")
        lines.append(
            f"  .{{.id={c['id']},.family={c['family']},.vars={fmt_vars(c['vars'])},.rows={fmt_rows(c['rows'])},"
            f".maximize={'true' if c['maximize'] else 'false'},.offset={zig_f64(c['offset'])},.tol={zig_f64(c['tol'])},"
            f".lu_max_updates={c['lu_max_updates']},.dse_refresh={c['dse_refresh']},.steps=&.{{{','.join(s_items)}}}}},"
        )
    lines.append("};")

    lines.append("pub const aggr_cases = [_]AggrCase{")
    for c in aggr_cases:
        lines.append(
            f"  .{{.id={c['id']},.vars={fmt_vars(c['vars'])},.rows={fmt_rows(c['rows'])},"
            f".maximize={'true' if c['maximize'] else 'false'},.offset={zig_f64(c['offset'])},"
            f".check_pair={'true' if c['check_pair'] else 'false'},.row_1={c['row_1']},.sign_1={c['sign_1']},"
            f".row_2={c['row_2']},.sign_2={c['sign_2']},.mult_1={c['mult_1']},.mult_2={c['mult_2']},"
            f".has_cvar={'true' if c['has_cvar'] else 'false'},.cvar={c['cvar']}}},"
        )
    lines.append("};")

    lines.append("pub const milp_cases = [_]MilpCase{")
    for c in milp_cases:
        lines.append(
            f"  .{{.id={c['id']},.family={c['family']},.vars={fmt_vars(c['vars'])},.rows={fmt_rows(c['rows'])},"
            f".maximize={'true' if c['maximize'] else 'false'},.offset={zig_f64(c['offset'])}}},"
        )
    lines.append("};")

    lines.append("pub const singular_cases = [_]SingularCase{")
    for sc in singular_cases:
        bstr = "&.{" + ",".join(str(v) for v in sc["basis"]) + "}"
        csstr = "&.{" + ",".join(str(v) for v in sc["col_status"]) + "}"
        xstr = "&.{" + ",".join(zig_f64(v) for v in sc["x"]) + "}"
        ystr = "&.{" + ",".join(zig_f64(v) for v in sc["y"]) + "}"
        rstr = "&.{" + ",".join(zig_f64(v) for v in sc["rc"]) + "}"
        lines.append(
            f"  .{{.id={sc['id']},.vars={fmt_vars(sc['vars'])},.rows={fmt_rows(sc['rows'])},"
            f".basis={bstr},.col_status={csstr},.x={xstr},.y={ystr},.rc={rstr}}},"
        )
    lines.append("};")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zig", default=ZIG_DEFAULT)
    ap.add_argument("--work-dir", default="/tmp/ex025-oracle-work")
    ap.add_argument("--modes", nargs="+", default=["Debug", "ReleaseSafe", "ReleaseFast"])
    args = ap.parse_args()

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    corpus_zig = work / "oracle_cases_v025.zig"
    lp_cases, warm_cases, aggr_cases, milp_cases, singular_cases = generate_corpus()
    emit_zig_corpus(corpus_zig, lp_cases, warm_cases, aggr_cases, milp_cases, singular_cases)
    corpus_sha = hashlib.sha256(corpus_zig.read_bytes()).hexdigest()

    lp_by_id = {c["id"]: c for c in lp_cases}
    warm_by_id = {c["id"]: c for c in warm_cases}
    aggr_by_id = {c["id"]: c for c in aggr_cases}
    milp_by_id = {c["id"]: c for c in milp_cases}
    mode_digests = {}

    for mode in args.modes:
        bin_path = work / f"v025_oracle_{mode}"
        cache_dir = work / f"cache_{mode}"
        global_dir = work / f"global_{mode}"
        cmd = [
            args.zig, "build-exe",
            f"-O{mode}",
            "--dep", "extremum",
            "--dep", "oracle_cases_v025",
            f"-Mroot={ROOT / 'bench' / 'v025_oracle.zig'}",
            f"-Mextremum={ROOT / 'src' / 'root.zig'}",
            f"-Moracle_cases_v025={corpus_zig}",
            f"-femit-bin={bin_path}",
            "--cache-dir", str(cache_dir),
            "--global-cache-dir", str(global_dir),
        ]
        subprocess.run(cmd, check=True)
        raw = subprocess.check_output([str(bin_path)], text=True)
        rec_sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        mode_digests[mode] = rec_sha

        records = [json.loads(line) for line in raw.splitlines() if line.strip()]
        lp_recs = {}
        violations = 0
        cold_fb = 0
        forg_t = 0
        forg_r = 0
        aggr_cuts_checked = 0
        int_pts_checked = 0
        sing_rej = 0
        sing_tot = 0
        warm_steps_cnt = 0

        for r in records:
            tag = r["tag"]
            if tag == "L":
                forg_t += r["ft"]
                forg_r += r["fr"]
                if r["cold"]:
                    cold_fb += 1
                cid = r["id"]
                if cid in lp_by_id:
                    c = lp_by_id[cid]
                    errs = verify_lp_record(r, c["vars"], c["rows"], c["maximize"], c["offset"], c["tol"], c.get("expect_status"))
                    if errs:
                        violations += len(errs)
                        print(f"[{mode}] LP id={cid} step={r['step']} VIOLATION: {errs}")
                    lp_recs[(cid, r["step"])] = r
                elif cid in warm_by_id:
                    c = warm_by_id[cid]
                    vars_m = list(c["vars"])
                    rows_m = list(c["rows"])
                    exp_st = "optimal"
                    if r["step"] > 0:
                        warm_steps_cnt += 1
                        for s_i in range(r["step"]):
                            st_spec = c["steps"][s_i]
                            for j, sl, lo, sh, hi in st_spec["bounds"]:
                                old_lo, old_hi, cost, kind = vars_m[j]
                                nlo = max(old_lo, lo) if sl else old_lo
                                nhi = min(old_hi, hi) if sh else old_hi
                                vars_m[j] = (nlo, nhi, cost, kind)
                            rows_m.extend(st_spec["cuts"])
                            exp_st = st_spec["expect_status"]
                    errs = verify_lp_record(r, vars_m, rows_m, c["maximize"], c["offset"], c["tol"], exp_st)
                    if errs:
                        violations += len(errs)
                        print(f"[{mode}] WARM id={cid} step={r['step']} VIOLATION: {errs}")

            elif tag == "A":
                forg_t += r.get("ft", 0)
                forg_r += r.get("fr", 0)
                c = aggr_by_id[r["id"]]
                errs = verify_aggr_pair_record(r, c["vars"], c["rows"])
                if errs:
                    violations += len(errs)
                    print(f"[{mode}] AGGR PAIR id={r['id']} VIOLATION: {errs}")
                else:
                    cut_terms = [(j, hex_to_rat(ch)) for j, ch in r["terms"]]
                    cut_rhs = hex_to_rat(r["rhs"])
                    inv_err, npts = enumerate_and_check_cut(c["vars"], c["rows"], cut_terms, cut_rhs)
                    int_pts_checked += npts
                    aggr_cuts_checked += 1
                    if inv_err is not None:
                        violations += 1
                        print(f"[{mode}] AGGR PAIR id={r['id']} SOUNDNESS VIOLATION: {inv_err}")

            elif tag == "B":
                c = aggr_by_id[r["id"]]
                if r["rej"] != 0:
                    violations += 1
                    print(f"[{mode}] AGGR BATCH id={r['id']} unexpected rejected_source={r['rej']}")
                if r["added"] < c["expect_added"]:
                    violations += 1
                    print(f"[{mode}] AGGR BATCH id={r['id']} expected >= {c['expect_added']} cuts, got {r['added']}")
                xlp = [hex_to_rat(h) for h in r["xlp"]]
                for cut in r["cuts"]:
                    cut_terms = [(j, hex_to_rat(ch)) for j, ch in cut["terms"]]
                    cut_rhs = hex_to_rat(cut["rhs"])
                    lhs_lp = sum((cq * xlp[j] for j, cq in cut_terms), F(0))
                    if lhs_lp <= cut_rhs:
                        violations += 1
                        print(f"[{mode}] AGGR BATCH id={r['id']} cut not violated at x_lp")
                    inv_err, npts = enumerate_and_check_cut(c["vars"], c["rows"], cut_terms, cut_rhs)
                    int_pts_checked += npts
                    aggr_cuts_checked += 1
                    if inv_err is not None:
                        violations += 1
                        print(f"[{mode}] AGGR BATCH id={r['id']} SOUNDNESS VIOLATION: {inv_err}")

            elif tag == "M":
                c = milp_by_id[r["id"]]
                bf = brute_force_milp_exact(c["vars"], c["rows"], c["offset"])
                if not (r["fb"] and r["fa1"] and r["fa2"]):
                    violations += 1
                    print(f"[{mode}] MILP id={r['id']} zero-tol feasibility failed")
                if r["cuts_b"] != 0:
                    violations += 1
                    print(f"[{mode}] MILP id={r['id']} default exact_aggr_cuts=false admitted {r['cuts_b']} cuts!")
                if r["cuts_a1"] < 1:
                    violations += 1
                    print(f"[{mode}] MILP id={r['id']} opt-in exact_aggr_cuts=true admitted 0 cuts!")
                if bf is None:
                    if not (r["sb"] == "infeasible" and r["sa1"] == "infeasible" and r["sa2"] == "infeasible"):
                        violations += 1
                        print(f"[{mode}] MILP id={r['id']} expected infeasible")
                else:
                    if not (r["sb"] == "optimal" and r["sa1"] == "optimal" and r["sa2"] == "optimal"):
                        violations += 1
                        print(f"[{mode}] MILP id={r['id']} expected optimal")
                    else:
                        ob = hex_to_rat(r["ob"])
                        oa1 = hex_to_rat(r["oa1"])
                        oa2 = hex_to_rat(r["oa2"])
                        if ob != bf or oa1 != bf or oa2 != bf:
                            violations += 1
                            print(f"[{mode}] MILP id={r['id']} exact brute-force mismatch: bf={bf}, ob={ob}, oa1={oa1}, oa2={oa2}")

            elif tag == "S":
                sing_tot += 1
                if r["rej"]:
                    sing_rej += 1
                else:
                    violations += 1
                    print(f"[{mode}] SINGULAR id={r['id']} ACCEPTED!")

        # Exact hyper-sparse (step=0) vs dense (step=1) bit-for-bit parity check on Family 0!
        for c in lp_cases:
            if not c["run_dense_parity"]:
                continue
            r0 = lp_recs[(c["id"], 0)]
            r1 = lp_recs[(c["id"], 1)]
            if r0["st"] != r1["st"] or r0["obj"] != r1["obj"] or r0["p2"] != r1["p2"] or r0["x"] != r1["x"]:
                violations += 1
                print(
                    f"[{mode}] HYPER-SPARSE vs DENSE PARITY DIFF id={c['id']}: "
                    f"st=({r0['st']},{r1['st']}) p2=({r0['p2']},{r1['p2']}) obj=({r0['obj']},{r1['obj']})"
                )

        print(
            f"[{mode}] PASS={violations == 0} cases={len(lp_cases) + len(warm_cases) + len(aggr_cases) + len(milp_cases) + sing_tot} "
            f"(lp={len(lp_cases)}, warm_steps={warm_steps_cnt}, aggr={len(aggr_cases)}, aggr_cuts_checked={aggr_cuts_checked}, "
            f"int_pts_checked={int_pts_checked}, milp={len(milp_cases)}, singular={sing_rej}/{sing_tot}) "
            f"forgeries_rej={forg_r}/{forg_t} cold_fb={cold_fb} violations={violations} sha256={rec_sha}"
        )
        if violations != 0 or cold_fb != 0 or forg_r != forg_t or sing_rej != sing_tot:
            raise SystemExit(1)

    digests = set(mode_digests.values())
    if len(digests) != 1:
        print("CROSS-MODE DIGEST MISMATCH:", mode_digests)
        raise SystemExit(1)
    print(f"ALL MODES IDENTICAL ({' == '.join(args.modes)}): record_sha256={next(iter(digests))} corpus_sha256={corpus_sha}")


if __name__ == "__main__":
    main()
