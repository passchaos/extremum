#!/usr/bin/env python3
"""Independent stdlib-only fractions.Fraction adversarial oracle for Extremum v0.2.6.

Covers all v0.2.6 engineering pillars across 5 families (162 adversarial cases):
  0: 48 Koberstein Long-Step BFRT + Pure Zero-Cost Bound Flips + Hyper-Sparse Dirty-Row
        InfeasHeap Dual Pricing Cold LPs (bfrt+hyper vs no_bfrt+hyper vs bfrt+dense parity;
        boxed sparse n=16..256, degenerate zero-cost ranged LPs triggering pure flips,
        ill-scaled/ranged/fixed/free/maximize/offset, infeasible Farkas, unbounded rays,
        allow_cold_fallback=false, exact Fraction Gaussian elimination on BOTH bases).
  1: 24 Warm-Start Bound & Cut Re-Optimization Chains (48 warm steps) under Koberstein BFRT +
        dirty-row InfeasHeap + Forrest-Tomlin + DSE (optimal & infeasible branches).
  2: 48 Exact-Rational `{0, 1/2}` Chvatal-Gomory Cuts (deriveSubset + separateVerifiedOnOriginal):
        - 3-, 5-, 7-, 9-cycle odd-hole stable-set cuts (where 1-row MIR & 2-row aggr emit 0!)
        - Non-bipartite Edmonds blossom matching cuts with `.lower_half` bridge elimination
        - 2-matching odd-tooth routing cuts (even-RHS handles + odd-RHS teeth), `.upper_half`
          upper-bound parity shifts, `.lower`-oriented (`>=` / equality) rows
        - Dyadic fractional coefficients (`0.5`, `0.25`, `1.5`), negative/general integer bounds,
          and exact continuous-variable cancellation across selected rows
        - Independent Python Fraction replay of EVERY step of `ZeroHalfProof`
        - EXHAUSTIVE Python Fraction enumeration of EVERY feasible integer solution of the
          ORIGINAL unrelaxed MILP confirming 0 invalid cuts (100% soundness!)
        - Adversarial `ZeroHalfProof` forgeries (100% rejected!)
  3: 24 Opt-In MILP `exact_zero_half_cuts=true` (1T == 2T parity, root + bounded subtree)
        vs default `exact_zero_half_cuts=false` (exact Python Fraction brute-force integer
        optimum match, zero-tolerance feasibility).
  4: 18 Forged Singular Basis Witnesses & Adversarial `{0, 1/2}` Forged-Proof Cases
        (100% rejected by unchanged Banach verifier and `ZeroHalfProof.verify`).

Verifies bit-exact identical canonical record digests across Debug == ReleaseSafe == ReleaseFast
with 0 violations, 0 cold fallbacks, 0 invalid cuts, 0 noncanonical -0.0, and 100% forgery rejections.
"""
from __future__ import annotations

import argparse
from fractions import Fraction as F
import hashlib
import itertools
import json
import math
from pathlib import Path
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
    if rec["ut"] != rec["ur"] or rec["ut"] == 0:
        errs.append(f"LP 1-ULP source/presentation forgery accepted: {rec['ur']}/{rec['ut']}")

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
    # Optimal numerical LP witnesses retain the advertised LP tolerance; Farkas
    # and recession witnesses must be valid exactly over Q, with zero tolerance.
    vtol = F(100) * rat(tol) if st == "optimal" else F(0)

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
        fk = [hex_to_rat(h) for h in rec["farkas"]]
        if len(fk) != m_can:
            errs.append("farkas length mismatch")
            return errs
        for i, yv in enumerate(fk):
            if yv < -vtol:
                errs.append(f"farkas neg y[{i}]")
        for j in range(n_can):
            aty = sum((A_can[i][j] * fk[i] for i in range(m_can)), F(0))
            if aty < -vtol:
                errs.append(f"farkas A^T y < 0 at j={j}")
        by = dot(b_can, fk)
        if by >= -vtol:
            errs.append(f"farkas b^T y not negative: {float(by)}")

    elif st == "unbounded":
        x = [hex_to_rat(h) for h in rec["x"]]
        cx = [hex_to_rat(h) for h in rec["cx"]]
        ray = [hex_to_rat(h) for h in rec["ray"]]
        if len(x) != n_orig or len(cx) != n_can or len(ray) != n_can:
            errs.append("unbounded vector length mismatch")
            return errs
        for j, rv in enumerate(ray):
            if rv < -vtol:
                errs.append(f"ray neg r[{j}]")
        for i in range(m_can):
            if dot(A_can[i], cx) > b_can[i] + vtol:
                errs.append(f"unbounded base point row viol i={i}")
            if dot(A_can[i], ray) > vtol:
                errs.append(f"unbounded ray A*r > 0 i={i}")
        cr = dot(c_can, ray)
        if cr >= -vtol:
            errs.append(f"unbounded ray c^T r not negative: {float(cr)}")
    else:
        errs.append(f"unexpected status: {st}")
    return errs


def lcm_pos(a: int, b: int) -> int:
    return (a // math.gcd(a, b)) * b


def verify_zero_half_proof_python(proof_rec, vars_m, rows_m):
    """Independent exact Python fractions.Fraction replay of ZeroHalfProof."""
    errs = []
    n = len(vars_m)
    m = len(rows_m)

    if not proof_rec["zig_ver"]:
        errs.append("Zig ZeroHalfProof.verify() returned false")

    p_rows = proof_rec["rows"]
    row_scales = proof_rec["row_scales"]
    if len(p_rows) == 0 or len(row_scales) != len(p_rows):
        errs.append("empty or mismatched proof rows/row_scales")
        return errs

    sum_c = [0] * n
    sum_rhs = 0
    prev_row = -1
    for t_idx, (r_ref, r_scale) in enumerate(zip(p_rows, row_scales)):
        r_idx = r_ref["row"]
        r_sign = r_ref["sign"]
        if r_idx < 0 or r_idx >= m:
            errs.append(f"row out of range: {r_idx}")
            return errs
        if r_idx <= prev_row:
            errs.append(f"rows not strictly increasing at {t_idx}: {prev_row} >= {r_idx}")
            return errs
        prev_row = r_idx
        lo, hi, terms = rows_m[r_idx]
        if r_sign == 0:
            if not math.isfinite(hi):
                errs.append(f"upper RowRef on infinite hi row {r_idx}")
                return errs
            sgn = F(1)
            b_q = rat(hi)
        elif r_sign == 1:
            if not math.isfinite(lo):
                errs.append(f"lower RowRef on infinite lo row {r_idx}")
                return errs
            sgn = F(-1)
            b_q = -rat(lo)
        else:
            errs.append(f"invalid sign {r_sign}")
            return errs

        agg = {}
        for j, a in terms:
            agg[j] = agg.get(j, F(0)) + sgn * rat(a)
        min_scale = b_q.denominator
        for q in agg.values():
            if q != 0:
                min_scale = lcm_pos(min_scale, q.denominator)
        if r_scale != min_scale or r_scale <= 0:
            errs.append(f"row_scales[{t_idx}]={r_scale} != minimal LCM {min_scale}")
            return errs
        for j, q in agg.items():
            if q != 0:
                sq = q * r_scale
                if sq.denominator != 1:
                    errs.append(f"non-integer scaled coeff row {r_idx} var {j}")
                    return errs
                sum_c[j] += int(sq)
        sb = b_q * r_scale
        if sb.denominator != 1:
            errs.append(f"non-integer scaled rhs row {r_idx}")
            return errs
        sum_rhs += int(sb)

    adjusts = proof_rec["adjusts"]
    if len(adjusts) != n:
        errs.append(f"adjusts len {len(adjusts)} != n {n}")
        return errs

    adj_c = list(sum_c)
    adj_rhs = sum_rhs
    for j, adj_kind in enumerate(adjusts):
        lo, hi, _, vtype = vars_m[j]
        is_int = (vtype in (1, 2))
        eff_lo = math.ceil(rat(lo)) if math.isfinite(lo) else None
        eff_hi = math.floor(rat(hi)) if math.isfinite(hi) else None
        if vtype == 1:
            eff_lo = 0 if eff_lo is None else max(eff_lo, 0)
            eff_hi = 1 if eff_hi is None else min(eff_hi, 1)
        if adj_kind == 0:  # none
            pass
        elif adj_kind == 1:  # lower_half: -x_j <= -eff_lo
            if not is_int or eff_lo is None:
                errs.append(f"invalid lower_half on var {j}")
                return errs
            if (adj_c[j] & 1) == 0:
                errs.append(f"lower_half on even coeff var {j}")
                return errs
            adj_c[j] -= 1
            adj_rhs -= eff_lo
        elif adj_kind == 2:  # upper_half: +x_j <= eff_hi
            if not is_int or eff_hi is None:
                errs.append(f"invalid upper_half on var {j}")
                return errs
            if (adj_c[j] & 1) == 0:
                errs.append(f"upper_half on even coeff var {j}")
                return errs
            adj_c[j] += 1
            adj_rhs += eff_hi
        else:
            errs.append(f"invalid BoundAdjust {adj_kind}")
            return errs

    for j in range(n):
        _, _, _, vtype = vars_m[j]
        if vtype == 0:
            if adj_c[j] != 0:
                errs.append(f"nonzero continuous coeff after sum: var {j} = {adj_c[j]}")
                return errs
        else:
            if (adj_c[j] & 1) != 0:
                errs.append(f"odd integer coeff after adjusts: var {j} = {adj_c[j]}")
                return errs

    if adj_c != proof_rec["adj_coeffs"]:
        errs.append(f"adj_coeffs mismatch: py={adj_c} vs zig={proof_rec['adj_coeffs']}")
        return errs
    if (adj_rhs & 1) == 0:
        errs.append(f"adj_rhs is even ({adj_rhs}), no 1/2 rounding gain!")
        return errs
    if adj_rhs != proof_rec["adj_rhs"]:
        errs.append(f"adj_rhs mismatch: py={adj_rhs} vs zig={proof_rec['adj_rhs']}")
        return errs

    half_c = [c // 2 for c in adj_c]
    half_rhs = (adj_rhs - 1) // 2  # exact floor(adj_rhs / 2) for odd adj_rhs!

    g = abs(half_rhs)
    any_nz = False
    for c in half_c:
        if c != 0:
            any_nz = True
            g = math.gcd(g, abs(c))
    if not any_nz or g < 1:
        errs.append("zero cut after /2")
        return errs
    if g != proof_rec["norm_gcd"]:
        errs.append(f"norm_gcd mismatch: py={g} vs zig={proof_rec['norm_gcd']}")
        return errs

    exp_int_c = [c // g for c in half_c]
    exp_int_rhs = half_rhs // g
    if exp_int_c != proof_rec["int_coeffs"] or exp_int_rhs != proof_rec["int_rhs"]:
        errs.append(f"primitive int cut mismatch: py=({exp_int_c}, {exp_int_rhs}) vs zig=({proof_rec['int_coeffs']}, {proof_rec['int_rhs']})")
        return errs

    exp_terms = {j: c for j, c in enumerate(exp_int_c) if c != 0}
    got_terms = {}
    for t in proof_rec["cut_terms"]:
        if is_neg_zero_hex(t["c"]):
            errs.append("noncanonical -0.0 in cut term")
        val = hex_to_rat(t["c"])
        if val.denominator != 1:
            errs.append(f"non-integer cut coeff {val}")
        got_terms[t["v"]] = int(val)
    if is_neg_zero_hex(proof_rec["cut_rhs"]):
        errs.append("noncanonical -0.0 in cut_rhs")
    got_rhs = hex_to_rat(proof_rec["cut_rhs"])
    if got_rhs.denominator != 1 or int(got_rhs) != exp_int_rhs:
        errs.append(f"cut_rhs mismatch: got {got_rhs}, exp {exp_int_rhs}")
    if got_terms != exp_terms:
        errs.append(f"cut_terms mismatch: got {got_terms}, exp {exp_terms}")

    return errs


def enumerate_feasible_integers(vars_m, rows_m):
    """Exact Python Fraction enumeration of all feasible integer assignments for small MILPs.
    For models with 0 or 1 continuous variable, checks exact interval existence for the continuous var!
    """
    int_vars = [j for j, v in enumerate(vars_m) if v[3] in (1, 2)]
    cont_vars = [j for j, v in enumerate(vars_m) if v[3] == 0]
    if len(cont_vars) > 1:
        return None
    ranges = []
    prod = 1
    for j in int_vars:
        lo, hi, _, _ = vars_m[j]
        if not (math.isfinite(lo) and math.isfinite(hi)):
            return None
        r = range(int(math.ceil(lo)), int(math.floor(hi)) + 1)
        prod *= len(r)
        if prod > 20000:
            return None
        ranges.append(r)

    feasible_pts = []
    for combo in itertools.product(*ranges):
        x_int = {j: F(val) for j, val in zip(int_vars, combo)}
        if not cont_vars:
            ok = True
            for lo, hi, terms in rows_m:
                act = sum((rat(a) * x_int[j] for j, a in terms), F(0))
                if math.isfinite(lo) and act < rat(lo):
                    ok = False
                    break
                if math.isfinite(hi) and act > rat(hi):
                    ok = False
                    break
            if ok:
                feasible_pts.append(x_int)
        else:
            cj = cont_vars[0]
            clo, chi, _, _ = vars_m[cj]
            s_lo = rat(clo) if math.isfinite(clo) else None
            s_hi = rat(chi) if math.isfinite(chi) else None
            ok = True
            for lo, hi, terms in rows_m:
                base = F(0)
                ac = F(0)
                for j, a in terms:
                    if j == cj:
                        ac += rat(a)
                    else:
                        base += rat(a) * x_int[j]
                if ac == 0:
                    if math.isfinite(lo) and base < rat(lo):
                        ok = False
                        break
                    if math.isfinite(hi) and base > rat(hi):
                        ok = False
                        break
                elif ac > 0:
                    if math.isfinite(lo):
                        b = (rat(lo) - base) / ac
                        s_lo = b if s_lo is None else max(s_lo, b)
                    if math.isfinite(hi):
                        b = (rat(hi) - base) / ac
                        s_hi = b if s_hi is None else min(s_hi, b)
                else:
                    if math.isfinite(lo):
                        b = (rat(lo) - base) / ac
                        s_hi = b if s_hi is None else min(s_hi, b)
                    if math.isfinite(hi):
                        b = (rat(hi) - base) / ac
                        s_lo = b if s_lo is None else max(s_lo, b)
            if ok and (s_lo is None or s_hi is None or s_lo <= s_hi):
                pt = dict(x_int)
                if s_lo is not None and s_hi is not None:
                    # Pick optimal endpoint for cost
                    cc = rat(vars_m[cj][2])
                    pt[cj] = s_lo if cc >= 0 else s_hi
                elif s_lo is not None:
                    pt[cj] = s_lo
                elif s_hi is not None:
                    pt[cj] = s_hi
                else:
                    pt[cj] = F(0)
                feasible_pts.append(pt)
    return feasible_pts


def build_cases():
    lp_cases = []
    warm_cases = []
    zh_cases = []
    milp_cases = []
    forgery_cases = []
    cid = 0

    # --- Family 0: 48 BFRT + Pure Flips + Dirty-Row Dual Pricing Cold LPs ---
    # 0A: 16 Boxed Sparse LPs (n = 16..256) with strong BFRT activity
    for k in range(16):
        n = [16, 24, 32, 48, 64, 96, 128, 256][k % 8]
        vars_m = []
        for j in range(n):
            c_j = -float(((j * 13 + 7 + k * 3) % 23) + 1) / 4.0
            u_j = float(((j * 5 + 3 + k) % 7) + 1) * 0.5
            vars_m.append((0.0, u_j, c_j, 0))
        offsets = [0, 1, 2, 3, 7, 13, 29]
        rows_m = []
        for i in range(n // 2):
            p = 2 * i
            agg = {}
            for t, off in enumerate(offsets):
                col = (p + off) % n
                if col not in agg:
                    agg[col] = float(((i + t * 3 + k) % 5) + 1) * 0.5
            rows_m.append((-math.inf, 4.0 + float((i + k) % 4), sorted(agg.items())))
        lp_cases.append({
            "id": cid, "family": 0, "vars": vars_m, "rows": rows_m,
            "maximize": (k % 5 == 4), "offset": float(k % 4) * 0.5, "tol": 1e-8,
            "lu_max_updates": [4, 8, 16, 64][k % 4], "dse_refresh": [4, 16, 64, 256][k % 4],
            "expect_status": "optimal", "expect_bfrt": True, "expect_pure": False,
        })
        cid += 1

    # 0B: 12 Degenerate Zero-Cost Ranged Boxed LPs (triggering bfrt_pure_flips > 0!)
    for k in range(12):
        n = [24, 36, 48, 64, 96, 128][k % 6]
        vars_m = []
        for j in range(n):
            c_j = 0.0 if (j % 3 == 0) else -float(((j + k) % 4) + 1) * 0.5
            u_j = float(((j + k) % 5) + 1) * 0.5
            vars_m.append((0.0, u_j, c_j, 0))
        rows_m = []
        for i in range(n // 2):
            p = 2 * i
            agg = {}
            for col, a in [(p % n, 1.0), ((p + 1) % n, 1.0), ((p + 2) % n, 1.5),
                           ((p + 3) % n, 1.0), ((p + 9) % n, 1.0), ((p + 21) % n, 0.5)]:
                agg[col] = agg.get(col, 0.0) + a
            rows_m.append((1.5, 4.5, sorted(agg.items())))
        lp_cases.append({
            "id": cid, "family": 0, "vars": vars_m, "rows": rows_m,
            "maximize": False, "offset": 0.0, "tol": 1e-8,
            "lu_max_updates": [4, 8, 16, 64][k % 4], "dse_refresh": [8, 16, 64][k % 3],
            "expect_status": "optimal", "expect_bfrt": True, "expect_pure": (n >= 96),
        })
        cid += 1

    # 0C: 8 Ill-Scaled / Mixed-Bound (free, upper-only, fixed, ranged, negative bounds) LPs
    for k in range(8):
        scale = float(2 ** (6 * (k % 3)))
        vars_m = [
            (-2.0, 4.0, -2.5, 0),
            (-math.inf, 3.0, 1.0, 0),
            (-math.inf, math.inf, 0.5, 0),
            (1.5, 1.5, -1.0, 0),
            (0.0, 5.0, 0.0, 0),
            (-1.0, 3.5, -1.5, 0),
        ]
        rows_m = [
            (-math.inf, 7.0 * scale, [(0, 1.0 * scale), (2, 1.0 * scale), (4, 1.0 * scale)]),
            (1.0, 6.0, [(0, 1.0), (1, -1.0), (2, 1.0), (5, 0.5)]),
            (2.0, 2.0, [(2, 1.0), (3, 1.0), (5, -1.0)]),
            (-math.inf, 5.0, [(4, 1.0), (5, 1.0)]),
        ]
        lp_cases.append({
            "id": cid, "family": 0, "vars": vars_m, "rows": rows_m,
            "maximize": (k % 2 == 1), "offset": float(k) * 0.25, "tol": 1e-8,
            "lu_max_updates": 4, "dse_refresh": 8,
            "expect_status": "optimal", "expect_bfrt": False, "expect_pure": False,
        })
        cid += 1

    # 0D: 6 Infeasible Farkas LPs under BFRT + dirty-row pricing
    for k in range(6):
        n = 8 + 2 * k
        vars_m = [(0.0, 3.0, -float(j % 4 + 1) * 0.5, 0) for j in range(n)]
        rows_m = [
            (-math.inf, 2.0, [(0, 1.0), (1, 1.0)]),
            (3.0 + 0.5 * k, math.inf, [(0, 1.0), (1, 1.0)]),
            (-math.inf, 4.0, [(2, 1.0), (3, 1.0)]),
        ]
        lp_cases.append({
            "id": cid, "family": 0, "vars": vars_m, "rows": rows_m,
            "maximize": False, "offset": 0.0, "tol": 1e-8,
            "lu_max_updates": 8, "dse_refresh": 16,
            "expect_status": "infeasible", "expect_bfrt": False, "expect_pure": False,
        })
        cid += 1

    # 0E: 6 Unbounded Recession-Ray LPs under BFRT + dirty-row pricing
    for k in range(6):
        n = 6 + k
        vars_m = [(0.0, math.inf, -float(j + 1) * 0.5, 0) for j in range(n)]
        rows_m = [
            (-math.inf, 9.0, [(0, 1.0), (1, -2.0), (2, 1.0)]),
            (-math.inf, 7.0, [(1, -1.0), (2, 1.0), (3, 1.0)]),
        ]
        lp_cases.append({
            "id": cid, "family": 0, "vars": vars_m, "rows": rows_m,
            "maximize": False, "offset": 0.0, "tol": 1e-8,
            "lu_max_updates": 8, "dse_refresh": 16,
            "expect_status": "unbounded", "expect_bfrt": False, "expect_pure": False,
        })
        cid += 1

    # --- Family 1: 24 Warm-Start Bound + Cut Reoptimization Chains (48 warm steps) ---
    for k in range(24):
        n = 16 + 4 * (k % 6)
        vars_m = [(0.0, float((j % 4) + 1) * 0.75, 0.0 if j % 4 == 0 else -float((j * 7 + k + 2) % 13 + 1) / 4.0, 0) for j in range(n)]
        rows_m = []
        for i in range(n // 2):
            p = 2 * i
            if p + 3 < n:
                rows_m.append((-math.inf, 4.5, [(p, 1.0), (p + 1, 1.5), (p + 2, 1.0), (p + 3, 1.0)]))
        step1_bounds = [(0, False, 0.0, True, 0.5), (1, True, 0.25, False, 0.0)]
        step1_cuts = [(-math.inf, 2.25, [(0, 1.0), (2, 1.0), (3, 1.0)])]
        if k % 4 == 3:
            step2_bounds = [(0, True, 0.5, True, 0.5)]
            step2_cuts = [(10.0, math.inf, [(0, 1.0), (1, 1.0)])]
            exp2 = "infeasible"
        else:
            step2_bounds = [(2, False, 0.0, True, 0.75)]
            step2_cuts = [(-math.inf, 2.5, [(1, 1.0), (3, 1.5), (4, 1.0)])]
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

    # --- Family 2: 48 Exact-Rational `{0, 1/2}`-CG Cut Cases ---
    # 2A: 12 Odd-Hole Cycles (C_3, C_5, C_7, C_9; 1-row MIR & 2-row aggr emit 0 cuts!)
    for k in range(12):
        clen = [3, 5, 7, 9][k % 4]
        vars_m = [(0.0, 1.0, -float(16 + ((k * 3 + v) % 3)) / 16.0, 1) for v in range(clen)]
        rows_m = [(-math.inf, 1.0, [(v, 1.0), ((v + 1) % clen, 1.0)]) for v in range(clen)]
        zh_cases.append({
            "id": cid, "vars": vars_m, "rows": rows_m, "maximize": False, "offset": 0.0,
            "check_subset": [(i, 0) for i in range(clen)],
            "expect_added": 1, "expect_mir_aggr_zero": True,
        })
        cid += 1

    # 2B: 12 Edmonds Blossom Non-Bipartite Matching Cuts (.lower_half bridge elimination!)
    for k in range(12):
        clen = 3 if (k % 2 == 0) else 5
        bridges = 1 + (k % 3)
        vars_m = [(0.0, 1.0, -float(16 + ((k + e) % 3)) / 16.0, 1) for e in range(clen)]
        for _ in range(bridges):
            vars_m.append((0.0, 1.0, -0.25, 1))
        rows_m = []
        for v in range(clen):
            terms = [((v + clen - 1) % clen, 1.0), (v, 1.0)]
            if v < bridges:
                terms.append((clen + v, 1.0))
            rows_m.append((-math.inf, 1.0, sorted(terms)))
        zh_cases.append({
            "id": cid, "vars": vars_m, "rows": rows_m, "maximize": False, "offset": 0.0,
            "check_subset": [(i, 0) for i in range(clen)],
            "expect_added": 1, "expect_mir_aggr_zero": True,
        })
        cid += 1

    # 2C: 12 2-Matching Odd-Tooth Routing + `.upper_half` + `.lower`-oriented (`>=`) rows
    for k in range(12):
        if k < 4:
            # 6-row 2-matching blossom (3 even-RHS handle rows <= 2 + 3 odd-RHS tooth rows <= 1)
            vars_m = [
                (0.0, 1.0, -1.0 - 0.0625 * (k % 2), 1),
                (0.0, 1.0, -1.0625, 1),
                (0.0, 1.0, -1.0, 1),
                (0.0, 1.0, -1.5, 1),
                (0.0, 1.0, -1.5625, 1),
                (0.0, 1.0, -1.5, 1),
                (0.0, 1.0, -0.25, 1),
                (0.0, 1.0, -0.25, 1),
                (0.0, 1.0, -0.25, 1),
            ]
            rows_m = [
                (-math.inf, 2.0, [(0, 1.0), (2, 1.0), (3, 1.0)]),
                (-math.inf, 2.0, [(0, 1.0), (1, 1.0), (4, 1.0)]),
                (-math.inf, 2.0, [(1, 1.0), (2, 1.0), (5, 1.0)]),
                (-math.inf, 1.0, [(3, 1.0), (6, 1.0)]),
                (-math.inf, 1.0, [(4, 1.0), (7, 1.0)]),
                (-math.inf, 1.0, [(5, 1.0), (8, 1.0)]),
            ]
            subset = [(i, 0) for i in range(6)]
        elif k < 8:
            # `.upper_half` bound shift test: odd-coeff var x3 sits at upper bound u_3 = 2!
            # x0 + x1 + x3 <= 3, x1 + x2 <= 1, x2 + x0 <= 1 (x0,x1,x2 in [0,1], x3 in [0,2], strong reward on x3!)
            # Sum = 2(x0+x1+x2) + 1*x3 <= 5. With x3 = 2 at LP opt:
            #   .upper_half adds (x3 <= 2) => 2(x0+x1+x2+x3) <= 7 => x0+x1+x2+x3 <= 3!
            #   At LP opt x=(0.5, 0.5, 0.5, 2.0): LHS = 3.5 > 3 (violated by 0.5!)!
            #   (.lower_half would give x0+x1+x2 <= 2, which ALSO violates (0.5,0.5,0.5) by -0.5? Wait:
            #    at x3=2: x0+x1+2 <= 3 => x0+x1 <= 1 => (0.5,0.5,0.5,2.0) has x0+x1+x2=1.5 <= 2 NOT violated!
            #    So ONLY `.upper_half` derives a violated cut `x0+x1+x2+x3 <= 3` (LHS=3.5 > 3)!!)
            u3 = 2 + (k % 2)
            vars_m = [
                (0.0, 1.0, -1.0, 1),
                (0.0, 1.0, -1.0625, 1),
                (0.0, 1.0, -1.0, 1),
                (0.0, float(u3), -3.0, 2),
            ]
            rows_m = [
                (-math.inf, float(1 + u3), [(0, 1.0), (1, 1.0), (3, 1.0)]),
                (-math.inf, 1.0, [(1, 1.0), (2, 1.0)]),
                (-math.inf, 1.0, [(2, 1.0), (0, 1.0)]),
            ]
            subset = [(0, 0), (1, 0), (2, 0)]
        else:
            # `.lower`-oriented (`>=`) & equality rows forming a 3-cycle!
            # -x0 - x1 >= -1 (sign = .lower), x1 + x2 <= 1, -x2 - x0 >= -1 (sign = .lower)
            vars_m = [(0.0, 1.0, -1.0 - 0.0625 * (v == k % 3), 1) for v in range(3)]
            rows_m = [
                (-1.0, math.inf, [(0, -1.0), (1, -1.0)]),
                (-math.inf, 1.0, [(1, 1.0), (2, 1.0)]),
                (-1.0, -1.0 if k % 2 == 0 else math.inf, [(2, -1.0), (0, -1.0)]),
            ]
            subset = [(0, 1), (1, 0), (2, 1)]
        zh_cases.append({
            "id": cid, "vars": vars_m, "rows": rows_m, "maximize": False, "offset": 0.0,
            "check_subset": subset,
            "expect_added": 1, "expect_mir_aggr_zero": False,
        })
        cid += 1

    # 2D: 12 Mixed Per-Row Dyadic Scales + Negative Integer Bounds + Free/Bounded Continuous Cancellation
    for k in range(12):
        if k < 4:
            # Mixed per-row dyadic scales (0.5, 0.25, 1.0 -> row_scales = [2, 4, 1]!)
            s0 = 0.5
            s1 = 0.25 if k % 2 == 0 else 0.125
            vars_m = [(0.0, 1.0, -1.0 - 0.0625 * (v == 0), 1) for v in range(3)]
            rows_m = [
                (-math.inf, s0, [(0, s0), (1, s0)]),
                (-math.inf, s1, [(1, s1), (2, s1)]),
                (-math.inf, 1.0, [(2, 1.0), (0, 1.0)]),
            ]
            subset = [(0, 0), (1, 0), (2, 0)]
            expect_sep = 1
        elif k < 8:
            # Negative & general integer domains: x_j in [-1, 2] or [-2, 2], 3-cycle!
            lo_v = -1.0 if k % 2 == 0 else -2.0
            vars_m = [(lo_v, 2.0, -1.0 - 0.0625 * (v == 1), 2) for v in range(3)]
            rows_m = [
                (-math.inf, 1.0, [(0, 1.0), (1, 1.0)]),
                (-math.inf, 1.0, [(1, 1.0), (2, 1.0)]),
                (-math.inf, 1.0, [(2, 1.0), (0, 1.0)]),
            ]
            subset = [(0, 0), (1, 0), (2, 0)]
            expect_sep = 1
        else:
            # Exact continuous variable cancellation across rows (incl. FREE continuous variable s in (-inf, +inf)!):
            # Row 0: x0 + x1 + s <= 1, Row 1: x1 + x2 - s <= 1, Row 2: x2 + x0 <= 1
            # Sum = 2(x0+x1+x2) + 0*s <= 3 => x0 + x1 + x2 <= 1!
            free_s = (k % 2 == 0)
            vars_m = [
                (0.0, 1.0, -1.0, 1), (0.0, 1.0, -1.0625, 1), (0.0, 1.0, -1.0, 1),
                (-math.inf if free_s else 0.0, math.inf if free_s else 2.0, 0.0, 0),
            ]
            rows_m = [
                (-math.inf, 1.0, [(0, 1.0), (1, 1.0), (3, 1.0)]),
                (-math.inf, 1.0, [(1, 1.0), (2, 1.0), (3, -1.0)]),
                (-math.inf, 1.0, [(2, 1.0), (0, 1.0)]),
            ]
            subset = [(0, 0), (1, 0), (2, 0)]
            expect_sep = 0  # separate() restricts GF(2) candidates to pure-integer rows; deriveSubset handles continuous cancellation!
        zh_cases.append({
            "id": cid, "vars": vars_m, "rows": rows_m, "maximize": False, "offset": 0.0,
            "check_subset": subset,
            "expect_added": expect_sep, "expect_mir_aggr_zero": False,
        })
        cid += 1

    # --- Family 3: 24 Opt-In MILP exact_zero_half_cuts=true (1T == 2T) vs false ---
    for k in range(24):
        if k < 8:
            # 2 disjoint 5-cycles (10 binary vars -> 1024 pts, instant exact brute force!)
            vars_m = []
            rows_m = []
            for c in range(2):
                for v in range(5):
                    w = -float(16 + ((k * 3 + c * 5 + v * 2) % 4)) / 16.0
                    vars_m.append((0.0, 1.0, w, 1))
                b = c * 5
                for v in range(5):
                    rows_m.append((-math.inf, 1.0, [(b + v, 1.0), (b + (v + 1) % 5, 1.0)]))
        elif k < 16:
            # 2 triangles joined by a bridge (7 binary vars -> 128 pts, Edmonds blossoms!)
            vars_m = []
            for c in range(2):
                for e in range(3):
                    w = -float(16 + ((k * 5 + c * 3 + e) % 4)) / 16.0
                    vars_m.append((0.0, 1.0, w, 1))
            vars_m.append((0.0, 1.0, -0.25 - 0.125 * (k % 2), 1))  # bridge
            rows_m = [
                (-math.inf, 1.0, [(0, 1.0), (2, 1.0), (6, 1.0)]),
                (-math.inf, 1.0, [(0, 1.0), (1, 1.0)]),
                (-math.inf, 1.0, [(1, 1.0), (2, 1.0)]),
                (-math.inf, 1.0, [(3, 1.0), (5, 1.0), (6, 1.0)]),
                (-math.inf, 1.0, [(3, 1.0), (4, 1.0)]),
                (-math.inf, 1.0, [(4, 1.0), (5, 1.0)]),
            ]
        else:
            # 2-matching cluster (9 binary vars -> 512 pts!)
            vars_m = [
                (0.0, 1.0, -float(16 + ((k + e) % 3)) / 16.0, 1) for e in range(3)
            ] + [
                (0.0, 1.0, -float(24 + ((k + t) % 3)) / 16.0, 1) for t in range(3)
            ] + [
                (0.0, 1.0, -0.25, 1) for _ in range(3)
            ]
            rows_m = [
                (-math.inf, 2.0, [(0, 1.0), (2, 1.0), (3, 1.0)]),
                (-math.inf, 2.0, [(0, 1.0), (1, 1.0), (4, 1.0)]),
                (-math.inf, 2.0, [(1, 1.0), (2, 1.0), (5, 1.0)]),
                (-math.inf, 1.0, [(3, 1.0), (6, 1.0)]),
                (-math.inf, 1.0, [(4, 1.0), (7, 1.0)]),
                (-math.inf, 1.0, [(5, 1.0), (8, 1.0)]),
            ]
        milp_cases.append({
            "id": cid, "family": 3, "vars": vars_m, "rows": rows_m,
            "maximize": (k % 6 == 5), "offset": float(k % 5) * 0.25,
            "node_depth": 2 if (k % 3 == 0) else 0,
        })
        cid += 1

    # --- Family 4: 18 Forged Singular Basis & Forged ZeroHalfProof Rejection Cases ---
    for k in range(18):
        M = float([3, 7, 13, 49, 784, 65536][k % 6])
        if k < 9:
            vars_m = [(0.0, 5.0, -1.0, 0), (0.0, 5.0, -1.0, 0), (0.0, 5.0, -0.5, 0)]
            rows_m = [
                (-math.inf, 4.0, [(0, M), (1, M), (2, 1.0)]),
                (-math.inf, 4.0, [(0, M), (1, M), (2, 2.0)]),
            ]
            forgery_cases.append({
                "id": cid, "kind": "basis", "vars": vars_m, "rows": rows_m,
                "basis": [0, 1], "col_status": [0, 0, 1, 2, 2],
                "x": [0.0, 0.0, 0.0], "y": [0.0, 0.0], "rc": [0.0, 0.0, 0.0],
            })
        else:
            vars_m = [(0.0, 1.0, -1.0, 1), (0.0, 1.0, -1.0, 1), (0.0, 1.0, -1.0, 1)]
            rows_m = [
                (-math.inf, 1.0, [(0, 1.0), (1, 1.0)]),
                (-math.inf, 1.0, [(1, 1.0), (2, 1.0)]),
                (-math.inf, 1.0, [(2, 1.0), (0, 1.0)]),
            ]
            forgery_cases.append({
                "id": cid, "kind": "zh_proof", "variant": k - 9, "vars": vars_m, "rows": rows_m,
            })
        cid += 1

    assert cid == 162, f"expected 162 cases, got {cid}"
    return lp_cases, warm_cases, zh_cases, milp_cases, forgery_cases


def zig_f64(v: float) -> str:
    if math.isinf(v):
        return "-inf" if v < 0 else "inf"
    return repr(float(v))


def fmt_vars(vars_m) -> str:
    items = [
        f".{{.lo={zig_f64(lo)},.hi={zig_f64(hi)},.cost={zig_f64(cost)},.kind={kind}}}"
        for lo, hi, cost, kind in vars_m
    ]
    return "&.{" + ",".join(items) + "}"


def fmt_rows(rows_m) -> str:
    items = []
    for lo, hi, terms in rows_m:
        tstr = "&.{" + ",".join(f".{{.j={j},.a={zig_f64(a)}}}" for j, a in terms) + "}"
        items.append(f".{{.lo={zig_f64(lo)},.hi={zig_f64(hi)},.terms={tstr}}}")
    return "&.{" + ",".join(items) + "}"


def emit_zig_corpus(lp_cases, warm_cases, zh_cases, milp_cases, forgery_cases, out_path: Path):
    lines = [
        'const std = @import("std");',
        "const inf = std.math.inf(f64);",
        "pub const TermSpec = struct { j: usize, a: f64 };",
        "pub const VarSpec = struct { lo: f64, hi: f64, cost: f64, kind: u8 };",
        "pub const RowSpec = struct { lo: f64, hi: f64, terms: []const TermSpec };",
        "pub const BoundSpec = struct { j: usize, set_lo: bool, lo: f64, set_hi: bool, hi: f64 };",
        "pub const WarmStepSpec = struct { bounds: []const BoundSpec, cuts: []const RowSpec };",
        "pub const RowRefSpec = struct { row: usize, sign: u8 };",
        "pub const LpCase = struct {",
        "    id: usize, vars: []const VarSpec, rows: []const RowSpec,",
        "    maximize: bool, offset: f64, tol: f64, lu_max_updates: usize, dse_refresh: usize,",
        "};",
        "pub const WarmCase = struct {",
        "    id: usize, vars: []const VarSpec, rows: []const RowSpec,",
        "    maximize: bool, offset: f64, tol: f64, lu_max_updates: usize, dse_refresh: usize,",
        "    steps: []const WarmStepSpec,",
        "};",
        "pub const ZhCase = struct {",
        "    id: usize, vars: []const VarSpec, rows: []const RowSpec,",
        "    maximize: bool, offset: f64, subset: []const RowRefSpec,",
        "};",
        "pub const MilpCase = struct {",
        "    id: usize, vars: []const VarSpec, rows: []const RowSpec,",
        "    maximize: bool, offset: f64, node_depth: usize,",
        "};",
        "pub const ForgeryCase = struct {",
        "    id: usize, is_basis: bool, variant: u8,",
        "    vars: []const VarSpec, rows: []const RowSpec,",
        "    basis: []const usize, col_status: []const u8,",
        "    x: []const f64, y: []const f64, rc: []const f64,",
        "};",
        "",
        "pub const lp_cases = [_]LpCase{",
    ]
    for c in lp_cases:
        mx = "true" if c["maximize"] else "false"
        lines.append(
            f"  .{{.id={c['id']},.vars={fmt_vars(c['vars'])},.rows={fmt_rows(c['rows'])},"
            f".maximize={mx},.offset={zig_f64(c['offset'])},.tol={zig_f64(c['tol'])},"
            f".lu_max_updates={c['lu_max_updates']},.dse_refresh={c['dse_refresh']}}},"
        )
    lines.append("};")
    lines.append("pub const warm_cases = [_]WarmCase{")
    for c in warm_cases:
        mx = "true" if c["maximize"] else "false"
        steps_s = []
        for st in c["steps"]:
            bstr = "&.{" + ",".join(
                f".{{.j={j},.set_lo={'true' if sl else 'false'},.lo={zig_f64(lo)},.set_hi={'true' if sh else 'false'},.hi={zig_f64(hi)}}}"
                for j, sl, lo, sh, hi in st["bounds"]
            ) + "}"
            steps_s.append(f".{{.bounds={bstr},.cuts={fmt_rows(st['cuts'])}}}")
        lines.append(
            f"  .{{.id={c['id']},.vars={fmt_vars(c['vars'])},.rows={fmt_rows(c['rows'])},"
            f".maximize={mx},.offset={zig_f64(c['offset'])},.tol={zig_f64(c['tol'])},"
            f".lu_max_updates={c['lu_max_updates']},.dse_refresh={c['dse_refresh']},"
            f".steps=&.{{{','.join(steps_s)}}}}},"
        )
    lines.append("};")
    lines.append("pub const zh_cases = [_]ZhCase{")
    for c in zh_cases:
        mx = "true" if c["maximize"] else "false"
        sstr = "&.{" + ",".join(f".{{.row={r},.sign={s}}}" for r, s in c["check_subset"]) + "}"
        lines.append(
            f"  .{{.id={c['id']},.vars={fmt_vars(c['vars'])},.rows={fmt_rows(c['rows'])},"
            f".maximize={mx},.offset={zig_f64(c['offset'])},.subset={sstr}}},"
        )
    lines.append("};")
    lines.append("pub const milp_cases = [_]MilpCase{")
    for c in milp_cases:
        mx = "true" if c["maximize"] else "false"
        lines.append(
            f"  .{{.id={c['id']},.vars={fmt_vars(c['vars'])},.rows={fmt_rows(c['rows'])},"
            f".maximize={mx},.offset={zig_f64(c['offset'])},.node_depth={c['node_depth']}}},"
        )
    lines.append("};")
    lines.append("pub const forgery_cases = [_]ForgeryCase{")
    for c in forgery_cases:
        if c["kind"] == "basis":
            bstr = "&.{" + ",".join(str(v) for v in c["basis"]) + "}"
            csstr = "&.{" + ",".join(str(v) for v in c["col_status"]) + "}"
            xstr = "&.{" + ",".join(zig_f64(v) for v in c["x"]) + "}"
            ystr = "&.{" + ",".join(zig_f64(v) for v in c["y"]) + "}"
            rstr = "&.{" + ",".join(zig_f64(v) for v in c["rc"]) + "}"
            lines.append(
                f"  .{{.id={c['id']},.is_basis=true,.variant=0,.vars={fmt_vars(c['vars'])},.rows={fmt_rows(c['rows'])},"
                f".basis={bstr},.col_status={csstr},.x={xstr},.y={ystr},.rc={rstr}}},"
            )
        else:
            lines.append(
                f"  .{{.id={c['id']},.is_basis=false,.variant={c['variant']},.vars={fmt_vars(c['vars'])},.rows={fmt_rows(c['rows'])},"
                f".basis=&.{{}},.col_status=&.{{}},.x=&.{{}},.y=&.{{}},.rc=&.{{}}}},"
            )
    lines.append("};")

    content = "\n".join(lines) + "\n"
    if not out_path.exists() or out_path.read_text(encoding="utf-8") != content:
        out_path.write_text(content, encoding="utf-8")


def run_mode(zig_bin: str, mode: str, corpus_path: Path, tmp_dir: Path):
    bin_path = tmp_dir / f"v026_oracle_{mode}"
    cache_dir = tmp_dir / f"cache_{mode}"
    global_dir = tmp_dir / f"global_{mode}"
    opt_flag = f"-O{mode}" if mode != "Debug" else "-ODebug"
    cmd = [
        zig_bin, "build-exe", opt_flag,
        "--dep", "extremum",
        "--dep", "oracle_cases_v026",
        f"-Mroot={ROOT / 'bench' / 'v026_oracle.zig'}",
        opt_flag, f"-Mextremum={ROOT / 'src' / 'root.zig'}",
        opt_flag, f"-Moracle_cases_v026={corpus_path}",
        f"-femit-bin={bin_path}",
        "--cache-dir", str(cache_dir),
        "--global-cache-dir", str(global_dir),
    ]
    subprocess.run(cmd, check=True)
    proc = subprocess.run([str(bin_path)], capture_output=True, text=True, check=True)
    (tmp_dir / f"records_{mode}.jsonl").write_text(proc.stdout)
    return proc.stdout

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zig", default=ZIG_DEFAULT)
    ap.add_argument("--modes", nargs="+", default=["Debug", "ReleaseSafe", "ReleaseFast"])
    ap.add_argument("--tmp-dir", default="/tmp/extremum_v026_oracle")
    args = ap.parse_args()

    tmp_dir = Path(args.tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    lp_cases, warm_cases, zh_cases, milp_cases, forgery_cases = build_cases()
    corpus_path = tmp_dir / "oracle_cases_v026.zig"
    emit_zig_corpus(lp_cases, warm_cases, zh_cases, milp_cases, forgery_cases, corpus_path)

    lp_by_id = {c["id"]: c for c in lp_cases}
    warm_by_id = {c["id"]: c for c in warm_cases}
    zh_by_id = {c["id"]: c for c in zh_cases}
    milp_by_id = {c["id"]: c for c in milp_cases}
    forg_by_id = {c["id"]: c for c in forgery_cases}

    # Pre-enumerate exact integer feasible sets once (reused across all modes!)
    zh_enum = {c["id"]: enumerate_feasible_integers(c["vars"], c["rows"]) for c in zh_cases}
    assert all(pts is not None for pts in zh_enum.values()), "every cut case must have an exact hull enumeration"
    integer_assignments = sum(len(pts) for pts in zh_enum.values())
    milp_bf_opt = {}
    for c in milp_cases:
        pts = enumerate_feasible_integers(c["vars"], c["rows"])
        assert pts is not None and len(pts) > 0, f"failed to enumerate MILP case {c['id']}"
        best = None
        for pt in pts:
            val = rat(c["offset"]) + sum((rat(c["vars"][j][2]) * pt[j] for j in range(len(c["vars"]))), F(0))
            if best is None or val < best:
                best = val
        milp_bf_opt[c["id"]] = best

    digests = {}
    summaries = {}
    total_violations = 0
    for mode in args.modes:
        raw = run_mode(args.zig, mode, corpus_path, tmp_dir)
        sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        digests[mode] = sha
        records = [json.loads(line) for line in raw.strip().splitlines() if line.strip()]
        assert len(records) == 162, f"{mode}: expected 162 records, got {len(records)}"

        mode_errs = []
        total_bfrt_flips = 0
        total_pure_flips = 0
        total_sp_picks = 0
        total_zh_proofs = 0
        total_enum_checks = 0
        total_forg_rej = 0
        total_forg = 0
        total_ulp = 0
        total_ulp_rej = 0
        proofs_replayed = 0

        for rec in records:
            cid = rec["id"]
            fam = rec["fam"]
            if fam == 0:
                c = lp_by_id[cid]
                for tag in ("bh", "nb", "bd"):
                    errs = verify_lp_record(rec[tag], c["vars"], c["rows"], c["maximize"], c["offset"], c["tol"], c["expect_status"])
                    for e in errs:
                        mode_errs.append(f"LP[{cid}].{tag}: {e}")
                bh, nb, bd = rec["bh"], rec["nb"], rec["bd"]
                total_bfrt_flips += bh["flips"]
                total_pure_flips += bh["pure"]
                total_sp_picks += bh["sp_picks"]
                # Bit-exact parity between bfrt+hyper and bfrt+dense!
                if (bh["st"], bh["obj"], bh["p2"], bh["flips"], bh["pure"]) != (bd["st"], bd["obj"], bd["p2"], bd["flips"], bd["pure"]):
                    mode_errs.append(f"LP[{cid}]: hyper vs dense parity mismatch: {bh['p2']}/{bh['flips']}/{bh['pure']} vs {bd['p2']}/{bd['flips']}/{bd['pure']}")
                # Exact objective parity between bfrt and no_bfrt!
                if bh["st"] != nb["st"]:
                    mode_errs.append(f"LP[{cid}]: bfrt vs no_bfrt status mismatch")
                elif bh["st"] == "optimal":
                    if abs(hex_to_rat(bh["obj"]) - hex_to_rat(nb["obj"])) > F(1, 10**5):
                        mode_errs.append(f"LP[{cid}]: bfrt vs no_bfrt obj mismatch")
                if c["expect_pure"] and bh["pure"] == 0:
                    mode_errs.append(f"LP[{cid}]: expected pure flips > 0 on degenerate boxed LP")
                total_forg_rej += bh["fr"] + nb["fr"] + bd["fr"]
                total_forg += bh["ft"] + nb["ft"] + bd["ft"]
                total_ulp += bh["ut"] + nb["ut"] + bd["ut"]
                total_ulp_rej += bh["ur"] + nb["ur"] + bd["ur"]

            elif fam == 1:
                c = warm_by_id[cid]
                vars_cur = list(c["vars"])
                rows_cur = list(c["rows"])
                for s_idx, (step, srec) in enumerate(zip(c["steps"], rec["steps"])):
                    for v_idx, has_lo, lo_v, has_hi, hi_v in step["bounds"]:
                        lo0, hi0, cost0, vt0 = vars_cur[v_idx]
                        vars_cur[v_idx] = (lo_v if has_lo else lo0, hi_v if has_hi else hi0, cost0, vt0)
                    for r_row in step["cuts"]:
                        rows_cur.append(r_row)
                    errs = verify_lp_record(srec, vars_cur, rows_cur, c["maximize"], c["offset"], c["tol"], step["expect_status"])
                    for e in errs:
                        mode_errs.append(f"WARM[{cid}].step{s_idx}: {e}")
                    total_bfrt_flips += srec["flips"]
                    total_pure_flips += srec["pure"]
                    total_sp_picks += srec["sp_picks"]
                    total_forg_rej += srec["fr"]
                    total_forg += srec["ft"]
                    total_ulp += srec["ut"]
                    total_ulp_rej += srec["ur"]

            elif fam == 2:
                c = zh_by_id[cid]
                if rec["ft"] != rec["fr"]:
                    mode_errs.append(f"ZH[{cid}]: proof forgery accepted ({rec['fr']}/{rec['ft']})")
                total_forg_rej += rec["fr"]
                total_forg += rec["ft"]
                total_ulp += rec["ut"]
                total_ulp_rej += rec["ur"]
                if rec["ut"] != rec["ur"] or rec["ut"] == 0:
                    mode_errs.append(f"ZH[{cid}]: 1-ULP cut/source forgery accepted ({rec['ur']}/{rec['ut']})")
                if c["expect_mir_aggr_zero"] and (rec["mir"] != 0 or rec["aggr"] != 0):
                    mode_errs.append(f"ZH[{cid}]: expected mir=0 & aggr=0, got mir={rec['mir']}, aggr={rec['aggr']}")
                if rec["zh"] < c["expect_added"]:
                    mode_errs.append(f"ZH[{cid}]: expected >= {c['expect_added']} zh cuts, got {rec['zh']}")
                pr = rec["sub"]
                total_zh_proofs += 1
                proofs_replayed += 1
                errs = verify_zero_half_proof_python(pr, c["vars"], c["rows"])
                for e in errs:
                    mode_errs.append(f"ZH[{cid}].sub: {e}")
                pts = zh_enum[cid]
                if pts is not None:
                    cut_rhs = hex_to_rat(pr["cut_rhs"])
                    cut_terms = [(t["v"], hex_to_rat(t["c"])) for t in pr["cut_terms"]]
                    lp_x = [hex_to_rat(h) for h in rec["x"]]
                    if sum((a * lp_x[j] for j, a in cut_terms), F(0)) <= cut_rhs:
                        mode_errs.append(f"ZH[{cid}].sub: cut is not strictly violated")
                    for pt in pts:
                        total_enum_checks += 1
                        lhs = sum((a * pt[j] for j, a in cut_terms), F(0))
                        if lhs > cut_rhs:
                            mode_errs.append(f"ZH[{cid}].sub: INVALID CUT violates feasible integer pt {pt}: {lhs} > {cut_rhs}")
                            break
                    for s_i, sc in enumerate(rec["sep_cuts"]):
                        total_zh_proofs += 1
                        sc_rhs = hex_to_rat(sc["rhs"])
                        sc_terms = [(t["v"], hex_to_rat(t["c"])) for t in sc["terms"]]
                        if is_neg_zero_hex(sc["rhs"]) or any(is_neg_zero_hex(t["c"]) for t in sc["terms"]):
                            mode_errs.append(f"ZH[{cid}].sep[{s_i}]: noncanonical -0.0")
                        if sum((a * lp_x[j] for j, a in sc_terms), F(0)) <= sc_rhs:
                            mode_errs.append(f"ZH[{cid}].sep[{s_i}]: cut is not strictly violated")
                        for pt in pts:
                            total_enum_checks += 1
                            lhs = sum((a * pt[j] for j, a in sc_terms), F(0))
                            if lhs > sc_rhs:
                                mode_errs.append(f"ZH[{cid}].sep[{s_i}]: INVALID BATCH CUT violates feasible integer pt {pt}: {lhs} > {sc_rhs}")
                                break

            elif fam == 3:
                c = milp_by_id[cid]
                if rec["st_b"] != "optimal" or rec["st_1"] != "optimal" or rec["st_2"] != "optimal":
                    mode_errs.append(f"MILP[{cid}]: non-optimal status")
                if not (rec["fb"] and rec["f1"] and rec["f2"]):
                    mode_errs.append(f"MILP[{cid}]: zero-tol feasibility failed")
                if rec["c1"] == 0 or rec["c2"] == 0:
                    mode_errs.append(f"MILP[{cid}]: expected zero-half cuts > 0")
                if rec["o1"] != rec["o2"] or rec["x1"] != rec["x2"] or rec["n1"] != rec["n2"] or rec["c1"] != rec["c2"]:
                    mode_errs.append(f"MILP[{cid}]: 1T vs 2T bit-exact parity mismatch")
                ob = hex_to_rat(rec["ob"])
                o1 = hex_to_rat(rec["o1"])
                bf = milp_bf_opt[cid]
                if ob != bf or o1 != bf or hex_to_rat(rec["o2"]) != bf:
                    mode_errs.append(f"MILP[{cid}]: obj mismatch vs exact Fraction brute-force: b={ob}, zh={o1}, bf={bf}")
                for field in ("bb", "b1", "b2"):
                    bnd = hex_to_rat(rec[field])
                    if bnd > bf or bf - bnd > F(1, 10**7):
                        mode_errs.append(f"MILP[{cid}]: invalid optimality bound {field}={bnd}, optimum={bf}")
                if is_neg_zero_hex(rec["o1"]) or any(is_neg_zero_hex(h) for h in rec["x1"]):
                    mode_errs.append(f"MILP[{cid}]: noncanonical -0.0")

            elif fam == 4:
                total_forg += 1
                if rec["accepted"]:
                    mode_errs.append(f"FORG[{cid}] ({rec['kind']}): forgery was ACCEPTED!")
                else:
                    total_forg_rej += 1

        if total_bfrt_flips == 0 or total_pure_flips == 0 or total_sp_picks == 0:
            mode_errs.append(f"expected nonzero v0.2.6 counters: flips={total_bfrt_flips} pure={total_pure_flips} sp={total_sp_picks}")
        total_violations += len(mode_errs)
        summaries[mode] = {
            "cases": len(records), "violations": len(mode_errs), "record_sha256": sha,
            "forgeries": total_forg, "forgeries_rejected": total_forg_rej,
            "ulp_forgeries": total_ulp, "ulp_rejected": total_ulp_rej,
            "proofs_replayed": proofs_replayed, "cuts_checked": total_zh_proofs,
            "integer_assignments": integer_assignments, "cut_point_checks": total_enum_checks,
            "bfrt_flips": total_bfrt_flips, "pure_flips": total_pure_flips, "sparse_picks": total_sp_picks,
        }
        print(
            f"[{mode}] cases=162 violations={len(mode_errs)} sha256={sha} "
            f"bfrt_flips={total_bfrt_flips} pure_flips={total_pure_flips} sp_picks={total_sp_picks} "
            f"proofs_replayed={proofs_replayed} cuts_checked={total_zh_proofs} "
            f"integer_assignments={integer_assignments} cut_point_checks={total_enum_checks} "
            f"forgeries_rejected={total_forg_rej}/{total_forg} ulp_rejected={total_ulp_rej}/{total_ulp}"
        )
        for e in mode_errs[:20]:
            print(f"  ERROR: {e}")

    unique_digests = set(digests.values())
    bit_exact = (len(unique_digests) == 1)
    passed = (total_violations == 0 and bit_exact)
    print(f"PASS={passed} modes={args.modes} bit_exact={bit_exact} total_violations={total_violations}")
    (tmp_dir / "summary.json").write_text(json.dumps({
        "passed": passed, "bit_exact": bit_exact, "modes": summaries,
        "corpus_sha256": hashlib.sha256(corpus_path.read_bytes()).hexdigest(),
    }, indent=2) + "\n")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
