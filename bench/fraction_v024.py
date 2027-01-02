#!/usr/bin/env python3
"""Independent fractions.Fraction adversarial oracle for Extremum v0.2.4 (stdlib only).

Covers all v0.2.4 engineering pillars across 6 families:
  0: 24 704f numerical edge cases (|c^T z| <= 2^-60 ldexp zero-guard, m_orig==0 tiny costs,
        free/upper-only tiny costs) under allow_cold_fallback=false.
  1: 36 Cold LPs + Forrest-Tomlin spike/refactor & incremental DSE stress cases
        (lu_max_updates=4..64, dse_refresh=4..256, ill-scaled columns, sparse n=64..512,
         FT vs Eta parity, exact Fraction full-rank Gaussian elimination on both bases).
  2: 32 Warm-Start Multi-Step Bound & Cut Re-Optimization chains (64 warm steps)
        under Forrest-Tomlin + incremental DSE (optimal & infeasible branches).
  3: 64 Certified Exact-Rational LP Presolve + Postsolve cases (exact_presolve=true vs false):
        - 28 Optimal structured LPs (singletons, doubleton chains, parallel rows, forcing rows,
          dual-fixed & pairwise dominated columns, implied-free, maximize+offset, ranged/free/fixed)
        - 14 Infeasible LPs (presolve-detected & reduced-LP Farkas unwind to ORIGINAL model)
        - 12 Unbounded LPs (recession-ray unwind to ORIGINAL model)
        - 10 Fail-closed cases (non-dyadic 1/3 & 1/7 skips, 2^200 overflow skips, LP-relaxation
          integrity on integer-tagged models).
  4: 24 Exact-Rational MILP Structural Presolve cases (exact_structural_presolve=true vs false,
        threads=1 == threads=2 parity, zero-tolerance original feasibility, exact brute-force check).
  5: 18 Adversarial Forged Singular / Dual-Violation Basis Witnesses (100% rejected by unchanged
        Banach/Neumann verifier).

Verifies bit-exact identical canonical record digests across Debug == ReleaseSafe == ReleaseFast
with 0 violations, 0 cold fallbacks, and 100% forgery rejections.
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


def is_full_rank_fraction(mat_rows) -> bool:
    """Exact Gaussian elimination over Q (fractions.Fraction)."""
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
        for j, coef in terms:
            agg[j] = agg.get(j, F(0)) + rat(coef)
        for bound, s in ((hi, F(1)), (lo, F(-1))):
            if math.isfinite(bound):
                row = [F(0)] * n
                rhs = rat(bound) * s
                for j, coef in agg.items():
                    rhs -= s * coef * shift[j]
                    row[first[j]] += s * coef * sign[j]
                    if second[j] is not None:
                        row[second[j]] -= s * coef
                a_rows.append(row)
                b.append(rhs)

    for j, (lo, hi, _, _) in enumerate(vars_m):
        if math.isfinite(lo) and math.isfinite(hi):
            row = [F(0)] * n
            row[first[j]] = F(1)
            a_rows.append(row)
            b.append(rat(hi) - rat(lo))

    return n, len(b), c, a_rows, b, shift, first, second, sign


def verify_lp_record(rec, vars_m, rows_m, maximize, offset, tol, expect_status=None, expect_zero_ray_vars=None):
    errs = []
    st = rec["status"]
    if expect_status is not None and st != expect_status:
        errs.append(f"expected status={expect_status}, got {st}")
    if not rec["ds_ver"] or not rec["lp_ver"] or not rec["can_ver"]:
        errs.append(f"verifier failed: ds={rec['ds_ver']} lp={rec['lp_ver']} can={rec['can_ver']}")
    if rec["ft"] != rec["fr"]:
        errs.append(f"forgeries not 100% rejected: {rec['fr']}/{rec['ft']}")

    # Strict -0.0 canonicalization check on all emitted float vectors
    for k in ("obj", "sobj"):
        if is_neg_zero_hex(rec[k]):
            errs.append(f"noncanonical -0.0 in {k}")
    for k in ("x", "y", "rc", "can_x", "can_y", "farkas", "ray"):
        for h in rec[k]:
            if is_neg_zero_hex(h):
                errs.append(f"noncanonical -0.0 in {k}")
                break

    can_n, can_m, can_c, can_A, can_b, shift, first, second, sign = build_canonical_python(vars_m, rows_m)
    m_orig = len(rows_m)
    n_orig = len(vars_m)
    vtol = F(100) * rat(tol)

    if st == "optimal":
        x = [hex_to_rat(h) for h in rec["x"]]
        y = [hex_to_rat(h) for h in rec["y"]]
        rc = [hex_to_rat(h) for h in rec["rc"]]
        cx = [hex_to_rat(h) for h in rec["can_x"]]
        cy = [hex_to_rat(h) for h in rec["can_y"]]
        obj = hex_to_rat(rec["obj"])
        sobj = hex_to_rat(rec["sobj"])

        if len(x) != n_orig or len(y) != m_orig or len(rc) != n_orig:
            errs.append("dimension mismatch on original x/y/rc")
            return errs

        # Primal bounds & rows in exact Fraction
        for j, (lo, hi, _, _) in enumerate(vars_m):
            if math.isfinite(lo) and x[j] < rat(lo) - vtol:
                errs.append(f"primal lo viol var {j}")
            if math.isfinite(hi) and x[j] > rat(hi) + vtol:
                errs.append(f"primal hi viol var {j}")
        for i, (lo, hi, terms) in enumerate(rows_m):
            act = sum((rat(a) * x[j] for j, a in terms), F(0))
            if math.isfinite(lo) and act < rat(lo) - vtol:
                errs.append(f"row lo viol row {i}")
            if math.isfinite(hi) and act > rat(hi) + vtol:
                errs.append(f"row hi viol row {i}")

        # Exact canonical primal, dual, and strong duality
        for j in range(can_n):
            if cx[j] < -vtol:
                errs.append(f"can_x[{j}] < 0")
        for i in range(can_m):
            if cy[i] > vtol:
                errs.append(f"can_y[{i}] > 0")
            if dot(can_A[i], cx) > can_b[i] + vtol:
                errs.append(f"can row {i} violated")
        for j in range(can_n):
            aty = sum((can_A[i][j] * cy[i] for i in range(can_m)), F(0))
            if aty > can_c[j] + vtol:
                errs.append(f"can dual col {j} violated")
        p_can = dot(can_c, cx)
        d_can = dot(can_b, cy)
        scale = F(1) + max(abs(p_can), abs(d_can))
        if abs(p_can - d_can) > vtol * scale:
            errs.append(f"strong duality gap {float(abs(p_can - d_can))}")

        # Objective consistency
        orig_obj = rat(offset) + sum((rat(v[2]) * x[j] for j, v in enumerate(vars_m)), F(0))
        if abs(orig_obj - obj) > vtol * (F(1) + abs(orig_obj)):
            errs.append("objective mismatch")
        exp_sobj = -obj if maximize else obj
        if abs(exp_sobj - sobj) > vtol * (F(1) + abs(exp_sobj)):
            errs.append("source_objective mismatch")

        # Full-rank Gaussian elimination over Q on original BoundedBasis (for m_orig <= 64)
        bb = rec["bb_basis"]
        if len(bb) != m_orig or len(set(bb)) != m_orig:
            errs.append(f"invalid bb_basis len={len(bb)} m={m_orig}")
        elif 0 < m_orig <= 64:
            mat = [[F(0)] * m_orig for _ in range(m_orig)]
            col_map = [{} for _ in range(n_orig)]
            for i, (_, _, terms) in enumerate(rows_m):
                for j, a in terms:
                    col_map[j][i] = col_map[j].get(i, F(0)) + rat(a)
            for k, col in enumerate(bb):
                if col < n_orig:
                    for i, a in col_map[col].items():
                        mat[i][k] = a
                else:
                    mat[col - n_orig][k] = F(-1)
            if not is_full_rank_fraction(mat):
                errs.append("bb_basis is SINGULAR over Q!")

        # Full-rank Gaussian elimination over Q on canonical BasisCertificate (for can_m <= 64)
        bc = rec["bc_basis"]
        if len(bc) != can_m or len(set(bc)) != can_m:
            errs.append(f"invalid bc_basis len={len(bc)} can_m={can_m}")
        elif 0 < can_m <= 64:
            mat = [[F(0)] * can_m for _ in range(can_m)]
            for k, col in enumerate(bc):
                if col < can_n:
                    for i in range(can_m):
                        mat[i][k] = can_A[i][col]
                else:
                    mat[col - can_n][k] = F(1)
            if not is_full_rank_fraction(mat):
                errs.append("bc_basis is SINGULAR over Q!")

    elif st == "infeasible":
        fk = [hex_to_rat(h) for h in rec["farkas"]]
        if len(fk) != can_m:
            errs.append("farkas length mismatch")
            return errs
        if any(v < 0 for v in fk):
            errs.append("farkas has negative entry")
        for j in range(can_n):
            col_dot = sum((can_A[i][j] * fk[i] for i in range(can_m)), F(0))
            if col_dot < 0:
                errs.append(f"farkas A^T f < 0 at col {j}")
        bf = dot(can_b, fk)
        if bf >= -rat(tol):
            errs.append(f"farkas b^T f = {float(bf)} not < -tol")

    elif st == "unbounded":
        cx = [hex_to_rat(h) for h in rec["can_x"]]
        ry = [hex_to_rat(h) for h in rec["ray"]]
        if len(cx) != can_n or len(ry) != can_n:
            errs.append("unbounded ray/x len mismatch")
            return errs
        if any(v < 0 for v in cx):
            errs.append("unbounded base x < 0")
        if any(v < 0 for v in ry):
            errs.append("unbounded ray < 0")
        for i in range(can_m):
            if dot(can_A[i], cx) > can_b[i] + rat(tol):
                errs.append(f"unbounded base x violates row {i}")
            if dot(can_A[i], ry) > 0:
                errs.append(f"unbounded ray violates A*r <= 0 at row {i}")
        cr = dot(can_c, ry)
        if cr >= -rat(tol):
            errs.append(f"unbounded c^T r = {float(cr)} not < -tol")
        if expect_zero_ray_vars:
            for j in expect_zero_ray_vars:
                if ry[first[j]] != 0:
                    errs.append(f"704f zero-guard violated: ray[first[{j}]] = {ry[first[j]]} != 0")
                if second[j] is not None and ry[second[j]] != 0:
                    errs.append(f"704f zero-guard violated: ray[second[{j}]] != 0")
    else:
        errs.append(f"unexpected status: {st}")

    return errs


def zig_f64(v: float) -> str:
    if math.isinf(v):
        return "inf" if v > 0 else "-inf"
    return repr(float(v))


def generate_corpus():
    rng = random.Random(20240204)
    lp_cases = []
    warm_cases = []
    milp_cases = []
    singular_cases = []
    cid = 0

    # --- Family 0: 24 704f numerical edge cases ---
    # 0A: 8 cases with |c^T z| <= 2^-60 and zero entries in ray (ldexp zero-guard!)
    for k, exp in enumerate([-60, -64, -72, -80, -90, -100, -110, -120]):
        tiny = math.ldexp(1.0, exp)
        vars_m = [
            (0.0, math.inf, -tiny, 0),
            (0.0, math.inf, 1.0 + 0.5 * (k % 3), 0),
            (0.0, 5.0, 0.0, 0),
            (0.0, 4.0, 2.0, 0),
        ]
        rows_m = [
            (-math.inf, 3.0, [(1, 1.0), (2, 1.0)]),
            (-math.inf, 2.0, [(0, -1.0), (1, 1.0), (3, 1.0)]),
        ]
        lp_cases.append({
            "id": cid, "family": 0, "vars": vars_m, "rows": rows_m,
            "maximize": False, "offset": 0.0, "tol": 1e-8,
            "use_ft": True, "lu_max_updates": 64, "dse_refresh": 256,
            "exact_presolve": False, "allow_cold_fallback": False,
            "compare_baseline": False,
            "expect_status": "unbounded", "expect_zero_ray_vars": [1, 2, 3],
        })
        cid += 1

    # 0B: 8 cases with m_orig == 0 and tiny negative costs
    for c_neg in [-1e-9, -1e-12, -1e-15, -math.ldexp(1.0, -54), -math.ldexp(1.0, -60), -math.ldexp(1.0, -80), -math.ldexp(1.0, -100), -math.ldexp(1.0, -150)]:
        vars_m = [
            (0.0, math.inf, c_neg, 0),
            (0.0, 5.0, 1.0, 0),
            (-2.0, 3.0, 0.5, 0),
        ]
        lp_cases.append({
            "id": cid, "family": 0, "vars": vars_m, "rows": [],
            "maximize": False, "offset": 0.0, "tol": 1e-8,
            "use_ft": True, "lu_max_updates": 64, "dse_refresh": 256,
            "exact_presolve": False, "allow_cold_fallback": False,
            "compare_baseline": False,
            "expect_status": "unbounded", "expect_zero_ray_vars": [1, 2],
        })
        cid += 1

    # 0C: 8 cases with m_orig == 0, upper-only / free tiny positive costs
    for k, exp in enumerate([-32, -45, -54, -60, -70, -85, -100, -140]):
        tiny = math.ldexp(1.0, exp)
        if k % 2 == 0:
            vars_m = [(-math.inf, 10.0, tiny, 0), (0.0, 4.0, 2.0, 0)]
        else:
            vars_m = [(-math.inf, math.inf, tiny, 0), (0.0, 4.0, -1.0, 0)]
        lp_cases.append({
            "id": cid, "family": 0, "vars": vars_m, "rows": [],
            "maximize": False, "offset": 0.0, "tol": 1e-8,
            "use_ft": True, "lu_max_updates": 64, "dse_refresh": 256,
            "exact_presolve": False, "allow_cold_fallback": False,
            "compare_baseline": False,
            "expect_status": "unbounded", "expect_zero_ray_vars": [1],
        })
        cid += 1

    # --- Family 1: 36 Cold LPs + FT/DSE spike/refactor stress cases ---
    # 1A: 12 random bounded/ranged/maximize LPs with tight FT refactor & DSE refresh
    for k in range(12):
        n = rng.randint(8, 24)
        m_cnt = rng.randint(5, 14)
        vars_m = []
        for j in range(n):
            lo = 0.0 if rng.random() < 0.7 else -2.0
            hi = rng.choice([2.0, 4.0, 6.0, math.inf])
            c = rng.choice([-4.0, -2.5, -1.5, -0.5, 0.25, 1.0, 2.0])
            vars_m.append((lo, hi, c, 0))
        rows_m = []
        for i in range(m_cnt):
            k_terms = rng.randint(2, min(5, n))
            cols = rng.sample(range(n), k_terms)
            terms = [(j, rng.choice([0.5, 1.0, 1.5, 2.0, -0.5])) for j in cols]
            rows_m.append((-math.inf, rng.choice([3.0, 5.0, 8.0]), terms))
        lp_cases.append({
            "id": cid, "family": 1, "vars": vars_m, "rows": rows_m,
            "maximize": (k % 3 == 0), "offset": float(k % 4) * 1.5, "tol": 1e-8,
            "use_ft": True, "lu_max_updates": [4, 6, 8, 16][k % 4],
            "dse_refresh": [4, 8, 16, 64][k % 4],
            "exact_presolve": False, "allow_cold_fallback": False,
            "compare_baseline": True, "expect_status": None,
        })
        cid += 1

    # 1B: 10 sparse multi-pivot LPs (n=64..512) comparing FT vs Eta
    for k, (n, lu_max, dse_ref) in enumerate([
        (64, 4, 8), (64, 8, 16), (96, 6, 12), (128, 8, 16), (128, 32, 64),
        (192, 16, 32), (256, 16, 32), (256, 64, 128), (384, 32, 64), (512, 64, 256),
    ]):
        vars_m = [(0.0, 2.0, -float((j * 11 + 3 + k) % 19 + 1) / 4.0, 0) for j in range(n)]
        rows_m = []
        for i in range(n // 2):
            b = 2 * i
            if b + 3 < n:
                rows_m.append((-math.inf, 4.5, [(b, 1.0), (b + 1, 2.0), (b + 2, 1.0), (b + 3, 1.5)]))
            if i % 4 == 0 and b + 1 < n:
                rows_m.append((1.0, 1.0, [(b, 1.0), (b + 1, 1.0)]))
        lp_cases.append({
            "id": cid, "family": 1, "vars": vars_m, "rows": rows_m,
            "maximize": False, "offset": 0.0, "tol": 1e-7,
            "use_ft": True, "lu_max_updates": lu_max, "dse_refresh": dse_ref,
            "exact_presolve": False, "allow_cold_fallback": False,
            "compare_baseline": True, "expect_status": "optimal",
        })
        cid += 1

    # 1C: 6 ill-scaled FT spike-refactor LPs (forces FT multiplier/pivot guards!)
    for k in range(6):
        sc = float(2 ** (8 + 2 * k))
        vars_m = [
            (0.0, 4.0, -3.0, 0), (0.0, 4.0, -2.0, 0), (0.0, 4.0, -4.0, 0),
            (0.0, 4.0, -1.5, 0), (0.0, 4.0, -2.5, 0), (0.0, 4.0, -3.5, 0),
        ]
        rows_m = [
            (-math.inf, 5.0 * sc, [(0, sc), (1, 1.0), (2, 0.5)]),
            (-math.inf, 6.0, [(1, 2.0), (2, 1.0), (3, 1.0)]),
            (-math.inf, 4.0 / sc, [(2, 1.0 / sc), (3, 2.0 / sc), (4, 1.0 / sc)]),
            (-math.inf, 7.0, [(0, 1.0), (3, 1.0), (4, 2.0), (5, 1.5)]),
            (1.0, 5.0, [(1, 1.0), (4, 1.0), (5, 2.0)]),
        ]
        lp_cases.append({
            "id": cid, "family": 1, "vars": vars_m, "rows": rows_m,
            "maximize": False, "offset": 0.0, "tol": 1e-7,
            "use_ft": True, "lu_max_updates": 4, "dse_refresh": 4,
            "exact_presolve": False, "allow_cold_fallback": False,
            "compare_baseline": True, "expect_status": "optimal",
        })
        cid += 1

    # 1D: 8 infeasible / unbounded / primal+dual infeasible under FT
    for k in range(4):
        vars_m = [(0.0, 10.0, 1.0, 0), (0.0, 10.0, 2.0, 0), (0.0, 10.0, -1.0, 0)]
        rows_m = [
            (-math.inf, 2.0, [(0, 1.0), (1, 1.0)]),
            (5.0 + k, math.inf, [(0, 1.0), (1, 1.0)]),
            (-math.inf, 8.0, [(1, 1.0), (2, 1.0)]),
        ]
        lp_cases.append({
            "id": cid, "family": 1, "vars": vars_m, "rows": rows_m,
            "maximize": False, "offset": 0.0, "tol": 1e-8,
            "use_ft": True, "lu_max_updates": 4, "dse_refresh": 4,
            "exact_presolve": False, "allow_cold_fallback": False,
            "compare_baseline": True, "expect_status": "infeasible",
        })
        cid += 1
    for k in range(4):
        # Primal + dual infeasible -> MUST certify .infeasible!
        vars_m = [(0.0, math.inf, -2.0, 0), (0.0, math.inf, -3.0, 0), (0.0, 5.0, 1.0, 0)]
        rows_m = [
            (-math.inf, 1.0, [(0, 1.0), (1, -1.0)]),
            (4.0 + k, math.inf, [(0, 1.0), (1, -1.0)]),
        ]
        lp_cases.append({
            "id": cid, "family": 1, "vars": vars_m, "rows": rows_m,
            "maximize": False, "offset": 0.0, "tol": 1e-8,
            "use_ft": True, "lu_max_updates": 4, "dse_refresh": 4,
            "exact_presolve": False, "allow_cold_fallback": False,
            "compare_baseline": False, "expect_status": "infeasible",
        })
        cid += 1

    # --- Family 2: 32 Warm-Start Multi-Step Chains (64 warm steps) under FT+DSE ---
    for k in range(32):
        n = 16 if k < 24 else 64
        vars_m = [(0.0, 2.0, -float((j * 11 + 3 + k) % 19 + 1) / 4.0, 0) for j in range(n)]
        rows_m = []
        for i in range(n // 2):
            b = 2 * i
            if b + 3 < n:
                rows_m.append((-math.inf, 4.5, [(b, 1.0), (b + 1, 2.0), (b + 2, 1.0), (b + 3, 1.5)]))
            if i % 4 == 0 and b + 1 < n:
                rows_m.append((1.0, 1.0, [(b, 1.0), (b + 1, 1.0)]))
        step1_bounds = [(0, False, 0.0, True, 0.5), (2, True, 0.25, False, 0.0)]
        step1_cuts = [(-math.inf, 2.0, [(4, 1.0), (5, 1.0), (6, 1.0)])]
        if k % 4 == 3:
            # Make step 2 infeasible via contradictory cut!
            step2_bounds = []
            step2_cuts = [(20.0, math.inf, [(0, 1.0), (1, 1.0)])]
            exp2 = "infeasible"
        else:
            step2_bounds = [(3, False, 0.0, True, 0.75)]
            step2_cuts = [(-math.inf, 1.75, [(1, 1.0), (3, 1.0), (7, 1.0)])]
            exp2 = "optimal"
        warm_cases.append({
            "id": cid, "family": 2, "vars": vars_m, "rows": rows_m,
            "maximize": False, "offset": 0.0, "tol": 1e-7,
            "lu_max_updates": [4, 8, 16, 64][k % 4],
            "dse_refresh": [4, 8, 32, 256][k % 4],
            "steps": [
                {"bounds": step1_bounds, "cuts": step1_cuts, "expect_status": "optimal"},
                {"bounds": step2_bounds, "cuts": step2_cuts, "expect_status": exp2},
            ],
        })
        cid += 1

    # --- Family 3: 64 Certified Exact-Rational LP Presolve + Postsolve cases ---
    # 3A: 28 Optimal structured LPs (all presolve rules!)
    for k in range(20):
        blocks = 1 + (k % 5) * 4 if k < 16 else [16, 24, 32, 48][k - 16]
        vars_m = []
        rows_m = []
        for b in range(blocks):
            c0 = -float((b * 7 + 3 + k) % 13 + 1) / 4.0
            c2 = -float((b * 11 + 5 + k) % 17 + 1) / 4.0
            vars_m.extend([
                (0.0, 8.0, c0, 0),
                (0.0, 20.0, -0.5, 0),
                (0.0, 6.0, c2, 0),
                (1.0, 1.0, 0.25, 0),       # fixed
                (0.0, 5.0, 2.0, 0),        # dual-fixed
                (-10.0, 100.0, 0.125, 0),  # implied-free
            ])
        for b in range(blocks):
            bs = b * 6
            nb = ((b + 1) % blocks) * 6
            rows_m.append((-math.inf, 6.0, [(bs + 0, 2.0)]))  # singleton
            rows_m.append((1.0, 1.0, [(bs + 0, -2.0), (bs + 1, 1.0)]))  # doubleton eq
            if blocks > 1:
                rows_m.append((-math.inf, 8.5, [(bs + 0, 1.0), (bs + 2, 2.0), (nb + 0, 0.5), (bs + 3, 1.0), (bs + 4, 1.0)]))
                rows_m.append((-math.inf, 20.0, [(bs + 0, 2.0), (bs + 2, 4.0), (nb + 0, 1.0), (bs + 3, 2.0), (bs + 4, 2.0)]))
            else:
                rows_m.append((-math.inf, 8.5, [(bs + 0, 1.0), (bs + 2, 2.0), (bs + 3, 1.0), (bs + 4, 1.0)]))
                rows_m.append((-20.0, math.inf, [(bs + 0, -2.0), (bs + 2, -4.0), (bs + 3, -2.0), (bs + 4, -2.0)]))
            rows_m.append((2.0, 2.0, [(bs + 0, -1.0), (bs + 2, -1.0), (bs + 5, 1.0)]))
        lp_cases.append({
            "id": cid, "family": 3, "vars": vars_m, "rows": rows_m,
            "maximize": (k % 5 == 0), "offset": float(k % 3) * 2.5, "tol": 1e-8,
            "use_ft": True, "lu_max_updates": 32, "dse_refresh": 64,
            "exact_presolve": True, "allow_cold_fallback": False,
            "compare_baseline": True, "expect_status": "optimal",
            "expect_presolve_applied": True, "expect_zero_pre_fb": True,
        })
        cid += 1

    # 8 more optimal presolve LPs: forcing rows + pairwise dominated columns + free/upper-only + ranged
    for k in range(8):
        if k < 4:
            # Forcing row + pairwise dominated column
            vars_m = [
                (0.0, 5.0, -1.0, 0),
                (0.0, 5.0, -2.0, 0),
                (0.0, math.inf, -3.0 - 0.5 * k, 0),
                (0.0, 10.0, -1.0, 0),
                (0.0, 4.0, -2.0, 0),
            ]
            rows_m = [
                (-math.inf, 0.0, [(0, 1.0), (1, 2.0)]),  # forcing
                (6.0, 6.0, [(2, 1.0), (3, 1.0), (4, 1.0)]),  # col 2 dominates col 3
                (-math.inf, 10.0 + k, [(2, 2.0), (3, 2.0), (4, -1.0)]),
            ]
        else:
            # Free + upper-only + doubleton + ranged parallel
            vars_m = [
                (-math.inf, math.inf, 2.0, 0),
                (-math.inf, 4.0, 3.0, 0),
                (0.0, 6.0, 5.0, 0),
                (0.0, 10.0, 1.0, 0),
            ]
            rows_m = [
                (1.0 + (k - 4), 1.0 + (k - 4), [(0, 1.0), (2, -2.0)]),
                (2.0, 7.0, [(1, 1.0), (2, 1.0)]),
                (2.0, 16.0, [(1, 2.0), (2, 2.0)]),
                (-math.inf, 9.0, [(2, 1.0), (3, 1.0)]),
            ]
        lp_cases.append({
            "id": cid, "family": 3, "vars": vars_m, "rows": rows_m,
            "maximize": (k >= 4), "offset": 3.5 if k >= 4 else 0.0, "tol": 1e-8,
            "use_ft": True, "lu_max_updates": 32, "dse_refresh": 64,
            "exact_presolve": True, "allow_cold_fallback": False,
            "compare_baseline": True, "expect_status": "optimal",
            "expect_presolve_applied": True, "expect_zero_pre_fb": True,
        })
        cid += 1

    # 3B: 14 Infeasible presolve LPs (presolve-detected & reduced-LP Farkas unwind)
    for k in range(14):
        if k < 5:
            # Parallel row conflict directly in presolve
            vars_m = [(0.0, 10.0, 1.0, 0), (0.0, 10.0, 2.0, 0)]
            rows_m = [
                (-math.inf, 4.0 + k, [(0, 1.0), (1, 2.0)]),
                (10.0 + 2 * k, math.inf, [(0, 2.0), (1, 4.0)]),
            ]
        elif k < 10:
            # Doubleton substitution + reduced-LP Farkas unwind
            vars_m = [(0.0, 10.0, 1.0, 0), (0.0, 10.0, 1.0, 0), (0.0, 10.0, 1.0, 0), (0.0, 10.0, 1.0, 0)]
            rows_m = [
                (0.0, 0.0, [(0, -2.0), (3, 1.0)]),
                (-math.inf, 2.0, [(0, 1.0), (1, 1.0), (2, 1.0)]),
                (6.0 + k, math.inf, [(3, 1.0), (1, 2.0), (2, 2.0)]),
            ]
        else:
            # Singleton bound contradiction
            vars_m = [(0.0, 10.0, 1.0, 0), (0.0, 5.0, -1.0, 0)]
            rows_m = [
                (-math.inf, 4.0, [(0, 2.0)]),
                (6.0 + k, math.inf, [(0, 2.0)]),
                (-math.inf, 8.0, [(0, 1.0), (1, 1.0)]),
            ]
        lp_cases.append({
            "id": cid, "family": 3, "vars": vars_m, "rows": rows_m,
            "maximize": False, "offset": 0.0, "tol": 1e-8,
            "use_ft": True, "lu_max_updates": 32, "dse_refresh": 64,
            "exact_presolve": True, "allow_cold_fallback": False,
            "compare_baseline": True, "expect_status": "infeasible",
            "expect_presolve_applied": True, "expect_zero_pre_fb": True,
        })
        cid += 1

    # 3C: 12 Unbounded presolve LPs (recession ray unwind through doubletons/fixed/parallel)
    for k in range(12):
        vars_m = [
            (0.0, math.inf, -1.0 - 0.25 * (k % 4), 0),
            (0.0, math.inf, -2.0, 0),
            (0.0, math.inf, 0.5, 0),
            (2.0, 2.0, 1.0, 0),
        ]
        rows_m = [
            (float(k % 3), float(k % 3), [(0, -2.0), (2, 1.0)]),
            (-math.inf, 5.0 + k, [(0, 1.0), (1, -1.0), (3, 1.0)]),
            (-math.inf, 20.0 + 2 * k, [(0, 2.0), (1, -2.0), (3, 2.0)]),
        ]
        lp_cases.append({
            "id": cid, "family": 3, "vars": vars_m, "rows": rows_m,
            "maximize": False, "offset": 0.0, "tol": 1e-8,
            "use_ft": True, "lu_max_updates": 32, "dse_refresh": 64,
            "exact_presolve": True, "allow_cold_fallback": False,
            "compare_baseline": True, "expect_status": "unbounded",
            "expect_presolve_applied": True, "expect_zero_pre_fb": True,
        })
        cid += 1

    # 3D: 10 Fail-closed presolve LPs (1/3 & 1/7 non-dyadic, 2^200 overflow, LP-relaxation of integer model)
    for k in range(4):
        d = [3.0, 7.0, 9.0, 11.0][k]
        vars_m = [(0.0, 10.0, -1.0, 0), (0.0, 10.0, -2.0, 0)]
        rows_m = [(1.0, 1.0, [(0, d), (1, d)])]
        lp_cases.append({
            "id": cid, "family": 3, "vars": vars_m, "rows": rows_m,
            "maximize": False, "offset": 0.0, "tol": 1e-8,
            "use_ft": True, "lu_max_updates": 32, "dse_refresh": 64,
            "exact_presolve": True, "allow_cold_fallback": False,
            "compare_baseline": True, "expect_status": "optimal",
        })
        cid += 1
    for k in range(3):
        huge = math.ldexp(1.0, 160 + 20 * k)
        vars_m = [(0.0, 10.0, -1.0, 0), (0.0, 10.0, -2.0, 0)]
        rows_m = [(-math.inf, huge * 2.0, [(0, huge), (1, huge)])]
        lp_cases.append({
            "id": cid, "family": 3, "vars": vars_m, "rows": rows_m,
            "maximize": False, "offset": 0.0, "tol": 1e-8,
            "use_ft": True, "lu_max_updates": 32, "dse_refresh": 64,
            "exact_presolve": True, "allow_cold_fallback": False,
            "compare_baseline": True, "expect_status": "optimal",
        })
        cid += 1
    for k in range(3):
        # Integer-tagged model solved via dual_simplex.solveLp -> MUST solve continuous LP relaxation!
        vars_m = [(0.0, 10.0, -1.0, 2), (0.0, 10.0, -1.0, 2)]
        rows_m = [
            (-math.inf, 3.0 + 2 * k, [(0, 2.0)]),
            (-math.inf, 2.5 + k, [(0, 1.0), (1, 1.0)]),
        ]
        lp_cases.append({
            "id": cid, "family": 3, "vars": vars_m, "rows": rows_m,
            "maximize": False, "offset": 0.0, "tol": 1e-8,
            "use_ft": True, "lu_max_updates": 32, "dse_refresh": 64,
            "exact_presolve": True, "allow_cold_fallback": False,
            "compare_baseline": True, "expect_status": "optimal",
        })
        cid += 1

    # --- Family 4: 24 Exact-Rational MILP Structural Presolve cases ---
    for k in range(20):
        # Small/medium MILPs with binary + integer + doubleton + fixed + dual-fixed + parallel rows
        vars_m = [
            (0.0, 1.0, -5.0 - (k % 3), 1),
            (0.0, 1.0, -4.0, 1),
            (0.0, 1.0, -3.5, 1),
            (0.0, 5.0, -3.0, 2),       # integer tightened by singleton 2*x3 <= 3 => x3 <= 1
            (0.0, 12.0, -1.0, 2),      # doubleton x4 = 2*x3
            (1.0, 1.0, 1.5, 0),        # fixed = 1
            (0.0, 4.0, 2.0, 0),        # dual-fixed = 0
        ]
        rows_m = [
            (-math.inf, 3.0 + (k % 2) * 2.0, [(3, 2.0)]),
            (0.0, 0.0, [(3, -2.0), (4, 1.0)]),
            (-math.inf, 4.5 + (k % 4) * 0.5, [(0, 2.0), (1, 2.0), (2, 1.5), (3, 1.0), (5, 1.0), (6, 1.0)]),
            (-math.inf, 14.0, [(0, 4.0), (1, 4.0), (2, 3.0), (3, 2.0), (5, 2.0), (6, 2.0)]),
            (-math.inf, 2.0 + (k % 2), [(0, 1.0), (1, 1.0), (2, 1.0)]),
        ]
        milp_cases.append({
            "id": cid, "family": 4, "vars": vars_m, "rows": rows_m,
            "maximize": False, "offset": float(k % 3), "expect_status": "optimal",
            "brute_force": True,
        })
        cid += 1

    # 4 infeasible MILPs caught by integer singleton rounding!
    for k in range(4):
        vars_m = [(0.0, 1.0, -1.0, 1), (0.0, 4.0, -2.0, 2)]
        rows_m = [
            (1.0 + 2 * k, 1.0 + 2 * k, [(0, 2.0)]),  # 2*x0 = odd -> infeasible over Z!
            (-math.inf, 5.0, [(0, 1.0), (1, 1.0)]),
        ]
        milp_cases.append({
            "id": cid, "family": 4, "vars": vars_m, "rows": rows_m,
            "maximize": False, "offset": 0.0, "expect_status": "infeasible",
            "brute_force": False,
        })
        cid += 1

    # --- Family 5: 18 Forged Singular / Dual-Violation Basis Witnesses ---
    for k in range(9):
        # Exact rank-2 3x3 singular basis with zero residual
        s = float(2 ** (k * 2))
        vars_m = [(0.0, 10.0, 0.0, 0), (0.0, 10.0, 0.0, 0), (0.0, 10.0, 0.0, 0)]
        rows_m = [
            (-math.inf, 3.0 * s, [(0, 1.0 * s), (1, 2.0 * s), (2, 3.0 * s)]),
            (-math.inf, 6.0 * s, [(0, 2.0 * s), (1, 4.0 * s), (2, 6.0 * s)]),
            (-math.inf, 5.0 * s, [(0, 1.0 * s), (1, 1.0 * s), (2, 2.0 * s)]),
        ]
        singular_cases.append({
            "id": cid, "vars": vars_m, "rows": rows_m,
            "basis": [0, 1, 2], "col_status": [0, 0, 0, 2, 2, 2],
            "x": [1.0, 1.0, 0.0], "y": [0.0, 0.0, 0.0], "rc": [0.0, 0.0, 0.0],
        })
        cid += 1
    for k in range(9):
        # Scalar 1x1 B=[[3]] with off-basis -2^(60+8k) dual sign violation
        off = -math.ldexp(1.0, 60 + 8 * k)
        vars_m = [(0.0, math.inf, 1.0, 0), (0.0, math.inf, 0.0, 0)]
        rows_m = [(3.0, 3.0, [(0, 3.0), (1, off)])]
        singular_cases.append({
            "id": cid, "vars": vars_m, "rows": rows_m,
            "basis": [0], "col_status": [0, 1, 3],
            "x": [1.0, 0.0], "y": [1.0 / 3.0], "rc": [0.0, 0.0],
        })
        cid += 1

    return lp_cases, warm_cases, milp_cases, singular_cases


def emit_zig_corpus(path: Path, lp_cases, warm_cases, milp_cases, singular_cases):
    lines = [
        "const std = @import(\"std\");",
        "pub const inf = std.math.inf(f64);",
        "pub const TermSpec = struct { j: usize, a: f64 };",
        "pub const VarSpec = struct { lo: f64, hi: f64, cost: f64, kind: u8 };",
        "pub const RowSpec = struct { lo: f64, hi: f64, terms: []const TermSpec };",
        "pub const LpCase = struct {",
        "    id: usize, family: usize, vars: []const VarSpec, rows: []const RowSpec,",
        "    maximize: bool, offset: f64, tol: f64, use_ft: bool,",
        "    lu_max_updates: usize, dse_refresh: usize, exact_presolve: bool,",
        "    allow_cold_fallback: bool, compare_baseline: bool,",
        "};",
        "pub const BoundSpec = struct { j: usize, set_lo: bool, lo: f64, set_hi: bool, hi: f64 };",
        "pub const WarmStepSpec = struct { bounds: []const BoundSpec, cuts: []const RowSpec };",
        "pub const WarmCase = struct {",
        "    id: usize, family: usize, vars: []const VarSpec, rows: []const RowSpec,",
        "    maximize: bool, offset: f64, tol: f64, lu_max_updates: usize, dse_refresh: usize,",
        "    steps: []const WarmStepSpec,",
        "};",
        "pub const MilpCase = struct {",
        "    id: usize, family: usize, vars: []const VarSpec, rows: []const RowSpec,",
        "    maximize: bool, offset: f64,",
        "};",
        "pub const SingularCase = struct {",
        "    id: usize, vars: []const VarSpec, rows: []const RowSpec,",
        "    basis: []const usize, col_status: []const u8,",
        "    x: []const f64, y: []const f64, rc: []const f64,",
        "};",
    ]

    def fmt_vars(vs):
        return "&.{" + ",".join(f".{{.lo={zig_f64(a)},.hi={zig_f64(b)},.cost={zig_f64(c)},.kind={k}}}" for a, b, c, k in vs) + "}"

    def fmt_rows(rs):
        out = []
        for lo, hi, ts in rs:
            tstr = "&.{" + ",".join(f".{{.j={j},.a={zig_f64(a)}}}" for j, a in ts) + "}"
            out.append(f".{{.lo={zig_f64(lo)},.hi={zig_f64(hi)},.terms={tstr}}}")
        return "&.{" + ",".join(out) + "}"

    lines.append("pub const lp_cases = [_]LpCase{")
    for c in lp_cases:
        lines.append(
            f"  .{{.id={c['id']},.family={c['family']},.vars={fmt_vars(c['vars'])},.rows={fmt_rows(c['rows'])},"
            f".maximize={'true' if c['maximize'] else 'false'},.offset={zig_f64(c['offset'])},.tol={zig_f64(c['tol'])},"
            f".use_ft={'true' if c['use_ft'] else 'false'},.lu_max_updates={c['lu_max_updates']},.dse_refresh={c['dse_refresh']},"
            f".exact_presolve={'true' if c['exact_presolve'] else 'false'},"
            f".allow_cold_fallback={'true' if c['allow_cold_fallback'] else 'false'},"
            f".compare_baseline={'true' if c['compare_baseline'] else 'false'}}},"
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
            cstr = fmt_rows(st["cuts"])
            s_items.append(f".{{.bounds={bstr},.cuts={cstr}}}")
        lines.append(
            f"  .{{.id={c['id']},.family={c['family']},.vars={fmt_vars(c['vars'])},.rows={fmt_rows(c['rows'])},"
            f".maximize={'true' if c['maximize'] else 'false'},.offset={zig_f64(c['offset'])},.tol={zig_f64(c['tol'])},"
            f".lu_max_updates={c['lu_max_updates']},.dse_refresh={c['dse_refresh']},.steps=&.{{{','.join(s_items)}}}}},"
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


def brute_force_milp(vars_m, rows_m, offset):
    """Exact Fraction brute-force MILP check for small binary+integer+fixed+dual-fixed models."""
    # Enumerate x0,x1,x2 in {0,1}, x3 in {0,1,2,3}, x4 = 2*x3, x5=1, x6=0
    best = None
    for x0 in (0, 1):
        for x1 in (0, 1):
            for x2 in (0, 1):
                for x3 in range(6):
                    x4 = 2 * x3
                    x = [F(x0), F(x1), F(x2), F(x3), F(x4), F(1), F(0)]
                    ok = True
                    for j, (lo, hi, _, _) in enumerate(vars_m):
                        if math.isfinite(lo) and x[j] < rat(lo):
                            ok = False
                            break
                        if math.isfinite(hi) and x[j] > rat(hi):
                            ok = False
                            break
                    if not ok:
                        continue
                    for lo, hi, terms in rows_m:
                        act = sum((rat(a) * x[j] for j, a in terms), F(0))
                        if math.isfinite(lo) and act < rat(lo):
                            ok = False
                            break
                        if math.isfinite(hi) and act > rat(hi):
                            ok = False
                            break
                    if not ok:
                        continue
                    obj = rat(offset) + sum((rat(v[2]) * x[j] for j, v in enumerate(vars_m)), F(0))
                    if best is None or obj < best:
                        best = obj
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zig", default=ZIG_DEFAULT)
    ap.add_argument("--work-dir", default="/tmp/ex024-oracle-work")
    ap.add_argument("--modes", nargs="+", default=["Debug", "ReleaseSafe", "ReleaseFast"])
    args = ap.parse_args()

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    corpus_zig = work / "oracle_cases_v024.zig"
    lp_cases, warm_cases, milp_cases, singular_cases = generate_corpus()
    emit_zig_corpus(corpus_zig, lp_cases, warm_cases, milp_cases, singular_cases)
    corpus_sha = hashlib.sha256(corpus_zig.read_bytes()).hexdigest()

    lp_by_id = {c["id"]: c for c in lp_cases}
    warm_by_id = {c["id"]: c for c in warm_cases}
    milp_by_id = {c["id"]: c for c in milp_cases}
    mode_digests = {}

    for mode in args.modes:
        bin_path = work / f"v024_oracle_{mode}"
        cache_dir = work / f"cache_{mode}"
        global_dir = work / f"global_{mode}"
        cmd = [
            args.zig, "build-exe",
            f"-O{mode}",
            "--dep", "extremum",
            "--dep", "oracle_cases_v024",
            f"-Mroot={ROOT / 'bench' / 'v024_oracle.zig'}",
            f"-Mextremum={ROOT / 'src' / 'root.zig'}",
            f"-Moracle_cases_v024={corpus_zig}",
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
                    errs = verify_lp_record(
                        r, c["vars"], c["rows"], c["maximize"], c["offset"], c["tol"],
                        expect_status=c.get("expect_status"),
                        expect_zero_ray_vars=c.get("expect_zero_ray_vars"),
                    )
                    if r["step"] == 0:
                        if c.get("expect_presolve_applied") and not r["pre_app"]:
                            errs.append("expected presolve_applied=true")
                        if c.get("expect_zero_pre_fb") and r["pre_fb"] != 0:
                            errs.append(f"expected pre_fb=0, got {r['pre_fb']}")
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
                        for s_idx in range(r["step"]):
                            st_spec = c["steps"][s_idx]
                            for j, sl, lo, sh, hi in st_spec["bounds"]:
                                v_lo, v_hi, v_c, v_k = vars_m[j]
                                vars_m[j] = (lo if sl else v_lo, hi if sh else v_hi, v_c, v_k)
                            for ct in st_spec["cuts"]:
                                rows_m.append(ct)
                            exp_st = st_spec["expect_status"]
                    errs = verify_lp_record(r, vars_m, rows_m, c["maximize"], c["offset"], c["tol"], expect_status=exp_st)
                    if errs:
                        violations += len(errs)
                        print(f"[{mode}] WARM id={cid} step={r['step']} VIOLATION: {errs}")
                    lp_recs[(cid, r["step"])] = r
            elif tag == "M":
                c = milp_by_id[r["id"]]
                errs = []
                if r["b_st"] != c["expect_status"] or r["p1_st"] != c["expect_status"] or r["p2_st"] != c["expect_status"]:
                    errs.append(f"status mismatch: b={r['b_st']} p1={r['p1_st']} p2={r['p2_st']} exp={c['expect_status']}")
                if not r["b_feas"] or not r["p1_feas"] or not r["p2_feas"]:
                    errs.append("milp feasibility false")
                if r["pfb"] != 0:
                    errs.append(f"milp presolve fallback={r['pfb']}")
                if c["expect_status"] == "optimal":
                    bo = hex_to_rat(r["b_obj"])
                    p1o = hex_to_rat(r["p1_obj"])
                    p2o = hex_to_rat(r["p2_obj"])
                    if bo != p1o or p1o != p2o:
                        errs.append(f"milp obj mismatch: b={bo} p1={p1o} p2={p2o}")
                    if r["p1_x"] != r["p2_x"]:
                        errs.append("milp 1T != 2T x vector")
                    # Exact Fraction original feasibility & integrality
                    xv = [hex_to_rat(h) for h in r["p1_x"]]
                    for j, (lo, hi, _, knd) in enumerate(c["vars"]):
                        if knd in (1, 2) and xv[j].denominator != 1:
                            errs.append(f"non-integer var {j}={xv[j]}")
                        if math.isfinite(lo) and xv[j] < rat(lo):
                            errs.append(f"lo viol var {j}")
                        if math.isfinite(hi) and xv[j] > rat(hi):
                            errs.append(f"hi viol var {j}")
                    for i, (lo, hi, terms) in enumerate(c["rows"]):
                        act = sum((rat(a) * xv[j] for j, a in terms), F(0))
                        if math.isfinite(lo) and act < rat(lo):
                            errs.append(f"row {i} lo viol")
                        if math.isfinite(hi) and act > rat(hi):
                            errs.append(f"row {i} hi viol")
                    if c["brute_force"]:
                        bf = brute_force_milp(c["vars"], c["rows"], c["offset"])
                        if bf != p1o:
                            errs.append(f"brute force obj={bf} != solver obj={p1o}")
                if errs:
                    violations += len(errs)
                    print(f"[{mode}] MILP id={r['id']} VIOLATION: {errs}")
            elif tag == "S":
                sing_tot += 1
                if not r["bb_ok"]:
                    sing_rej += 1
                else:
                    violations += 1
                    print(f"[{mode}] SINGULAR id={r['id']} ACCEPTED FORGERY!")

        # Check parity between primary (FT / presolve) and baseline on compare_baseline cases
        for c in lp_cases:
            if c["compare_baseline"]:
                r0 = lp_recs[(c["id"], 0)]
                r1 = lp_recs[(c["id"], 1)]
                if r0["status"] != r1["status"]:
                    violations += 1
                    print(f"[{mode}] PARITY id={c['id']} status {r0['status']} != {r1['status']}")
                elif r0["status"] == "optimal":
                    o0 = hex_to_rat(r0["obj"])
                    o1 = hex_to_rat(r1["obj"])
                    if abs(o0 - o1) > F(100) * rat(c["tol"]) * (F(1) + abs(o1)):
                        violations += 1
                        print(f"[{mode}] PARITY id={c['id']} obj {float(o0)} != {float(o1)}")

        print(
            f"[{mode:11s}] cases={len(lp_cases)+len(warm_cases)+len(milp_cases)+len(singular_cases)} "
            f"(lp={len(lp_cases)}, warm_steps={warm_steps_cnt}, milp={len(milp_cases)}, sing={sing_rej}/{sing_tot}) "
            f"forgeries={forg_r}/{forg_t} cold_fb={cold_fb} violations={violations} sha256={rec_sha}"
        )
        if violations != 0 or cold_fb != 0 or forg_r != forg_t or sing_rej != sing_tot:
            raise SystemExit(1)

    if len(set(mode_digests.values())) != 1:
        print(f"DIGEST MISMATCH ACROSS MODES: {mode_digests}")
        raise SystemExit(1)

    print(f"ORACLE v0.2.4 ALL MODES BIT-EXACT PASS! corpus_sha256={corpus_sha} record_sha256={next(iter(mode_digests.values()))}")


if __name__ == "__main__":
    main()
