#!/usr/bin/env python3
"""Independent fractions.Fraction oracle for Extremum v0.2.3 (stdlib only).

Generates diverse LP + warm-start bound-branching + cut-appending + MILP cases
across 10 families:
  0: 32 Cold Feasible Standard & Ranged LPs (min/max, offset, equality & inequality)
  1: 24 Cold Degenerate & Multiple-Optima LPs (Beale cycling + zero-slack + faces)
  2: 28 Cold Free / Fixed / Shifted / Upper-Only / Zero-Row / Zero-Col / Empty / Box LPs
  3: 24 Cold Primal-Infeasible LPs (including contradictory direct bounds & zero rows)
  4: 24 Cold Primal-Unbounded LPs (including free variables & shifted feasible bases)
  5: 16 Cold Primal + Dual Infeasible LPs (MUST certify .infeasible, NEVER .unbounded!)
  6: 20 Cold Large Sparse LPs (n = 100..512, banded + equality + multiple-optima blocks)
  7: 36 Warm-Start Multi-Step B&B Bound-Tightening Cases (from crossover BasisCertificate
        AND dual_simplex Solution; 2-step chains including optimal & infeasible branches!)
  8: 32 Warm-Start Multi-Cut Linear Cut Appending & Combined Bound+Cut Re-Optimization
        (single/multi cuts, ranged/equality cuts, infeasible cuts, sparse n=100..256!)
  9: 24 Opt-In MILP Cases (Barrier+Crossover Root + Warm Sparse Dual Simplex Nodes +
        exact cuts + threads=1 vs threads=2 parity + brute-force binary oracle!)

Independently verifies in exact `fractions.Fraction` arithmetic:
  - Optimal LPs & Warm Re-Optimizations:
    * Exact primal & dual feasibility + strong duality matching certificate.zig,
    * Exact BasisCertificate: |basis| == can_m, distinct, 0 superbasic, exact nonbasic 0,
      exact ||B x_B - b||_inf <= tol, AND 100% exact Fraction Gaussian-elimination full-rank!
    * Exact BoundedBasis: |bb_basis| == m_orig, distinct, exact status/bound values,
      AND 100% exact Fraction Gaussian-elimination full-rank!
    * Monotonic relaxation objective tightening on warm bound/cut steps + warm dual feasibility!
  - Infeasible LPs & Warm Infeasible Branches/Cuts:
    * ZERO-TOLERANCE exact Fraction Farkas proof (farkas >= 0, A^T farkas >= 0, b^T farkas < -tol)!
  - Unbounded LPs:
    * ZERO-TOLERANCE exact Fraction feasible base point + recession ray + c^T ray < -tol!
  - Separate numerical-linear-algebra audit witnesses:
    * Exact rank and true rational B^-T c_B / nonbasic reduced costs, ordinary LP-proof
      acceptance, stronger basis-verifier rejection, live singular warm-basis recovery,
      and no false-singular rejection of the extreme-scale M4-1 matrix.
  - MILPs:
    * ZERO-TOLERANCE exact Fraction integrality + original-model feasibility + bound closure +
      baseline agreement + independent brute-force integer check on small binary MILPs + thread parity!
  - >= 400 forgery rejections and bit-exact identical digest across Debug == ReleaseSafe == ReleaseFast!
"""
from __future__ import annotations

import argparse
from collections import Counter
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


def dot(a, b) -> F:
    return sum((x * y for x, y in zip(a, b)), F(0))


def build_canonical_python(vars_m, rows_m):
    """Exact independent replay of model.Canonical in Python Fraction."""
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
                rhs = rat(bound)
                row_d = {}
                for j, coef in agg.items():
                    if coef == 0:
                        continue
                    rhs -= coef * shift[j]
                    k1 = first[j]
                    row_d[k1] = row_d.get(k1, F(0)) + s * coef * sign[j]
                    if second[j] is not None:
                        k2 = second[j]
                        row_d[k2] = row_d.get(k2, F(0)) - s * coef
                row_d = {k: v for k, v in row_d.items() if v != 0}
                a_rows.append(row_d)
                b.append(s * rhs)

    for j, (lo, hi, _, _) in enumerate(vars_m):
        if math.isfinite(lo) and math.isfinite(hi):
            a_rows.append({first[j]: F(1)})
            b.append(rat(hi) - rat(lo))

    return n, len(a_rows), a_rows, b, c, shift, first, second, sign


def exact_full_rank_sparse(m: int, n: int, a_rows, basis) -> bool:
    """Exact rational full-rank proof for m x m basis B = [A, +-I][:, basis] via Fraction elimination."""
    if len(basis) != m:
        return False
    if m == 0:
        return True
    basis_set = set(basis)
    if len(basis_set) != m:
        return False
    active_rows = [r for r in range(m) if (n + r) not in basis_set]
    struct_cols = [col for col in basis if col < n]
    k = len(active_rows)
    if len(struct_cols) != k:
        return False
    if k == 0:
        return True

    row_map = {r: idx for idx, r in enumerate(active_rows)}
    col_map = {c: idx for idx, c in enumerate(struct_cols)}

    rows = [{} for _ in range(k)]
    for orig_r, rr in row_map.items():
        for orig_c, val in a_rows[orig_r].items():
            cc = col_map.get(orig_c)
            if cc is not None and val != 0:
                rows[rr][cc] = val

    col_rows = [set() for _ in range(k)]
    for r in range(k):
        for c in rows[r]:
            col_rows[c].add(r)

    elim_r = [False] * k
    for _ in range(k):
        best_r = None
        best_deg = 10**9
        for r in range(k):
            if elim_r[r]:
                continue
            d = len(rows[r])
            if d == 0:
                return False
            if d < best_deg:
                best_deg = d
                best_r = r
                if d == 1:
                    break
        if best_r is None:
            return False
        best_c = min(rows[best_r].keys(), key=lambda c: (len(col_rows[c]), c))
        piv = rows[best_r][best_c]
        if piv == 0:
            return False
        elim_r[best_r] = True
        piv_row = {c: v for c, v in rows[best_r].items() if c != best_c}
        for c in rows[best_r]:
            col_rows[c].discard(best_r)
        for r in list(col_rows[best_c]):
            if elim_r[r]:
                continue
            mult = rows[r].pop(best_c) / piv
            col_rows[best_c].discard(r)
            for c, uv in piv_row.items():
                nv = rows[r].get(c, F(0)) - mult * uv
                if nv == 0:
                    if c in rows[r]:
                        del rows[r][c]
                        col_rows[c].discard(r)
                else:
                    if c not in rows[r]:
                        col_rows[c].add(r)
                    rows[r][c] = nv
        rows[best_r].clear()
    return True


def make_sparse_lp(n: int, seed_shift: int = 0):
    vars_ = [(0.0, 2.0, -float(((j * 11 + 3 + seed_shift) % 19) + 1) / 4.0, 0) for j in range(n)]
    rows_ = []
    for i in range(n // 2):
        k = 2 * i
        if k + 3 < n:
            rows_.append((-math.inf, 4.5, [(k, 1.0), (k + 1, 2.0), (k + 2, 1.0), (k + 3, 1.5)]))
        if i % 4 == 0 and k + 1 < n:
            rows_.append((1.0, 1.0, [(k, 1.0), (k + 1, 1.0)]))
    return vars_, rows_


def make_corpus():
    rng = random.Random(20260223)
    cold_cases = []
    warm_cases = []
    milp_cases = []
    cid = 0

    def add_cold(family, expect, vars_, rows_, maximize=False, offset=0.0):
        nonlocal cid
        cold_cases.append({
            "id": cid, "family": family, "expect": expect,
            "maximize": maximize, "offset": offset, "vars": vars_, "rows": rows_,
        })
        cid += 1

    # Family 0: 32 Cold Feasible Standard & Ranged LPs
    for k in range(32):
        n = rng.randint(3, 12)
        m_rows = rng.randint(2, 8)
        x_star = [rng.randint(0, 4) / 2.0 for _ in range(n)]
        vars_ = [(0.0, float(rng.randint(3, 8)), float(rng.randint(-8, 8)) / 2.0, 0) for _ in range(n)]
        rows_ = []
        for r in range(m_rows):
            cols = sorted(rng.sample(range(n), rng.randint(2, min(5, n))))
            terms = [(j, float(rng.choice([-3, -2, -1, 1, 2, 3])) / 2.0) for j in cols]
            val = sum(a * x_star[j] for j, a in terms)
            mode = (k + r) % 4
            if mode == 0:
                rows_.append((-math.inf, val + rng.randint(0, 4) / 2.0, terms))
            elif mode == 1:
                rows_.append((val - rng.randint(0, 4) / 2.0, math.inf, terms))
            elif mode == 2:
                rows_.append((val - rng.randint(1, 4) / 2.0, val + rng.randint(1, 4) / 2.0, terms))
            else:
                rows_.append((val, val, terms))
        add_cold(0, "optimal", vars_, rows_, maximize=(k % 3 == 0), offset=float((k % 5) - 2) * 1.5)

    # Family 1: 24 Cold Degenerate & Multiple-Optima LPs (including classic Beale cycling LP!)
    # Classic Beale LP
    add_cold(1, "optimal",
        [(0.0, math.inf, c, 0) for c in (-10.0, 57.0, 9.0, 24.0)],
        [
            (-math.inf, 0.0, [(0, 0.5), (1, -5.5), (2, -2.5), (3, 9.0)]),
            (-math.inf, 0.0, [(0, 0.5), (1, -1.5), (2, -0.5), (3, 1.0)]),
            (-math.inf, 1.0, [(0, 1.0)]),
        ])
    for k in range(23):
        n = rng.randint(4, 10)
        if k % 2 == 0:
            # Multiple-optima face LP (identical costs on simplex face)
            vars_ = [(0.0, 2.0, -1.0 if j < n // 2 else -float((j % 3) + 1) / 2.0, 0) for j in range(n)]
            rows_ = [(-math.inf, float(n // 2), [(j, 1.0) for j in range(n // 2)])]
            for r in range(rng.randint(1, 4)):
                cols = sorted(rng.sample(range(n), min(3, n)))
                rows_.append((-math.inf, float(rng.randint(2, 5)), [(j, 1.0) for j in cols]))
        else:
            # Degenerate zero-slack active constraints
            x_star = [float(rng.randint(0, 2)) for _ in range(n)]
            vars_ = [(0.0, 4.0, float(rng.randint(-6, 6)) / 2.0, 0) for _ in range(n)]
            rows_ = []
            for r in range(n + 2):
                cols = sorted(rng.sample(range(n), rng.randint(1, min(4, n))))
                terms = [(j, float(rng.choice([-2, -1, 1, 2])) / 2.0) for j in cols]
                val = sum(a * x_star[j] for j, a in terms)
                rows_.append((-math.inf, val, terms))
        add_cold(1, "optimal", vars_, rows_)

    # Family 2: 36 Cold Free / Fixed / Shifted / Upper-Only / Zero-Row / Zero-Col / Empty / Box + Audit Corner LPs
    add_cold(2, "optimal", [], [], offset=3.25)  # empty 0x0
    add_cold(2, "optimal", [], [(-1.0, 2.0, [])], offset=-2.0)  # n=0, m=1 feasible
    add_cold(2, "optimal", [(-2.0, 4.0, -1.5, 0), (1.0, 5.0, 2.0, 0), (2.5, 2.5, -3.0, 0)], [])  # box-only m=0
    add_cold(2, "optimal", [(-math.inf, math.inf, 0.0, 0), (-math.inf, 3.0, -1.0, 0)], [])  # box-only free+upper
    add_cold(2, "optimal", [(1.0, 1.0, -5.0, 0)], [(-math.inf, 2.0, [(0, 1.0)])])  # fixed var d<0 (m>0, Blocker 2 / Repro 1D)
    add_cold(2, "optimal", [(1.0, 1.0, -5.0, 0)], [])  # fixed var d<0 (m=0, Blocker 2)
    add_cold(2, "optimal", [(0.0, 1.0, 1.0, 0)], [(-math.inf, 1.0, [(0, 1.0)])], maximize=True)  # max zero-obj (Blocker 3)
    add_cold(2, "optimal", [(0.0, 1.0, 1.0, 0)], [], maximize=True)  # max zero-obj m=0 (Blocker 3)
    add_cold(2, "optimal", [(0.0, math.inf, 100.0, 0), (0.0, math.inf, 0.0, 0)], [(-math.inf, 0.0, [(0, 1.0), (1, 1.0)])])  # Repro 1A
    add_cold(2, "optimal", [(0.0, math.inf, -1.0, 0), (0.0, math.inf, 100.0, 0)], [(-math.inf, 1.0, [(0, 1.0), (1, 1.0)]), (-math.inf, 1.0, [(0, 1.0), (1, -1.0)])])  # Repro 1B
    add_cold(2, "optimal", [(0.0, 1e-7, 1000.0, 0)], [(-math.inf, 1.0, [(0, 1.0)])])  # Repro 1C var
    add_cold(2, "optimal", [(0.0, 10.0, -100.0, 0)], [(0.0, 1e-7, [(0, 1.0)])])  # Repro 1C row
    add_cold(2, "optimal", [(0.0, math.inf, 1.0, 0), (0.0, math.inf, 1.0 + 2.0**-27, 0), (0.0, math.inf, 5e10, 0)], [(0.0, math.inf, [(0, 1.0), (1, 1.0)]), (-math.inf, 0.0, [(0, 1.0), (1, 1.0 + 1e-11)]), (0.0, 0.0, [(2, 1.0)])])  # Blocker V2-3 BIG_C=5e10
    add_cold(2, "optimal", [(0.0, math.inf, 1.0, 0), (0.0, math.inf, 1.0 + 2.0**-27, 0), (0.0, math.inf, 1e15, 0)], [(0.0, math.inf, [(0, 1.0), (1, 1.0)]), (-math.inf, 0.0, [(0, 1.0), (1, 1.0 + 1e-11)]), (0.0, 0.0, [(2, 1.0)])])  # Blocker V2-3 BIG_C=1e15
    add_cold(2, "optimal", [(0.0, math.inf, -784.0, 0), (0.0, math.inf, -784.0, 0)], [(-math.inf, 784.0, [(0, 784.0), (1, 784.0)]), (-math.inf, 784.0, [(0, 784.0), (1, 784.0)])])  # Blocker V3-1 M=784
    add_cold(2, "optimal", [(0.0, math.inf, -51380224.0, 0), (0.0, math.inf, -51380224.0, 0)], [(-math.inf, 51380224.0, [(0, 51380224.0), (1, 51380224.0)]), (-math.inf, 51380224.0, [(0, 51380224.0), (1, 51380224.0)])])  # Blocker V3-1 M=51380224
    add_cold(2, "optimal", [(0.0, math.inf, -(2.0**35), 0), (0.0, math.inf, -(2.0**-27), 0), (0.0, math.inf, -(2.0**75), 0)], [(-math.inf, 1.0, [(0, 1.0), (2, 2.0**40)]), (-math.inf, 2.0, [(0, 1.0), (1, 1.0)])])  # Blocker V3-2 Repro 2A
    add_cold(2, "optimal", [(0.0, math.inf, 0.0, 0), (0.0, math.inf, 2.0**-40, 0)], [(-math.inf, 0.0, [(0, 44945570212853.0), (1, 27777890035288.0)]), (-math.inf, 0.0, [(0, 27777890035288.0), (1, 17167680177565.0)])])  # Blocker V3-3 Fibonacci F65..67
    add_cold(2, "optimal", [(0.0, math.inf, 1.0, 0)], [(0.5, math.inf, [(0, 1.0)]), (-math.inf, 2.0**60, [(0, 1.0)])])  # M2 loose basic slack 2^60
    add_cold(3, "infeasible", [(1.0, 1.0 - 1e-12, 1.0, 0)], [])  # M1 tiny var contradiction 1e-12
    add_cold(3, "infeasible", [(0.0, 5.0, 1.0, 0)], [(1.0, 1.0 - 1e-12, [(0, 1.0)])])  # M1 tiny row contradiction 1e-12
    # Honest solve companions; the EXACT audit witnesses are emitted and Fraction-checked
    # separately below. In particular the rank-2 interior witness is not a solvable vertex
    # certificate, and its full-rank alternatives can require unrepresentable binary64 duals.
    add_cold(2, "optimal", [(0.0, math.inf, 0.0, 0)] * 3, [(-math.inf, 0.0, [(0, 493921239040.0), (1, 296352743424.0)]), (-math.inf, 0.0, [(0, 21474836480.0), (1, 12884901889.0), (2, 0.5)]), (-math.inf, 0.0, [(0, 450971566080.0), (1, 270582939649.0), (2, 0.5)])])  # V4-1 rank-2 cold companion
    add_cold(2, "optimal", [(0.0, math.inf, -3.0, 0), (0.0, 1.0, 0.0, 0)], [(-math.inf, 3.0, [(0, 3.0), (1, -3.0 * 2.0**40)])])  # V4-2 bounded, exactly representable companion
    add_cold(3, "unbounded", [(0.0, math.inf, -(2.0**-27), 0), (0.0, math.inf, -(2.0**95) * (-(2.0**-27) / 3.0), 0)], [(-math.inf, 3.0, [(0, 3.0), (1, -(2.0**95))])])  # Blocker V4-2 2A unbounded
    add_cold(2, "optimal", [(0.0, math.inf, -(2.0**-27), 0), (0.0, math.inf, 0.0, 0), (0.0, math.inf, 0.0, 0), (0.0, math.inf, 2.0**-43, 0)], [(-math.inf, 0.0, [(0, 1.0)]), (-math.inf, 0.0, [(1, 493921239040.0), (2, 296352743424.0)]), (-math.inf, 0.0, [(1, 21474836480.0), (2, 12884901889.0), (3, 0.5)]), (-math.inf, 0.0, [(1, 450971566080.0), (2, 270582939649.0), (3, 0.5 + 2.0**-53)])])  # Blocker V4-3 4x4 block-diag
    for k in range(24):
        n = rng.randint(4, 10)
        x_star = [float(rng.randint(-3, 3)) / 2.0 for _ in range(n)]
        vars_ = []
        for j in range(n):
            t = (k + j) % 5
            if t == 0:
                vars_.append((-math.inf, math.inf, float(rng.randint(-4, 4)) / 2.0, 0))  # free
            elif t == 1:
                vars_.append((x_star[j], x_star[j], float(rng.randint(-4, 4)) / 2.0, 0))  # fixed
            elif t == 2:
                vars_.append((-math.inf, x_star[j] + 2.0, float(rng.randint(-4, 4)) / 2.0, 0))  # upper-only
            elif t == 3:
                vars_.append((x_star[j] - 2.0, x_star[j] + 2.0, float(rng.randint(-4, 4)) / 2.0, 0))  # shifted box
            else:
                vars_.append((x_star[j] - 1.5, math.inf, float(rng.randint(-4, 4)) / 2.0, 0))  # lower-only
        rows_ = []
        # Bound every free/unbounded variable cleanly so LP has finite optimum!
        for j in range(n):
            if not math.isfinite(vars_[j][0]):
                rows_.append((x_star[j] - 2.5, math.inf, [(j, 1.0)]))
            if not math.isfinite(vars_[j][1]):
                rows_.append((-math.inf, x_star[j] + 2.5, [(j, 1.0)]))
        for r in range(rng.randint(2, 5)):
            cols = sorted(rng.sample(range(n - 1 if n > 4 else n), rng.randint(2, min(4, n - 1 if n > 4 else n))))
            terms = [(j, float(rng.choice([-2, -1, 1, 2])) / 2.0) for j in cols]
            val = sum(a * x_star[j] for j, a in terms)
            if r % 2 == 0:
                rows_.append((val - 1.0, val + 1.0, terms))
            else:
                rows_.append((val, val, terms))
        if k % 3 == 0:
            rows_.append((-2.0, 3.0, []))  # zero row
            rows_.append((-math.inf, math.inf, [(0, 1.0)]))  # free row
        add_cold(2, "optimal", vars_, rows_, maximize=(k % 2 == 1), offset=2.5)

    # Family 3: 24 Cold Primal-Infeasible LPs
    add_cold(3, "infeasible", [(3.0, 1.0, 1.0, 0)], [])  # direct var contradiction
    add_cold(3, "infeasible", [(0.0, 5.0, 1.0, 0)], [(4.0, 2.0, [(0, 1.0)])])  # direct row contradiction
    add_cold(3, "infeasible", [], [(1.0, 2.0, [])])  # n=0, m=1 infeasible
    add_cold(3, "infeasible", [(0.0, 2.0, -1.0, 0)], [(1.5, 2.5, [])])  # zero-row infeasible
    for k in range(20):
        n = rng.randint(3, 10)
        vars_ = [(0.0, float(rng.randint(1, 3)), float(rng.randint(-4, 4)) / 2.0, 0) for _ in range(n)]
        rows_ = []
        if k % 3 == 0:
            # Sum exceeds box upper bounds
            ub_sum = sum(v[1] for v in vars_)
            rows_.append((ub_sum + 1.5, math.inf, [(j, 1.0) for j in range(n)]))
        elif k % 3 == 1:
            # Contradictory inequalities a^T x <= b1 and a^T x >= b2 with b2 > b1
            cols = sorted(rng.sample(range(n), min(4, n)))
            terms = [(j, float(rng.choice([1, 2, 3])) / 2.0) for j in cols]
            rows_.append((-math.inf, 1.0, terms))
            rows_.append((2.5, math.inf, terms))
        else:
            # Contradictory equalities x0 + x1 = 1, x1 + x2 = 1, x0 + x2 = 3 (with x >= 0)
            rows_.append((1.0, 1.0, [(0, 1.0), (1, 1.0)]))
            rows_.append((1.0, 1.0, [(1, 1.0), (2, 1.0)]))
            rows_.append((3.0, 3.0, [(0, 1.0), (2, 1.0)]))
        add_cold(3, "infeasible", vars_, rows_)

    # Family 4: 24 Cold Primal-Unbounded LPs
    add_cold(4, "unbounded", [(0.0, math.inf, -2.0, 0)], [])  # m=0 lower-only unbounded
    add_cold(4, "unbounded", [(-math.inf, 2.0, 3.0, 0)], [])  # m=0 upper-only unbounded
    for k in range(22):
        n = rng.randint(2, 8)
        vars_ = []
        for j in range(n):
            if j == 0 and k % 3 == 0:
                vars_.append((-math.inf, math.inf, -2.0, 0))
            elif j == 0 and k % 3 == 1:
                vars_.append((-math.inf, 3.0, 2.0, 0))  # unbounded below with positive cost!
            else:
                vars_.append((0.0, math.inf, -float(rng.randint(1, 5)) / 2.0 if j == 0 else float(rng.randint(0, 4)) / 2.0, 0))
        rows_ = []
        if k % 3 == 1:
            # x0 -> -inf stays feasible for x0 - x1 <= 2, x1 >= 0
            rows_.append((-math.inf, 2.0, [(0, 1.0), (1, -1.0)]))
        else:
            # x0 -> +inf stays feasible for -x0 + x1 <= 2, x0 + ... >= -1
            rows_.append((-math.inf, 2.0, [(0, -1.0), (1, 1.0)]))
            if n >= 3:
                rows_.append((-1.0, math.inf, [(0, 1.0), (2, 1.0)]))
        add_cold(4, "unbounded", vars_, rows_)

    # Family 5: 16 Cold Primal + Dual Infeasible LPs (MUST be .infeasible, NEVER .unbounded!)
    for k in range(16):
        n = rng.randint(2, 8)
        vars_ = [(0.0, math.inf, -2.0 if j == 0 else 0.0, 0) for j in range(n)]
        if k % 2 == 0:
            rows_ = [(-math.inf, -1.0, [(1, 1.0)])]  # x1 >= 0 and x1 <= -1 while x0 unbounded with c0 = -2!
        else:
            rows_ = [(-math.inf, 1.0, [(1, 1.0)]), (2.0, math.inf, [(1, 1.0)])]
            if n >= 3:
                rows_.append((-math.inf, 5.0, [(0, -1.0), (2, 1.0)]))
        add_cold(5, "infeasible", vars_, rows_)

    # Family 6: 20 Cold Large Sparse LPs (n = 100..512)
    sparse_sizes = [100, 112, 128, 144, 160, 180, 200, 224, 240, 256,
                    280, 300, 320, 352, 384, 400, 420, 448, 480, 512]
    for idx, n in enumerate(sparse_sizes):
        vars_, rows_ = make_sparse_lp(n, seed_shift=idx)
        add_cold(6, "optimal", vars_, rows_, maximize=(idx % 4 == 0), offset=float(idx % 5))

    # Family 7: 36 Warm-Start Multi-Step B&B Bound-Tightening Cases (from crossover AND dual_simplex!)
    for k in range(36):
        from_cx = (k % 2 == 0)
        n = 128 if k >= 30 else rng.randint(6, 20)
        vars_, rows_ = make_sparse_lp(n, seed_shift=k + 50)
        # Step 1: tighten 1..2 variables (down or up branch)
        j1 = (k * 3) % n
        j2 = (k * 3 + 5) % n
        if k % 6 == 5:
            # Infeasible branch (tightening lower > upper or violating equality x0 + x1 = 1 with x0 <= 0, x1 <= 0)
            s1_bounds = [(0, False, 0.0, True, 0.25), (1, False, 0.0, True, 0.25)]
            exp1 = "infeasible"
            has_s2, s2_bounds, exp2 = False, [], "optimal"
        else:
            s1_bounds = [(j1, False, 0.0, True, 0.5)] if k % 3 != 0 else [(j1, True, 0.75, False, 2.0)]
            if j2 != j1 and k % 4 == 0:
                s1_bounds.append((j2, False, 0.0, True, 0.75))
            exp1 = "optimal"
            # Step 2: chained B&B grandchild tightening!
            has_s2 = True
            j3 = (k * 3 + 2) % n
            if k % 5 == 4:
                s2_bounds = [(0, False, 0.0, True, 0.1), (1, False, 0.0, True, 0.1)]
                exp2 = "infeasible"
            else:
                s2_bounds = [(j3, False, 0.0, True, 0.5)]
                exp2 = "optimal"
        warm_cases.append({
            "id": cid, "family": 7, "from_crossover": from_cx,
            "maximize": (k % 7 == 0), "offset": float(k % 3),
            "vars": vars_, "rows": rows_,
            "step1_bounds": s1_bounds, "step1_cuts": [], "expect1": exp1,
            "has_step2": has_s2, "step2_bounds": s2_bounds, "step2_cuts": [], "expect2": exp2,
        })
        cid += 1

    # Family 8: 32 Warm-Start Multi-Cut Linear Cut Appending & Combined Bound+Cut Re-Optimization
    for k in range(32):
        from_cx = (k % 2 == 0)
        n = 256 if k >= 28 else (128 if k >= 22 else rng.randint(8, 24))
        vars_, rows_ = make_sparse_lp(n, seed_shift=k + 120)
        if k % 5 == 4:
            # Cut that proves subproblem infeasible (x0 + x1 >= 3 while x0 + x1 == 1!)
            s1_cuts = [(3.0, math.inf, [(0, 1.0), (1, 1.0)])]
            s1_bounds = []
            exp1 = "infeasible"
            has_s2, s2_bounds, s2_cuts, exp2 = False, [], [], "optimal"
        else:
            s1_cuts = [
                (-math.inf, 1.25, [(2, 1.0), (3, 1.0), (4, 1.0)]),
                (-math.inf, 1.5, [(5, 1.0), (6, 1.0), (7, 1.0)]),
            ]
            if k % 3 == 0:
                s1_cuts.append((0.5, 2.0, [(0, 1.0), (2, 1.0), (4, 1.0)]))  # ranged cut
            s1_bounds = [(2, False, 0.0, True, 0.75)] if k % 2 == 1 else []
            exp1 = "optimal"
            has_s2 = True
            if k % 6 == 3:
                s2_cuts = [(5.0, math.inf, [(2, 1.0), (3, 1.0)])]
                s2_bounds = []
                exp2 = "infeasible"
            else:
                s2_cuts = [(-math.inf, 1.0, [(3, 1.0), (4, 1.0), (5, 1.0)])]
                s2_bounds = [(4, False, 0.0, True, 0.5)]
                exp2 = "optimal"
        warm_cases.append({
            "id": cid, "family": 8, "from_crossover": from_cx,
            "maximize": False, "offset": 0.0,
            "vars": vars_, "rows": rows_,
            "step1_bounds": s1_bounds, "step1_cuts": s1_cuts, "expect1": exp1,
            "has_step2": has_s2, "step2_bounds": s2_bounds, "step2_cuts": s2_cuts, "expect2": exp2,
        })
        cid += 1

    # Family 9: 24 Opt-In MILP Cases (binary knapsacks, mixed binary+continuous, infeasible MILPs, sparse MILPs)
    for k in range(24):
        if k < 12:
            # Small binary MILPs (n=8..10) -> independently verified by Python brute-force enumeration!
            n = 8 + (k % 3)
            vars_ = [(0.0, 1.0, -float(rng.randint(2, 15)), 1) for _ in range(n)]
            rows_ = []
            for r in range(rng.randint(2, 4)):
                cols = sorted(rng.sample(range(n), rng.randint(3, min(6, n))))
                terms = [(j, float(rng.randint(1, 5))) for j in cols]
                rhs = float(int(sum(a for _, a in terms) * 0.55))
                rows_.append((-math.inf, max(1.0, rhs), terms))
            exp = "optimal"
            brute = True
        elif k < 16:
            # Infeasible binary MILPs
            n = 6
            vars_ = [(0.0, 1.0, -float(j + 1), 1) for j in range(n)]
            rows_ = [
                (4.0, math.inf, [(0, 1.0), (1, 1.0), (2, 1.0)]),  # impossible for 3 binaries!
            ] if k % 2 == 0 else [
                (-math.inf, 1.0, [(0, 1.0), (1, 1.0)]),
                (-math.inf, 1.0, [(1, 1.0), (2, 1.0)]),
                (-math.inf, 1.0, [(0, 1.0), (2, 1.0)]),
                (2.0, math.inf, [(0, 1.0), (1, 1.0), (2, 1.0)]),  # odd-hole 3-clique infeasible!
            ]
            exp = "infeasible"
            brute = True
        else:
            # Medium/sparse mixed binary + continuous dyadic MILPs (n=20..48)
            n = 20 + (k - 16) * 4
            n_bin = 10
            vars_ = [
                (0.0, 1.0 if j < n_bin else 2.0, -float(((j * 7 + k + 3) % 13) + 2) / 2.0, 1 if j < n_bin else 0)
                for j in range(n)
            ]
            rows_ = []
            for i in range(n // 2):
                b = 2 * i
                if b + 3 < n:
                    rows_.append((-math.inf, 3.5, [(b, 2.0), (b + 1, 1.0), (b + 2, 2.0), (b + 3, 1.0)]))
            rows_.append((-math.inf, float(n_bin) * 1.4, [(j, float((j % 3) + 2)) for j in range(n_bin)]))
            exp = "optimal"
            brute = False

        milp_cases.append({
            "id": cid, "family": 9, "expect": exp, "brute": brute,
            "use_exact_cuts": (k % 2 == 0), "maximize": False, "offset": 0.0,
            "vars": vars_, "rows": rows_,
        })
        cid += 1

    return cold_cases, warm_cases, milp_cases


def make_adversaries():
    """Exact audit witnesses, distinct from honest cold-solve benchmark companions.

    An interior singular-basis witness is not a solver input/expected optimal vertex.
    Construct it from a dimension-matched public solution, then independently prove
    its rank/true rational dual failure and require Solution.verify to reject it.
    """
    cases = []

    def add(name, matrix, costs, x=None, y=None, upper=None, tols=(1e-8, 1e-6), kind=0):
        m, n = len(matrix), len(costs)
        assert m <= n and all(len(row) == n for row in matrix)
        x = [0.0] * n if x is None else x
        y = [0.0] * m if y is None else y
        upper = [math.inf] * n if upper is None else upper
        vars_ = [(0.0, upper[j], float(costs[j]), 0) for j in range(n)]
        rows_ = []
        for row in matrix:
            rhs = float(sum((F(a) * F(v) for a, v in zip(row, x)), F(0)))
            rows_.append((-math.inf, rhs, [(j, float(a)) for j, a in enumerate(row) if a != 0]))
        cases.append(dict(id=1_000_000 + len(cases), name=name, kind=kind,
                          vars=vars_, rows=rows_, x=x, y=y, tols=list(tols)))

    # Prior rank-1 escapes: rank(B)=1 exactly, regardless of an LU's roundoff pivots.
    for scale in (784.0, 1568.0, 51380224.0):
        add(f"V3-1-rank1-{int(scale)}", [[scale, scale]] * 2, [-scale, -scale],
            x=[0.5, 0.5], y=[-0.5, -0.5], tols=(0.0, 1e-8, 1e-6))
    p, q, r, s = 100003.0, 100019.0, 100043.0, 100049.0
    matrix = [[p*r, p*s], [q*r, q*s]]
    add("V3-1-prime-rank1", matrix, [-sum(row[j] for row in matrix) for j in range(2)],
        x=[1.0, 1.0], y=[-1.0, -1.0], tols=(0.0, 1e-8, 1e-6))

    # Well-conditioned B=[[1,0],[1,1]] with absorbed small dual correction.
    for name, y0, eps, a02, c2, tol in (
        ("V3-2-2A", -2.0**35, 2.0**-27, 2.0**40, -2.0**75, 1e-8),
        ("V3-2-2B", -2.0**50, 2.0**-27, 2.0**34, -2.0**84, 1e-8),
        ("V3-2-2C", -1.0, 2.0**-54, 2.0**64, -2.0**64, 1e-16),
    ):
        add(name, [[1.0, 0.0, a02], [1.0, 1.0, 0.0]], [y0, -eps, c2],
            x=[1.0, 1.0, 0.0], y=[y0, -eps], tols=(tol, 1e-6))
    add("V3-3-Fibonacci", [[44945570212853.0, 27777890035288.0],
                            [27777890035288.0, 17167680177565.0]], [0.0, 2.0**-40])

    # Exact rank-2 matrix: 23*(row2-row1)-20*row0 == 0 over Q.
    rank2 = [[493921239040.0, 296352743424.0, 0.0],
             [21474836480.0, 12884901889.0, 0.5],
             [450971566080.0, 270582939649.0, 0.5]]
    add("V4-1-1A-rank2-interior", rank2, [-sum(row[j] for row in rank2) for j in range(3)],
        x=[10.0]*3, y=[-1.0]*3, tols=(0.0, 1e-8, 1e-6))
    for nonzero in (False, True):
        cost = [-2.0**-30 * sum(row[j] for row in rank2) if nonzero else 0.0 for j in range(3)]
        add(f"V4-1-1B-live-{int(nonzero)}", rank2, cost, kind=1)

    # Scalar B=[[3]]: after ANY finite number of binary64 refinements the residual
    # remains a nonzero dyadic; its amplification by a01 must be rigorously enclosed.
    for c_exp, a_exp, tol in ((-27, 95, 1e-8), (-54, 122, 1e-16), (-54, 200, 1e-16)):
        c0, a01 = -2.0**c_exp, -2.0**a_exp
        c1 = a01 * (c0 / 3.0)
        for bounded in (False, True):
            add(f"V4-2-2A-{a_exp}-{'bounded' if bounded else 'unbounded'}",
                [[3.0, a01]], [c0, c1], x=[1.0, 0.0],
                upper=[math.inf, 1.0 if bounded else math.inf], tols=(tol, 1e-6))

    # No huge coefficients or LU cancellation: a long integer bidiagonal amplifies
    # the scalar division remainder to a large true positive row dual.
    for size, c_exp, tol in ((34, -31, 1e-8), (44, -58, 1e-16)):
        matrix = [[0.0] * size for _ in range(size)]
        for i in range(size):
            matrix[i][i] = 3.0 if i == 0 else 1.0
            if i + 1 < size:
                matrix[i][i+1] = 8.0
        c0 = -2.0**c_exp
        add(f"V4-2-2B-{size}", matrix, [c0, 8.0*(c0/3.0)] + [0.0]*(size-2), tols=(tol, 1e-6))

    perturbed = [row[:] for row in rank2]
    perturbed[2][2] = 0.5 + 2.0**-53
    add("V4-3-block-masking", [[1.0, 0.0, 0.0, 0.0]] + [[0.0] + row for row in perturbed],
        [-2.0**-27, 0.0, 0.0, 2.0**-43])

    # A genuine full-rank extreme-scale warm basis must NOT be discarded as singular.
    add("M4-1-scale-overflow-live", [[1e160, 1e160, 0.0, 0.0, 0.0],
                                   [1e160, 1e160+1e150, 1e150, 0.0, 0.0],
                                   [0.0, 2e305, 1e305, 1e305, 1e305],
                                   [0.0, 1e305, 1e305, 3e305, 1e305],
                                   [0.0, 1e305, 0.0, 1e305, 4e305]], [0.0]*5, kind=2)
    return cases


def solve_fraction_transpose(matrix, costs):
    """Independent Gaussian elimination over Q, not an approximate Zig LU replay."""
    m = len(matrix)
    aug = [[F(matrix[j][i]) for j in range(m)] + [F(costs[i])] for i in range(m)]
    for k in range(m):
        p = next((i for i in range(k, m) if aug[i][k] != 0), None)
        if p is None:
            return None
        aug[k], aug[p] = aug[p], aug[k]
        pivot = aug[k][k]
        for j in range(k, m+1):
            aug[k][j] /= pivot
        for i in range(m):
            if i == k or aug[i][k] == 0:
                continue
            mult = aug[i][k]
            for j in range(k, m+1):
                aug[i][j] -= mult * aug[k][j]
    return [aug[i][-1] for i in range(m)]


def verify_adversary_record(rec, case):
    """Prove the attack is real, the ordinary LP witness passes numerically, and the
    strengthened public verifier rejects every requested tolerance (including 0).
    """
    errs = []
    n, m = len(case['vars']), len(case['rows'])
    rows = [{j: F(a) for j, a in terms} for _, _, terms in case['rows']]
    costs = [F(v[2]) for v in case['vars']]
    matrix = [[rows[i].get(j, F(0)) for j in range(m)] for i in range(m)]
    y_star = solve_fraction_transpose(matrix, costs[:m])
    rank = exact_full_rank_sparse(m, n, rows, list(range(m)))
    if rank != (y_star is not None):
        errs.append('independent rank and exact Gaussian-elimination checks disagree')
    if y_star is None:
        if not ('rank1' in case['name'] or 'rank2' in case['name']):
            errs.append('dual-sign attack unexpectedly singular')
    else:
        rc_star = [costs[j] - sum((rows[i].get(j, F(0))*y_star[i] for i in range(m)), F(0)) for j in range(n)]
        for tol in case['tols']:
            t = F(tol)
            if not (any(y > t for y in y_star) or any(rc < -t for rc in rc_star[m:])):
                errs.append(f'attack has no true rational dual/rc violation at tol={tol}')

    x = [hex_to_rat(h) for h in rec['x']]
    y = [hex_to_rat(h) for h in rec['y']]
    rc = [hex_to_rat(h) for h in rec['rc']]
    if x != [F(v) for v in case['x']] or y != [F(v) for v in case['y']]:
        errs.append('emitted witness differs from the independent fixture')
    if rec['basis'] != list(range(m)):
        errs.append('emitted bounded basis is not the intended forged structural basis')
    rc_expected = [costs[j] - sum((rows[i].get(j, F(0))*y[i] for i in range(m)), F(0)) for j in range(n)]
    obj = dot(costs, x)
    dual = sum((F(row[1])*y[i] for i, row in enumerate(case['rows'])), F(0))
    for t_float in case['tols']:
        t = F(t_float)
        if any(xv < -t for xv in x) or any(yv > t for yv in y):
            errs.append('ordinary numerical primal/dual witness is invalid')
        if any(sum((a*x[j] for j, a in row.items()), F(0)) > F(case['rows'][i][1]) + t for i, row in enumerate(rows)):
            errs.append('ordinary witness violates a source row')
        if any(v < -t for v in rc_expected) or any(abs(v-w) > t for v, w in zip(rc, rc_expected)):
            errs.append('ordinary numerical reduced-cost witness is invalid')
        if abs(obj-dual) > t*(1+abs(obj)+abs(dual)):
            errs.append('ordinary numerical primal/dual gap is invalid')
    if rec['lp_ok'] != [True]*len(case['tols']):
        errs.append('attack was rejected by the old LP verifier, not the new basis checks')
    if rec['rejected'] != [True]*len(case['tols']):
        errs.append('rigorous basis verifier accepted an adversarial witness')
    return errs

def zig_f64(v: float) -> str:
    if v == math.inf:
        return "INF"
    if v == -math.inf:
        return "-INF"
    return repr(float(v))


def emit_rows_zig(rows_):
    parts = []
    for lo, hi, terms in rows_:
        ts = ", ".join(f".{{ .j = {j}, .a = {zig_f64(a)} }}" for j, a in terms)
        parts.append(f".{{ .lo = {zig_f64(lo)}, .hi = {zig_f64(hi)}, .terms = &.{{ {ts} }} }}")
    return "&.{ " + ", ".join(parts) + " }"


def emit_vars_zig(vars_):
    vs = ", ".join(f".{{ .lo = {zig_f64(lo)}, .hi = {zig_f64(hi)}, .cost = {zig_f64(c)}, .kind = {kind} }}" for lo, hi, c, kind in vars_)
    return "&.{ " + vs + " }"


def emit_bounds_zig(bounds_):
    bs = ", ".join(
        f".{{ .j = {j}, .has_lo = {'true' if hlo else 'false'}, .lo = {zig_f64(lo)}, .has_hi = {'true' if hhi else 'false'}, .hi = {zig_f64(hi)} }}"
        for j, hlo, lo, hhi, hi in bounds_
    )
    return "&.{ " + bs + " }"


def write_zig_corpus(cold_cases, warm_cases, milp_cases, path: Path, adversaries) -> str:
    lines = [
        'const std = @import("std");',
        "const INF: f64 = std.math.inf(f64);",
        "pub const TermSpec = struct { j: usize, a: f64 };",
        "pub const VarSpec = struct { lo: f64, hi: f64, cost: f64, kind: u8 };",
        "pub const RowSpec = struct { lo: f64, hi: f64, terms: []const TermSpec };",
        "pub const BoundSpec = struct { j: usize, has_lo: bool, lo: f64, has_hi: bool, hi: f64 };",
        "pub const ColdCase = struct { id: usize, family: usize, maximize: bool, offset: f64, vars: []const VarSpec, rows: []const RowSpec };",
        "pub const WarmCase = struct { id: usize, family: usize, from_crossover: bool, maximize: bool, offset: f64, vars: []const VarSpec, rows: []const RowSpec, step1_bounds: []const BoundSpec, step1_cuts: []const RowSpec, has_step2: bool, step2_bounds: []const BoundSpec, step2_cuts: []const RowSpec };",
        "pub const MilpCase = struct { id: usize, family: usize, use_exact_cuts: bool, maximize: bool, offset: f64, vars: []const VarSpec, rows: []const RowSpec };",
        "pub const AdversarialCase = struct { id: usize, name: []const u8, kind: u8, vars: []const VarSpec, rows: []const RowSpec, x: []const f64, y: []const f64, tols: []const f64 };",
        "pub const cold_cases = [_]ColdCase{",
    ]
    for c in cold_cases:
        lines.append(
            f"    .{{ .id = {c['id']}, .family = {c['family']}, .maximize = {'true' if c['maximize'] else 'false'}, "
            f".offset = {zig_f64(c['offset'])}, .vars = {emit_vars_zig(c['vars'])}, .rows = {emit_rows_zig(c['rows'])} }},"
        )
    lines.append("};")
    lines.append("pub const warm_cases = [_]WarmCase{")
    for w in warm_cases:
        lines.append(
            f"    .{{ .id = {w['id']}, .family = {w['family']}, .from_crossover = {'true' if w['from_crossover'] else 'false'}, "
            f".maximize = {'true' if w['maximize'] else 'false'}, .offset = {zig_f64(w['offset'])}, "
            f".vars = {emit_vars_zig(w['vars'])}, .rows = {emit_rows_zig(w['rows'])}, "
            f".step1_bounds = {emit_bounds_zig(w['step1_bounds'])}, .step1_cuts = {emit_rows_zig(w['step1_cuts'])}, "
            f".has_step2 = {'true' if w['has_step2'] else 'false'}, "
            f".step2_bounds = {emit_bounds_zig(w['step2_bounds'])}, .step2_cuts = {emit_rows_zig(w['step2_cuts'])} }},"
        )
    lines.append("};")
    lines.append("pub const milp_cases = [_]MilpCase{")
    for m in milp_cases:
        lines.append(
            f"    .{{ .id = {m['id']}, .family = {m['family']}, .use_exact_cuts = {'true' if m['use_exact_cuts'] else 'false'}, "
            f".maximize = {'true' if m['maximize'] else 'false'}, .offset = {zig_f64(m['offset'])}, "
            f".vars = {emit_vars_zig(m['vars'])}, .rows = {emit_rows_zig(m['rows'])} }},"
        )
    lines.append("};")
    lines.append("pub const adversaries = [_]AdversarialCase{")
    for a in adversaries:
        x = ", ".join(zig_f64(v) for v in a['x'])
        y = ", ".join(zig_f64(v) for v in a['y'])
        tols = ", ".join(zig_f64(v) for v in a['tols'])
        lines.append(
            f"    .{{ .id = {a['id']}, .name = {json.dumps(a['name'])}, .kind = {a['kind']}, "
            f".vars = {emit_vars_zig(a['vars'])}, .rows = {emit_rows_zig(a['rows'])}, "
            f".x = &.{{ {x} }}, .y = &.{{ {y} }}, .tols = &.{{ {tols} }} }},"
        )
    lines.append("};")
    text = "\n".join(lines) + "\n"
    path.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def apply_bounds_and_cuts(vars_in, rows_in, bounds_, cuts_):
    vars_out = list(vars_in)
    for j, hlo, lo, hhi, hi in bounds_:
        olo, ohi, cost, kind = vars_out[j]
        nlo = max(olo, lo) if hlo else olo
        nhi = min(ohi, hi) if hhi else ohi
        vars_out[j] = (nlo, nhi, cost, kind)
    rows_out = list(rows_in) + list(cuts_)
    return vars_out, rows_out


def verify_lp_record(rec, vars_m, rows_m, maximize: bool, offset: float, expect: str, is_warm_step: bool, prev_obj: F | None):
    errs = []
    n_orig = len(vars_m)
    m_orig = len(rows_m)
    tol = F(1, 10**7) if n_orig >= 100 else F(1, 10**8)
    vtol = F(100) * tol

    if not rec["ds_ver"] or not rec["lp_ver"] or not rec["can_ver"]:
        errs.append(f"self-verify failed ds={rec['ds_ver']} lp={rec['lp_ver']} can={rec['can_ver']}")
    if rec["status"] != expect:
        errs.append(f"expected status={expect} got={rec['status']}")
        return errs, None

    can_n, can_m, a_rows, b_can, c_can, shift, first, second, sign = build_canonical_python(vars_m, rows_m)
    if rec["can_n"] != can_n or rec["can_m"] != can_m:
        errs.append(f"canonical dim mismatch {rec['can_n']}x{rec['can_m']} != {can_n}x{can_m}")
        return errs, None

    # Strict -0.0 rejection across all emitted binary64 bitstrings!
    for key in ("obj", "sobj"):
        if rec[key] == "8000000000000000":
            errs.append(f"non-canonical -0.0 in {key}")
    for key in ("x", "y", "rc", "px", "py", "farkas", "ray", "pray"):
        if key in rec and "8000000000000000" in rec[key]:
            errs.append(f"non-canonical -0.0 in {key}")

    x = [hex_to_rat(h) for h in rec["x"]]
    y_orig = [hex_to_rat(h) for h in rec["y"]]
    rc_orig = [hex_to_rat(h) for h in rec["rc"]]
    px = [hex_to_rat(h) for h in rec["px"]]
    py = [hex_to_rat(h) for h in rec["py"]]
    obj = hex_to_rat(rec["obj"])
    sobj = hex_to_rat(rec["sobj"])

    if len(x) != n_orig or len(px) != can_n or len(py) != can_m:
        errs.append("vector dimension mismatch")
        return errs, None

    # Check source_objective sign
    if (sobj != (-obj if maximize else obj)):
        errs.append(f"source_objective mismatch obj={obj} sobj={sobj} max={maximize}")

    # Check warm-start dual feasibility preservation on bound-tightening / cut-appending steps
    if is_warm_step:
        if rec["ws"] < 1 or rec["wdf"] < 1 or rec["p1"] != 0:
            errs.append(f"warm dual feasibility broken ws={rec['ws']} wdf={rec['wdf']} p1={rec['p1']}")

    if rec["status"] == "optimal":
        # 1. Exact primal feasibility in original coordinates
        for j, (lo, hi, _, _) in enumerate(vars_m):
            if math.isfinite(lo) and x[j] < rat(lo) - vtol:
                errs.append(f"x[{j}]={float(x[j])} < lo={lo}")
            if math.isfinite(hi) and x[j] > rat(hi) + vtol:
                errs.append(f"x[{j}]={float(x[j])} > hi={hi}")
        for i, (lo, hi, terms) in enumerate(rows_m):
            ax = sum((rat(a) * x[j] for j, a in terms), F(0))
            if math.isfinite(lo) and ax < rat(lo) - vtol:
                errs.append(f"row {i} ax={float(ax)} < lo={lo}")
            if math.isfinite(hi) and ax > rat(hi) + vtol:
                errs.append(f"row {i} ax={float(ax)} > hi={hi}")

        # 2. Exact canonical primal/dual & strong duality matching certificate.zig
        for v in px:
            if v < -vtol:
                errs.append("px < -vtol")
        for v in py:
            if v > vtol:
                errs.append("py > vtol")
        aty = [F(0)] * can_n
        for i, rdict in enumerate(a_rows):
            ax = sum((coef * px[j] for j, coef in rdict.items()), F(0))
            if ax - b_can[i] > vtol:
                errs.append(f"can row {i} primal viol {float(ax - b_can[i])}")
            yv = py[i]
            if yv != 0:
                for j, coef in rdict.items():
                    aty[j] += coef * yv
        for j in range(can_n):
            if aty[j] - c_can[j] > vtol:
                errs.append(f"can dual viol col {j}: {float(aty[j] - c_can[j])}")
        pobj = dot(c_can, px)
        dobj = dot(b_can, py)
        scale = max(F(1), abs(pobj), abs(dobj))
        if abs(pobj - dobj) > vtol * (F(1) + abs(pobj) + abs(dobj)):
            errs.append(f"duality gap too large: {float(abs(pobj - dobj))} scale={float(scale)}")

        # 3. Exact canonical BasisCertificate check + 100% exact Fraction full-rank proof!
        basis = rec["basis"]
        if rec["rem_sb"] != 0:
            errs.append(f"remaining superbasics={rec['rem_sb']}")
        if len(basis) != can_m or len(set(basis)) != can_m:
            errs.append("invalid canonical basis len/dups")
        else:
            bset = set(basis)
            for j in range(can_n):
                if j not in bset and px[j] != 0:
                    errs.append(f"nonbasic px[{j}] != 0")
            for i in range(can_m):
                ax = sum((coef * px[j] for j, coef in a_rows[i].items()), F(0))
                if (can_n + i) not in bset and abs(ax - b_can[i]) > vtol:
                    errs.append(f"nonbasic slack {i} residual {float(abs(ax - b_can[i]))}")
            # Exact Fraction complementary slackness on canonical BasisCertificate!
            for j in range(can_n):
                if j in bset and abs(c_can[j] - aty[j]) > vtol:
                    errs.append(f"canonical basic col {j} rc={float(c_can[j] - aty[j])} violates CS")
            for i in range(can_m):
                if (can_n + i) in bset and abs(py[i]) > vtol:
                    errs.append(f"canonical basic slack {i} py={float(py[i])} violates CS")
            if not exact_full_rank_sparse(can_m, can_n, a_rows, basis):
                errs.append("canonical basis NOT full rank in exact Fraction arithmetic!")

        # 4. Exact BoundedBasis check + complementary slackness + dual signs + 100% exact Fraction full-rank proof!
        bb_basis = rec["bb_basis"]
        bb_status = rec["bb_status"]
        if len(bb_basis) != m_orig or len(bb_status) != n_orig + m_orig:
            errs.append("invalid bounded basis dims")
        else:
            for j, (lo, hi, _, _) in enumerate(vars_m):
                st = bb_status[j]
                is_fix = math.isfinite(lo) and math.isfinite(hi) and lo == hi
                if st == "basic" and abs(rc_orig[j]) > vtol:
                    errs.append(f"bb basic var {j} rc={float(rc_orig[j])} violates CS")
                elif st == "at_lower" and (is_fix or rc_orig[j] < -vtol):
                    errs.append(f"bb at_lower var {j} invalid rc={float(rc_orig[j])} fix={is_fix}")
                elif st == "at_upper" and (is_fix or rc_orig[j] > vtol):
                    errs.append(f"bb at_upper var {j} invalid rc={float(rc_orig[j])} fix={is_fix}")
                elif st == "fixed" and not is_fix:
                    errs.append(f"bb fixed var {j} not fixed")
                elif st == "free_zero" and abs(rc_orig[j]) > vtol:
                    errs.append(f"bb free_zero var {j} rc={float(rc_orig[j])}")
            for i, (lo, hi, _) in enumerate(rows_m):
                st = bb_status[n_orig + i]
                is_fix = math.isfinite(lo) and math.isfinite(hi) and lo == hi
                if st == "basic" and abs(y_orig[i]) > vtol:
                    errs.append(f"bb basic row {i} y={float(y_orig[i])} violates CS")
                elif st == "at_lower" and (is_fix or y_orig[i] < -vtol):
                    errs.append(f"bb at_lower row {i} invalid y={float(y_orig[i])} fix={is_fix}")
                elif st == "at_upper" and (is_fix or y_orig[i] > vtol):
                    errs.append(f"bb at_upper row {i} invalid y={float(y_orig[i])} fix={is_fix}")
                elif st == "fixed" and not is_fix:
                    errs.append(f"bb fixed row {i} not fixed")
                elif st == "free_zero" and abs(y_orig[i]) > vtol:
                    errs.append(f"bb free_zero row {i} y={float(y_orig[i])}")
            orig_a_rows = []
            for _, _, terms in rows_m:
                d = {}
                for j, a in terms:
                    d[j] = d.get(j, F(0)) + rat(a)
                orig_a_rows.append({j: v for j, v in d.items() if v != 0})
            if not exact_full_rank_sparse(m_orig, n_orig, orig_a_rows, bb_basis):
                errs.append("bounded basis NOT full rank in exact Fraction arithmetic!")

        # 5. Monotonic objective tightening under warm bound tightening / added valid cuts!
        if is_warm_step and prev_obj is not None:
            if obj < prev_obj - vtol:
                errs.append(f"non-monotonic warm tightening: child={float(obj)} < parent={float(prev_obj)}")

        return errs, obj

    elif rec["status"] == "infeasible":
        # ZERO-TOLERANCE exact Fraction Farkas verification!
        fk = [hex_to_rat(h) for h in rec["farkas"]]
        if len(fk) != can_m:
            errs.append("farkas len mismatch")
            return errs, None
        for i, v in enumerate(fk):
            if v < 0:
                errs.append(f"farkas[{i}] < 0")
        aty = [F(0)] * can_n
        for i, rdict in enumerate(a_rows):
            if fk[i] != 0:
                for j, coef in rdict.items():
                    aty[j] += coef * fk[i]
        for j, v in enumerate(aty):
            if v < 0:
                errs.append(f"exact (A^T farkas)[{j}] = {float(v)} < 0")
        bty = dot(b_can, fk)
        if not (bty < -tol):
            errs.append(f"b^T farkas = {float(bty)} not < -tol")
        return errs, None

    elif rec["status"] == "unbounded":
        # ZERO-TOLERANCE exact Fraction primal base point + recession ray!
        pray = [hex_to_rat(h) for h in rec["pray"]]
        if len(pray) != can_n:
            errs.append("pray len mismatch")
            return errs, None
        for j, v in enumerate(px):
            if v < 0:
                errs.append(f"unb base px[{j}] < 0")
        for j, v in enumerate(pray):
            if v < 0:
                errs.append(f"unb ray[{j}] < 0")
        for i, rdict in enumerate(a_rows):
            ax = sum((coef * px[j] for j, coef in rdict.items()), F(0))
            if ax > b_can[i]:
                errs.append(f"unb base row {i} violates tol=0")
            ar = sum((coef * pray[j] for j, coef in rdict.items()), F(0))
            if ar > 0:
                errs.append(f"unb ray row {i} > 0")
        ctr = dot(c_can, pray)
        if not (ctr < -tol):
            errs.append(f"c^T ray = {float(ctr)} not < -tol")
        return errs, None

    return errs, None


def brute_force_binary_milp(vars_m, rows_m, offset: float):
    n = len(vars_m)
    best = None
    for mask in range(1 << n):
        xv = [F(1) if (mask >> j) & 1 else F(0) for j in range(n)]
        ok = True
        for lo, hi, terms in rows_m:
            ax = sum((rat(a) * xv[j] for j, a in terms), F(0))
            if math.isfinite(lo) and ax < rat(lo):
                ok = False
                break
            if math.isfinite(hi) and ax > rat(hi):
                ok = False
                break
        if ok:
            val = rat(offset) + sum((rat(vars_m[j][2]) * xv[j] for j in range(n)), F(0))
            if best is None or val < best:
                best = val
    return best


def verify_milp_record(rec, mc):
    errs = []
    if not rec["parity"]:
        errs.append("threads=1 vs threads=2 parity FAILED!")
    if rec["opt_status"] != mc["expect"] or rec["base_status"] != mc["expect"]:
        errs.append(f"status mismatch expect={mc['expect']} base={rec['base_status']} opt={rec['opt_status']}")
        return errs
    if rec["cx_cert"] < 1:
        errs.append("barrier+crossover root not certified!")

    if mc["expect"] == "optimal":
        x = [hex_to_rat(h) for h in rec["x"]]
        opt_obj = hex_to_rat(rec["opt_obj"])
        base_obj = hex_to_rat(rec["base_obj"])
        bb = hex_to_rat(rec["best_bound"])
        if abs(opt_obj - base_obj) > F(1, 10**6):
            errs.append(f"opt_obj={float(opt_obj)} != base_obj={float(base_obj)}")
        # ZERO-TOLERANCE exact Fraction feasibility + integrality!
        for j, (lo, hi, _, kind) in enumerate(mc["vars"]):
            if kind != 0 and x[j].denominator != 1:
                errs.append(f"x[{j}]={x[j]} not integral!")
            if kind == 1 and x[j] not in (F(0), F(1)):
                errs.append(f"binary x[{j}]={x[j]} not in {{0,1}}!")
            if math.isfinite(lo) and x[j] < rat(lo):
                errs.append(f"x[{j}] < lo at tol=0!")
            if math.isfinite(hi) and x[j] > rat(hi):
                errs.append(f"x[{j}] > hi at tol=0!")
        for i, (lo, hi, terms) in enumerate(mc["rows"]):
            ax = sum((rat(a) * x[j] for j, a in terms), F(0))
            if math.isfinite(lo) and ax < rat(lo):
                errs.append(f"milp row {i} < lo at tol=0!")
            if math.isfinite(hi) and ax > rat(hi):
                errs.append(f"milp row {i} > hi at tol=0!")
        exact_obj = rat(mc["offset"]) + sum((rat(mc["vars"][j][2]) * x[j] for j in range(len(mc["vars"]))), F(0))
        if opt_obj < exact_obj:
            errs.append(f"reported obj {float(opt_obj)} < exact {float(exact_obj)}")
        if bb > opt_obj + F(1, 10**6):
            errs.append(f"best_bound {float(bb)} > opt_obj {float(opt_obj)}")
        if mc["brute"]:
            bf = brute_force_binary_milp(mc["vars"], mc["rows"], mc["offset"])
            if bf is None or abs(exact_obj - bf) > F(1, 10**9):
                errs.append(f"brute-force mismatch exact={exact_obj} bf={bf}")
    elif mc["expect"] == "infeasible" and mc["brute"]:
        bf = brute_force_binary_milp(mc["vars"], mc["rows"], mc["offset"])
        if bf is not None:
            errs.append(f"infeasible claimed but brute-force found feasible obj={bf}")
    return errs


def run_mode(zig: str, mode: str, corpus_zig: Path, work_dir: Path):
    exe = work_dir / f"v023_oracle_{mode}"
    cache = work_dir / f"cache_{mode}"
    gcache = work_dir / "gcache"
    cmd = [
        zig, "build-exe",
        f"-O{mode}",
        "--cache-dir", str(cache),
        "--global-cache-dir", str(gcache),
        f"-femit-bin={exe}",
        "--dep", "extremum",
        "--dep", "oracle_cases_v023",
        f"-Mroot={ROOT / 'bench' / 'v023_oracle.zig'}",
        f"-Mextremum={ROOT / 'src' / 'root.zig'}",
        f"-Moracle_cases_v023={corpus_zig}",
    ]
    subprocess.run(cmd, check=True, cwd=ROOT)
    proc = subprocess.run([str(exe)], check=True, capture_output=True, text=True, cwd=ROOT)
    return proc.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zig", default=ZIG_DEFAULT)
    ap.add_argument("--work-dir", default="/tmp/extremum-v023-oracle")
    ap.add_argument("--modes", nargs="+", default=["Debug", "ReleaseSafe", "ReleaseFast"])
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    cold_cases, warm_cases, milp_cases = make_corpus()
    adversaries = make_adversaries()
    corpus_zig = work_dir / "oracle_cases_v023.zig"
    corpus_sha = write_zig_corpus(cold_cases, warm_cases, milp_cases, corpus_zig, adversaries)

    cold_by_id = {c["id"]: c for c in cold_cases}
    warm_by_id = {w["id"]: w for w in warm_cases}
    milp_by_id = {m["id"]: m for m in milp_cases}
    adversary_by_id = {a["id"]: a for a in adversaries}
    ordinary_cases = len(cold_cases) + len(warm_cases) + len(milp_cases)
    total_cases = ordinary_cases + len(adversaries)

    digests = {}
    for mode in args.modes:
        raw = run_mode(args.zig, mode, corpus_zig, work_dir)
        (work_dir / f"records_{mode}.jsonl").write_text(raw)
        rec_sha = hashlib.sha256(raw.encode()).hexdigest()
        digests[mode] = rec_sha

        violations = []
        fam_counts = Counter()
        cold_fallbacks = 0
        forgeries_passed = 0
        forgeries_total = 0
        lp_steps_verified = 0
        warm_steps_verified = 0
        milps_verified = 0
        adversaries_seen = set()
        la_warm_verified = 0
        root_objs = {}
        step1_objs = {}
        step1_models = {}

        for line in raw.splitlines():
            rec = json.loads(line)
            tag = rec["tag"]
            if tag == "E":
                violations.append((rec["id"], rec["family"], [f"solver error: {rec['error']}"]))
                continue
            if tag == "R":
                root_objs[rec["id"]] = hex_to_rat(rec["root_obj"])
                continue
            if tag == "A":
                rid = rec['id']
                a = adversary_by_id[rid]
                errs = verify_adversary_record(rec, a)
                if rid in adversaries_seen:
                    errs.append('duplicate adversarial record')
                adversaries_seen.add(rid)
                for reject in rec['rejected']:
                    forgeries_total += 1
                    forgeries_passed += int(reject)
                if errs:
                    violations.append((rid, 10, [a['name']] + errs))
                continue
            if tag == "L":
                rid = rec["id"]
                step = rec["step"]
                if rid in adversary_by_id:
                    a = adversary_by_id[rid]
                    errs, _ = verify_lp_record(rec, a['vars'], a['rows'], False, 0.0, 'optimal', False, None)
                    if a['kind'] == 0 or rec['ws'] < 1 or rec['cold']:
                        errs.append('invalid live basis recovery / unexpected cold fallback')
                    if (a['kind'] == 1 and rec['wbf'] < 1) or (a['kind'] == 2 and rec['wbf'] != 0):
                        errs.append('singular/non-singular warm basis admission is wrong')
                    if rid in adversaries_seen:
                        errs.append('duplicate live adversarial record')
                    adversaries_seen.add(rid)
                    la_warm_verified += 1
                    if errs:
                        violations.append((rid, 10, [a['name']] + errs))
                    continue
                if "forgeries" in rec:
                    for f in rec["forgeries"]:
                        forgeries_total += 1
                        if f:
                            forgeries_passed += 1
                        else:
                            violations.append((rid, rec["family"], [f"forgery ACCEPTED on step={step}!"]))
                if rec["cold"]:
                    cold_fallbacks += 1
                if step == 0:
                    c = cold_by_id[rid]
                    errs, _ = verify_lp_record(rec, c["vars"], c["rows"], c["maximize"], c["offset"], c["expect"], False, None)
                    lp_steps_verified += 1
                    fam_counts[c["family"]] += 1
                elif step == 1:
                    w = warm_by_id[rid]
                    v1, r1 = apply_bounds_and_cuts(w["vars"], w["rows"], w["step1_bounds"], w["step1_cuts"])
                    step1_models[rid] = (v1, r1)
                    errs, obj1 = verify_lp_record(rec, v1, r1, w["maximize"], w["offset"], w["expect1"], True, root_objs.get(rid))
                    step1_objs[rid] = obj1
                    warm_steps_verified += 1
                    fam_counts[w["family"]] += 1
                else:
                    w = warm_by_id[rid]
                    v1, r1 = step1_models[rid]
                    v2, r2 = apply_bounds_and_cuts(v1, r1, w["step2_bounds"], w["step2_cuts"])
                    errs, _ = verify_lp_record(rec, v2, r2, w["maximize"], w["offset"], w["expect2"], True, step1_objs.get(rid))
                    warm_steps_verified += 1
                if errs:
                    violations.append((rid, rec["family"], errs))
            elif tag == "M":
                mc = milp_by_id[rec["id"]]
                errs = verify_milp_record(rec, mc)
                milps_verified += 1
                fam_counts[mc["family"]] += 1
                if errs:
                    violations.append((rec["id"], rec["family"], errs))

        print(
            f"[{mode:<11}] cases={total_cases} (cold_lp={lp_steps_verified}, warm_steps={warm_steps_verified}, milp={milps_verified}, la={len(adversaries_seen)}, la_warm={la_warm_verified}) "
            f"forgeries={forgeries_passed}/{forgeries_total} cold_fb={cold_fallbacks} violations={len(violations)} sha256={rec_sha}"
        )
        if adversaries_seen != set(adversary_by_id):
            violations.append((-1, 10, ["missing linear-algebra audit records"]))
        if violations:
            for vid, vfam, verrs in violations[:15]:
                print(f"  VIOLATION id={vid} family={vfam}: {verrs}")
            raise SystemExit(1)
        if ordinary_cases < 240 or forgeries_passed < 400 or forgeries_passed != forgeries_total or cold_fallbacks != 0:
            raise SystemExit(f"Gate failed: cases={total_cases}, forgeries={forgeries_passed}/{forgeries_total}")

    unique_digests = set(digests.values())
    if len(unique_digests) != 1:
        print("CROSS-MODE BIT-EXACT DIGEST MISMATCH:", digests)
        raise SystemExit(1)
    print(f"ORACLE v0.2.3 ALL MODES BIT-EXACT PASS! corpus_sha256={corpus_sha} record_sha256={next(iter(unique_digests))}")


if __name__ == "__main__":
    main()

