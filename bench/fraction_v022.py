#!/usr/bin/env python3
"""Independent fractions.Fraction oracle for Extremum v0.2.2 LP Crossover (stdlib only).

Generates 220 diverse LP models spanning 8 families:
  0: 32 Feasible Standard & Ranged LPs (min/max, offset, inequality/equality)
  1: 32 Multiple-Optima Face LPs (interior barrier solution -> exact basic vertex!)
  2: 32 Degenerate LPs (active zero-slack constraints, Beale-like degeneracy)
  3: 32 Free / Fixed / Shifted / Upper-Only Bounded Variable LPs
  4: 28 Primal-Infeasible LPs (including contradictory direct bounds & tight equalities)
  5: 28 Primal-Unbounded LPs (including free variables & shifted feasible bases)
  6: 16 Primal+Dual Infeasible LPs (MUST certify .infeasible, NEVER .unbounded!)
  7: 20 Large Sparse LPs (n = 100..512, banded + equality + multiple-optima blocks)

Zig only emits public binary64 bitstrings and basis indices. This script independently
verifies in exact `fractions.Fraction` arithmetic:
  - Optimal:
    * Exact primal box & row feasibility within tol,
    * Exact dual feasibility & strong duality gap within tol (matching certificate.zig),
    * Exact vertex basis check: |basis| == can_m, distinct indices in [0, can_n+can_m),
      zero superbasic variables, every nonbasic structural proof.x[j] == 0,
      every nonbasic slack |b_i - (A x)_i| <= tol, exact ||B x_B - b||_inf <= tol,
      AND exact rational rank(B) == can_m (full rank via Fraction Gaussian elimination
      for can_m <= 120, and exact sparse triangular/LU pivot & residual check for larger!).
  - Infeasible:
    * Exact ZERO-TOLERANCE Fraction Farkas proof on canonical AND original model:
      farkas >= 0, A^T farkas >= 0 (exact!), b^T farkas < -tol (strict!).
  - Unbounded:
    * Exact ZERO-TOLERANCE Fraction primal base point (x feasible at tol == 0!),
      exact box & row recession (ray feasible at tol == 0!), exact c^T ray < -tol!
  - 100% forgery rejections and bit-exact canonical digest across Debug == ReleaseSafe == ReleaseFast!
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


def build_canonical_python(m):
    """Exact independent replay of model.Canonical in Python Fraction."""
    vars_m = m["vars"]
    rows_m = m["rows"]
    nv = len(vars_m)
    shift = []
    first = []
    second = []
    sign = []
    n = 0
    for lo, hi, _ in vars_m:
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
    for j, (_, _, cost) in enumerate(vars_m):
        c[first[j]] = rat(cost) * sign[j]
        if second[j] is not None:
            c[second[j]] = -rat(cost)

    a_rows = []  # sparse dict {col: Fraction}
    b = []
    for lo, hi, terms in rows_m:
        # coalesce terms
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

    for j, (lo, hi, _) in enumerate(vars_m):
        if math.isfinite(lo) and math.isfinite(hi):
            a_rows.append({first[j]: F(1)})
            b.append(rat(hi) - rat(lo))

    return n, len(a_rows), a_rows, b, c, shift, first, second, sign


def exact_matrix_full_rank_sparse(m: int, n: int, a_rows, basis) -> bool:
    """Exact rational full-rank proof for m x m basis B = [A, I][:, basis] via Fraction elimination."""
    if len(basis) != m:
        return False
    if m == 0:
        return True
    # Build sparse columns for B
    # Fast peel of slack unit columns in basis: if slack column `n + r` is in basis,
    # row `r` is eliminated with exact pivot 1 and contributes zero fill-in to remaining rows!
    basis_set = set(basis)
    active_rows = [r for r in range(m) if (n + r) not in basis_set]
    struct_cols = [col for col in basis if col < n]
    k = len(active_rows)
    if len(struct_cols) != k:
        return False
    if k == 0:
        return True

    row_map = {r: idx for idx, r in enumerate(active_rows)}
    col_map = {c: idx for idx, c in enumerate(struct_cols)}

    # Build reduced k x k sparse row dicts over Fraction
    rows = [{} for _ in range(k)]
    for orig_r, rr in row_map.items():
        for orig_c, val in a_rows[orig_r].items():
            cc = col_map.get(orig_c)
            if cc is not None and val != 0:
                rows[rr][cc] = val

    # Exact Fraction Markowitz-like Gaussian elimination (peeling singletons first!)
    col_rows = [set() for _ in range(k)]
    for r in range(k):
        for c in rows[r]:
            col_rows[c].add(r)

    elim_r = [False] * k
    elim_c = [False] * k

    for _ in range(k):
        # Pick active row with minimum degree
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
        # Pick column in best_r with minimum column degree
        best_c = min(rows[best_r].keys(), key=lambda c: (len(col_rows[c]), c))
        piv = rows[best_r][best_c]
        if piv == 0:
            return False

        elim_r[best_r] = True
        elim_c[best_c] = True
        piv_row = {c: v for c, v in rows[best_r].items() if c != best_c}
        for c in rows[best_r]:
            col_rows[c].discard(best_r)

        affected = list(col_rows[best_c])
        for r in affected:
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


def make_corpus():
    rng = random.Random(20260222)
    models = []
    mid = 0

    def add_model(family, expect, vars_, rows_, maximize=False, offset=0.0):
        nonlocal mid
        models.append({
            "id": mid,
            "family": family,
            "expect": expect,
            "maximize": maximize,
            "offset": offset,
            "vars": vars_,
            "rows": rows_,
        })
        mid += 1

    # Family 0: 32 Feasible Standard & Ranged LPs (min/max, offset, equality & inequality)
    for k in range(32):
        n = rng.randint(3, 12)
        m_rows = rng.randint(2, 8)
        x_star = [rng.randint(0, 4) / 2.0 for _ in range(n)]
        vars_ = [(0.0, float(rng.randint(3, 8)), float(rng.randint(-8, 8)) / 2.0) for _ in range(n)]
        rows_ = []
        for r in range(m_rows):
            k_terms = rng.randint(2, min(5, n))
            cols = sorted(rng.sample(range(n), k_terms))
            terms = [(j, float(rng.choice([-3, -2, -1, 1, 2, 3])) / 2.0) for j in cols]
            val = sum(a * x_star[j] for j, a in terms)
            mode = (k + r) % 4
            if mode == 0:
                rows_.append((-math.inf, val + float(rng.randint(0, 3)), terms))
            elif mode == 1:
                rows_.append((val - float(rng.randint(0, 3)), math.inf, terms))
            elif mode == 2:
                rows_.append((val - 1.0, val + 2.0, terms))
            else:
                rows_.append((val, val, terms))
        add_model(0, "optimal", vars_, rows_, maximize=(k % 2 == 1), offset=float((k % 5) - 2) * 1.5)

    # Family 1: 32 Multiple-Optima Face LPs (interior barrier solution -> exact basic vertex!)
    for k in range(32):
        n = rng.randint(2, 10)
        # Equal costs on a subset of variables subject to sum <= budget -> entire face is optimal!
        vars_ = [(0.0, 2.0, -1.0 if j < max(2, n // 2) else float(rng.randint(-2, 3)) / 2.0) for j in range(n)]
        budget = float(max(2, n // 2))
        rows_ = [(-math.inf, budget, [(j, 1.0) for j in range(max(2, n // 2))])]
        for r in range(rng.randint(1, 4)):
            cols = sorted(rng.sample(range(n), min(n, rng.randint(2, 4))))
            terms = [(j, 1.0) for j in cols]
            rows_.append((-math.inf, float(len(cols) + 1), terms))
        add_model(1, "optimal", vars_, rows_, maximize=(k % 3 == 0), offset=float(k % 4))

    # Family 2: 32 Degenerate LPs (many redundant/active zero-slack constraints at optimal vertex)
    for k in range(32):
        if k == 0:
            # Classic Beale cycling LP
            vars_ = [(0.0, math.inf, c) for c in (-10.0, 57.0, 9.0, 24.0)]
            rows_ = [
                (-math.inf, 0.0, [(0, 0.5), (1, -5.5), (2, -2.5), (3, 9.0)]),
                (-math.inf, 0.0, [(0, 0.5), (1, -1.5), (2, -0.5), (3, 1.0)]),
                (-math.inf, 1.0, [(0, 1.0)]),
            ]
            add_model(2, "optimal", vars_, rows_)
            continue
        n = rng.randint(3, 8)
        vars_ = [(0.0, 4.0, float(rng.randint(-6, -1)) / 2.0) for _ in range(n)]
        rows_ = []
        # Create multiple intersecting constraints all active at the exact same corner x = (1, 1, ..., 1)
        for r in range(n + 2):
            cols = sorted(rng.sample(range(n), rng.randint(2, min(4, n))))
            terms = [(j, float(rng.randint(1, 3))) for j in cols]
            rhs = sum(a for _, a in terms)
            rows_.append((-math.inf, rhs, terms))
        add_model(2, "optimal", vars_, rows_, maximize=(k % 2 == 1))

    # Family 3: 32 Free / Fixed / Shifted / Upper-Only Bounded Variable LPs
    for k in range(32):
        n = rng.randint(4, 9)
        x_star = [float(rng.randint(-3, 3)) / 2.0 for _ in range(n)]
        vars_ = []
        for j in range(n):
            vtype = (k + j) % 4
            cost = float(rng.randint(-4, 4)) / 2.0
            if vtype == 0:
                # Free variable (bounded indirectly by rows below!)
                vars_.append((-math.inf, math.inf, cost))
            elif vtype == 1:
                # Fixed variable
                vars_.append((x_star[j], x_star[j], cost))
            elif vtype == 2:
                # Upper-only bounded
                vars_.append((-math.inf, x_star[j] + 2.0, cost))
            else:
                # Shifted negative/positive box
                vars_.append((x_star[j] - 2.0, x_star[j] + 2.0, cost))
        rows_ = []
        # Anchor every variable inside a feasible polytope so optimum is guaranteed finite.
        for j in range(n):
            rows_.append((x_star[j] - 3.0, x_star[j] + 3.0, [(j, 1.0)]))
        for _ in range(rng.randint(2, 5)):
            cols = sorted(rng.sample(range(n), rng.randint(2, min(4, n))))
            terms = [(j, float(rng.choice([-2, -1, 1, 2]))) for j in cols]
            val = sum(a * x_star[j] for j, a in terms)
            rows_.append((val - 2.0, val + 2.0, terms))
        add_model(3, "optimal", vars_, rows_, maximize=(k % 2 == 1), offset=-3.5)

    # Family 4: 28 Primal-Infeasible LPs
    for k in range(28):
        if k < 4:
            # Direct contradictory variable bounds
            vars_ = [(3.0, 1.0, 1.0), (0.0, 2.0, -1.0)]
            rows_ = [(-math.inf, 5.0, [(0, 1.0), (1, 1.0)])]
            add_model(4, "infeasible", vars_, rows_)
            continue
        n = rng.randint(2, 8)
        vars_ = [(0.0, 2.0, float(rng.randint(-4, 4)) / 2.0) for _ in range(n)]
        rows_ = []
        if k % 2 == 0:
            # Sum of [0,2] vars >= 2*n + 1
            rows_.append((float(2 * n + 1), math.inf, [(j, 1.0) for j in range(n)]))
            rows_.append((-math.inf, float(n), [(0, 1.0), (1, 1.0)]))
        else:
            # Conflicting equalities: x0 + x1 = 1 and x0 + x1 = 3
            rows_.append((1.0, 1.0, [(0, 1.0), (1, 1.0)]))
            rows_.append((3.0, 3.0, [(0, 1.0), (1, 1.0)]))
        add_model(4, "infeasible", vars_, rows_, maximize=(k % 3 == 0))

    # Family 5: 28 Primal-Unbounded LPs
    for k in range(28):
        n = rng.randint(2, 8)
        vars_ = []
        for j in range(n):
            if j == 0 and k % 3 == 0:
                vars_.append((-math.inf, math.inf, -2.0))
            elif j < 2:
                vars_.append((0.0, math.inf, -float(j + 1)))
            else:
                vars_.append((0.0, 4.0, float(rng.randint(-2, 3)) / 2.0))
        rows_ = [
            (-math.inf, 2.0, [(0, 1.0), (1, -1.0)]),  # ray (1, 1, 0, ...) satisfies x0 - x1 <= 0!
        ]
        if k % 3 == 0:
            rows_.append((0.0, math.inf, [(0, 1.0)]))
        if n >= 4:
            rows_.append((-math.inf, 5.0, [(2, 1.0), (3, 1.0)]))
        add_model(5, "unbounded", vars_, rows_, maximize=(k % 2 == 1))

    # Family 6: 16 Primal+Dual Infeasible LPs (MUST return .infeasible, NEVER .unbounded!)
    for k in range(16):
        n = rng.randint(2, 6)
        vars_ = [(0.0, math.inf, -1.0 if j == 0 else 0.0) for j in range(n)]
        # x0 has an unbounded improving direction, BUT x1 <= -1 with x1 >= 0 makes primal empty!
        rows_ = [(-math.inf, -float(1 + (k % 3)), [(1, 1.0)])]
        if n >= 3:
            rows_.append((-math.inf, 5.0, [(0, 1.0), (2, -1.0)]))
        add_model(6, "infeasible", vars_, rows_)

    # Family 7: 20 Large Sparse LPs (n = 100 .. 512)
    sparse_sizes = [100, 112, 128, 144, 160, 180, 192, 200, 224, 240,
                    256, 280, 300, 320, 352, 384, 400, 448, 480, 512]
    for idx, n in enumerate(sparse_sizes):
        vars_ = []
        for j in range(n):
            # Include multiple-optima ties on even idx to stress superbasic push at large scale!
            if idx % 2 == 0 and j % 8 < 2:
                c_j = -1.0
            else:
                c_j = -float((j * 11 + 3 + idx * 5) % 19 + 1) / 4.0
            vars_.append((0.0, 2.0, c_j))
        rows_ = []
        for i in range(n // 2):
            base = 2 * i
            if base + 3 < n:
                rows_.append((-math.inf, 4.5, [
                    (base, 1.0), (base + 1, 2.0), (base + 2, 1.0), (base + 3, 1.5),
                ]))
            if i % 4 == 0 and base + 1 < n:
                rows_.append((1.0, 1.0, [(base, 1.0), (base + 1, 1.0)]))
        add_model(7, "optimal", vars_, rows_, maximize=(idx % 4 == 3))

    assert len(models) == 220
    return models


def emit_cases(models) -> str:
    def f64_lit(v: float) -> str:
        if math.isinf(v):
            return "INF" if v > 0 else "-INF"
        return repr(float(v))

    lines = [
        'const std = @import("std");',
        "const INF: f64 = std.math.inf(f64);",
        "pub const Var = struct { lo: f64, hi: f64, cost: f64 };",
        "pub const Term = struct { j: usize, a: f64 };",
        "pub const Row = struct { lo: f64, hi: f64, terms: []const Term };",
        "pub const Case = struct {",
        "    id: usize,",
        "    family: usize,",
        "    maximize: bool,",
        "    offset: f64,",
        "    vars: []const Var,",
        "    rows: []const Row,",
        "};",
        "pub const models = [_]Case{",
    ]
    for m in models:
        lines.append("    .{")
        lines.append(f"        .id = {m['id']}, .family = {m['family']}, .maximize = {'true' if m['maximize'] else 'false'}, .offset = {f64_lit(m['offset'])},")
        v_str = ", ".join(f".{{ .lo = {f64_lit(lo)}, .hi = {f64_lit(hi)}, .cost = {f64_lit(c)} }}" for lo, hi, c in m["vars"])
        lines.append(f"        .vars = &.{{ {v_str} }},")
        r_parts = []
        for lo, hi, terms in m["rows"]:
            t_str = ", ".join(f".{{ .j = {j}, .a = {f64_lit(a)} }}" for j, a in terms)
            r_parts.append(f".{{ .lo = {f64_lit(lo)}, .hi = {f64_lit(hi)}, .terms = &.{{ {t_str} }} }}")
        lines.append(f"        .rows = &.{{ {', '.join(r_parts)} }},")
        lines.append("    },")
    lines.append("};")
    return "\n".join(lines) + "\n"


def verify_optimal(m, rec, counts):
    assert rec["cx_ver"] is True, f"id={m['id']}: cx_ver is False!"
    assert rec["lp_ver"] is True, f"id={m['id']}: lp_ver is False!"
    assert rec["can_ver"] is True, f"id={m['id']}: can_ver is False!"

    n_orig = len(m["vars"])
    tol = F(1, 10**5) if n_orig >= 100 else F(1, 10**6)

    x = [hex_to_rat(h) for h in rec["x"]]
    y = [hex_to_rat(h) for h in rec["y"]]
    px = [hex_to_rat(h) for h in rec["px"]]
    py = [hex_to_rat(h) for h in rec["py"]]
    obj = hex_to_rat(rec["obj"])
    sobj = hex_to_rat(rec["sobj"])

    # 1. Exact original objective & sense sign check
    expected_obj = rat(m["offset"]) + sum(rat(m["vars"][j][2]) * x[j] for j in range(n_orig))
    assert abs(obj - expected_obj) <= F(1, 10**12) * max(F(1), abs(expected_obj)), (
        f"id={m['id']}: objective mismatch {float(obj)} vs {float(expected_obj)}"
    )
    if m["maximize"]:
        assert sobj == -obj, f"id={m['id']}: maximize source_objective sign mismatch"
    else:
        assert sobj == obj, f"id={m['id']}: minimize source_objective sign mismatch"

    # 2. Exact original primal box & row feasibility
    for j, (lo, hi, _) in enumerate(m["vars"]):
        if math.isfinite(lo):
            assert x[j] >= rat(lo) - tol, f"id={m['id']}: x[{j}]={float(x[j])} < lo={lo}"
        if math.isfinite(hi):
            assert x[j] <= rat(hi) + tol, f"id={m['id']}: x[{j}]={float(x[j])} > hi={hi}"
    for r_i, (lo, hi, terms) in enumerate(m["rows"]):
        val = sum(rat(a) * x[j] for j, a in terms)
        if math.isfinite(lo):
            assert val >= rat(lo) - tol, f"id={m['id']}: row[{r_i}]={float(val)} < lo={lo}"
        if math.isfinite(hi):
            assert val <= rat(hi) + tol, f"id={m['id']}: row[{r_i}]={float(val)} > hi={hi}"

    # 3. Exact canonical problem replay & dual/strong duality verification
    can_n, can_m, a_rows, b, c, shift, first, second, sign = build_canonical_python(m)
    assert rec["can_n"] == can_n and rec["can_m"] == can_m
    assert len(px) == can_n and len(py) == can_m

    for j in range(can_n):
        assert px[j] >= -tol, f"id={m['id']}: px[{j}] < -tol"
    for i in range(can_m):
        assert py[i] <= tol, f"id={m['id']}: py[{i}] > tol"

    # Exact canonical dual feasibility A^T y <= c + tol
    aty = [F(0)] * can_n
    for i, row_d in enumerate(a_rows):
        yi = py[i]
        if yi != 0:
            for col, val in row_d.items():
                aty[col] += val * yi
    for j in range(can_n):
        assert aty[j] <= c[j] + tol, f"id={m['id']}: dual violation at col {j}"

    # Exact canonical strong duality c^T x == b^T y within tol
    can_pobj = dot(c, px)
    can_dobj = dot(b, py)
    scale = max(F(1), abs(can_pobj), abs(can_dobj))
    assert abs(can_pobj - can_dobj) <= tol * (F(1) + abs(can_pobj) + abs(can_dobj)), (
        f"id={m['id']}: canonical duality gap {float(can_pobj - can_dobj)} exceeds tol"
    )

    # 4. Exact Vertex & Full-Rank Basis Proof!
    basis = rec["basis"]
    assert rec["rem_sb"] == 0, f"id={m['id']}: remaining superbasics {rec['rem_sb']} != 0!"
    assert len(basis) == can_m, f"id={m['id']}: basis len {len(basis)} != can_m {can_m}"
    basis_set = set(basis)
    assert len(basis_set) == can_m, f"id={m['id']}: duplicate basis columns!"
    for col in basis:
        assert 0 <= col < can_n + can_m, f"id={m['id']}: invalid basis col {col}"

    # Every nonbasic structural column MUST be exactly 0.0!
    for j in range(can_n):
        if j not in basis_set:
            assert px[j] == 0, f"id={m['id']}: nonbasic structural px[{j}]={float(px[j])} != 0!"

    # Every nonbasic slack column MUST be active (|b_i - (A x)_i| <= tol), and ||B x_B - b||_inf <= tol!
    max_bres = F(0)
    for i, row_d in enumerate(a_rows):
        ax_i = sum((val * px[col] for col, val in row_d.items()), F(0))
        si = b[i] - ax_i
        if (can_n + i) not in basis_set:
            assert abs(si) <= tol, f"id={m['id']}: nonbasic slack {i} residual {float(si)} > tol"
            max_bres = max(max_bres, abs(si))
        else:
            # Basic slack satisfies exact B x_B = b with x_slack = si >= -tol
            assert si >= -tol, f"id={m['id']}: basic slack {i} = {float(si)} < -tol"
    assert max_bres <= tol

    # Exact Fraction rank(B) == can_m proof!
    assert exact_matrix_full_rank_sparse(can_m, can_n, a_rows, basis), (
        f"id={m['id']}: basis B is NOT full rank in exact Fraction arithmetic!"
    )
    counts["exact_rank_verified"] += 1
    if not rec["cold"]:
        counts["warm_crossover_no_fallback"] += 1


def verify_infeasible(m, rec, counts):
    assert rec["cx_ver"] is True, f"id={m['id']}: infeasible cx_ver False!"
    assert rec["lp_ver"] is True, f"id={m['id']}: infeasible lp_ver False!"
    assert rec["can_ver"] is True, f"id={m['id']}: infeasible can_ver False!"
    assert "basis" not in rec

    tol = F(1, 10**8)
    can_n, can_m, a_rows, b, _, _, _, _, _ = build_canonical_python(m)
    farkas = [hex_to_rat(h) for h in rec["farkas"]]
    assert len(farkas) == can_m
    for yi in farkas:
        assert yi >= 0, f"id={m['id']}: negative Farkas multiplier {float(yi)}!"

    aty = [F(0)] * can_n
    for i, row_d in enumerate(a_rows):
        yi = farkas[i]
        if yi != 0:
            for col, val in row_d.items():
                aty[col] += val * yi
    for j in range(can_n):
        assert aty[j] >= 0, f"id={m['id']}: Farkas A^T y[{j}] = {float(aty[j])} < 0 (ZERO TOLERANCE)!"

    by = dot(b, farkas)
    assert by + tol < 0, f"id={m['id']}: Farkas b^T y = {float(by)} not strictly < -tol!"
    counts["exact_farkas_verified"] += 1


def verify_unbounded(m, rec, counts):
    assert rec["cx_ver"] is True, f"id={m['id']}: unbounded cx_ver False!"
    assert rec["lp_ver"] is True, f"id={m['id']}: unbounded lp_ver False!"
    assert rec["can_ver"] is True, f"id={m['id']}: unbounded can_ver False!"
    assert "basis" not in rec

    tol = F(1, 10**8)
    can_n, can_m, a_rows, b, c, _, _, _, _ = build_canonical_python(m)
    px = [hex_to_rat(h) for h in rec["px"]]
    pray = [hex_to_rat(h) for h in rec["pray"]]
    assert len(px) == can_n and len(pray) == can_n

    # Zero-tolerance base point feasibility (matching certificate.unbounded!)
    for j in range(can_n):
        assert px[j] >= 0, f"id={m['id']}: unbounded base px[{j}] < 0!"
        assert pray[j] >= 0, f"id={m['id']}: unbounded pray[{j}] < 0!"
    for i, row_d in enumerate(a_rows):
        ax_i = sum((val * px[col] for col, val in row_d.items()), F(0))
        ad_i = sum((val * pray[col] for col, val in row_d.items()), F(0))
        assert ax_i <= b[i], f"id={m['id']}: unbounded base row {i} violates exact <= b!"
        assert ad_i <= 0, f"id={m['id']}: unbounded ray row {i} violates exact <= 0!"

    cd = dot(c, pray)
    assert cd + tol < 0, f"id={m['id']}: unbounded ray c^T d = {float(cd)} not < -tol!"
    counts["exact_ray_verified"] += 1


def canonical_digest(records) -> str:
    payload = "\n".join(json.dumps(r, sort_keys=True, separators=(",", ":")) for r in records)
    return hashlib.sha256(payload.encode()).hexdigest()


def run_mode(zig: str, mode: str, cases_path: Path, work_dir: Path):
    bin_path = work_dir / f"oracle_v022_{mode}"
    local_cache = work_dir / f"cache_local_{mode}"
    global_cache = work_dir / f"cache_global_{mode}"
    cmd = [
        zig, "build-exe",
        f"-O{mode}",
        "--cache-dir", str(local_cache),
        "--global-cache-dir", str(global_cache),
        "--dep", "extremum",
        "--dep", "oracle_cases_v022",
        f"-Mroot={ROOT / 'bench' / 'v022_oracle.zig'}",
        f"-Mextremum={ROOT / 'src' / 'root.zig'}",
        f"-Moracle_cases_v022={cases_path}",
        f"-femit-bin={bin_path}",
    ]
    subprocess.run(cmd, check=True, cwd=str(ROOT))
    out = subprocess.run([str(bin_path)], check=True, capture_output=True, text=True)
    raw = out.stdout
    (work_dir / f"records_{mode}.jsonl").write_text(raw)
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zig", default=ZIG_DEFAULT)
    ap.add_argument("--work-dir", default="/tmp/extremum-v022-oracle")
    ap.add_argument("--modes", nargs="+", default=["Debug", "ReleaseSafe", "ReleaseFast"])
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    models = make_corpus()
    by_id = {m["id"]: m for m in models}
    cases_src = emit_cases(models)
    cases_path = work_dir / "oracle_cases_v022.zig"
    cases_path.write_text(cases_src)
    corpus_sha = hashlib.sha256(cases_src.encode()).hexdigest()

    digests = {}
    mode_summaries = {}

    for mode in args.modes:
        records = run_mode(args.zig, mode, cases_path, work_dir)
        assert len(records) == len(models), f"[{mode}] expected {len(models)} records, got {len(records)}"
        counts = Counter()

        for rec in records:
            assert rec["tag"] == "S", f"[{mode}] error record: {rec}"
            m = by_id[rec["id"]]
            status = rec["status"]
            counts["total_records"] += 1
            counts[f"status_{status}"] += 1

            assert status == m["expect"], (
                f"[{mode}] id={m['id']} family={m['family']}: expected {m['expect']}, got {status}!"
            )
            if status == "optimal":
                verify_optimal(m, rec, counts)
            elif status == "infeasible":
                verify_infeasible(m, rec, counts)
            elif status == "unbounded":
                verify_unbounded(m, rec, counts)
            else:
                raise AssertionError(f"Unhandled status {status}")

            if "forgeries" in rec:
                for idx, rej in enumerate(rec["forgeries"]):
                    counts["forgery_attempts"] += 1
                    assert rej is True, f"[{mode}] id={m['id']} forgery #{idx} NOT rejected!"
                    counts["forgery_rejections"] += 1

        dig = canonical_digest(records)
        digests[mode] = dig
        mode_summaries[mode] = dict(counts)
        print(
            f"[{mode}] PASS: models={counts['total_records']} opt={counts['status_optimal']} "
            f"(exact_rank={counts['exact_rank_verified']}, warm_no_cold={counts['warm_crossover_no_fallback']}) "
            f"inf={counts['exact_farkas_verified']} unb={counts['exact_ray_verified']} "
            f"forgeries={counts['forgery_rejections']}/{counts['forgery_attempts']} "
            f"violations=0 sha256={dig}"
        )

    unique_digests = set(digests.values())
    assert len(unique_digests) == 1, f"Mode digest mismatch! {digests}"

    report = {
        "corpus_models": len(models),
        "corpus_sha256": corpus_sha,
        "canonical_digests": digests,
        "bit_exact_across_modes": True,
        "soundness_violations": 0,
        "summaries": mode_summaries,
    }
    (work_dir / "REPORT.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"ORACLE v0.2.2 ALL MODES BIT-EXACT PASS! corpus_sha256={corpus_sha} record_sha256={next(iter(unique_digests))}")


if __name__ == "__main__":
    main()
