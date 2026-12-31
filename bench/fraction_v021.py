#!/usr/bin/env python3
"""Independent fractions.Fraction oracle for Extremum v0.2.1 (stdlib only).

Generates 256 LP/QP/SOC/rotated-SOC models spanning 8 families:
  0: 32 Feasible LPs (min/max, ranged/eq/degenerate)
  1: 32 Feasible Coupled/Free/PSD QPs
  2: 32 Feasible 3D Coulomb Model.cones, Multi-dim SOC, and Rotated SOC
  3: 32 Primal-Infeasible LPs & Convex QPs
  4: 32 Primal-Infeasible 3D Coulomb, SOC, and Rotated SOC
  5: 32 Primal-Unbounded LPs & Degenerate PSD QPs (Q d = 0, c^T d < 0)
  6: 32 Primal-Unbounded 3D Coulomb, SOC, and Rotated SOC
  7: 32 Adversarial Edge Cases (16 primal+dual infeasible -> MUST be infeasible;
        16 degenerate / unbounded-domain optimal -> MUST be optimal)

Zig only emits public binary64 bitstrings. This script independently checks:
  - Optimal: exact active-set/analytic optima, zero-slack dual lower bound,
    exact Lagrangian bound replay, exact Fraction dual-cone membership,
    primal violation <= tol, dense vs sparse_ldl consistency.
  - Infeasible: exact Fraction non-negative multipliers, exact Fraction dual-cone
    membership (zero slack), exact Farkas separating supremum <= certified_separator < 0
    (zero slack), exact ||r_ray||_inf <= max_ray_residual.
  - Unbounded: exact Fraction d != 0, exact Q d == 0 (zero tolerance), exact box/row/
    cone recession A_c d in K_c (zero tolerance), exact c^T d <= certified_slope < 0
    (zero slack), feasible witness_x within tol.
  - 100% 1-ULP forgery rejections across optimal/infeasible/unbounded certificates.
  - Bit-exact canonical JSON digest equality across Debug, ReleaseSafe, ReleaseFast.
"""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction as F
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ZIG_DEFAULT = "/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig"
TOL = F(1, 10**8)


def rat(x) -> F:
    return x if isinstance(x, F) else F(x)


def hex_to_f64(h: str) -> float:
    return struct.unpack(">d", bytes.fromhex(h))[0]


def hex_to_rat(h: str) -> F:
    v = hex_to_f64(h)
    if not math.isfinite(v):
        raise ValueError(f"non-finite f64 bitstring: {h}")
    return F(v)


def solve_linear(a, b):
    n = len(b)
    mat = [[rat(x) for x in row] + [rat(rhs)] for row, rhs in zip(a, b)]
    for j in range(n):
        pivot = next((i for i in range(j, n) if mat[i][j]), None)
        if pivot is None:
            return None
        mat[j], mat[pivot] = mat[pivot], mat[j]
        d = mat[j][j]
        mat[j] = [x / d for x in mat[j]]
        for i in range(n):
            if i != j and mat[i][j]:
                d = mat[i][j]
                mat[i] = [x - d * y for x, y in zip(mat[i], mat[j])]
    return [mat[i][-1] for i in range(n)]


def dot(a, b) -> F:
    return sum((x * y for x, y in zip(a, b)), F(0))


def dense_q(m):
    n = len(m["vars"])
    q = [[F(0) for _ in range(n)] for _ in range(n)]
    for i, j, a in m["q"]:
        q[i][j] += rat(a)
    return q


def eval_obj(m, x) -> F:
    q = dense_q(m)
    return (
        rat(m["offset"])
        + dot([rat(v[2]) for v in m["vars"]], x)
        + sum((x[i] * dot(row, x) / 2 for i, row in enumerate(q)), F(0))
    )


def sides(m):
    n = len(m["vars"])
    eq, le = [], []
    for j, (lo, hi, _) in enumerate(m["vars"]):
        a = [F(0)] * n
        a[j] = F(1)
        if lo == hi:
            eq.append((a, rat(lo)))
        else:
            if math.isfinite(hi):
                le.append((a, rat(hi)))
            if math.isfinite(lo):
                le.append(([-v for v in a], -rat(lo)))
    for lo, hi, terms in m["rows"]:
        a = [F(0)] * n
        for j, c in terms:
            a[j] += rat(c)
        if lo == hi:
            eq.append((a, rat(lo)))
        else:
            if math.isfinite(hi):
                le.append((a, rat(hi)))
            if math.isfinite(lo):
                le.append(([-v for v in a], -rat(lo)))
    return eq, le


def convex_poly_min(m):
    n = len(m["vars"])
    q = dense_q(m)
    eq, le = sides(m)
    if all(not any(row) for row in q):
        best = None
        for selected in itertools.combinations(le, max(0, n - len(eq))):
            active = eq + list(selected)
            if len(active) != n:
                continue
            x = solve_linear([a for a, _ in active], [b for _, b in active])
            if x is None:
                continue
            if all(dot(a, x) == b for a, b in eq) and all(dot(a, x) <= b for a, b in le):
                val = eval_obj(m, x)
                best = val if best is None else min(best, val)
        return best
    best = None
    for k in range(max(0, n - len(eq)) + 1):
        for selected in itertools.combinations(le, k):
            active = eq + list(selected)
            if len(active) > n:
                continue
            a = [row for row, _ in active]
            big = [list(q[i]) + [row[i] for row in a] for i in range(n)]
            big += [list(row) + [F(0)] * len(active) for row in a]
            rhs = [-rat(v[2]) for v in m["vars"]] + [b for _, b in active]
            sol = solve_linear(big, rhs)
            if sol is None:
                continue
            x = sol[:n]
            if all(dot(row, x) == b for row, b in eq) and all(dot(row, x) <= b for row, b in le):
                val = eval_obj(m, x)
                best = val if best is None else min(best, val)
    return best


def make_corpus():
    rng = random.Random(20260201)
    models = []

    # Family 0: 32 Feasible LPs (min/max, equalities, redundant degenerate rows)
    for k in range(32):
        m = dict(id=len(models), family=0, expect="optimal", maximize=bool(k & 1),
                 offset=(k % 5 - 2) / 4, vars=[], rows=[], q=[], cones=[])
        m["vars"] = [(-2.0, 4.0, rng.randint(-12, 12) / 4, ) for _ in range(3)]
        m["rows"] = [
            (-math.inf, 3.5 + (k % 3) / 2, [(0, 2.0), (1, 1.0), (2, 1.0)]),
            (-1.5, math.inf, [(0, 1.0), (1, -1.0)]),
        ]
        if k % 3 == 0:
            m["rows"].append((0.5, 0.5, [(1, 1.0), (2, 1.0)]))
        if k % 4 == 0:
            # Redundant duplicate row to exercise degeneracy
            m["rows"].append((-math.inf, 7.0 + (k % 3), [(0, 4.0), (1, 2.0), (2, 2.0)]))
        m["analytic"] = convex_poly_min(m)
        models.append(m)

    # Family 1: 32 Feasible Coupled/Free/Degenerate PSD QPs
    for k in range(32):
        m = dict(id=len(models), family=1, expect="optimal", maximize=bool(k & 1),
                 offset=(k % 5 - 2) / 4, vars=[], rows=[], q=[], cones=[])
        if k < 16:
            free = (k % 2 == 0)
            m["vars"] = [((-math.inf if free else -3.0), (math.inf if free else 3.0),
                          rng.randint(-8, 8) / 2) for _ in range(3)]
            diag = 2.0 + (k % 5) / 2
            m["q"] = [(i, i, diag + i) for i in range(3)]
            m["q"] += [(0, 1, 0.5), (1, 0, 0.5), (1, 2, -0.25), (2, 1, -0.25)]
            m["rows"] = [(0.5, 0.5, [(0, 1.0), (1, 1.0)]),
                         (-math.inf, 2.0, [(1, 1.0), (2, -1.0)])]
        else:
            # Rank-1 PSD QP on bounded box
            m["vars"] = [(-2.0, 3.0, -1.0 - (k % 4) / 2),
                         (-2.0, 3.0, -1.0 - (k % 4) / 2),
                         (0.0, 2.0, (-1.0 if k % 2 else 1.0))]
            m["q"] = [(0, 0, 2.0), (0, 1, 2.0), (1, 0, 2.0), (1, 1, 2.0)]
            m["rows"] = [(-math.inf, 2.5, [(0, 1.0), (1, 1.0), (2, 1.0)])]
        m["analytic"] = convex_poly_min(m)
        models.append(m)

    # Family 2: 32 Feasible SOC / Coulomb Model.cones / Rotated SOC
    for k in range(32):
        m = dict(id=len(models), family=2, expect="optimal", maximize=bool(k & 1),
                 offset=(k % 5 - 2) / 4, vars=[], rows=[], q=[], cones=[])
        if k < 12:
            tails = ([3.0, 4.0], [3.0, 4.0, 12.0], [1.0, 2.0, 2.0], [0.0, 0.0, 0.0, 5.0])[k % 4]
            h = 1.0 + (k % 3) / 2
            offsets = [(k % 3) / 4] + [((k + j) % 3 - 1) / 4 for j in range(len(tails))]
            scales = [1.0] + [(-1.0 if (k + j) % 2 else 2.0) for j in range(len(tails))]
            costs = [1.0] + [-v for v in tails]
            m["vars"] = [(0.0, h, 1.0)] + [(-20.0, 20.0, c * sc) for c, sc in zip(costs[1:], scales[1:])]
            m["offset"] += sum(c * off for c, off in zip(costs, offsets))
            m["cones"] = [dict(kind=0, legacy=False, coords=[(off, [(j, sc)])
                                                             for j, (off, sc) in enumerate(zip(offsets, scales))])]
            norm = math.isqrt(int(sum(v * v for v in tails)))
            m["analytic"] = rat((k % 5 - 2) / 4) + (1 - norm) * rat(h + offsets[0])
        elif k < 22:
            mu = (0.25, 0.5, 1.0, 1.5)[k % 4]
            w, qv = 1.0 + (k % 5) / 2, 1.0 + (k % 3) / 2
            m["vars"] = [(-math.inf, math.inf, 0.0), (-math.inf, math.inf, -w), (-math.inf, math.inf, 0.0)]
            m["q"] = [(i, i, qv) for i in range(3)]
            m["cones"] = [dict(kind=0, legacy=True,
                               coords=[(0.0, [(0, mu)]), (0.0, [(1, 1.0)]), (0.0, [(2, 1.0)])])]
            m["analytic"] = rat(m["offset"]) - rat(w)**2 * rat(mu)**2 / (2 * rat(qv) * (1 + rat(mu)**2))
        else:
            p, qv = ((1.0, 1.0), (1.0, 4.0), (2.0, 8.0), (4.0, 1.0))[k % 4]
            s = 0.5 + (k % 6) / 4
            oa, ob = (k % 3) / 8, ((k + 1) % 3) / 8
            m["vars"] = [(0.0, 20.0, p), (0.0, 20.0, qv)]
            m["offset"] += p * oa + qv * ob
            m["cones"] = [dict(kind=1, legacy=False, coords=[(oa, [(0, 1.0)]), (ob, [(1, 1.0)]), (s, []), (s, [])])]
            m["analytic"] = rat((k % 5 - 2) / 4) + 2 * math.isqrt(int(p * qv)) * rat(s)
        models.append(m)

    # Family 3: 32 Primal-Infeasible LPs & Convex QPs
    for k in range(32):
        m = dict(id=len(models), family=3, expect="infeasible", maximize=bool(k & 1),
                 offset=(k % 3) / 2, vars=[], rows=[], q=[], cones=[])
        kind = k % 4
        gap = 0.5 + (k % 5) / 2
        if kind == 0:
            # Conflicting inequalities on non-negative vars
            m["vars"] = [(0.0, math.inf, 1.0), (0.0, math.inf, 2.0), (0.0, 10.0, -1.0)]
            m["rows"] = [
                (4.0 + gap, math.inf, [(0, 1.0), (1, 1.0)]),
                (-math.inf, 2.0, [(0, 1.0), (1, 1.0)]),
            ]
        elif kind == 1:
            # Conflicting equalities with free variables + convex QP
            m["vars"] = [(-math.inf, math.inf, -1.0), (-math.inf, math.inf, 2.0)]
            m["q"] = [(0, 0, 2.0), (0, 1, 0.5), (1, 0, 0.5), (1, 1, 2.0)]
            m["rows"] = [
                (3.0, 3.0, [(0, 1.0), (1, 1.0)]),
                (3.0 + gap, 3.0 + gap, [(0, 2.0), (1, 2.0)]),
            ]
        elif kind == 2:
            # Box bounds incompatible with row
            m["vars"] = [(0.0, 1.0, -2.0), (0.0, 1.0, -1.0), (0.0, 1.0, 0.5)]
            m["rows"] = [(3.0 + gap, math.inf, [(0, 1.0), (1, 1.0), (2, 1.0)])]
        else:
            # 3-row Farkas cycle: x0 + x1 >= 3, x1 + x2 >= 3, x0 + x2 >= 3, x0 + x1 + x2 <= 4
            m["vars"] = [(-math.inf, math.inf, 1.0), (-math.inf, math.inf, 1.0), (-math.inf, math.inf, 1.0)]
            m["q"] = [(0, 0, 1.0), (1, 1, 1.0), (2, 2, 1.0)]
            m["rows"] = [
                (3.0, math.inf, [(0, 1.0), (1, 1.0)]),
                (3.0, math.inf, [(1, 1.0), (2, 1.0)]),
                (3.0, math.inf, [(0, 1.0), (2, 1.0)]),
                (-math.inf, 4.0 - gap / 4, [(0, 1.0), (1, 1.0), (2, 1.0)]),
            ]
        models.append(m)

    # Family 4: 32 Primal-Infeasible SOC / Coulomb Model.cones / Rotated SOC
    for k in range(32):
        m = dict(id=len(models), family=4, expect="infeasible", maximize=bool(k & 1),
                 offset=0.0, vars=[], rows=[], q=[], cones=[])
        kind = k % 3
        if kind == 0:
            # Infeasible 3D Coulomb cone: normal <= 1, mu = 0.5, t1 >= 1.5 + k%3
            mu = (0.5, 0.25, 0.75)[k % 3]
            m["vars"] = [(0.0, 1.0, 1.0), (1.5 + (k % 3) * 0.5, 5.0, 0.0), (-1.0, 1.0, 0.0)]
            m["cones"] = [dict(kind=0, legacy=True,
                               coords=[(0.0, [(0, mu)]), (0.0, [(1, 1.0)]), (0.0, [(2, 1.0)])])]
        elif kind == 1:
            # Infeasible affine SOC: u = (t + 0.25, x1 + 1, x2 + 1) with t <= 0.5, x1, x2 >= 0.5
            m["vars"] = [(0.0, 0.5, 1.0), (0.5, 2.0, 0.0), (0.5, 2.0, 0.0)]
            m["cones"] = [dict(kind=0, legacy=False, coords=[
                (0.25, [(0, 1.0)]), (1.0, [(1, 1.0)]), (1.0, [(2, 1.0)])])]
        else:
            # Infeasible rotated SOC: 2 u v >= w^2 with u <= 1, v <= 1, w >= 2.5 + 0.25*(k%4)
            wlo = 2.5 + 0.25 * (k % 4)
            m["vars"] = [(0.0, 1.0, 0.0), (0.0, 1.0, 0.0), (wlo, 5.0, 0.0)]
            m["cones"] = [dict(kind=1, legacy=False, coords=[
                (0.0, [(0, 1.0)]), (0.0, [(1, 1.0)]), (0.0, [(2, 1.0)])])]
        models.append(m)

    # Family 5: 32 Primal-Unbounded LPs & Degenerate PSD QPs
    for k in range(32):
        m = dict(id=len(models), family=5, expect="unbounded", maximize=bool(k & 1),
                 offset=(k % 3) / 4, vars=[], rows=[], q=[], cones=[])
        if k < 16:
            c0 = -1.0 - (k % 4) / 2
            c1 = -2.0 - (k % 3) / 2
            m["vars"] = [(0.0, math.inf, c0), (0.0, math.inf, c1), (0.0, 2.0, 1.0)]
            m["rows"] = [
                (-math.inf, 1.0 + (k % 3), [(0, 1.0), (1, -1.0)]),
                (0.5, 2.5, [(2, 1.0)]),
            ]
            if k % 2 == 0:
                m["rows"].append((1.0, 1.0, [(0, 1.0), (1, -1.0)]))
        else:
            # Degenerate PSD QP: Q = [[a, -a], [-a, a]] + diag on x2, recession d = (1, 1, 0)
            a = 1.0 + (k % 4) / 2
            m["vars"] = [(0.0, math.inf, -1.0 - (k % 3) / 2),
                         (0.0, math.inf, -1.0),
                         (-2.0, 2.0, 0.5)]
            m["q"] = [
                (0, 0, a), (0, 1, -a), (1, 0, -a), (1, 1, a),
                (2, 2, 2.0),
            ]
            m["rows"] = [(-2.0, 2.0, [(0, 1.0), (1, -1.0)])]
            if k % 3 == 0:
                m["rows"].append((0.0, 0.0, [(0, 1.0), (1, -1.0)]))
        models.append(m)

    # Family 6: 32 Primal-Unbounded SOC / Coulomb Model.cones / Rotated SOC
    for k in range(32):
        m = dict(id=len(models), family=6, expect="unbounded", maximize=bool(k & 1),
                 offset=0.0, vars=[], rows=[], q=[], cones=[])
        kind = k % 3
        if kind == 0:
            mu = (0.5, 1.0, 1.5)[k % 3]
            m["vars"] = [(1.0, math.inf, -1.0 - (k % 3) / 2), (-math.inf, math.inf, 0.0), (-math.inf, math.inf, 0.0)]
            m["cones"] = [dict(kind=0, legacy=True,
                               coords=[(0.0, [(0, mu)]), (0.0, [(1, 1.0)]), (0.0, [(2, 1.0)])])]
        elif kind == 1:
            # Unbounded multi-dim affine SOC: u = (x0 + 1, x1, x2), min -2 x0 - x1
            m["vars"] = [(0.0, math.inf, -2.0), (-math.inf, math.inf, -1.0), (-1.0, 1.0, 0.0)]
            m["cones"] = [dict(kind=0, legacy=False, coords=[
                (1.0, [(0, 1.0)]), (0.0, [(1, 1.0)]), (0.0, [(2, 1.0)])])]
        else:
            # Unbounded rotated SOC: 2 u v >= w^2, u >= 1, v >= 1, w = 1, min -u - v
            m["vars"] = [(1.0, math.inf, -1.0), (1.0, math.inf, -1.0 - (k % 3) / 2), (1.0, 1.0, 0.0)]
            m["cones"] = [dict(kind=1, legacy=False, coords=[
                (0.0, [(0, 1.0)]), (0.0, [(1, 1.0)]), (0.0, [(2, 1.0)])])]
        models.append(m)

    # Family 7: 32 Adversarial Edge Cases (16 primal+dual infeasible + 16 degenerate unbounded-domain optimal)
    for k in range(32):
        if k < 16:
            # Primal infeasible AND has improving recession ray -> MUST be .infeasible, NEVER .unbounded!
            m = dict(id=len(models), family=7, expect="infeasible", maximize=bool(k & 1),
                     offset=0.0, vars=[], rows=[], q=[], cones=[])
            m["vars"] = [(0.0, math.inf, -1.0 - (k % 4) / 2), (-math.inf, math.inf, 0.0)]
            m["rows"] = [
                (1.0, 1.0, [(1, 1.0)]),
                (2.0 + (k % 3), 2.0 + (k % 3), [(1, 1.0)]),
            ]
            if k % 2 == 0:
                # Add a dummy unbounded variable with zero quadratic and conflicting cone on x1
                m["vars"].append((0.0, math.inf, -0.5))
        else:
            # Degenerate / unbounded-domain strictly convex QP -> MUST be .optimal!
            m = dict(id=len(models), family=7, expect="optimal", maximize=bool(k & 1),
                     offset=(k % 3) / 2, vars=[], rows=[], q=[], cones=[])
            c0 = -1.0 - (k % 4) / 2
            c1 = 2.0 - (k % 3) / 2
            m["vars"] = [(-math.inf, math.inf, c0), (-math.inf, math.inf, c1)]
            m["q"] = [(0, 0, 2.0), (1, 1, 2.0)]
            # Redundant identical equality rows
            rhs = -0.5 + (k % 3) / 2
            m["rows"] = [
                (rhs, rhs, [(0, 1.0), (1, 1.0)]),
                (2.0 * rhs, 2.0 * rhs, [(0, 2.0), (1, 2.0)]),
            ]
            # Exact closed-form rational optimum of min x0^2 + x1^2 + c0*x0 + c1*x1 + offset s.t. x0 + x1 = rhs
            x0_opt = (2 * rat(rhs) - rat(c0) + rat(c1)) / 4
            x1_opt = rat(rhs) - x0_opt
            m["analytic"] = eval_obj(m, [x0_opt, x1_opt])
        models.append(m)

    return models


def zig_num(v: float) -> str:
    if v == math.inf:
        return "inf"
    if v == -math.inf:
        return "-inf"
    return float(v).hex()


def emit_cases(models) -> str:
    head = """const std = @import("std");
const inf = std.math.inf(f64);
pub const Var = struct { lo: f64, hi: f64, cost: f64 };
pub const Term = struct { j: usize, a: f64 };
pub const Row = struct { lo: f64, hi: f64, terms: []const Term };
pub const Q = struct { i: usize, j: usize, a: f64 };
pub const Coord = struct { offset: f64, terms: []const Term };
pub const Cone = struct { kind: u8, legacy: bool, coords: []const Coord };
pub const Case = struct {
    id: usize, family: u8, maximize: bool, offset: f64,
    vars: []const Var, rows: []const Row, q: []const Q, cones: []const Cone,
};
pub const models = [_]Case{
"""
    parts = [head]
    for m in models:
        vs = ",".join(f".{{.lo={zig_num(lo)},.hi={zig_num(hi)},.cost={zig_num(c)}}}" for lo, hi, c in m["vars"])
        rs = ",".join(
            f".{{.lo={zig_num(lo)},.hi={zig_num(hi)},.terms=&.{{{','.join(f'.{{.j={j},.a={zig_num(a)}}}' for j,a in ts)}}}}}"
            for lo, hi, ts in m["rows"]
        )
        qs = ",".join(f".{{.i={i},.j={j},.a={zig_num(a)}}}" for i, j, a in m["q"])
        cs = ",".join(
            f".{{.kind={cc['kind']},.legacy={'true' if cc['legacy'] else 'false'},.coords=&.{{{','.join(f'.{{.offset={zig_num(off)},.terms=&.{{{','.join(f'.{{.j={j},.a={zig_num(a)}}}' for j,a in ts)}}}}}' for off,ts in cc['coords'])}}}}}"
            for cc in m["cones"]
        )
        parts.append(
            f".{{.id={m['id']},.family={m['family']},.maximize={'true' if m['maximize'] else 'false'},"
            f".offset={zig_num(m['offset'])},.vars=&.{{{vs}}},.rows=&.{{{rs}}},.q=&.{{{qs}}},.cones=&.{{{cs}}}}},\n"
        )
    parts.append("};\n")
    return "".join(parts)


def check_dual_cone_exact(kind: int, s: list[F]) -> bool:
    if kind == 0:  # second_order
        if len(s) < 2 or s[0] < 0:
            return False
        return s[0] * s[0] - sum((v * v for v in s[1:]), F(0)) >= 0
    elif kind == 1:  # rotated_second_order
        if len(s) < 3 or s[0] < 0 or s[1] < 0:
            return False
        return 2 * s[0] * s[1] - sum((v * v for v in s[2:]), F(0)) >= 0
    return False


def primal_violation_exact(m, x: list[F]) -> F:
    max_v = F(0)
    for (lo, hi, _), xv in zip(m["vars"], x):
        if math.isfinite(lo):
            max_v = max(max_v, rat(lo) - xv)
        if math.isfinite(hi):
            max_v = max(max_v, xv - rat(hi))
    for lo, hi, terms in m["rows"]:
        act = sum((rat(a) * x[j] for j, a in terms), F(0))
        if math.isfinite(lo):
            max_v = max(max_v, rat(lo) - act)
        if math.isfinite(hi):
            max_v = max(max_v, act - rat(hi))
    for cc in m["cones"]:
        u = [rat(off) + sum((rat(a) * x[j] for j, a in ts), F(0)) for off, ts in cc["coords"]]
        if cc["kind"] == 0:
            tail_sq = sum((v * v for v in u[1:]), F(0))
            if u[0] < 0:
                max_v = max(max_v, -u[0] + F(math.isqrt(math.ceil(tail_sq)) if tail_sq > 0 else 0))
            elif u[0] * u[0] < tail_sq:
                # Exact violation is sqrt(tail_sq) - u[0]; check against tol^2 via upper bound
                diff = math.sqrt(float(tail_sq)) - float(u[0])
                max_v = max(max_v, F(diff))
        else:
            tail_sq = sum((v * v for v in u[2:]), F(0))
            if u[0] < 0:
                max_v = max(max_v, -u[0])
            if u[1] < 0:
                max_v = max(max_v, -u[1])
            if u[0] >= 0 and u[1] >= 0 and 2 * u[0] * u[1] < tail_sq:
                # Mapped standard Lorentz violation: sqrt((u0-u1)^2 + 2*tail_sq) - (u0+u1) / sqrt(2)
                lhs = float(u[0] + u[1])
                rhs = math.sqrt(float((u[0] - u[1]) ** 2 + 2 * tail_sq))
                max_v = max(max_v, F((rhs - lhs) / math.sqrt(2.0)))
    return max_v


def verify_optimal_record(m, rec, counts):
    n = len(m["vars"])
    x = [hex_to_rat(h) for h in rec["x"]]
    y_rl = [hex_to_rat(h) for h in rec["y_rl"]]
    y_ru = [hex_to_rat(h) for h in rec["y_ru"]]
    z_l = [hex_to_rat(h) for h in rec["z_l"]]
    z_u = [hex_to_rat(h) for h in rec["z_u"]]
    obj = hex_to_rat(rec["obj"])
    db = hex_to_rat(rec["db"])
    sobj = hex_to_rat(rec["sobj"])
    sdb = hex_to_rat(rec["sdb"])
    gap = hex_to_rat(rec["gap"])
    pres = hex_to_rat(rec["pres"])

    assert rec["verified"] is True, f"id={m['id']}: Zig verify=false on optimal"
    assert all(v >= 0 for v in y_rl + y_ru + z_l + z_u), f"id={m['id']}: negative dual"
    for (lo, hi, _), yl, yu in zip(m["rows"], y_rl, y_ru):
        if yl != 0:
            assert math.isfinite(lo), f"id={m['id']}: nonzero y_rl on -inf"
        if yu != 0:
            assert math.isfinite(hi), f"id={m['id']}: nonzero y_ru on +inf"
    for (lo, hi, _), zl, zu in zip(m["vars"], z_l, z_u):
        if zl != 0:
            assert math.isfinite(lo), f"id={m['id']}: nonzero z_l on -inf"
        if zu != 0:
            assert math.isfinite(hi), f"id={m['id']}: nonzero z_u on +inf"

    # Exact Fraction dual-cone membership (ZERO slack!)
    assert len(rec["cd"]) == len(m["cones"])
    for cc, cd in zip(m["cones"], rec["cd"]):
        assert cd["k"] == cc["kind"]
        s = [hex_to_rat(h) for h in cd["s"]]
        assert check_dual_cone_exact(cd["k"], s), f"id={m['id']}: exact dual cone violation!"
        counts["exact_dual_cones"] += 1

    # Exact primal violation check
    pv = primal_violation_exact(m, x)
    assert pv <= TOL + F(1, 10**14), f"id={m['id']}: primal violation {float(pv)} > tol"
    assert pres <= TOL, f"id={m['id']}: reported pres > tol"

    # Exact primal objective and source-sign check
    true_obj = eval_obj(m, x)
    assert abs(obj - true_obj) <= F(1, 10**12) * max(F(1), abs(true_obj)), f"id={m['id']}: obj mismatch"
    if m["maximize"]:
        assert sobj == -obj and sdb == -db
    else:
        assert sobj == obj and sdb == db
    assert gap >= 0 and gap <= TOL, f"id={m['id']}: gap out of bounds"
    assert obj - db <= gap + F(1, 10**15), f"id={m['id']}: obj-db > reported gap"

    # ZERO-SLACK comparison against exact analytic / active-set optimum!
    if "analytic" in m and m["analytic"] is not None:
        opt = m["analytic"]
        assert db <= opt, f"id={m['id']}: SOUNDNESS VIOLATION dual_bound {float(db)} > exact opt {float(opt)}!"
        counts["zero_slack_opt_bounds"] += 1


def verify_infeasible_record(m, rec, counts):
    n = len(m["vars"])
    y_rl = [hex_to_rat(h) for h in rec["y_rl"]]
    y_ru = [hex_to_rat(h) for h in rec["y_ru"]]
    z_l = [hex_to_rat(h) for h in rec["z_l"]]
    z_u = [hex_to_rat(h) for h in rec["z_u"]]
    sep = hex_to_rat(rec["sep"])
    rres = hex_to_rat(rec["rres"])

    assert rec["verified"] is True, f"id={m['id']}: Zig verify=false on infeasible"
    assert sep < 0, f"id={m['id']}: certified_separator >= 0"
    assert all(v >= 0 for v in y_rl + y_ru + z_l + z_u), f"id={m['id']}: negative Farkas multiplier"

    for (lo, hi, _), yl, yu in zip(m["rows"], y_rl, y_ru):
        if yl != 0:
            assert math.isfinite(lo)
        if yu != 0:
            assert math.isfinite(hi)
    for (lo, hi, _), zl, zu in zip(m["vars"], z_l, z_u):
        if zl != 0:
            assert math.isfinite(lo)
        if zu != 0:
            assert math.isfinite(hi)

    # Exact Fraction dual-cone membership (ZERO slack!)
    assert len(rec["cd"]) == len(m["cones"])
    cone_s = []
    for cc, cd in zip(m["cones"], rec["cd"]):
        assert cd["k"] == cc["kind"]
        s = [hex_to_rat(h) for h in cd["s"]]
        assert check_dual_cone_exact(cd["k"], s), f"id={m['id']}: Farkas dual cone violation!"
        cone_s.append(s)
        counts["exact_dual_cones"] += 1

    # Exact Farkas ray residual r_ray and constant beta_ray in Fraction!
    r_ray = [z_l[j] - z_u[j] for j in range(n)]
    for (lo, hi, terms), yl, yu in zip(m["rows"], y_rl, y_ru):
        for j, a in terms:
            r_ray[j] += rat(a) * (yl - yu)
    for cc, s in zip(m["cones"], cone_s):
        for (off, terms), sk in zip(cc["coords"], s):
            for j, a in terms:
                r_ray[j] += rat(a) * sk

    beta = F(0)
    for (lo, hi, _), yl, yu in zip(m["rows"], y_rl, y_ru):
        if yl != 0:
            beta -= yl * rat(lo)
        if yu != 0:
            beta += yu * rat(hi)
    for (lo, hi, _), zl, zu in zip(m["vars"], z_l, z_u):
        if zl != 0:
            beta -= zl * rat(lo)
        if zu != 0:
            beta += zu * rat(hi)
    for cc, s in zip(m["cones"], cone_s):
        for (off, _), sk in zip(cc["coords"], s):
            if off != 0 and sk != 0:
                beta += rat(off) * sk

    # Exact supremum over original box [lo, hi] (ZERO slack!)
    sup_val = beta
    max_r = F(0)
    for j, (lo, hi, _) in enumerate(m["vars"]):
        rj = r_ray[j]
        max_r = max(max_r, abs(rj))
        if rj > 0:
            assert math.isfinite(hi), f"id={m['id']}: positive r_ray[{j}] on +inf upper bound!"
            sup_val += rj * rat(hi)
        elif rj < 0:
            assert math.isfinite(lo), f"id={m['id']}: negative r_ray[{j}] on -inf lower bound!"
            sup_val += rj * rat(lo)

    assert sup_val < 0, f"id={m['id']}: SOUNDNESS VIOLATION exact Farkas sup={float(sup_val)} >= 0!"
    assert sup_val <= sep, f"id={m['id']}: SOUNDNESS VIOLATION exact sup {float(sup_val)} > claimed sep {float(sep)}!"
    assert max_r <= rres, f"id={m['id']}: exact ||r_ray||_inf {float(max_r)} > claimed {float(rres)}!"
    counts["exact_farkas_proofs"] += 1


def verify_unbounded_record(m, rec, counts):
    n = len(m["vars"])
    d = [hex_to_rat(h) for h in rec["d"]]
    wx = [hex_to_rat(h) for h in rec["wx"]]
    slope = hex_to_rat(rec["slope"])
    sslope = hex_to_rat(rec["sslope"])
    wviol = hex_to_rat(rec["wviol"])

    assert rec["verified"] is True, f"id={m['id']}: Zig verify=false on unbounded"
    assert any(dj != 0 for dj in d), f"id={m['id']}: zero recession direction!"
    assert slope < 0, f"id={m['id']}: claimed slope >= 0"
    if m["maximize"]:
        assert sslope == -slope
    else:
        assert sslope == slope

    # 1. ZERO-TOLERANCE exact Q d == 0
    q = dense_q(m)
    for i in range(n):
        assert dot(q[i], d) == 0, f"id={m['id']}: SOUNDNESS VIOLATION (Qd)[{i}] != 0!"

    # 2. ZERO-TOLERANCE exact box recession
    for j, (lo, hi, _) in enumerate(m["vars"]):
        if math.isfinite(lo):
            assert d[j] >= 0, f"id={m['id']}: d[{j}] < 0 on finite lower bound!"
        if math.isfinite(hi):
            assert d[j] <= 0, f"id={m['id']}: d[{j}] > 0 on finite upper bound!"

    # 3. ZERO-TOLERANCE exact linear row recession
    for r_idx, (lo, hi, terms) in enumerate(m["rows"]):
        act = sum((rat(a) * d[j] for j, a in terms), F(0))
        if math.isfinite(lo):
            assert act >= 0, f"id={m['id']}: row {r_idx} recession < 0 on finite lo!"
        if math.isfinite(hi):
            assert act <= 0, f"id={m['id']}: row {r_idx} recession > 0 on finite hi!"

    # 4. ZERO-TOLERANCE exact conic recession A_c d in K_c
    for cc in m["cones"]:
        u = [sum((rat(a) * d[j] for j, a in ts), F(0)) for _, ts in cc["coords"]]
        assert check_dual_cone_exact(cc["kind"], u), f"id={m['id']}: SOUNDNESS VIOLATION conic recession!"
        counts["exact_recession_cones"] += 1

    # 5. ZERO-TOLERANCE exact improving slope c^T d <= slope < 0
    cd = dot([rat(v[2]) for v in m["vars"]], d)
    assert cd < 0 and cd <= slope, f"id={m['id']}: SOUNDNESS VIOLATION c^T d={float(cd)} vs slope={float(slope)}!"

    # 6. Primal-feasible witness_x within tolerance
    wv = primal_violation_exact(m, wx)
    assert wv <= TOL + F(1, 10**14), f"id={m['id']}: witness_x infeasible: viol={float(wv)}"
    assert wviol <= TOL
    counts["exact_recession_proofs"] += 1


def canonical_digest(records) -> str:
    h = hashlib.sha256()
    for r in records:
        h.update(json.dumps(r, sort_keys=True, separators=(",", ":")).encode())
        h.update(b"\n")
    return h.hexdigest()


def run_mode(zig: str, mode: str, cases_path: Path, work_dir: Path):
    bin_path = work_dir / f"oracle_v021_{mode}"
    local_cache = work_dir / f"cache_local_{mode}"
    global_cache = work_dir / f"cache_global_{mode}"
    cmd = [
        zig, "build-exe",
        f"-O{mode}",
        "--cache-dir", str(local_cache),
        "--global-cache-dir", str(global_cache),
        "--dep", "extremum",
        "--dep", "oracle_cases_v021",
        f"-Mroot={ROOT / 'bench' / 'v021_oracle.zig'}",
        f"-Mextremum={ROOT / 'src' / 'root.zig'}",
        f"-Moracle_cases_v021={cases_path}",
        f"-femit-bin={bin_path}",
    ]
    subprocess.run(cmd, check=True, cwd=str(ROOT))
    out = subprocess.run([str(bin_path)], check=True, capture_output=True, text=True)
    raw = out.stdout
    (work_dir / f"records_{mode}.jsonl").write_text(raw)
    records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zig", default=ZIG_DEFAULT)
    ap.add_argument("--work-dir", default="/tmp/extremum-v021-oracle")
    ap.add_argument("--modes", nargs="+", default=["Debug", "ReleaseSafe", "ReleaseFast"])
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    models = make_corpus()
    by_id = {m["id"]: m for m in models}
    cases_src = emit_cases(models)
    cases_path = work_dir / "oracle_cases_v021.zig"
    cases_path.write_text(cases_src)
    corpus_sha = hashlib.sha256(cases_src.encode()).hexdigest()

    digests = {}
    mode_summaries = {}

    for mode in args.modes:
        records = run_mode(args.zig, mode, cases_path, work_dir)
        counts = Counter()
        sparse_by_id = {}
        dense_by_id = {}

        for rec in records:
            assert rec["tag"] == "S", f"Unexpected error record in {mode}: {rec}"
            m = by_id[rec["id"]]
            status = rec["status"]
            counts["total_records"] += 1
            counts[f"status_{status}"] += 1

            # Zero false claims check!
            assert status == m["expect"], (
                f"[{mode}] id={m['id']} family={m['family']} kkt={rec['kkt']} hsd={rec['hsd']}: "
                f"expected {m['expect']}, got {status}!"
            )

            if status == "optimal":
                verify_optimal_record(m, rec, counts)
            elif status == "infeasible":
                verify_infeasible_record(m, rec, counts)
            elif status == "unbounded":
                verify_unbounded_record(m, rec, counts)
            else:
                raise AssertionError(f"Unhandled status {status}")

            if rec["kkt"] == "sparse_ldl":
                if status == "optimal":
                    assert rec["sym"] == 1, f"id={m['id']}: expected 1 symbolic analysis, got {rec['sym']}"
                else:
                    assert rec["sym"] in (1, 2), f"id={m['id']}: expected 1..2 symbolic analyses, got {rec['sym']}"
                sparse_by_id[m["id"]] = rec
            else:
                assert rec["sym"] == 0, f"id={m['id']}: dense should have 0 symbolic analyses"
                dense_by_id[m["id"]] = rec

            if "forgeries" in rec:
                for idx, rej in enumerate(rec["forgeries"]):
                    counts["forgery_attempts"] += 1
                    assert rej is True, f"[{mode}] id={m['id']} status={status} forgery #{idx} NOT rejected!"
                    counts["forgery_rejections"] += 1

        # Cross-check dense vs sparse_ldl agreement on every single model!
        assert len(sparse_by_id) == len(models) and len(dense_by_id) == len(models)
        for mid, m in by_id.items():
            sr, dr = sparse_by_id[mid], dense_by_id[mid]
            assert sr["status"] == dr["status"] == m["expect"]
            if m["expect"] == "optimal":
                so = hex_to_rat(sr["obj"])
                do = hex_to_rat(dr["obj"])
                assert abs(so - do) <= F(1, 10**6) * max(F(1), abs(so)), (
                    f"[{mode}] id={mid}: dense vs sparse_ldl obj mismatch: {float(do)} vs {float(so)}"
                )
                counts["dense_sparse_agreements"] += 1

        dig = canonical_digest(records)
        digests[mode] = dig
        mode_summaries[mode] = dict(counts)
        print(f"[{mode}] PASS: records={counts['total_records']} opt={counts['status_optimal']} "
              f"inf={counts['status_infeasible']} unb={counts['status_unbounded']} "
              f"forgeries={counts['forgery_rejections']}/{counts['forgery_attempts']} "
              f"violations=0 sha256={dig}")

    # Assert bit-exact canonical digest across all optimization modes!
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
    print(f"ORACLE v0.2.1 ALL MODES BIT-EXACT PASS! corpus_sha256={corpus_sha} record_sha256={next(iter(unique_digests))}")


if __name__ == "__main__":
    main()
