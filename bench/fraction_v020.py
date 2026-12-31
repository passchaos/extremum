#!/usr/bin/env python3
"""Independent fractions.Fraction release oracle; no third-party dependencies.

Generates 192 LP/QP/SOC/rotated-SOC models and 192 mixed/general-integer models.
Zig only emits public fields as binary64 bit strings. This script independently
enumerates LP/QP active sets, integer assignments and continuous LP vertices,
replays Lagrangian lower bounds, and checks primal/dual feasibility exactly.
It also compares the SAME emitter against the frozen v0.1.9 default-off API.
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

ROOT = Path(__file__).resolve().parents[1]
ZIG_DEFAULT = "/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig"


def rat(x):
    return x if isinstance(x, F) else F(x)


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


def dot(a, b):
    return sum((x * y for x, y in zip(a, b)), F(0))


def dense_q(m):
    n = len(m["vars"])
    q = [[F(0) for _ in range(n)] for _ in range(n)]
    for i, j, a in m["q"]:
        q[i][j] += rat(a)
    return q


def objective(m, x):
    q = dense_q(m)
    return rat(m["offset"]) + dot([rat(v[2]) for v in m["vars"]], x) + sum(
        (x[i] * dot(row, x) / 2 for i, row in enumerate(q)), F(0)
    )


def sides(m):
    n = len(m["vars"])
    eq, le = [], []
    for j, (lo, hi, _, _) in enumerate(m["vars"]):
        a = [F(0)] * n
        a[j] = 1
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


def poly_vertices(m):
    """Exact vertices for a bounded continuous LP, including zero dimensions."""
    n = len(m["vars"])
    eq, le = sides(m)
    if not n:
        return [[]] if all(b == 0 for _, b in eq) and all(b >= 0 for _, b in le) else []
    points = set()
    for selected in itertools.combinations(le, max(0, n - len(eq))):
        active = eq + list(selected)
        if len(active) != n:
            continue
        x = solve_linear([a for a, _ in active], [b for _, b in active])
        if x is None:
            continue
        if all(dot(a, x) == b for a, b in eq) and all(dot(a, x) <= b for a, b in le):
            points.add(tuple(x))
    return list(points)


def convex_poly_min(m):
    """Exact convex quadratic optimum by exhaustive small active-set enumeration."""
    n = len(m["vars"])
    q = dense_q(m)
    if all(not any(row) for row in q):
        points = poly_vertices(m)
        return min((objective(m, p) for p in points), default=None)
    eq, le = sides(m)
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
                val = objective(m, x)
                best = val if best is None else min(best, val)
    return best


def make_corpus():
    rng = random.Random(20261231)
    models = []
    for family in range(6):
        for k in range(32):
            m = dict(id=len(models), kind=0, family=family, maximize=bool(k & 1),
                     offset=(k % 5 - 2) / 4, vars=[], rows=[], q=[], cones=[], inc=[])
            if family == 0:
                m["vars"] = [(-2.0, 4.0, rng.randint(-12, 12) / 4, 0) for _ in range(3)]
                m["rows"] = [
                    (-math.inf, 3.5 + (k % 3) / 2, [(0, 2.0), (1, 1.0), (2, 1.0)]),
                    (-1.5, math.inf, [(0, 1.0), (1, -1.0)]),
                ]
                if k % 4 == 0:
                    m["rows"].append((0.5, 0.5, [(1, 1.0), (2, 1.0)]))
            elif family == 1:
                free = k % 2 == 0
                m["vars"] = [((-math.inf if free else -3.0), (math.inf if free else 3.0),
                              rng.randint(-8, 8) / 2, 0) for _ in range(3)]
                diag = 2.0 + (k % 5) / 2
                m["q"] = [(i, i, diag + i) for i in range(3)]
                m["q"] += [(0, 1, 0.5), (1, 0, 0.5), (1, 2, -0.25), (2, 1, -0.25)]
                m["rows"] = [(0.5, 0.5, [(0, 1.0), (1, 1.0)]),
                             (-math.inf, 2.0, [(1, 1.0), (2, -1.0)])]
            elif family == 2:
                m["vars"] = [(-2.0, 3.0, -1.0 - (k % 4) / 2, 0),
                             (-2.0, 3.0, -1.0 - (k % 4) / 2, 0),
                             (0.0, 2.0, (-1.0 if k % 2 else 1.0), 0)]
                m["q"] = [(0, 0, 2.0), (0, 1, 2.0), (1, 0, 2.0), (1, 1, 2.0)]
                m["rows"] = [(-math.inf, 2.5, [(0, 1.0), (1, 1.0), (2, 1.0)])]
            elif family == 3:
                tails = ([3.0, 4.0], [3.0, 4.0, 12.0], [1.0, 2.0, 2.0], [0.0, 0.0, 0.0, 5.0])[k % 4]
                h = 1.0 + (k % 3) / 2
                offsets = [(k % 3) / 4] + [((k + j) % 3 - 1) / 4 for j in range(len(tails))]
                scales = [1.0] + [(-1.0 if (k + j) % 2 else 2.0) for j in range(len(tails))]
                costs = [1.0] + [-v for v in tails]
                m["vars"] = [(0.0, h, 1.0, 0)] + [(-20.0, 20.0, c * sc, 0)
                                                       for c, sc in zip(costs[1:], scales[1:])]
                m["offset"] += sum(c * off for c, off in zip(costs, offsets))
                m["cones"] = [dict(kind=0, legacy=False, coords=[(off, [(j, sc)])
                                            for j, (off, sc) in enumerate(zip(offsets, scales))])]
                norm = math.isqrt(int(sum(v * v for v in tails)))
                base = rat((k % 5 - 2) / 4)
                m["analytic"] = base + (1 - norm) * rat(h + offsets[0])
            elif family == 4:
                mu = (0.25, 0.5, 1.0, 1.5)[k % 4]
                w, q = 1.0 + (k % 5) / 2, 1.0 + (k % 3) / 2
                m["vars"] = [(-math.inf, math.inf, 0.0, 0),
                             (-math.inf, math.inf, -w, 0), (-math.inf, math.inf, 0.0, 0)]
                m["q"] = [(i, i, q) for i in range(3)]
                m["cones"] = [dict(kind=0, legacy=True,
                                   coords=[(0.0, [(0, mu)]), (0.0, [(1, 1.0)]), (0.0, [(2, 1.0)])])]
                m["analytic"] = rat(m["offset"]) - rat(w)**2 * rat(mu)**2 / (2 * rat(q) * (1 + rat(mu)**2))
            else:
                p, q = ((1.0, 1.0), (1.0, 4.0), (2.0, 8.0), (4.0, 1.0))[k % 4]
                s = 0.5 + (k % 6) / 4
                oa, ob = (k % 3) / 8, ((k + 1) % 3) / 8
                m["vars"] = [(0.0, 20.0, p, 0), (0.0, 20.0, q, 0)]
                m["offset"] += p * oa + q * ob
                m["cones"] = [dict(kind=1, legacy=False, coords=[
                    (oa, [(0, 1.0)]), (ob, [(1, 1.0)]), (s, []), (s, [])])]
                m["analytic"] = rat((k % 5 - 2) / 4) + 2 * math.isqrt(int(p * q)) * rat(s)
            models.append(m)

    for k in range(192):
        ni, nc = 4 + k % 3, k % 3
        m = dict(id=len(models), kind=1, family=6, maximize=bool(k & 1), offset=(k % 5) / 4,
                 vars=[], rows=[], q=[], cones=[], inc=[0.0] * (ni + nc))
        for j in range(ni):
            integer = j == ni - 1 and k % 4 == 0
            m["vars"].append((0.0, 2.0 if integer else 1.0,
                              -(3 + (3 * j + k) % 11) / 2, 2 if integer else 1))
        for j in range(nc):
            m["vars"].append((0.0, 4.0, -0.5 - j / 4, 0))
        m["rows"] = [(-math.inf, 3.5 + (k % 7), [(j, float(2 + (j + k) % 4)) for j in range(ni)]),
                     (-math.inf, 1.0, [(0, 1.0), (1, 1.0)])]
        if nc:
            m["rows"].append((-math.inf, 1.5, [(ni, 3.0), (0, -2.0), (2, -1.0)]))
        if nc == 2:
            m["rows"].append((-math.inf, 3.5, [(ni, 2.0), (ni + 1, 1.0)]))
            if k % 4 == 2:
                m["rows"].append((0.0, 0.0, [(ni, 0.5), (ni + 1, -1.0)]))
        models.append(m)
    return models


def zig_num(v):
    if v == math.inf:
        return "inf"
    if v == -math.inf:
        return "-inf"
    return float(v).hex()


def emit_cases(models):
    head = """const std = @import("std");
const inf = std.math.inf(f64);
pub const Var = struct { lo: f64, hi: f64, cost: f64, kind: u8 };
pub const Term = struct { j: usize, a: f64 };
pub const Row = struct { lo: f64, hi: f64, terms: []const Term };
pub const Q = struct { i: usize, j: usize, a: f64 };
pub const Coord = struct { offset: f64, terms: []const Term };
pub const Cone = struct { kind: u8, legacy: bool, coords: []const Coord };
pub const Case = struct {
    id: usize, kind: u8, maximize: bool, offset: f64,
    vars: []const Var, rows: []const Row, q: []const Q, cones: []const Cone, inc: []const f64
};
pub const models = [_]Case{
"""
    def terms(ts):
        return "&.{" + ",".join(".{ .j=%d,.a=%s }" % (j, zig_num(a)) for j, a in ts) + "}"
    rows = []
    for m in models:
        v = "&.{" + ",".join(".{.lo=%s,.hi=%s,.cost=%s,.kind=%d}" %
                                  (zig_num(lo), zig_num(hi), zig_num(c), ki) for lo, hi, c, ki in m["vars"]) + "}"
        rs = "&.{" + ",".join(".{.lo=%s,.hi=%s,.terms=%s}" % (zig_num(lo), zig_num(hi), terms(ts))
                                   for lo, hi, ts in m["rows"]) + "}"
        qs = "&.{" + ",".join(".{.i=%d,.j=%d,.a=%s}" % (i, j, zig_num(a)) for i, j, a in m["q"]) + "}"
        cs = "&.{" + ",".join(".{.kind=%d,.legacy=%s,.coords=&.{%s}}" %
                                   (c["kind"], str(c["legacy"]).lower(), ",".join(
                                       ".{.offset=%s,.terms=%s}" % (zig_num(o), terms(ts)) for o, ts in c["coords"]))
                                   for c in m["cones"]) + "}"
        inc = "&.{" + ",".join(zig_num(v) for v in m["inc"]) + "}"
        rows.append(".{.id=%d,.kind=%d,.maximize=%s,.offset=%s,.vars=%s,.rows=%s,.q=%s,.cones=%s,.inc=%s}," %
                    (m["id"], m["kind"], str(m["maximize"]).lower(), zig_num(m["offset"]), v, rs, qs, cs, inc))
    return head + "\n".join(rows) + "\n};\n"


def unbits(v):
    return struct.unpack(">d", bytes.fromhex(v))[0]


def exact(v):
    return F.from_float(unbits(v))


def point(record):
    return [exact(v) for v in record["x"]]


def feasible(m, x, tol=F(0), integrality=False):
    if len(x) != len(m["vars"]):
        return False
    for v, (lo, hi, _, kind) in zip(x, m["vars"]):
        if math.isfinite(lo) and v < rat(lo) - tol:
            return False
        if math.isfinite(hi) and v > rat(hi) + tol:
            return False
        if integrality and kind and v.denominator != 1:
            return False
    for lo, hi, terms in m["rows"]:
        activity = sum((rat(c) * x[j] for j, c in terms), F(0))
        if math.isfinite(lo) and activity < rat(lo) - tol:
            return False
        if math.isfinite(hi) and activity > rat(hi) + tol:
            return False
    for cc in m["cones"]:
        u = [rat(o) + sum((rat(c) * x[j] for j, c in ts), F(0)) for o, ts in cc["coords"]]
        if cc["kind"] == 0:
            if u[0] + tol < 0 or sum(v*v for v in u[1:]) > (u[0] + tol)**2:
                return False
        else:
            if min(u[:2]) < -tol or sum(v*v for v in u[2:]) - 2*max(F(0), u[0])*max(F(0), u[1]) > tol:
                return False
    return True


def mip_optimum(m):
    ints = [j for j, v in enumerate(m["vars"]) if v[3]]
    cont = [j for j, v in enumerate(m["vars"]) if not v[3]]
    best, evaluations, fractional = None, 0, 0
    for z in itertools.product(*(range(math.ceil(m["vars"][j][0]), math.floor(m["vars"][j][1]) + 1) for j in ints)):
        fixed = dict(zip(ints, z))
        cm = dict(vars=[m["vars"][j] for j in cont], rows=[], q=[], offset=0)
        for lo, hi, ts in m["rows"]:
            shift = sum((rat(a) * fixed[j] for j, a in ts if j in fixed), F(0))
            cm["rows"].append((rat(lo) - shift if math.isfinite(lo) else lo,
                               rat(hi) - shift if math.isfinite(hi) else hi,
                               [(cont.index(j), a) for j, a in ts if j in cont]))
        ps = poly_vertices(cm)
        # Include fractional non-vertex convex combinations, not only binary endpoints.
        samples = list(ps)
        if len(ps) > 1:
            samples += [tuple((a+b)/2 for a, b in zip(ps[0], p)) for p in ps[1:]]
            samples += [tuple((a+2*b)/3 for a, b in zip(ps[0], p)) for p in ps[1:]]
        for p in samples:
            x = [F(0)] * len(m["vars"])
            for j, v in fixed.items():
                x[j] = F(v)
            for j, v in zip(cont, p):
                x[j] = v
            if not feasible(m, x, integrality=True):
                continue
            evaluations += 1
            fractional += any(x[j].denominator != 1 for j in cont)
            val = objective(m, x)
            best = val if best is None else min(best, val)
    return best, evaluations, fractional


def lagrangian_min(m, rec):
    """Exact inf over the original variable box of the emitted Lagrangian."""
    n = len(m["vars"])
    lin = [rat(v[2]) for v in m["vars"]]
    const = rat(m["offset"])
    yl, yu, zl, zu = ([exact(v) for v in rec[k]] for k in ("yl", "yu", "zl", "zu"))
    assert len(yl) == len(yu) == len(m["rows"])
    assert len(zl) == len(zu) == n
    assert all(v >= 0 for v in yl + yu + zl + zu)
    for (lo, hi, ts), a, b in zip(m["rows"], yl, yu):
        if a:
            assert math.isfinite(lo)
            const += a * rat(lo)
        if b:
            assert math.isfinite(hi)
            const -= b * rat(hi)
        for j, c in ts:
            lin[j] += rat(c) * (b - a)
    for j, ((lo, hi, _, _), a, b) in enumerate(zip(m["vars"], zl, zu)):
        lin[j] += b - a
        if a:
            assert math.isfinite(lo)
            const += a * rat(lo)
        if b:
            assert math.isfinite(hi)
            const -= b * rat(hi)
    assert len(rec["s"]) == len(m["cones"])
    for cc, vals in zip(m["cones"], rec["s"]):
        s = [exact(v) for v in vals]
        assert len(s) == len(cc["coords"])
        if cc["kind"] == 0:
            assert s[0] >= 0 and s[0]**2 >= sum(v*v for v in s[1:])
        else:
            assert min(s[:2]) >= 0 and 2*s[0]*s[1] >= sum(v*v for v in s[2:])
        for val, (off, ts) in zip(s, cc["coords"]):
            const -= val * rat(off)
            for j, a in ts:
                lin[j] -= val * rat(a)
    # Linear Lagrangian is separable even on free coordinates.
    if not m["q"]:
        for c, (lo, hi, _, _) in zip(lin, m["vars"]):
            if c > 0:
                assert math.isfinite(lo)
                const += c * rat(lo)
            elif c < 0:
                assert math.isfinite(hi)
                const += c * rat(hi)
        return const, lin
    lm = dict(vars=[(lo, hi, c, 0) for c, (lo, hi, _, _) in zip(lin, m["vars"])],
              rows=[], q=m["q"], offset=const)
    val = convex_poly_min(lm)
    assert val is not None, "Lagrangian minimizer not found"
    return val, lin


def check_records(models, records, mip_expected):
    counts = Counter()
    fail_closed = Counter()
    tol = F.from_float(1e-8)
    violations = []
    for rec in records:
        m = models[rec["id"]]
        tag = rec["tag"]
        try:
            if "error" in rec:
                fail_closed[tag + ":" + rec["error"]] += 1
                continue
            if tag == "B":
                if rec["status"] != "optimal":
                    fail_closed["B:" + rec["status"]] += 1
                    continue
                x = point(rec)
                assert rec["verified"], "public verification failed"
                assert feasible(m, x, tol), "infeasible barrier primal"
                f = objective(m, x)
                db, gap = exact(rec["db"]), exact(rec["gap"])
                assert 0 <= gap <= tol, "bad gap interval"
                assert gap >= max(F(0), f - db), "understated certified gap"
                primal_error = abs(exact(rec["obj"]) - f)
                assert primal_error <= F.from_float(128 * math.ulp(max(1.0, abs(float(f)))) * (len(x) + 1)), "objective mismatch"
                lag_min, lin = lagrangian_min(m, rec)
                rd = [dot(row, x) + c for row, c in zip(dense_q(m), lin)]
                assert exact(rec["dr"]) >= max(map(abs, rd), default=F(0)), "understated dual residual"
                assert 0 <= exact(rec["pr"]) <= tol and feasible(m, x, exact(rec["pr"])), "understated primal violation"
                assert rec["tamper_bound_rejected"] and rec["tamper_gap_rejected"] and rec["tamper_point_rejected"], "one-ULP certificate tampering accepted"
                counts["barrier_one_ulp_rejections"] += 3
                assert db <= lag_min, ("optimistic Lagrangian bound", db, lag_min)
                optimum = m.get("analytic")
                if optimum is None:
                    optimum = convex_poly_min(m)
                assert optimum is not None and db <= optimum, ("optimistic optimum bound", db, optimum)
                sign = -1 if m["maximize"] else 1
                assert exact(rec["source_obj"]) == sign * exact(rec["obj"])
                assert exact(rec["source_db"]) == sign * db
                counts["barrier_certificates"] += 1
                counts["barrier_dual_cones"] += len(rec["s"])
                counts["barrier_fraction_claims"] += len(m["vars"]) + len(m["rows"]) + len(rec["s"]) + 5
            elif tag == "M":
                opt = mip_expected[m["id"]][0]
                if rec["status"] in ("optimal", "node_limit"):
                    assert opt is not None
                    x = point(rec)
                    assert feasible(m, x, integrality=True), "infeasible MILP point"
                    f, obj = objective(m, x), exact(rec["obj"])
                    assert obj >= f, "MILP objective not outward"
                    assert obj - f <= F(1, 10**7)
                    if math.isfinite(unbits(rec["db"])):
                        assert exact(rec["db"]) <= opt, "invalid MILP lower bound"
                    if rec["status"] == "optimal":
                        assert obj - opt <= F(1, 10**7), "wrong MILP optimum"
                        counts["milp_optimal"] += 1
                    else:
                        counts["milp_node_limit"] += 1
                elif rec["status"] == "infeasible":
                    assert opt is None, "false infeasibility"
                    counts["milp_infeasible"] += 1
                else:
                    raise AssertionError("bounded corpus cannot be unbounded")
            elif tag == "H":
                counts["lns_searches"] += 1
                if not rec["found"]:
                    counts["lns_no_improvement"] += 1
                    continue
                x = point(rec)
                assert rec["verified"] and feasible(m, x, integrality=True), "infeasible LNS point"
                assert [F(int(a), int(b)) for a, b in rec["x_exact"]] == x
                f = objective(m, x)
                assert f == F(int(rec["num"]), int(rec["den"])), "wrong exact LNS objective"
                assert f < objective(m, list(map(rat, m["inc"]))), "no strict improvement"
                assert exact(rec["obj"]) >= f
                assert exact(rec["obj"]) - f <= F(1, 10**7)
                counts["lns_certificates"] += 1
                counts["lns_" + rec["neighborhood"]] += 1
                counts["lns_fractional_continuous_certificates"] += any(
                    not v[3] and x[j].denominator != 1 for j, v in enumerate(m["vars"])
                )
            elif tag == "T":
                assert rec["rejected"], "one-ULP bad point was admitted"
                assert not feasible(m, point(rec), integrality=True)
                counts["one_ulp_rejections"] += 1
            else:
                raise AssertionError("unknown record")
        except (AssertionError, ValueError, OverflowError, TypeError) as exc:
            violations.append(dict(id=m["id"], tag=tag, profile=rec.get("profile"),
                                   mode=rec.get("mode"), detail=str(exc)))
    return dict(counts), dict(fail_closed), violations


def compile_run(args, work, label, optimize, source_root, cases_file):
    result_file = work / (label + ".jsonl")
    if args.reuse and result_file.exists():
        return [json.loads(line) for line in result_file.read_text().splitlines()]
    cmd = [
        args.zig, "build-exe", "-O" + optimize,
        "--cache-dir", str(work / ("cache-" + label)),
        "--global-cache-dir", str(work / ("global-" + label)),
        "--dep", "extremum", "--dep", "oracle_cases",
        "-Mroot=" + str(ROOT / "bench/v020_oracle.zig"),
        "-O" + optimize, "-Mextremum=" + str(source_root / "src/root.zig"),
        "-O" + optimize, "-Moracle_cases=" + str(cases_file),
        "-femit-bin=" + str(work / ("oracle-" + label)),
    ]
    print("compile", label, flush=True)
    build = subprocess.run(cmd, text=True, capture_output=True)
    (work / (label + "-build.log")).write_text(build.stdout + build.stderr)
    if build.returncode:
        raise RuntimeError(build.stderr)
    print("run", label, flush=True)
    with result_file.open("w") as dst:
        run = subprocess.run([str(work / ("oracle-" + label))], stdout=dst, stderr=subprocess.PIPE, text=True)
    (work / (label + "-run.log")).write_text(run.stderr)
    if run.returncode:
        raise RuntimeError(run.stderr)
    return [json.loads(line) for line in result_file.read_text().splitlines()]


def record_key(r):
    return (r["tag"], r["id"], r.get("profile", -1), r.get("threads", -1), r.get("mode", -1))


def digest(records):
    data = json.dumps(sorted(records, key=record_key), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zig", default=ZIG_DEFAULT)
    ap.add_argument("--work", type=Path, default=Path("/nav_env/Temp/extremum-v020-validation"))
    ap.add_argument("--baseline", type=Path, default=Path("/nav_env/Temp/extremum-v019-v2-frozen-20261231"))
    ap.add_argument("--modes", nargs="+", default=["Debug", "ReleaseSafe", "ReleaseFast"])
    ap.add_argument("--reuse", action="store_true", help="reuse emitter output, not release qualification")
    ap.add_argument("--skip-baseline", action="store_true")
    args = ap.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    models = make_corpus()
    cases_file = work / "cases.zig"
    source = emit_cases(models)
    cases_file.write_text(source)
    print("independent exact MILP enumeration", flush=True)
    mip_expected = {m["id"]: mip_optimum(m) for m in models if m["kind"] == 1}
    report = {
        "models": len(models),
        "barrier_models": sum(m["kind"] == 0 for m in models),
        "milp_models": sum(m["kind"] == 1 for m in models),
        "corpus_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "enumerated_feasible_points": sum(t[1] for t in mip_expected.values()),
        "enumerated_fractional_continuous_points": sum(t[2] for t in mip_expected.values()),
        "modes": {},
        "violations": [],
    }
    mode_records = {}
    for mode in args.modes:
        records = compile_run(args, work, mode, mode, ROOT, cases_file)
        counts, closed, violations = check_records(models, records, mip_expected)
        report["modes"][mode] = dict(sha256=digest(records), records=len(records), counts=counts, fail_closed=closed)
        report["violations"].extend(violations)
        mode_records[mode] = records
        pairs = {}
        parity = 0
        for rec in records:
            if rec["tag"] != "M":
                continue
            normalized = {k: v for k, v in rec.items() if k != "threads"}
            key = (rec["id"], rec["profile"])
            if key in pairs:
                if pairs[key] != normalized:
                    report["violations"].append(dict(tag="thread_parity", key=key, mode=mode))
                else:
                    parity += 1
            else:
                pairs[key] = normalized
        report["modes"][mode]["thread_pairs_equal"] = parity
        print(mode, json.dumps(report["modes"][mode]), flush=True)
    hashes = {data["sha256"] for data in report["modes"].values()}
    report["cross_mode_bit_exact"] = len(hashes) == 1
    report["three_mode_bit_exact"] = len(hashes) == 1 and set(args.modes) == {"Debug", "ReleaseSafe", "ReleaseFast"}
    if not report["cross_mode_bit_exact"]:
        first_mode = args.modes[0]
        first = {record_key(r): r for r in mode_records[first_mode]}
        for mode in args.modes[1:]:
            for r in mode_records[mode]:
                if first.get(record_key(r)) != r:
                    report["violations"].append(dict(tag="mode_parity", key=record_key(r), mode=mode))
    if not args.skip_baseline:
        baseline = compile_run(args, work, "v019-baseline", "ReleaseFast", args.baseline.resolve(), cases_file)
        base = {record_key(r): r for r in baseline}
        comparisons = 0
        for mode, records in mode_records.items():
            for r in records:
                if r["tag"] == "M" and r["profile"] < 4 and r["threads"] == 1:
                    if r != base.get(record_key(r)):
                        report["violations"].append(dict(tag="default_off_parity", key=record_key(r), mode=mode))
                    else:
                        comparisons += 1
        report["default_off_comparisons_equal"] = comparisons
        report["baseline_records_sha256"] = digest(baseline)
    report["violation_count"] = len(report["violations"])
    (work / "REPORT.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    if report["violations"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
