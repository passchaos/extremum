const std = @import("std");
const ex = @import("root.zig");
const g = std.testing.allocator;
fn near(a: f64, b: f64) !void {
    try std.testing.expectApproxEqAbs(a, b, 1e-7);
}
test "LP canonical optimum and independent dual certificate" {
    var m = ex.Model.init(g);
    defer m.deinit();
    _ = try m.addVar(0, ex.model.inf, -3);
    _ = try m.addVar(0, ex.model.inf, -2);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = 1 } }, -ex.model.inf, 4);
    _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 1 }}, -ex.model.inf, 2);
    var s = try m.solveLp(.{});
    defer s.deinit();
    try std.testing.expectEqual(.optimal, s.status);
    try near(s.objective, -10);
    try std.testing.expect(s.verify(1e-7));
}
test "LP full verification rejects quadratic source snapshot mutation" {
    var m = ex.Model.init(g);
    defer m.deinit();
    _ = try m.addVar(0, 1, -1);
    var s = try m.solveLp(.{});
    defer s.deinit();
    try std.testing.expectEqual(.optimal, s.status);
    try std.testing.expect(s.verify(0));
    try s.source.setQuadratic(&.{.{ .row = 0, .col = 0, .value = 2 }});
    // The changed source minimizes x^2 - x at x=0.5, not the LP point x=1.
    try std.testing.expect(!s.verify(0));
    try std.testing.expect(s.verifyCanonical(0));
}

test "LP full verification rejects conic source snapshot mutation" {
    var m = ex.Model.init(g);
    defer m.deinit();
    _ = try m.addVar(0, 0, 0);
    _ = try m.addVar(1, 1, 0);
    _ = try m.addVar(0, 0, 0);
    var s = try m.solveLp(.{});
    defer s.deinit();
    try std.testing.expectEqual(.optimal, s.status);
    try std.testing.expect(s.verify(0));
    try s.source.addSecondOrderCone(0, 1, 2, 1);
    // The changed source's unit tangent violates its zero normal cone bound.
    try std.testing.expect(!s.verify(0));
    try std.testing.expect(s.verifyCanonical(0));
}

test "Farkas infeasible and exact rational proof rejects tampering" {
    const p = ex.certificate.Problem{ .n = 1, .m = 2, .a = &.{ 1, -1 }, .b = &.{ 0, -1 }, .c = &.{0} };
    var s = try ex.simplex.solve(g, p, .{});
    defer s.deinit();
    try std.testing.expectEqual(.infeasible, s.status);
    try std.testing.expect(ex.certificate.infeasible(p, s.farkas, 1e-8));
    const R = ex.certificate.Rational;
    const ep = ex.certificate.ExactProblem{ .n = 1, .m = 2, .a = &.{ .{ .num = 1 }, .{ .num = -1 } }, .b = &.{ .{ .num = 0 }, .{ .num = -1 } } };
    try std.testing.expect(try ex.certificate.exactFarkas(ep, &.{ .{ .num = 1 }, .{ .num = 1 } }));
    try std.testing.expect(!try ex.certificate.exactFarkas(ep, &.{ .{ .num = 1 }, .{ .num = 0 } }));
    const r = try (try R.init(2, 3)).add(try R.init(1, 6));
    try std.testing.expectEqual(@as(i128, 5), r.num);
    try std.testing.expectEqual(@as(i128, 6), r.den);
    try std.testing.expectError(error.Overflow, (R{ .num = std.math.maxInt(i128) }).mul(.{ .num = 2 }));
    try std.testing.expectError(error.ZeroDenominator, R.init(1, 0));
    try std.testing.expect(!ex.certificate.optimal(p, &.{std.math.nan(f64)}, &.{ 0, 0 }, 1e-7));
}
test "exact Farkas fractional multipliers and negative evidence" {
    const R = ex.certificate.Rational;
    const p = ex.certificate.ExactProblem{ .n = 1, .m = 2, .a = &.{ .{ .num = 2 }, .{ .num = -3 } }, .b = &.{ .{ .num = 0 }, .{ .num = -1 } } };
    try std.testing.expect(try ex.certificate.exactFarkas(p, &.{ try R.init(3, 2), .{ .num = 1 } }));
    try std.testing.expect(!try ex.certificate.exactFarkas(p, &.{ try R.init(1, 2), .{ .num = 1 } }));
    try std.testing.expect(!try ex.certificate.exactFarkas(p, &.{ .{ .num = 1, .den = 0 }, .{ .num = 1 } }));
}
test "unbounded primal ray and free variable reconstruction" {
    var m = ex.Model.init(g);
    defer m.deinit();
    _ = try m.addVar(-ex.model.inf, ex.model.inf, -1);
    _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 1 }}, 0, ex.model.inf);
    var s = try m.solveLp(.{});
    defer s.deinit();
    try std.testing.expectEqual(.unbounded, s.status);
    try std.testing.expect(s.verify(1e-7));
    const ray = try s.canonical.reconstruct(g, s.proof.ray, true);
    defer g.free(ray);
    try std.testing.expect(ray[0] > 0);
}
test "mixed bounds equality fixed and empty LPs" {
    var m = ex.Model.init(g);
    defer m.deinit();
    _ = try m.addVar(-ex.model.inf, 5, 2);
    _ = try m.addVar(2, 2, 3);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = 1 } }, 3, 3);
    var s = try m.solveLp(.{});
    defer s.deinit();
    try near(s.objective, 8);
    try near(s.x[0], 1);
    try std.testing.expect(s.verify(1e-7));
    var empty = ex.Model.init(g);
    defer empty.deinit();
    var z = try empty.solveLp(.{});
    defer z.deinit();
    try std.testing.expect(z.verify(1e-7));
    _ = try empty.addConstraint(&.{}, 1, 1);
    var bad = try empty.solveLp(.{});
    defer bad.deinit();
    try std.testing.expectEqual(.infeasible, bad.status);
    try std.testing.expect(bad.verify(1e-7));
}
test "warm snapshot incremental bounds dual repairs and infeasible certificate" {
    var m = ex.Model.init(g);
    defer m.deinit();
    _ = try m.addVar(0, 10, -2);
    _ = try m.addVar(0, 10, -1);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = 1 } }, -ex.model.inf, 5);
    var first = try m.solveLp(.{});
    defer first.deinit();
    m.variables.items[0].upper = 2;
    var warm = try m.solveLpWarm(.{}, &first.proof.basis.?);
    defer warm.deinit();
    var cold = try m.solveLp(.{});
    defer cold.deinit();
    try near(warm.objective, cold.objective);
    try std.testing.expect(warm.verify(1e-7));
    m.variables.items[1].lower = 6;
    var bad = try m.solveLpWarm(.{}, &warm.proof.basis.?);
    defer bad.deinit();
    try std.testing.expectEqual(.infeasible, bad.status);
    try std.testing.expect(bad.verify(1e-7));
    var snapshot = try first.proof.basis.?.clone(g);
    defer snapshot.deinit();
}
test "CSC CSR transpose duplicate coalescing SpMV and slices" {
    const entries = [_]ex.sparse.Entry{ .{ .row = 0, .col = 0, .value = 2 }, .{ .row = 1, .col = 0, .value = 1 }, .{ .row = 0, .col = 2, .value = 3 }, .{ .row = 0, .col = 2, .value = -1 } };
    var a = try ex.sparse.CscMatrix.init(g, 2, 3, &entries);
    defer a.deinit();
    try std.testing.expectEqual(@as(usize, 3), a.value.len);
    var y: [2]f64 = undefined;
    try a.spmv(&.{ 1, 2, 3 }, &y);
    try near(y[0], 8);
    try near(y[1], 1);
    var t = try a.transpose(g);
    defer t.deinit();
    var yy: [3]f64 = undefined;
    try t.spmv(&.{ 2, 3 }, &yy);
    try near(yy[0], 7);
    try near(yy[2], 4);
    var c = try a.columns(g, 1, 3);
    defer c.deinit();
    try c.spmv(&.{ 2, 3 }, &y);
    try near(y[0], 6);
    var r = try ex.sparse.CsrMatrix.init(g, 2, 3, &entries);
    defer r.deinit();
    try r.spmv(&.{ 1, 2, 3 }, &y);
    try near(y[0], 8);
    var rs = try r.rows(g, 0, 1);
    defer rs.deinit();
    var one: [1]f64 = undefined;
    try rs.spmv(&.{ 1, 2, 3 }, &one);
    try near(one[0], 8);
    var rt = try r.transpose(g);
    defer rt.deinit();
    try rt.spmv(&.{ 2, 3 }, &yy);
    try near(yy[0], 7);
}
test "Markowitz LU permutations ftran btran eta and automatic refactor" {
    const dense = [_]f64{ 0, 2, 1, 3, 0, 1, 1, 1, 4 };
    var a = try ex.sparse.CscMatrix.fromDense(g, 3, 3, &dense);
    defer a.deinit();
    var lu = try ex.sparse.SparseLu.factor(g, a, 0.1);
    defer lu.deinit();
    var x: [3]f64 = undefined;
    try lu.ftran(&.{ 7, 6, 15 }, &x);
    for (x, [_]f64{ 1, 2, 3 }) |v, w| try near(v, w);
    try lu.btran(&.{ 9, 5, 15 }, &x);
    for (x, [_]f64{ 1, 2, 3 }) |v, w| try near(v, w);
    try lu.update(1, &.{ 0.5, 2, 0 });
    var matrix = try ex.sparse.CscMatrix.fromDense(g, 3, 3, lu.basis);
    defer matrix.deinit();
    var b: [3]f64 = undefined;
    try matrix.spmv(&.{ 1, 2, 3 }, &b);
    try lu.ftran(&b, &x);
    for (x, [_]f64{ 1, 2, 3 }) |v, w| try near(v, w);
    var trans = try matrix.transpose(g);
    defer trans.deinit();
    try trans.spmv(&.{ 1, 2, 3 }, &b);
    try lu.btran(&b, &x);
    for (x, [_]f64{ 1, 2, 3 }) |v, w| try near(v, w);
    lu.max_updates = 2;
    try lu.update(0, &.{ 1, 0, 0 });
    try std.testing.expectEqual(@as(usize, 1), lu.refactorizations);
    try lu.ftran(&.{ 9, 12, 17 }, &x);
}
test "minimum-degree LDL SPD and quasi-definite indefinite" {
    var a = try ex.sparse.CscMatrix.fromDense(g, 3, 3, &.{ 4, 1, 0, 1, 3, 1, 0, 1, 2 });
    defer a.deinit();
    var f = try ex.sparse.SparseLdlt.factor(g, a);
    defer f.deinit();
    var x: [3]f64 = undefined;
    try f.solve(&.{ 6, 10, 8 }, &x);
    for (x, [_]f64{ 1, 2, 3 }) |v, w| try near(v, w);
    var k = try ex.sparse.CscMatrix.fromDense(g, 2, 2, &.{ 2, 1, 1, -1 });
    defer k.deinit();
    var q = try ex.sparse.SparseLdlt.factor(g, k);
    defer q.deinit();
    var y: [2]f64 = undefined;
    try q.solve(&.{ 4, -1 }, &y);
    try near(y[0], 1);
    try near(y[1], 2);
}
test "FBBT fixed substitution exact algebraic primal dual postsolve" {
    var m = ex.Model.init(g);
    defer m.deinit();
    _ = try m.addVar(2, 2, 3);
    _ = try m.addInteger(0, 10, -1);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = 2 } }, -ex.model.inf, 9);
    _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 1 }}, -ex.model.inf, 3);
    var p = try ex.presolve.run(&m, 1e-9);
    defer p.deinit();
    try std.testing.expectEqual(.reduced, p.status);
    try std.testing.expectEqual(@as(usize, 1), p.reduced.variables.items.len);
    try near(p.reduced.variables.items[0].upper, 3);
    var s = try p.reduced.solveLp(.{});
    defer s.deinit();
    const x = try p.primal(g, s.x);
    defer g.free(x);
    try near(x[0], 2);
    try near(x[1], 3);
    const y = try p.dual(g, s.y, 2);
    defer g.free(y);
    try std.testing.expectEqual(@as(usize, 2), y.len);
}
test "presolve infeasible singleton and isolated unbounded" {
    var m = ex.Model.init(g);
    defer m.deinit();
    _ = try m.addVar(0, 1, -1);
    _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 1 }}, 2, ex.model.inf);
    var p = try ex.presolve.run(&m, 1e-9);
    defer p.deinit();
    try std.testing.expectEqual(.infeasible, p.status);
    var u = ex.Model.init(g);
    defer u.deinit();
    _ = try u.addVar(0, ex.model.inf, -1);
    var r = try ex.presolve.run(&u, 1e-9);
    defer r.deinit();
    try std.testing.expectEqual(.unbounded, r.status);
}
test "Beale cycling degeneracy and Klee Minty oracle" {
    const p = ex.certificate.Problem{ .n = 4, .m = 3, .a = &.{ 0.5, -5.5, -2.5, 9, 0.5, -1.5, -0.5, 1, 1, 0, 0, 0 }, .b = &.{ 0, 0, 1 }, .c = &.{ -10, 57, 9, 24 } };
    for ([_]ex.simplex.Pricing{ .bland, .devex, .steepest_edge }) |pricing| {
        var s = try ex.simplex.solve(g, p, .{ .pricing = pricing, .max_iterations = 2000 });
        defer s.deinit();
        try std.testing.expectEqual(.optimal, s.status);
        try near(s.objective, -1);
        try std.testing.expect(ex.certificate.optimal(p, s.x, s.y, 1e-7));
    }
    const k = ex.certificate.Problem{ .n = 3, .m = 3, .a = &.{ 1, 0, 0, 4, 1, 0, 8, 4, 1 }, .b = &.{ 5, 25, 125 }, .c = &.{ -4, -2, -1 } };
    var s = try ex.simplex.solve(g, k, .{});
    defer s.deinit();
    try near(s.objective, -125);
    try std.testing.expect(ex.certificate.optimal(k, s.x, s.y, 1e-7));
}
fn bruteBinary(m: *const ex.Model) f64 {
    var best = ex.model.inf;
    var x: [16]f64 = undefined;
    const n = m.variables.items.len;
    std.debug.assert(n <= 16);
    for (0..@as(usize, 1) << @intCast(n)) |mask| {
        for (0..n) |j| x[j] = @floatFromInt((mask >> @intCast(j)) & 1);
        if (ex.milp.feasible(m, x[0..n], 1e-8, true)) {
            var obj = m.objective_offset;
            for (x[0..n], m.variables.items) |v, b| obj += v * b.cost;
            best = @min(best, obj);
        }
    }
    return best;
}
test "MILP knapsack cover strong branching warm and deterministic 1T 4T parity" {
    var m = ex.Model.init(g);
    defer m.deinit();
    for ([_]f64{ -6, -5, -4, -3, -2 }) |c| {
        _ = try m.addBinary(c);
    }
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 5 }, .{ .variable = 1, .coefficient = 4 }, .{ .variable = 2, .coefficient = 3 }, .{ .variable = 3, .coefficient = 2 }, .{ .variable = 4, .coefficient = 2 } }, -ex.model.inf, 8);
    const oracle = bruteBinary(&m);
    var one = try m.solveMilp(.{});
    defer one.deinit();
    var four = try m.solveMilp(.{ .threads = 4 });
    defer four.deinit();
    try std.testing.expectEqual(.optimal, one.status);
    try near(one.objective, oracle);
    try near(four.objective, oracle);
    try std.testing.expectEqual(one.nodes, four.nodes);
    try std.testing.expect(ex.milp.feasible(&m, one.x, 1e-7, true));
    try std.testing.expect(one.cuts > 0);
}
test "set cover and scheduling integer enumeration oracle" {
    var m = ex.Model.init(g);
    defer m.deinit();
    for ([_]f64{ 3, 2, 2, 1 }) |c| {
        _ = try m.addBinary(c);
    }
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = 1 } }, 1, ex.model.inf);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 2, .coefficient = 1 } }, 1, ex.model.inf);
    _ = try m.addConstraint(&.{ .{ .variable = 1, .coefficient = 1 }, .{ .variable = 3, .coefficient = 1 } }, 1, ex.model.inf);
    var s = try m.solveMilp(.{ .diving = true });
    defer s.deinit();
    try near(s.objective, bruteBinary(&m));
    var sched = ex.Model.init(g);
    defer sched.deinit();
    for (0..3) |_| {
        _ = try sched.addInteger(0, 10, 1);
    }
    _ = try sched.addConstraint(&.{ .{ .variable = 1, .coefficient = 1 }, .{ .variable = 0, .coefficient = -1 } }, 2.5, ex.model.inf);
    _ = try sched.addConstraint(&.{ .{ .variable = 2, .coefficient = 1 }, .{ .variable = 1, .coefficient = -1 } }, 1.5, ex.model.inf);
    var r = try sched.solveMilp(.{ .cuts = false });
    defer r.deinit();
    try std.testing.expectEqual(.optimal, r.status);
    try near(r.objective, 8);
    try std.testing.expect(ex.milp.feasible(&sched, r.x, 1e-7, true));
}
test "GMI MIR cut coefficients reference values" {
    try near(ex.milp.gmiCoefficient(0.2, 0.4, true), 0.5);
    try near(ex.milp.gmiCoefficient(0.7, 0.4, true), 0.5);
    try near(ex.milp.gmiCoefficient(-0.3, 0.4, false), 0.5);
    try near(ex.milp.mirCoefficient(1.8, 2.4), 1 + 2.0 / 3.0);
}
test "cyclic high treewidth DAG extraction versus exhaustive oracle" {
    const N = ex.milp.DagExtractionMilp.Enode;
    var nodes: [16]N = undefined;
    var children: [8][7]usize = undefined;
    for (0..8) |c| {
        var k: usize = 0;
        for (0..8) |d| if (d != c) {
            children[c][k] = d;
            k += 1;
        };
        nodes[2 * c] = .{ .eclass = c, .children = &.{}, .cost = @floatFromInt(c + 2) };
        nodes[2 * c + 1] = .{ .eclass = c, .children = &children[c], .cost = 1 };
    }
    // The eclass interaction graph is K8 (treewidth 7). Enumerate all choices:
    // >=2 cyclic choices creates a 2-cycle; zero/one cyclic choice is acyclic.
    var oracle: f64 = 2;
    var cyclic_cost: f64 = 1;
    for (1..8) |c| cyclic_cost += @as(f64, @floatFromInt(c + 2));
    oracle = @min(oracle, cyclic_cost);
    var s = try ex.milp.DagExtractionMilp.solve(g, 8, &nodes, 0, .{ .strong_candidates = 1, .max_nodes = 5000 });
    defer s.deinit();
    try std.testing.expectEqual(.optimal, s.status);
    try near(s.objective, oracle);
}
test "strongly convex QP analytic KKT polish and inequality" {
    var m = ex.Model.init(g);
    defer m.deinit();
    _ = try m.addVar(-ex.model.inf, ex.model.inf, -2);
    _ = try m.addVar(-ex.model.inf, ex.model.inf, -4);
    try m.setQuadratic(&.{ .{ .row = 0, .col = 0, .value = 2 }, .{ .row = 1, .col = 1, .value = 2 } });
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = 1 } }, -ex.model.inf, 2);
    var s = try m.solveQp(.{});
    defer s.deinit();
    try std.testing.expectEqual(.optimal, s.status);
    try near(s.x[0], 0.5);
    try near(s.x[1], 1.5);
    try near(s.objective, -4.5);
    try std.testing.expect(s.dual_residual < 1e-8);
    try std.testing.expect(s.primal_residual < 1e-8);
    try std.testing.expect(s.polished);
}
test "QP rejects nonconvex and nonsymmetric input" {
    var m = ex.Model.init(g);
    defer m.deinit();
    _ = try m.addVar(0, 1, 0);
    try m.setQuadratic(&.{.{ .row = 0, .col = 0, .value = -2 }});
    try std.testing.expectError(error.NonConvex, m.solveQp(.{}));
}
test "3D Coulomb cone projection analytic polar and multi-contact SOCP KKT" {
    const v = ex.qp.projectFriction(.{ 0, 2, 0 }, 0.5);
    try near(v[0], 0.8);
    try near(v[1], 0.4);
    try near(v[2], 0);
    const polar = ex.qp.projectSoc(.{ -3, 1, 0 });
    for (polar) |a| try near(a, 0);
    var m = ex.Model.init(g);
    defer m.deinit();
    var p: std.ArrayList(ex.sparse.Entry) = .empty;
    defer p.deinit(g);
    for (0..8) |i| {
        _ = try m.addVar(-ex.model.inf, ex.model.inf, 0);
        _ = try m.addVar(-ex.model.inf, ex.model.inf, -2);
        _ = try m.addVar(-ex.model.inf, ex.model.inf, 0);
        try m.addSecondOrderCone(3 * i, 3 * i + 1, 3 * i + 2, 0.5);
        for (0..3) |j| try p.append(g, .{ .row = 3 * i + j, .col = 3 * i + j, .value = 1 });
    }
    try m.setQuadratic(p.items);
    var s = try m.solveSocp(.{ .tolerance = 1e-10 });
    defer s.deinit();
    try std.testing.expectEqual(.optimal, s.status);
    for (0..8) |i| {
        try near(s.x[3 * i], 0.8);
        try near(s.x[3 * i + 1], 0.4);
    }
    try std.testing.expect(s.primal_residual < 1e-8);
    try std.testing.expect(s.dual_residual < 1e-8);
}
const mps_text =
    "NAME TEST\nOBJSENSE\n MIN\nROWS\n N COST\n L CAP\nCOLUMNS\n X COST -3 CAP 1\n Y COST -2 CAP 1\nRHS\n R CAP 4\nBOUNDS\n UP B X 2\nENDATA\n";
const lp_text = "Minimize obj: -3 x -2 y\nSubject To cap: x + y <= 4\nBounds 0 <= x <= 2\ny >= 0\nEnd\n";
test "MPS LP parser and integer marker ranges free bounds" {
    var a = try ex.mps.parseMps(g, mps_text);
    defer a.deinit();
    var b = try ex.mps.parseLp(g, lp_text);
    defer b.deinit();
    var sa = try a.solveLp(.{});
    defer sa.deinit();
    var sb = try b.solveLp(.{});
    defer sb.deinit();
    try near(sa.objective, -10);
    try near(sb.objective, -10);
    try std.testing.expect(sa.verify(1e-7));
    try std.testing.expect(sb.verify(1e-7));
    var k = try ex.mps.parseMps(g, "NAME INT\nROWS\n N OBJ\n E ROW\nCOLUMNS\n M 'MARKER' 'INTORG'\n X OBJ -1 ROW 1\n M 'MARKER' 'INTEND'\nRHS\n R ROW 3\nRANGES\n R ROW 2\nBOUNDS\n LI B X 0\n UI B X 7\nENDATA\n");
    defer k.deinit();
    try std.testing.expectEqual(.integer, k.variables.items[0].kind);
    var s = try k.solveMilp(.{});
    defer s.deinit();
    try near(s.objective, -5);
    var max = try ex.mps.parseLp(g, "Maximize v: 2 x\nSubject To c: x <= 2.5\nGenerals x\nEnd");
    defer max.deinit();
    var ms = try max.solveMilp(.{});
    defer ms.deinit();
    try near(ms.objective, -4);
}
test "parsers reject malformed unknown rows unsupported bound and bad objective" {
    try std.testing.expectError(error.InvalidMps, ex.mps.parseMps(g, "NAME BAD\nENDATA"));
    try std.testing.expectError(error.InvalidLp, ex.mps.parseLp(g, "hello world"));
    try std.testing.expectError(error.InvalidLp, ex.mps.parseLp(g, "Minimize x Subject To c: x <= 1"));
    try std.testing.expectError(error.UnknownRow, ex.mps.parseMps(g, "NAME BAD\nROWS\n N O\nCOLUMNS\n X MISSING 1\nENDATA\n"));
}
fn oomLp(a: std.mem.Allocator) !void {
    var m = try ex.mps.parseLp(a, lp_text);
    defer m.deinit();
    var s = try m.solveLp(.{});
    defer s.deinit();
    var c = try s.proof.basis.?.clone(a);
    defer c.deinit();
    m.variables.items[0].upper = 1;
    var w = try m.solveLpWarm(.{}, &c);
    defer w.deinit();
    var p = try ex.presolve.run(&m, 1e-9);
    defer p.deinit();
    const x = try p.primal(a, w.x);
    defer a.free(x);
}
fn oomSparse(a: std.mem.Allocator) !void {
    var m = try ex.sparse.CscMatrix.fromDense(a, 2, 2, &.{ 2, 1, 1, 3 });
    defer m.deinit();
    var t = try m.transpose(a);
    defer t.deinit();
    var c = try m.columns(a, 0, 1);
    defer c.deinit();
    var l = try ex.sparse.SparseLu.factor(a, m, 0.1);
    defer l.deinit();
    l.max_updates = 1;
    try l.update(0, &.{ 1, 0.5 });
    var x: [2]f64 = undefined;
    try l.ftran(&.{ 1, 2 }, &x);
    try l.btran(&.{ 1, 2 }, &x);
    var d = try ex.sparse.SparseLdlt.factor(a, m);
    defer d.deinit();
    try d.solve(&.{ 1, 2 }, &x);
}
fn oomMilp(a: std.mem.Allocator) !void {
    var m = try ex.mps.parseMps(a, "NAME OOM\nROWS\n N OBJ\n L CAP\nCOLUMNS\n X OBJ -1 CAP 2\n Y OBJ -1 CAP 2\nRHS\n R CAP 3\nBOUNDS\n BV B X\n BV B Y\nENDATA\n");
    defer m.deinit();
    var s = try m.solveMilp(.{ .cuts = false, .strong_candidates = 1 });
    defer s.deinit();
}
fn oomQp(a: std.mem.Allocator) !void {
    var m = ex.Model.init(a);
    defer m.deinit();
    _ = try m.addVar(0, 1, -2);
    try m.setQuadratic(&.{.{ .row = 0, .col = 0, .value = 2 }});
    var s = try m.solveQp(.{});
    defer s.deinit();
}
fn oomDag(a: std.mem.Allocator) !void {
    var m = try ex.milp.DagExtractionMilp.encode(a, 2, &.{ .{ .eclass = 0, .children = &.{1}, .cost = 1 }, .{ .eclass = 1, .children = &.{}, .cost = 1 } }, 0);
    defer m.deinit();
}
test "exhaustive OOM LP parser canonical warm snapshots and presolve" {
    try std.testing.checkAllAllocationFailures(g, oomLp, .{});
}
test "exhaustive OOM sparse transpose LU eta refactor and LDL" {
    try std.testing.checkAllAllocationFailures(g, oomSparse, .{});
}
test "exhaustive OOM MPS parser branch strong probes and queue" {
    try std.testing.checkAllAllocationFailures(g, oomMilp, .{});
}
test "exhaustive OOM ADMM factor and active KKT polish" {
    try std.testing.checkAllAllocationFailures(g, oomQp, .{});
}
test "exhaustive OOM DAG encoding" {
    try std.testing.checkAllAllocationFailures(g, oomDag, .{});
}
test "exact primal dual strong duality and exact recession ray" {
    const p = ex.certificate.ExactLp{ .n = 1, .m = 1, .a = &.{.{ .num = 1 }}, .b = &.{.{ .num = 2 }}, .c = &.{.{ .num = -1 }} };
    try std.testing.expect(try ex.certificate.exactOptimal(p, &.{.{ .num = 2 }}, &.{.{ .num = -1 }}));
    try std.testing.expect(!try ex.certificate.exactOptimal(p, &.{.{ .num = 1 }}, &.{.{ .num = -1 }}));
    const u = ex.certificate.ExactLp{ .n = 1, .m = 1, .a = &.{.{ .num = -1 }}, .b = &.{.{ .num = 0 }}, .c = &.{.{ .num = -1 }} };
    try std.testing.expect(try ex.certificate.exactUnbounded(u, &.{.{ .num = 0 }}, &.{.{ .num = 1 }}));
    try std.testing.expect(!try ex.certificate.exactUnbounded(u, &.{.{ .num = 0 }}, &.{.{ .num = -1 }}));
}
fn vertexOracle(p: ex.certificate.Problem) f64 {
    std.debug.assert(p.n == 2);
    var best = ex.model.inf;
    for (0..p.m + 2) |i| for (i + 1..p.m + 2) |j| {
        const a1 = if (i < p.m) p.a[2 * i] else if (i == p.m) @as(f64, 1) else 0;
        const a2 = if (i < p.m) p.a[2 * i + 1] else if (i == p.m + 1) @as(f64, 1) else 0;
        const b1 = if (i < p.m) p.b[i] else 0;
        const c1 = if (j < p.m) p.a[2 * j] else if (j == p.m) @as(f64, 1) else 0;
        const c2 = if (j < p.m) p.a[2 * j + 1] else if (j == p.m + 1) @as(f64, 1) else 0;
        const b2 = if (j < p.m) p.b[j] else 0;
        const det = a1 * c2 - a2 * c1;
        if (@abs(det) < 1e-10) continue;
        const x = [_]f64{ (b1 * c2 - a2 * b2) / det, (a1 * b2 - b1 * c1) / det };
        if (ex.certificate.primal(p, &x, 1e-7)) best = @min(best, x[0] * p.c[0] + x[1] * p.c[1]);
    };
    return best;
}
test "200 seeded LPs dictionary revised versus exhaustive vertex oracle" {
    var prng = std.Random.DefaultPrng.init(0x12345678);
    const random = prng.random();
    for (0..200) |_| {
        var a: [12]f64 = undefined;
        var b: [6]f64 = undefined;
        var c: [2]f64 = undefined;
        a[0] = 1;
        a[1] = 0;
        b[0] = 5;
        a[2] = 0;
        a[3] = 1;
        b[1] = 5;
        for (2..6) |i| {
            a[2 * i] = @floatFromInt(random.intRangeAtMost(i32, -4, 4));
            a[2 * i + 1] = @floatFromInt(random.intRangeAtMost(i32, -4, 4));
            b[i] = @floatFromInt(random.intRangeAtMost(i32, -3, 10));
        }
        for (&c) |*v| v.* = @floatFromInt(random.intRangeAtMost(i32, -5, 5));
        const p = ex.certificate.Problem{ .n = 2, .m = 6, .a = &a, .b = &b, .c = &c };
        const oracle = vertexOracle(p);
        for ([_]ex.simplex.Algorithm{ .dictionary, .revised }) |algorithm| {
            var s = try ex.simplex.solve(g, p, .{ .algorithm = algorithm });
            defer s.deinit();
            if (oracle == ex.model.inf) {
                try std.testing.expectEqual(.infeasible, s.status);
                try std.testing.expect(ex.certificate.infeasible(p, s.farkas, 1e-7));
            } else {
                try std.testing.expectEqual(.optimal, s.status);
                try near(s.objective, oracle);
                try std.testing.expect(ex.certificate.optimal(p, s.x, s.y, 1e-7));
            }
        }
    }
}
test "80 seeded binary programs GMI MIR separation versus exhaustive oracle" {
    var prng = std.Random.DefaultPrng.init(0xabcdef);
    const random = prng.random();
    for (0..80) |_| {
        var m = ex.Model.init(g);
        defer m.deinit();
        for (0..6) |_| {
            _ = try m.addBinary(@floatFromInt(random.intRangeAtMost(i32, -6, 5)));
        }
        var terms: [6]ex.model.Term = undefined;
        for (0..3) |_| {
            for (&terms, 0..) |*t, j| t.* = .{ .variable = j, .coefficient = @as(f64, @floatFromInt(random.intRangeAtMost(i32, -3, 6))) };
            _ = try m.addConstraint(&terms, -ex.model.inf, @as(f64, @floatFromInt(random.intRangeAtMost(i32, 0, 7))) + 0.5);
        }
        const oracle = bruteBinary(&m);
        var s = try m.solveMilp(.{ .strong_candidates = 1, .pump_iterations = 2 });
        defer s.deinit();
        try std.testing.expectEqual(.optimal, s.status);
        try near(s.objective, oracle);
        try std.testing.expect(ex.milp.feasible(&m, s.x, 1e-7, true));
    }
}
fn oomNegativeLp(a: std.mem.Allocator) !void {
    const p = ex.certificate.Problem{ .n = 2, .m = 3, .a = &.{ -1, -1, 1, 0, 0, 1 }, .b = &.{ -1, 2, 2 }, .c = &.{ 1, 2 } };
    var s = try ex.simplex.solve(a, p, .{});
    defer s.deinit();
    var d = try ex.simplex.solve(a, p, .{ .algorithm = .dictionary });
    defer d.deinit();
}
fn oomCuts(a: std.mem.Allocator) !void {
    var m = try ex.mps.parseLp(a, "Minimize -x -y Subject To c: 2 x + 2 y <= 3.5 Binaries x y End");
    defer m.deinit();
    var s = try m.solveMilp(.{});
    defer s.deinit();
}
fn oomCone(a: std.mem.Allocator) !void {
    var m = ex.Model.init(a);
    defer m.deinit();
    for ([_]f64{ 0, -2, 0 }) |c| {
        _ = try m.addVar(-ex.model.inf, ex.model.inf, c);
    }
    try m.addSecondOrderCone(0, 1, 2, 0.5);
    try m.setQuadratic(&.{ .{ .row = 0, .col = 0, .value = 1 }, .{ .row = 1, .col = 1, .value = 1 }, .{ .row = 2, .col = 2, .value = 1 } });
    var s = try m.solveSocp(.{});
    defer s.deinit();
}
test "exhaustive OOM two-phase revised and dictionary artificial elimination" {
    try std.testing.checkAllAllocationFailures(g, oomNegativeLp, .{});
}
test "exhaustive OOM GMI MIR root cut separation" {
    try std.testing.checkAllAllocationFailures(g, oomCuts, .{});
}
test "exhaustive OOM friction cone QP builder ADMM" {
    try std.testing.checkAllAllocationFailures(g, oomCone, .{});
}
test "LP ranged constraints and scientific notation" {
    var m = try ex.mps.parseLp(g, "Minimize -1e0 x Subject To range: 1 <= x <= 3 Bounds x free End");
    defer m.deinit();
    var s = try m.solveLp(.{});
    defer s.deinit();
    try near(s.objective, -3);
    try std.testing.expect(s.verify(1e-8));
}
test "actual parallel branch relaxations 1T 4T identical queue objective" {
    var m = try ex.mps.parseLp(g, "Minimize -6 x -5 y -4 z Subject To cap: 5 x + 4 y + 3 z <= 7.5 Binaries x y z End");
    defer m.deinit();
    var one = try m.solveMilp(.{ .cuts = false, .pump_iterations = 0 });
    defer one.deinit();
    var four = try m.solveMilp(.{ .cuts = false, .pump_iterations = 0, .threads = 4 });
    defer four.deinit();
    try std.testing.expect(one.nodes > 1);
    try std.testing.expectEqual(one.nodes, four.nodes);
    try near(one.objective, bruteBinary(&m));
    try near(one.objective, four.objective);
}
test "warm basis ignores changed matrix and objective signatures" {
    const p = ex.certificate.Problem{ .n = 1, .m = 1, .a = &.{1}, .b = &.{2}, .c = &.{-1} };
    var first = try ex.simplex.solve(g, p, .{});
    defer first.deinit();
    const q = ex.certificate.Problem{ .n = 1, .m = 1, .a = &.{2}, .b = &.{2}, .c = &.{-2} };
    var next = try ex.simplex.solveWarm(g, q, .{}, &first.basis.?);
    defer next.deinit();
    try near(next.objective, -2);
    try std.testing.expect(ex.certificate.optimal(q, next.x, next.y, 1e-7));
}
test "Netlib-like sparse coupled degenerate LP certificate" {
    var m = ex.Model.init(g);
    defer m.deinit();
    var global: std.ArrayList(ex.model.Term) = .empty;
    defer global.deinit(g);
    for (0..40) |_| {
        var terms: [4]ex.model.Term = undefined;
        for (0..4) |j| {
            const v = try m.addVar(0, ex.model.inf, -@as(f64, @floatFromInt(j + 1)));
            terms[j] = .{ .variable = v, .coefficient = 1 };
            if (j == 3) try global.append(g, .{ .variable = v, .coefficient = 1 });
        }
        _ = try m.addConstraint(&terms, -ex.model.inf, 3);
    }
    _ = try m.addConstraint(global.items, -ex.model.inf, 60);
    var s = try m.solveLp(.{});
    defer s.deinit();
    try near(s.objective, -420);
    try std.testing.expect(s.verify(1e-7));
}
test "mixed continuous integer GMI MIR cuts preserve enumeration oracle" {
    var m = ex.Model.init(g);
    defer m.deinit();
    _ = try m.addInteger(0, 5, -2);
    _ = try m.addInteger(0, 5, -1);
    _ = try m.addVar(0, 5, 0.2);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 2 }, .{ .variable = 1, .coefficient = 3 }, .{ .variable = 2, .coefficient = -0.5 } }, -ex.model.inf, 4.5);
    var oracle = ex.model.inf;
    for (0..6) |x| for (0..6) |y| {
        const xf: @TypeOf(@as(f64, 0)) = @floatFromInt(x);
        const yf: @TypeOf(xf) = @floatFromInt(y);
        const z = @max(0, 2 * (2 * xf + 3 * yf - 4.5));
        if (z <= 5) oracle = @min(oracle, -2 * xf - yf + 0.2 * z);
    };
    for ([_]bool{ false, true }) |cuts| {
        var s = try m.solveMilp(.{ .cuts = cuts });
        defer s.deinit();
        try std.testing.expectEqual(.optimal, s.status);
        try near(s.objective, oracle);
        try std.testing.expect(ex.milp.feasible(&m, s.x, 1e-7, true));
    }
}
test "ADMM adaptive rho refactors and converges without polish" {
    var m = ex.Model.init(g);
    defer m.deinit();
    _ = try m.addVar(0, 1, -100);
    try m.setQuadratic(&.{.{ .row = 0, .col = 0, .value = 1 }});
    var s = try m.solveQp(.{ .rho = 1e-4, .polish = false, .max_iterations = 5000 });
    defer s.deinit();
    try std.testing.expectEqual(.optimal, s.status);
    try near(s.x[0], 1);
    try std.testing.expect(s.refactorizations > 1);
    try std.testing.expect(s.dual_residual < 1e-8);
}
fn oomAdaptive(a: std.mem.Allocator) !void {
    var m = ex.Model.init(a);
    defer m.deinit();
    _ = try m.addVar(0, 1, -100);
    try m.setQuadratic(&.{.{ .row = 0, .col = 0, .value = 1 }});
    var s = try m.solveQp(.{ .rho = 1e-4, .max_iterations = 200, .polish = false });
    defer s.deinit();
}
test "exhaustive OOM ADMM adaptive rho cached factor replacement" {
    try std.testing.checkAllAllocationFailures(g, oomAdaptive, .{});
}
test "QP adversarial tiny negative curvature is never optimal with scaling on or off" {
    for ([_]bool{ false, true }) |scaling| {
        for ([_]f64{ -1e-11, -1e-100, -1e-300, -std.math.floatTrueMin(f64) }) |negative| {
            var m = ex.Model.init(g);
            defer m.deinit();
            _ = try m.addVar(-ex.model.inf, ex.model.inf, 0);
            try m.setQuadratic(&.{.{ .row = 0, .col = 0, .value = negative }});
            try std.testing.expectError(error.NonConvex, m.solveQp(.{ .scaling = scaling }));
        }
    }
}
test "QP tiny off diagonal and cancellation indefinite Hessians reject for both scalings" {
    const cases = [_][4]f64{
        .{ 0, 1e-11, 1e-11, 0 },
        .{ 1e-11, 2e-11, 2e-11, 1e-11 },
        .{ 1e-300, 2e-300, 2e-300, 1e-300 },
        .{ 1, std.math.nextAfter(f64, 1, 2), std.math.nextAfter(f64, 1, 2), 1 },
        .{ 9, 3, 3, std.math.nextAfter(f64, 1, 0) },
    };
    for ([_]bool{ false, true }) |scaling| for (cases) |p| {
        var m = ex.Model.init(g);
        defer m.deinit();
        for (0..2) |_| {
            _ = try m.addVar(-ex.model.inf, ex.model.inf, 0);
        }
        try m.setQuadratic(&.{ .{ .row = 0, .col = 0, .value = p[0] }, .{ .row = 0, .col = 1, .value = p[1] }, .{ .row = 1, .col = 0, .value = p[2] }, .{ .row = 1, .col = 1, .value = p[3] } });
        try std.testing.expectError(error.NonConvex, m.solveQp(.{ .scaling = scaling }));
    };
}
test "QP retains exact PSD rank deficient zero and tiny positive curvature" {
    const cases = [_][9]f64{
        .{ 0, 0, 0, 0, 0, 0, 0, 0, 0 },
        .{ 0, 0, 0, 0, 1e-300, 0, 0, 0, std.math.floatTrueMin(f64) },
        .{ 9, 3, 0, 3, 1, 0, 0, 0, 0 },
        .{ 0, 0, 0, 0, 9, 3, 0, 3, 1 },
        .{ 2, 1, 3, 1, 2, 3, 3, 3, 6 },
    };
    for ([_]bool{ false, true }) |scaling| for (cases) |p| {
        var m = ex.Model.init(g);
        defer m.deinit();
        for (0..3) |_| {
            _ = try m.addVar(-ex.model.inf, ex.model.inf, 0);
        }
        var entries: [9]ex.sparse.Entry = undefined;
        for (&entries, 0..) |*e, k| e.* = .{ .row = k / 3, .col = k % 3, .value = p[k] };
        try m.setQuadratic(&entries);
        var s = try m.solveQp(.{ .scaling = scaling });
        defer s.deinit();
        try std.testing.expectEqual(.optimal, s.status);
        try std.testing.expectEqual(@as(f64, 0), s.objective);
    };
}
test "curvature certification refuses tolerance symmetrization and invalid matrices" {
    try std.testing.expectError(error.NotSymmetric, ex.curvature.ensurePsd(g, 2, &.{ 1, 1e-11, 0, 1 }));
    try std.testing.expectError(error.InvalidMatrix, ex.curvature.ensurePsd(g, 1, &.{std.math.nan(f64)}));
    try std.testing.expectError(error.InvalidMatrix, ex.curvature.ensurePsd(g, 1, &.{ex.model.inf}));
}
fn oomCurvature(a: std.mem.Allocator) !void {
    try ex.curvature.ensurePsd(a, 3, &.{ 2, 1, 3, 1, 2, 3, 3, 3, 6 });
    var m = ex.Model.init(a);
    defer m.deinit();
    for (0..2) |_| {
        _ = try m.addVar(-ex.model.inf, ex.model.inf, 0);
    }
    try m.setQuadratic(&.{ .{ .row = 0, .col = 0, .value = 9 }, .{ .row = 0, .col = 1, .value = 3 }, .{ .row = 1, .col = 0, .value = 3 }, .{ .row = 1, .col = 1, .value = 1 } });
    var s = try m.solveQp(.{});
    defer s.deinit();
}
test "exhaustive OOM exact dyadic PSD Bareiss and singular QP path" {
    try std.testing.checkAllAllocationFailures(g, oomCurvature, .{});
}
test "PSD zero curvature linear QP and rank deficient nonzero objective remain supported" {
    for ([_]bool{ false, true }) |scaling| {
        var linear = ex.Model.init(g);
        defer linear.deinit();
        _ = try linear.addVar(0, 1, -1);
        var lp = try linear.solveQp(.{ .scaling = scaling });
        defer lp.deinit();
        try std.testing.expectEqual(.optimal, lp.status);
        try near(lp.objective, -1);
        try near(lp.x[0], 1);
        var rank = ex.Model.init(g);
        defer rank.deinit();
        _ = try rank.addVar(-ex.model.inf, ex.model.inf, -3);
        _ = try rank.addVar(-ex.model.inf, ex.model.inf, -1);
        try rank.setQuadratic(&.{ .{ .row = 0, .col = 0, .value = 9 }, .{ .row = 0, .col = 1, .value = 3 }, .{ .row = 1, .col = 0, .value = 3 }, .{ .row = 1, .col = 1, .value = 1 } });
        var s = try rank.solveQp(.{ .scaling = scaling });
        defer s.deinit();
        try std.testing.expectEqual(.optimal, s.status);
        try near(s.objective, -0.5);
        try near(3 * s.x[0] + s.x[1], 1);
    }
}
test "exact curvature agrees with all 2x2 integer and seeded 3x3 principal-minor oracles" {
    for (0..9) |ai| for (0..9) |bi| for (0..9) |ci| {
        const a: @TypeOf(@as(i64, 0)) = @as(i64, @intCast(ai)) - 4;
        const b: @TypeOf(a) = @as(i64, @intCast(bi)) - 4;
        const c: @TypeOf(a) = @as(i64, @intCast(ci)) - 4;
        const p = [_]f64{ @floatFromInt(a), @floatFromInt(b), @floatFromInt(b), @floatFromInt(c) };
        const psd = a >= 0 and c >= 0 and a * c >= b * b;
        if (psd) try ex.curvature.ensurePsd(g, 2, &p) else try std.testing.expectError(error.NonConvex, ex.curvature.ensurePsd(g, 2, &p));
    };
    var prng = std.Random.DefaultPrng.init(0xc012345);
    const random = prng.random();
    for (0..256) |_| {
        const a: @TypeOf(@as(i64, 0)) = random.intRangeAtMost(i64, -4, 4);
        const b = random.intRangeAtMost(i64, -4, 4);
        const c = random.intRangeAtMost(i64, -4, 4);
        const d = random.intRangeAtMost(i64, -4, 4);
        const e = random.intRangeAtMost(i64, -4, 4);
        const f = random.intRangeAtMost(i64, -4, 4);
        const p = [_]f64{ @floatFromInt(a), @floatFromInt(b), @floatFromInt(c), @floatFromInt(b), @floatFromInt(d), @floatFromInt(e), @floatFromInt(c), @floatFromInt(e), @floatFromInt(f) };
        const psd = a >= 0 and d >= 0 and f >= 0 and a * d >= b * b and a * f >= c * c and d * f >= e * e and a * d * f + 2 * b * c * e - a * e * e - d * c * c - f * b * b >= 0;
        if (psd) try ex.curvature.ensurePsd(g, 3, &p) else try std.testing.expectError(error.NonConvex, ex.curvature.ensurePsd(g, 3, &p));
    }
    try ex.curvature.ensurePsd(g, 2, &.{ 0x1p-1000, 1, 1, 0x1p1000 });
    try std.testing.expectError(error.NonConvex, ex.curvature.ensurePsd(g, 2, &.{ 0x1p-1000, std.math.nextAfter(f64, 1, 2), std.math.nextAfter(f64, 1, 2), 0x1p1000 }));
}
fn oomCurvatureWide(a: std.mem.Allocator) !void {
    try ex.curvature.ensurePsd(a, 2, &.{ 0x1p-1000, 1, 1, 0x1p1000 });
}
test "exhaustive OOM multi-word extreme-exponent PSD certification" {
    try std.testing.checkAllAllocationFailures(g, oomCurvatureWide, .{});
}
test "audited optimal gap overflow and overflowing relative threshold reject" {
    const p = ex.certificate.Problem{ .n = 1, .m = 1, .a = &.{1}, .b = &.{1}, .c = &.{1e308} };
    for ([_]f64{ 1e-7, 1e-300, 0 }) |tol| try std.testing.expect(!ex.certificate.optimal(p, &.{1}, &.{-1e308}, tol));
    const q = ex.certificate.Problem{ .n = 1, .m = 1, .a = &.{-1}, .b = &.{-1}, .c = &.{1e308} };
    try std.testing.expect(!ex.certificate.optimal(q, &.{1.5}, &.{-1e308}, 1e-7));
    try std.testing.expect(ex.certificate.optimal(q, &.{1}, &.{-1e308}, 0));
}
test "audited Farkas ray sign cancellation and underflow holes fail closed" {
    const a = ex.certificate.Problem{ .n = 1, .m = 1, .a = &.{-1e-8}, .b = &.{-1}, .c = &.{0} };
    try std.testing.expect(!ex.certificate.infeasible(a, &.{1}, 1e-7));
    const b = ex.certificate.Problem{ .n = 1, .m = 1, .a = &.{1e-8}, .b = &.{1}, .c = &.{-1} };
    try std.testing.expect(!ex.certificate.unbounded(b, &.{0}, &.{1}, 1e-7));
    const c = ex.certificate.Problem{ .n = 1, .m = 0, .a = &.{}, .b = &.{}, .c = &.{1e9} };
    try std.testing.expect(!ex.certificate.unbounded(c, &.{0}, &.{-1e-8}, 1e-7));
    const f = ex.certificate.Problem{ .n = 1, .m = 3, .a = &.{ 1e16, -1, -1e16 }, .b = &.{ 3e16, -3, -3e16 }, .c = &.{0} };
    try std.testing.expect(!ex.certificate.infeasible(f, &.{ 1, 1, 1 }, 0));
    try std.testing.expect(ex.certificate.primal(f, &.{3}, 0));
    const u = ex.certificate.Problem{ .n = 3, .m = 3, .a = &.{ 1e16, 1, -1e16, 1, 0, -1, -1, 0, 1 }, .b = &.{ 1, 0, 0 }, .c = &.{ 0, -1, 0 } };
    try std.testing.expect(!ex.certificate.unbounded(u, &.{ 0, 0, 0 }, &.{ 1, 1, 1 }, 0));
    const o = ex.certificate.Problem{ .n = 3, .m = 1, .a = &.{ 1e16, 1, -1e16 }, .b = &.{0}, .c = &.{ 0, 0, 0 } };
    try std.testing.expect(!ex.certificate.optimal(o, &.{ 1, 1, 1 }, &.{0}, 0));
    const tiny = ex.certificate.Problem{ .n = 1, .m = 1, .a = &.{-1e-200}, .b = &.{-1}, .c = &.{0} };
    try std.testing.expect(!ex.certificate.infeasible(tiny, &.{1e-200}, 0));
    const tu = ex.certificate.Problem{ .n = 1, .m = 1, .a = &.{1e-200}, .b = &.{1}, .c = &.{-1} };
    try std.testing.expect(!ex.certificate.unbounded(tu, &.{0}, &.{1e-200}, 0));
}
test "audited source coefficient cancellation is permutation stable" {
    const perms = [_][3]f64{ .{ 1e16, 1, -1e16 }, .{ 1e16, -1e16, 1 }, .{ 1, 1e16, -1e16 }, .{ 1, -1e16, 1e16 }, .{ -1e16, 1, 1e16 }, .{ -1e16, 1e16, 1 } };
    for (perms) |coefficients| {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0, ex.model.inf, 0);
        var terms: [3]ex.model.Term = undefined;
        for (&terms, coefficients) |*t, c| t.* = .{ .variable = 0, .coefficient = c };
        _ = try m.addConstraint(&terms, 1, ex.model.inf);
        try std.testing.expectEqual(@as(usize, 1), m.constraints.items[0].terms.len);
        try std.testing.expectEqual(@as(f64, 1), m.constraints.items[0].terms[0].coefficient);
        var s = try m.solveLp(.{});
        defer s.deinit();
        try std.testing.expectEqual(.optimal, s.status);
        try std.testing.expect(s.x[0] >= 1);
        try std.testing.expect(s.verify(0));
    }
}
test "original LP verification authenticates x y rc objective and refuses overflow" {
    var huge = ex.Model.init(g);
    defer huge.deinit();
    _ = try huge.addVar(1e308, ex.model.inf, 2);
    try std.testing.expectError(error.NumericOverflow, huge.solveLp(.{}));
    var m = ex.Model.init(g);
    defer m.deinit();
    _ = try m.addVar(0, 2, -1);
    _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 1 }}, -ex.model.inf, 1);
    var s = try m.solveLp(.{});
    defer s.deinit();
    try std.testing.expect(s.verify(0));
    const x = s.x[0];
    const y = s.y[0];
    const rc = s.rc[0];
    const objective = s.objective;
    s.x[0] = std.math.nan(f64);
    try std.testing.expect(!s.verify(0));
    try std.testing.expect(s.verifyCanonical(0));
    s.x[0] = x;
    s.objective = std.math.nan(f64);
    try std.testing.expect(!s.verify(0));
    s.objective = objective + 1;
    try std.testing.expect(!s.verify(1e-7));
    s.objective = objective;
    s.y[0] = std.math.nan(f64);
    try std.testing.expect(!s.verify(0));
    s.y[0] = y;
    s.rc[0] = std.math.nan(f64);
    try std.testing.expect(!s.verify(0));
    s.rc[0] = rc;
    try std.testing.expect(s.verify(0));
    m.objective_offset = 3;
    var shifted = try m.solveLp(.{});
    defer shifted.deinit();
    try near(shifted.objective, 2);
    try std.testing.expect(shifted.verify(0));
}
test "stable product sums round once and retain exact subnormal signs" {
    var sum = ex.certificate.Sum{};
    sum.add(1e16, 1);
    sum.add(1, 1);
    sum.add(-1e16, 1);
    try std.testing.expectEqual(@as(f64, 1), sum.exactValue().?);
    sum = .{};
    sum.add(1e-200, 1e-200);
    try std.testing.expect(sum.nonNegative());
    try std.testing.expect(!sum.zero());
    try std.testing.expectEqual(@as(f64, 0), sum.value().?);
    sum = .{};
    sum.add(std.math.floatMax(f64), 1);
    try std.testing.expectEqual(std.math.floatMax(f64), sum.value().?);
    sum.add(std.math.floatMax(f64), 1);
    try std.testing.expect(sum.value() == null);
    var m = ex.Model.init(g);
    defer m.deinit();
    _ = try m.addVar(0, 1, 0);
    try std.testing.expectError(error.UnrepresentableCoefficient, m.addConstraint(&.{ .{ .variable = 0, .coefficient = 0.1 }, .{ .variable = 0, .coefficient = 0.2 } }, 0, 1));
}
test "quadratic duplicate cancellation cannot hide negative curvature" {
    const perms = [_][3]f64{ .{ 1e16, -1, -1e16 }, .{ 1e16, -1e16, -1 }, .{ -1, 1e16, -1e16 }, .{ -1, -1e16, 1e16 }, .{ -1e16, -1, 1e16 }, .{ -1e16, 1e16, -1 } };
    for ([_]bool{ false, true }) |scaling| for (perms) |values| {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(-ex.model.inf, ex.model.inf, 0);
        var entries: [3]ex.sparse.Entry = undefined;
        for (&entries, values) |*e, v| e.* = .{ .row = 0, .col = 0, .value = v };
        try m.setQuadratic(&entries);
        try std.testing.expectEqual(@as(f64, -1), m.quadratic.items[0].value);
        try std.testing.expectError(error.NonConvex, m.solveQp(.{ .scaling = scaling }));
    };
}
test "sparse and parser objective duplicate cancellation preserve exact coefficients" {
    var a = try ex.sparse.CscMatrix.init(g, 1, 1, &.{ .{ .row = 0, .col = 0, .value = 1e16 }, .{ .row = 0, .col = 0, .value = 1 }, .{ .row = 0, .col = 0, .value = -1e16 } });
    defer a.deinit();
    try std.testing.expectEqual(@as(f64, 1), a.value[0]);
    var lp = try ex.mps.parseLp(g, "Minimize 1e16 x + x - 1e16 x Subject To r: x >= 1 End");
    defer lp.deinit();
    var l = try lp.solveLp(.{});
    defer l.deinit();
    try near(l.objective, 1);
    try std.testing.expect(l.verify(0));
    var mps = try ex.mps.parseMps(g, "NAME SUM\nROWS\n N COST\n G ROW\nCOLUMNS\n X COST 1e16 ROW 1\n X COST 1\n X COST -1e16\nRHS\n R ROW 1\nENDATA\n");
    defer mps.deinit();
    var m = try mps.solveLp(.{});
    defer m.deinit();
    try near(m.objective, 1);
    try std.testing.expect(m.verify(0));
}
test "canonical-only certificates never authenticate an altered source model" {
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0, ex.model.inf, -1);
        _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 1 }}, -ex.model.inf, 1);
        var s = try m.solveLp(.{});
        defer s.deinit();
        s.canonical.b[0] = 2;
        s.proof.x[0] = 2;
        s.x[0] = 2;
        s.proof.objective = -2;
        s.objective = -2;
        try std.testing.expect(s.verifyCanonical(0));
        try std.testing.expect(!s.verify(0));
    }
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0, ex.model.inf, 0);
        _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 1 }}, -ex.model.inf, 1);
        var s = try m.solveLp(.{});
        defer s.deinit();
        s.canonical.b[0] = -1;
        s.status = .infeasible;
        s.proof.status = .infeasible;
        g.free(s.proof.farkas);
        s.proof.farkas = try g.dupe(f64, &.{1});
        try std.testing.expect(s.verifyCanonical(0));
        try std.testing.expect(!s.verify(0));
    }
    {
        var m = ex.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0, ex.model.inf, -1);
        _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 1 }}, -ex.model.inf, 1);
        var s = try m.solveLp(.{});
        defer s.deinit();
        s.canonical.a[0] = 0;
        s.status = .unbounded;
        s.proof.status = .unbounded;
        s.proof.x[0] = 0;
        s.x[0] = 0;
        s.proof.y[0] = 0;
        s.y[0] = 0;
        s.rc[0] = -1;
        s.proof.rc[0] = -1;
        s.proof.objective = 0;
        s.objective = 0;
        g.free(s.proof.ray);
        s.proof.ray = try g.dupe(f64, &.{1});
        try std.testing.expect(s.verifyCanonical(0));
        try std.testing.expect(!s.verify(0));
    }
}
fn oomStableSource(a: std.mem.Allocator) !void {
    var m = ex.Model.init(a);
    defer m.deinit();
    _ = try m.addVar(0, ex.model.inf, 1);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1e16 }, .{ .variable = 0, .coefficient = 1 }, .{ .variable = 0, .coefficient = -1e16 } }, 1, ex.model.inf);
    var s = try m.solveLp(.{});
    defer s.deinit();
    try std.testing.expect(s.verify(0));
    var q = ex.Model.init(a);
    defer q.deinit();
    _ = try q.addVar(0, 1, 0);
    try q.setQuadratic(&.{ .{ .row = 0, .col = 0, .value = 1e16 }, .{ .row = 0, .col = 0, .value = 1 }, .{ .row = 0, .col = 0, .value = -1e16 } });
    var result = try q.solveQp(.{});
    defer result.deinit();
}
test "exhaustive OOM stable coalescing owned source and full verification" {
    try std.testing.checkAllAllocationFailures(g, oomStableSource, .{});
}
test "QP cannot report optimal with unrepresentable objective or nonfinite iterates" {
    for ([_]bool{ false, true }) |scaling| {
        var huge = ex.Model.init(g);
        defer huge.deinit();
        _ = try huge.addVar(1e308, 1e308, 2);
        try std.testing.expectError(error.NumericOverflow, huge.solveQp(.{ .scaling = scaling, .max_iterations = 10 }));
        var divergent = ex.Model.init(g);
        defer divergent.deinit();
        _ = try divergent.addVar(-ex.model.inf, ex.model.inf, 1e308);
        try std.testing.expectError(error.NumericOverflow, divergent.solveQp(.{ .scaling = scaling, .max_iterations = 10 }));
    }
}
test "an unbounded certificate cannot relax feasibility of its base point" {
    const p = ex.certificate.Problem{ .n = 1, .m = 1, .a = &.{0}, .b = &.{-1e-8}, .c = &.{-1} };
    try std.testing.expect(!ex.certificate.unbounded(p, &.{0}, &.{1}, 1e-7));
}

test "MILP audited exact cover boundary does not cut off the optimum" {
    var m = ex.Model.init(g);
    defer m.deinit();
    _ = try m.addBinary(0);
    m.variables.items[0].lower = 1;
    for (0..2) |_| _ = try m.addBinary(-1);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1e16 }, .{ .variable = 1, .coefficient = 3 }, .{ .variable = 2, .coefficient = 3 } }, -ex.model.inf, 10000000000000006);
    for ([_]bool{ false, true }) |cuts| for ([_]usize{ 1, 4 }) |threads| {
        var s = try m.solveMilp(.{ .cuts = cuts, .threads = threads, .pump_iterations = 0, .strong_candidates = 0 });
        defer s.deinit();
        try std.testing.expectEqual(.optimal, s.status);
        try std.testing.expectEqual(@as(f64, -2), s.objective);
        try std.testing.expectEqual(@as(f64, -2), s.best_bound);
        try std.testing.expectEqual(@as(usize, 0), s.cuts);
        try std.testing.expect(ex.milp.feasible(&m, s.x, 0, true));
    };
}

test "MILP feasibility uses exact rows and exact integer membership" {
    var m = ex.Model.init(g);
    defer m.deinit();
    for (0..3) |_| _ = try m.addBinary(0);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1e16 }, .{ .variable = 1, .coefficient = 3 }, .{ .variable = 2, .coefficient = 3 } }, -ex.model.inf, 10000000000000006);
    try std.testing.expect(ex.milp.feasible(&m, &.{ 1, 1, 1 }, 0, true));
    m.constraints.items[0].upper = 10000000000000004;
    try std.testing.expect(!ex.milp.feasible(&m, &.{ 1, 1, 1 }, 1e-7, true));
    try std.testing.expect(!ex.milp.feasible(&m, &.{ 0x1p-27, 0, 0 }, 1e-7, true));
    try std.testing.expect(!ex.milp.feasible(&m, &.{ 0, 0, 0 }, std.math.nan(f64), true));
    try std.testing.expect(!ex.milp.feasible(&m, &.{ 0, 0, 0 }, -1, true));
    var binary = ex.Model.init(g);
    defer binary.deinit();
    _ = try binary.addBinary(-1);
    binary.variables.items[0].upper = 2;
    try std.testing.expect(!ex.milp.feasible(&binary, &.{2}, 0, true));
    var s = try binary.solveMilp(.{ .cuts = false });
    defer s.deinit();
    try std.testing.expectEqual(.optimal, s.status);
    try std.testing.expectEqual(@as(f64, 1), s.x[0]);
}

test "MILP overflow cancellation never makes an infeasible integer point pass" {
    var m = ex.Model.init(g);
    defer m.deinit();
    _ = try m.addInteger(2, 2, 0);
    _ = try m.addInteger(0, 1, 1);
    _ = try m.addInteger(2, 2, 0);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1e308 }, .{ .variable = 1, .coefficient = 0x1p27 }, .{ .variable = 2, .coefficient = -1e308 } }, 1, ex.model.inf);
    try std.testing.expect(!ex.milp.feasible(&m, &.{ 2, 0, 2 }, 1e-7, true));
    try std.testing.expect(ex.milp.feasible(&m, &.{ 2, 1, 2 }, 0, true));
}

test "MILP audited objective cancellation rounds once" {
    var m = ex.Model.init(g);
    defer m.deinit();
    for ([_]f64{ 1e16, 1, -1e16 }) |cost| {
        const id = try m.addBinary(cost);
        m.variables.items[id].lower = 1;
    }
    for ([_]bool{ false, true }) |cuts| for ([_]usize{ 1, 4 }) |threads| {
        var s = try m.solveMilp(.{ .cuts = cuts, .threads = threads });
        defer s.deinit();
        try std.testing.expectEqual(.optimal, s.status);
        try std.testing.expectEqual(@as(f64, 1), s.objective);
        try std.testing.expectEqual(@as(f64, 1), s.best_bound);
    };
}

test "MILP fractional unbounded LP base does not prove integer unboundedness" {
    var m = ex.Model.init(g);
    defer m.deinit();
    _ = try m.addInteger(0, 1, 0);
    _ = try m.addVar(0, ex.model.inf, -1);
    _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 0x1p27 }}, 1, 1);
    for ([_]bool{ false, true }) |cuts| for ([_]usize{ 1, 4 }) |threads| {
        var s = try m.solveMilp(.{ .cuts = cuts, .threads = threads, .pump_iterations = 0, .strong_candidates = 0 });
        defer s.deinit();
        try std.testing.expectEqual(.infeasible, s.status);
        try std.testing.expectEqual(ex.model.inf, s.best_bound);
    };
}

test "MILP exact integer feasible unbounded base is still supported" {
    var m = ex.Model.init(g);
    defer m.deinit();
    _ = try m.addInteger(1, 1, 0);
    _ = try m.addVar(0, ex.model.inf, -1);
    _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 1 }}, 1, 1);
    for ([_]bool{ false, true }) |cuts| for ([_]usize{ 1, 4 }) |threads| {
        var s = try m.solveMilp(.{ .cuts = cuts, .threads = threads });
        defer s.deinit();
        try std.testing.expectEqual(.unbounded, s.status);
        try std.testing.expectEqual(-ex.model.inf, s.objective);
        try std.testing.expectEqual(-ex.model.inf, s.best_bound);
        try std.testing.expect(ex.milp.feasible(&m, s.x, 0, true));
    };
}

test "MILP node limit retains rigorous frontier bounds and hard node budget" {
    var m = ex.Model.init(g);
    defer m.deinit();
    _ = try m.addBinary(1);
    _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 1 }}, 0.5, ex.model.inf);
    var s = try m.solveMilp(.{ .cuts = false, .max_nodes = 1, .pump_iterations = 0, .strong_candidates = 0 });
    defer s.deinit();
    try std.testing.expectEqual(.node_limit, s.status);
    try std.testing.expectEqual(@as(usize, 1), s.nodes);
    try std.testing.expectEqual(@as(f64, 0.5), s.best_bound);
    try std.testing.expect(s.best_bound <= 1 and s.objective >= 1);
    var u = ex.Model.init(g);
    defer u.deinit();
    _ = try u.addInteger(0, 1, 0);
    _ = try u.addVar(0, ex.model.inf, -1);
    _ = try u.addConstraint(&.{.{ .variable = 0, .coefficient = 0x1p27 }}, 1, 1);
    var limited = try u.solveMilp(.{ .cuts = false, .max_nodes = 1 });
    defer limited.deinit();
    try std.testing.expectEqual(.node_limit, limited.status);
    try std.testing.expectEqual(-ex.model.inf, limited.best_bound);
}

test "MILP tiny negative integer cut coefficients preserve large-bound optimum" {
    var m = ex.Model.init(g);
    defer m.deinit();
    _ = try m.addInteger(0, 1, -1);
    _ = try m.addInteger(0, 0x1p41, 3 * 0x1p-43);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = -0x1p-42 } }, -ex.model.inf, 0.5);
    // x=1 needs z>=2^41 and costs-1/4; x=0,z=0 costs0.
    for ([_]bool{ false, true }) |cuts| for ([_]usize{ 1, 4 }) |threads| {
        var s = try m.solveMilp(.{ .cuts = cuts, .threads = threads, .pump_iterations = 0, .strong_candidates = 0 });
        defer s.deinit();
        try std.testing.expectEqual(.optimal, s.status);
        try std.testing.expectEqual(@as(f64, -0.25), s.objective);
        try std.testing.expectEqual(@as(f64, -0.25), s.best_bound);
        try std.testing.expect(ex.milp.feasible(&m, s.x, 0, true));
    };
}

test "MILP tiny mixed cut coefficients are not dropped" {
    var m = ex.Model.init(g);
    defer m.deinit();
    _ = try m.addInteger(0, 1, 1);
    _ = try m.addVar(0, 0x1p49, 3 * 0x1p-51);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = 0x1p-50 } }, 0.5, ex.model.inf);
    // x=0 requires y=2^49 and costs3/4; x=1,y=0 costs1.
    for ([_]bool{ false, true }) |cuts| for ([_]usize{ 1, 4 }) |threads| {
        var s = try m.solveMilp(.{ .cuts = cuts, .threads = threads, .pump_iterations = 0, .strong_candidates = 0 });
        defer s.deinit();
        try std.testing.expectEqual(.optimal, s.status);
        try std.testing.expectEqual(@as(f64, 0.75), s.objective);
        try std.testing.expectEqual(@as(f64, 0.75), s.best_bound);
        try std.testing.expect(ex.milp.feasible(&m, s.x, 0, true));
    };
}

test "MILP exact source MIR handles a subnormal integer row bound" {
    var m = ex.Model.init(g);
    defer m.deinit();
    _ = try m.addBinary(1);
    _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 1 }}, std.math.nextAfter(f64, 0, 1), ex.model.inf);
    var s = try m.solveMilp(.{ .cuts = true, .pump_iterations = 0, .strong_candidates = 0 });
    defer s.deinit();
    try std.testing.expectEqual(.optimal, s.status);
    try std.testing.expectEqual(@as(f64, 1), s.objective);
    try std.testing.expect(ex.milp.feasible(&m, s.x, 0, true));
}

test "MILP guarded cut rounding and source tableau identity reject tampering" {
    const cuts = @import("milp_cuts.zig");
    try std.testing.expectEqual(@as(f64, 0.5), cuts.gmiUpper(0.125, 0.25, true).?);
    var sum = ex.certificate.Sum{};
    sum.add(cuts.gmiUpper(0.5, 0.25, true).?, 3);
    sum.add(-2, 1);
    try std.testing.expect(sum.nonNegative());
    sum = .{};
    sum.add(cuts.mirLower(1.5, 0.25, true).?, 3);
    sum.add(-4, 1);
    try std.testing.expect(sum.nonPositive());
    sum = .{};
    sum.add(cuts.mirLower(-0.5, 0.25, false).?, 3);
    sum.add(2, 1);
    try std.testing.expect(sum.nonPositive());
    try std.testing.expect(cuts.gmiUpper(1, 1, true) == null);
    var m = ex.Model.init(g);
    defer m.deinit();
    _ = try m.addInteger(0, 1, 1);
    _ = try m.addVar(0, 1, 1);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = 2 } }, 0.5, ex.model.inf);
    var s = try m.solveLp(.{ .algorithm = .dictionary });
    defer s.deinit();
    try std.testing.expect(cuts.canonicalExact(&m, &s));
    const original = s.canonical.a[0];
    s.canonical.a[0] += 1;
    try std.testing.expect(!cuts.canonicalExact(&m, &s));
    s.canonical.a[0] = original;
    const weights = try g.alloc(f64, s.canonical.m);
    defer g.free(weights);
    var checked: bool = false;
    for (s.proof.basis.?.basic, 0..) |id, row| if (id >= 0 and id < s.canonical.n) {
        try std.testing.expect(cuts.tableauExact(&s, row, weights));
        const index = row * (s.canonical.n + 2) + s.canonical.n + 1;
        s.proof.basis.?.tableau[index] += 0.125;
        try std.testing.expect(!cuts.tableauExact(&s, row, weights));
        checked = true;
        break;
    };
    try std.testing.expect(checked);
}
