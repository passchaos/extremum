const std = @import("std");
const eg = @import("exact_gmi.zig");
const model = @import("model.zig");
const milp = @import("milp.zig");
const R = @import("rational_basis.zig").Rational;
const g = std.testing.allocator;
fn q(n: i128, d: i128) R {
    return R.init(n, d) catch unreachable;
}
fn knapsack(a: std.mem.Allocator) !model.Model {
    var m = model.Model.init(a);
    errdefer m.deinit();
    _ = try m.addInteger(0, 1, -1);
    _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 9 }}, -model.inf, 7);
    return m;
}
test "opt-in exact GMI recovers denominator-nine row and admits exact bytes" {
    var m = try knapsack(g);
    defer m.deinit();
    var lp = try m.solveLp(.{ .algorithm = .dictionary });
    defer lp.deinit();
    var c = try eg.context(g, &m, &lp);
    defer c.deinit();
    var stats = eg.Stats{};
    var proof = try eg.compile(&c, 0, .{}, &stats);
    defer proof.deinit();
    try std.testing.expect(try proof.verify(&c, &m));
    try std.testing.expectEqual(@as(usize, 1), proof.terms.len);
    try std.testing.expectEqual(@as(f64, -1), proof.terms[0].coefficient);
    try std.testing.expectEqual(@as(f64, 0), proof.lower);
    try std.testing.expect(try proof.row.lambda[0].eql(q(1, 9)));
    try std.testing.expect(try proof.row.projection.rhs.eql(q(7, 9)));
    var baseline = try m.solveMilp(.{});
    defer baseline.deinit();
    var exact = try m.solveMilp(.{ .exact_gmi = true });
    defer exact.deinit();
    try std.testing.expectEqual(@as(f64, 0), exact.objective);
    try std.testing.expectEqual(baseline.objective, exact.objective);
    try std.testing.expect(exact.exact_gmi_stats.admitted > 0);
    var revised = try m.solveMilp(.{ .cuts = false, .exact_gmi = true });
    defer revised.deinit();
    try std.testing.expectEqual(@as(f64, 0), revised.objective);
    try std.testing.expect(revised.exact_gmi_stats.admitted > 0);
    const added = try eg.separate(&m, &lp, 8, .{}, &stats);
    try std.testing.expectEqual(@as(usize, 1), added);
    try std.testing.expectEqual(@as(f64, -1), m.constraints.items[1].terms[0].coefficient);
    try std.testing.expectEqual(@as(f64, 0), m.constraints.items[1].lower);
}
fn oomZeroPrefix(a: std.mem.Allocator) !void {
    var m = model.Model.init(a);
    defer m.deinit();
    _ = try m.addVar(0, 1, 0);
    _ = try m.addInteger(0, 1, -1);
    _ = try m.addConstraint(&.{.{ .variable = 1, .coefficient = 9 }}, -model.inf, 7);
    var lp = try m.solveLp(.{ .algorithm = .dictionary });
    defer lp.deinit();
    var c = try eg.context(a, &m, &lp);
    defer c.deinit();
    var stats = eg.Stats{};
    var p = try eg.compile(&c, 1, .{}, &stats);
    defer p.deinit();
    try std.testing.expect(try p.verify(&c, &m));
    try std.testing.expectEqual(@as(usize, 1), p.terms.len);
    try std.testing.expectEqual(@as(usize, 1), p.terms[0].variable);
    try std.testing.expectEqual(@as(f64, -1), p.terms[0].coefficient);
    try std.testing.expectEqual(@as(f64, 0), p.lower);
    var s = try m.solveMilp(.{ .cuts = false, .exact_gmi = true });
    defer s.deinit();
    try std.testing.expectEqual(.optimal, s.status);
    try std.testing.expectEqual(@as(f64, 0), s.objective);
    try std.testing.expectEqual(@as(usize, 1), s.exact_gmi_stats.admitted);
}
test "exact GMI zero RHS and leading zero coefficients normalize with exhaustive OOM" {
    try std.testing.checkAllAllocationFailures(g, oomZeroPrefix, .{});
}
test "opt-in exact root GMI K8 improves the corrected source-safe baseline" {
    const N = milp.DagExtractionMilp.Enode;
    var nodes: [16]N = undefined;
    var children: [8][7]usize = undefined;
    for (0..8) |c| {
        var k: usize = 0;
        for (0..8) |d| if (d != c) {
            children[c][k] = d;
            k += 1;
        };
        nodes[2 * c] = .{ .eclass = c, .children = &.{}, .cost = if (c == 0) 20 else 1 };
        nodes[2 * c + 1] = .{ .eclass = c, .children = &children[c], .cost = 0.5 };
    }
    var m = try milp.DagExtractionMilp.encode(g, 8, &nodes, 0);
    defer m.deinit();
    var result = try m.solveMilp(.{ .exact_gmi = true, .strong_candidates = 2, .max_nodes = 20000 });
    defer result.deinit();
    try std.testing.expectEqual(.optimal, result.status);
    try std.testing.expectApproxEqAbs(@as(f64, 7.5), result.objective, 1e-7);
    try std.testing.expectApproxEqAbs(@as(f64, 7.5), result.best_bound, 1e-7);
    try std.testing.expect(result.exact_gmi_stats.admitted > 0);
    try std.testing.expect(result.nodes < 91);
}
const Wide = struct { n: i512, d: i512 = 1 };
fn wn(n: i512, d: i512) Wide {
    var a = if (n < 0) -n else n;
    var b = if (d < 0) -d else d;
    while (b != 0) {
        const r = @mod(a, b);
        a = b;
        b = r;
    }
    if (a == 0) a = 1;
    return .{ .n = if (d < 0) -@divExact(n, a) else @divExact(n, a), .d = if (d < 0) -@divExact(d, a) else @divExact(d, a) };
}
fn wr(a: R) Wide {
    return wn(a.num, a.den);
}
fn wa(a: Wide, b: Wide) Wide {
    if (a.n == 0) return b;
    if (b.n == 0) return a;
    return wn(a.n * b.d + b.n * a.d, a.d * b.d);
}
fn ws(a: Wide, b: Wide) Wide {
    return wa(a, .{ .n = -b.n, .d = b.d });
}
fn wm(a: Wide, b: Wide) Wide {
    if (a.n == 0 or b.n == 0) return .{ .n = 0 };
    return wn(a.n * b.n, a.d * b.d);
}
fn wd(a: Wide, b: Wide) Wide {
    return wn(a.n * b.d, a.d * b.n);
}
fn wf(a: Wide) Wide {
    return wn(@mod(a.n, a.d), a.d);
}
fn eqWide(a: R, b: Wide) !void {
    try std.testing.expect(@as(i512, a.num) * b.d == b.n * @as(i512, a.den));
}
fn fd(value: f64) Wide {
    const raw: u64 = @bitCast(value);
    const e: i32 = @intCast((raw >> 52) & 0x7ff);
    const m = (raw & 0xfffffffffffff) | (if (e == 0) @as(u64, 0) else @as(u64, 1) << 52);
    if (m == 0) return .{ .n = 0 };
    const exponent = if (e == 0) @as(i32, -1074) else e - 1075;
    const num: i512 = if (raw >> 63 != 0) -@as(i512, m) else m;
    return if (exponent >= 0) .{ .n = num << @as(u9, @intCast(exponent)) } else .{ .n = num, .d = @as(i512, 1) << @as(u9, @intCast(-exponent)) };
}
fn oracleGamma(a: Wide, b: Wide, integer: bool) Wide {
    const f = wf(b);
    const one = Wide{ .n = 1 };
    if (integer) {
        const t = wf(a);
        return if (t.n * f.d <= f.n * t.d) wd(t, f) else wd(ws(one, t), ws(one, f));
    }
    return if (a.n >= 0) wd(a, f) else wd(.{ .n = -a.n, .d = a.d }, ws(one, f));
}
fn checkOracle(c: *const eg.Context, p: *const eg.Proof) !void {
    const n = c.exact.problem.a.cols;
    const m = c.exact.problem.a.rows;
    var beta = Wide{ .n = 0 };
    for (c.exact.problem.b, p.row.lambda) |b, lambda| beta = wa(beta, wm(wr(b), wr(lambda)));
    try eqWide(p.row.projection.rhs, beta);
    for (0..n) |j| {
        var a = Wide{ .n = 0 };
        for (p.row.lambda, 0..) |lambda, i| a = wa(a, wm(wr(lambda), wr(c.exact.problem.a.get(i, j))));
        try eqWide(p.row.projection.coefficients[j], a);
    }
    for (c.basis) |id| {
        const actual = wr(p.row.projection.coefficients[id]);
        try std.testing.expect(actual.n == (if (id == p.row.target) actual.d else 0));
    }
    var rhs = Wide{ .n = 1 };
    for (0..n + m) |id| {
        const gamma = if (p.row.basis_inverse[id] != std.math.maxInt(usize)) Wide{ .n = 0 } else oracleGamma(wr(p.row.projection.coefficients[id]), wr(p.row.projection.rhs), id < n and c.integer[id]);
        try eqWide(p.gamma[id], gamma);
        if (id >= n) rhs = ws(rhs, wm(gamma, wr(c.exact.problem.b[id - n])));
    }
    for (0..n) |j| {
        var a = wr(p.gamma[j]);
        for (0..m) |i| a = ws(a, wm(wr(p.gamma[n + i]), wr(c.exact.problem.a.get(i, j))));
        try eqWide(p.source_coefficients[j], a);
        rhs = wa(rhs, wm(a, wr(c.shifts[j])));
        try eqWide(p.integer_coefficients[j], wm(a, wr(p.scale)));
    }
    try eqWide(p.source_rhs, rhs);
    try eqWide(p.integer_rhs, wm(rhs, wr(p.scale)));
    var cursor: usize = 0;
    for (p.integer_coefficients, 0..) |a, j| if (!a.isZero()) {
        try std.testing.expectEqual(j, p.terms[cursor].variable);
        const x = fd(p.terms[cursor].coefficient);
        try eqWide(a, x);
        cursor += 1;
    };
    try std.testing.expectEqual(cursor, p.terms.len);
    try eqWide(p.integer_rhs, fd(p.lower));
}
fn storedSatisfied(p: *const eg.Proof, x: []const Wide) bool {
    var lhs = Wide{ .n = 0 };
    for (p.terms) |t| lhs = wa(lhs, wm(fd(t.coefficient), x[t.variable]));
    const rhs = fd(p.lower);
    return lhs.n * rhs.d >= rhs.n * lhs.d;
}
fn sourceSatisfied(m: *const model.Model, x: []const Wide) bool {
    for (x, m.variables.items) |v, b| {
        if (std.math.isFinite(b.lower)) {
            const lo = fd(b.lower);
            if (v.n * lo.d < lo.n * v.d) return false;
        }
        if (std.math.isFinite(b.upper)) {
            const hi = fd(b.upper);
            if (v.n * hi.d > hi.n * v.d) return false;
        }
    }
    for (m.constraints.items) |r| {
        var sum = Wide{ .n = 0 };
        for (r.terms) |t| sum = wa(sum, wm(fd(t.coefficient), x[t.variable]));
        if (std.math.isFinite(r.lower)) {
            const b = fd(r.lower);
            if (sum.n * b.d < b.n * sum.d) return false;
        }
        if (std.math.isFinite(r.upper)) {
            const b = fd(r.upper);
            if (sum.n * b.d > b.n * sum.d) return false;
        }
    }
    return true;
}
test "exact GMI fraction and coefficient oracle includes negative RHS and coefficients" {
    for (0..11) |ai| for (1..6) |ad| for (0..11) |bi| for (2..7) |bd| for ([_]bool{ false, true }) |integer| {
        const a = q(@as(i128, @intCast(ai)) - 5, @intCast(ad));
        const b = q(@as(i128, @intCast(bi)) - 5, @intCast(bd));
        if (@mod(b.num, b.den) == 0) {
            try std.testing.expectError(error.IntegerRhs, eg.coefficient(a, b, integer));
            continue;
        }
        try eqWide(try eg.coefficient(a, b, integer), oracleGamma(wr(a), wr(b), integer));
    };
}
test "actual normalized cut with negative source lower and RHS preserves continuous vertices" {
    var m = model.Model.init(g);
    defer m.deinit();
    _ = try m.addInteger(-3, 3, -1);
    _ = try m.addVar(-4, 5, 0);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 2 }, .{ .variable = 1, .coefficient = 1 } }, -model.inf, -1);
    var lp = try m.solveLp(.{ .algorithm = .dictionary });
    defer lp.deinit();
    var c = try eg.context(g, &m, &lp);
    defer c.deinit();
    var stats = eg.Stats{};
    var proof = try eg.compile(&c, 0, .{}, &stats);
    defer proof.deinit();
    try checkOracle(&c, &proof);
    try std.testing.expectEqual(@as(f64, -1), proof.terms[0].coefficient);
    try std.testing.expectEqual(@as(f64, -1), proof.lower);
    for (0..7) |j| {
        const x = Wide{ .n = @as(i512, @intCast(j)) - 3 };
        const upper = wn(-1 - 2 * x.n, 1);
        for ([_]Wide{ .{ .n = -4 }, upper, .{ .n = 5 } }) |y| {
            const point = [_]Wide{ x, y };
            if (sourceSatisfied(&m, &point)) try std.testing.expect(storedSatisfied(&proof, &point));
        }
    }
    var solved = try m.solveMilp(.{ .exact_gmi = true });
    defer solved.deinit();
    try std.testing.expectEqual(@as(f64, -1), solved.objective);
}
test "continuous slacks cannot inherit integrality from integer source coefficients" {
    var m = model.Model.init(g);
    defer m.deinit();
    _ = try m.addInteger(0, model.inf, -1);
    _ = try m.addVar(0, model.inf, 0);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = -1 } }, -model.inf, 0);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = -3 }, .{ .variable = 1, .coefficient = 6 } }, -model.inf, 1);
    var lp = try m.solveLp(.{ .algorithm = .dictionary });
    defer lp.deinit();
    var c = try eg.context(g, &m, &lp);
    defer c.deinit();
    var stats = eg.Stats{};
    var proof = try eg.compile(&c, 0, .{}, &stats);
    defer proof.deinit();
    try checkOracle(&c, &proof);
    try std.testing.expect(try proof.row.lambda[0].eql(q(2, 1)));
    try std.testing.expect(try proof.gamma[2].eql(q(6, 1)));
    const point = [_]Wide{ .{ .n = 0 }, wn(1, 10) };
    try std.testing.expect(sourceSatisfied(&m, &point));
    try std.testing.expect(storedSatisfied(&proof, &point));
    // Incorrectly treating the first slack as integer drops gamma=6 to zero.
    const wrong = oracleGamma(wr(proof.row.lambda[0]), wr(proof.row.projection.rhs), true);
    try std.testing.expectEqual(@as(i512, 0), wrong.n);
    const slack2 = wn(2, 5);
    try std.testing.expect(slack2.n < slack2.d); // wrong cut s2>=1 excludes this feasible point.
}
test "negative exact slack coefficient admits a source cut checked at all small vertices" {
    var m = model.Model.init(g);
    defer m.deinit();
    _ = try m.addInteger(0, model.inf, -1);
    _ = try m.addVar(0, model.inf, -2);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = 1 } }, -model.inf, 1);
    _ = try m.addConstraint(&.{.{ .variable = 1, .coefficient = 9 }}, -model.inf, 7);
    var lp = try m.solveLp(.{ .algorithm = .dictionary });
    defer lp.deinit();
    var c = try eg.context(g, &m, &lp);
    defer c.deinit();
    var stats = eg.Stats{};
    var proof = try eg.compile(&c, 0, .{}, &stats);
    defer proof.deinit();
    try checkOracle(&c, &proof);
    try std.testing.expect(try proof.row.lambda[1].eql(q(-1, 9)));
    try std.testing.expectEqual(@as(f64, -7), proof.terms[0].coefficient);
    try std.testing.expectEqual(@as(f64, -9), proof.terms[1].coefficient);
    try std.testing.expectEqual(@as(f64, -7), proof.lower);
    for ([_]Wide{ .{ .n = 0 }, .{ .n = 1 } }) |x| for ([_]Wide{ .{ .n = 0 }, wn(7, 9), .{ .n = 1 } }) |y| {
        const point = [_]Wide{ x, y };
        if (sourceSatisfied(&m, &point)) try std.testing.expect(storedSatisfied(&proof, &point));
    };
}
test "extreme-scale normalized actual bytes retain the corrected cover optimum" {
    var m = model.Model.init(g);
    defer m.deinit();
    for (0..3) |_| {
        _ = try m.addBinary(-1);
    }
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1e16 }, .{ .variable = 1, .coefficient = 3 }, .{ .variable = 2, .coefficient = 3 } }, -model.inf, 1e16);
    var lp = try m.solveLp(.{ .algorithm = .dictionary });
    defer lp.deinit();
    var c = try eg.context(g, &m, &lp);
    defer c.deinit();
    var stats = eg.Stats{};
    var proof = try eg.compile(&c, 0, .{}, &stats);
    defer proof.deinit();
    try checkOracle(&c, &proof);
    try std.testing.expectEqual(@as(f64, -2), proof.terms[0].coefficient);
    try std.testing.expectEqual(@as(f64, -1), proof.terms[1].coefficient);
    try std.testing.expectEqual(@as(f64, -1), proof.terms[2].coefficient);
    try std.testing.expectEqual(@as(f64, -2), proof.lower);
    for (0..8) |mask| {
        var point: [3]Wide = undefined;
        for (&point, 0..) |*v, j| v.* = .{ .n = @intCast((mask >> @as(u3, @intCast(j))) & 1) };
        if (sourceSatisfied(&m, &point)) try std.testing.expect(storedSatisfied(&proof, &point));
    }
    var solved = try m.solveMilp(.{ .exact_gmi = true });
    defer solved.deinit();
    try std.testing.expectEqual(@as(f64, -2), solved.objective);
}
test "current epoch status basis and bounded orientations reject unsupported contexts" {
    var m = try knapsack(g);
    defer m.deinit();
    var lp = try m.solveLp(.{ .algorithm = .dictionary });
    defer lp.deinit();
    var c = try eg.context(g, &m, &lp);
    defer c.deinit();
    m.variables.items[0].upper = 0;
    try std.testing.expectError(error.StaleContext, eg.context(g, &m, &lp));
    try std.testing.expect(!c.matches(&m));
    m.variables.items[0].upper = 1;
    _ = try m.addConstraint(&.{}, -model.inf, 0);
    try std.testing.expectError(error.StaleContext, eg.context(g, &m, &lp));
    m.allocator.free(m.constraints.pop().?.terms);
    const canonical = lp.canonical.a[0];
    lp.canonical.a[0] += 1;
    try std.testing.expectError(error.UnsupportedCanonical, eg.context(g, &m, &lp));
    lp.canonical.a[0] = canonical;
    const signature = lp.proof.basis.?.signature;
    lp.proof.basis.?.signature ^= 1;
    try std.testing.expectError(error.StaleBasis, eg.context(g, &m, &lp));
    lp.proof.basis.?.signature = signature;
    const id = lp.proof.basis.?.basic[0];
    lp.proof.basis.?.basic[0] = @intCast(lp.canonical.n + lp.canonical.m);
    try std.testing.expectError(error.InvalidBasis, eg.context(g, &m, &lp));
    lp.proof.basis.?.basic[0] = id;
    lp.status = .iteration_limit;
    try std.testing.expectError(error.UnsupportedStatus, eg.context(g, &m, &lp));
    lp.status = .optimal;
    for ([_]bool{ false, true }) |free| {
        var unsupported = model.Model.init(g);
        defer unsupported.deinit();
        _ = try unsupported.addInteger(-model.inf, if (free) model.inf else 1, -1);
        _ = try unsupported.addConstraint(&.{.{ .variable = 0, .coefficient = 1 }}, -model.inf, 1);
        var s = try unsupported.solveLp(.{ .algorithm = .dictionary });
        defer s.deinit();
        try std.testing.expectError(error.UnsupportedCanonical, eg.context(g, &unsupported, &s));
    }
}
test "proof and stored source bytes cannot be altered or accepted stale" {
    var m = try knapsack(g);
    defer m.deinit();
    var lp = try m.solveLp(.{ .algorithm = .dictionary });
    defer lp.deinit();
    var c = try eg.context(g, &m, &lp);
    defer c.deinit();
    var stats = eg.Stats{};
    var p = try eg.compile(&c, 0, .{}, &stats);
    defer p.deinit();
    c.integer[0] = false;
    try std.testing.expect(!try p.verify(&c, &m));
    c.integer[0] = true;
    const gamma = p.gamma[1];
    p.gamma[1] = R.zero;
    try std.testing.expect(!try p.verify(&c, &m));
    p.gamma[1] = gamma;
    const scale = p.scale;
    p.scale = R.one;
    try std.testing.expect(!try p.verify(&c, &m));
    p.scale = scale;
    p.terms[0].coefficient = -2;
    try std.testing.expect(!try p.verify(&c, &m));
    p.terms[0].coefficient = -1;
    p.lower = 1;
    try std.testing.expect(!try p.verify(&c, &m));
    p.lower = 0;
    m.variables.items[0].upper = 0;
    try std.testing.expect(!try p.verify(&c, &m));
    m.variables.items[0].upper = 1;
    try std.testing.expect(try p.verify(&c, &m));
}
fn nonrepresentable(a: std.mem.Allocator) !model.Model {
    var m = model.Model.init(a);
    errdefer m.deinit();
    _ = try m.addInteger(0, model.inf, -1);
    _ = try m.addVar(0, model.inf, -2);
    _ = try m.addVar(0, model.inf, 0);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = 1 }, .{ .variable = 2, .coefficient = 0x1p53 + 2 } }, -model.inf, 1);
    _ = try m.addConstraint(&.{ .{ .variable = 1, .coefficient = 3 }, .{ .variable = 2, .coefficient = 0x1p55 } }, -model.inf, 1);
    return m;
}
test "nonrepresentable primitive coefficients and dyadic domain skip without approximate cuts" {
    var m = try nonrepresentable(g);
    defer m.deinit();
    var lp = try m.solveLp(.{ .algorithm = .dictionary });
    defer lp.deinit();
    var c = try eg.context(g, &m, &lp);
    defer c.deinit();
    var stats = eg.Stats{};
    try std.testing.expectError(error.InexactConversion, eg.compile(&c, 0, .{}, &stats));
    const count = m.constraints.items.len;
    try std.testing.expectEqual(@as(usize, 0), try eg.separate(&m, &lp, 8, .{}, &stats));
    try std.testing.expectEqual(count, m.constraints.items.len);
    try std.testing.expect(stats.rejected_float > 0);
    var tiny = model.Model.init(g);
    defer tiny.deinit();
    _ = try tiny.addInteger(0, 1, -1);
    _ = try tiny.addConstraint(&.{.{ .variable = 0, .coefficient = 1e-40 }}, -model.inf, 1e-40);
    var s = try tiny.solveLp(.{ .algorithm = .dictionary });
    defer s.deinit();
    var rejected = eg.Stats{};
    try std.testing.expectEqual(@as(usize, 0), try eg.separate(&tiny, &s, 8, .{}, &rejected));
    try std.testing.expect(rejected.rejected_domain > 0);
    var limited = eg.Stats{};
    var input = try knapsack(g);
    defer input.deinit();
    var l = try input.solveLp(.{ .algorithm = .dictionary });
    defer l.deinit();
    try std.testing.expectEqual(@as(usize, 0), try eg.separate(&input, &l, 8, .{ .max_structural = 0 }, &limited));
    try std.testing.expect(limited.rejected_domain > 0);
}
fn oom(a: std.mem.Allocator) !void {
    var m = try knapsack(a);
    defer m.deinit();
    var lp = try m.solveLp(.{ .algorithm = .dictionary });
    defer lp.deinit();
    var c = try eg.context(a, &m, &lp);
    defer c.deinit();
    var stats = eg.Stats{};
    var proof = try eg.compile(&c, 0, .{}, &stats);
    defer proof.deinit();
    try std.testing.expect(try proof.verify(&c, &m));
    _ = try eg.separate(&m, &lp, 8, .{}, &stats);
}
fn oomRoot(a: std.mem.Allocator) !void {
    var m = try knapsack(a);
    defer m.deinit();
    var s = try m.solveMilp(.{ .exact_gmi = true });
    defer s.deinit();
}
fn oomRejected(a: std.mem.Allocator) !void {
    var m = try nonrepresentable(a);
    defer m.deinit();
    var lp = try m.solveLp(.{ .algorithm = .dictionary });
    defer lp.deinit();
    var stats = eg.Stats{};
    try std.testing.expectEqual(@as(usize, 0), try eg.separate(&m, &lp, 8, .{}, &stats));
}
test "exhaustive OOM exact context recovery proof and admission" {
    try std.testing.checkAllAllocationFailures(g, oom, .{});
}
test "exhaustive OOM opt-in root integration" {
    try std.testing.checkAllAllocationFailures(g, oomRoot, .{});
}
test "exhaustive OOM rejected exact output cleanup" {
    try std.testing.checkAllAllocationFailures(g, oomRejected, .{});
}
fn k8(a: std.mem.Allocator) !model.Model {
    const N = milp.DagExtractionMilp.Enode;
    var nodes: [16]N = undefined;
    var children: [8][7]usize = undefined;
    for (0..8) |c| {
        var k: usize = 0;
        for (0..8) |d| if (d != c) {
            children[c][k] = d;
            k += 1;
        };
        nodes[2 * c] = .{ .eclass = c, .children = &.{}, .cost = if (c == 0) 20 else 1 };
        nodes[2 * c + 1] = .{ .eclass = c, .children = &children[c], .cost = 0.5 };
    }
    return milp.DagExtractionMilp.encode(a, 8, &nodes, 0);
}
fn integerFd(v: f64) !i128 {
    const x = fd(v);
    try std.testing.expect(@mod(x.n, x.d) == 0);
    return @intCast(@divExact(x.n, x.d));
}
fn vertexCheck(coeff: []const i128, rhs: []const i128, point: *const [32]i128) !void {
    for (rhs, 0..) |b, i| {
        var lhs: i128 = 0;
        for (point, 0..) |x, j| {
            const p = @mulWithOverflow(coeff[i * 32 + j], x);
            try std.testing.expect(p[1] == 0);
            const sum = @addWithOverflow(lhs, p[0]);
            try std.testing.expect(sum[1] == 0);
            lhs = sum[0];
        }
        try std.testing.expect(lhs >= b);
    }
}
test "K8 admitted float bytes preserve all feasible binary choices and level vertices" {
    var m = try k8(g);
    defer m.deinit();
    var lp = try m.solveLp(.{ .algorithm = .dictionary });
    defer lp.deinit();
    var c = try eg.context(g, &m, &lp);
    defer c.deinit();
    var proofs: std.ArrayList(eg.Proof) = .empty;
    defer {
        for (proofs.items) |*p| p.deinit();
        proofs.deinit(g);
    }
    var stats = eg.Stats{};
    for (c.basis) |id| {
        if (proofs.items.len == 8) break;
        if (id >= c.integer.len or !c.integer[id] or lp.x[id] == @round(lp.x[id])) continue;
        var p = eg.compile(&c, id, .{}, &stats) catch |err| {
            if (err == error.IntegerRhs or err == error.Overflow or err == error.InexactConversion) continue;
            return err;
        };
        var gap = @import("certificate.zig").Sum{};
        for (p.terms) |t| gap.add(t.coefficient, lp.x[t.variable]);
        gap.add(-p.lower, 1);
        if (!gap.negative or gap.zero()) {
            p.deinit();
            continue;
        }
        errdefer p.deinit();
        try checkOracle(&c, &p);
        try proofs.append(g, p);
    }
    try std.testing.expect(proofs.items.len > 0);
    const coefficients = try g.alloc(i128, proofs.items.len * 32);
    defer g.free(coefficients);
    @memset(coefficients, 0);
    const rhs = try g.alloc(i128, proofs.items.len);
    defer g.free(rhs);
    for (proofs.items, 0..) |p, i| {
        rhs[i] = try integerFd(p.lower);
        for (p.terms) |t| coefficients[i * 32 + t.variable] = try integerFd(t.coefficient);
    }
    var vertices: usize = 0;
    // Root leaf, arbitrary active-leaf subsets: levels span the entire box.
    for (0..128) |subset| for (0..256) |corner| {
        var point: [32]i128 = @splat(0);
        for (0..8) |j| {
            const active = j == 0 or (subset >> @as(u3, @intCast(j - 1))) & 1 != 0;
            point[2 * j] = if (active) 1 else 0;
            point[16 + j] = if (active) 1 else 0;
            point[24 + j] = if ((corner >> @as(u3, @intCast(j))) & 1 != 0) 8 else 0;
        }
        try vertexCheck(coefficients, rhs, &point);
        vertices += 1;
    };
    // One cyclic enode activates all classes and creates a level-star polytope.
    // Its vertices are parent=1/all children=0 and parent=8/children in {0,7}.
    for (0..8) |parent| for (0..129) |corner| {
        var point: [32]i128 = @splat(0);
        var child: usize = 0;
        for (0..8) |j| {
            point[2 * j] = if (j == parent) 0 else 1;
            point[2 * j + 1] = if (j == parent) 1 else 0;
            point[16 + j] = 1;
            if (j == parent) point[24 + j] = if (corner == 0) 1 else 8 else {
                point[24 + j] = if (corner != 0 and ((corner - 1) >> @as(u3, @intCast(child))) & 1 != 0) 7 else 0;
                child += 1;
            }
        }
        try vertexCheck(coefficients, rhs, &point);
        vertices += 1;
    };
    try std.testing.expectEqual(@as(usize, 33800), vertices);
    // Admit exactly the audited bytes, then verify the actual stored model rows.
    const initial = m.constraints.items.len;
    for (proofs.items) |p| _ = try m.addConstraint(p.terms, p.lower, model.inf);
    for (proofs.items, 0..) |p, i| try std.testing.expect(try p.verifyStored(&c, m.constraints.items[initial + i].terms, m.constraints.items[initial + i].lower));
}
test "225 shifted scalar LPs audit actual admitted cuts against all integer points" {
    var compiled: usize = 0;
    for (1..10) |a| for (0..25) |b| {
        var m = model.Model.init(g);
        defer m.deinit();
        _ = try m.addInteger(-3, 3, -1);
        _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = @floatFromInt(a) }}, -model.inf, @as(f64, @floatFromInt(@as(i32, @intCast(b)) - 12)) / 2);
        var lp = try m.solveLp(.{ .algorithm = .dictionary });
        defer lp.deinit();
        if (lp.status != .optimal) continue;
        var c = try eg.context(g, &m, &lp);
        defer c.deinit();
        var stats = eg.Stats{};
        var p = eg.compile(&c, 0, .{}, &stats) catch |err| {
            if (err == error.IntegerRhs or err == error.TargetNotBasic) continue;
            return err;
        };
        defer p.deinit();
        try checkOracle(&c, &p);
        compiled += 1;
        for (0..7) |i| {
            const point = [_]Wide{.{ .n = @as(i512, @intCast(i)) - 3 }};
            if (sourceSatisfied(&m, &point)) try std.testing.expect(storedSatisfied(&p, &point));
        }
    };
    try std.testing.expect(compiled > 100);
}
fn oomSingular(a: std.mem.Allocator) !void {
    var m = model.Model.init(a);
    defer m.deinit();
    _ = try m.addInteger(0, model.inf, -1);
    _ = try m.addVar(0, model.inf, 0);
    for (0..2) |_| {
        _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = 1 } }, -model.inf, 0.5);
    }
    var lp = try m.solveLp(.{ .algorithm = .dictionary });
    defer lp.deinit();
    lp.proof.basis.?.basic[0] = 0;
    lp.proof.basis.?.basic[1] = 1;
    var stats = eg.Stats{};
    try std.testing.expectEqual(@as(usize, 0), try eg.separate(&m, &lp, 8, .{}, &stats));
    try std.testing.expectEqual(@as(usize, 1), stats.rejected_basis);
    try std.testing.expectEqual(@as(usize, 2), m.constraints.items.len);
}
test "singular exact basis skips and exhaustively cleans context and recovery OOM" {
    try std.testing.checkAllAllocationFailures(g, oomSingular, .{});
}
test "proved shifted nonbasic integer tag strengthens an actual admitted source row" {
    var m = model.Model.init(g);
    defer m.deinit();
    _ = try m.addInteger(0, 2, -1);
    _ = try m.addInteger(-1, 1, 0);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 2 }, .{ .variable = 1, .coefficient = 3 } }, -model.inf, 0);
    var lp = try m.solveLp(.{ .algorithm = .dictionary });
    defer lp.deinit();
    var c = try eg.context(g, &m, &lp);
    defer c.deinit();
    var stats = eg.Stats{};
    var p = try eg.compile(&c, 0, .{}, &stats);
    defer p.deinit();
    try checkOracle(&c, &p);
    try std.testing.expect(try p.gamma[1].eql(R.one));
    try std.testing.expectEqual(@as(f64, -1), p.terms[0].coefficient);
    try std.testing.expectEqual(@as(f64, -1), p.terms[1].coefficient);
    try std.testing.expectEqual(@as(f64, 0), p.lower);
    for (0..3) |xi| for (0..3) |yi| {
        const point = [_]Wide{ .{ .n = @intCast(xi) }, .{ .n = @as(i512, @intCast(yi)) - 1 } };
        if (sourceSatisfied(&m, &point)) try std.testing.expect(storedSatisfied(&p, &point));
    };
    var solved = try m.solveMilp(.{ .cuts = false, .exact_gmi = true });
    defer solved.deinit();
    try std.testing.expectEqual(@as(f64, -1), solved.objective);
    try std.testing.expect(solved.exact_gmi_stats.admitted > 0);
}
fn oomShiftedOutput(a: std.mem.Allocator) !void {
    var m = model.Model.init(a);
    defer m.deinit();
    _ = try m.addInteger(0, model.inf, -1);
    _ = try m.addVar(0.1, model.inf, -20);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 0.25 }, .{ .variable = 1, .coefficient = 4 } }, -model.inf, 1.125);
    _ = try m.addConstraint(&.{.{ .variable = 1, .coefficient = 3 }}, -model.inf, 0.4);
    var lp = try m.solveLp(.{ .algorithm = .dictionary });
    defer lp.deinit();
    var c = try eg.context(a, &m, &lp);
    defer c.deinit();
    var stats = eg.Stats{};
    if (eg.compile(&c, 0, .{}, &stats)) |result| {
        var unexpected = result;
        unexpected.deinit();
        return error.UnexpectedExactOutput;
    } else |err| {
        if (err == error.OutOfMemory) return err;
        try std.testing.expect(err == error.InexactConversion);
    }
    try std.testing.expectEqual(@as(usize, 0), try eg.separate(&m, &lp, 8, .{}, &stats));
    try std.testing.expectEqual(@as(usize, 1), stats.rejected_float);
    try std.testing.expectEqual(@as(usize, 2), m.constraints.items.len);
}
test "exact source cut whose shifted RHS is nonrepresentable skips and cleans OOM" {
    try std.testing.checkAllAllocationFailures(g, oomShiftedOutput, .{});
}
fn epochClockCase(a: std.mem.Allocator, mutate_at: usize) !void {
    var m = model.Model.init(a);
    defer m.deinit();
    for (0..2) |j| {
        _ = try m.addInteger(0, 1, -1);
        _ = try m.addConstraint(&.{.{ .variable = j, .coefficient = 9 }}, -model.inf, 7);
    }
    var lp = try m.solveLp(.{ .algorithm = .dictionary });
    defer lp.deinit();
    const Observer = struct {
        source: *model.Model,
        at: usize,
        calls: usize = 0,
        fn now(raw: *anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.calls += 1;
            if (self.calls == self.at) self.source.constraints.items[0].upper = 9;
            return @intCast(self.calls);
        }
    };
    var observer = Observer{ .source = &m, .at = mutate_at };
    var stats = eg.Stats{};
    const added = eg.separate(&m, &lp, 8, .{ .clock = .{ .context = &observer, .now = Observer.now } }, &stats) catch |err| {
        // Allocation failure also leaves the entire two-cut batch uncommitted.
        try std.testing.expectEqual(@as(usize, 2), m.constraints.items.len);
        try std.testing.expectEqual(@as(usize, 0), stats.admitted);
        return err;
    };
    const mutated = mutate_at != 0 and observer.calls >= mutate_at;
    try std.testing.expectEqual(@as(usize, if (mutated) 0 else 2), added);
    try std.testing.expectEqual(@as(usize, if (mutated) 2 else 4), m.constraints.items.len);
    try std.testing.expectEqual(added, stats.admitted);
    if (mutated) {
        try std.testing.expect(stats.rejected_source > 0);
        try std.testing.expect(milp.feasible(&m, &.{ 1, 0 }, 0, true));
    } else {
        try std.testing.expectEqual(@as(usize, 14), observer.calls);
        try std.testing.expect(milp.feasible(&m, &.{ 0, 0 }, 0, true));
    }
}
test "exact GMI clock source drift aborts atomic multicut admission at every observation" {
    for (0..16) |at| try epochClockCase(g, at);
}
test "exact GMI atomic staging keeps source rows on every allocation failure" {
    try std.testing.checkAllAllocationFailures(g, epochClockCase, .{@as(usize, 0)});
    try std.testing.checkAllAllocationFailures(g, epochClockCase, .{@as(usize, 2)});
    try std.testing.checkAllAllocationFailures(g, epochClockCase, .{@as(usize, 14)});
}

fn neighborRegression(a: std.mem.Allocator, comptime id: usize) !void {
    var m = model.Model.init(a);
    defer m.deinit();
    switch (id) {
        45 => {
            _ = try m.addInteger(1, 4, -1);
            _ = try m.addInteger(-1, 2, -1);
            _ = try m.addVar(0, 5, 1);
            _ = try m.addVar(-1, 4, -2);
            _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = -4 }, .{ .variable = 1, .coefficient = -3 }, .{ .variable = 2, .coefficient = -0.25 }, .{ .variable = 3, .coefficient = 0.25 } }, -9.5, model.inf);
            _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = -4 }, .{ .variable = 1, .coefficient = -1.25 }, .{ .variable = 2, .coefficient = -0.75 }, .{ .variable = 3, .coefficient = 3 } }, -10.25, -7.25);
            _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = -0.5 }, .{ .variable = 1, .coefficient = -1.5 }, .{ .variable = 2, .coefficient = -0.75 }, .{ .variable = 3, .coefficient = -0.25 } }, -2.25, -1.25);
            m.objective_offset = -0.5;
        },
        63 => {
            _ = try m.addInteger(0, 3, -2);
            _ = try m.addInteger(0, 5, 1);
            _ = try m.addVar(0.25, 4.25, -2);
            _ = try m.addVar(1, 5, -0.5);
            _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1.5 }, .{ .variable = 1, .coefficient = -1 }, .{ .variable = 2, .coefficient = 5 }, .{ .variable = 3, .coefficient = 1 } }, 8.75, 8.75);
            _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = -1 }, .{ .variable = 1, .coefficient = 1.25 }, .{ .variable = 2, .coefficient = 3 } }, -model.inf, 5.5);
            _ = try m.addConstraint(&.{ .{ .variable = 1, .coefficient = -4 }, .{ .variable = 3, .coefficient = -0.25 } }, -model.inf, -3.75);
            _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 0.25 }, .{ .variable = 2, .coefficient = 0.5 }, .{ .variable = 3, .coefficient = -0.5 } }, -0.875, 0.625);
            _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 2 }, .{ .variable = 1, .coefficient = 1 }, .{ .variable = 2, .coefficient = -5 }, .{ .variable = 3, .coefficient = -1.5 } }, -7.25, -5.25);
            m.objective_offset = -0.5;
        },
        81 => {
            _ = try m.addInteger(-1, 4, -2);
            _ = try m.addInteger(-3, -1, 1);
            _ = try m.addVar(1.25, 4.25, 1);
            _ = try m.addVar(-2.5, -0.5, 0.25);
            _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = -1.5 }, .{ .variable = 1, .coefficient = -1.25 }, .{ .variable = 2, .coefficient = 5 } }, 13.25, 14.25);
            _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = -0.5 }, .{ .variable = 1, .coefficient = -0.75 }, .{ .variable = 2, .coefficient = -0.25 } }, 0.6875, 1.1875);
            _ = try m.addConstraint(&.{ .{ .variable = 1, .coefficient = -5 }, .{ .variable = 2, .coefficient = -4 }, .{ .variable = 3, .coefficient = 1 } }, -1.5, 0.5);
            m.objective_offset = 1;
        },
        else => unreachable,
    }
    const expected: f64 = switch (id) {
        45 => -331.0 / 78.0,
        63 => -5.125,
        81 => 0.525,
        else => unreachable,
    };
    for ([_]usize{ 1, 4 }) |threads| for ([_]bool{ false, true }) |cuts| {
        var sol = try m.solveMilp(.{ .threads = threads, .cuts = cuts, .exact_gmi = true, .max_nodes = 512, .strong_candidates = 2 });
        defer sol.deinit();
        try std.testing.expectEqual(.optimal, sol.status);
        try std.testing.expect(milp.feasible(&m, sol.x, 0, true));
        try std.testing.expectApproxEqAbs(expected, sol.objective, 1e-12);
        try std.testing.expect(sol.best_bound <= expected);
    };
}
test "exact GMI continuous-neighbor repair preserves strict source feasibility" {
    inline for (.{ 45, 63, 81 }) |id| try neighborRegression(g, id);
}

test "peak_payload_bytes accounts for staged rows even when a later proof hits no_violation" {
    // Two independent integer variables: var 0 has fractional LP value 7/9 (violated cut staged),
    // var 1 has fractional LP value 7/9 as well, then we perturb lp.x[1] slightly inside the cut
    // (still non-integer so compile runs, but no_violation triggers on var 1) to verify peak_payload_bytes
    // includes pending_bytes + pending.capacity * @sizeOf(model.Row) even on the no_violation path.
    var m = model.Model.init(g);
    defer m.deinit();
    _ = try m.addInteger(0, 1, -1);
    _ = try m.addInteger(0, 1, -1);
    _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 9 }}, -model.inf, 7);
    _ = try m.addConstraint(&.{.{ .variable = 1, .coefficient = 9 }}, -model.inf, 7);
    var lp = try m.solveLp(.{ .algorithm = .dictionary });
    defer lp.deinit();

    // First verify normal two-cut separation works, then construct a controlled no_violation on var 1:
    // The exact cut for var 1 is -x1 >= 0 (i.e. x1 <= 0). Setting lp.x[1] = -0.25 keeps lp.x[1] non-integer
    // (so separate compiles var 1's proof after staging var 0's cut), while -(-0.25) - 0 = +0.25 >= 0 (no_violation!).
    // Note: lp.x is NOT checked against lp.proof.x inside context() — only finiteness and length!
    lp.x[1] = -0.25;
    var c = try eg.context(g, &m, &lp);
    defer c.deinit();
    var p1_stats = eg.Stats{};
    var p1 = try eg.compile(&c, 1, .{}, &p1_stats);
    defer p1.deinit();
    const without_pending = c.payload() + p1.payload();

    var sep_stats = eg.Stats{};
    const added = try eg.separate(&m, &lp, 8, .{}, &sep_stats);
    try std.testing.expectEqual(@as(usize, 1), added);
    try std.testing.expectEqual(@as(usize, 1), sep_stats.no_violation);
    // Staged row 0 has 1 Term plus pending.capacity >= 1 Row entries, strictly larger than without_pending.
    try std.testing.expect(sep_stats.peak_payload_bytes >= without_pending + @sizeOf(model.Term) + @sizeOf(model.Row));
}

fn multiRoundTriangle(a: std.mem.Allocator) !model.Model {
    // Steep triangle: x0, x1 integer in [0, 4]:
    //   -14*x0 + 2*x1 <= 1
    //    14*x0 + 2*x1 <= 15
    // Only integer points: (0,0) and (1,0), so min -x1 has exact optimum 0.
    // Round 0 LP optimum: (0.5, 4) -> Round 1 exact GMI gives x1 <= 0.5 -> Round 2 gives x1 <= 0!
    var m = model.Model.init(a);
    errdefer m.deinit();
    _ = try m.addInteger(0, 4, 0);
    _ = try m.addInteger(0, 4, -1);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = -14 }, .{ .variable = 1, .coefficient = 2 } }, -model.inf, 1);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 14 }, .{ .variable = 1, .coefficient = 2 } }, -model.inf, 15);
    return m;
}

test "bounded multi-round root exact GMI tightens rank-2 triangle across multiple rounds" {
    var m = try multiRoundTriangle(g);
    defer m.deinit();

    var one_round = try m.solveMilp(.{ .cuts = false, .exact_gmi = true, .exact_gmi_max_rounds = 1, .pump_iterations = 0, .strong_candidates = 0 });
    defer one_round.deinit();
    try std.testing.expectEqual(.optimal, one_round.status);
    try std.testing.expectEqual(@as(f64, 0), one_round.objective);
    try std.testing.expect(milp.feasible(&m, one_round.x, 0, true));
    try std.testing.expectEqual(@as(usize, 1), one_round.exact_gmi_stats.rounds);
    try std.testing.expect(one_round.nodes > 1);

    for ([_]usize{ 1, 4 }) |threads| {
        var multi = try m.solveMilp(.{ .cuts = false, .threads = threads, .exact_gmi = true, .exact_gmi_max_rounds = 4, .exact_dual_bound = true, .pump_iterations = 0, .strong_candidates = 0 });
        defer multi.deinit();
        try std.testing.expectEqual(.optimal, multi.status);
        try std.testing.expectEqual(@as(f64, 0), multi.objective);
        try std.testing.expectEqual(@as(f64, 0), multi.best_bound);
        try std.testing.expect(milp.feasible(&m, multi.x, 0, true));
        try std.testing.expect(multi.exact_gmi_stats.rounds >= 2);
        try std.testing.expect(multi.exact_gmi_stats.rounds <= 4);
        try std.testing.expectEqual(@as(usize, 1), multi.nodes);
        try std.testing.expect(multi.exact_dual_stats.dual_certified > 0);
    }

    // Default-off mode leaves exact_gmi_stats and exact_dual_stats zeroed.
    var off = try m.solveMilp(.{ .cuts = false, .exact_gmi = false, .exact_gmi_max_rounds = 4, .exact_dual_bound = false, .pump_iterations = 0, .strong_candidates = 0 });
    defer off.deinit();
    try std.testing.expectEqual(.optimal, off.status);
    try std.testing.expectEqual(@as(usize, 0), off.exact_gmi_stats.rounds);
    try std.testing.expectEqual(@as(usize, 0), off.exact_gmi_stats.admitted);
    try std.testing.expectEqual(@as(usize, 0), off.exact_dual_stats.dual_certified);
}

test "multi-round root exact GMI stops cleanly on infeasibility and cut/time/node budgets" {
    // 1. Integer-infeasible polytope whose LP is initially feasible:
    //    x0, x1 integer in [0, 1]; 2*x0 + 2*x1 = 1 -> LP has (0.5, 0) feasible, integer set is EMPTY!
    var inf_m = model.Model.init(g);
    defer inf_m.deinit();
    _ = try inf_m.addBinary(0);
    _ = try inf_m.addBinary(0);
    _ = try inf_m.addConstraint(&.{ .{ .variable = 0, .coefficient = 2 }, .{ .variable = 1, .coefficient = 2 } }, 1, 1);
    var inf_sol = try inf_m.solveMilp(.{ .cuts = false, .exact_gmi = true, .exact_gmi_max_rounds = 4, .exact_dual_bound = true });
    defer inf_sol.deinit();
    try std.testing.expectEqual(.infeasible, inf_sol.status);
    try std.testing.expect(inf_sol.exact_gmi_stats.admitted > 0);
    try std.testing.expectEqual(@as(usize, 1), inf_sol.nodes);
    try std.testing.expect(inf_sol.exact_dual_stats.farkas_certified > 0);

    // 2. Cut budget stops multi-round cleanly.
    var tri = try multiRoundTriangle(g);
    defer tri.deinit();
    var cut_capped = try tri.solveMilp(.{ .cuts = false, .exact_gmi = true, .exact_gmi_max_rounds = 5, .exact_gmi_options = .{ .max_total_cuts = 1, .max_cuts_per_round = 1 }, .pump_iterations = 0, .strong_candidates = 0 });
    defer cut_capped.deinit();
    try std.testing.expectEqual(.optimal, cut_capped.status);
    try std.testing.expectEqual(@as(usize, 1), cut_capped.exact_gmi_stats.admitted);
    try std.testing.expect(cut_capped.exact_gmi_stats.stopped_budget > 0);

    // 3. Time budget stops multi-round cleanly using a synthetic deterministic clock.
    const TickClock = struct {
        ticks: i128 = 0,
        fn now(raw: *anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.ticks += 100;
            return self.ticks;
        }
    };
    var clk = TickClock{};
    var time_capped = try tri.solveMilp(.{
        .cuts = false,
        .exact_gmi = true,
        .exact_gmi_max_rounds = 5,
        .exact_gmi_options = .{ .clock = .{ .context = &clk, .now = TickClock.now }, .max_time_ns = 150 },
        .pump_iterations = 0,
        .strong_candidates = 0,
    });
    defer time_capped.deinit();
    try std.testing.expectEqual(.optimal, time_capped.status);
    try std.testing.expectEqual(@as(usize, 1), time_capped.exact_gmi_stats.rounds);
    try std.testing.expect(time_capped.exact_gmi_stats.stopped_budget > 0);

    // 4. Node budget stops multi-round cleanly.
    var node_capped = try tri.solveMilp(.{
        .cuts = false,
        .max_nodes = 1,
        .exact_gmi = true,
        .exact_gmi_max_rounds = 5,
        .pump_iterations = 0,
        .strong_candidates = 0,
    });
    defer node_capped.deinit();
    try std.testing.expectEqual(.node_limit, node_capped.status);
    try std.testing.expectEqual(@as(usize, 1), node_capped.exact_gmi_stats.rounds);
    try std.testing.expect(node_capped.exact_gmi_stats.stopped_budget > 0);
}

fn oomMultiRoundGmi(a: std.mem.Allocator) !void {
    var m = try multiRoundTriangle(a);
    defer m.deinit();
    var s = try m.solveMilp(.{ .cuts = false, .exact_gmi = true, .exact_gmi_max_rounds = 3, .exact_dual_bound = true, .pump_iterations = 0, .strong_candidates = 0 });
    defer s.deinit();
    try std.testing.expectEqual(.optimal, s.status);
    try std.testing.expectEqual(@as(f64, 0), s.objective);
    try std.testing.expectEqual(@as(usize, 1), s.nodes);
}

test "exhaustive OOM bounded multi-round root exact GMI with exact dual bound" {
    try std.testing.checkAllAllocationFailures(g, oomMultiRoundGmi, .{});
}
