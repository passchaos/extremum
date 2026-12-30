const std = @import("std");
const rd = @import("rational_dual.zig");
const rb = @import("rational_basis.zig");
const model = @import("model.zig");
const milp = @import("milp.zig");
const mps = @import("mps.zig");
const R = rb.Rational;
const g = std.testing.allocator;

fn q(n: i128, d: i128) R {
    return R.init(n, d) catch unreachable;
}

const Wide = struct { n: i512, d: i512 = 1 };

fn wn(n: i512, d: i512) Wide {
    var a = if (n < 0) -n else n;
    var b = if (d < 0) -d else d;
    while (b != 0) {
        const rem = @mod(a, b);
        a = b;
        b = rem;
    }
    if (a == 0) a = 1;
    return .{
        .n = if (d < 0) -@divExact(n, a) else @divExact(n, a),
        .d = if (d < 0) -@divExact(d, a) else @divExact(d, a),
    };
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

fn fd(value: f64) Wide {
    const raw: u64 = @bitCast(value);
    const e: i32 = @intCast((raw >> 52) & 0x7ff);
    const mant = (raw & 0xfffffffffffff) | (if (e == 0) @as(u64, 0) else @as(u64, 1) << 52);
    if (mant == 0) return .{ .n = 0 };
    const exponent = if (e == 0) @as(i32, -1074) else e - 1075;
    const num: i512 = if (raw >> 63 != 0) -@as(i512, mant) else mant;
    return if (exponent >= 0) .{ .n = num << @as(u9, @intCast(exponent)) } else .{ .n = num, .d = @as(i512, 1) << @as(u9, @intCast(-exponent)) };
}

fn wideLe(a: Wide, b: Wide) bool {
    return a.n * b.d <= b.n * a.d;
}

fn wideEq(a: R, b: Wide) !void {
    try std.testing.expect(@as(i512, a.num) * b.d == b.n * @as(i512, a.den));
}

fn oracleCheckDual(m: *const model.Model, d: *const rd.DualBound) !void {
    var bound = fd(m.objective_offset);
    for (m.constraints.items, d.y) |row, y_r| {
        if (y_r.num > 0) {
            try std.testing.expect(std.math.isFinite(row.lower));
            bound = wa(bound, wm(wr(y_r), fd(row.lower)));
        } else if (y_r.num < 0) {
            try std.testing.expect(std.math.isFinite(row.upper));
            bound = wa(bound, wm(wr(y_r), fd(row.upper)));
        }
    }
    for (m.variables.items, d.rc, 0..) |v, rc_j, j| {
        var expected = fd(v.cost);
        for (m.constraints.items, d.y) |row, y_r| {
            for (row.terms) |t| if (t.variable == j) {
                expected = ws(expected, wm(wr(y_r), fd(t.coefficient)));
            };
        }
        try wideEq(rc_j, expected);
        if (rc_j.num > 0) {
            try std.testing.expect(std.math.isFinite(v.lower));
            bound = wa(bound, wm(wr(rc_j), fd(v.lower)));
        } else if (rc_j.num < 0) {
            try std.testing.expect(std.math.isFinite(v.upper));
            bound = wa(bound, wm(wr(rc_j), fd(v.upper)));
        }
    }
    try wideEq(d.exact_bound, bound);
    // Outward binary64 check: lower_bound <= exact_bound < nextAfter(lower_bound, +inf) when inexact.
    try std.testing.expect(wideLe(fd(d.lower_bound), bound));
    if (d.sense == .minimize) {
        try wideEq(d.source_exact_bound, bound);
        try std.testing.expect(wideLe(fd(d.source_bound), bound));
    } else {
        const neg = Wide{ .n = -bound.n, .d = bound.d };
        try wideEq(d.source_exact_bound, neg);
        try std.testing.expect(wideLe(neg, fd(d.source_bound)));
    }
}

test "exact rational dual recovers non-dyadic 1/9 and 1/5 duals on unbounded variables" {
    // min -x s.t. 9x <= 7, x >= 0 (upper = +inf): optimal dual is -1/9, bound is -7/9.
    var m1 = model.Model.init(g);
    defer m1.deinit();
    _ = try m1.addVar(0, model.inf, -1);
    _ = try m1.addConstraint(&.{.{ .variable = 0, .coefficient = 9 }}, -model.inf, 7);

    for ([_]@import("simplex.zig").Algorithm{ .revised, .dictionary }) |alg| {
        var lp = try m1.solveLp(.{ .algorithm = alg });
        defer lp.deinit();
        var stats = rd.Stats{};
        var cert = try rd.certifyLp(g, &m1, &lp, .{}, &stats);
        defer cert.deinit();
        try std.testing.expect(try cert.verify(&m1));
        try oracleCheckDual(&m1, &cert);
        try std.testing.expect(try cert.y[0].eql(q(-1, 9)));
        try std.testing.expect(cert.rc[0].isZero());
        try std.testing.expect(try cert.exact_bound.eql(q(-7, 9)));
        try std.testing.expect(cert.lower_bound < -7.0 / 9.0 or wideLe(fd(cert.lower_bound), wn(-7, 9)));
        try std.testing.expectEqual(@as(usize, 1), stats.dual_certified);
        try std.testing.expectEqual(@as(usize, 1), stats.dual_from_basis);
    }

    // min z s.t. 5z >= 1, z >= 0 (upper = +inf): fl(1/5) > 1/5 breaks float dual bound!
    var m2 = model.Model.init(g);
    defer m2.deinit();
    _ = try m2.addVar(0, model.inf, 1);
    _ = try m2.addConstraint(&.{.{ .variable = 0, .coefficient = 5 }}, 1, model.inf);
    var lp2 = try m2.solveLp(.{});
    defer lp2.deinit();
    var c2 = try rd.certifyLp(g, &m2, &lp2, .{}, null);
    defer c2.deinit();
    try std.testing.expect(try c2.verify(&m2));
    try oracleCheckDual(&m2, &c2);
    try std.testing.expect(try c2.y[0].eql(q(1, 5)));
    try std.testing.expect(c2.rc[0].isZero());
    try std.testing.expect(try c2.exact_bound.eql(q(1, 5)));
    try std.testing.expect(c2.lower_bound < 0.2);
}

test "exact rational dual handles minimize and maximize senses with exact outward rounding" {
    // Maximize x + 2 with 3x <= 1, x >= 0 (parsed via LP parser).
    const lp_text =
        \\Maximize
        \\ obj: x + 2
        \\Subject To
        \\ c1: 3 x <= 1
        \\Bounds
        \\ x >= 0
        \\End
    ;
    var max_m = try mps.parseLp(g, lp_text);
    defer max_m.deinit();
    try std.testing.expectEqual(model.ObjectiveSense.maximize, max_m.objective_sense);
    var max_lp = try max_m.solveLp(.{});
    defer max_lp.deinit();
    var max_cert = try rd.certifyLp(g, &max_m, &max_lp, .{}, null);
    defer max_cert.deinit();
    try std.testing.expect(try max_cert.verify(&max_m));
    try oracleCheckDual(&max_m, &max_cert);
    // Normalized min objective is -x - 2 >= -7/3; source max objective is x + 2 <= 7/3.
    try std.testing.expect(try max_cert.exact_bound.eql(q(-7, 3)));
    try std.testing.expect(try max_cert.source_exact_bound.eql(q(7, 3)));
    try std.testing.expect(wideLe(fd(max_cert.lower_bound), wn(-7, 3)));
    try std.testing.expect(wideLe(wn(7, 3), fd(max_cert.source_bound)));
    // Tightness: moving outward bound inward by 1 ULP must strictly cross 7/3!
    const inward_max = std.math.nextAfter(f64, max_cert.source_bound, -model.inf);
    try std.testing.expect(!wideLe(wn(7, 3), fd(inward_max)));

    // Tampering sense or outward bound by 1 ULP must fail verify().
    max_cert.source_bound = inward_max;
    try std.testing.expect(!try max_cert.verify(&max_m));
    max_cert.source_bound = (try max_cert.source_exact_bound.bounds()).upper;
    max_cert.sense = .minimize;
    try std.testing.expect(!try max_cert.verify(&max_m));
    max_cert.sense = .maximize;
    try std.testing.expect(try max_cert.verify(&max_m));

    // Minimize x + 2 with 3x >= 1, x >= 0.
    const min_text =
        \\Minimize
        \\ obj: x + 2
        \\Subject To
        \\ c1: 3 x >= 1
        \\Bounds
        \\ x >= 0
        \\End
    ;
    var min_m = try mps.parseLp(g, min_text);
    defer min_m.deinit();
    var min_lp = try min_m.solveLp(.{});
    defer min_lp.deinit();
    var min_cert = try rd.certifyLp(g, &min_m, &min_lp, .{}, null);
    defer min_cert.deinit();
    try std.testing.expect(try min_cert.verify(&min_m));
    try oracleCheckDual(&min_m, &min_cert);
    try std.testing.expect(try min_cert.exact_bound.eql(q(7, 3)));
    try std.testing.expect(try min_cert.source_exact_bound.eql(q(7, 3)));
    try std.testing.expectEqual(min_cert.lower_bound, min_cert.source_bound);
    const inward_min = std.math.nextAfter(f64, min_cert.source_bound, model.inf);
    try std.testing.expect(!wideLe(fd(inward_min), wn(7, 3)));
}

test "exact rational dual supports free, upper-only, ranged, equality, empty, and box models" {
    // Mixed bounds: x0 free, x1 in (-inf, 4], x2 in [1, 3], x3 fixed = 2.
    var m = model.Model.init(g);
    defer m.deinit();
    _ = try m.addVar(-model.inf, model.inf, 3);
    _ = try m.addVar(-model.inf, 4, -2);
    _ = try m.addVar(1, 3, 5);
    _ = try m.addVar(2, 2, 1);
    m.objective_offset = 0.5;
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 3 }, .{ .variable = 1, .coefficient = 1 } }, 7, 7);
    _ = try m.addConstraint(&.{ .{ .variable = 1, .coefficient = 1 }, .{ .variable = 2, .coefficient = 2 } }, 2, 9);
    var lp = try m.solveLp(.{});
    defer lp.deinit();
    try std.testing.expectEqual(.optimal, lp.status);
    var cert = try rd.certifyLp(g, &m, &lp, .{}, null);
    defer cert.deinit();
    try std.testing.expect(try cert.verify(&m));
    try oracleCheckDual(&m, &cert);
    try std.testing.expectApproxEqAbs(lp.objective, cert.lower_bound, 1e-9);
    try std.testing.expect(cert.lower_bound <= lp.objective + 1e-12);

    // Direct certifyBasis matches certifyLp.
    const basis = try g.alloc(usize, lp.proof.basis.?.basic.len);
    defer g.free(basis);
    for (basis, lp.proof.basis.?.basic) |*dst, raw| dst.* = @intCast(raw);
    var by_basis = try rd.certifyBasis(g, &m, basis, .{}, null);
    defer by_basis.deinit();
    try std.testing.expect(try by_basis.verify(&m));
    try std.testing.expect(try by_basis.exact_bound.eql(cert.exact_bound));

    // Empty model (n=0, m=0).
    var empty = model.Model.init(g);
    defer empty.deinit();
    empty.objective_offset = 3.25;
    var empty_lp = try empty.solveLp(.{});
    defer empty_lp.deinit();
    var empty_cert = try rd.certifyLp(g, &empty, &empty_lp, .{}, null);
    defer empty_cert.deinit();
    try std.testing.expect(try empty_cert.verify(&empty));
    try std.testing.expect(try empty_cert.exact_bound.eql(q(13, 4)));

    // Box-only model (m=0, n=2).
    var box = model.Model.init(g);
    defer box.deinit();
    _ = try box.addVar(2, 5, 3);
    _ = try box.addVar(-1, 4, -2);
    var box_cert = try rd.certifyDual(g, &box, &.{}, .{}, null);
    defer box_cert.deinit();
    try std.testing.expect(try box_cert.verify(&box));
    // 3*2 + (-2)*4 = 6 - 8 = -2.
    try std.testing.expect(try box_cert.exact_bound.eql(q(-2, 1)));

    // Zero-variable model with constant constraints (n=0, m=1).
    var zero_var = model.Model.init(g);
    defer zero_var.deinit();
    _ = try zero_var.addConstraint(&.{}, -1, 1);
    var zv_cert = try rd.certifyDual(g, &zero_var, &.{R.zero}, .{}, null);
    defer zv_cert.deinit();
    try std.testing.expect(try zv_cert.verify(&zero_var));
    try std.testing.expect(zv_cert.exact_bound.isZero());
}

test "exact rational Farkas certifies linear, equality, bound, basis-row, and LP infeasibility" {
    // 1. Equality y^T A = 0, y^T b < 0 on free variables with non-dyadic multipliers.
    var eq_m = model.Model.init(g);
    defer eq_m.deinit();
    _ = try eq_m.addVar(-model.inf, model.inf, 0);
    _ = try eq_m.addVar(-model.inf, model.inf, 0);
    _ = try eq_m.addConstraint(&.{ .{ .variable = 0, .coefficient = 9 }, .{ .variable = 1, .coefficient = 3 } }, 1, 1);
    _ = try eq_m.addConstraint(&.{ .{ .variable = 0, .coefficient = 3 }, .{ .variable = 1, .coefficient = 1 } }, 1, 1);
    var eq_f = try rd.certifyFarkas(g, &eq_m, &.{ q(1, 9), q(-1, 3) }, .{}, null);
    defer eq_f.deinit();
    try std.testing.expect(try eq_f.verify(&eq_m));
    try std.testing.expect(eq_f.combined[0].isZero());
    try std.testing.expect(eq_f.combined[1].isZero());
    try std.testing.expect(try eq_f.contradiction.eql(q(-2, 9)));
    try std.testing.expect(eq_f.contradiction_upper < 0);

    // 2. Bound-weighted contradiction (y^T A != 0) on bounded variables.
    var bw_m = model.Model.init(g);
    defer bw_m.deinit();
    _ = try bw_m.addVar(2, 5, 1);
    _ = try bw_m.addConstraint(&.{.{ .variable = 0, .coefficient = 3 }}, -model.inf, 5);
    var bw_f = try rd.certifyFarkasF64(g, &bw_m, &.{1.0}, .{}, null);
    defer bw_f.deinit();
    try std.testing.expect(try bw_f.verify(&bw_m));
    try std.testing.expect(try bw_f.combined[0].eql(q(3, 1)));
    try std.testing.expect(try bw_f.contradiction.eql(q(-1, 1)));

    // 3. Direct inconsistent variable bounds l > u.
    var vb_m = model.Model.init(g);
    defer vb_m.deinit();
    _ = try vb_m.addVar(3.5, 2.25, 1);
    var vb_f = try rd.certifyBoundInfeasibility(g, &vb_m, .{}, null);
    defer vb_f.deinit();
    try std.testing.expectEqual(rd.FarkasKind.variable_bound, vb_f.kind);
    try std.testing.expect(try vb_f.verify(&vb_m));
    try std.testing.expect(try vb_f.contradiction.eql(q(-5, 4)));

    // 4. Direct inconsistent constraint bounds L > U.
    var cb_m = model.Model.init(g);
    defer cb_m.deinit();
    _ = try cb_m.addVar(0, 10, 1);
    _ = try cb_m.addConstraint(&.{.{ .variable = 0, .coefficient = 1 }}, 5, 4);
    var cb_f = try rd.certifyBoundInfeasibility(g, &cb_m, .{}, null);
    defer cb_f.deinit();
    try std.testing.expectEqual(rd.FarkasKind.constraint_bound, cb_f.kind);
    try std.testing.expect(try cb_f.verify(&cb_m));
    try std.testing.expect(try cb_f.contradiction.eql(q(-1, 1)));

    // 5. Basis-row Farkas recovery: BOTH structural target and slack target!
    // x0 >= 0, x1 >= 0; row 0: 9*x0 + x1 <= 2; row 1: -9*x0 - x1 <= -3 (i.e. 9*x0 + x1 >= 3).
    // Canonical: n=2, m=2; cols 0,1 structural, cols 2,3 slacks.
    // Basis {0, 3}: B = [[9, 0], [-9, 1]].
    // Row for basic slack col 3 (k=1): lambda = (1, 1) -> lambda*A = [0, 0], lambda*b = 2 - 3 = -1 < 0!
    // Basis {0, 1}: with row 0: 9*x0 <= 2, row 1: -9*x0 - 3*x1 <= -3? Better:
    // For structural target: x0 >= 0; row 0: 9*x0 <= -1 (basis {0}: lambda = 1/9, beta = -1/9 < 0, a_bar = [1]).
    var sr_m = model.Model.init(g);
    defer sr_m.deinit();
    _ = try sr_m.addVar(0, model.inf, 0);
    _ = try sr_m.addConstraint(&.{.{ .variable = 0, .coefficient = 9 }}, -model.inf, -1);
    var sr_f = try rd.certifyFarkasFromBasisRow(g, &sr_m, &.{0}, 0, .{}, null);
    defer sr_f.deinit();
    try std.testing.expect(try sr_f.verify(&sr_m));
    try std.testing.expect(try sr_f.y[0].eql(q(1, 9)));
    try std.testing.expect(try sr_f.contradiction.eql(q(-1, 9)));

    var sl_m = model.Model.init(g);
    defer sl_m.deinit();
    _ = try sl_m.addVar(0, model.inf, 0);
    _ = try sl_m.addVar(0, model.inf, 0);
    _ = try sl_m.addConstraint(&.{ .{ .variable = 0, .coefficient = 9 }, .{ .variable = 1, .coefficient = 1 } }, -model.inf, 2);
    _ = try sl_m.addConstraint(&.{ .{ .variable = 0, .coefficient = 9 }, .{ .variable = 1, .coefficient = 1 } }, 3, model.inf);
    // Canonical: row 0 is +9x0 + x1 <= 2 (slack 2), row 1 is -9x0 - x1 <= -3 (slack 3).
    // Basis = {0, 3}: basic structural 0, basic slack 3 (target_column = 3).
    var sl_f = try rd.certifyFarkasFromBasisRow(g, &sl_m, &.{ 0, 3 }, 3, .{}, null);
    defer sl_f.deinit();
    try std.testing.expect(try sl_f.verify(&sl_m));
    try std.testing.expect(try sl_f.contradiction.eql(q(-1, 1)));

    // 6. certifyInfeasibleLp on both revised and dictionary simplex (including examples/infeasible.lp pattern).
    for ([_]@import("simplex.zig").Algorithm{ .revised, .dictionary }) |alg| {
        var inf_lp = try sl_m.solveLp(.{ .algorithm = alg });
        defer inf_lp.deinit();
        try std.testing.expectEqual(.infeasible, inf_lp.status);
        var stats = rd.Stats{};
        var inf_cert = try rd.certifyInfeasibleLp(g, &sl_m, &inf_lp, .{}, &stats);
        defer inf_cert.deinit();
        try std.testing.expect(try inf_cert.verify(&sl_m));
        try std.testing.expectEqual(@as(usize, 1), stats.farkas_certified);
    }
}

test "negative controls reject forged duals, overflow, unbounded rc, nonlinear, and tampered certs" {
    var m = model.Model.init(g);
    defer m.deinit();
    _ = try m.addVar(0, model.inf, 1);
    _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 2 }}, -model.inf, 5);

    // 1. Forged wrong-sign dual on upper-only constraint.
    try std.testing.expectError(error.InvalidDualSign, rd.certifyDual(g, &m, &.{R.one}, .{}, null));
    // 2. Unbounded reduced cost: y = 0 gives rc = 1 >= 0 (valid, lower = 0);
    //    change cost to -1 with y = 0 -> rc = -1 < 0 on upper = +inf -> UnboundedReducedCost!
    m.variables.items[0].cost = -1;
    try std.testing.expectError(error.UnboundedReducedCost, rd.certifyDual(g, &m, &.{R.zero}, .{}, null));
    //    with y = -1/2 -> rc = 0 (valid, bound = -5/2)!
    var valid_dual = try rd.certifyDual(g, &m, &.{q(-1, 2)}, .{}, null);
    defer valid_dual.deinit();
    try std.testing.expect(try valid_dual.verify(&m));

    // 3. Tampering DualBound fields fails verify().
    const saved_y = valid_dual.y[0];
    valid_dual.y[0] = R.zero;
    try std.testing.expect(!try valid_dual.verify(&m));
    valid_dual.y[0] = saved_y;
    valid_dual.rc[0] = R.one;
    try std.testing.expect(!try valid_dual.verify(&m));
    valid_dual.rc[0] = R.zero;
    valid_dual.exact_bound = q(-2, 1);
    try std.testing.expect(!try valid_dual.verify(&m));
    valid_dual.exact_bound = q(-5, 2);
    valid_dual.lower_bound = -2.0;
    try std.testing.expect(!try valid_dual.verify(&m));
    valid_dual.lower_bound = -2.5;
    try std.testing.expect(try valid_dual.verify(&m));

    // 4. Forged Farkas on feasible model fails closed.
    try std.testing.expectError(error.NoContradiction, rd.certifyFarkas(g, &m, &.{R.one}, .{}, null));
    try std.testing.expectError(error.InvalidDualSign, rd.certifyFarkas(g, &m, &.{q(-1, 1)}, .{}, null));
    try std.testing.expectError(error.NoContradiction, rd.certifyBoundInfeasibility(g, &m, .{}, null));

    // 5. Invalid Rational and i128 overflow fail closed.
    try std.testing.expectError(error.InvalidRational, rd.certifyDual(g, &m, &.{.{ .num = 1, .den = 0 }}, .{}, null));
    try std.testing.expectError(error.InvalidRational, rd.certifyDual(g, &m, &.{.{ .num = std.math.minInt(i128), .den = 1 }}, .{}, null));
    try std.testing.expectError(error.Overflow, rd.certifyDual(g, &m, &.{.{ .num = -std.math.maxInt(i128), .den = 1 }}, .{}, null));
    try std.testing.expectError(error.UnrepresentableDyadic, rd.certifyDualF64(g, &m, &.{1e-40}, .{}, null));
    try std.testing.expectError(error.NonFinite, rd.certifyDualF64(g, &m, &.{std.math.nan(f64)}, .{}, null));
    try std.testing.expectError(error.NonFinite, rd.certifyDualF64(g, &m, &.{model.inf}, .{}, null));

    // 6. Dimension limit & singular basis.
    try std.testing.expectError(error.DimensionLimit, rd.certifyBasis(g, &m, &.{0}, .{ .max_structural = 0 }, null));
    var sing = model.Model.init(g);
    defer sing.deinit();
    _ = try sing.addVar(0, model.inf, -1);
    _ = try sing.addVar(0, model.inf, -1);
    _ = try sing.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = 1 } }, -model.inf, 1);
    _ = try sing.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = 1 } }, -model.inf, 2);
    try std.testing.expectError(error.SingularBasis, rd.certifyBasis(g, &sing, &.{ 0, 1 }, .{}, null));

    // 7. Unbounded LP fails closed on both certifyLp and certifyInfeasibleLp.
    var unb = model.Model.init(g);
    defer unb.deinit();
    _ = try unb.addVar(0, model.inf, -1);
    var unb_lp = try unb.solveLp(.{});
    defer unb_lp.deinit();
    try std.testing.expectEqual(.unbounded, unb_lp.status);
    try std.testing.expectError(error.UnsupportedStatus, rd.certifyLp(g, &unb, &unb_lp, .{}, null));
    try std.testing.expectError(error.UnsupportedStatus, rd.certifyInfeasibleLp(g, &unb, &unb_lp, .{}, null));

    // 8. Nonlinear (quadratic & SOC) models rejected before AND after certification!
    var quad = try m.clone(g);
    defer quad.deinit();
    try quad.setQuadratic(&.{.{ .row = 0, .col = 0, .value = 2 }});
    try std.testing.expectError(error.NotLinear, rd.certifyDual(g, &quad, &.{q(-1, 2)}, .{}, null));
    try std.testing.expectError(error.NotLinear, rd.certifyFarkas(g, &quad, &.{R.one}, .{}, null));
    try std.testing.expect(!try valid_dual.verify(&quad));

    var conic = model.Model.init(g);
    defer conic.deinit();
    _ = try conic.addVar(0, 1, 0);
    _ = try conic.addVar(0, 1, 0);
    _ = try conic.addVar(0, 1, 0);
    var pre_cone = try rd.certifyDual(g, &conic, &.{}, .{}, null);
    defer pre_cone.deinit();
    try std.testing.expect(try pre_cone.verify(&conic));
    try conic.addSecondOrderCone(0, 1, 2, 1);
    try std.testing.expect(!try pre_cone.verify(&conic));
    try std.testing.expectError(error.NotLinear, rd.certifyDual(g, &conic, &.{}, .{}, null));

    // 9. Stale LP context & tampered basis signature rejected fail-closed.
    var lp = try m.solveLp(.{});
    defer lp.deinit();
    lp.proof.basis.?.signature ^= 1;
    try std.testing.expectError(error.StaleBasis, rd.certifyLp(g, &m, &lp, .{}, null));
    lp.proof.basis.?.signature ^= 1;
    m.variables.items[0].cost = -2;
    try std.testing.expectError(error.StaleContext, rd.certifyLp(g, &m, &lp, .{}, null));
    try std.testing.expect(!try valid_dual.verify(&m));
}

const MutationKind = enum {
    var_lower,
    var_upper,
    var_cost,
    var_kind,
    row_lower,
    row_upper,
    row_coeff,
    row_add,
    obj_offset,
    obj_sense,
    add_quad,
    add_cone,
};

fn runClockMutationCase(kind: MutationKind, mutate_at: usize, farkas_mode: bool) !void {
    var m = model.Model.init(g);
    defer m.deinit();
    _ = try m.addVar(0, 5, -1);
    _ = try m.addVar(0, 5, 0);
    _ = try m.addVar(0, 5, 0);
    if (farkas_mode) {
        _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 2 }}, -model.inf, 1);
        _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 2 }}, 3, model.inf);
    } else {
        _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 3 }}, -model.inf, 2);
    }

    const Observer = struct {
        target: *model.Model,
        kind: MutationKind,
        at: usize,
        calls: usize = 0,
        fn now(raw: *anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.calls += 1;
            if (self.calls == self.at) {
                switch (self.kind) {
                    .var_lower => self.target.variables.items[0].lower = 0.5,
                    .var_upper => self.target.variables.items[0].upper = 4,
                    .var_cost => self.target.variables.items[0].cost = -2,
                    .var_kind => self.target.variables.items[0].kind = .integer,
                    .row_lower => self.target.constraints.items[0].lower = -10,
                    .row_upper => self.target.constraints.items[0].upper = 10,
                    .row_coeff => self.target.constraints.items[0].terms[0].coefficient = 4,
                    .row_add => _ = self.target.addConstraint(&.{.{ .variable = 0, .coefficient = 1 }}, -model.inf, 5) catch {},
                    .obj_offset => self.target.objective_offset = 1,
                    .obj_sense => self.target.objective_sense = .maximize,
                    .add_quad => self.target.setQuadratic(&.{.{ .row = 0, .col = 0, .value = 2 }}) catch {},
                    .add_cone => self.target.addSecondOrderCone(0, 1, 2, 1) catch {},
                }
            }
            return @intCast(self.calls * 10);
        }
    };
    var obs = Observer{ .target = &m, .kind = kind, .at = mutate_at };
    const opts = rd.Options{ .clock = .{ .context = &obs, .now = Observer.now } };
    var stats = rd.Stats{};

    if (farkas_mode) {
        const res = rd.certifyFarkas(g, &m, &.{ R.one, q(-1, 1) }, opts, &stats);
        if (mutate_at != 0) {
            try std.testing.expectError(error.SourceMutated, res);
            try std.testing.expectEqual(@as(usize, 0), stats.farkas_certified);
            try std.testing.expect(stats.rejected_source > 0);
        } else {
            var cert = try res;
            defer cert.deinit();
            try std.testing.expect(try cert.verify(&m));
            try std.testing.expectEqual(@as(usize, 2), obs.calls);
        }
    } else {
        const res = rd.certifyDual(g, &m, &.{q(-1, 3)}, opts, &stats);
        if (mutate_at != 0) {
            try std.testing.expectError(error.SourceMutated, res);
            try std.testing.expectEqual(@as(usize, 0), stats.dual_certified);
            try std.testing.expect(stats.rejected_source > 0);
        } else {
            var cert = try res;
            defer cert.deinit();
            try std.testing.expect(try cert.verify(&m));
            try std.testing.expectEqual(@as(usize, 2), obs.calls);
        }
    }
}

test "Clock.now source mutation fails closed across all 12 mutation classes and observation points" {
    inline for (std.meta.fields(MutationKind)) |field| {
        const kind: MutationKind = @enumFromInt(field.value);
        for ([_]bool{ false, true }) |farkas_mode| {
            for ([_]usize{ 0, 1, 2 }) |at| {
                try runClockMutationCase(kind, at, farkas_mode);
            }
        }
    }
}

fn oomDualAllPaths(a: std.mem.Allocator) !void {
    var m = model.Model.init(a);
    defer m.deinit();
    _ = try m.addVar(0, model.inf, -1);
    _ = try m.addVar(-model.inf, 3, 2);
    _ = try m.addVar(-model.inf, model.inf, 1);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 9 }, .{ .variable = 2, .coefficient = 1 } }, -model.inf, 7);
    _ = try m.addConstraint(&.{ .{ .variable = 1, .coefficient = 1 }, .{ .variable = 2, .coefficient = 1 } }, 2, 2);

    var lp = try m.solveLp(.{});
    defer lp.deinit();

    var stats = rd.Stats{};
    var c1 = try rd.certifyLp(a, &m, &lp, .{}, &stats);
    defer c1.deinit();
    try std.testing.expect(try c1.verify(&m));

    var c2 = try rd.certifyDual(a, &m, c1.y, .{}, &stats);
    defer c2.deinit();
    try std.testing.expect(try c2.verify(&m));

    const y_f64 = [_]f64{ -0.125, 1.0 };
    if (rd.certifyDualF64(a, &m, &y_f64, .{}, &stats)) |*c3_const| {
        var c3 = c3_const.*;
        c3.deinit();
    } else |err| {
        if (err == error.OutOfMemory) return err;
    }

    const basis = try a.alloc(usize, lp.proof.basis.?.basic.len);
    defer a.free(basis);
    for (basis, lp.proof.basis.?.basic) |*dst, raw| dst.* = @intCast(raw);
    var c4 = try rd.certifyBasis(a, &m, basis, .{}, &stats);
    defer c4.deinit();
    try std.testing.expect(try c4.verify(&m));
}

fn oomFarkasAllPaths(a: std.mem.Allocator) !void {
    var m = model.Model.init(a);
    defer m.deinit();
    _ = try m.addVar(0, model.inf, 0);
    _ = try m.addVar(0, model.inf, 0);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 9 }, .{ .variable = 1, .coefficient = 1 } }, -model.inf, 2);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 9 }, .{ .variable = 1, .coefficient = 1 } }, 3, model.inf);

    var lp = try m.solveLp(.{});
    defer lp.deinit();

    var stats = rd.Stats{};
    var f1 = try rd.certifyInfeasibleLp(a, &m, &lp, .{}, &stats);
    defer f1.deinit();
    try std.testing.expect(try f1.verify(&m));

    var f2 = try rd.certifyFarkas(a, &m, &.{ R.one, q(-1, 1) }, .{}, &stats);
    defer f2.deinit();
    try std.testing.expect(try f2.verify(&m));

    var f3 = try rd.certifyFarkasF64(a, &m, &.{ 1.0, -1.0 }, .{}, &stats);
    defer f3.deinit();
    try std.testing.expect(try f3.verify(&m));

    var f4 = try rd.certifyFarkasFromBasisRow(a, &m, &.{ 0, 3 }, 3, .{}, &stats);
    defer f4.deinit();
    try std.testing.expect(try f4.verify(&m));

    var vb = model.Model.init(a);
    defer vb.deinit();
    _ = try vb.addVar(2, 1, 0);
    var f5 = try rd.certifyBoundInfeasibility(a, &vb, .{}, &stats);
    defer f5.deinit();
    try std.testing.expect(try f5.verify(&vb));
}

test "exhaustive OOM exact rational dual bound certification" {
    try std.testing.checkAllAllocationFailures(g, oomDualAllPaths, .{});
}

test "exhaustive OOM exact rational Farkas certification" {
    try std.testing.checkAllAllocationFailures(g, oomFarkasAllPaths, .{});
}

test "MILP exact_dual_bound recovers UncertifiedRelaxationBound and IntegralRelaxationNumericalFailure" {
    // Case 1: min z + 2*x s.t. 5*z >= 1, x in {0, 1}, z >= 0 (upper = +inf).
    // Floating lp.y = fl(1/5) > 1/5 makes residual < 0 on unbounded z -> float bound = -inf -> UncertifiedRelaxationBound!
    var m1 = model.Model.init(g);
    defer m1.deinit();
    _ = try m1.addBinary(2);
    _ = try m1.addVar(0, model.inf, 1);
    _ = try m1.addConstraint(&.{.{ .variable = 1, .coefficient = 5 }}, 1, model.inf);

    try std.testing.expectError(error.UncertifiedRelaxationBound, m1.solveMilp(.{ .cuts = false, .exact_dual_bound = false }));
    for ([_]usize{ 1, 4 }) |threads| {
        var s1 = try m1.solveMilp(.{ .cuts = false, .threads = threads, .exact_dual_bound = true });
        defer s1.deinit();
        try std.testing.expectEqual(.optimal, s1.status);
        try std.testing.expect(milp.feasible(&m1, s1.x, 0, true));
        try std.testing.expectApproxEqAbs(@as(f64, 0.2), s1.objective, 1e-12);
        try std.testing.expect(s1.best_bound <= 0.2 and s1.best_bound >= 0.1999999);
        try std.testing.expect(s1.exact_dual_stats.dual_certified > 0);
    }

    // Case 2: IntegralRelaxationNumericalFailure recovery via exact dual bound pruning!
    // x in {0, 1}, z >= 0 (upper = +inf):
    //   min -10*x + 20*z
    //   s.t. 3*z + x = 1
    //        x <= 1 (x = 1 => z = 0, exact feasible, obj = -10;
    //                x = 0 => 3*z = 1, no exact f64 z, true obj = +20/3 > -10!)
    // Add a fractional root LP constraint so branching occurs:
    //   2*x - 6*z <= 1 => wait: if 3*z + x = 1, at x=0.5, z=1/6.
    //   Even better: x in {0, 1}, w in {0, 1}, z >= 0 (u=+inf):
    //   min -x + 3*z  s.t.  5*z + 5*x >= 1,  3*z - 3*(1-x) = 0?
    //   Simpler: x in {0, 1}, z >= 0 (u = +inf):
    //   min -2*x + 15*z  s.t.  3*z + 3*x = 1 (wait: at x=1, z=-2/3 infeasible!).
    //   Instead: x in {0, 1}, y in {0, 1}, z >= 0 (u=+inf):
    //     min -10*x + 15*z + y
    //     s.t. 3*z + x >= 1,  3*z + x <= 1 (so 3*z = 1 - x!),
    //          2*x + y <= 2.5 (makes root LP fractional x=1, y=0.5 -> branches on y;
    //          or 2*x + 2*y <= 3 -> root LP puts x=1, y=0.5? Wait, make root LP choose x=0.5:
    //          min -5*x + 5*z, s.t. 3*z + x = 1 => at x=0, z=1/3, obj=5/3; at x=1, z=0, obj=-5.
    //          Add 2*x + 2*w <= 3, cost(w) = -4 => root LP: x=0.5? No, x=1, w=0.5.
    //          To force branch x=0 to be created: put x = 0.5 at root via 2*x <= 1? No, x=1 must be feasible!
    //          Use 2*x - 2*w <= 1, w in {0,1}, cost(w) = 10 -> root LP sets x=0.5, w=0 (obj = -2.5 + 5/6 = -5/3)!
    //          Branching on x creates:
    //            left (x=0): 3*z = 1 (NO exact f64 solution! obj = 5/3, optimal dual y = 5/3, fl(5/3) > 5/3 => float bound = -inf!)
    //            right (x=1): w=1, z=0 (EXACT feasible! obj = -5 + 10 = +5? Wait: we want right obj < left obj!)
    //            Set cost(w) = 2, cost(x) = -2, cost(z) = 15:
    //              root LP (x=0.5, w=0, z=1/6): obj = -1 + 2.5 = 1.5
    //              left (x=0, w=0, z=1/3): true obj = 5, dual y = 15/3 = 5 (integer -> make coeff 7: 7*z + 7*x? No, 7*z + x = 1 -> y = 15/7, fl(15/7) > 15/7? Let's use 5*z + x = 1? Wait 1/5 has NO exact f64 AND fl(1/5) > 1/5 AND dual 15/5=3 is int; use cost(z) = 11 -> dual 11/5 = 2.2, fl(2.2) > 2.2!).
    //              CHECK 5*z + x = 1, cost(z) = 11, cost(x) = -2, cost(w) = 1, 2*x - 2*w <= 1!
    //              - x=0, w=0: 5*z = 1 (1/5 is NOT exact f64!), true obj = 11/5 = 2.2, dual = 11/5 = 2.2, fl(2.2) = 2.2000000000000001776 > 2.2 => rc(z) = 11 - 5*fl(2.2) < 0 on z.upper = +inf => float bound = -inf!
    //              - x=1, w=1: z=0 (EXACT f64!), obj = -2 + 1 = -1 < 2.2!
    //              - Root LP: x=0.5, w=0, z=0.1: obj = -1 + 1.1 = 0.1!
    var m2 = model.Model.init(g);
    defer m2.deinit();
    _ = try m2.addBinary(-2); // x
    _ = try m2.addBinary(1); // w
    _ = try m2.addVar(0, model.inf, 11); // z (unbounded above!)
    _ = try m2.addConstraint(&.{ .{ .variable = 2, .coefficient = 5 }, .{ .variable = 0, .coefficient = 1 } }, 1, 1);
    _ = try m2.addConstraint(&.{ .{ .variable = 0, .coefficient = 2 }, .{ .variable = 1, .coefficient = -2 } }, -model.inf, 1);

    // Without exact_dual_bound: left child (x=0, 5z=1) gets float bound -inf, cannot be pruned against incumbent -1,
    // enters integral repair on 5z=1, fails zero-tolerance record -> IntegralRelaxationNumericalFailure!
    try std.testing.expectError(error.IntegralRelaxationNumericalFailure, m2.solveMilp(.{ .cuts = false, .exact_dual_bound = false, .pump_iterations = 0 }));

    // With exact_dual_bound: left child gets exact certified lower bound fl_down(11/5) > -1,
    // is cleanly pruned against verified incumbent (x=1, w=1, z=0, obj=-1)!
    for ([_]usize{ 1, 4 }) |threads| {
        var s2 = try m2.solveMilp(.{ .cuts = false, .threads = threads, .exact_dual_bound = true, .pump_iterations = 0 });
        defer s2.deinit();
        try std.testing.expectEqual(.optimal, s2.status);
        try std.testing.expect(milp.feasible(&m2, s2.x, 0, true));
        try std.testing.expectEqual(@as(f64, -1), s2.objective);
        try std.testing.expect(s2.best_bound <= -1);
        try std.testing.expect(s2.exact_dual_stats.dual_certified > 0);
    }
}

fn oomMilpExactDual(a: std.mem.Allocator) !void {
    var m = model.Model.init(a);
    defer m.deinit();
    _ = try m.addBinary(-2);
    _ = try m.addBinary(1);
    _ = try m.addVar(0, model.inf, 11);
    _ = try m.addConstraint(&.{ .{ .variable = 2, .coefficient = 5 }, .{ .variable = 0, .coefficient = 1 } }, 1, 1);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 2 }, .{ .variable = 1, .coefficient = -2 } }, -model.inf, 1);
    var s = try m.solveMilp(.{ .cuts = false, .exact_dual_bound = true, .pump_iterations = 0, .strong_candidates = 1 });
    defer s.deinit();
    try std.testing.expectEqual(.optimal, s.status);
    try std.testing.expectEqual(@as(f64, -1), s.objective);
}

test "exhaustive OOM MILP with exact_dual_bound enabled" {
    try std.testing.checkAllAllocationFailures(g, oomMilpExactDual, .{});
}

test "FarkasCertificate tampering fails verify across all kinds and fields" {
    // Linear Farkas tampering
    var m = model.Model.init(g);
    defer m.deinit();
    _ = try m.addVar(0, model.inf, 0);
    _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 2 }}, -model.inf, 1);
    _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 2 }}, 3, model.inf);
    var f = try rd.certifyFarkas(g, &m, &.{ R.one, q(-1, 1) }, .{}, null);
    defer f.deinit();
    try std.testing.expect(try f.verify(&m));

    f.bound_index = 1;
    try std.testing.expect(!try f.verify(&m));
    f.bound_index = 0;

    f.y[0] = R.zero;
    try std.testing.expect(!try f.verify(&m));
    f.y[0] = R.one;

    f.combined[0] = R.one;
    try std.testing.expect(!try f.verify(&m));
    f.combined[0] = R.zero;

    f.contradiction = q(-1, 1);
    try std.testing.expect(!try f.verify(&m));
    f.contradiction = q(-2, 1);

    f.contradiction_upper = -1.0;
    try std.testing.expect(!try f.verify(&m));
    f.contradiction_upper = -2.0;

    f.kind = .variable_bound;
    try std.testing.expect(!try f.verify(&m));
    f.kind = .constraint_bound;
    try std.testing.expect(!try f.verify(&m));
    f.kind = .linear;

    try std.testing.expect(try f.verify(&m));

    // Variable-bound Farkas tampering
    var vb = model.Model.init(g);
    defer vb.deinit();
    _ = try vb.addVar(5, 2, 0);
    var vf = try rd.certifyBoundInfeasibility(g, &vb, .{}, null);
    defer vf.deinit();
    try std.testing.expect(try vf.verify(&vb));
    vf.bound_index = 1;
    try std.testing.expect(!try vf.verify(&vb));
    vf.bound_index = 0;
    vf.combined[0] = R.one;
    try std.testing.expect(!try vf.verify(&vb));
    vf.combined[0] = R.zero;
    try std.testing.expect(try vf.verify(&vb));

    // Constraint-bound Farkas tampering
    var cb = model.Model.init(g);
    defer cb.deinit();
    _ = try cb.addVar(0, 1, 0);
    _ = try cb.addConstraint(&.{.{ .variable = 0, .coefficient = 1 }}, 7, 3);
    var cf = try rd.certifyBoundInfeasibility(g, &cb, .{}, null);
    defer cf.deinit();
    try std.testing.expect(try cf.verify(&cb));
    cf.y[0] = R.one;
    try std.testing.expect(!try cf.verify(&cb));
    cf.y[0] = R.zero;
    cf.bound_index = 1;
    try std.testing.expect(!try cf.verify(&cb));
    cf.bound_index = 0;
    try std.testing.expect(try cf.verify(&cb));
}

test "Clock.now source mutation fails closed on certifyBasis, certifyLp, certifyBoundInfeasibility, certifyFarkasFromBasisRow, and certifyInfeasibleLp" {
    const Mutator = struct {
        target: *model.Model,
        at: usize,
        calls: usize = 0,
        fn now(raw: *anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.calls += 1;
            if (self.calls == self.at) self.target.objective_offset += 1;
            return @intCast(self.calls * 5);
        }
    };

    // 1. certifyBasis & certifyLp
    for ([_]usize{ 1, 2 }) |at| {
        var m = model.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0, model.inf, -1);
        _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 9 }}, -model.inf, 7);
        var lp = try m.solveLp(.{});
        defer lp.deinit();

        var obs1 = Mutator{ .target = &m, .at = at };
        try std.testing.expectError(error.SourceMutated, rd.certifyLp(g, &m, &lp, .{ .clock = .{ .context = &obs1, .now = Mutator.now } }, null));
        m.objective_offset = 0;

        var obs2 = Mutator{ .target = &m, .at = at };
        try std.testing.expectError(error.SourceMutated, rd.certifyBasis(g, &m, &.{0}, .{ .clock = .{ .context = &obs2, .now = Mutator.now } }, null));
        m.objective_offset = 0;
    }

    // 2. certifyBoundInfeasibility, certifyFarkasFromBasisRow, certifyInfeasibleLp
    for ([_]usize{ 1, 2 }) |at| {
        var vb = model.Model.init(g);
        defer vb.deinit();
        _ = try vb.addVar(3, 1, 0);
        var obs = Mutator{ .target = &vb, .at = at };
        try std.testing.expectError(error.SourceMutated, rd.certifyBoundInfeasibility(g, &vb, .{ .clock = .{ .context = &obs, .now = Mutator.now } }, null));

        var inf_m = model.Model.init(g);
        defer inf_m.deinit();
        _ = try inf_m.addVar(0, model.inf, 0);
        _ = try inf_m.addConstraint(&.{.{ .variable = 0, .coefficient = 9 }}, -model.inf, -1);
        var inf_lp = try inf_m.solveLp(.{});
        defer inf_lp.deinit();

        var obs3 = Mutator{ .target = &inf_m, .at = at };
        try std.testing.expectError(error.SourceMutated, rd.certifyInfeasibleLp(g, &inf_m, &inf_lp, .{ .clock = .{ .context = &obs3, .now = Mutator.now } }, null));
        inf_m.objective_offset = 0;

        var obs4 = Mutator{ .target = &inf_m, .at = at };
        try std.testing.expectError(error.SourceMutated, rd.certifyFarkasFromBasisRow(g, &inf_m, &.{0}, 0, .{ .clock = .{ .context = &obs4, .now = Mutator.now } }, null));
    }
}

test "parsed LP and MPS optimal, maximize, infeasible, and unbounded certification" {
    // Maximize MPS with OBJSENSE MAX
    const max_mps =
        \\NAME MAXTEST
        \\OBJSENSE
        \\ MAX
        \\ROWS
        \\ N OBJ
        \\ L R1
        \\COLUMNS
        \\ X1 OBJ 1
        \\ X1 R1 3
        \\RHS
        \\ RHS1 R1 2
        \\ENDATA
    ;
    var mm = try mps.parseMps(g, max_mps);
    defer mm.deinit();
    try std.testing.expectEqual(model.ObjectiveSense.maximize, mm.objective_sense);
    var mlp = try mm.solveLp(.{});
    defer mlp.deinit();
    var mcert = try rd.certifyLp(g, &mm, &mlp, .{}, null);
    defer mcert.deinit();
    try std.testing.expect(try mcert.verify(&mm));
    try oracleCheckDual(&mm, &mcert);
    try std.testing.expect(try mcert.exact_bound.eql(q(-2, 3)));
    try std.testing.expect(try mcert.source_exact_bound.eql(q(2, 3)));
    try std.testing.expect(wideLe(wn(2, 3), fd(mcert.source_bound)));

    // Infeasible LP text
    const inf_lp_text =
        \\Minimize
        \\ obj: x1 + x2
        \\Subject To
        \\ c1: x1 + x2 <= 1
        \\ c2: x1 + x2 >= 3
        \\End
    ;
    var im = try mps.parseLp(g, inf_lp_text);
    defer im.deinit();
    var ilp = try im.solveLp(.{});
    defer ilp.deinit();
    try std.testing.expectEqual(.infeasible, ilp.status);
    var icert = try rd.certifyInfeasibleLp(g, &im, &ilp, .{}, null);
    defer icert.deinit();
    try std.testing.expect(try icert.verify(&im));
    try std.testing.expect(icert.contradiction.num < 0);

    // Unbounded LP text rejected fail-closed
    const unb_lp_text =
        \\Minimize
        \\ obj: -x1
        \\Subject To
        \\ c1: x1 - x2 >= 0
        \\End
    ;
    var um = try mps.parseLp(g, unb_lp_text);
    defer um.deinit();
    var ulp = try um.solveLp(.{});
    defer ulp.deinit();
    try std.testing.expectEqual(.unbounded, ulp.status);
    try std.testing.expectError(error.UnsupportedStatus, rd.certifyLp(g, &um, &ulp, .{}, null));
    try std.testing.expectError(error.UnsupportedStatus, rd.certifyInfeasibleLp(g, &um, &ulp, .{}, null));
}

test "seeded 60-LP mixed-bound exact rational dual and Farkas oracle" {
    var prng = std.Random.DefaultPrng.init(0x5eed_0140);
    const rand = prng.random();
    var opt_count: usize = 0;
    var inf_count: usize = 0;
    for (0..60) |case_idx| {
        var m = model.Model.init(g);
        defer m.deinit();
        const nv: usize = 2 + rand.uintLessThan(usize, 3);
        const nr: usize = 2 + rand.uintLessThan(usize, 3);
        m.objective_sense = if (case_idx % 2 == 0) .minimize else .maximize;
        m.objective_offset = @as(f64, @floatFromInt(rand.intRangeAtMost(i32, -3, 3))) / 2.0;
        for (0..nv) |_| {
            const shape = rand.uintLessThan(u8, 4);
            const lo: f64 = switch (shape) {
                0, 1 => @as(f64, @floatFromInt(rand.intRangeAtMost(i32, -2, 2))),
                2, 3 => -model.inf,
                else => unreachable,
            };
            const hi: f64 = switch (shape) {
                0 => lo + @as(f64, @floatFromInt(rand.intRangeAtMost(i32, 0, 4))),
                1, 3 => model.inf,
                2 => @as(f64, @floatFromInt(rand.intRangeAtMost(i32, -2, 4))),
                else => unreachable,
            };
            const cost: f64 = @as(f64, @floatFromInt(rand.intRangeAtMost(i32, -5, 5)));
            _ = try m.addVar(lo, hi, cost);
        }
        var terms: [4]model.Term = undefined;
        for (0..nr) |_| {
            for (0..nv) |j| {
                terms[j] = .{ .variable = j, .coefficient = @as(f64, @floatFromInt(rand.intRangeAtMost(i32, -4, 4))) };
            }
            const rshape = rand.uintLessThan(u8, 4);
            const rhs1: f64 = @as(f64, @floatFromInt(rand.intRangeAtMost(i32, -5, 5)));
            switch (rshape) {
                0 => _ = try m.addConstraint(terms[0..nv], -model.inf, rhs1),
                1 => _ = try m.addConstraint(terms[0..nv], rhs1, model.inf),
                2 => _ = try m.addConstraint(terms[0..nv], rhs1, rhs1),
                3 => _ = try m.addConstraint(terms[0..nv], rhs1, rhs1 + @as(f64, @floatFromInt(rand.intRangeAtMost(i32, 1, 4)))),
                else => unreachable,
            }
        }
        var lp = m.solveLp(.{}) catch |err| switch (err) {
            error.Singular, error.UncertifiedSolution => continue,
            else => return err,
        };
        defer lp.deinit();
        switch (lp.status) {
            .optimal => {
                var cert = try rd.certifyLp(g, &m, &lp, .{}, null);
                defer cert.deinit();
                try std.testing.expect(try cert.verify(&m));
                try oracleCheckDual(&m, &cert);
                // Dual bound must be <= primal objective (within tiny LP primal tol).
                try std.testing.expect(cert.lower_bound <= lp.objective + 1e-6);
                opt_count += 1;
            },
            .infeasible => {
                var cert = try rd.certifyInfeasibleLp(g, &m, &lp, .{}, null);
                defer cert.deinit();
                try std.testing.expect(try cert.verify(&m));
                try std.testing.expect(cert.contradiction.num < 0);
                inf_count += 1;
            },
            .unbounded => {
                try std.testing.expectError(error.UnsupportedStatus, rd.certifyLp(g, &m, &lp, .{}, null));
                try std.testing.expectError(error.UnsupportedStatus, rd.certifyInfeasibleLp(g, &m, &lp, .{}, null));
            },
            .iteration_limit => {},
        }
    }
    try std.testing.expect(opt_count >= 15);
    try std.testing.expect(inf_count >= 5);
}

test "saturating certify_ns handles synthetic maxInt(u64) clock jumps without overflow" {
    var m = model.Model.init(g);
    defer m.deinit();
    _ = try m.addVar(0, model.inf, -1);
    _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 2 }}, -model.inf, 5);

    const MaxClock = struct {
        calls: usize = 0,
        fn now(raw: *anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.calls += 1;
            return if (self.calls % 2 == 1) 0 else @as(i128, std.math.maxInt(u64)) * 2;
        }
    };
    var clk = MaxClock{};
    var stats = rd.Stats{};
    const opts = rd.Options{ .clock = .{ .context = &clk, .now = MaxClock.now } };
    for (0..3) |_| {
        var cert = try rd.certifyDual(g, &m, &.{q(-1, 2)}, opts, &stats);
        defer cert.deinit();
        try std.testing.expect(try cert.verify(&m));
    }
    try std.testing.expectEqual(std.math.maxInt(u64), stats.certify_ns);
    try std.testing.expectEqual(@as(usize, 3), stats.dual_certified);
}
