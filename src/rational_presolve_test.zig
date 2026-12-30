const std = @import("std");
const rp = @import("rational_presolve.zig");
const rd = @import("rational_dual.zig");
const rb = @import("rational_basis.zig");
const eg = @import("exact_gmi.zig");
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

fn wa(a: Wide, b: Wide) Wide {
    if (a.n == 0) return b;
    if (b.n == 0) return a;
    return wn(a.n * b.d + b.n * a.d, a.d * b.d);
}

fn wm(a: Wide, b: Wide) Wide {
    if (a.n == 0 or b.n == 0) return .{ .n = 0 };
    return wn(a.n * b.n, a.d * b.d);
}

fn sourceSatisfiedWide(m: *const model.Model, x: []const Wide) bool {
    for (x, m.variables.items) |v, b| {
        if (b.kind != .continuous) {
            if (@mod(v.n, v.d) != 0) return false;
            if (b.kind == .binary and !(v.n == 0 or v.n == v.d)) return false;
        }
        if (std.math.isFinite(b.lower) and !wideLe(fd(b.lower), v)) return false;
        if (std.math.isFinite(b.upper) and !wideLe(v, fd(b.upper))) return false;
    }
    for (m.constraints.items) |r| {
        var sum = Wide{ .n = 0 };
        for (r.terms) |t| sum = wa(sum, wm(fd(t.coefficient), x[t.variable]));
        if (std.math.isFinite(r.lower) and !wideLe(fd(r.lower), sum)) return false;
        if (std.math.isFinite(r.upper) and !wideLe(sum, fd(r.upper))) return false;
    }
    return true;
}

test "exact rational ceilInt and floorInt match exact division across signed rationals" {
    for (0..41) |ni| for (1..12) |di| {
        const num: i128 = @as(i128, @intCast(ni)) - 20;
        const den: i128 = @intCast(di);
        const r = try R.init(num, den);
        const ce = try rp.ceilInt(r);
        const fl = try rp.floorInt(r);
        try std.testing.expectEqual(@as(i128, 1), ce.den);
        try std.testing.expectEqual(@as(i128, 1), fl.den);
        try std.testing.expect(fl.num * r.den <= r.num);
        try std.testing.expect((fl.num + 1) * r.den > r.num);
        try std.testing.expect(ce.num * r.den >= r.num);
        try std.testing.expect((ce.num - 1) * r.den < r.num);
    };
    try std.testing.expectError(error.InvalidRational, rp.ceilInt(.{ .num = 1, .den = 0 }));
    try std.testing.expectError(error.InvalidRational, rp.floorInt(.{ .num = std.math.minInt(i128), .den = 1 }));
    const half_max = try rp.ceilInt(.{ .num = std.math.maxInt(i128), .den = 2 });
    try std.testing.expectEqual((std.math.maxInt(i128) >> 1) + 1, half_max.num);
}

test "exact rational FBBT tightens integer inward and continuous outward without excluding non-dyadic vertices" {
    // 3*z >= 1, 3*z <= 2, z continuous in [0, 10];
    // 3*x <= 7, 3*x >= 2, x integer in [-5, 10];
    // y binary with widened initial bounds [-2, 3] and x + 2*y >= 3.
    // Note: x <= floor(7/3) = 2, x >= ceil(2/3) = 1.
    // Wait: if x <= 2 and y <= 1, x + 2*y >= 3 implies:
    //   y >= ceil((3 - 2)/2) = ceil(1/2) = 1 -> y is fixed to 1!
    //   And z in [1/3, 2/3] -> z.lower = (1/3).bounds().lower < 1/3, z.upper = (2/3).bounds().upper > 2/3!
    var m = model.Model.init(g);
    defer m.deinit();
    _ = try m.addVar(0, 10, 1); // z (continuous)
    _ = try m.addInteger(-5, 10, -1); // x (integer)
    const y_id = try m.addBinary(-2); // y (binary)
    m.variables.items[y_id].lower = -2;
    m.variables.items[y_id].upper = 3;
    _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 3 }}, 1, 2);
    _ = try m.addConstraint(&.{.{ .variable = 1, .coefficient = 3 }}, 2, 7);
    _ = try m.addConstraint(&.{ .{ .variable = 1, .coefficient = 1 }, .{ .variable = 2, .coefficient = 2 } }, 3, model.inf);

    var stats = rp.Stats{};
    var res = try rp.presolve(g, &m, .{}, &stats);
    defer res.deinit();

    try std.testing.expectEqual(rp.Status.tightened, res.status);
    try std.testing.expect(try res.verify(&m));
    try std.testing.expectEqual(@as(f64, 1), res.tightened.variables.items[1].lower);
    try std.testing.expectEqual(@as(f64, 2), res.tightened.variables.items[1].upper);
    try std.testing.expectEqual(@as(f64, 1), res.tightened.variables.items[2].lower);
    try std.testing.expectEqual(@as(f64, 1), res.tightened.variables.items[2].upper);
    try std.testing.expectEqual(@as(usize, 1), res.fixed_variables);

    // Outward continuous enclosure check: 1/3 and 2/3 MUST lie strictly inside [z.lower, z.upper]!
    const z_lo = res.tightened.variables.items[0].lower;
    const z_hi = res.tightened.variables.items[0].upper;
    try std.testing.expect(wideLe(fd(z_lo), wn(1, 3)));
    try std.testing.expect(wideLe(wn(2, 3), fd(z_hi)));
    // Tightness: 1 ULP inward crosses 1/3 and 2/3!
    try std.testing.expect(!wideLe(fd(std.math.nextAfter(f64, z_lo, model.inf)), wn(1, 3)));
    try std.testing.expect(!wideLe(wn(2, 3), fd(std.math.nextAfter(f64, z_hi, -model.inf))));

    // Verify both exact non-dyadic vertices (1/3, 1, 1) and (2/3, 2, 1) remain feasible in `res.tightened`!
    const p1 = [_]Wide{ wn(1, 3), wn(1, 1), wn(1, 1) };
    const p2 = [_]Wide{ wn(2, 3), wn(2, 1), wn(1, 1) };
    try std.testing.expect(sourceSatisfiedWide(&m, &p1));
    try std.testing.expect(sourceSatisfiedWide(&res.tightened, &p1));
    try std.testing.expect(sourceSatisfiedWide(&m, &p2));
    try std.testing.expect(sourceSatisfiedWide(&res.tightened, &p2));
}

test "exact rational FBBT handles single-infinite-term propagation and cascading infeasibility" {
    // 1) Single-infinite-term propagation: x0 in [0, +inf), x1 in [0, 2], x0 + 2*x1 <= 5 -> x0 <= 5!
    //    Notice x0Initially has upper = +inf (min_inf_count = 0, max_inf_count = 1 on x0).
    //    Also test x0 - x1 >= 3 with x0 in (-inf, 10], x1 in [1, +inf) -> x0 >= 4 and x1 <= 7!
    var m = model.Model.init(g);
    defer m.deinit();
    _ = try m.addInteger(-model.inf, 10, 1); // x0
    _ = try m.addInteger(1, model.inf, 1); // x1
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = -1 } }, 3, model.inf);

    var res = try rp.presolve(g, &m, .{}, null);
    defer res.deinit();
    try std.testing.expectEqual(rp.Status.tightened, res.status);
    try std.testing.expect(try res.verify(&m));
    try std.testing.expectEqual(@as(f64, 4), res.tightened.variables.items[0].lower);
    try std.testing.expectEqual(@as(f64, 7), res.tightened.variables.items[1].upper);

    // 2) Multi-round integer rounding cascade proving MILP infeasibility early:
    //    x in [0, 3] int, y in [0, 3] int:
    //      2*x <= 1  => x <= floor(1/2) = 0 -> x = 0
    //      x + 2*y = 1 => with x = 0: 2*y = 1 => y >= ceil(1/2)=1 and y <= floor(1/2)=0 -> INFEASIBLE!
    var inf_m = model.Model.init(g);
    defer inf_m.deinit();
    _ = try inf_m.addInteger(0, 3, 1);
    _ = try inf_m.addInteger(0, 3, 1);
    _ = try inf_m.addConstraint(&.{.{ .variable = 0, .coefficient = 2 }}, -model.inf, 1);
    _ = try inf_m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = 2 } }, 1, 1);

    var stats = rp.Stats{};
    var inf_res = try rp.presolve(g, &inf_m, .{}, &stats);
    defer inf_res.deinit();
    try std.testing.expectEqual(rp.Status.infeasible, inf_res.status);
    try std.testing.expect(try inf_res.verify(&inf_m));
    try std.testing.expectEqual(@as(usize, 1), stats.infeasible_detected);
    try std.testing.expect(inf_res.farkas != null);
    try std.testing.expect(try inf_res.farkas.?.verify(&inf_res.tightened));

    // MILP integration with exact_presolve = true certifies infeasibility in 0 relaxation nodes!
    var sol = try inf_m.solveMilp(.{ .exact_presolve = true, .exact_dual_bound = true });
    defer sol.deinit();
    try std.testing.expectEqual(milp.Status.infeasible, sol.status);
    try std.testing.expectEqual(@as(usize, 0), sol.nodes);
    try std.testing.expectEqual(@as(usize, 1), sol.exact_presolve_stats.infeasible_detected);
    try std.testing.expect(sol.exact_dual_stats.farkas_certified > 0);
}

test "exact rational FBBT detects non-dyadic continuous contradiction that outward float rounding alone could miss" {
    // Continuous z in [0, 1]:
    //   3*z >= 1  => z >= 1/3 (outward float lower = fl_down(1/3) < 1/3)
    //   3*z <= 1 - 3^-20? Simpler:
    //   Row 0: 3*z >= 2  => z_lo = fl_down(2/3) = 0.6666666666666666
    //   Row 1: 3*z <= 2 - 2^-50? At 2 - 2^-50: (2 - 2^-50)/3 < 2/3, wait:
    //   Even sharper: z has exact dyadic lower bound z >= 0.5, and row 3*z <= 1 -> cand = 1/3 < 1/2 -> infeasible!
    //   Or non-dyadic gap smaller than 1 ULP? Between two dyadics there is at least 1 ULP, so if z_lo = fl_down(1/3),
    //   row 3*z <= 1 - 2^-54? 1 - 2^-54 is not f64, 1 - 2^-53 is f64:
    //   fl_down(1/3) = 6004799503160661 / 2^54 = (18014398509481983 / 3) -> 3 * fl_down(1/3) = 18014398509481983 / 2^54 = 1 - 2^-54!
    //   So if z >= fl_up(1/3) = 6004799503160662 / 2^54 (> 1/3) and row is 3*z <= 1:
    //   cand = 1/3 < 6004799503160662 / 2^54 = var_lo[z]!
    //   Notice (1/3).bounds().upper == 6004799503160662 / 2^54 == var_lo[z]!
    //   So outward float comparison `enc.upper < v.lower` would see `fl_up(1/3) == var_lo[z]` and MISS the contradiction,
    //   whereas exact rational `rationalLess(cand = 1/3, var_lo[z] = fl_up(1/3))` catches it immediately!
    const fl_up_third = (try q(1, 3).bounds()).upper;
    var m = model.Model.init(g);
    defer m.deinit();
    _ = try m.addVar(fl_up_third, 1, 1);
    _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 3 }}, -model.inf, 1);

    var res = try rp.presolve(g, &m, .{}, null);
    defer res.deinit();
    try std.testing.expectEqual(rp.Status.infeasible, res.status);
    try std.testing.expect(try res.verify(&m));
    try std.testing.expect(res.farkas != null);
    try std.testing.expect(try res.farkas.?.verify(&m));
}

test "exact rational FBBT fails closed / skips cleanly on overflow, unrepresentable dyadics, and nonlinear models" {
    // 1. Nonlinear models rejected fail-closed.
    var qm = model.Model.init(g);
    defer qm.deinit();
    _ = try qm.addVar(0, 1, 1);
    try qm.setQuadratic(&.{.{ .row = 0, .col = 0, .value = 2 }});
    var qstats = rp.Stats{};
    try std.testing.expectError(error.NotLinear, rp.presolve(g, &qm, .{}, &qstats));
    try std.testing.expectEqual(@as(usize, 1), qstats.rejected_source);

    // 2. Unrepresentable dyadic row (1e-40) is skipped cleanly while valid rows still tighten!
    var dm = model.Model.init(g);
    defer dm.deinit();
    _ = try dm.addInteger(0, 10, 1);
    _ = try dm.addConstraint(&.{.{ .variable = 0, .coefficient = 1e-40 }}, -model.inf, 1e-39);
    _ = try dm.addConstraint(&.{.{ .variable = 0, .coefficient = 2 }}, -model.inf, 5);
    var dstats = rp.Stats{};
    var dres = try rp.presolve(g, &dm, .{}, &dstats);
    defer dres.deinit();
    try std.testing.expectEqual(rp.Status.tightened, dres.status);
    try std.testing.expect(try dres.verify(&dm));
    try std.testing.expectEqual(@as(f64, 2), dres.tightened.variables.items[0].upper);
    try std.testing.expect(dstats.overflow_skips > 0);

    // 3. Intermediate i128 denominator LCM overflow across distinct prime denominators skips cleanly without corrupting bounds!
    //    Use two constraints: first sets continuous vars to non-dyadic bounds with distinct denominators,
    //    or large opposite exponents: 2^100 * x0 + 2^-100 * x1 <= 1 with x0, x1 in [0, 1]!
    //    2^100 + 2^-100 has numerator 2^200 + 1 > maxInt(i128), triggering checked i128 Overflow!
    var om = model.Model.init(g);
    defer om.deinit();
    _ = try om.addVar(1, 2, 1);
    _ = try om.addVar(1, 2, 1);
    _ = try om.addInteger(0, 10, 1);
    _ = try om.addConstraint(&.{ .{ .variable = 0, .coefficient = 0x1p100 }, .{ .variable = 1, .coefficient = 0x1p-100 } }, -model.inf, 0x1p102);
    _ = try om.addConstraint(&.{.{ .variable = 2, .coefficient = 3 }}, -model.inf, 7);
    var ostats = rp.Stats{};
    var ores = try rp.presolve(g, &om, .{}, &ostats);
    defer ores.deinit();
    try std.testing.expectEqual(rp.Status.tightened, ores.status);
    try std.testing.expect(try ores.verify(&om));
    try std.testing.expectEqual(@as(f64, 1), ores.tightened.variables.items[0].lower);
    try std.testing.expectEqual(@as(f64, 2), ores.tightened.variables.items[0].upper);
    try std.testing.expectEqual(@as(f64, 2), ores.tightened.variables.items[2].upper);
    try std.testing.expect(ostats.overflow_skips > 0);
}

const PresolveMutationKind = enum {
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

fn runPresolveClockMutation(kind: PresolveMutationKind, at: usize) !void {
    var m = model.Model.init(g);
    defer m.deinit();
    _ = try m.addInteger(0, 10, -1);
    _ = try m.addVar(0, 5, 1);
    _ = try m.addVar(0, 5, 1);
    _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 3 }}, -model.inf, 7);

    const Observer = struct {
        target: *model.Model,
        kind: PresolveMutationKind,
        at: usize,
        calls: usize = 0,
        fn now(raw: *anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.calls += 1;
            if (self.calls == self.at) {
                switch (self.kind) {
                    .var_lower => self.target.variables.items[0].lower = 1,
                    .var_upper => self.target.variables.items[0].upper = 8,
                    .var_cost => self.target.variables.items[0].cost = -2,
                    .var_kind => self.target.variables.items[0].kind = .continuous,
                    .row_lower => self.target.constraints.items[0].lower = 0,
                    .row_upper => self.target.constraints.items[0].upper = 9,
                    .row_coeff => self.target.constraints.items[0].terms[0].coefficient = 2,
                    .row_add => _ = self.target.addConstraint(&.{.{ .variable = 0, .coefficient = 1 }}, -model.inf, 5) catch {},
                    .obj_offset => self.target.objective_offset = 2,
                    .obj_sense => self.target.objective_sense = .maximize,
                    .add_quad => self.target.setQuadratic(&.{.{ .row = 0, .col = 0, .value = 2 }}) catch {},
                    .add_cone => self.target.addSecondOrderCone(0, 1, 2, 1) catch {},
                }
            }
            return @intCast(self.calls * 10);
        }
    };
    var obs = Observer{ .target = &m, .kind = kind, .at = at };
    var stats = rp.Stats{};
    const opts = rp.Options{ .clock = .{ .context = &obs, .now = Observer.now } };
    const status_or_err = rp.tightenInPlace(&m, opts, &stats);
    if (at != 0) {
        try std.testing.expectError(error.SourceMutated, status_or_err);
        try std.testing.expectEqual(@as(usize, 1), stats.rejected_source);
        // Verify tightenInPlace rolled back / did not apply partial bound changes beyond observer's own edit!
        if (kind != .var_upper) try std.testing.expectEqual(@as(f64, 10), m.variables.items[0].upper);
    } else {
        const st = try status_or_err;
        try std.testing.expectEqual(rp.Status.tightened, st);
        try std.testing.expectEqual(@as(f64, 2), m.variables.items[0].upper);
    }
}

test "exact rational FBBT Clock.now source mutation fails closed across all 12 classes with zero partial commit" {
    inline for (std.meta.fields(PresolveMutationKind)) |field| {
        const kind: PresolveMutationKind = @enumFromInt(field.value);
        for ([_]usize{ 0, 1, 2 }) |at| {
            try runPresolveClockMutation(kind, at);
        }
    }
}

fn oomPresolveAndInPlace(a: std.mem.Allocator) !void {
    var m = model.Model.init(a);
    defer m.deinit();
    _ = try m.addInteger(0, 10, -1);
    _ = try m.addVar(0, 10, 1);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 3 }, .{ .variable = 1, .coefficient = 2 } }, 1, 7);
    _ = try m.addConstraint(&.{.{ .variable = 1, .coefficient = 3 }}, 1, 5);

    var stats = rp.Stats{};
    const st = rp.tightenInPlace(&m, .{}, &stats) catch |err| {
        // Zero-mutation rollback check on OOM!
        try std.testing.expectEqual(@as(f64, 0), m.variables.items[0].lower);
        try std.testing.expectEqual(@as(f64, 10), m.variables.items[0].upper);
        try std.testing.expectEqual(@as(f64, 0), m.variables.items[1].lower);
        try std.testing.expectEqual(@as(f64, 10), m.variables.items[1].upper);
        return err;
    };
    try std.testing.expectEqual(rp.Status.tightened, st);
    try std.testing.expectEqual(@as(f64, 2), m.variables.items[0].upper);

    // Also exercise MILP exact_presolve OOM on a fresh un-tightened model with dyadic optimal z = 0.5:
    var m2 = model.Model.init(a);
    defer m2.deinit();
    _ = try m2.addInteger(0, 10, -1);
    _ = try m2.addVar(0, 10, 1);
    _ = try m2.addConstraint(&.{ .{ .variable = 0, .coefficient = 3 }, .{ .variable = 1, .coefficient = 2 } }, 1, 7);
    _ = try m2.addConstraint(&.{.{ .variable = 1, .coefficient = 2 }}, 1, 5);
    var s = try m2.solveMilp(.{ .exact_presolve = true, .cuts = false, .pump_iterations = 0 });
    defer s.deinit();
    try std.testing.expectEqual(milp.Status.optimal, s.status);
    try std.testing.expectEqual(@as(f64, -1.5), s.objective);
}

fn oomPresolveInfeasible(a: std.mem.Allocator) !void {
    var m = model.Model.init(a);
    defer m.deinit();
    _ = try m.addInteger(0, 3, 1);
    _ = try m.addInteger(0, 3, 1);
    _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 2 }}, -model.inf, 1);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = 2 } }, 1, 1);
    var s = try m.solveMilp(.{ .exact_presolve = true, .exact_dual_bound = true });
    defer s.deinit();
    try std.testing.expectEqual(milp.Status.infeasible, s.status);
}

test "exhaustive OOM exact rational FBBT presolve, tightenInPlace zero-mutation rollback, and MILP integration" {
    try std.testing.checkAllAllocationFailures(g, oomPresolveAndInPlace, .{});
    try std.testing.checkAllAllocationFailures(g, oomPresolveInfeasible, .{});
}

test "deterministic pseudocost and reliability branching match oracle and maintain 1T == 4T parity" {
    var prng = std.Random.DefaultPrng.init(0x5eed_0150);
    const rand = prng.random();
    for (0..20) |_| {
        var m = model.Model.init(g);
        defer m.deinit();
        const nv: usize = 6;
        for (0..nv) |_| {
            _ = try m.addBinary(@as(f64, @floatFromInt(rand.intRangeAtMost(i32, -8, -1))));
        }
        for (0..3) |_| {
            var terms: [nv]model.Term = undefined;
            var cap: i32 = 0;
            for (0..nv) |j| {
                const w = rand.intRangeAtMost(i32, 1, 6);
                terms[j] = .{ .variable = j, .coefficient = @floatFromInt(w) };
                cap += w;
            }
            _ = try m.addConstraint(&terms, -model.inf, @as(f64, @floatFromInt(@divFloor(cap, 2))) + 0.5);
        }
        // Brute-force oracle over 2^6 = 64 binary assignments
        var oracle = model.inf;
        for (0..(@as(usize, 1) << nv)) |mask| {
            var cand: [nv]f64 = undefined;
            var obj: f64 = 0;
            for (0..nv) |j| {
                const bit: f64 = if ((mask >> @as(u6, @intCast(j))) & 1 != 0) 1 else 0;
                cand[j] = bit;
                obj += bit * m.variables.items[j].cost;
            }
            if (milp.feasible(&m, &cand, 0, true)) oracle = @min(oracle, obj);
        }

        for ([_]milp.BranchingRule{ .most_fractional, .pseudocost, .reliability }) |rule| {
            var s1 = try m.solveMilp(.{ .cuts = false, .pump_iterations = 0, .threads = 1, .branching = rule, .strong_candidates = 2, .reliability = 2 });
            defer s1.deinit();
            var s4 = try m.solveMilp(.{ .cuts = false, .pump_iterations = 0, .threads = 4, .branching = rule, .strong_candidates = 2, .reliability = 2 });
            defer s4.deinit();

            try std.testing.expectEqual(s1.status, s4.status);
            try std.testing.expectEqual(s1.nodes, s4.nodes);
            try std.testing.expectEqual(s1.cuts, s4.cuts);
            try std.testing.expectEqual(@as(u64, @bitCast(s1.objective)), @as(u64, @bitCast(s4.objective)));
            try std.testing.expectEqual(@as(u64, @bitCast(s1.best_bound)), @as(u64, @bitCast(s4.best_bound)));
            for (s1.x, s4.x) |a, b| try std.testing.expectEqual(@as(u64, @bitCast(a)), @as(u64, @bitCast(b)));

            if (oracle == model.inf) {
                try std.testing.expectEqual(milp.Status.infeasible, s1.status);
            } else {
                try std.testing.expectEqual(milp.Status.optimal, s1.status);
                try std.testing.expect(milp.feasible(&m, s1.x, 0, true));
                try std.testing.expectApproxEqAbs(oracle, s1.objective, 1e-9);
            }
        }
    }
}

fn subtreeCutModel(a: std.mem.Allocator) !model.Model {
    // Construct a model where:
    // - b in {0, 1} is the branching variable;
    // - On branch b = 0: x0, x1 in [0, 4] integer form the steep rank-2 triangle:
    //     -14*x0 + 2*x1 <= 1,  14*x0 + 2*x1 <= 15  => x1 <= 0, best obj on b=0 is 0!
    // - On branch b = 1: the steep constraints are relaxed by +20*b so x0 = 2, x1 = 4 is feasible!
    //   Specifically:
    //     -14*x0 + 2*x1 - 36*b <= 1   (b=0: -14*x0 + 2*x1 <= 1; b=1, x0=0, x1=4: 8 - 36 = -28 <= 1!)
    //      14*x0 + 2*x1 - 36*b <= 15  (b=0:  14*x0 + 2*x1 <= 15; b=1, x0=0, x1=4: 8 - 36 = -28 <= 15!)
    //   Objective: min -2*x1 + 5*b
    //     - At b = 0: only integer points have x1 = 0 => best objective = 0.
    //     - At b = 1: (b=1, x0=0, x1=4) is feasible => objective = -8 + 5 = -3 (GLOBAL OPTIMUM)!
    //   Force root LP to have b fractional or integer?
    //   Wait: at root LP (b in [0, 1]):
    //     Take b = 0, x0 = 0.5, x1 = 4 -> -7 + 8 = 1 <= 1 and 7 + 8 = 15 <= 15, objective = -8!
    //     Wait: at root LP, b = 0 is INTEGER, x0 = 0.5 is FRACTIONAL, x1 = 4 is INTEGER!
    //     Even better: make b fractional at root LP AND root GMI NOT cut x1 <= 0 globally (because x1 = 4 IS valid for b = 1!):
    //     Add 2*b <= 1? No, b = 1 must be feasible!
    //     Instead: b in {0, 1}, x0, x1 in [0, 4] integer:
    //       Row 1: -14*x0 + 2*x1 - 8*b <= 1
    //       Row 2:  14*x0 + 2*x1 - 8*b <= 15
    //       Row 3:  2*b + x0 <= 2  (b=1 => x0 <= 0 -> (b=1, x0=0, x1=4): Row1: 8-8=0<=1, Row2: 8-8=0<=15, Row3: 2<=2! VALID!)
    //       Objective: min -3*x1 + 10*b
    //       Check b = 0: x1 = 0 => best obj = 0.
    //       Check b = 1: x0 = 0, x1 = 4 => obj = -12 + 10 = -2 (GLOBAL OPTIMUM)!
    //       Check root LP: at b = 0.5, x0 = 0.5, x1 = 4: Row1: -7+8-4 = -3 <= 1; Row2: 7+8-4 = 11 <= 15;
    //       Even better, at b = 0, x0 = 0.5, x1 = 4: obj = -12! So root LP has b = 0, x0 = 0.5, x1 = 4.
    //       To make solver branch on `b` FIRST: give `b` fractional value 0.5 at root LP by:
    //       Row 0: 2*b - 2*w <= 1 (w binary, cost +6), cost(b) = -7, and on b = 0: steep triangle on (x0, x1), on b = 1: x1 = 4 valid!
    var m = model.Model.init(a);
    errdefer m.deinit();
    _ = try m.addBinary(-4); // 0: b
    _ = try m.addInteger(0, 4, 0); // 1: x0
    _ = try m.addInteger(0, 4, -2); // 2: x1
    // On b = 0: -14*x0 + 2*x1 <= 1 and 14*x0 + 2*x1 <= 15 => x1 = 0, obj = 0.
    // On b = 1: we also add 2*b + 0?... Wait: if b = 1, x0 = 0, x1 = 4 gives obj = -4 - 8 = -12,
    // wait: we want b = 1 to be OPTIMAL for MILP, while b = 0 has BETTER LP relaxation so B&B explores b = 0!
    // Let cost(b) = +6, cost(x1) = -2:
    // - At b = 0 (LP): x0 = 0.5, x1 = 4 => LP obj = -8!
    // - At b = 0 (MILP): x1 = 0 => MILP obj = 0!
    // - At b = 1 (MILP): x0 = 0, x1 = 4 => MILP obj = 6 - 8 = -2 (GLOBAL MILP OPTIMUM = -2 < 0)!
    // And to make root LP branch on `b` at depth 0 (creating left child b=0 and right child b=1 at depth 1):
    // Make `b` the ONLY fractional variable at root, OR have `b` chosen first (`chosen = 0` on tie of distance = 0.5!):
    // At b = 0, x0 = 0.5, distance(b) = 0 (not fractional). How to make b = 0.5 at root LP?
    // Set x1 in [0, 6] integer:
    //   -14*x0 + 2*x1 - 8*b <= 1
    //    14*x0 + 2*x1 - 8*b <= 15
    // At b = 0.5, x0 = 0.5: 2*x1 <= 1 + 7 + 4 = 12 => x1 = 6!
    // Check costs: cost(b) = +6, cost(x1) = -2:
    //   - b = 0, x0 = 0.5, x1 = 4 => obj = -8
    //   - b = 0.5, x0 = 0.5, x1 = 6 => obj = 3 - 12 = -9!
    //   - b = 1, x0 = 0.5, x1 = 6 => obj = 6 - 12 = -6 (since x1 <= 6 box bound)!
    // BINGO! At root LP, the unique LP optimum is (b = 0.5, x0 = 0.5, x1 = 6) with LP obj = -9!
    // Both var 0 (`b = 0.5`) and var 1 (`x0 = 0.5`) have distance 0.5, so index 0 (`b`) is branched FIRST!
    // Left child (depth 1): `b <= 0` => `b = 0`, where `-14*x0 + 2*x1 <= 1` and `14*x0 + 2*x1 <= 15` hold!
    //   - Its subtree exact-GMI derives `x1 <= 0` (which is INVALID for sibling `b = 1` where `(b=1, x0=0, x1=4)` has `x1 = 4`!)
    //   - If subtree cuts leaked to `b = 1`, `(b=1, x0=0, x1=4, obj = -2)` would be FALSELY cut off!
    //   - Because subtree cuts stay strictly inside `left.m`, `b = 0` closes immediately via node exact-GMI, AND `b = 1` still finds `(b=1, x0=0, x1=4)` with exact optimum `-2`!
    m.variables.items[0].cost = 6; // b in {0, 1}
    m.variables.items[1].cost = 0; // x0 in [0, 4]
    m.variables.items[2].upper = 6; // x1 in [0, 6]
    m.variables.items[2].cost = -2;
    _ = try m.addConstraint(&.{ .{ .variable = 1, .coefficient = -14 }, .{ .variable = 2, .coefficient = 2 }, .{ .variable = 0, .coefficient = -8 } }, -model.inf, 1);
    _ = try m.addConstraint(&.{ .{ .variable = 1, .coefficient = 14 }, .{ .variable = 2, .coefficient = 2 }, .{ .variable = 0, .coefficient = -8 } }, -model.inf, 15);
    return m;
}

test "opt-in bounded subtree node exact-GMI tightens child subtrees without leaking cuts to siblings" {
    var m = try subtreeCutModel(g);
    defer m.deinit();

    // Brute-force check of exact integer optimum on `m`:
    // b in {0, 1}, x0 in 0..4, x1 in 0..6:
    // For b = 0: -14*x0 + 2*x1 <= 1 and 14*x0 + 2*x1 <= 15 => x1 = 0 => min obj = 0.
    // For b = 1: -14*x0 + 2*x1 <= 9 and 14*x0 + 2*x1 <= 23:
    //   x0 = 0: 2*x1 <= 9 => x1 = 4, obj = 6 - 8 = -2
    //   x0 = 1: -14 + 2*x1 <= 9 (x1 <= 11) and 14 + 2*x1 <= 23 (2*x1 <= 9 => x1 = 4), obj = 6 - 8 = -2.
    // Exact global MILP optimum is -2!
    var root_only = try m.solveMilp(.{
        .cuts = false,
        .pump_iterations = 0,
        .strong_candidates = 0,
        .exact_gmi = true,
        .exact_gmi_max_rounds = 0, // disable root GMI so only subtree node GMI runs in `subtree` below!
        .exact_gmi_node_max_depth = 0,
    });
    defer root_only.deinit();
    try std.testing.expectEqual(milp.Status.optimal, root_only.status);
    try std.testing.expectEqual(@as(f64, -2), root_only.objective);
    try std.testing.expectEqual(@as(usize, 0), root_only.exact_gmi_stats.node_admitted);

    for ([_]usize{ 1, 4 }) |threads| {
        var subtree = try m.solveMilp(.{
            .cuts = false,
            .pump_iterations = 0,
            .strong_candidates = 0,
            .threads = threads,
            .exact_gmi = true,
            .exact_gmi_max_rounds = 0,
            .exact_gmi_node_max_depth = 2,
            .exact_gmi_node_max_rounds = 3,
            .exact_dual_bound = true,
        });
        defer subtree.deinit();
        try std.testing.expectEqual(milp.Status.optimal, subtree.status);
        try std.testing.expect(milp.feasible(&m, subtree.x, 0, true));
        // Sibling b = 1 MUST NOT be cut off by b = 0's local cut x1 <= 0!
        try std.testing.expectEqual(@as(f64, -2), subtree.objective);
        try std.testing.expectEqual(@as(f64, 1), subtree.x[0]);
        try std.testing.expectEqual(@as(f64, 4), subtree.x[2]);
        try std.testing.expect(subtree.exact_gmi_stats.node_rounds > 0);
        try std.testing.expect(subtree.exact_gmi_stats.node_admitted > 0);
        // Subtree cuts reduce total B&B nodes vs no-cut `root_only`!
        try std.testing.expect(subtree.nodes < root_only.nodes);
    }
}

fn oomBranchingAndNodeGmi(a: std.mem.Allocator) !void {
    var m = try subtreeCutModel(a);
    defer m.deinit();
    for ([_]milp.BranchingRule{ .pseudocost, .reliability }) |rule| {
        var s = try m.solveMilp(.{
            .cuts = false,
            .pump_iterations = 0,
            .strong_candidates = 2,
            .reliability = 1,
            .branching = rule,
            .exact_presolve = true,
            .exact_gmi = true,
            .exact_gmi_max_rounds = 1,
            .exact_gmi_node_max_depth = 2,
            .exact_gmi_node_max_rounds = 2,
            .exact_dual_bound = true,
        });
        defer s.deinit();
        try std.testing.expectEqual(milp.Status.optimal, s.status);
        try std.testing.expectEqual(@as(f64, -2), s.objective);
    }
}

test "exhaustive OOM pseudocost/reliability branching, exact_presolve, and subtree node exact-GMI" {
    try std.testing.checkAllAllocationFailures(g, oomBranchingAndNodeGmi, .{});
}

test "Result.verify negative controls reject tampered bounds, status, and Farkas certificates" {
    var m = model.Model.init(g);
    defer m.deinit();
    _ = try m.addInteger(0, 10, -1);
    _ = try m.addVar(0, 10, 1);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 3 }, .{ .variable = 1, .coefficient = 2 } }, 1, 7);

    var res = try rp.presolve(g, &m, .{}, null);
    defer res.deinit();
    try std.testing.expectEqual(rp.Status.tightened, res.status);
    try std.testing.expect(try res.verify(&m));

    // 1. Tamper tightened bound outward past source (violates monotonicity).
    const saved_lo = res.tightened.variables.items[0].lower;
    res.tightened.variables.items[0].lower = -1;
    try std.testing.expect(!try res.verify(&m));
    res.tightened.variables.items[0].lower = saved_lo;

    // 2. Tamper integer variable to non-integer tightened bound.
    const saved_hi = res.tightened.variables.items[0].upper;
    res.tightened.variables.items[0].upper = 1.5;
    try std.testing.expect(!try res.verify(&m));
    res.tightened.variables.items[0].upper = saved_hi;

    // 3. Tamper status to .unchanged when bounds changed.
    res.status = .unchanged;
    try std.testing.expect(!try res.verify(&m));
    res.status = .infeasible;
    try std.testing.expect(!try res.verify(&m));
    res.status = .tightened;

    // 4. Tamper constraint coefficient or variable cost in tightened.
    res.tightened.variables.items[0].cost = -99;
    try std.testing.expect(!try res.verify(&m));
    res.tightened.variables.items[0].cost = -1;
    res.tightened.constraints.items[0].terms[0].coefficient = 4;
    try std.testing.expect(!try res.verify(&m));
    res.tightened.constraints.items[0].terms[0].coefficient = 3;
    try std.testing.expect(try res.verify(&m));

    // 5. Mutating live model invalidates matches and verify.
    m.objective_offset = 1;
    try std.testing.expect(!res.matches(&m));
    try std.testing.expect(!try res.verify(&m));
    m.objective_offset = 0;
    try std.testing.expect(try res.verify(&m));
}

test "exact rational FBBT handles empty 0-term rows, max_rounds=0, max_time_ns budget, and saturating clock" {
    // 1. Infeasible 0-term upper-bound row (0 <= -1) and lower-bound row (0 >= 2).
    var m_up = model.Model.init(g);
    defer m_up.deinit();
    _ = try m_up.addConstraint(&.{}, -model.inf, -1);
    var r_up = try rp.presolve(g, &m_up, .{}, null);
    defer r_up.deinit();
    try std.testing.expectEqual(rp.Status.infeasible, r_up.status);
    try std.testing.expectEqual(rp.ContradictionKind.constraint_upper, r_up.contradiction_kind);
    try std.testing.expect(r_up.farkas != null);
    try std.testing.expect(try r_up.verify(&m_up));

    var m_lo = model.Model.init(g);
    defer m_lo.deinit();
    _ = try m_lo.addConstraint(&.{}, 2, model.inf);
    var r_lo = try rp.presolve(g, &m_lo, .{}, null);
    defer r_lo.deinit();
    try std.testing.expectEqual(rp.Status.infeasible, r_lo.status);
    try std.testing.expectEqual(rp.ContradictionKind.constraint_lower, r_lo.contradiction_kind);
    try std.testing.expect(r_lo.farkas != null);
    try std.testing.expect(try r_lo.verify(&m_lo));

    // 2. Feasible 0-term row (0 in [-1, 1]) is unchanged.
    var m_ok = model.Model.init(g);
    defer m_ok.deinit();
    _ = try m_ok.addConstraint(&.{}, -1, 1);
    var r_ok = try rp.presolve(g, &m_ok, .{}, null);
    defer r_ok.deinit();
    try std.testing.expectEqual(rp.Status.unchanged, r_ok.status);
    try std.testing.expect(try r_ok.verify(&m_ok));

    // 3. max_rounds = 0 still performs domain integrality rounding & binary [0,1] clamping, 0 row rounds.
    var m0 = model.Model.init(g);
    defer m0.deinit();
    _ = try m0.addInteger(-1.5, 3.7, -1);
    _ = try m0.addConstraint(&.{.{ .variable = 0, .coefficient = 2 }}, -model.inf, 1);
    var r0 = try rp.presolve(g, &m0, .{ .max_rounds = 0 }, null);
    defer r0.deinit();
    try std.testing.expectEqual(rp.Status.tightened, r0.status);
    try std.testing.expectEqual(@as(usize, 0), r0.rounds);
    try std.testing.expectEqual(@as(f64, -1), r0.tightened.variables.items[0].lower);
    try std.testing.expectEqual(@as(f64, 3), r0.tightened.variables.items[0].upper);

    // 4. Synthetic saturating clock + max_time_ns budget stop.
    const JumpClock = struct {
        calls: usize = 0,
        fn now(raw: *anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.calls += 1;
            return if (self.calls == 1) 0 else @as(i128, std.math.maxInt(u64)) * 2;
        }
    };
    var clk = JumpClock{};
    var bstats = rp.Stats{ .presolve_ns = std.math.maxInt(u64) - 10 };
    var rb_res = try rp.presolve(g, &m0, .{ .max_rounds = 5, .max_time_ns = 100, .clock = .{ .context = &clk, .now = JumpClock.now } }, &bstats);
    defer rb_res.deinit();
    try std.testing.expectEqual(@as(usize, 1), bstats.stopped_budget);
    try std.testing.expectEqual(std.math.maxInt(u64), bstats.presolve_ns);
}

test "subtree node exact-GMI stops cleanly on cut, time, and node budgets" {
    var m = try subtreeCutModel(g);
    defer m.deinit();

    // 1. Cut budget stops subtree node exact-GMI cleanly.
    var s_cut = try m.solveMilp(.{
        .cuts = false,
        .pump_iterations = 0,
        .strong_candidates = 0,
        .exact_gmi = true,
        .exact_gmi_max_rounds = 0,
        .exact_gmi_node_max_depth = 2,
        .exact_gmi_node_max_rounds = 4,
        .exact_gmi_options = .{ .max_total_cuts = 1, .max_cuts_per_round = 1 },
    });
    defer s_cut.deinit();
    try std.testing.expectEqual(milp.Status.optimal, s_cut.status);
    try std.testing.expectEqual(@as(f64, -2), s_cut.objective);
    try std.testing.expectEqual(@as(usize, 1), s_cut.exact_gmi_stats.admitted);
    try std.testing.expectEqual(@as(usize, 1), s_cut.exact_gmi_stats.node_admitted);
    try std.testing.expect(s_cut.exact_gmi_stats.stopped_budget > 0);

    // 2. Time budget stops subtree node exact-GMI cleanly.
    const TickClock = struct {
        ticks: i128 = 0,
        fn now(raw: *anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.ticks += 100;
            return self.ticks;
        }
    };
    var clk = TickClock{};
    var s_time = try m.solveMilp(.{
        .cuts = false,
        .pump_iterations = 0,
        .strong_candidates = 0,
        .exact_gmi = true,
        .exact_gmi_max_rounds = 0,
        .exact_gmi_node_max_depth = 2,
        .exact_gmi_node_max_rounds = 4,
        .exact_gmi_options = .{ .clock = .{ .context = &clk, .now = TickClock.now }, .max_time_ns = 250 },
    });
    defer s_time.deinit();
    try std.testing.expectEqual(milp.Status.optimal, s_time.status);
    try std.testing.expectEqual(@as(f64, -2), s_time.objective);
    try std.testing.expect(s_time.exact_gmi_stats.stopped_budget > 0);

    // 3. Node budget stops subtree node exact-GMI cleanly.
    var s_node = try m.solveMilp(.{
        .cuts = false,
        .pump_iterations = 0,
        .strong_candidates = 0,
        .max_nodes = 3,
        .exact_gmi = true,
        .exact_gmi_max_rounds = 0,
        .exact_gmi_node_max_depth = 2,
        .exact_gmi_node_max_rounds = 4,
    });
    defer s_node.deinit();
    try std.testing.expectEqual(milp.Status.node_limit, s_node.status);
    try std.testing.expect(s_node.exact_gmi_stats.stopped_budget > 0);
}

test "exact_presolve with exact_gmi=false recovers 1-ULP non-dyadic boundary fl_down(1/5) -> 0.2" {
    // Regression test for v0.1.5 audit observation #1:
    // min z + x s.t. 5*z >= 1, x in {0, 1}, z in [0, 10] continuous.
    // exact_presolve = true tightens z.lower from 0 to fl_down(1/5) = 0.19999999999999998 (1 ULP below 1/5).
    // When fixed-integer repair returns z = fl_down(1/5), 5 * fl_down(1/5) < 1 fails zero-tolerance
    // record(), and recordContinuousNeighbors (now enabled for exact_presolve even when exact_gmi = false!)
    // steps +1 ULP to z = 0.2 (where 5 * 0.2 > 1 in binary64, passing zero-tolerance feasible())!
    var m = model.Model.init(g);
    defer m.deinit();
    _ = try m.addBinary(1);
    _ = try m.addVar(0, 10, 1);
    _ = try m.addConstraint(&.{.{ .variable = 1, .coefficient = 5 }}, 1, model.inf);

    for ([_]usize{ 1, 4 }) |threads| {
        var sol = try m.solveMilp(.{
            .cuts = false,
            .pump_iterations = 0,
            .threads = threads,
            .exact_presolve = true,
            .exact_gmi = false,
            .exact_dual_bound = true,
        });
        defer sol.deinit();
        try std.testing.expectEqual(milp.Status.optimal, sol.status);
        try std.testing.expect(milp.feasible(&m, sol.x, 0, true));
        try std.testing.expectEqual(@as(f64, 0), sol.x[0]);
        try std.testing.expectEqual(@as(f64, 0.2), sol.x[1]);
        try std.testing.expectApproxEqAbs(@as(f64, 0.2), sol.objective, 1e-15);
    }
}

test "reliability=1 performs pre-observation strong probe on unobserved candidates and maintains 1T == 4T" {
    // Regression test for v0.1.5 audit observation #2:
    // With two unobserved fractional binary variables at root and `reliability = 1, strong_candidates = 2`,
    // `.reliability` must evaluate BOTH candidates at root (root=1 + 2*2=4 child relaxations >= 5 nodes on root step),
    // whereas `.pseudocost` evaluates only the single chosen candidate (root=1 + 2=3 nodes when children are integral!).
    var m = model.Model.init(g);
    defer m.deinit();
    _ = try m.addBinary(-5);
    _ = try m.addBinary(-4);
    _ = try m.addBinary(-3);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 2 }, .{ .variable = 1, .coefficient = 2 } }, -model.inf, 1);
    _ = try m.addConstraint(&.{ .{ .variable = 1, .coefficient = 2 }, .{ .variable = 2, .coefficient = 2 } }, -model.inf, 1);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 2 }, .{ .variable = 2, .coefficient = 2 } }, -model.inf, 1);

    var s_pc = try m.solveMilp(.{ .cuts = false, .pump_iterations = 0, .branching = .pseudocost });
    defer s_pc.deinit();
    var s_rel1_1t = try m.solveMilp(.{ .cuts = false, .pump_iterations = 0, .branching = .reliability, .reliability = 1, .strong_candidates = 2, .threads = 1 });
    defer s_rel1_1t.deinit();
    var s_rel1_4t = try m.solveMilp(.{ .cuts = false, .pump_iterations = 0, .branching = .reliability, .reliability = 1, .strong_candidates = 2, .threads = 4 });
    defer s_rel1_4t.deinit();

    try std.testing.expectEqual(milp.Status.optimal, s_rel1_1t.status);
    try std.testing.expectEqual(s_pc.objective, s_rel1_1t.objective);
    // `reliability = 1` with `strong_candidates = 2` probes the 2nd unobserved candidate at root (unlike pseudocost)!
    try std.testing.expect(s_rel1_1t.nodes > s_pc.nodes);
    try std.testing.expectEqual(s_rel1_1t.nodes, s_rel1_4t.nodes);
    try std.testing.expectEqual(@as(u64, @bitCast(s_rel1_1t.objective)), @as(u64, @bitCast(s_rel1_4t.objective)));
}

test "exact 0-1 binary probing deduces forced fixings, global conflicts, and branch-union continuous bounds" {
    // 1. One-sided conflict fixing where plain FBBT cannot fix b:
    //    b in {0, 1}, y integer in [0, 3]:
    //      2*y - 4*b >= -3   (b=0 => 2*y >= -3 => y >= 0; b=1 => 2*y >= 1 => y >= 1)
    //      2*y + 6*b <= 7    (b=0 => 2*y <= 7 => y <= 3; b=1 => 2*y <= 1 => y <= 0 -> contradicts y >= 1!)
    //    Plain FBBT alone keeps y in [0, 3] and b in [0, 1] (since 6*b <= 7 - 0 => b <= 1 and 4*b <= 6 + 3 => b <= 1).
    //    With `probe_binary = true`: probing b = 1 derives y >= 1 and y <= 0 -> contradiction!
    //    So probing fixes b = 0!
    var m1 = model.Model.init(g);
    defer m1.deinit();
    _ = try m1.addBinary(-5); // b
    _ = try m1.addInteger(0, 3, 1); // y
    _ = try m1.addConstraint(&.{ .{ .variable = 1, .coefficient = 2 }, .{ .variable = 0, .coefficient = -4 } }, -3, model.inf);
    _ = try m1.addConstraint(&.{ .{ .variable = 1, .coefficient = 2 }, .{ .variable = 0, .coefficient = 6 } }, -model.inf, 7);

    var no_probe = try rp.presolve(g, &m1, .{ .probe_binary = false }, null);
    defer no_probe.deinit();
    try std.testing.expectEqual(@as(f64, 0), no_probe.tightened.variables.items[0].lower);
    try std.testing.expectEqual(@as(f64, 1), no_probe.tightened.variables.items[0].upper);

    var pstats = rp.Stats{};
    var with_probe = try rp.presolve(g, &m1, .{ .probe_binary = true }, &pstats);
    defer with_probe.deinit();
    try std.testing.expectEqual(rp.Status.tightened, with_probe.status);
    try std.testing.expect(try with_probe.verify(&m1));
    try std.testing.expectEqual(@as(f64, 0), with_probe.tightened.variables.items[0].lower);
    try std.testing.expectEqual(@as(f64, 0), with_probe.tightened.variables.items[0].upper);
    try std.testing.expectEqual(@as(usize, 1), pstats.probe_fixings);

    // 2. Both branches contradict -> global infeasibility (`binary_probe_conflict`)!
    //    2*y + 2*b = 1 with b in {0, 1}, y integer in [0, 2]:
    //    b=0 => 2*y = 1 (infeasible); b=1 => 2*y = -1 (infeasible)!
    //    Plain FBBT sees 2*y in [-1, 1] => y in [0, 0] and 2*b in [1 - 0, 1 - 0] => wait: plain FBBT catches 2*b=1!
    //    Use 2 integer vars y1, y2 so plain FBBT cannot fix b:
    //      b = 0 => 2*y1 = 1 (via 2*y1 + 4*b >= 1 and 2*y1 - 4*b <= 1)
    //      b = 1 => 2*y2 = 1 (via 2*y2 - 4*b >= -3 and 2*y2 + 4*b <= 5)
    var m2 = model.Model.init(g);
    defer m2.deinit();
    _ = try m2.addBinary(0); // b
    _ = try m2.addInteger(0, 2, 0); // y1
    _ = try m2.addInteger(0, 2, 0); // y2
    _ = try m2.addConstraint(&.{ .{ .variable = 1, .coefficient = 2 }, .{ .variable = 0, .coefficient = 4 } }, 1, model.inf);
    _ = try m2.addConstraint(&.{ .{ .variable = 1, .coefficient = 2 }, .{ .variable = 0, .coefficient = -4 } }, -model.inf, 1);
    _ = try m2.addConstraint(&.{ .{ .variable = 2, .coefficient = 2 }, .{ .variable = 0, .coefficient = -4 } }, -3, model.inf);
    _ = try m2.addConstraint(&.{ .{ .variable = 2, .coefficient = 2 }, .{ .variable = 0, .coefficient = 4 } }, -model.inf, 5);

    var plain2 = try rp.presolve(g, &m2, .{ .probe_binary = false }, null);
    defer plain2.deinit();
    try std.testing.expect(plain2.status != .infeasible);

    var cstats = rp.Stats{};
    var conf2 = try rp.presolve(g, &m2, .{ .probe_binary = true }, &cstats);
    defer conf2.deinit();
    try std.testing.expectEqual(rp.Status.infeasible, conf2.status);
    try std.testing.expectEqual(rp.ContradictionKind.binary_probe_conflict, conf2.contradiction_kind);
    try std.testing.expect(try conf2.verify(&m2));
    try std.testing.expectEqual(@as(usize, 1), cstats.probe_conflicts);

    // MILP `exact_probe = true` certifies infeasibility in 0 relaxation nodes!
    var sol2 = try m2.solveMilp(.{ .exact_probe = true });
    defer sol2.deinit();
    try std.testing.expectEqual(milp.Status.infeasible, sol2.status);
    try std.testing.expectEqual(@as(usize, 0), sol2.nodes);

    // 3. Both branches feasible -> outward union `[min(lo0, lo1), max(hi0, hi1)]` tightens non-dyadic continuous var!
    //    b in {0, 1}, z in [0, 10] continuous:
    //      b = 0 => 3*z in [1, 2] (z in [1/3, 2/3])
    //      b = 1 => 5*z in [2, 4] (z in [2/5, 4/5])
    //    Encode with big-M = 30:
    //      3*z + 30*b >= 1,  3*z - 30*b <= 2
    //      5*z - 50*b >= -48, 5*z + 50*b <= 54
    //    Plain FBBT keeps z in [0, 10] because big-M = 30/50 makes each row redundant on [0, 1]!
    //    Probing b = 0 gives z in [fl_down(1/3), fl_up(2/3)]; probing b = 1 gives z in [fl_down(2/5), fl_up(4/5)].
    //    Union gives z in [fl_down(1/3), fl_up(4/5)] — containing BOTH (0, 1/3) and (1, 4/5)!
    var m3 = model.Model.init(g);
    defer m3.deinit();
    _ = try m3.addBinary(0);
    _ = try m3.addVar(0, 10, 1);
    _ = try m3.addConstraint(&.{ .{ .variable = 1, .coefficient = 3 }, .{ .variable = 0, .coefficient = 30 } }, 1, model.inf);
    _ = try m3.addConstraint(&.{ .{ .variable = 1, .coefficient = 3 }, .{ .variable = 0, .coefficient = -30 } }, -model.inf, 2);
    _ = try m3.addConstraint(&.{ .{ .variable = 1, .coefficient = 5 }, .{ .variable = 0, .coefficient = -50 } }, -48, model.inf);
    _ = try m3.addConstraint(&.{ .{ .variable = 1, .coefficient = 5 }, .{ .variable = 0, .coefficient = 50 } }, -model.inf, 54);

    var plain3 = try rp.presolve(g, &m3, .{ .probe_binary = false }, null);
    defer plain3.deinit();
    try std.testing.expectEqual(@as(f64, 0), plain3.tightened.variables.items[1].lower);
    try std.testing.expectEqual(@as(f64, 10), plain3.tightened.variables.items[1].upper);

    var ustats = rp.Stats{};
    var union3 = try rp.presolve(g, &m3, .{ .probe_binary = true }, &ustats);
    defer union3.deinit();
    try std.testing.expectEqual(rp.Status.tightened, union3.status);
    try std.testing.expect(try union3.verify(&m3));
    const z_lo = union3.tightened.variables.items[1].lower;
    const z_hi = union3.tightened.variables.items[1].upper;
    try std.testing.expect(z_lo > 0.3 and wideLe(fd(z_lo), wn(1, 3)));
    try std.testing.expect(z_hi < 0.9 and wideLe(wn(4, 5), fd(z_hi)));
    try std.testing.expect(ustats.probe_bound_tightenings >= 2);
    try std.testing.expect(sourceSatisfiedWide(&union3.tightened, &.{ wn(0, 1), wn(1, 3) }));
    try std.testing.expect(sourceSatisfiedWide(&union3.tightened, &.{ wn(1, 1), wn(4, 5) }));
}

fn oomBinaryProbing(a: std.mem.Allocator) !void {
    var m = model.Model.init(a);
    defer m.deinit();
    _ = try m.addBinary(-5);
    _ = try m.addInteger(0, 3, 1);
    _ = try m.addConstraint(&.{ .{ .variable = 1, .coefficient = 2 }, .{ .variable = 0, .coefficient = 2 } }, 3, model.inf);
    _ = try m.addConstraint(&.{ .{ .variable = 1, .coefficient = 2 }, .{ .variable = 0, .coefficient = 6 } }, -model.inf, 7);
    const st = rp.tightenInPlace(&m, .{ .probe_binary = true }, null) catch |err| {
        try std.testing.expectEqual(@as(f64, 0), m.variables.items[0].lower);
        try std.testing.expectEqual(@as(f64, 1), m.variables.items[0].upper);
        return err;
    };
    try std.testing.expectEqual(rp.Status.tightened, st);
    try std.testing.expectEqual(@as(f64, 0), m.variables.items[0].upper);
}

test "exhaustive OOM exact 0-1 binary probing and tightenInPlace rollback" {
    try std.testing.checkAllAllocationFailures(g, oomBinaryProbing, .{});
}
