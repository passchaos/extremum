const std = @import("std");
const ec = @import("exact_cover.zig");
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

fn checkProofAgainstAllBinaryPoints(m: *const model.Model, terms: []const model.Term, rhs: f64) !usize {
    const n = m.variables.items.len;
    std.debug.assert(n <= 12);
    var checked: usize = 0;
    const rhs_w = fd(rhs);
    for (0..(@as(usize, 1) << @intCast(n))) |mask| {
        var pt: [12]Wide = undefined;
        for (0..n) |j| {
            pt[j] = if ((mask >> @as(u6, @intCast(j))) & 1 != 0) .{ .n = 1 } else .{ .n = 0 };
        }
        var row_ok = true;
        for (m.constraints.items) |r| {
            var sum = Wide{ .n = 0 };
            for (r.terms) |t| sum = wa(sum, wm(fd(t.coefficient), pt[t.variable]));
            if (std.math.isFinite(r.lower) and !wideLe(fd(r.lower), sum)) row_ok = false;
            if (std.math.isFinite(r.upper) and !wideLe(sum, fd(r.upper))) row_ok = false;
        }
        if (!row_ok) continue;
        checked += 1;
        var cut_lhs = Wide{ .n = 0 };
        for (terms) |t| cut_lhs = wa(cut_lhs, wm(fd(t.coefficient), pt[t.variable]));
        try std.testing.expect(wideLe(cut_lhs, rhs_w));
    }
    return checked;
}

test "exact cover preserves v0.1.1 extreme-scale 1e16 + 3 + 3 <= 1e16 + 4 without false cover" {
    // Critical regression check: in binary64, `1e16 + 3 == 1e16 + 2` if naively rounded!
    // Here `1e16 * x0 + 3 * x1 + 3 * x2 <= 10000000000000004` (`1e16 + 4`):
    // - `{0, 1, 2}` has exact sum `1e16 + 6 > 1e16 + 4` (minimal cover of size 3: `x0 + x1 + x2 <= 2`)
    // - `{0, 1}` has exact sum `1e16 + 3 <= 1e16 + 4` (NOT a cover! `(1, 1, 0)` IS feasible!).
    var m = model.Model.init(g);
    defer m.deinit();
    for (0..3) |_| _ = try m.addBinary(-1);
    _ = try m.addConstraint(
        &.{ .{ .variable = 0, .coefficient = 1e16 }, .{ .variable = 1, .coefficient = 3 }, .{ .variable = 2, .coefficient = 3 } },
        -model.inf,
        10000000000000004,
    );

    // Extreme-scale 1e16 exceeds default 1e-8 LP basis tolerance, so pass explicit fractional LP vertex (1, 1, 1/3):
    const x_ext = [_]f64{ 1.0, 1.0, 0.5 };
    var stats = ec.Stats{};
    var proof = try ec.deriveRow(g, &m, 0, .upper, &x_ext, .{ .lift = true }, &stats);
    defer proof.deinit();
    try std.testing.expect(try proof.verify(&m));
    try std.testing.expectEqual(@as(usize, 3), proof.cover_vars.len);
    try std.testing.expectEqual(@as(i128, 2), proof.exact_rhs);
    const checked = try checkProofAgainstAllBinaryPoints(&m, proof.terms, proof.rhs);
    try std.testing.expectEqual(@as(usize, 7), checked); // all 8 except (1,1,1)!

    // Also check `1e16 * x0 + 3 * x1 + 3 * x2 <= 10000000000000006` (`1e16 + 6`):
    // Exact sum of all 3 is `1e16 + 6 <= 1e16 + 6` => NO cover exists!
    var m2 = model.Model.init(g);
    defer m2.deinit();
    for (0..3) |_| _ = try m2.addBinary(-1);
    _ = try m2.addConstraint(
        &.{ .{ .variable = 0, .coefficient = 1e16 }, .{ .variable = 1, .coefficient = 3 }, .{ .variable = 2, .coefficient = 3 } },
        -model.inf,
        10000000000000006,
    );
    try std.testing.expectError(error.NoCover, ec.deriveRow(g, &m2, 0, .upper, &.{ 1, 1, 1 }, .{}, null));
}

test "exact sequential cover lifting strengthens minimal cover and passes exhaustive 0-1 oracle" {
    // Classic lifted cover example:
    //   5*x0 + 5*x1 + 5*x2 + 9*x3 + 12*x4 <= 12
    // At LP point x_lp = (0.8, 0.8, 0.8, 0.0, 0.0):
    // - Minimal cover C = {0, 1, 2} (5 + 5 + 5 = 15 > 12, any two sum to 10 <= 12), base cut: x0 + x1 + x2 <= 2.
    // - Sequential lifting of x4 (w=12): rem_cap = 12 - 12 = 0 => max on C is 0 => alpha_4 = 2 - 0 = 2!
    // - Sequential lifting of x3 (w=9): rem_cap = 12 - 9 = 3 => max on C u {4} is 0 (since min weight is 5 > 3) => alpha_3 = 2 - 0 = 2!
    // Lifted cut: x0 + x1 + x2 + 2*x3 + 2*x4 <= 2!
    var m = model.Model.init(g);
    defer m.deinit();
    const costs = [_]f64{ -4, -4, -4, -6, -7 };
    for (costs) |c| _ = try m.addBinary(c);
    _ = try m.addConstraint(&.{
        .{ .variable = 0, .coefficient = 5 },
        .{ .variable = 1, .coefficient = 5 },
        .{ .variable = 2, .coefficient = 5 },
        .{ .variable = 3, .coefficient = 9 },
        .{ .variable = 4, .coefficient = 12 },
    }, -model.inf, 12);

    const x_lp = [_]f64{ 0.8, 0.8, 0.8, 0.0, 0.0 };
    var stats = ec.Stats{};
    var proof = try ec.deriveRow(g, &m, 0, .upper, &x_lp, .{ .lift = true }, &stats);
    defer proof.deinit();
    try std.testing.expect(try proof.verify(&m));
    try std.testing.expectEqual(@as(usize, 3), proof.cover_vars.len);
    try std.testing.expectEqual(@as(i128, 1), proof.source_coeffs[0]);
    try std.testing.expectEqual(@as(i128, 1), proof.source_coeffs[1]);
    try std.testing.expectEqual(@as(i128, 1), proof.source_coeffs[2]);
    try std.testing.expectEqual(@as(i128, 2), proof.source_coeffs[3]);
    try std.testing.expectEqual(@as(i128, 2), proof.source_coeffs[4]);
    try std.testing.expectEqual(@as(i128, 2), proof.exact_rhs);
    try std.testing.expectEqual(@as(usize, 2), stats.lifted_variables);

    const checked = try checkProofAgainstAllBinaryPoints(&m, proof.terms, proof.rhs);
    try std.testing.expect(checked > 0);

    // Without lifting (`lift = false`), non-cover coefficients remain 0:
    var unlifted = try ec.deriveRow(g, &m, 0, .upper, &x_lp, .{ .lift = false }, null);
    defer unlifted.deinit();
    try std.testing.expect(try unlifted.verify(&m));
    try std.testing.expectEqual(@as(i128, 0), unlifted.source_coeffs[3]);
    try std.testing.expectEqual(@as(i128, 0), unlifted.source_coeffs[4]);
}

test "exact cover handles negative binary complementation, >= lower rows, and bounded continuous/integer relaxation" {
    // Mixed constraint:
    //   x0, x1, x2 in {0, 1}, z continuous in [1, 4], w integer in [2, 5]
    //   Row (lower-bounded >=):  6*x0 - 5*x1 + 4*x2 + 2*z - 1*w >= 5
    // Flip (`sign = .lower`):
    //   -6*x0 + 5*x1 - 4*x2 - 2*z + 1*w <= -5
    // Relax continuous z (coeff -2 < 0 => uses z.upper = 4: min(-2*z) = -8, cap -= -8 => +8)
    // Relax integer w (coeff +1 > 0 => uses w.lower = 2: min(+1*w) = +2, cap -= +2 => -2)
    // Complement x0 (coeff -6 < 0 => y0 = 1 - x0, w0 = 6, cap += 6)
    // Keep x1 (coeff +5 > 0 => y1 = x1, w1 = 5)
    // Complement x2 (coeff -4 < 0 => y2 = 1 - x2, w2 = 4, cap += 4)
    // Total capacity = -5 - (-8) - 2 + 6 + 4 = 11!
    // Knapsack: 6*y0 + 5*y1 + 4*y2 <= 11!
    // Minimal cover C = {0, 1, 2} (6 + 5 + 4 = 15 > 11; 6+5=11 <= 11, 6+4=10 <= 11, 5+4=9 <= 11)!
    // Cut in y: y0 + y1 + y2 <= 2
    // Un-complement (y0 = 1 - x0, y1 = x1, y2 = 1 - x2):
    //   (1 - x0) + x1 + (1 - x2) <= 2  <=>  -x0 + x1 - x2 <= 0!
    // Check soundness on original row `6*x0 - 5*x1 + 4*x2 + 2*z - w >= 5` with z <= 4, w >= 2 (so 2*z - w <= 6):
    // If x0 = 0, x1 = 1, x2 = 0 (which violates -x0 + x1 - x2 <= 0 since +1 > 0):
    //   LHS <= 0 - 5 + 0 + 8 - 2 = 1 < 5 (INFEASIBLE!). Every feasible point indeed satisfies `-x0 + x1 - x2 <= 0`!
    var m = model.Model.init(g);
    defer m.deinit();
    _ = try m.addBinary(2); // x0
    _ = try m.addBinary(-3); // x1
    _ = try m.addBinary(2); // x2
    _ = try m.addVar(1, 4, 0); // z
    _ = try m.addInteger(2, 5, 0); // w
    _ = try m.addConstraint(&.{
        .{ .variable = 0, .coefficient = 6 },
        .{ .variable = 1, .coefficient = -5 },
        .{ .variable = 2, .coefficient = 4 },
        .{ .variable = 3, .coefficient = 2 },
        .{ .variable = 4, .coefficient = -1 },
    }, 5, model.inf);

    // LP point x0 = 0.1, x1 = 0.9, x2 = 0.1, z = 4, w = 2 -> -0.1 + 0.9 - 0.1 = 0.7 > 0 (violated!)
    const x_lp = [_]f64{ 0.1, 0.9, 0.1, 4.0, 2.0 };
    var proof = try ec.deriveRow(g, &m, 0, .lower, &x_lp, .{}, null);
    defer proof.deinit();
    try std.testing.expect(try proof.verify(&m));
    try std.testing.expect(try proof.capacity.eql(q(11, 1)));
    try std.testing.expectEqual(@as(i128, -1), proof.source_coeffs[0]);
    try std.testing.expectEqual(@as(i128, 1), proof.source_coeffs[1]);
    try std.testing.expectEqual(@as(i128, -1), proof.source_coeffs[2]);
    try std.testing.expectEqual(@as(i128, 0), proof.exact_rhs);

    // Exhaustively check all 8 binary assignments x (0..7) x extreme continuous/integer corners z in {1, 4}, w in {2, 5}:
    for (0..8) |mask| for ([_]f64{ 1, 4 }) |zv| for ([_]f64{ 2, 5 }) |wv| {
        const pt = [_]Wide{
            .{ .n = @intCast(mask & 1) },
            .{ .n = @intCast((mask >> 1) & 1) },
            .{ .n = @intCast((mask >> 2) & 1) },
            fd(zv),
            fd(wv),
        };
        const lhs = wa(wa(wa(wm(wn(6, 1), pt[0]), wm(wn(-5, 1), pt[1])), wm(wn(4, 1), pt[2])), wa(wm(wn(2, 1), pt[3]), wm(wn(-1, 1), pt[4])));
        if (wideLe(wn(5, 1), lhs)) {
            var cut_val = Wide{ .n = 0 };
            for (proof.terms) |t| cut_val = wa(cut_val, wm(fd(t.coefficient), pt[t.variable]));
            try std.testing.expect(wideLe(cut_val, fd(proof.rhs)));
        }
    };
}

test "CoverProof.verify negative controls reject non-minimal cover, over-lifted alpha, unbounded continuous, and tampered bytes" {
    var m = model.Model.init(g);
    defer m.deinit();
    for (0..4) |_| _ = try m.addBinary(-1);
    _ = try m.addConstraint(&.{
        .{ .variable = 0, .coefficient = 5 },
        .{ .variable = 1, .coefficient = 5 },
        .{ .variable = 2, .coefficient = 5 },
        .{ .variable = 3, .coefficient = 8 },
    }, -model.inf, 12);

    const x_lp = [_]f64{ 0.8, 0.8, 0.8, 0.0 };
    var proof = try ec.deriveRow(g, &m, 0, .upper, &x_lp, .{ .lift = true }, null);
    defer proof.deinit();
    try std.testing.expect(try proof.verify(&m));
    // Here C = {0, 1, 2} (rhs=2), item 3 (w=8) has rem_cap = 4 < 5 => z_3* = 0 => valid alpha_3 = 2.
    // Wait: let's test an item with w=6 so rem_cap = 6 >= 5 => z_3* = 1 => max valid alpha_3 = 1, and forge alpha_3 = 2!
    var m2 = model.Model.init(g);
    defer m2.deinit();
    for (0..4) |_| _ = try m2.addBinary(-1);
    _ = try m2.addConstraint(&.{
        .{ .variable = 0, .coefficient = 5 },
        .{ .variable = 1, .coefficient = 5 },
        .{ .variable = 2, .coefficient = 5 },
        .{ .variable = 3, .coefficient = 6 },
    }, -model.inf, 12);
    var p2 = try ec.deriveRow(g, &m2, 0, .upper, &x_lp, .{ .lift = true }, null);
    defer p2.deinit();
    try std.testing.expect(try p2.verify(&m2));
    try std.testing.expectEqual(@as(i128, 1), p2.lifted_coeffs[3]);

    // 1. Forge over-lifted coefficient alpha_3 = 2 (invalid for (1, 0, 0, 1) which has weight 5+6=11 <= 12!):
    p2.lifted_coeffs[3] = 2;
    p2.source_coeffs[3] = 2;
    p2.terms[3].coefficient = 2;
    try std.testing.expect(!try p2.verify(&m2));
    p2.lifted_coeffs[3] = 1;
    p2.source_coeffs[3] = 1;
    p2.terms[3].coefficient = 1;
    try std.testing.expect(try p2.verify(&m2));

    // 2. Forge stored float RHS or coefficient mismatch:
    p2.rhs = 1;
    try std.testing.expect(!try p2.verify(&m2));
    p2.rhs = 2;
    p2.terms[0].coefficient = 2;
    try std.testing.expect(!try p2.verify(&m2));
    p2.terms[0].coefficient = 1;
    try std.testing.expect(try p2.verify(&m2));

    // 3. Unbounded continuous variable that could relax the knapsack MUST fail closed (`UnboundedNonBinary`):
    var mu = model.Model.init(g);
    defer mu.deinit();
    _ = try mu.addBinary(-1);
    _ = try mu.addBinary(-1);
    _ = try mu.addVar(-model.inf, 0, 0); // z <= 0, lower = -inf!
    // 2*x0 + 2*x1 + z <= 1: since z can go to -inf, x0=1, x1=1, z=-3 IS FEASIBLE! Must NOT emit x0+x1 <= 1!
    _ = try mu.addConstraint(&.{ .{ .variable = 0, .coefficient = 2 }, .{ .variable = 1, .coefficient = 2 }, .{ .variable = 2, .coefficient = 1 } }, -model.inf, 1);
    try std.testing.expectError(error.UnboundedNonBinary, ec.deriveRow(g, &mu, 0, .upper, &.{ 0.8, 0.8, 0 }, .{}, null));
}

const CoverMutationKind = enum {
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

fn runCoverClockMutation(kind: CoverMutationKind, at: usize) !void {
    var m = model.Model.init(g);
    defer m.deinit();
    for (0..3) |_| _ = try m.addBinary(-1);
    _ = try m.addConstraint(&.{
        .{ .variable = 0, .coefficient = 4 },
        .{ .variable = 1, .coefficient = 4 },
        .{ .variable = 2, .coefficient = 4 },
    }, -model.inf, 6);
    var lp = try m.solveLp(.{});
    defer lp.deinit();

    const Observer = struct {
        target: *model.Model,
        kind: CoverMutationKind,
        at: usize,
        calls: usize = 0,
        fn now(raw: *anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.calls += 1;
            if (self.calls == self.at) {
                switch (self.kind) {
                    .var_lower => self.target.variables.items[0].lower = 1,
                    .var_upper => self.target.variables.items[0].upper = 0,
                    .var_cost => self.target.variables.items[0].cost = -5,
                    .var_kind => self.target.variables.items[0].kind = .integer,
                    .row_lower => self.target.constraints.items[0].lower = 0,
                    .row_upper => self.target.constraints.items[0].upper = 12,
                    .row_coeff => self.target.constraints.items[0].terms[0].coefficient = 2,
                    .row_add => _ = self.target.addConstraint(&.{.{ .variable = 0, .coefficient = 1 }}, -model.inf, 1) catch {},
                    .obj_offset => self.target.objective_offset = 3,
                    .obj_sense => self.target.objective_sense = .maximize,
                    .add_quad => self.target.setQuadratic(&.{.{ .row = 0, .col = 0, .value = 2 }}) catch {},
                    .add_cone => self.target.addSecondOrderCone(0, 1, 2, 1) catch {},
                }
            }
            return @intCast(self.calls * 10);
        }
    };

    var obs = Observer{ .target = &m, .kind = kind, .at = at };
    var stats = ec.Stats{};
    const opts = ec.Options{ .clock = .{ .context = &obs, .now = Observer.now }, .max_time_ns = 1_000_000 };
    const added = try ec.separate(&m, &lp, 8, opts, &stats);
    if (at != 0 and at <= obs.calls) {
        try std.testing.expectEqual(@as(usize, 0), added);
        try std.testing.expectEqual(@as(usize, 0), stats.admitted);
        try std.testing.expect(stats.rejected_source > 0);
    } else {
        try std.testing.expectEqual(@as(usize, 1), added);
        try std.testing.expectEqual(@as(usize, 2), m.constraints.items.len);
    }
    if (at == 0) try std.testing.expect(obs.calls >= 6);
}

test "exact cover Clock.now source mutation aborts atomic batch admission across all 12 mutation classes" {
    inline for (std.meta.fields(CoverMutationKind)) |field| {
        const kind: CoverMutationKind = @enumFromInt(field.value);
        for (0..9) |at| {
            try runCoverClockMutation(kind, at);
        }
    }
}

test "singleton minimal cover |C|==1 verifies and solves across .upper, .lower, cap==0, and 32-round presolve chain" {
    // 1. `.upper` singleton cover: 5*x0 + 2*x1 <= 4, min -10*x0 - x1 (LP x = (0.8, 0.0) -> C = {0}, x0 <= 0)
    {
        var m = model.Model.init(g);
        defer m.deinit();
        _ = try m.addBinary(-10);
        _ = try m.addBinary(-1);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 5 },
            .{ .variable = 1, .coefficient = 2 },
        }, -model.inf, 4);

        var proof = try ec.deriveRow(g, &m, 0, .upper, &.{ 0.8, 0.0 }, .{ .lift = true }, null);
        defer proof.deinit();
        try std.testing.expect(try proof.verify(&m));
        try std.testing.expectEqual(@as(usize, 1), proof.cover_vars.len);
        try std.testing.expectEqual(@as(i128, 1), proof.source_coeffs[0]);
        try std.testing.expectEqual(@as(i128, 0), proof.source_coeffs[1]);
        try std.testing.expectEqual(@as(i128, 0), proof.exact_rhs);
        _ = try checkProofAgainstAllBinaryPoints(&m, proof.terms, proof.rhs);

        // Negative control on |C| == 1: forging non-cover lifted_coeffs[1] = 1 (> cover_rhs = 0) must fail verify()!
        const orig_lift = proof.lift_order;
        var fake_lift = [_]usize{1};
        proof.lift_order = &fake_lift;
        proof.lifted_coeffs[1] = 1;
        proof.source_coeffs[1] = 1;
        try std.testing.expect(!try proof.verify(&m));
        proof.lift_order = orig_lift;
        proof.lifted_coeffs[1] = 0;
        proof.source_coeffs[1] = 0;
        try std.testing.expect(try proof.verify(&m));

        var lp = try m.solveLp(.{});
        defer lp.deinit();
        var m_sep = try m.clone(g);
        defer m_sep.deinit();
        var cstats = ec.Stats{};
        try std.testing.expectEqual(@as(usize, 1), try ec.separate(&m_sep, &lp, 8, .{}, &cstats));

        for ([_]bool{ false, true }) |use_cuts| {
            var sol = try m.solveMilp(.{ .cuts = use_cuts, .pump_iterations = 0, .exact_cover = true });
            defer sol.deinit();
            try std.testing.expectEqual(milp.Status.optimal, sol.status);
            try std.testing.expectEqual(@as(f64, -1), sol.objective);
            try std.testing.expect(milp.feasible(&m, sol.x, 0, true));
        }
    }

    // 2. `.lower` complemented singleton cover with default `cuts = true, exact_cover = true` (1T & 4T):
    //    min 20*x0 - 10*x1 - 10*x2  s.t.  5*x0 - 2*x1 >= 1,  2*x1 + 2*x2 <= 3
    //    Flip row 0: -5*x0 + 2*x1 <= -1 -> y0 = 1 - x0, 5*y0 + 2*x1 <= 4 -> C = {0}, y0 <= 0 -> -x0 <= -1!
    {
        var m = model.Model.init(g);
        defer m.deinit();
        _ = try m.addBinary(20);
        _ = try m.addBinary(-10);
        _ = try m.addBinary(-10);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 5 },
            .{ .variable = 1, .coefficient = -2 },
        }, 1, model.inf);
        _ = try m.addConstraint(&.{
            .{ .variable = 1, .coefficient = 2 },
            .{ .variable = 2, .coefficient = 2 },
        }, -model.inf, 3);

        var proof_lo = try ec.deriveRow(g, &m, 0, .lower, &.{ 0.4, 0.5, 1.0 }, .{ .lift = true }, null);
        defer proof_lo.deinit();
        try std.testing.expect(try proof_lo.verify(&m));
        try std.testing.expectEqual(@as(usize, 1), proof_lo.cover_vars.len);
        try std.testing.expectEqual(@as(i128, -1), proof_lo.source_coeffs[0]);
        try std.testing.expectEqual(@as(i128, -1), proof_lo.exact_rhs);
        _ = try checkProofAgainstAllBinaryPoints(&m, proof_lo.terms, proof_lo.rhs);

        for ([_]bool{ true, false }) |use_cuts| {
            for ([_]usize{ 1, 4 }) |threads| {
                var sol = try m.solveMilp(.{ .cuts = use_cuts, .exact_cover = true, .threads = threads });
                defer sol.deinit();
                try std.testing.expectEqual(milp.Status.optimal, sol.status);
                try std.testing.expectEqual(@as(f64, 10), sol.objective);
                try std.testing.expect(milp.feasible(&m, sol.x, 0, true));
            }
        }
    }

    // 3. `capacity == 0` singleton cover: 2*x0 + 3*x1 <= 0 at x_lp = (0.5, 0.0) -> x0 <= 0
    {
        var m = model.Model.init(g);
        defer m.deinit();
        _ = try m.addBinary(-1);
        _ = try m.addBinary(-1);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 2 },
            .{ .variable = 1, .coefficient = 3 },
        }, -model.inf, 0);

        var proof0 = try ec.deriveRow(g, &m, 0, .upper, &.{ 0.5, 0.0 }, .{}, null);
        defer proof0.deinit();
        try std.testing.expect(try proof0.verify(&m));
        try std.testing.expectEqual(@as(usize, 1), proof0.cover_vars.len);
        try std.testing.expectEqual(@as(i128, 0), proof0.exact_rhs);
    }

    // 4. 32-round continuous presolve chain feeding singleton cover after round 32 (`5*x0 + 2*x1 - 4*z_31 <= -1`, `z_0 <= 1`
    //    gives `5*x0 + 2*x1 <= 3` -> singleton cover `C = {0}` with dyadic `z_31 >= 0.75`, plus non-dyadic `-5*z_31` check):
    {
        var m = model.Model.init(g);
        defer m.deinit();
        _ = try m.addBinary(-10);
        _ = try m.addBinary(-1);
        const L: usize = 32;
        for (0..L) |_| _ = try m.addVar(0, 10, 0);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 5 },
            .{ .variable = 1, .coefficient = 2 },
            .{ .variable = 2 + L - 1, .coefficient = -4 },
        }, -model.inf, -1);
        var k: usize = L - 1;
        while (k >= 1) : (k -= 1) {
            _ = try m.addConstraint(&.{
                .{ .variable = 2 + k, .coefficient = 1 },
                .{ .variable = 2 + k - 1, .coefficient = -1 },
            }, -model.inf, 0);
        }
        _ = try m.addConstraint(&.{.{ .variable = 2, .coefficient = 1 }}, -model.inf, 1);

        var s_pre = try m.solveMilp(.{ .exact_presolve = true, .exact_cover = true });
        defer s_pre.deinit();
        try std.testing.expectEqual(milp.Status.optimal, s_pre.status);
        try std.testing.expectEqual(@as(f64, -1), s_pre.objective);
        try std.testing.expect(s_pre.exact_cover_stats.admitted >= 1);
        try std.testing.expect(milp.feasible(&m, s_pre.x, 0, true));

        var s_prb = try m.solveMilp(.{ .exact_probe = true, .exact_cover = true });
        defer s_prb.deinit();
        try std.testing.expectEqual(milp.Status.optimal, s_prb.status);
        try std.testing.expectEqual(@as(f64, -1), s_prb.objective);
        try std.testing.expect(milp.feasible(&m, s_prb.x, 0, true));

        // With `-5*z_31` (32 continuous vars > 8-axis neighbor cap at non-dyadic 3/5), verify `exact_cover = true`
        // separates the singleton cover cleanly and fails closed at search with `IntegralRelaxationNumericalFailure`
        // (NEVER `InvalidCoverProof`):
        m.constraints.items[0].terms[2].coefficient = -5;
        try std.testing.expectError(error.IntegralRelaxationNumericalFailure, m.solveMilp(.{ .exact_presolve = true, .exact_cover = true }));
    }
}

fn oomExactCoverMilp(a: std.mem.Allocator) !void {
    var m = model.Model.init(a);
    defer m.deinit();
    const costs = [_]f64{ -4, -4, -4, -6, -7 };
    for (costs) |c| _ = try m.addBinary(c);
    _ = try m.addConstraint(&.{
        .{ .variable = 0, .coefficient = 5 },
        .{ .variable = 1, .coefficient = 5 },
        .{ .variable = 2, .coefficient = 5 },
        .{ .variable = 3, .coefficient = 9 },
        .{ .variable = 4, .coefficient = 12 },
    }, -model.inf, 12);

    var sol = try m.solveMilp(.{ .cuts = false, .pump_iterations = 0, .exact_cover = true, .exact_dual_bound = true });
    defer sol.deinit();
    try std.testing.expectEqual(milp.Status.optimal, sol.status);
    try std.testing.expectEqual(@as(f64, -8), sol.objective);
    try std.testing.expect(sol.exact_cover_stats.admitted > 0);
}

test "exhaustive OOM exact cover separation, lifting, and MILP integration" {
    try std.testing.checkAllAllocationFailures(g, oomExactCoverMilp, .{});
}

test "opt-in MILP exact_cover closes multi-knapsack root and maintains 1T == 4T parity on min and max" {
    for ([_]model.ObjectiveSense{ .minimize, .maximize }) |sense| {
        var m = model.Model.init(g);
        defer m.deinit();
        m.objective_sense = sense;
        const costs = [_]f64{ -4, -4, -4, -6, -7 };
        for (costs) |c| _ = try m.addBinary(c);
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 5 },
            .{ .variable = 1, .coefficient = 5 },
            .{ .variable = 2, .coefficient = 5 },
            .{ .variable = 3, .coefficient = 9 },
            .{ .variable = 4, .coefficient = 12 },
        }, -model.inf, 12);

        var no_cov = try m.solveMilp(.{ .cuts = false, .pump_iterations = 0, .strong_candidates = 0 });
        defer no_cov.deinit();
        var cov_1t = try m.solveMilp(.{ .cuts = false, .pump_iterations = 0, .strong_candidates = 0, .exact_cover = true, .threads = 1 });
        defer cov_1t.deinit();
        var cov_4t = try m.solveMilp(.{ .cuts = false, .pump_iterations = 0, .strong_candidates = 0, .exact_cover = true, .threads = 4 });
        defer cov_4t.deinit();

        try std.testing.expectEqual(milp.Status.optimal, cov_1t.status);
        try std.testing.expect(milp.feasible(&m, cov_1t.x, 0, true));
        try std.testing.expectEqual(@as(f64, -8), cov_1t.objective);
        try std.testing.expectEqual(@as(usize, 1), cov_1t.nodes);
        try std.testing.expect(no_cov.nodes > cov_1t.nodes);
        try std.testing.expectEqual(cov_1t.nodes, cov_4t.nodes);
        try std.testing.expectEqual(@as(u64, @bitCast(cov_1t.objective)), @as(u64, @bitCast(cov_4t.objective)));
    }
}
