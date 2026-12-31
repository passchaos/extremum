const std = @import("std");
const ct = @import("exact_coeff_tighten.zig");
const rb = @import("rational_basis.zig");
const model = @import("model.zig");
const milp = @import("milp.zig");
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

test "exact coeff tightening shrinks positive and negative big-M on <= and >= rows" {
    // 1. Positive coefficient on <= row (disjunctive big-M):
    //    s_a - s_b + 100*y <= 95, with s_a in [0, 30], s_b in [5, 40], y in {0, 1}.
    //    U_row = 30 - 5 + 100 = 125 > 95; U_{-y} = 25 < 95 -> delta = 70:
    //    y' = 100 - 70 = 30, rhs' = 95 - 70 = 25 -> s_a - s_b + 30*y <= 25!
    //    (At y=0: s_a - s_b <= 25, always true since max=25; at y=1: s_a - s_b <= -5, identical!)
    {
        var m = model.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0, 30, 0); // 0: s_a
        _ = try m.addVar(5, 40, 0); // 1: s_b
        _ = try m.addBinary(-1); // 2: y
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 1 },
            .{ .variable = 1, .coefficient = -1 },
            .{ .variable = 2, .coefficient = 100 },
        }, -model.inf, 95);

        var stats = ct.Stats{};
        var proof = try ct.deriveRow(g, &m, 0, .upper, .{}, &stats);
        defer proof.deinit();

        try std.testing.expect(try proof.verify(&m));
        try std.testing.expectEqual(@as(usize, 1), proof.steps.len);
        try std.testing.expectEqual(@as(usize, 2), proof.steps[0].variable);
        try std.testing.expect(try proof.steps[0].delta.eql(q(70, 1)));
        try std.testing.expect(try proof.tightened_coeffs[2].eql(q(30, 1)));
        try std.testing.expect(try proof.tightened_rhs.eql(q(25, 1)));
        try std.testing.expectEqual(@as(f64, 25), proof.rhs);
        try std.testing.expectEqual(@as(usize, 1), stats.positive_tightened);
        try std.testing.expectEqual(@as(usize, 0), stats.negative_tightened);
    }

    // 2. Negative coefficient on <= row (variable upper bound big-M):
    //    s - 10*y <= 0 with s in [0, 7], y in {0, 1}.
    //    U_row = 7 + 0 = 7 > 0; rhs - c_y = 0 - (-10) = 10 > 7 -> delta = 10 - 7 = 3:
    //    c_y' = -10 + 3 = -7, rhs' = 0 -> s - 7*y <= 0!
    {
        var m = model.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0, 7, -2); // 0: s continuous
        _ = try m.addBinary(8); // 1: y binary
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 1 },
            .{ .variable = 1, .coefficient = -10 },
        }, -model.inf, 0);

        var lp_before = try m.solveLp(.{});
        defer lp_before.deinit();
        try std.testing.expectApproxEqAbs(@as(f64, -8.4), lp_before.objective, 1e-9); // y=0.7

        var stats = ct.Stats{};
        const st = try ct.tightenInPlace(&m, .{}, &stats);
        try std.testing.expectEqual(ct.Status.tightened, st);
        try std.testing.expectEqual(@as(usize, 1), stats.rows_replaced);
        try std.testing.expectEqual(@as(usize, 1), stats.negative_tightened);

        var lp_after = try m.solveLp(.{});
        defer lp_after.deinit();
        try std.testing.expectApproxEqAbs(@as(f64, -6.0), lp_after.objective, 1e-9); // y=1.0! Root gap closed!
    }

    // 3. Mirrored >= row (disjunctive scheduling):
    //    s_a - s_b + 100*y >= 5 with s_a in [0, 20], s_b in [0, 30], y in {0, 1}.
    //    Canonical <=: -s_a + s_b - 100*y <= -5.
    //    U_row = 0 + 30 + 0 = 30 > -5; rhs - c_y = -5 + 100 = 95 > 30 -> delta = 65:
    //    c_y' = -35, rhs' = -5 -> in >= form: s_a - s_b + 35*y >= 5!
    {
        var m = model.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0, 20, 0); // 0: s_a
        _ = try m.addVar(0, 30, 0); // 1: s_b
        _ = try m.addBinary(0); // 2: y
        _ = try m.addConstraint(&.{
            .{ .variable = 0, .coefficient = 1 },
            .{ .variable = 1, .coefficient = -1 },
            .{ .variable = 2, .coefficient = 100 },
        }, 5, model.inf);

        var res = try ct.tighten(g, &m, .{}, null);
        defer res.deinit();
        try std.testing.expect(try res.verify(&m));
        try std.testing.expectEqual(ct.Status.tightened, res.status);
        try std.testing.expectEqual(@as(usize, 1), res.rows_replaced);
        const r = res.tightened.constraints.items[0];
        try std.testing.expectEqual(@as(f64, 5), r.lower);
        try std.testing.expect(!std.math.isFinite(r.upper));
        try std.testing.expectEqual(@as(f64, 35), r.terms[2].coefficient);
    }
}

test "multi-variable sequential tightening preserves exact feasible set on binary and fractional continuous points" {
    // Mixed positive + negative binary coefficients + continuous variable with fractional bounds:
    //   10*x0 - 10*x1 + 8*x2 + 1.5*s <= 6.5
    //   with x0, x1, x2 in {0, 1}, s in [0.5, 2.5].
    //   U_row = 10 + 0 + 8 + 1.5*2.5 = 21.75 > 6.5 -> surplus s_row = 15.25?
    //   Wait: use 20*x0 - 18*x1 + 16*x2 + 1.5*s <= 25.5 so surplus = 20 + 16 + 3.75 - 25.5 = 14.25 < 16, 18, 20!
    //   ALL THREE binary coefficients tighten simultaneously to +14.25, -14.25, +14.25!
    var m = model.Model.init(g);
    defer m.deinit();
    _ = try m.addBinary(-1); // 0: x0
    _ = try m.addBinary(1); // 1: x1
    _ = try m.addBinary(-1); // 2: x2
    _ = try m.addVar(0.5, 2.5, 0); // 3: s continuous
    _ = try m.addConstraint(&.{
        .{ .variable = 0, .coefficient = 20 },
        .{ .variable = 1, .coefficient = -18 },
        .{ .variable = 2, .coefficient = 16 },
        .{ .variable = 3, .coefficient = 1.5 },
    }, -model.inf, 25.5);

    var stats = ct.Stats{};
    var proof = try ct.deriveRow(g, &m, 0, .upper, .{}, &stats);
    defer proof.deinit();
    try std.testing.expect(try proof.verify(&m));
    try std.testing.expectEqual(@as(usize, 3), proof.steps.len);
    try std.testing.expectEqual(@as(usize, 2), stats.positive_tightened);
    try std.testing.expectEqual(@as(usize, 1), stats.negative_tightened);

    // Exhaustively check equivalence across ALL 8 binary assignments and rational non-integer continuous points!
    const s_samples = [_]Wide{
        wn(1, 2), wn(2, 3), wn(5, 6), wn(7, 6), wn(4, 3), wn(5, 3), wn(11, 6), wn(7, 3), wn(5, 2),
    };
    const orig_rhs = fd(25.5);
    const new_rhs = fd(proof.rhs);
    var checked: usize = 0;
    for (0..2) |x0| for (0..2) |x1| for (0..2) |x2| for (s_samples) |sv| {
        const pt = [_]Wide{ .{ .n = @intCast(x0) }, .{ .n = @intCast(x1) }, .{ .n = @intCast(x2) }, sv };
        var lhs_orig = Wide{ .n = 0 };
        for (m.constraints.items[0].terms) |t| lhs_orig = wa(lhs_orig, wm(fd(t.coefficient), pt[t.variable]));
        var lhs_new = Wide{ .n = 0 };
        for (proof.terms) |t| lhs_new = wa(lhs_new, wm(fd(t.coefficient), pt[t.variable]));
        try std.testing.expectEqual(wideLe(lhs_orig, orig_rhs), wideLe(lhs_new, new_rhs));
        checked += 1;
    };
    try std.testing.expectEqual(@as(usize, 8 * s_samples.len), checked);
}

test "two-sided rows append without overwriting, half-infinite rows handled, unbounded/redundant/nonlinear fail closed" {
    // 1. Two-sided ranged row: 2 <= 10*x0 + x1 <= 6, x0, x1 in {0, 1}.
    //    Upper side tightens to 5*x0 + x1 <= 1; lower side (-10*x0 - x1 <= -2) has U_row = 0 > -2 and rhs - c0 = 8 > 0 -> -2*x0 - x1 <= -2.
    //    Original ranged row MUST stay untouched; tightened rows MUST be appended!
    {
        var m = model.Model.init(g);
        defer m.deinit();
        _ = try m.addBinary(0);
        _ = try m.addBinary(0);
        _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 10 }, .{ .variable = 1, .coefficient = 1 } }, 2, 6);

        var res = try ct.tighten(g, &m, .{}, null);
        defer res.deinit();
        try std.testing.expect(try res.verify(&m));
        try std.testing.expectEqual(ct.Status.tightened, res.status);
        try std.testing.expectEqual(@as(usize, 0), res.rows_replaced);
        try std.testing.expectEqual(@as(usize, 2), res.rows_appended);
        try std.testing.expectEqual(@as(usize, 3), res.tightened.constraints.items.len);
        // Original row 0 intact!
        try std.testing.expectEqual(@as(f64, 2), res.tightened.constraints.items[0].lower);
        try std.testing.expectEqual(@as(f64, 6), res.tightened.constraints.items[0].upper);
    }

    // 2. Half-infinite variable [0, +inf):
    //    10*x0 - s <= 8 (s >= 0): finite upper activity (U_row = 10) -> tightens to 2*x0 - s <= 0!
    //    10*x0 + s <= 8 (s >= 0): unbounded upper activity -> fails closed with error.UnboundedActivity!
    {
        var m = model.Model.init(g);
        defer m.deinit();
        _ = try m.addBinary(0);
        _ = try m.addVar(0, model.inf, 0);
        _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 10 }, .{ .variable = 1, .coefficient = -1 } }, -model.inf, 8);
        _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 10 }, .{ .variable = 1, .coefficient = 1 } }, -model.inf, 8);

        var p0 = try ct.deriveRow(g, &m, 0, .upper, .{}, null);
        defer p0.deinit();
        try std.testing.expect(try p0.verify(&m));
        try std.testing.expectEqual(@as(f64, 2), p0.terms[0].coefficient);
        try std.testing.expectEqual(@as(f64, 0), p0.rhs);

        try std.testing.expectError(error.UnboundedActivity, ct.deriveRow(g, &m, 1, .upper, .{}, null));
    }

    // 3. Redundant row, fixed binary, non-0-1 integer, and nonlinear models fail closed cleanly.
    {
        var m = model.Model.init(g);
        defer m.deinit();
        _ = try m.addBinary(0); // 0: unfixed binary
        _ = try m.addInteger(0, 2, 0); // 1: general integer [0, 2] (NOT 0-1!)
        _ = try m.addInteger(0, 1, 0); // 2: 0-1 general integer
        _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 2 }, .{ .variable = 1, .coefficient = 1 } }, -model.inf, 10); // redundant
        _ = try m.addConstraint(&.{ .{ .variable = 1, .coefficient = 10 }, .{ .variable = 2, .coefficient = 1 } }, -model.inf, 15); // x1 not 0-1, x2 has c=1 < s=6
        _ = try m.addConstraint(&.{ .{ .variable = 1, .coefficient = 1 }, .{ .variable = 2, .coefficient = 10 } }, -model.inf, 8); // x2 IS 0-1 integer!

        try std.testing.expectError(error.NoTightening, ct.deriveRow(g, &m, 0, .upper, .{}, null));
        try std.testing.expectError(error.NoTightening, ct.deriveRow(g, &m, 1, .upper, .{}, null));
        try std.testing.expectError(error.NoTightening, ct.deriveRow(g, &m, 2, .upper, .{ .include_zero_one_integers = false }, null));

        var p2 = try ct.deriveRow(g, &m, 2, .upper, .{ .include_zero_one_integers = true }, null);
        defer p2.deinit();
        try std.testing.expect(try p2.verify(&m));
        try std.testing.expectEqual(@as(f64, 4), p2.terms[1].coefficient); // U=12, b=8 -> s=4!
        try std.testing.expectEqual(@as(f64, 2), p2.rhs);

        // Quadratic & conic models rejected with error.NotLinear.
        try m.setQuadratic(&.{.{ .row = 0, .col = 0, .value = 2 }});
        try std.testing.expectError(error.NotLinear, ct.deriveRow(g, &m, 2, .upper, .{}, null));
    }
}

test "CoeffTightenProof.verify and Result.verify reject field-by-field tampering" {
    var m = model.Model.init(g);
    defer m.deinit();
    _ = try m.addVar(0, 7, -2);
    _ = try m.addBinary(8);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = -10 } }, -model.inf, 0);

    var proof = try ct.deriveRow(g, &m, 0, .upper, .{}, null);
    defer proof.deinit();
    try std.testing.expect(try proof.verify(&m));

    // Tamper 1: forged tighter coefficient (-6 instead of -7).
    {
        const saved = proof.steps[0].new_coeff;
        proof.steps[0].new_coeff = q(-6, 1);
        try std.testing.expect(!try proof.verify(&m));
        proof.steps[0].new_coeff = saved;
    }
    // Tamper 2: forged delta.
    {
        const saved = proof.steps[0].delta;
        proof.steps[0].delta = q(4, 1);
        try std.testing.expect(!try proof.verify(&m));
        proof.steps[0].delta = saved;
    }
    // Tamper 3: forged row_upper_activity.
    {
        const saved = proof.steps[0].row_upper_activity;
        proof.steps[0].row_upper_activity = q(6, 1);
        try std.testing.expect(!try proof.verify(&m));
        proof.steps[0].row_upper_activity = saved;
    }
    // Tamper 4: forged stored f64 term coefficient.
    {
        const saved = proof.terms[1].coefficient;
        proof.terms[1].coefficient = -6.0;
        try std.testing.expect(!try proof.verify(&m));
        proof.terms[1].coefficient = saved;
    }
    // Tamper 5: forged rhs.
    {
        const saved = proof.rhs;
        proof.rhs = -0.5;
        try std.testing.expect(!try proof.verify(&m));
        proof.rhs = saved;
    }
    // Tamper 6: dropped term.
    {
        const saved = proof.terms;
        proof.terms = saved[0..1];
        try std.testing.expect(!try proof.verify(&m));
        proof.terms = saved;
    }
    // Tamper 7: live model bound mutated.
    {
        m.variables.items[0].upper = 8;
        try std.testing.expect(!try proof.verify(&m));
        m.variables.items[0].upper = 7;
    }
    try std.testing.expect(try proof.verify(&m));

    // Result.verify tamper check:
    var res = try ct.tighten(g, &m, .{}, null);
    defer res.deinit();
    try std.testing.expect(try res.verify(&m));
    res.tightened.constraints.items[0].terms[1].coefficient = -6.0;
    try std.testing.expect(!try res.verify(&m));
}

test "10-class Clock.now source-mutation matrix fails closed with error.SourceMutated and zero mutation" {
    const MutCtx = struct {
        m: *model.Model,
        kind: usize,
        ticks: i128 = 0,
        fired: bool = false,

        fn now(ptr: *anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.ticks += 1;
            if (!self.fired and self.ticks == 2) {
                self.fired = true;
                switch (self.kind) {
                    0 => self.m.variables.items[0].upper = 8,
                    1 => self.m.variables.items[0].lower = 1,
                    2 => self.m.variables.items[1].cost = 99,
                    3 => self.m.variables.items[1].kind = .continuous,
                    4 => self.m.constraints.items[0].upper = 1,
                    5 => self.m.constraints.items[0].lower = -5,
                    6 => self.m.constraints.items[0].terms[1].coefficient = -9,
                    7 => self.m.objective_offset = 1,
                    8 => self.m.objective_sense = .maximize,
                    9 => {
                        self.m.quadratic.append(self.m.allocator, .{ .row = 0, .col = 0, .value = 1 }) catch {};
                    },
                    else => unreachable,
                }
            }
            return self.ticks * 1000;
        }
    };

    for (0..10) |kind| {
        var m = model.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0, 7, -2);
        _ = try m.addBinary(8);
        _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = -10 } }, -model.inf, 0);

        var ctx = MutCtx{ .m = &m, .kind = kind };
        const opts = ct.Options{ .clock = .{ .context = &ctx, .now = MutCtx.now } };
        var stats = ct.Stats{};
        try std.testing.expectError(error.SourceMutated, ct.tightenInPlace(&m, opts, &stats));
        try std.testing.expect(stats.rejected_source >= 1);
        // Verify tightenInPlace did NOT apply the tightened coefficient (-7) to `m`!
        const expected_c1: f64 = if (kind == 6) -9 else -10;
        try std.testing.expectEqual(expected_c1, m.constraints.items[0].terms[1].coefficient);
    }
}

fn oomCase(a: std.mem.Allocator) !void {
    var m = model.Model.init(a);
    defer m.deinit();
    _ = try m.addVar(0, 7, -2);
    _ = try m.addBinary(8);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = -10 } }, -model.inf, 0);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = 10 } }, 2, 12);

    var stats = ct.Stats{};
    const st = ct.tightenInPlace(&m, .{}, &stats) catch |err| {
        if (err == error.OutOfMemory) {
            // OOM atomicity: `m` must be 100% untouched!
            try std.testing.expectEqual(@as(usize, 2), m.constraints.items.len);
            try std.testing.expectEqual(@as(f64, -10), m.constraints.items[0].terms[1].coefficient);
        }
        return err;
    };
    try std.testing.expectEqual(ct.Status.tightened, st);
    try std.testing.expectEqual(@as(f64, -7), m.constraints.items[0].terms[1].coefficient);
}

test "exact_coeff_tighten exhaustive OOM atomicity" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, oomCase, .{});
}

fn oomCaseN65(a: std.mem.Allocator) !void {
    // n = 65 (> 64 stack buffer threshold in CoeffTightenProof.verify) forces heap
    // allocation inside verify() to guard against double-free on OOM across deriveRow,
    // tighten, and tightenInPlace.
    var m = model.Model.init(a);
    defer m.deinit();
    _ = try m.addVar(0, 7, -2);
    _ = try m.addBinary(8);
    for (0..63) |_| _ = try m.addVar(0, 1, 0);
    _ = try m.addConstraint(
        &.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = -10 } },
        -model.inf,
        0,
    );

    {
        var p = try ct.deriveRow(a, &m, 0, .upper, .{}, null);
        defer p.deinit();
        try std.testing.expect(try p.verify(&m));
    }
    {
        var res = try ct.tighten(a, &m, .{}, null);
        defer res.deinit();
        try std.testing.expect(try res.verify(&m));
    }
    {
        var stats = ct.Stats{};
        const st = ct.tightenInPlace(&m, .{}, &stats) catch |err| {
            if (err == error.OutOfMemory) {
                try std.testing.expectEqual(@as(usize, 1), m.constraints.items.len);
                try std.testing.expectEqual(@as(f64, -10), m.constraints.items[0].terms[1].coefficient);
            }
            return err;
        };
        try std.testing.expectEqual(ct.Status.tightened, st);
        try std.testing.expectEqual(@as(f64, -7), m.constraints.items[0].terms[1].coefficient);
    }
}

test "exact_coeff_tighten n=65 exhaustive OOM (deriveRow, tighten, tightenInPlace)" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, oomCaseN65, .{});
}

test "end-to-end MILP with exact_coeff_tighten + exact_rc_fix + exact_mir and 1T == 4T determinism" {
    for ([_]model.ObjectiveSense{ .minimize, .maximize }) |sense| {
        var m = model.Model.init(g);
        defer m.deinit();
        m.objective_sense = sense;
        // 4 tasks with loose big-M = 100, start times in [0, 20], makespan C in [0, 25].
        _ = try m.addVar(0, 20, 0); // 0: s0
        _ = try m.addVar(0, 20, 0); // 1: s1
        _ = try m.addVar(0, 25, 1); // 2: C
        _ = try m.addBinary(0); // 3: y01
        _ = try m.addBinary(3); // 4: extra binary for rc_fix
        _ = try m.addConstraint(&.{ .{ .variable = 2, .coefficient = 1 }, .{ .variable = 0, .coefficient = -1 } }, 6, model.inf);
        _ = try m.addConstraint(&.{ .{ .variable = 2, .coefficient = 1 }, .{ .variable = 1, .coefficient = -1 } }, 7, model.inf);
        _ = try m.addConstraint(&.{ .{ .variable = 1, .coefficient = 1 }, .{ .variable = 0, .coefficient = -1 }, .{ .variable = 3, .coefficient = -100 } }, 6 - 100, model.inf);
        _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = -1 }, .{ .variable = 3, .coefficient = 100 } }, 7, model.inf);

        var s1 = try m.solveMilp(.{
            .threads = 1,
            .exact_presolve = true,
            .exact_coeff_tighten = true,
            .exact_mir = true,
            .exact_rc_fix = true,
        });
        defer s1.deinit();
        var s4 = try m.solveMilp(.{
            .threads = 4,
            .exact_presolve = true,
            .exact_coeff_tighten = true,
            .exact_mir = true,
            .exact_rc_fix = true,
        });
        defer s4.deinit();

        try std.testing.expectEqual(milp.Status.optimal, s1.status);
        try std.testing.expectApproxEqAbs(@as(f64, 13), s1.objective, 1e-9);
        try std.testing.expect(s1.exact_coeff_tighten_stats.rows_tightened >= 2);
        try std.testing.expect(milp.feasible(&m, s1.x, 0, true));
        // 1T == 4T bit-exact determinism
        try std.testing.expectEqual(s1.status, s4.status);
        try std.testing.expectEqual(s1.nodes, s4.nodes);
        try std.testing.expectEqual(s1.cuts, s4.cuts);
        try std.testing.expectEqual(@as(u64, @bitCast(s1.objective)), @as(u64, @bitCast(s4.objective)));
    }
}
