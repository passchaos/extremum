const std = @import("std");
const em = @import("exact_mir.zig");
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

test "exact c-MIR derives tight mixed-integer lot-sizing / big-M facets on both >= and <= rows" {
    // 1. Classic continuous + binary demand / setup row (`s + 10*x >= 7`, `s in [0, 20]`, `x in {0, 1}`):
    //    LP relaxation optimal for `min s + 8*x`: `(s* = 0, x* = 0.7)` (obj = 5.6).
    //    Note: legacy `mixedCuts` requires finite lower bounds AND `mirLower` without complementation/divisor
    //    cannot derive `s + 7*x >= 7` directly without complementing `x = 1 - y_x` and dividing by `delta = 10`!
    //    Exact c-MIR (`sign = .lower`, `shifts = [.lower, .upper]`, `divisor = 10`) derives `-s - 7*x <= -7` (`s + 7*x >= 7`),
    //    closing the MILP gap at the root node (`s = 7, x = 0` -> obj = 7, vs `s = 0, x = 1` -> obj = 8)!
    {
        var m = model.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0, 20, 1); // 0: s continuous
        _ = try m.addBinary(8); // 1: x binary
        _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = 10 } }, 7, model.inf);

        var lp = try m.solveLp(.{});
        defer lp.deinit();
        var stats = em.Stats{};
        var proof = try em.deriveRow(g, &m, 0, .lower, lp.x, .{}, &stats);
        defer proof.deinit();

        try std.testing.expect(try proof.verify(&m));
        try std.testing.expectEqual(@as(i128, -1), proof.int_coeffs[0]);
        try std.testing.expectEqual(@as(i128, -7), proof.int_coeffs[1]);
        try std.testing.expectEqual(@as(i128, -7), proof.int_rhs);

        var sol = try m.solveMilp(.{ .cuts = false, .pump_iterations = 0, .strong_candidates = 0, .exact_mir = true });
        defer sol.deinit();
        try std.testing.expectEqual(milp.Status.optimal, sol.status);
        try std.testing.expectApproxEqAbs(@as(f64, 7), sol.objective, 1e-12);
        try std.testing.expectEqual(@as(usize, 1), sol.nodes);
        try std.testing.expect(milp.feasible(&m, sol.x, 0, true));
    }

    // 2. Variable upper-bound big-M row (`s - 10*x <= 0` with `s in [0, 7]`, `x in {0, 1}`, `min -2*s + 8*x`):
    //    LP relaxation optimal: `(s* = 7, x* = 0.7)` (obj = -14 + 5.6 = -8.4).
    //    Closest-bound shift selects `.upper` on BOTH `s` (`y_s = 7 - s`) and `x` (`y_x = 1 - x`),
    //    divides by `delta = 10`, and derives `s - 7*x <= 0` (`s <= 7*x`), closing root in 1 node (`s=7, x=1`, obj=-6)!
    {
        var m = model.Model.init(g);
        defer m.deinit();
        _ = try m.addVar(0, 7, -2); // 0: s
        _ = try m.addBinary(8); // 1: x
        _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = -10 } }, -model.inf, 0);

        var lp = try m.solveLp(.{});
        defer lp.deinit();
        var proof = try em.deriveRow(g, &m, 0, .upper, lp.x, .{}, null);
        defer proof.deinit();

        try std.testing.expect(try proof.verify(&m));
        try std.testing.expectEqual(@as(i128, 1), proof.int_coeffs[0]);
        try std.testing.expectEqual(@as(i128, -7), proof.int_coeffs[1]);
        try std.testing.expectEqual(@as(i128, 0), proof.int_rhs); // exercises int_rhs == 0 primitive GCD!

        var sol = try m.solveMilp(.{ .cuts = false, .pump_iterations = 0, .strong_candidates = 0, .exact_mir = true });
        defer sol.deinit();
        try std.testing.expectEqual(milp.Status.optimal, sol.status);
        try std.testing.expectApproxEqAbs(@as(f64, -6), sol.objective, 1e-12);
        try std.testing.expectEqual(@as(usize, 1), sol.nodes);
    }
}

test "exact c-MIR handles general integers, negative beta, continuous relaxation, and exhaustive vertex check" {
    // Mixed general integer + binary + continuous row:
    //   6*x0 + 4*x1 - 5*b + 2*s_pos - 3*s_neg <= 9
    //   with x0 in [1, 4] int, x1 in [0, 3] int, b in {0, 1} bin, s_pos in [0, 5] cont, s_neg in [0, 2] cont.
    var m = model.Model.init(g);
    defer m.deinit();
    _ = try m.addInteger(1, 4, -5); // 0: x0
    _ = try m.addInteger(0, 3, -3); // 1: x1
    _ = try m.addBinary(2); // 2: b
    _ = try m.addVar(0, 5, 1); // 3: s_pos
    _ = try m.addVar(0, 2, -0.5); // 4: s_neg
    _ = try m.addConstraint(&.{
        .{ .variable = 0, .coefficient = 6 },
        .{ .variable = 1, .coefficient = 4 },
        .{ .variable = 2, .coefficient = -5 },
        .{ .variable = 3, .coefficient = 2 },
        .{ .variable = 4, .coefficient = -3 },
    }, -model.inf, 9);

    var lp = try m.solveLp(.{});
    defer lp.deinit();
    var proof = try em.deriveRow(g, &m, 0, .upper, lp.x, .{}, null);
    defer proof.deinit();
    try std.testing.expect(try proof.verify(&m));

    // Exhaustively check cut validity across ALL integer assignments x0 in 1..4, x1 in 0..3, b in 0..1
    // and extreme continuous corners s_pos in {0, 5}, s_neg in {0, 2}, plus exact boundary s_pos / s_neg!
    var feasible_checked: usize = 0;
    const rhs_w = fd(proof.rhs);
    for (1..5) |x0| for (0..4) |x1| for (0..2) |bv| {
        for ([_]f64{ 0, 0.5, 2.5, 5 }) |sp| for ([_]f64{ 0, 0.5, 1.5, 2 }) |sn| {
            const pt = [_]Wide{ .{ .n = @intCast(x0) }, .{ .n = @intCast(x1) }, .{ .n = @intCast(bv) }, fd(sp), fd(sn) };
            var row_lhs = Wide{ .n = 0 };
            for (m.constraints.items[0].terms) |t| row_lhs = wa(row_lhs, wm(fd(t.coefficient), pt[t.variable]));
            if (!wideLe(row_lhs, wn(9, 1))) continue;
            feasible_checked += 1;
            var cut_lhs = Wide{ .n = 0 };
            for (proof.terms) |t| cut_lhs = wa(cut_lhs, wm(fd(t.coefficient), pt[t.variable]));
            try std.testing.expect(wideLe(cut_lhs, rhs_w));
        };
    };
    try std.testing.expect(feasible_checked > 20);
}

test "MirProof.verify negative controls reject non-primitive scale, invalid shifts, integer RHS, free continuous, and tampered fields" {
    var m = model.Model.init(g);
    defer m.deinit();
    _ = try m.addVar(0, 20, 1);
    _ = try m.addBinary(8);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = 10 } }, 7, model.inf);

    const shifts = [_]em.BoundShift{ .lower, .upper };
    var proof = try em.deriveWithDivisor(g, &m, 0, .lower, &shifts, q(10, 1), &.{ 0.0, 0.7 }, .{}, null);
    defer proof.deinit();
    try std.testing.expect(try proof.verify(&m));

    // 1. Non-primitive integer scaling (multiply scale, int_coeffs, int_rhs, terms, rhs by 2 -> gcd = 2 != 1):
    proof.scale = try proof.scale.mul(q(2, 1));
    proof.int_coeffs[0] *= 2;
    proof.int_coeffs[1] *= 2;
    proof.int_rhs *= 2;
    proof.terms[0].coefficient *= 2;
    proof.terms[1].coefficient *= 2;
    proof.rhs *= 2;
    try std.testing.expect(!try proof.verify(&m));
    proof.scale = try proof.scale.div(q(2, 1));
    proof.int_coeffs[0] = @divExact(proof.int_coeffs[0], 2);
    proof.int_coeffs[1] = @divExact(proof.int_coeffs[1], 2);
    proof.int_rhs = @divExact(proof.int_rhs, 2);
    proof.terms[0].coefficient /= 2;
    proof.terms[1].coefficient /= 2;
    proof.rhs /= 2;
    try std.testing.expect(try proof.verify(&m));

    // 2. Non-positive divisor or tampered mir_rhs:
    const orig_div = proof.divisor;
    proof.divisor = R.zero;
    try std.testing.expect(!try proof.verify(&m));
    proof.divisor = q(-10, 1);
    try std.testing.expect(!try proof.verify(&m));
    proof.divisor = orig_div;

    const orig_mrhs = proof.mir_rhs;
    proof.mir_rhs = q(1, 1);
    try std.testing.expect(!try proof.verify(&m));
    proof.mir_rhs = orig_mrhs;

    // 3. Tampered float `rhs = 1e300` or dropped term:
    const orig_rhs = proof.rhs;
    proof.rhs = 1e300;
    try std.testing.expect(!try proof.verify(&m));
    proof.rhs = orig_rhs;

    const orig_terms = proof.terms;
    proof.terms = orig_terms[0..1];
    try std.testing.expect(!try proof.verify(&m));
    proof.terms = orig_terms;
    try std.testing.expect(try proof.verify(&m));

    // 4. Free (-inf, +inf) variable in row MUST fail closed with `error.UnboundedVariable`:
    var mf = model.Model.init(g);
    defer mf.deinit();
    _ = try mf.addBinary(-1);
    _ = try mf.addVar(-model.inf, model.inf, 0);
    _ = try mf.addConstraint(&.{ .{ .variable = 0, .coefficient = 3 }, .{ .variable = 1, .coefficient = 1 } }, -model.inf, 1.5);
    try std.testing.expectError(error.UnboundedVariable, em.deriveRow(g, &mf, 0, .upper, &.{ 0.8, 0.0 }, .{}, null));

    // 5. Pure continuous row MUST fail closed with `error.NoIntegerVariables`:
    var mc = model.Model.init(g);
    defer mc.deinit();
    _ = try mc.addVar(0, 5, -1);
    _ = try mc.addConstraint(&.{.{ .variable = 0, .coefficient = 2 }}, -model.inf, 3);
    try std.testing.expectError(error.NoIntegerVariables, em.deriveRow(g, &mc, 0, .upper, &.{1.5}, .{}, null));
}

const MirMutationKind = enum {
    var_lower,
    var_upper,
    var_cost,
    var_kind,
    var_add,
    var_pop,
    row_lower,
    row_upper,
    row_coeff,
    row_var,
    row_add,
    row_pop,
    obj_offset,
    obj_sense,
    add_quad,
    add_cone,
    mutate_lp_x,
    swap_terms,
};

fn runMirClockMutation(kind: MirMutationKind, at: usize) !void {
    var m = model.Model.init(g);
    defer m.deinit();
    _ = try m.addVar(0, 20, 1);
    _ = try m.addBinary(8);
    _ = try m.addBinary(6);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = 10 } }, 7, model.inf);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 2, .coefficient = 9 } }, 5, model.inf);

    var lp = try m.solveLp(.{});
    defer lp.deinit();

    const Observer = struct {
        target: *model.Model,
        lp_ptr: *model.LpSolution,
        kind: MirMutationKind,
        at: usize,
        calls: usize = 0,
        fn now(raw: *anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.calls += 1;
            if (self.calls == self.at) {
                switch (self.kind) {
                    .var_lower => self.target.variables.items[0].lower = 1,
                    .var_upper => self.target.variables.items[0].upper = 15,
                    .var_cost => self.target.variables.items[1].cost = 9,
                    .var_kind => self.target.variables.items[1].kind = .integer,
                    .var_add => _ = self.target.addBinary(0) catch {},
                    .var_pop => _ = self.target.variables.pop(),
                    .row_lower => self.target.constraints.items[0].lower = 6,
                    .row_upper => self.target.constraints.items[0].upper = 25,
                    .row_coeff => self.target.constraints.items[0].terms[1].coefficient = 8,
                    .row_var => self.target.constraints.items[0].terms[1].variable = 2,
                    .row_add => _ = self.target.addConstraint(&.{.{ .variable = 1, .coefficient = 1 }}, -model.inf, 1) catch {},
                    .row_pop => {
                        if (self.target.constraints.pop()) |r| self.target.allocator.free(r.terms);
                    },
                    .obj_offset => self.target.objective_offset = 2,
                    .obj_sense => self.target.objective_sense = .maximize,
                    .add_quad => self.target.setQuadratic(&.{.{ .row = 0, .col = 0, .value = 2 }}) catch {},
                    .add_cone => self.target.addSecondOrderCone(0, 1, 2, 1) catch {},
                    .mutate_lp_x => self.lp_ptr.x[1] = 0.2,
                    .swap_terms => std.mem.swap(model.Term, &self.target.constraints.items[0].terms[0], &self.target.constraints.items[0].terms[1]),
                }
            }
            return @intCast(self.calls * 10);
        }
    };

    var obs = Observer{ .target = &m, .lp_ptr = &lp, .kind = kind, .at = at };
    var stats = em.Stats{};
    const opts = em.Options{ .clock = .{ .context = &obs, .now = Observer.now }, .max_time_ns = 1_000_000 };
    const added = try em.separate(&m, &lp, 8, opts, &stats);
    if (at != 0 and at <= obs.calls) {
        try std.testing.expectEqual(@as(usize, 0), added);
        try std.testing.expectEqual(@as(usize, 0), stats.admitted);
        try std.testing.expect(stats.rejected_source > 0);
    } else {
        try std.testing.expect(added >= 1);
        try std.testing.expectEqual(@as(usize, 2 + added), m.constraints.items.len);
    }
    if (at == 0) try std.testing.expect(obs.calls >= 8);
}

test "exact_mir Clock.now source mutation aborts atomic batch admission across all 18 mutation classes" {
    inline for (std.meta.fields(MirMutationKind)) |field| {
        const kind: MirMutationKind = @enumFromInt(field.value);
        for (0..11) |at| {
            try runMirClockMutation(kind, at);
        }
    }
}

fn oomExactMirMilp(a: std.mem.Allocator) !void {
    var m = model.Model.init(a);
    defer m.deinit();
    _ = try m.addVar(0, 20, 1);
    _ = try m.addBinary(8);
    _ = try m.addBinary(7);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = 10 } }, 7, model.inf);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 2, .coefficient = 9 } }, 6, model.inf);

    var sol = try m.solveMilp(.{ .cuts = false, .pump_iterations = 0, .exact_mir = true, .exact_dual_bound = true });
    defer sol.deinit();
    try std.testing.expectEqual(milp.Status.optimal, sol.status);
    try std.testing.expectApproxEqAbs(@as(f64, 7), sol.objective, 1e-12);
    try std.testing.expect(sol.exact_mir_stats.admitted >= 1);
}

test "exhaustive OOM exact_mir separation and MILP integration" {
    try std.testing.checkAllAllocationFailures(g, oomExactMirMilp, .{});
}

test "MILP root and subtree exact_mir maintain 1T == 4T parity on min and max" {
    for ([_]model.ObjectiveSense{ .minimize, .maximize }) |sense| {
        var m = model.Model.init(g);
        defer m.deinit();
        m.objective_sense = sense;
        _ = try m.addVar(0, 20, 1); // s0
        _ = try m.addVar(0, 20, 1); // s1
        _ = try m.addBinary(8); // x0
        _ = try m.addBinary(9); // x1
        _ = try m.addBinary(-3); // b_link
        _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 2, .coefficient = 12 }, .{ .variable = 4, .coefficient = -4 } }, 7, model.inf);
        _ = try m.addConstraint(&.{ .{ .variable = 1, .coefficient = 1 }, .{ .variable = 3, .coefficient = 11 }, .{ .variable = 4, .coefficient = 3 } }, 8, model.inf);

        var s1 = try m.solveMilp(.{ .cuts = false, .pump_iterations = 0, .exact_mir = true, .exact_mir_node_max_depth = 2, .threads = 1 });
        defer s1.deinit();
        var s4 = try m.solveMilp(.{ .cuts = false, .pump_iterations = 0, .exact_mir = true, .exact_mir_node_max_depth = 2, .threads = 4 });
        defer s4.deinit();

        try std.testing.expectEqual(milp.Status.optimal, s1.status);
        try std.testing.expect(milp.feasible(&m, s1.x, 0, true));
        try std.testing.expect(s1.exact_mir_stats.admitted >= 1);
        try std.testing.expectEqual(s1.nodes, s4.nodes);
        try std.testing.expectEqual(s1.cuts, s4.cuts);
        try std.testing.expectEqual(@as(u64, @bitCast(s1.objective)), @as(u64, @bitCast(s4.objective)));
    }
}

test "exact_mir and exact_rc_fix recover 1-ULP continuous neighbors without exact_gmi" {
    // 5*z >= 1 (exact z = 0.2, fl_down(1/5) = 0.19999999999999998) + s + 10*x >= 7:
    var m = model.Model.init(g);
    defer m.deinit();
    _ = try m.addVar(0.19999999999999998, 2, 1); // z
    _ = try m.addVar(0, 20, 1); // s
    _ = try m.addBinary(8); // x
    _ = try m.addConstraint(&.{.{ .variable = 0, .coefficient = 5 }}, 1, model.inf);
    _ = try m.addConstraint(&.{ .{ .variable = 1, .coefficient = 1 }, .{ .variable = 2, .coefficient = 10 } }, 7, model.inf);

    var s_mir = try m.solveMilp(.{ .cuts = false, .exact_mir = true, .exact_gmi = false });
    defer s_mir.deinit();
    try std.testing.expectEqual(milp.Status.optimal, s_mir.status);
    try std.testing.expect(milp.feasible(&m, s_mir.x, 0, true));

    var s_rc = try m.solveMilp(.{ .cuts = false, .exact_rc_fix = true, .exact_gmi = false });
    defer s_rc.deinit();
    try std.testing.expectEqual(milp.Status.optimal, s_rc.status);
    try std.testing.expect(milp.feasible(&m, s_rc.x, 0, true));
}
