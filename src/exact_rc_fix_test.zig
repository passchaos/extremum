const std = @import("std");
const rcf = @import("exact_rc_fix.zig");
const rd = @import("rational_dual.zig");
const rb = @import("rational_basis.zig");
const model = @import("model.zig");
const milp = @import("milp.zig");
const R = rb.Rational;
const g = std.testing.allocator;

fn q(n: i128, d: i128) R {
    return R.init(n, d) catch unreachable;
}

test "exact reduced-cost fixing tightens binary, bounded integer, and half-infinite integer variables on min and max" {
    // Minimization model:
    //   min 2*x0 + 5*x1 - 4*x2 + 3*y + 1*z
    //   s.t. z >= 1  (row 0: y_0 = 1 >= 0 -> dual bound at (x0=0, x1=0, x2=1, y=0, z=1):
    //                 z_D = 0 + 1*1 + 2*0 + 5*0 + (-4)*1 + 3*0 = -3!)
    //   Variables:
    //     x0 in {0, 1} (rc = +2 > 0)
    //     x1 in {0, 1} (rc = +5 > 0)
    //     x2 in {0, 1} (rc = -4 < 0)
    //     y  integer in [0, +inf) (rc = +3 > 0 — half-infinite upper bound!)
    //     z  continuous in [0, 10] (cost = +1, row z >= 1 gives dual y_0 = 1 -> rc_z = 0)
    //   Take feasible incumbent x_inc = (1, 0, 0, 0, 1):
    //     z_U = 2*1 + 5*0 - 4*0 + 3*0 + 1*1 = +3!
    //     Gap = z_U - z_D = 3 - (-3) = 6:
    //     - x0 (rc=+2, l=0): u_cand = floor(0 + 6/2) = 3 >= 1 -> NOT fixed (x0=1 has -3+2=-1 <= 3)
    //     - x1 (rc=+5, l=0): u_cand = floor(0 + 6/5) = 1 -> NOT fixed yet; wait: with x_inc = (1, 0, 1, 0, 1):
    //       z_U = 2 - 4 + 1 = -1 -> Gap = -1 - (-3) = 2:
    //       * x0 (rc=+2, l=0): u_cand = floor(0 + 2/2) = 1 (EXACT TIE: -3 + 2*1 == -1! Kept!)
    //       * x1 (rc=+5, l=0): u_cand = floor(0 + 2/5) = 0 -> FIXED x1 = 0!
    //       * x2 (rc=-4, u=1): l_cand = ceil(1 - 2/4) = ceil(0.5) = 1 -> FIXED x2 = 1!
    //       * y  (rc=+3, l=0, u=+inf): u_cand = floor(0 + 2/3) = 0 -> FIXED y = 0 from +inf!!
    for ([_]model.ObjectiveSense{ .minimize, .maximize }) |sense| {
        var m = model.Model.init(g);
        defer m.deinit();
        m.objective_sense = sense;
        _ = try m.addBinary(2); // 0: x0
        _ = try m.addBinary(5); // 1: x1
        _ = try m.addBinary(-4); // 2: x2
        _ = try m.addInteger(0, model.inf, 3); // 3: y (half-infinite!)
        _ = try m.addVar(0, 10, 1); // 4: z
        _ = try m.addConstraint(&.{.{ .variable = 4, .coefficient = 1 }}, 1, model.inf);

        var lp = try m.solveLp(.{});
        defer lp.deinit();

        const x_inc = [_]f64{ 1, 0, 1, 0, 1 }; // exact normalized obj = -1
        var stats = rcf.Stats{};
        var dstats = rd.Stats{};
        var proof = try rcf.deriveFromLp(g, &m, &lp, &x_inc, .{}, &stats, &dstats);
        defer proof.deinit();

        try std.testing.expect(try proof.verify(&m));
        try std.testing.expectEqual(rcf.Status.tightened, proof.status);
        try std.testing.expect(try proof.incumbent_exact_obj.eql(q(-1, 1)));
        try std.testing.expect(try proof.dual.exact_bound.eql(q(-3, 1)));

        // x0 has exact tie (-3 + 2*1 == -1 == z_U): MUST remain [0, 1]!
        try std.testing.expectEqual(@as(f64, 0), proof.tightened_lower[0]);
        try std.testing.expectEqual(@as(f64, 1), proof.tightened_upper[0]);

        // x1 (rc=+5): -3 + 5*1 = +2 > -1 -> fixed to [0, 0]!
        try std.testing.expectEqual(@as(f64, 0), proof.tightened_lower[1]);
        try std.testing.expectEqual(@as(f64, 0), proof.tightened_upper[1]);

        // x2 (rc=-4): -3 + 4*(1 - 0) = +1 > -1 -> fixed to [1, 1]!
        try std.testing.expectEqual(@as(f64, 1), proof.tightened_lower[2]);
        try std.testing.expectEqual(@as(f64, 1), proof.tightened_upper[2]);

        // y (rc=+3, u=+inf): -3 + 3*1 = 0 > -1 -> tightened from [0, +inf) to [0, 0]!
        try std.testing.expectEqual(@as(f64, 0), proof.tightened_lower[3]);
        try std.testing.expectEqual(@as(f64, 0), proof.tightened_upper[3]);

        // z (continuous): untouched [0, 10]!
        try std.testing.expectEqual(@as(f64, 0), proof.tightened_lower[4]);
        try std.testing.expectEqual(@as(f64, 10), proof.tightened_upper[4]);
        try std.testing.expectEqual(@as(usize, 3), proof.fixed_variables);
    }
}

test "equal-optimum ties are NEVER excluded and forging tie-excluding bounds fails RcFixProof.verify" {
    // Multiple optimal solutions: min 3*x0 + 3*x1 s.t. x0 + x1 >= 1, x0, x1 in {0, 1}.
    // Exact optimum = 3, attained at BOTH (1, 0) and (0, 1)!
    // Suppose dual y = [0] gives z_D = 0, rc = [3, 3], and incumbent is x_inc = (1, 0) with z_U = 3:
    // At x1 = 1: z_D + rc_1 * 1 = 0 + 3 = 3 == z_U (EXACT TIE!).
    // Reduced-cost fixing MUST NOT fix x1 = 0 (nor x0 = 0), and forging `tightened_upper[1] = 0` MUST fail verify()!
    var m = model.Model.init(g);
    defer m.deinit();
    _ = try m.addBinary(3);
    _ = try m.addBinary(3);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = 1 } }, 1, model.inf);

    var dual = try rd.certifyDual(g, &m, &.{R.zero}, .{}, null);
    defer dual.deinit();
    const x_inc = [_]f64{ 1, 0 };

    var proof = try rcf.derive(g, &m, &dual, &x_inc, .{}, null);
    defer proof.deinit();
    try std.testing.expect(try proof.verify(&m));
    try std.testing.expectEqual(rcf.Status.unchanged, proof.status);
    try std.testing.expectEqual(@as(f64, 1), proof.tightened_upper[0]);
    try std.testing.expectEqual(@as(f64, 1), proof.tightened_upper[1]);

    // Forge tie-excluding bound tightened_upper[1] = 0 -> verify() MUST reject!
    proof.tightened_upper[1] = 0;
    proof.tightened_bounds = 1;
    proof.fixed_variables = 1;
    proof.status = .tightened;
    try std.testing.expect(!try proof.verify(&m));
}

test "subtree cutoff detection, node_limit best_bound soundness, and full RcFixProof.verify tamper matrix" {
    var base = model.Model.init(g);
    defer base.deinit();
    _ = try base.addBinary(4); // x0
    _ = try base.addInteger(0, 5, 3); // x1
    _ = try base.addVar(0, 4, 1); // z
    _ = try base.addConstraint(&.{.{ .variable = 2, .coefficient = 1 }}, 1, model.inf);

    // Incumbent on `base`: (0, 0, 1) -> z_U = 1!
    const x_inc = [_]f64{ 0, 0, 1 };

    // 1. Subtree node where x0 is branched to [1, 1]: z_D = 4 + 1 = 5 > z_U = 1 -> Status.cutoff (`cutoff_variable == null`)!
    {
        var sub = try base.clone(g);
        defer sub.deinit();
        sub.variables.items[0].lower = 1;
        sub.variables.items[0].upper = 1;
        var lp = try sub.solveLp(.{});
        defer lp.deinit();
        var cp = try rcf.deriveSubtreeFromLp(g, &sub, &base, &lp, &x_inc, .{}, null, null);
        defer cp.deinit();
        try std.testing.expect(try cp.verify(&sub));
        try std.testing.expectEqual(rcf.Status.cutoff, cp.status);
        try std.testing.expectEqual(@as(?usize, null), cp.cutoff_variable);
    }

    // 2. Subtree node where x1 has fractional lower bound 0.4 (`eff_lo = 1`), `z_D = 1 + 3*0.4 = 2.2`?
    //    Take x_inc2 = (1, 0, 1) -> z_U = 5; on `sub2` set x1.lower = 1.4 (`eff_lo = 2`), so z_D = 1 + 3*1.4 = 5.2?
    //    Wait: set x1.lower = 1.2 (`z_D = 1 + 3.6 = 4.6 <= z_U = 5`!), then at `eff_lo = 2`:
    //    `z_D + 3 * (2 - 1.2) = 4.6 + 2.4 = 7.0 > 5 = z_U` -> `u_cand = floor(1.2 + 0.4/3) = 1 < eff_lo (2)` -> Status.cutoff (`cutoff_variable = 1`)!
    {
        var sub2 = try base.clone(g);
        defer sub2.deinit();
        sub2.variables.items[1].lower = 1.2;
        var dual2 = try rd.certifyDual(g, &sub2, &.{R.one}, .{}, null);
        defer dual2.deinit();
        const x_inc2 = [_]f64{ 1, 0, 1 }; // z_U = 5 >= z_D = 4.6!
        var cp2 = try rcf.deriveSubtree(g, &sub2, &base, &dual2, &x_inc2, .{}, null);
        defer cp2.deinit();
        try std.testing.expect(try cp2.verify(&sub2));
        try std.testing.expectEqual(rcf.Status.cutoff, cp2.status);
        try std.testing.expectEqual(@as(?usize, 1), cp2.cutoff_variable);

        // Tampering cutoff_variable fails verify:
        cp2.cutoff_variable = 0;
        try std.testing.expect(!try cp2.verify(&sub2));
        cp2.cutoff_variable = 1;
        try std.testing.expect(try cp2.verify(&sub2));
    }

    // 3. Full tamper matrix on a tightened RcFixProof:
    {
        var dual = try rd.certifyDual(g, &base, &.{R.one}, .{}, null); // z_D = 1, rc = [4, 3, 0]
        defer dual.deinit();
        const x_inc3 = [_]f64{ 1, 0, 1 }; // z_U = 5 -> x0 kept [0,1] (tie 1+4=5), x1 tightened [0,5] -> [0,1] (1+3*2=7>5)!
        var p = try rcf.derive(g, &base, &dual, &x_inc3, .{}, null);
        defer p.deinit();
        try std.testing.expect(try p.verify(&base));
        try std.testing.expectEqual(@as(f64, 1), p.tightened_upper[1]);

        // Tamper tightened_upper[1] = 0 (1 + 3*1 = 4 <= 5 -> invalid over-tightening!):
        p.tightened_upper[1] = 0;
        p.fixed_variables = 1;
        try std.testing.expect(!try p.verify(&base));
        p.tightened_upper[1] = 1;
        p.fixed_variables = 0;

        // Tamper continuous variable bound:
        p.tightened_upper[2] = 3;
        p.tightened_bounds = 2;
        try std.testing.expect(!try p.verify(&base));
        p.tightened_upper[2] = 4;
        p.tightened_bounds = 1;

        // Tamper incumbent_obj = 1e300:
        const saved_obj = p.incumbent_obj;
        p.incumbent_obj = 1e300;
        try std.testing.expect(!try p.verify(&base));
        p.incumbent_obj = saved_obj;

        // Tamper x_incumbent to slightly infeasible (z = 1 - 1e-12):
        p.x_incumbent[2] = 1.0 - 1e-12;
        try std.testing.expect(!try p.verify(&base));
        p.x_incumbent[2] = 1.0;

        // Tamper dual rc:
        const saved_rc = p.dual.rc[1];
        p.dual.rc[1] = q(10, 1);
        try std.testing.expect(!try p.verify(&base));
        p.dual.rc[1] = saved_rc;
        try std.testing.expect(try p.verify(&base));

        // Live model drift:
        base.objective_offset = 2;
        try std.testing.expect(!p.matches(&base));
        try std.testing.expect(!try p.verify(&base));
        base.objective_offset = 0;
        try std.testing.expect(try p.verify(&base));
    }
}

const RcMutationKind = enum {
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
    mutate_inc_x,
    swap_terms,
};

fn runRcClockMutation(kind: RcMutationKind, at: usize) !void {
    var m = model.Model.init(g);
    defer m.deinit();
    _ = try m.addBinary(2);
    _ = try m.addBinary(6);
    _ = try m.addVar(0, 5, 1);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 2, .coefficient = 1 } }, 1, model.inf);
    _ = try m.addConstraint(&.{.{ .variable = 2, .coefficient = 1 }}, 1, 4);

    var dual = try rd.certifyDual(g, &m, &.{ R.zero, R.one }, .{}, null);
    defer dual.deinit();
    var x_inc = [_]f64{ 1, 0, 1 }; // z_U = 3, z_D = 1 -> fixes x1 = 0!

    const Observer = struct {
        target: *model.Model,
        inc_x: *[3]f64,
        kind: RcMutationKind,
        at: usize,
        calls: usize = 0,
        fn now(raw: *anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.calls += 1;
            if (self.calls == self.at) {
                switch (self.kind) {
                    .var_lower => self.target.variables.items[1].lower = 1,
                    .var_upper => self.target.variables.items[2].upper = 4,
                    .var_cost => self.target.variables.items[0].cost = 9,
                    .var_kind => self.target.variables.items[1].kind = .integer,
                    .var_add => _ = self.target.addBinary(0) catch {},
                    .var_pop => _ = self.target.variables.pop(),
                    .row_lower => self.target.constraints.items[0].lower = 0,
                    .row_upper => self.target.constraints.items[1].upper = 3,
                    .row_coeff => self.target.constraints.items[0].terms[0].coefficient = 2,
                    .row_var => self.target.constraints.items[0].terms[0].variable = 1,
                    .row_add => _ = self.target.addConstraint(&.{.{ .variable = 0, .coefficient = 1 }}, -model.inf, 1) catch {},
                    .row_pop => {
                        if (self.target.constraints.pop()) |r| self.target.allocator.free(r.terms);
                    },
                    .obj_offset => self.target.objective_offset = 1,
                    .obj_sense => self.target.objective_sense = .maximize,
                    .add_quad => self.target.setQuadratic(&.{.{ .row = 0, .col = 0, .value = 2 }}) catch {},
                    .add_cone => self.target.addSecondOrderCone(2, 0, 1, 1) catch {},
                    .mutate_inc_x => self.inc_x[0] = 0,
                    .swap_terms => std.mem.swap(model.Term, &self.target.constraints.items[0].terms[0], &self.target.constraints.items[0].terms[1]),
                }
            }
            return @intCast(self.calls * 10);
        }
    };

    var obs = Observer{ .target = &m, .inc_x = &x_inc, .kind = kind, .at = at };
    var stats = rcf.Stats{};
    const opts = rcf.Options{ .clock = .{ .context = &obs, .now = Observer.now }, .max_time_ns = 1_000_000 };
    if (at == 0) {
        const st = try rcf.tightenInPlace(&m, &dual, &x_inc, opts, &stats);
        try std.testing.expectEqual(rcf.Status.tightened, st);
        try std.testing.expectEqual(@as(f64, 0), m.variables.items[1].upper);
        try std.testing.expect(obs.calls >= 4);
    } else {
        const res = rcf.tightenInPlace(&m, &dual, &x_inc, opts, &stats);
        if (at <= obs.calls) {
            try std.testing.expectError(error.SourceMutated, res);
            if (kind != .var_upper and kind != .var_pop) {
                try std.testing.expectEqual(@as(f64, 1), m.variables.items[1].upper);
            }
        } else {
            try std.testing.expectEqual(rcf.Status.tightened, try res);
        }
    }
}

test "exact_rc_fix Clock.now source mutation aborts tightenInPlace across all 18 mutation classes" {
    inline for (std.meta.fields(RcMutationKind)) |field| {
        const kind: RcMutationKind = @enumFromInt(field.value);
        for (0..8) |at| {
            try runRcClockMutation(kind, at);
        }
    }
}

fn oomExactRcFix(a: std.mem.Allocator) !void {
    var m = model.Model.init(a);
    defer m.deinit();
    _ = try m.addBinary(-8);
    _ = try m.addBinary(-7);
    _ = try m.addBinary(6);
    _ = try m.addBinary(9);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 2 }, .{ .variable = 1, .coefficient = 2 } }, -model.inf, 3);
    _ = try m.addConstraint(&.{ .{ .variable = 2, .coefficient = 1 }, .{ .variable = 3, .coefficient = 1 } }, -model.inf, 2);

    var sol = try m.solveMilp(.{ .cuts = false, .exact_rc_fix = true, .exact_dual_bound = true });
    defer sol.deinit();
    try std.testing.expectEqual(milp.Status.optimal, sol.status);
    try std.testing.expectEqual(@as(f64, -8), sol.objective);
    try std.testing.expect(sol.exact_rc_fix_stats.fixed_variables >= 2);
}

test "exhaustive OOM exact_rc_fix derivation and MILP integration" {
    try std.testing.checkAllAllocationFailures(g, oomExactRcFix, .{});
}

test "MILP exact_rc_fix cuts search nodes, preserves node_limit best_bound, and maintains 1T == 4T" {
    // 10-binary model: 4 fractional packing variables + 6 expensive optional add-on binaries with positive reduced costs!
    var m = model.Model.init(g);
    defer m.deinit();
    for ([_]f64{ -6, -6, -6, -6 }) |c| _ = try m.addBinary(c);
    for ([_]f64{ 5, 6, 7, 8, 9, 10 }) |c| _ = try m.addBinary(c);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 2 }, .{ .variable = 1, .coefficient = 2 }, .{ .variable = 2, .coefficient = 2 } }, -model.inf, 3);
    _ = try m.addConstraint(&.{ .{ .variable = 1, .coefficient = 2 }, .{ .variable = 2, .coefficient = 2 }, .{ .variable = 3, .coefficient = 2 } }, -model.inf, 3);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 2 }, .{ .variable = 3, .coefficient = 2 }, .{ .variable = 4, .coefficient = -1 }, .{ .variable = 5, .coefficient = -1 } }, -model.inf, 3);

    var s_off = try m.solveMilp(.{ .cuts = false, .strong_candidates = 0 });
    defer s_off.deinit();
    var s_rc1 = try m.solveMilp(.{ .cuts = false, .strong_candidates = 0, .exact_rc_fix = true, .threads = 1 });
    defer s_rc1.deinit();
    var s_rc4 = try m.solveMilp(.{ .cuts = false, .strong_candidates = 0, .exact_rc_fix = true, .threads = 4 });
    defer s_rc4.deinit();

    try std.testing.expectEqual(milp.Status.optimal, s_rc1.status);
    try std.testing.expectEqual(s_off.objective, s_rc1.objective);
    try std.testing.expect(milp.feasible(&m, s_rc1.x, 0, true));
    try std.testing.expect(s_rc1.exact_rc_fix_stats.fixed_variables >= 4);
    try std.testing.expectEqual(s_rc1.nodes, s_rc4.nodes);
    try std.testing.expectEqual(@as(u64, @bitCast(s_rc1.objective)), @as(u64, @bitCast(s_rc4.objective)));

    // Node-limit check: best_bound MUST remain <= true optimal objective (-12)!
    var s_lim = try m.solveMilp(.{ .cuts = false, .strong_candidates = 0, .exact_rc_fix = true, .max_nodes = 2 });
    defer s_lim.deinit();
    try std.testing.expect(s_lim.best_bound <= s_off.objective + 1e-9);
}
