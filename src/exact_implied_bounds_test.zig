const std = @import("std");
const model = @import("model.zig");
const ib = @import("exact_implied_bounds.zig");
const milp = @import("milp.zig");
const g = std.testing.allocator;

test "exact_implied_bounds disaggregated VUBs, VLBs, non-dyadic primitive scaling & unbounded fail-closed" {
    var m = model.Model.init(g);
    defer m.deinit();
    // 0: binary y, 1: continuous q1 in [0, 7], 2: continuous q2 in [0, 5], 3: continuous s in [0, 2], 4: free var
    _ = try m.addBinary(20);
    _ = try m.addVar(0, 7, 1);
    _ = try m.addVar(0, 5, 1);
    _ = try m.addVar(0, 2, 0);
    _ = try m.addVar(-model.inf, model.inf, 0);

    // Row 0: aggregate big-M capacity: q1 + q2 - 100*y <= 0
    // Implies disaggregated VUBs: q1 - 7*y <= 0 and q2 - 5*y <= 0!
    _ = try m.addConstraint(
        &.{
            .{ .variable = 1, .coefficient = 1 },
            .{ .variable = 2, .coefficient = 1 },
            .{ .variable = 0, .coefficient = -100 },
        },
        -model.inf,
        0,
    );
    // Row 1: non-dyadic VUB: 3*s - 2*y <= 1 (at y=0: s <= 1/3; at y=1: s <= 1) -> primitive: 3*s - 2*y <= 1!
    _ = try m.addConstraint(
        &.{ .{ .variable = 3, .coefficient = 3 }, .{ .variable = 0, .coefficient = -2 } },
        -model.inf,
        1,
    );
    // Row 2: VLB (>=): q1 - 3*y >= 0 -> canonical: -q1 + 3*y <= 0 (at y=0: q1 >= 0; at y=1: q1 >= 3) -> -q1 + 3*y <= 0!
    _ = try m.addConstraint(
        &.{ .{ .variable = 1, .coefficient = 1 }, .{ .variable = 0, .coefficient = -3 } },
        0,
        model.inf,
    );
    // Row 3: unbounded free var -> fail closed cleanly!
    _ = try m.addConstraint(
        &.{ .{ .variable = 1, .coefficient = 1 }, .{ .variable = 0, .coefficient = -10 }, .{ .variable = 4, .coefficient = 1 } },
        -model.inf,
        0,
    );

    var stats = ib.Stats{};
    var tbl = try ib.buildTable(g, &m, .{}, &stats);
    defer tbl.deinit();

    try std.testing.expect(try tbl.verify(&m));
    try std.testing.expect(stats.upper_relations >= 3);
    try std.testing.expect(stats.lower_relations >= 1);

    // Check direct derivation of disaggregated VUB q1 - 7*y <= 0:
    var p_q1 = try ib.deriveRelation(g, &m, 0, .upper, 0, 1, .{}, null);
    defer p_q1.deinit();
    try std.testing.expect(try p_q1.verify(&m));
    try std.testing.expectEqual(ib.BoundDir.upper, p_q1.dir);
    try std.testing.expectEqual(@as(i128, 1), p_q1.int_target_coeff);
    try std.testing.expectEqual(@as(i128, -7), p_q1.int_binary_coeff);
    try std.testing.expectEqual(@as(i128, 0), p_q1.int_rhs);

    // Check non-dyadic primitive integer relation 3*s - 2*y <= 1:
    var p_s = try ib.deriveRelation(g, &m, 1, .upper, 0, 3, .{}, null);
    defer p_s.deinit();
    try std.testing.expect(try p_s.verify(&m));
    try std.testing.expectEqual(@as(i128, 3), p_s.int_target_coeff);
    try std.testing.expectEqual(@as(i128, -2), p_s.int_binary_coeff);
    try std.testing.expectEqual(@as(i128, 1), p_s.int_rhs);

    // Check unbounded row fails closed with error.UnboundedActivity:
    try std.testing.expectError(error.UnboundedActivity, ib.deriveRelation(g, &m, 3, .upper, 0, 1, .{}, null));
}

test "exact_implied_bounds applyGlobalBounds tightens bounds, fixes binaries, and detects infeasibility" {
    // Part A: global bound tightening + forced binary fixing
    {
        var m = model.Model.init(g);
        defer m.deinit();
        // y binary, q in [2, 100]; row: q - 6*y <= 1 (at y=0: q<=1 < 2 => y=1 forced! at y=1: q<=7 => q.upper=7!)
        _ = try m.addBinary(10);
        _ = try m.addVar(2, 100, 1);
        _ = try m.addConstraint(&.{ .{ .variable = 1, .coefficient = 1 }, .{ .variable = 0, .coefficient = -6 } }, -model.inf, 1);

        var tbl = try ib.buildTable(g, &m, .{}, null);
        defer tbl.deinit();
        var st = ib.Stats{};
        try std.testing.expectEqual(ib.PropagationStatus.tightened, try ib.applyGlobalBounds(&tbl, &m, &st));
        try std.testing.expectEqual(@as(f64, 1), m.variables.items[0].lower);
        try std.testing.expectEqual(@as(f64, 1), m.variables.items[0].upper);
        try std.testing.expectEqual(@as(f64, 7), m.variables.items[1].upper);
        try std.testing.expectEqual(@as(usize, 1), st.global_binaries_fixed);
        try std.testing.expectEqual(@as(usize, 1), st.global_bounds_tightened);
    }

    // Part B: global infeasibility detected in 0 nodes in MILP
    {
        var m = model.Model.init(g);
        defer m.deinit();
        // y binary, q in [5, 10]; row: q - 2*y <= 2 (y=0 => q<=2 < 5, y=1 => q<=4 < 5 => INFEASIBLE!)
        _ = try m.addBinary(1);
        _ = try m.addVar(5, 10, 1);
        _ = try m.addConstraint(&.{ .{ .variable = 1, .coefficient = 1 }, .{ .variable = 0, .coefficient = -2 } }, -model.inf, 2);

        var sol = try m.solveMilp(.{ .exact_implied_bounds = true });
        defer sol.deinit();
        try std.testing.expectEqual(milp.Status.infeasible, sol.status);
        try std.testing.expectEqual(@as(usize, 0), sol.nodes);
    }
}

test "ImpliedBoundProof.verify tamper negative controls" {
    var m = model.Model.init(g);
    defer m.deinit();
    _ = try m.addBinary(10);
    _ = try m.addVar(0, 7, -1);
    _ = try m.addConstraint(&.{ .{ .variable = 1, .coefficient = 1 }, .{ .variable = 0, .coefficient = -20 } }, -model.inf, 0);

    var p = try ib.deriveRelation(g, &m, 0, .upper, 0, 1, .{}, null);
    defer p.deinit();
    try std.testing.expect(try p.verify(&m));

    p.rhs = -1;
    try std.testing.expect(!try p.verify(&m));
    p.rhs = 0;

    p.int_binary_coeff = -6;
    try std.testing.expect(!try p.verify(&m));
    p.int_binary_coeff = -7;

    p.terms[0].coefficient = -6;
    try std.testing.expect(!try p.verify(&m));
    p.terms[0].coefficient = -7;

    p.bound_at_one.num = 6;
    try std.testing.expect(!try p.verify(&m));
    p.bound_at_one.num = 7;

    p.scale.den = 0;
    try std.testing.expect(!try p.verify(&m));
    p.scale.den = 1;

    p.dir = .lower;
    try std.testing.expect(!try p.verify(&m));
    p.dir = .upper;

    m.variables.items[1].upper = 8;
    try std.testing.expect(!try p.verify(&m));
    m.variables.items[1].upper = 7;
    try std.testing.expect(try p.verify(&m));
}

test "exact_implied_bounds.propagateNode forward, reverse, outward continuous rounding & infeasibility" {
    var m = model.Model.init(g);
    defer m.deinit();
    // 0: binary y, 1: continuous s in [0, 5]
    // Row: 3*s - 2*y <= 1 (y=0 => s <= 1/3; y=1 => s <= 1)
    _ = try m.addBinary(5);
    _ = try m.addVar(0, 5, -1);
    _ = try m.addConstraint(&.{ .{ .variable = 1, .coefficient = 3 }, .{ .variable = 0, .coefficient = -2 } }, -model.inf, 1);

    var tbl = try ib.buildTable(g, &m, .{}, null);
    defer tbl.deinit();

    // Forward propagation on y = 0: continuous s upper bound must be >= exact 1/3 (strictly outward)!
    var node_y0 = try m.clone(g);
    defer node_y0.deinit();
    node_y0.variables.items[0].upper = 0;
    try std.testing.expectEqual(ib.PropagationStatus.tightened, try ib.propagateNode(&tbl, &node_y0, null));
    try std.testing.expect(node_y0.variables.items[1].upper * 3.0 >= 1.0);
    try std.testing.expect(node_y0.variables.items[1].upper <= 0.3333333333333334);

    // Reverse propagation on s >= 0.5 (> 1/3 => forces y = 1 and tightens s <= 1)!
    var node_s = try m.clone(g);
    defer node_s.deinit();
    node_s.variables.items[1].lower = 0.5;
    try std.testing.expectEqual(ib.PropagationStatus.tightened, try ib.propagateNode(&tbl, &node_s, null));
    try std.testing.expectEqual(@as(f64, 1), node_s.variables.items[0].lower);
    try std.testing.expectEqual(@as(f64, 1), node_s.variables.items[1].upper);

    // Exact infeasibility on s >= 2 (> both 1/3 and 1)!
    var node_inf = try m.clone(g);
    defer node_inf.deinit();
    node_inf.variables.items[1].lower = 2.0;
    try std.testing.expectEqual(ib.PropagationStatus.infeasible, try ib.propagateNode(&tbl, &node_inf, null));
}

test "exact_implied_bounds rejects NaN/Inf lp.x and Clock.now source mutation" {
    var m = model.Model.init(g);
    defer m.deinit();
    // Aggregate big-M where disaggregated VUB q1 <= 4*y is violated at LP!
    _ = try m.addBinary(10);
    _ = try m.addVar(0, 4, -3);
    _ = try m.addVar(0, 4, -1);
    _ = try m.addConstraint(&.{ .{ .variable = 1, .coefficient = 1 }, .{ .variable = 2, .coefficient = 1 }, .{ .variable = 0, .coefficient = -20 } }, -model.inf, 0);

    var lp = try m.solveLp(.{});
    defer lp.deinit();
    var tbl = try ib.buildTable(g, &m, .{}, null);
    defer tbl.deinit();

    const saved = lp.x[0];
    for ([_]f64{ std.math.nan(f64), model.inf, -model.inf }) |bad| {
        lp.x[0] = bad;
        defer lp.x[0] = saved;
        var st = ib.Stats{};
        try std.testing.expectError(error.InvalidSourceLp, ib.separateWithTable(&m, &tbl, &lp, 4, .{}, &st));
        try std.testing.expectEqual(@as(usize, 1), st.rejected_source);
    }

    const MutCtx = struct {
        m: *model.Model,
        ticks: i128 = 0,
        fired: bool = false,
        fn now(ptr: *anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.ticks += 1;
            if (!self.fired and self.ticks == 2) {
                self.fired = true;
                self.m.variables.items[1].upper = 5;
            }
            return self.ticks * 1000;
        }
    };
    {
        var mc = try m.clone(g);
        defer mc.deinit();
        var ctx = MutCtx{ .m = &mc };
        var st = ib.Stats{};
        try std.testing.expectError(error.SourceMutated, ib.buildTable(g, &mc, .{ .clock = .{ .context = &ctx, .now = MutCtx.now } }, &st));
        try std.testing.expect(st.rejected_source >= 1);
    }
    {
        var mc = try m.clone(g);
        defer mc.deinit();
        var lp2 = try mc.solveLp(.{});
        defer lp2.deinit();
        var tbl2 = try ib.buildTable(g, &mc, .{}, null);
        defer tbl2.deinit();
        var ctx = MutCtx{ .m = &mc };
        var st = ib.Stats{};
        try std.testing.expectError(error.SourceMutated, ib.separateWithTable(&mc, &tbl2, &lp2, 4, .{ .clock = .{ .context = &ctx, .now = MutCtx.now } }, &st));
        try std.testing.expectEqual(@as(usize, 1), mc.constraints.items.len);
    }
}

fn oomCaseN65(a: std.mem.Allocator) !void {
    // n = 65 (> 64 stack buffer threshold in ImpliedBoundProof.verify!)
    var m = model.Model.init(a);
    defer m.deinit();
    _ = try m.addBinary(10);
    _ = try m.addVar(0, 4, -3);
    _ = try m.addVar(0, 4, -1);
    for (0..62) |_| _ = try m.addVar(0, 1, 0);
    _ = try m.addConstraint(
        &.{ .{ .variable = 1, .coefficient = 1 }, .{ .variable = 2, .coefficient = 1 }, .{ .variable = 0, .coefficient = -20 } },
        -model.inf,
        0,
    );

    var p = try ib.deriveRelation(a, &m, 0, .upper, 0, 1, .{}, null);
    defer p.deinit();
    try std.testing.expect(try p.verify(&m));

    var tbl = try ib.buildTable(a, &m, .{}, null);
    defer tbl.deinit();
    try std.testing.expect(try tbl.verify(&m));

    _ = try ib.applyGlobalBounds(&tbl, &m, null);

    var node = try m.clone(a);
    defer node.deinit();
    node.variables.items[0].upper = 0;
    try std.testing.expectEqual(ib.PropagationStatus.tightened, try ib.propagateNode(&tbl, &node, null));

    var lp = try m.solveLp(.{});
    defer lp.deinit();
    const added = try ib.separateWithTable(&m, &tbl, &lp, 4, .{}, null);
    try std.testing.expect(added >= 1);
}

test "exact_implied_bounds n=65 exhaustive OOM safety (deriveRelation, buildTable, separate, propagateNode)" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, oomCaseN65, .{});
}

test "end-to-end MILP with exact_implied_bounds + exact_conflict_clique (min+max) and 1T == 4T determinism" {
    for ([_]model.ObjectiveSense{ .minimize, .maximize }) |sense| {
        var m = model.Model.init(g);
        defer m.deinit();
        m.objective_sense = sense;
        // Multi-commodity fixed-charge network design: 3 facility binaries + 6 continuous arcs
        for (0..3) |i| _ = try m.addBinary(@floatFromInt(18 + i * 3));
        for (0..6) |k| _ = try m.addVar(0, 4, @floatFromInt(1 + (k % 3)));
        // Aggregate loose capacity per facility: q_{2i} + q_{2i+1} <= 25 * y_i (whereas individual u = 4 -> q <= 4*y_i!)
        for (0..3) |i| {
            _ = try m.addConstraint(
                &.{
                    .{ .variable = 3 + 2 * i, .coefficient = 1 },
                    .{ .variable = 3 + 2 * i + 1, .coefficient = 1 },
                    .{ .variable = i, .coefficient = -25 },
                },
                -model.inf,
                0,
            );
        }
        // Demand rows + mutual exclusion on facilities 0 and 1
        _ = try m.addConstraint(&.{ .{ .variable = 3, .coefficient = 1 }, .{ .variable = 5, .coefficient = 1 }, .{ .variable = 7, .coefficient = 1 } }, 5, model.inf);
        _ = try m.addConstraint(&.{ .{ .variable = 4, .coefficient = 1 }, .{ .variable = 6, .coefficient = 1 }, .{ .variable = 8, .coefficient = 1 } }, 5, model.inf);
        _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = 1 } }, -model.inf, 1);

        var s_def = try m.solveMilp(.{ .threads = 1 });
        defer s_def.deinit();
        var s1 = try m.solveMilp(.{ .threads = 1, .exact_implied_bounds = true, .exact_conflict_clique = true });
        defer s1.deinit();
        var s4 = try m.solveMilp(.{ .threads = 4, .exact_implied_bounds = true, .exact_conflict_clique = true });
        defer s4.deinit();

        try std.testing.expectEqual(milp.Status.optimal, s1.status);
        try std.testing.expectEqual(s1.status, s4.status);
        try std.testing.expectEqual(s1.nodes, s4.nodes);
        try std.testing.expectEqual(s1.cuts, s4.cuts);
        try std.testing.expectEqual(s1.objective, s4.objective);
        try std.testing.expectEqualSlices(f64, s1.x, s4.x);
        try std.testing.expect(milp.feasible(&m, s1.x, 0, true));
        try std.testing.expectApproxEqAbs(s_def.objective, s1.objective, 1e-7);
        try std.testing.expect(s1.exact_implied_bounds_stats.admitted >= 1);
    }
}
