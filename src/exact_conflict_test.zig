const std = @import("std");
const model = @import("model.zig");
const ec = @import("exact_conflict.zig");
const milp = @import("milp.zig");
const g = std.testing.allocator;

test "exact_conflict row edges, complemented literals, unary fixings, mixed continuous & unbounded fail-closed" {
    var m = model.Model.init(g);
    defer m.deinit();
    // 0, 1, 2: binaries; 3: 0-1 general integer; 4: bounded continuous [1, 4]; 5: free continuous
    _ = try m.addBinary(-3);
    _ = try m.addBinary(-3);
    _ = try m.addBinary(-3);
    _ = try m.addInteger(0, 1, -2);
    _ = try m.addVar(1, 4, 0);
    _ = try m.addVar(-model.inf, model.inf, 0);

    // Row 0: 4*x0 + 4*x1 + 4*x2 + 1*c4 <= 6  (L_row = 1 -> 1 + 4 + 4 = 9 > 6 -> pairwise conflicts on x0,x1,x2!)
    _ = try m.addConstraint(
        &.{
            .{ .variable = 0, .coefficient = 4 },
            .{ .variable = 1, .coefficient = 4 },
            .{ .variable = 2, .coefficient = 4 },
            .{ .variable = 4, .coefficient = 1 },
        },
        -model.inf,
        6,
    );
    // Row 1 (>=): x0 + x3 >= 1  -> canonical: -x0 - x3 <= -1 (L_row = -2, w0 = 1 at !x0, w3 = 1 at !x3: -2+1+1 = 0 > -1 -> conflict (~x0, ~x3)!)
    _ = try m.addConstraint(
        &.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 3, .coefficient = 1 } },
        1,
        model.inf,
    );
    // Row 2: unary fixing row: 5*x3 + c4 <= 5 (L_row = 1, 1 + 5 = 6 > 5 -> unary fixing x3 = 0!)
    _ = try m.addConstraint(
        &.{ .{ .variable = 3, .coefficient = 5 }, .{ .variable = 4, .coefficient = 1 } },
        -model.inf,
        5,
    );
    // Row 3: unbounded free variable c5 -> must skip cleanly without unsound edges!
    _ = try m.addConstraint(
        &.{ .{ .variable = 0, .coefficient = 10 }, .{ .variable = 1, .coefficient = 10 }, .{ .variable = 5, .coefficient = 1 } },
        -model.inf,
        1,
    );

    var stats = ec.Stats{};
    var cg = try ec.buildGraph(g, &m, .{ .probe_implications = false }, &stats);
    defer cg.deinit();

    try std.testing.expect(try cg.verify(&m));
    try std.testing.expect(stats.skipped_unbounded >= 1);
    try std.testing.expect(cg.hasConflict(.{ .variable = 0, .negated = false }, .{ .variable = 1, .negated = false }));
    try std.testing.expect(cg.hasConflict(.{ .variable = 0, .negated = false }, .{ .variable = 2, .negated = false }));
    try std.testing.expect(cg.hasConflict(.{ .variable = 1, .negated = false }, .{ .variable = 2, .negated = false }));
    // Complemented conflict (~x0, ~x3):
    try std.testing.expect(cg.hasConflict(.{ .variable = 0, .negated = true }, .{ .variable = 3, .negated = true }));
    // Unary fixing x3 = 0 (literal (3, false) forbidden):
    try std.testing.expectEqual(@as(usize, 1), cg.unary_fixings.len);
    try std.testing.expect(cg.unary_fixings[0].literal.eql(.{ .variable = 3, .negated = false }));

    const u_st = try ec.applyUnaryFixings(&cg, &m, &stats);
    try std.testing.expectEqual(ec.PropagationStatus.tightened, u_st);
    try std.testing.expectEqual(@as(f64, 0), m.variables.items[3].upper);
}

test "exact_conflict multi-row probe implication edge (origin = .probe) and exact replay" {
    var m = model.Model.init(g);
    defer m.deinit();
    // 0: binary x0, 1: binary x1, 2: continuous s in [0, 10]
    _ = try m.addBinary(-1);
    _ = try m.addBinary(-1);
    _ = try m.addVar(0, 10, 0);
    // Row 0: s >= 6*x0  (i.e. -s + 6*x0 <= 0) -> x0 = 1 implies s >= 6!
    _ = try m.addConstraint(&.{ .{ .variable = 2, .coefficient = 1 }, .{ .variable = 0, .coefficient = -6 } }, 0, model.inf);
    // Row 1: s + 6*x1 <= 10 -> when s >= 6, 6*x1 <= 4 => x1 <= floor(4/6) = 0!
    // Note: Row 1 alone has L_row = 0, 0 + 6 <= 10, so NO direct 1-row conflict exists!
    _ = try m.addConstraint(&.{ .{ .variable = 2, .coefficient = 1 }, .{ .variable = 1, .coefficient = 6 } }, -model.inf, 10);

    var stats = ec.Stats{};
    var cg = try ec.buildGraph(g, &m, .{ .probe_implications = true }, &stats);
    defer cg.deinit();

    try std.testing.expect(try cg.verify(&m));
    try std.testing.expectEqual(@as(usize, 0), stats.row_edges);
    try std.testing.expect(stats.probe_edges >= 1);
    const ep = cg.edgeProof(.{ .variable = 0, .negated = false }, .{ .variable = 1, .negated = false }) orelse return error.ExpectedProbeEdge;
    try std.testing.expectEqual(ec.EdgeOrigin.probe, ep.origin);
    try std.testing.expect(ep.probe_steps.len >= 2);
    try std.testing.expect(try ep.verify(g, &m));
}

test "exact_conflict clique separation closes fractional 3-clique root & tamper controls reject forgeries" {
    var m = model.Model.init(g);
    defer m.deinit();
    // 3 binaries with pairwise conflicts x0+x1<=1, x1+x2<=1, x0+x2<=1 -> LP = (0.5, 0.5, 0.5) sum=1.5!
    _ = try m.addBinary(-1);
    _ = try m.addBinary(-1);
    _ = try m.addBinary(-1);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = 1 } }, -model.inf, 1);
    _ = try m.addConstraint(&.{ .{ .variable = 1, .coefficient = 1 }, .{ .variable = 2, .coefficient = 1 } }, -model.inf, 1);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 2, .coefficient = 1 } }, -model.inf, 1);

    var cg = try ec.buildGraph(g, &m, .{}, null);
    defer cg.deinit();
    try std.testing.expectEqual(@as(usize, 3), cg.edges.len);

    // Build and tamper-test CliqueProof directly:
    const clique = [_]ec.Literal{
        .{ .variable = 0, .negated = false },
        .{ .variable = 1, .negated = false },
        .{ .variable = 2, .negated = false },
    };
    var proof = try ec.buildCliqueProof(g, &cg, &m, &clique, .{}, null);
    defer proof.deinit();
    try std.testing.expect(try proof.verify(&m));
    try std.testing.expectEqual(@as(f64, 1.0), proof.rhs);

    // Tamper 1: rhs
    proof.rhs = 0.0;
    try std.testing.expect(!try proof.verify(&m));
    proof.rhs = 1.0;

    // Tamper 2: term coefficient
    proof.terms[0].coefficient = 2.0;
    try std.testing.expect(!try proof.verify(&m));
    proof.terms[0].coefficient = 1.0;

    // Tamper 3: literal order / duplication
    proof.literals[1].variable = 0;
    try std.testing.expect(!try proof.verify(&m));
    proof.literals[1].variable = 1;

    // Tamper 4: edge proof invalid denominator
    proof.edge_proofs[0].row_rhs.den = 0;
    try std.testing.expect(!try proof.verify(&m));
    proof.edge_proofs[0].row_rhs.den = 1;

    // Tamper 5: edge proof wrong weight
    proof.edge_proofs[0].weight_a.num = 99;
    try std.testing.expect(!try proof.verify(&m));
    proof.edge_proofs[0].weight_a.num = 1;

    // Tamper 6: live model mutation
    m.constraints.items[0].upper = 2;
    try std.testing.expect(!try proof.verify(&m));
    m.constraints.items[0].upper = 1;
    try std.testing.expect(try proof.verify(&m));

    // Separate cut on LP solution:
    var lp = try m.solveLp(.{});
    defer lp.deinit();
    try std.testing.expectApproxEqAbs(@as(f64, -1.5), lp.objective, 1e-9);

    var stats = ec.Stats{};
    const added = try ec.separateWithGraph(&m, &cg, &lp, 4, .{}, &stats);
    try std.testing.expectEqual(@as(usize, 1), added);
    try std.testing.expectEqual(@as(usize, 3), stats.max_clique_size);

    var lp2 = try m.solveLp(.{});
    defer lp2.deinit();
    try std.testing.expectApproxEqAbs(@as(f64, -1.0), lp2.objective, 1e-9);
}

test "exact_conflict.propagateNode chains implications and detects exact infeasibility" {
    var m = model.Model.init(g);
    defer m.deinit();
    // 4 binaries: x0+x1<=1, ~x1+~x2<=1 (x1+x2>=1), x2+x3<=1, x0+~x3<=1 (x0<=x3)
    // Fixing x0 = 1 => x1 = 0 => x2 = 1 => x3 = 0, AND x0 = 1 => x3 = 1 -> CONTRADICTION!
    for (0..4) |_| _ = try m.addBinary(-1);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = 1 } }, -model.inf, 1);
    _ = try m.addConstraint(&.{ .{ .variable = 1, .coefficient = 1 }, .{ .variable = 2, .coefficient = 1 } }, 1, model.inf);
    _ = try m.addConstraint(&.{ .{ .variable = 2, .coefficient = 1 }, .{ .variable = 3, .coefficient = 1 } }, -model.inf, 1);

    var cg = try ec.buildGraph(g, &m, .{ .probe_implications = false }, null);
    defer cg.deinit();

    // Case 1: transitive tightening without contradiction
    var node1 = try m.clone(g);
    defer node1.deinit();
    node1.variables.items[0].lower = 1;
    var st1 = ec.Stats{};
    try std.testing.expectEqual(ec.PropagationStatus.tightened, try ec.propagateNode(&cg, &node1, &st1));
    try std.testing.expectEqual(@as(f64, 0), node1.variables.items[1].upper);
    try std.testing.expectEqual(@as(f64, 1), node1.variables.items[2].lower);
    try std.testing.expectEqual(@as(f64, 0), node1.variables.items[3].upper);
    try std.testing.expectEqual(@as(usize, 3), st1.propagated_fixings);

    // Case 2: fixing both x0 = 1 and x3 = 1 -> exact infeasibility!
    var node2 = try m.clone(g);
    defer node2.deinit();
    node2.variables.items[0].lower = 1;
    node2.variables.items[3].lower = 1;
    var st2 = ec.Stats{};
    try std.testing.expectEqual(ec.PropagationStatus.infeasible, try ec.propagateNode(&cg, &node2, &st2));
    try std.testing.expectEqual(@as(usize, 1), st2.propagated_cutoffs);
}

test "exact_conflict rejects NaN/Inf lp.x and Clock.now source mutation" {
    var m = model.Model.init(g);
    defer m.deinit();
    for (0..3) |_| _ = try m.addBinary(-1);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = 1 } }, -model.inf, 1);
    _ = try m.addConstraint(&.{ .{ .variable = 1, .coefficient = 1 }, .{ .variable = 2, .coefficient = 1 } }, -model.inf, 1);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 2, .coefficient = 1 } }, -model.inf, 1);

    var lp = try m.solveLp(.{});
    defer lp.deinit();
    var cg = try ec.buildGraph(g, &m, .{}, null);
    defer cg.deinit();

    // Non-finite lp.x rejection:
    const saved = lp.x[0];
    for ([_]f64{ std.math.nan(f64), model.inf, -model.inf }) |bad| {
        lp.x[0] = bad;
        defer lp.x[0] = saved;
        var st = ec.Stats{};
        try std.testing.expectError(error.InvalidSourceLp, ec.separateWithGraph(&m, &cg, &lp, 4, .{}, &st));
        try std.testing.expectEqual(@as(usize, 1), st.rejected_source);
    }

    // Clock.now mutation during buildGraph and separateWithGraph:
    const MutCtx = struct {
        m: *model.Model,
        ticks: i128 = 0,
        fired: bool = false,
        fn now(ptr: *anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.ticks += 1;
            if (!self.fired and self.ticks == 2) {
                self.fired = true;
                self.m.variables.items[0].cost = -99;
            }
            return self.ticks * 1000;
        }
    };
    {
        var mc = try m.clone(g);
        defer mc.deinit();
        var ctx = MutCtx{ .m = &mc };
        var st = ec.Stats{};
        try std.testing.expectError(error.SourceMutated, ec.buildGraph(g, &mc, .{ .clock = .{ .context = &ctx, .now = MutCtx.now } }, &st));
        try std.testing.expect(st.rejected_source >= 1);
    }
    {
        var mc = try m.clone(g);
        defer mc.deinit();
        var lp2 = try mc.solveLp(.{});
        defer lp2.deinit();
        var cg2 = try ec.buildGraph(g, &mc, .{}, null);
        defer cg2.deinit();
        var ctx = MutCtx{ .m = &mc };
        var st = ec.Stats{};
        try std.testing.expectError(error.SourceMutated, ec.separateWithGraph(&mc, &cg2, &lp2, 4, .{ .clock = .{ .context = &ctx, .now = MutCtx.now } }, &st));
        try std.testing.expectEqual(@as(usize, 3), mc.constraints.items.len);
    }
}

fn oomCaseN65(a: std.mem.Allocator) !void {
    // n = 65 (> 64 stack buffer threshold in verify()) exercises all heap-fallback paths!
    var m = model.Model.init(a);
    defer m.deinit();
    _ = try m.addBinary(-1);
    _ = try m.addBinary(-1);
    _ = try m.addBinary(-1);
    for (0..62) |_| _ = try m.addVar(0, 1, 0);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = 1 } }, -model.inf, 1);
    _ = try m.addConstraint(&.{ .{ .variable = 1, .coefficient = 1 }, .{ .variable = 2, .coefficient = 1 } }, -model.inf, 1);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 2, .coefficient = 1 } }, -model.inf, 1);

    var cg = try ec.buildGraph(a, &m, .{ .probe_implications = true, .max_probe_vars = 4 }, null);
    defer cg.deinit();
    try std.testing.expect(try cg.verify(&m));

    const clique = [_]ec.Literal{
        .{ .variable = 0, .negated = false },
        .{ .variable = 1, .negated = false },
        .{ .variable = 2, .negated = false },
    };
    var p = try ec.buildCliqueProof(a, &cg, &m, &clique, .{}, null);
    defer p.deinit();
    try std.testing.expect(try p.verify(&m));

    var node = try m.clone(a);
    defer node.deinit();
    node.variables.items[0].lower = 1;
    try std.testing.expectEqual(ec.PropagationStatus.tightened, try ec.propagateNode(&cg, &node, null));

    var lp = try m.solveLp(.{});
    defer lp.deinit();
    const added = try ec.separateWithGraph(&m, &cg, &lp, 4, .{}, null);
    try std.testing.expectEqual(@as(usize, 1), added);
}

test "exact_conflict n=65 exhaustive OOM safety (buildGraph, buildCliqueProof, separate, propagateNode)" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, oomCaseN65, .{});
}

test "end-to-end MILP with exact_conflict_clique (min+max) and 1T == 4T determinism" {
    for ([_]model.ObjectiveSense{ .minimize, .maximize }) |sense| {
        var m = model.Model.init(g);
        defer m.deinit();
        m.objective_sense = sense;
        // Independent set on K4 + 2 coupled binaries:
        for (0..6) |i| {
            const c: f64 = -@as(f64, @floatFromInt(5 + i));
            _ = try m.addBinary(c);
        }
        // Complete graph K4 on {0,1,2,3}
        for (0..4) |i| {
            for (i + 1..4) |j| {
                _ = try m.addConstraint(&.{ .{ .variable = i, .coefficient = 1 }, .{ .variable = j, .coefficient = 1 } }, -model.inf, 1);
            }
        }
        // Clique on {3,4,5}
        _ = try m.addConstraint(&.{ .{ .variable = 3, .coefficient = 1 }, .{ .variable = 4, .coefficient = 1 } }, -model.inf, 1);
        _ = try m.addConstraint(&.{ .{ .variable = 4, .coefficient = 1 }, .{ .variable = 5, .coefficient = 1 } }, -model.inf, 1);
        _ = try m.addConstraint(&.{ .{ .variable = 3, .coefficient = 1 }, .{ .variable = 5, .coefficient = 1 } }, -model.inf, 1);

        var s1 = try m.solveMilp(.{ .threads = 1, .cuts = false, .exact_conflict_clique = true });
        defer s1.deinit();
        var s4 = try m.solveMilp(.{ .threads = 4, .cuts = false, .exact_conflict_clique = true });
        defer s4.deinit();

        try std.testing.expectEqual(milp.Status.optimal, s1.status);
        try std.testing.expectEqual(s1.status, s4.status);
        try std.testing.expectEqual(s1.nodes, s4.nodes);
        try std.testing.expectEqual(s1.cuts, s4.cuts);
        try std.testing.expectEqual(s1.objective, s4.objective);
        try std.testing.expectEqualSlices(f64, s1.x, s4.x);
        try std.testing.expect(milp.feasible(&m, s1.x, 0, true));
        try std.testing.expect(s1.exact_conflict_stats.admitted >= 1);
        try std.testing.expectApproxEqAbs(@as(f64, -17.0), s1.objective, 1e-9);
    }
}
