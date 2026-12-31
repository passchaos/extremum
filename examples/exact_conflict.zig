const std = @import("std");
const ex = @import("extremum");

pub fn main(init: std.process.Init) !void {
    const g = init.gpa;
    const io = init.io;
    var buf: [4096]u8 = undefined;
    var writer = std.Io.File.stdout().writer(io, &buf);
    const out = &writer.interface;

    // 1. Checked exact-rational 0-1 conflict graph + clique cut closing a K4 independent-set root!
    var m1 = ex.Model.init(g);
    defer m1.deinit();
    for (0..4) |_| _ = try m1.addBinary(-1);
    for (0..4) |i| {
        for (i + 1..4) |j| {
            _ = try m1.addConstraint(
                &.{ .{ .variable = i, .coefficient = 1 }, .{ .variable = j, .coefficient = 1 } },
                -ex.model.inf,
                1,
            );
        }
    }

    var cg = try ex.exact_conflict.buildGraph(g, &m1, .{}, null);
    defer cg.deinit();
    if (!try cg.verify(&m1)) return error.InvalidConflictProof;
    if (cg.edges.len != 6) return error.UnexpectedEdgeCount;

    const k4 = [_]ex.exact_conflict.Literal{
        .{ .variable = 0, .negated = false },
        .{ .variable = 1, .negated = false },
        .{ .variable = 2, .negated = false },
        .{ .variable = 3, .negated = false },
    };
    var cp = try ex.exact_conflict.buildCliqueProof(g, &cg, &m1, &k4, .{}, null);
    defer cp.deinit();
    if (!try cp.verify(&m1)) return error.InvalidCliqueProof;

    var sol1 = try m1.solveMilp(.{ .cuts = false, .exact_conflict_clique = true });
    defer sol1.deinit();
    if (sol1.status != .optimal or sol1.nodes != 1 or sol1.exact_conflict_stats.admitted == 0) {
        return error.ExpectedRootClosure;
    }

    // 2. Checked exact-rational implied bounds disaggregating aggregate capacity into VUB cuts!
    var m2 = ex.Model.init(g);
    defer m2.deinit();
    _ = try m2.addBinary(20); // 0: y
    _ = try m2.addVar(0, 6, -4); // 1: q1
    _ = try m2.addVar(0, 5, -3); // 2: q2
    _ = try m2.addConstraint(
        &.{
            .{ .variable = 1, .coefficient = 1 },
            .{ .variable = 2, .coefficient = 1 },
            .{ .variable = 0, .coefficient = -30 },
        },
        -ex.model.inf,
        0,
    );

    var p_ib = try ex.exact_implied_bounds.deriveRelation(g, &m2, 0, .upper, 0, 1, .{}, null);
    defer p_ib.deinit();
    if (!try p_ib.verify(&m2)) return error.InvalidImpliedBoundProof;
    if (p_ib.int_binary_coeff != -6) return error.UnexpectedImpliedBound;

    var sol2 = try m2.solveMilp(.{ .cuts = false, .exact_implied_bounds = true });
    defer sol2.deinit();
    if (sol2.status != .optimal or !ex.milp.feasible(&m2, sol2.x, 0, true)) return error.SolveFailed;

    try out.print(
        "PUBLIC exact-conflict/implied-bounds PASS (extremum {s}): k4_edges={d} clique_size={d} (nodes={d}), disaggregated_vub_coeff={d} (ib_cuts={d})\n",
        .{ ex.version, cg.edges.len, cp.literals.len, sol1.nodes, p_ib.int_binary_coeff, sol2.exact_implied_bounds_stats.admitted },
    );
    try out.flush();
}
