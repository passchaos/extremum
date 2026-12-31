//! Ordinary public consumer of the opt-in v0.2.0 modules.
const std = @import("std");
const ex = @import("extremum");

pub fn main(init: std.process.Init) !void {
    const g = init.gpa;
    var buf: [4096]u8 = undefined;
    var writer = std.Io.File.stdout().writer(init.io, &buf);
    const out = &writer.interface;

    // A convex QP with free variables: min 3*x^2/2 - x.
    var qp = ex.Model.init(g);
    defer qp.deinit();
    _ = try qp.addVar(-ex.model.inf, ex.model.inf, -1);
    try qp.setQuadratic(&.{.{ .row = 0, .col = 0, .value = 3 }});
    var qsol = try qp.solveBarrier(.{ .tolerance = 1e-9 });
    defer qsol.deinit();
    if (!try qsol.verify(&qp, &.{}, 1e-9)) return error.UnverifiedQp;

    // A general affine rotated cone: 2*a*b >= 3^2 + 4^2.
    var socp = ex.Model.init(g);
    defer socp.deinit();
    const a = try socp.addVar(0, 20, 1);
    const b = try socp.addVar(0, 20, 1);
    const coords = [_]ex.barrier.AffineExpr{
        .{ .terms = &.{.{ .variable = a, .coefficient = 1 }} },
        .{ .terms = &.{.{ .variable = b, .coefficient = 1 }} },
        .{ .offset = 3 },
        .{ .offset = 4 },
    };
    const cones = [_]ex.barrier.ConicConstraint{
        .{ .kind = .rotated_second_order, .coords = &coords },
    };
    var csol = try socp.solveBarrier(.{ .conic_constraints = &cones });
    defer csol.deinit();
    if (!try csol.verify(&socp, &cones, 1e-8)) return error.UnverifiedSocp;

    // LP relaxation + an original-model incumbent -> exact neighborhood proof.
    var m = ex.Model.init(g);
    defer m.deinit();
    _ = try m.addBinary(-5);
    _ = try m.addBinary(-4);
    _ = try m.addVar(0, 2, -0.5);
    _ = try m.addConstraint(&.{
        .{ .variable = 0, .coefficient = 2 },
        .{ .variable = 1, .coefficient = 2 },
    }, -ex.model.inf, 2.5);
    _ = try m.addConstraint(&.{
        .{ .variable = 2, .coefficient = 1 },
        .{ .variable = 0, .coefficient = -1 },
    }, -ex.model.inf, 0.5);
    var lp = try m.solveLp(.{});
    defer lp.deinit();
    const incumbent = [_]f64{ 0, 0, 0 };
    var proof = try ex.exact_heuristic.certifyPrimalPoint(g, &m, &incumbent, .{}, null);
    defer proof.deinit();
    var stats = ex.exact_lns.Stats{};
    var lns = (try ex.exact_lns.search(g, &m, &m, &lp, &incumbent, lp.x, .{}, &stats)) orelse return error.NoImprovement;
    defer lns.deinit();
    if (!try lns.verify(&m)) return error.UnverifiedPrimal;
    if (lns.proof.objective >= proof.objective) return error.NoImprovement;
    var mip = try m.solveMilp(.{ .exact_rins_dins = true, .exact_dual_bound = true });
    defer mip.deinit();
    if (mip.status != .optimal or !ex.milp.feasible(&m, mip.x, 0, true)) return error.UnverifiedMip;
    try out.print(
        "PUBLIC barrier/LNS PASS (extremum {s}): QP obj={d:.9} bound={d:.9} gap={e}; RSOC obj={d:.9} bound={d:.9} gap={e}; LNS {s} obj={d} certified={d}\n",
        .{ ex.version, qsol.objective, qsol.dual_bound, qsol.duality_gap, csol.objective, csol.dual_bound, csol.duality_gap, @tagName(lns.neighborhood), lns.proof.objective, stats.certified },
    );
    try out.flush();
}
