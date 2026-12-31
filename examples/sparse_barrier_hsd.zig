//! Ordinary public consumer of Extremum v0.2.1 sparse AMD/LDL^T KKT and certified HSD.
const std = @import("std");
const ex = @import("extremum");

pub fn main(init: std.process.Init) !void {
    const g = init.gpa;
    var buf: [4096]u8 = undefined;
    var writer = std.Io.File.stdout().writer(init.io, &buf);
    const out = &writer.interface;

    // 1. Sparse tridiagonal QP (n = 128) solved with sparse AMD + single symbolic LDL^T reuse.
    var qp = ex.Model.init(g);
    defer qp.deinit();
    const n: usize = 128;
    var q_entries: std.ArrayList(ex.sparse.Entry) = .empty;
    defer q_entries.deinit(g);
    for (0..n) |i| {
        const c_i: f64 = if (i % 2 == 0) -2.0 else 1.0;
        _ = try qp.addVar(0.0, 4.0, c_i);
        if (i > 0) try q_entries.append(g, .{ .row = i, .col = i - 1, .value = -0.25 });
        try q_entries.append(g, .{ .row = i, .col = i, .value = 2.0 });
        if (i + 1 < n) try q_entries.append(g, .{ .row = i, .col = i + 1, .value = -0.25 });
    }
    try qp.setQuadratic(q_entries.items);
    for (0..n / 4) |b| {
        _ = try qp.addConstraint(&.{
            .{ .variable = 4 * b, .coefficient = 1.0 },
            .{ .variable = 4 * b + 1, .coefficient = 1.0 },
        }, 1.0, 1.0);
    }

    var qp_stats = ex.barrier.Stats{};
    var qp_sol = try ex.barrier.solveWithStats(g, &qp, .{
        .tolerance = 1e-8,
        .kkt_solver = .sparse_ldl,
    }, &qp_stats);
    defer qp_sol.deinit();
    if (qp_sol.status != .optimal or !(try qp_sol.verify(&qp, &.{}, 1e-8))) return error.UnverifiedQp;
    if (qp_stats.sparse_symbolic_analyses != 1) return error.ExpectedSingleSymbolicAnalysis;

    // 2. Certified Primal Infeasibility on a 3D Coulomb SOCP via HSD.
    var inf_m = ex.Model.init(g);
    defer inf_m.deinit();
    const fn_v = try inf_m.addVar(0.0, 1.0, 1.0);
    const t1_v = try inf_m.addVar(2.0, 5.0, 0.0);
    const t2_v = try inf_m.addVar(-1.0, 1.0, 0.0);
    try inf_m.addSecondOrderCone(fn_v, t1_v, t2_v, 0.5);

    var inf_stats = ex.barrier.Stats{};
    var inf_sol = try ex.barrier.solveWithStats(g, &inf_m, .{
        .tolerance = 1e-8,
        .kkt_solver = .sparse_ldl,
        .hsd = .auto,
    }, &inf_stats);
    defer inf_sol.deinit();
    if (inf_sol.status != .infeasible or !(try inf_sol.verify(&inf_m, &.{}, 1e-8))) return error.UnverifiedInfeasible;

    // 3. Certified Primal Unboundedness on a degenerate PSD QP via HSD + Phase-I witness.
    var unb_m = ex.Model.init(g);
    defer unb_m.deinit();
    _ = try unb_m.addVar(0.0, ex.model.inf, -1.0);
    _ = try unb_m.addVar(0.0, ex.model.inf, -1.0);
    try unb_m.setQuadratic(&.{
        .{ .row = 0, .col = 0, .value = 1.0 },
        .{ .row = 0, .col = 1, .value = -1.0 },
        .{ .row = 1, .col = 0, .value = -1.0 },
        .{ .row = 1, .col = 1, .value = 1.0 },
    });
    _ = try unb_m.addConstraint(&.{
        .{ .variable = 0, .coefficient = 1.0 },
        .{ .variable = 1, .coefficient = -1.0 },
    }, -1.0, 1.0);

    var unb_stats = ex.barrier.Stats{};
    var unb_sol = try ex.barrier.solveWithStats(g, &unb_m, .{
        .tolerance = 1e-8,
        .kkt_solver = .sparse_ldl,
        .hsd = .auto,
    }, &unb_stats);
    defer unb_sol.deinit();
    if (unb_sol.status != .unbounded or !(try unb_sol.verify(&unb_m, &.{}, 1e-8))) return error.UnverifiedUnbounded;

    try out.print(
        "PUBLIC sparse_ldl/HSD PASS (extremum {s}): SparseQP128 obj={d:.8} gap={e} sym={d} kkt={d}; Infeasible sep={e}; Unbounded slope={e}\n",
        .{
            ex.version,
            qp_sol.objective,
            qp_sol.duality_gap,
            qp_stats.sparse_symbolic_analyses,
            qp_stats.kkt_factorizations,
            inf_sol.infeasibility_certificate.?.certified_separator,
            unb_sol.unboundedness_certificate.?.certified_slope,
        },
    );
    try out.flush();
}
