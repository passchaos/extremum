//! Ordinary public consumer of Extremum v0.2.3 certified sparse Dual Simplex
//! with BFRT, Dual Steepest-Edge, warm-start bound/cut re-optimization, and
//! opt-in MILP barrier+crossover root + warm dual simplex nodes.
const std = @import("std");
const ex = @import("extremum");

pub fn main(init: std.process.Init) !void {
    const g = init.gpa;
    var buf: [4096]u8 = undefined;
    var writer = std.Io.File.stdout().writer(init.io, &buf);
    const out = &writer.interface;

    // 1. Solve a sparse bounded LP (n = 256) with v0.2.2 barrier + crossover -> BasisCertificate.
    const n: usize = 256;
    var lp = ex.Model.init(g);
    defer lp.deinit();
    for (0..n) |j| {
        const c_j: f64 = -@as(f64, @floatFromInt((j * 11 + 3) % 19 + 1)) / 4.0;
        _ = try lp.addVar(0.0, 2.0, c_j);
    }
    for (0..n / 2) |i| {
        const k = 2 * i;
        if (k + 3 < n) {
            _ = try lp.addConstraint(&.{
                .{ .variable = k, .coefficient = 1.0 },
                .{ .variable = k + 1, .coefficient = 2.0 },
                .{ .variable = k + 2, .coefficient = 1.0 },
                .{ .variable = k + 3, .coefficient = 1.5 },
            }, -ex.model.inf, 4.5);
        }
        if (i % 4 == 0 and k + 1 < n) {
            _ = try lp.addConstraint(&.{
                .{ .variable = k, .coefficient = 1.0 },
                .{ .variable = k + 1, .coefficient = 1.0 },
            }, 1.0, 1.0);
        }
    }

    var root_cx = try ex.crossover.solveLpWithCrossover(
        g,
        &lp,
        .{ .tolerance = 1e-7, .kkt_solver = .sparse_ldl, .hsd = .off },
        .{ .tolerance = 1e-7 },
        null,
        null,
    );
    defer root_cx.deinit();
    if (root_cx.status != .optimal or !(try root_cx.verify(&lp, 1e-5))) return error.UnverifiedRoot;

    // 2. Warm-start Dual Simplex re-optimization after tightening bounds + appending a violated cut!
    const bcs = [_]ex.dual_simplex.BoundChange{
        .{ .variable = 0, .upper = 0.25 },
        .{ .variable = 10, .lower = 0.75 },
    };
    const cut_terms = [_]ex.model.Term{
        .{ .variable = 4, .coefficient = 1.0 },
        .{ .variable = 5, .coefficient = 1.0 },
        .{ .variable = 6, .coefficient = 1.0 },
    };
    const cut_rhs = root_cx.lp.x[4] + root_cx.lp.x[5] + root_cx.lp.x[6] - 0.35;
    const cuts = [_]ex.dual_simplex.CutRow{
        .{ .terms = &cut_terms, .lower = -ex.model.inf, .upper = cut_rhs },
    };

    var ws_stats = ex.dual_simplex.Stats{};
    var reopt = try ex.dual_simplex.reoptimizeWithAddedBoundsAndCuts(
        g,
        &lp,
        .{ .basis_certificate = .{ .parent_model = &lp, .certificate = &root_cx.basis_certificate.? } },
        &bcs,
        &cuts,
        .{ .tolerance = 1e-7, .dual_tolerance = 1e-7 },
        &ws_stats,
    );
    defer reopt.deinit();
    if (reopt.status != .optimal or !(try reopt.verify(&reopt.lp.source, 1e-5))) return error.UnverifiedWarmReopt;

    // 3. Opt-in MILP with barrier+crossover root + warm sparse dual simplex nodes.
    var milp_m = ex.Model.init(g);
    defer milp_m.deinit();
    const nm: usize = 16;
    for (0..nm) |j| {
        const c_j: f64 = -@as(f64, @floatFromInt((j * 7 + 5) % 13 + 3));
        _ = try milp_m.addBinary(c_j);
    }
    for (0..6) |r| {
        var terms: [5]ex.model.Term = undefined;
        for (0..5) |k| {
            terms[k] = .{ .variable = (r * 2 + k) % nm, .coefficient = @floatFromInt((k + r) % 4 + 2) };
        }
        _ = try milp_m.addConstraint(&terms, -ex.model.inf, 8.0);
    }

    var milp_sol = try milp_m.solveMilp(.{
        .use_barrier_crossover_root = true,
        .use_sparse_dual_reopt = true,
        .exact_cover = true,
        .exact_mir = true,
        .exact_dual_bound = true,
    });
    defer milp_sol.deinit();
    if (milp_sol.status != .optimal or !ex.milp.feasible(&milp_m, milp_sol.x, 0, true)) return error.UnverifiedMilp;

    try out.print(
        "PUBLIC dual_simplex_warmstart PASS (extremum {s}): root_obj={d:.6} warm_obj={d:.6} p1={d} p2={d} bfrt={d} dse={d} cold={}; MILP16 obj={d:.1} nodes={d} warm={d}\n",
        .{
            ex.version,
            root_cx.objective,
            reopt.objective,
            ws_stats.phase1_pivots,
            ws_stats.phase2_pivots,
            ws_stats.bfrt_flips,
            ws_stats.dse_updates,
            ws_stats.used_cold_fallback,
            milp_sol.objective,
            milp_sol.nodes,
            milp_sol.dual_reopt_stats.warm_starts,
        },
    );
    try out.flush();
}
