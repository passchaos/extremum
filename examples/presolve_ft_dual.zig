//! Ordinary public consumer of Extremum v0.2.4:
//! 1. Sparse Forrest-Tomlin rank-1 LU updates + incremental exact-formula DSE pricing
//!    in certified sparse Dual Simplex (`extremum.dual_simplex`).
//! 2. Opt-in certified exact-rational LP structural presolve + exact primal/dual postsolve
//!    verified on the ORIGINAL unpresolved model (`exact_presolve = true`).
//! 3. Opt-in certified exact-rational MILP structural presolve + zero-tolerance original
//!    postsolve verification (`exact_structural_presolve = true`).
const std = @import("std");
const ex = @import("extremum");

pub fn main(init: std.process.Init) !void {
    const g = init.gpa;
    var buf: [4096]u8 = undefined;
    var writer = std.Io.File.stdout().writer(init.io, &buf);
    const out = &writer.interface;

    // 1. Sparse LP (n = 256) with Forrest-Tomlin rank-1 LU updates & incremental DSE.
    const n_sparse: usize = 256;
    var sparse_lp = ex.Model.init(g);
    defer sparse_lp.deinit();
    for (0..n_sparse) |j| {
        const c_j: f64 = -@as(f64, @floatFromInt((j * 11 + 3) % 19 + 1)) / 4.0;
        _ = try sparse_lp.addVar(0.0, 2.0, c_j);
    }
    for (0..n_sparse / 2) |i| {
        const k = 2 * i;
        if (k + 3 < n_sparse) {
            _ = try sparse_lp.addConstraint(&.{
                .{ .variable = k, .coefficient = 1.0 },
                .{ .variable = k + 1, .coefficient = 2.0 },
                .{ .variable = k + 2, .coefficient = 1.0 },
                .{ .variable = k + 3, .coefficient = 1.5 },
            }, -ex.model.inf, 4.5);
        }
        if (i % 4 == 0 and k + 1 < n_sparse) {
            _ = try sparse_lp.addConstraint(&.{
                .{ .variable = k, .coefficient = 1.0 },
                .{ .variable = k + 1, .coefficient = 1.0 },
            }, 1.0, 1.0);
        }
    }

    var ft_stats = ex.dual_simplex.Stats{};
    var ft_sol = try ex.dual_simplex.solveLp(g, &sparse_lp, .{
        .tolerance = 1e-8,
        .dual_tolerance = 1e-8,
        .use_forrest_tomlin = true,
        .lu_max_updates = 64,
        .dse_refresh_interval = 256,
        .allow_cold_fallback = false,
    }, &ft_stats);
    defer ft_sol.deinit();
    if (ft_sol.status != .optimal or !(try ft_sol.verify(&sparse_lp, 1e-6))) return error.UnverifiedFtDual;

    // 2. Structured LP with fixed vars, singletons, doubleton equalities, parallel rows,
    //    dual-fixed & implied-free columns solved with opt-in exact_presolve = true.
    var pre_lp = ex.Model.init(g);
    defer pre_lp.deinit();
    const blocks: usize = 32;
    for (0..blocks) |b| {
        const base = b * 4;
        _ = try pre_lp.addVar(0.0, 10.0, -2.0); // x0
        _ = try pre_lp.addVar(0.0, 20.0, -1.0); // x1 = 2*x0 + 1 (doubleton)
        _ = try pre_lp.addVar(0.0, 5.0, -3.0); // x2
        _ = try pre_lp.addVar(1.0, 1.0, 0.5); // x3 fixed = 1
        _ = try pre_lp.addConstraint(&.{.{ .variable = base + 0, .coefficient = 2.0 }}, -ex.model.inf, 6.0);
        _ = try pre_lp.addConstraint(&.{
            .{ .variable = base + 0, .coefficient = -2.0 },
            .{ .variable = base + 1, .coefficient = 1.0 },
        }, 1.0, 1.0);
        _ = try pre_lp.addConstraint(&.{
            .{ .variable = base + 0, .coefficient = 1.0 },
            .{ .variable = base + 2, .coefficient = 2.0 },
            .{ .variable = base + 3, .coefficient = 1.0 },
        }, -ex.model.inf, 8.0);
        // Parallel redundant duplicate row
        _ = try pre_lp.addConstraint(&.{
            .{ .variable = base + 0, .coefficient = 2.0 },
            .{ .variable = base + 2, .coefficient = 4.0 },
            .{ .variable = base + 3, .coefficient = 2.0 },
        }, -ex.model.inf, 20.0);
    }

    var pre_stats = ex.dual_simplex.Stats{};
    var pre_sol = try ex.dual_simplex.solveLp(g, &pre_lp, .{
        .tolerance = 1e-8,
        .dual_tolerance = 1e-8,
        .exact_presolve = true,
        .allow_cold_fallback = false,
    }, &pre_stats);
    defer pre_sol.deinit();
    if (pre_sol.status != .optimal or !(try pre_sol.verify(&pre_lp, 1e-6))) return error.UnverifiedPresolveLp;

    // 3. Opt-in exact structural MILP presolve + zero-tolerance original feasibility check.
    var milp_m = ex.Model.init(g);
    defer milp_m.deinit();
    for (0..8) |b| {
        const base = b * 3;
        _ = try milp_m.addBinary(-4.0);
        _ = try milp_m.addInteger(0.0, 4.0, -3.0);
        _ = try milp_m.addInteger(0.0, 12.0, -1.0);
        _ = try milp_m.addConstraint(&.{.{ .variable = base + 1, .coefficient = 2.0 }}, -ex.model.inf, 3.0);
        _ = try milp_m.addConstraint(&.{
            .{ .variable = base + 1, .coefficient = -2.0 },
            .{ .variable = base + 2, .coefficient = 1.0 },
        }, 0.0, 0.0);
        _ = try milp_m.addConstraint(&.{
            .{ .variable = base + 0, .coefficient = 2.0 },
            .{ .variable = base + 1, .coefficient = 1.0 },
        }, -ex.model.inf, 2.5);
    }

    var milp_sol = try milp_m.solveMilp(.{
        .exact_structural_presolve = true,
        .use_sparse_dual_reopt = true,
    });
    defer milp_sol.deinit();
    if (milp_sol.status != .optimal or !ex.milp.feasible(&milp_m, milp_sol.x, 0.0, true)) return error.UnverifiedPresolveMilp;

    try out.print(
        "PUBLIC presolve_ft_dual PASS (extremum {s}): SparseLP256 obj={d:.6} ft_upd={d} ft_ref={d} dse={d}; PresolveLP128 obj={d:.6} elim_v={d} elim_r={d} fb={d}; PresolveMILP24 obj={d:.1} elim_v={d} nodes={d}\n",
        .{
            ex.version,
            ft_sol.objective,
            ft_stats.ft_updates,
            ft_stats.ft_refactors,
            ft_stats.dse_updates,
            pre_sol.objective,
            pre_stats.presolve_eliminated_vars,
            pre_stats.presolve_eliminated_rows,
            pre_stats.presolve_fallbacks,
            milp_sol.objective,
            milp_sol.exact_structural_presolve_stats.eliminated_vars,
            milp_sol.nodes,
        },
    );
    try out.flush();
}
