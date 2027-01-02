//! Ordinary public consumer of Extremum v0.2.5:
//! 1. Hyper-sparse Gilbert-Peierls topological DFS FTRAN/BTRAN + Markowitz degree-bucket
//!    sparse LU + Forrest-Tomlin updates in certified sparse Dual Simplex (`extremum.dual_simplex`).
//! 2. Opt-in exact-rational 2-row aggregated MIR/c-MIR cuts (`extremum.exact_aggr_cuts`)
//!    canceling continuous linking slacks around fractional integer variables and verified
//!    directly on the ORIGINAL unrelaxed MILP!
const std = @import("std");
const ex = @import("extremum");

pub fn main(init: std.process.Init) !void {
    const g = init.gpa;
    var buf: [4096]u8 = undefined;
    var writer = std.Io.File.stdout().writer(init.io, &buf);
    const out = &writer.interface;

    // 1. Hyper-sparse LP (n = 512) with Gilbert-Peierls DFS FTRAN/BTRAN & Markowitz LU.
    const n_sparse: usize = 512;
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

    var ds_stats = ex.dual_simplex.Stats{};
    var ds_sol = try ex.dual_simplex.solveLp(g, &sparse_lp, .{
        .tolerance = 1e-8,
        .dual_tolerance = 1e-8,
        .use_forrest_tomlin = true,
        .use_hyper_sparse = true,
        .allow_cold_fallback = false,
    }, &ds_stats);
    defer ds_sol.deinit();
    if (ds_sol.status != .optimal or !(try ds_sol.verify(&sparse_lp, 1e-6))) return error.UnverifiedHyperSparseLp;

    // 2. Direct exact-rational 2-row aggregated MIR cut canceling a continuous variable
    //    where 1-row MIR emits 0 cuts: 2*x0 - s <= 3, 2*x1 + s <= 2 => x0 + x1 <= 2.
    var pair_m = ex.Model.init(g);
    defer pair_m.deinit();
    _ = try pair_m.addInteger(0.0, 2.0, -2.0);
    _ = try pair_m.addInteger(0.0, 2.0, -1.0);
    _ = try pair_m.addVar(0.0, 10.0, 0.0);
    _ = try pair_m.addConstraint(&.{
        .{ .variable = 0, .coefficient = 2.0 },
        .{ .variable = 2, .coefficient = -1.0 },
    }, -ex.model.inf, 3.0);
    _ = try pair_m.addConstraint(&.{
        .{ .variable = 1, .coefficient = 2.0 },
        .{ .variable = 2, .coefficient = 1.0 },
    }, -ex.model.inf, 2.0);

    var lp_rel = try pair_m.solveLp(.{});
    defer lp_rel.deinit();
    var proof = try ex.exact_aggr_cuts.derivePair(g, &pair_m, 0, .upper, 1, .upper, 1, 1, 2, lp_rel.x, .{}, null);
    defer proof.deinit();
    if (!(try proof.verify(&pair_m))) return error.UnverifiedAggrMirProof;

    // 3. Multi-block MILP with opt-in exact_aggr_cuts = true + use_sparse_dual_reopt = true.
    var milp_m = ex.Model.init(g);
    defer milp_m.deinit();
    const blocks: usize = 6;
    for (0..blocks) |b| {
        const c0 = -@as(f64, @floatFromInt((b * 5 + 3) % 7 + 3)) / 2.0;
        const c1 = -@as(f64, @floatFromInt((b * 3 + 2) % 5 + 1)) / 2.0;
        _ = try milp_m.addInteger(0.0, 3.0, c0);
        _ = try milp_m.addInteger(0.0, 3.0, c1);
        _ = try milp_m.addVar(0.0, 6.0, 0.0);
    }
    for (0..blocks) |b| {
        const base = b * 3;
        _ = try milp_m.addConstraint(&.{
            .{ .variable = base + 0, .coefficient = 2.0 },
            .{ .variable = base + 2, .coefficient = -1.0 },
        }, -ex.model.inf, 3.0);
        _ = try milp_m.addConstraint(&.{
            .{ .variable = base + 1, .coefficient = 2.0 },
            .{ .variable = base + 2, .coefficient = 1.0 },
        }, -ex.model.inf, 2.0);
    }
    var global_terms: std.ArrayList(ex.model.Term) = .empty;
    defer global_terms.deinit(g);
    for (0..blocks) |b| {
        try global_terms.append(g, .{ .variable = b * 3 + 0, .coefficient = 1.0 });
        try global_terms.append(g, .{ .variable = b * 3 + 1, .coefficient = 1.0 });
    }
    _ = try milp_m.addConstraint(global_terms.items, -ex.model.inf, @as(f64, @floatFromInt(blocks)) * 1.75);

    var sol_milp = try ex.milp.solve(&milp_m, .{
        .cuts = false,
        .branching = .pseudocost,
        .exact_aggr_cuts = true,
        .exact_aggr_cuts_max_rounds = 2,
        .use_sparse_dual_reopt = true,
    });
    defer sol_milp.deinit();
    if (sol_milp.status != .optimal or !ex.milp.feasible(&milp_m, sol_milp.x, 0.0, true)) return error.UnverifiedMilp;

    try out.print(
        "extremum {s} example-hypersparse-aggr-cuts: ok\n" ++
            "  hyper_sparse_lp512: obj={d:.6} pivots={d} lu={d} lu_nnz={d} ftran_sp={d} btran_sp={d} verified=true\n" ++
            "  aggr_mir_pair: mult=({d},{d}) canceled_var={d} rhs={d} verified=true\n" ++
            "  aggr_cuts_milp: obj={d:.6} nodes={d} aggr_cuts={d} warm_dual={d} zero_tol_feasible=true\n",
        .{
            ex.version,
            ds_sol.objective,
            ds_stats.phase2_pivots,
            ds_stats.lu_factorizations,
            ds_stats.lu_nnz,
            ds_stats.ftran_sparse_calls,
            ds_stats.btran_sparse_calls,
            proof.mult_1,
            proof.mult_2,
            proof.canceled_var.?,
            proof.int_rhs,
            sol_milp.objective,
            sol_milp.nodes,
            sol_milp.exact_aggr_cuts_stats.admitted,
            sol_milp.dual_reopt_stats.warm_starts,
        },
    );
    try out.flush();
}
