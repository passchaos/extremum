//! Ordinary public consumer of Extremum v0.2.6:
//! 1. Koberstein Two-Pass Harris Long-Step Bound-Flipping Dual Ratio Test (BFRT) +
//!    pure zero-cost bound-flipping steps + hyper-sparse dirty-row indexed-heap dual
//!    pricing in certified sparse Dual Simplex (`extremum.dual_simplex`).
//! 2. Opt-in exact-rational `{0, 1/2}` Chvatal-Gomory cuts via GF(2) Gaussian
//!    elimination (`extremum.exact_zero_half`), deriving 5-cycle odd-hole and
//!    Edmonds blossom inequalities missed by 1-row MIR and 2-row aggregated MIR!
const std = @import("std");
const ex = @import("extremum");

pub fn main(init: std.process.Init) !void {
    const g = init.gpa;
    var buf: [4096]u8 = undefined;
    var writer = std.Io.File.stdout().writer(init.io, &buf);
    const out = &writer.interface;

    // 1. Boxed Sparse LP (n = 512) solved with Koberstein BFRT + dirty-row InfeasHeap pricing.
    const n_boxed: usize = 512;
    var boxed_lp = ex.Model.init(g);
    defer boxed_lp.deinit();
    for (0..n_boxed) |j| {
        const c_j: f64 = -@as(f64, @floatFromInt((j * 13 + 7) % 23 + 1)) / 4.0;
        const u_j: f64 = @as(f64, @floatFromInt((j * 5 + 3) % 7 + 1)) * 0.5;
        _ = try boxed_lp.addVar(0.0, u_j, c_j);
    }
    const offsets = [_]usize{ 0, 1, 2, 3, 7, 13, 29, 53 };
    for (0..n_boxed / 2) |i| {
        const k = 2 * i;
        var terms: [8]ex.model.Term = undefined;
        var len: usize = 0;
        for (offsets, 0..) |off, t| {
            const col = (k + off) % n_boxed;
            var dup = false;
            for (terms[0..len]) |prev| if (prev.variable == col) {
                dup = true;
                break;
            };
            if (!dup) {
                const coeff = @as(f64, @floatFromInt(((i + t * 3) % 5) + 1)) * 0.5;
                terms[len] = .{ .variable = col, .coefficient = coeff };
                len += 1;
            }
        }
        _ = try boxed_lp.addConstraint(terms[0..len], -ex.model.inf, 4.0 + @as(f64, @floatFromInt(i % 4)));
    }

    var ds_stats = ex.dual_simplex.Stats{};
    var ds_sol = try ex.dual_simplex.solveLp(g, &boxed_lp, .{
        .tolerance = 1e-8,
        .dual_tolerance = 1e-8,
        .use_bfrt = true,
        .use_forrest_tomlin = true,
        .use_hyper_sparse = true,
        .allow_cold_fallback = false,
    }, &ds_stats);
    defer ds_sol.deinit();
    if (ds_sol.status != .optimal or !(try ds_sol.verify(&boxed_lp, 1e-6))) return error.UnverifiedBoxedLp;

    // 2. Direct exact `{0, 1/2}`-CG 5-cycle odd-hole cut (1-row MIR and 2-row aggr emit 0 cuts!).
    var c5 = ex.Model.init(g);
    defer c5.deinit();
    for (0..5) |_| _ = try c5.addBinary(-1.0);
    for (0..5) |i| {
        _ = try c5.addConstraint(&.{
            .{ .variable = i, .coefficient = 1.0 },
            .{ .variable = (i + 1) % 5, .coefficient = 1.0 },
        }, -ex.model.inf, 1.0);
    }
    var lp_c5 = try c5.solveLp(.{});
    defer lp_c5.deinit();
    const c5_refs = [_]ex.exact_zero_half.RowRef{
        .{ .row = 0, .sign = .upper },
        .{ .row = 1, .sign = .upper },
        .{ .row = 2, .sign = .upper },
        .{ .row = 3, .sign = .upper },
        .{ .row = 4, .sign = .upper },
    };
    var proof = try ex.exact_zero_half.deriveSubset(g, &c5, &c5_refs, lp_c5.x, .{}, null);
    defer proof.deinit();
    if (!(try proof.verify(&c5))) return error.UnverifiedZeroHalfProof;

    // 3. Multi-blossom non-bipartite matching MILP solved with opt-in exact_zero_half_cuts = true.
    var milp_m = ex.Model.init(g);
    defer milp_m.deinit();
    const comps: usize = 5;
    for (0..comps) |c| {
        for (0..3) |e| {
            const w = -@as(f64, @floatFromInt(((c * 5 + e * 2) % 4) + 4)) / 4.0;
            _ = try milp_m.addBinary(w);
        }
    }
    for (0..comps - 1) |_| _ = try milp_m.addBinary(-0.25); // bridge edges
    for (0..comps) |c| {
        const eb = c * 3;
        var v0_terms: [3]ex.model.Term = undefined;
        var v0_len: usize = 0;
        v0_terms[v0_len] = .{ .variable = eb + 0, .coefficient = 1.0 };
        v0_len += 1;
        v0_terms[v0_len] = .{ .variable = eb + 2, .coefficient = 1.0 };
        v0_len += 1;
        if (c > 0) {
            v0_terms[v0_len] = .{ .variable = comps * 3 + (c - 1), .coefficient = 1.0 };
            v0_len += 1;
        }
        _ = try milp_m.addConstraint(v0_terms[0..v0_len], -ex.model.inf, 1.0);
        _ = try milp_m.addConstraint(&.{
            .{ .variable = eb + 0, .coefficient = 1.0 },
            .{ .variable = eb + 1, .coefficient = 1.0 },
        }, -ex.model.inf, 1.0);
        var v2_terms: [3]ex.model.Term = undefined;
        var v2_len: usize = 0;
        v2_terms[v2_len] = .{ .variable = eb + 1, .coefficient = 1.0 };
        v2_len += 1;
        v2_terms[v2_len] = .{ .variable = eb + 2, .coefficient = 1.0 };
        v2_len += 1;
        if (c + 1 < comps) {
            v2_terms[v2_len] = .{ .variable = comps * 3 + c, .coefficient = 1.0 };
            v2_len += 1;
        }
        _ = try milp_m.addConstraint(v2_terms[0..v2_len], -ex.model.inf, 1.0);
    }

    var sol_milp = try ex.milp.solve(&milp_m, .{
        .cuts = false,
        .branching = .pseudocost,
        .exact_zero_half_cuts = true,
        .exact_zero_half_cuts_max_rounds = 2,
        .use_sparse_dual_reopt = true,
    });
    defer sol_milp.deinit();
    if (sol_milp.status != .optimal or !ex.milp.feasible(&milp_m, sol_milp.x, 0.0, true)) return error.UnverifiedMilp;

    try out.print(
        "extremum {s} example-bfrt-zero-half: ok\n" ++
            "  boxed_sparse_lp512: obj={d:.6} pivots={d} bfrt_flips={d} pure_flips={d} sp_picks={d} dirty_upd={d} verified=true\n" ++
            "  zero_half_c5_proof: rows={d} adj_rhs={d} int_rhs={d} norm_gcd={d} verified=true\n" ++
            "  blossom_matching_milp: obj={d:.6} nodes={d} zh_cuts={d} warm_dual={d} zero_tol_feasible=true\n",
        .{
            ex.version,
            ds_sol.objective,
            ds_stats.phase2_pivots,
            ds_stats.bfrt_flips,
            ds_stats.bfrt_pure_flips,
            ds_stats.sparse_pricing_picks,
            ds_stats.pricing_dirty_updates,
            proof.rows.len,
            proof.adj_rhs,
            proof.int_rhs,
            proof.norm_gcd,
            sol_milp.objective,
            sol_milp.nodes,
            sol_milp.exact_zero_half_cuts_stats.admitted,
            sol_milp.dual_reopt_stats.warm_starts,
        },
    );
    try out.flush();
}
