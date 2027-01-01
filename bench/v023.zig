//! CPU-only paired v0.2.3 ReleaseFast measurements (5 interleaved repeats; every solve verified):
//! 1. Cold Sparse Dual Simplex (BFRT+DSE) vs Cold Primal Revised Simplex across SmallLP16..SparseLP512.
//! 2. Warm-Start Re-Optimization (bound tightening + cut appending on solved SparseLP128/256/512 bases):
//!    Warm Sparse Dual Simplex vs Cold Dual Simplex vs Cold Primal Revised Simplex.
//! 3. Opt-In MILP (Barrier+Crossover Root + Warm Sparse Dual Simplex Nodes) vs Baseline MILP
//!    across small and medium/large sparse MILP benchmarks — honestly reporting both wins and overheads!
const std = @import("std");
const ex = @import("extremum");
const A = std.mem.Allocator;
const W = std.Io.Writer;
const repeats = 5;

fn ms(t0: std.Io.Timestamp, t1: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6;
}

fn buildSparseLp(g: A, n: usize) !ex.Model {
    var m = ex.Model.init(g);
    var m_owned = true;
    errdefer if (m_owned) m.deinit();
    for (0..n) |j| {
        const c_j: f64 = -@as(f64, @floatFromInt((j * 11 + 3) % 19 + 1)) / 4.0;
        _ = try m.addVar(0.0, 2.0, c_j);
    }
    for (0..n / 2) |i| {
        const k = 2 * i;
        if (k + 3 < n) {
            _ = try m.addConstraint(&.{
                .{ .variable = k, .coefficient = 1.0 },
                .{ .variable = k + 1, .coefficient = 2.0 },
                .{ .variable = k + 2, .coefficient = 1.0 },
                .{ .variable = k + 3, .coefficient = 1.5 },
            }, -ex.model.inf, 4.5);
        }
        if (i % 4 == 0 and k + 1 < n) {
            _ = try m.addConstraint(&.{
                .{ .variable = k, .coefficient = 1.0 },
                .{ .variable = k + 1, .coefficient = 1.0 },
            }, 1.0, 1.0);
        }
    }
    m_owned = false;
    return m;
}

fn buildSparseMilp(g: A, n: usize, n_int: usize) !ex.Model {
    var m = ex.Model.init(g);
    var m_owned = true;
    errdefer if (m_owned) m.deinit();
    for (0..n) |j| {
        const c_j: f64 = -@as(f64, @floatFromInt((j * 7 + 5) % 17 + 2)) / 2.0;
        if (j < n_int) {
            _ = try m.addBinary(c_j);
        } else {
            _ = try m.addVar(0.0, 2.0, c_j);
        }
    }
    // Coupled sparse capacity rows with dyadic coefficients (exact binary64 vertices!)
    for (0..n / 2) |i| {
        const k = 2 * i;
        if (k + 3 < n) {
            _ = try m.addConstraint(&.{
                .{ .variable = k, .coefficient = 2.0 },
                .{ .variable = k + 1, .coefficient = 1.0 },
                .{ .variable = k + 2, .coefficient = 2.0 },
                .{ .variable = k + 3, .coefficient = 1.0 },
            }, -ex.model.inf, 3.5);
        }
    }
    // Global coupling rows over the integer block to induce genuine B&B branching
    if (n_int >= 6) {
        var terms: std.ArrayList(ex.model.Term) = .empty;
        defer terms.deinit(g);
        for (0..n_int) |j| {
            try terms.append(g, .{ .variable = j, .coefficient = @floatFromInt((j % 3) + 2) });
        }
        _ = try m.addConstraint(terms.items, -ex.model.inf, @as(f64, @floatFromInt(n_int)) * 1.45);
    }
    m_owned = false;
    return m;
}

fn benchColdLp(io: std.Io, out: *W, m: *const ex.Model, name: []const u8) !void {
    var t_dual: [repeats]f64 = undefined;
    var t_primal: [repeats]f64 = undefined;
    var obj_d: f64 = 0;
    var obj_p: f64 = 0;
    var d_p1: usize = 0;
    var d_p2: usize = 0;
    var d_bfrt: usize = 0;
    var d_lu: usize = 0;
    var d_cold = false;
    var p_it: usize = 0;

    for (0..repeats) |r| {
        for (0..2) |idx| {
            const method = (r + idx) % 2;
            if (method == 0) {
                var st = ex.dual_simplex.Stats{};
                const t0 = std.Io.Clock.awake.now(io);
                var sol = try ex.dual_simplex.solveLp(m.allocator, m, .{ .tolerance = 1e-7, .dual_tolerance = 1e-7 }, &st);
                const t1 = std.Io.Clock.awake.now(io);
                defer sol.deinit();
                if (sol.status != .optimal or !(try sol.verify(m, 1e-5))) return error.UncertifiedDual;
                t_dual[r] = ms(t0, t1);
                obj_d = sol.objective;
                d_p1 = st.phase1_pivots;
                d_p2 = st.phase2_pivots;
                d_bfrt = st.bfrt_flips;
                d_lu = st.lu_factorizations;
                d_cold = st.used_cold_fallback;
            } else {
                const t0 = std.Io.Clock.awake.now(io);
                var sol = try m.solveLp(.{ .tolerance = 1e-7, .algorithm = .revised });
                const t1 = std.Io.Clock.awake.now(io);
                defer sol.deinit();
                if (sol.status != .optimal or !sol.verify(1e-5)) return error.UncertifiedPrimal;
                t_primal[r] = ms(t0, t1);
                obj_p = sol.objective;
                p_it = sol.proof.iterations;
            }
        }
        if (@abs(obj_d - obj_p) > 1e-5) return error.ObjectiveMismatch;
    }

    std.sort.pdq(f64, &t_dual, {}, std.sort.asc(f64));
    std.sort.pdq(f64, &t_primal, {}, std.sort.asc(f64));
    const ratio = t_primal[repeats / 2] / t_dual[repeats / 2];

    try out.print("\n{s} (n={d}, rows={d}) -- primal_simplex / dual_simplex = {d:.2}x\n", .{
        name, m.variables.items.len, m.constraints.items.len, ratio,
    });
    try out.print("dual_simplex   p50={d:.3}ms [{d:.3}..{d:.3}] obj={d:.6} p1={d} p2={d} bfrt={d} lu={d} cold={}\n", .{
        t_dual[repeats / 2], t_dual[0], t_dual[repeats - 1], obj_d, d_p1, d_p2, d_bfrt, d_lu, d_cold,
    });
    try out.print("primal_simplex p50={d:.3}ms [{d:.3}..{d:.3}] obj={d:.6} it={d}\n", .{
        t_primal[repeats / 2], t_primal[0], t_primal[repeats - 1], obj_p, p_it,
    });
    try out.flush();
}

fn benchWarmReopt(io: std.Io, out: *W, g: A, n: usize, name: []const u8) !void {
    var base = try buildSparseLp(g, n);
    defer base.deinit();

    // Solve base LP once with barrier+crossover -> BasisCertificate + BoundedBasis.
    var root_cx = try ex.crossover.solveLpWithCrossover(
        g,
        &base,
        .{ .tolerance = 1e-7, .kkt_solver = .sparse_ldl, .hsd = .off },
        .{ .tolerance = 1e-7 },
        null,
        null,
    );
    defer root_cx.deinit();
    if (root_cx.status != .optimal or !(try root_cx.verify(&base, 1e-5))) return error.UncertifiedRoot;

    var root_bb = try ex.dual_simplex.boundedBasisFromCrossover(g, &root_cx);
    defer root_bb.deinit();

    // Construct modified child model: 2 tightened bounds (B&B branching) + 2 violated cuts!
    var child = try base.clone(g);
    defer child.deinit();
    // Pick 2 basic/positive variables to tighten
    var v1: usize = 0;
    var v2: usize = n / 2;
    for (root_cx.lp.x, 0..) |xv, j| {
        if (xv > 0.35) {
            v1 = j;
            break;
        }
    }
    for (root_cx.lp.x[n / 2 ..], n / 2..) |xv, j| {
        if (xv > 0.35) {
            v2 = j;
            break;
        }
    }
    child.variables.items[v1].upper = @min(child.variables.items[v1].upper, @max(0.0, root_cx.lp.x[v1] - 0.3));
    child.variables.items[v2].upper = @min(child.variables.items[v2].upper, @max(0.0, root_cx.lp.x[v2] - 0.3));

    const c1_j = @min(4, n - 4);
    const c2_j = @min(n / 3, n - 4);
    const rhs1 = root_cx.lp.x[c1_j] + root_cx.lp.x[c1_j + 1] + root_cx.lp.x[c1_j + 2] - 0.4;
    const rhs2 = root_cx.lp.x[c2_j] + root_cx.lp.x[c2_j + 1] + root_cx.lp.x[c2_j + 2] - 0.4;
    _ = try child.addConstraint(&.{
        .{ .variable = c1_j, .coefficient = 1.0 },
        .{ .variable = c1_j + 1, .coefficient = 1.0 },
        .{ .variable = c1_j + 2, .coefficient = 1.0 },
    }, -ex.model.inf, rhs1);
    _ = try child.addConstraint(&.{
        .{ .variable = c2_j, .coefficient = 1.0 },
        .{ .variable = c2_j + 1, .coefficient = 1.0 },
        .{ .variable = c2_j + 2, .coefficient = 1.0 },
    }, -ex.model.inf, rhs2);

    var t_warm: [repeats]f64 = undefined;
    var t_cold_d: [repeats]f64 = undefined;
    var t_cold_p: [repeats]f64 = undefined;

    var obj_w: f64 = 0;
    var obj_cd: f64 = 0;
    var obj_cp: f64 = 0;
    var w_p2: usize = 0;
    var w_bfrt: usize = 0;
    var w_df: usize = 0;
    var cd_p2: usize = 0;
    var cp_it: usize = 0;

    for (0..repeats) |r| {
        for (0..3) |idx| {
            const method = (r + idx) % 3;
            if (method == 0) {
                var st = ex.dual_simplex.Stats{};
                const t0 = std.Io.Clock.awake.now(io);
                var sol = try ex.dual_simplex.reoptimizeFromBasis(
                    g,
                    &child,
                    .{ .bounded_basis = &root_bb },
                    .{ .tolerance = 1e-7, .dual_tolerance = 1e-7 },
                    &st,
                );
                const t1 = std.Io.Clock.awake.now(io);
                defer sol.deinit();
                if (sol.status != .optimal or !(try sol.verify(&child, 1e-5))) return error.UncertifiedWarm;
                t_warm[r] = ms(t0, t1);
                obj_w = sol.objective;
                w_p2 = st.phase2_pivots;
                w_bfrt = st.bfrt_flips;
                w_df = st.warm_dual_feasible;
            } else if (method == 1) {
                var st = ex.dual_simplex.Stats{};
                const t0 = std.Io.Clock.awake.now(io);
                var sol = try ex.dual_simplex.solveLp(g, &child, .{ .tolerance = 1e-7, .dual_tolerance = 1e-7 }, &st);
                const t1 = std.Io.Clock.awake.now(io);
                defer sol.deinit();
                if (sol.status != .optimal or !(try sol.verify(&child, 1e-5))) return error.UncertifiedColdDual;
                t_cold_d[r] = ms(t0, t1);
                obj_cd = sol.objective;
                cd_p2 = st.phase2_pivots;
            } else {
                const t0 = std.Io.Clock.awake.now(io);
                var sol = try child.solveLp(.{ .tolerance = 1e-7, .algorithm = .revised });
                const t1 = std.Io.Clock.awake.now(io);
                defer sol.deinit();
                if (sol.status != .optimal or !sol.verify(1e-5)) return error.UncertifiedColdPrimal;
                t_cold_p[r] = ms(t0, t1);
                obj_cp = sol.objective;
                cp_it = sol.proof.iterations;
            }
        }
        if (@abs(obj_w - obj_cd) > 1e-5 or @abs(obj_w - obj_cp) > 1e-5) return error.ObjectiveMismatch;
    }

    std.sort.pdq(f64, &t_warm, {}, std.sort.asc(f64));
    std.sort.pdq(f64, &t_cold_d, {}, std.sort.asc(f64));
    std.sort.pdq(f64, &t_cold_p, {}, std.sort.asc(f64));

    const vs_cold_d = t_cold_d[repeats / 2] / t_warm[repeats / 2];
    const vs_cold_p = t_cold_p[repeats / 2] / t_warm[repeats / 2];
    try out.print("\n{s} warm-reopt (+2 bounds, +2 cuts) -- vs cold_dual={d:.2}x, vs cold_primal={d:.2}x\n", .{
        name, vs_cold_d, vs_cold_p,
    });
    try out.print("warm_dual   p50={d:.3}ms [{d:.3}..{d:.3}] obj={d:.6} piv={d} bfrt={d} dual_feas={d}\n", .{
        t_warm[repeats / 2], t_warm[0], t_warm[repeats - 1], obj_w, w_p2, w_bfrt, w_df,
    });
    try out.print("cold_dual   p50={d:.3}ms [{d:.3}..{d:.3}] obj={d:.6} piv={d}\n", .{
        t_cold_d[repeats / 2], t_cold_d[0], t_cold_d[repeats - 1], obj_cd, cd_p2,
    });
    try out.print("cold_primal p50={d:.3}ms [{d:.3}..{d:.3}] obj={d:.6} it={d}\n", .{
        t_cold_p[repeats / 2], t_cold_p[0], t_cold_p[repeats - 1], obj_cp, cp_it,
    });
    try out.flush();
}

fn benchMilp(io: std.Io, out: *W, m: *const ex.Model, name: []const u8) !void {
    var t_base: [repeats]f64 = undefined;
    var t_opt: [repeats]f64 = undefined;
    var obj_b: f64 = 0;
    var obj_o: f64 = 0;
    var nodes_b: usize = 0;
    var nodes_o: usize = 0;
    var warm_o: usize = 0;
    var wdf_o: usize = 0;
    var p2_o: usize = 0;

    const base_opts = ex.milp.Options{ .cuts = false, .branching = .pseudocost };
    const opt_opts = ex.milp.Options{
        .cuts = false,
        .branching = .pseudocost,
        .use_barrier_crossover_root = true,
        .use_sparse_dual_reopt = true,
    };

    for (0..repeats) |r| {
        for (0..2) |idx| {
            const method = (r + idx) % 2;
            if (method == 0) {
                const t0 = std.Io.Clock.awake.now(io);
                var sol = try m.solveMilp(base_opts);
                const t1 = std.Io.Clock.awake.now(io);
                defer sol.deinit();
                if (sol.status != .optimal or !ex.milp.feasible(m, sol.x, 0, true)) return error.UncertifiedBaseMilp;
                t_base[r] = ms(t0, t1);
                obj_b = sol.objective;
                nodes_b = sol.nodes;
            } else {
                const t0 = std.Io.Clock.awake.now(io);
                var sol = try m.solveMilp(opt_opts);
                const t1 = std.Io.Clock.awake.now(io);
                defer sol.deinit();
                if (sol.status != .optimal or !ex.milp.feasible(m, sol.x, 0, true)) return error.UncertifiedOptMilp;
                t_opt[r] = ms(t0, t1);
                obj_o = sol.objective;
                nodes_o = sol.nodes;
                warm_o = sol.dual_reopt_stats.warm_starts;
                wdf_o = sol.dual_reopt_stats.warm_dual_feasible;
                p2_o = sol.dual_reopt_stats.phase2_pivots;
            }
        }
        if (@abs(obj_b - obj_o) > 1e-5) return error.ObjectiveMismatch;
    }

    std.sort.pdq(f64, &t_base, {}, std.sort.asc(f64));
    std.sort.pdq(f64, &t_opt, {}, std.sort.asc(f64));
    const ratio = t_base[repeats / 2] / t_opt[repeats / 2];

    try out.print("\n{s} (n={d}, rows={d}) -- baseline_milp / opt_in_milp = {d:.2}x\n", .{
        name, m.variables.items.len, m.constraints.items.len, ratio,
    });
    try out.print("baseline_milp p50={d:.3}ms [{d:.3}..{d:.3}] obj={d:.4} nodes={d}\n", .{
        t_base[repeats / 2], t_base[0], t_base[repeats - 1], obj_b, nodes_b,
    });
    try out.print("opt_in_milp   p50={d:.3}ms [{d:.3}..{d:.3}] obj={d:.4} nodes={d} warm={d} dual_feas={d} p2={d}\n", .{
        t_opt[repeats / 2], t_opt[0], t_opt[repeats - 1], obj_o, nodes_o, warm_o, wdf_o, p2_o,
    });
    try out.flush();
}

pub fn main(init: std.process.Init) !void {
    const g = init.gpa;
    const io = init.io;
    var buf: [8192]u8 = undefined;
    var writer = std.Io.File.stdout().writer(io, &buf);
    const out = &writer.interface;

    try out.print("extremum {s}: CPU-only v0.2.3 benchmarks (5 interleaved repeats; every solve verified)\n", .{ex.version});
    try out.print("\n=== 1. Cold Sparse Dual Simplex (BFRT+DSE) vs Primal Revised Simplex ===\n", .{});
    const lp_sizes = [_]struct { n: usize, name: []const u8 }{
        .{ .n = 16, .name = "SmallLP16" },
        .{ .n = 64, .name = "SparseLP64" },
        .{ .n = 128, .name = "SparseLP128" },
        .{ .n = 256, .name = "SparseLP256" },
        .{ .n = 512, .name = "SparseLP512" },
    };
    for (lp_sizes) |sz| {
        var m = try buildSparseLp(g, sz.n);
        defer m.deinit();
        try benchColdLp(io, out, &m, sz.name);
    }

    try out.print("\n=== 2. Warm-Start Re-Optimization (+2 Bound Tightenings, +2 Violated Cuts) ===\n", .{});
    try benchWarmReopt(io, out, g, 128, "SparseLP128");
    try benchWarmReopt(io, out, g, 256, "SparseLP256");
    try benchWarmReopt(io, out, g, 512, "SparseLP512");

    try out.print("\n=== 3. Opt-In MILP (Barrier+Crossover Root + Warm Dual Simplex Nodes) vs Baseline MILP ===\n", .{});
    {
        var rm = try buildSparseMilp(g, 6, 4);
        defer rm.deinit();
        try benchMilp(io, out, &rm, "RootOnlyMILP6");
    }
    {
        var tm = try buildSparseMilp(g, 8, 6);
        defer tm.deinit();
        try benchMilp(io, out, &tm, "TinyMILP8");
    }
    {
        var sm = try buildSparseMilp(g, 16, 10);
        defer sm.deinit();
        try benchMilp(io, out, &sm, "SmallMILP16");
    }
    {
        var mm = try buildSparseMilp(g, 80, 12);
        defer mm.deinit();
        try benchMilp(io, out, &mm, "SparseMILP80");
    }
    {
        var lm = try buildSparseMilp(g, 160, 12);
        defer lm.deinit();
        try benchMilp(io, out, &lm, "SparseMILP160");
    }
    {
        var xm = try buildSparseMilp(g, 256, 12);
        defer xm.deinit();
        try benchMilp(io, out, &xm, "SparseMILP256");
    }
}
