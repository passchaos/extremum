//! CPU-only paired v0.2.5 ReleaseFast measurements (5 interleaved repeats; every solve verified):
//! 1. Hyper-Sparse Gilbert-Peierls Topological DFS FTRAN/BTRAN + Markowitz Degree-Bucket LU
//!    (`use_hyper_sparse = true` vs `false`) across SmallLP16, SparseLP64..2048, and CoupledLP256..512
//!    (reporting total end-to-end p50, pure solve vs verify breakdown, lu_nnz, and sparse reach hit rates).
//! 2. Opt-In Exact-Rational 2-Row Aggregated MIR Cuts (`exact_aggr_cuts = true` vs `false` vs
//!    1-row `exact_mir = true`) across AggrCancelMILP6..12 and MixedAggrMILP8..14, plus
//!    SparseMILP80..256 with opt-in `use_sparse_dual_reopt = true` (every solve zero-tolerance verified).
const std = @import("std");
const ex = @import("extremum");
const A = std.mem.Allocator;
const W = std.Io.Writer;
const repeats = 5;

fn ms(t0: std.Io.Timestamp, t1: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6;
}

pub fn buildSparseLp(g: A, n: usize) !ex.Model {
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

pub fn buildCoupledLp(g: A, n: usize) !ex.Model {
    var m = ex.Model.init(g);
    var m_owned = true;
    errdefer if (m_owned) m.deinit();
    for (0..n) |j| {
        const c_j: f64 = -@as(f64, @floatFromInt((j * 17 + 5) % 29 + 1)) / 4.0;
        _ = try m.addVar(0.0, 3.0, c_j);
    }
    for (0..n / 2) |i| {
        const k = 2 * i;
        const j0 = k % n;
        const j1 = (k + 1) % n;
        const j2 = (k + 7) % n;
        const j3 = (k + 19) % n;
        const j4 = (k + 37) % n;
        _ = try m.addConstraint(&.{
            .{ .variable = j0, .coefficient = 1.0 },
            .{ .variable = j1, .coefficient = 2.0 },
            .{ .variable = j2, .coefficient = 1.5 },
            .{ .variable = j3, .coefficient = 0.5 },
            .{ .variable = j4, .coefficient = 1.0 },
        }, -ex.model.inf, 6.0);
        if (i % 3 == 0) {
            const e0 = k % n;
            const e1 = (k + 3) % n;
            const e2 = (k + 13) % n;
            _ = try m.addConstraint(&.{
                .{ .variable = e0, .coefficient = 1.0 },
                .{ .variable = e1, .coefficient = -0.5 },
                .{ .variable = e2, .coefficient = 1.0 },
            }, 1.0, 4.0);
        }
    }
    m_owned = false;
    return m;
}

/// Multi-block MILP where continuous linking slacks hide the integrality gap from 1-row MIR
/// (`2*x0 - s <= 3`, `2*x1 + s <= 2` per block, plus cross-block coupling). Exact 2-row
/// aggregation cancels `s` to derive `x0 + x1 <= 2` per block on the ORIGINAL unrelaxed MILP!
pub fn buildAggrCancelMilp(g: A, blocks: usize) !ex.Model {
    var m = ex.Model.init(g);
    var m_owned = true;
    errdefer if (m_owned) m.deinit();
    for (0..blocks) |b| {
        const c0 = -@as(f64, @floatFromInt((b * 7 + 3) % 11 + 4)) / 2.0;
        const c1 = -@as(f64, @floatFromInt((b * 5 + 2) % 9 + 2)) / 2.0;
        _ = try m.addInteger(0.0, 3.0, c0);
        _ = try m.addInteger(0.0, 3.0, c1);
        _ = try m.addVar(0.0, 6.0, 0.0);
    }
    for (0..blocks) |b| {
        const base = b * 3;
        _ = try m.addConstraint(&.{
            .{ .variable = base + 0, .coefficient = 2.0 },
            .{ .variable = base + 2, .coefficient = -1.0 },
        }, -ex.model.inf, 3.0);
        _ = try m.addConstraint(&.{
            .{ .variable = base + 1, .coefficient = 2.0 },
            .{ .variable = base + 2, .coefficient = 1.0 },
        }, -ex.model.inf, 2.0);
    }
    // Cross-block coupling knapsack rows to create nontrivial B&B search without cuts.
    var terms: std.ArrayList(ex.model.Term) = .empty;
    defer terms.deinit(g);
    for (0..blocks) |b| {
        try terms.append(g, .{ .variable = b * 3 + 0, .coefficient = @floatFromInt((b % 3) + 2) });
        try terms.append(g, .{ .variable = b * 3 + 1, .coefficient = @floatFromInt(((b + 1) % 3) + 1) });
    }
    _ = try m.addConstraint(terms.items, -ex.model.inf, @as(f64, @floatFromInt(blocks)) * 4.85);
    m_owned = false;
    return m;
}

pub fn buildSparseMilp(g: A, n: usize, n_int: usize) !ex.Model {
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

fn benchHyperVsDense(io: std.Io, out: *W, m: *const ex.Model, name: []const u8) !void {
    var t_hyper: [repeats]f64 = undefined;
    var t_dense: [repeats]f64 = undefined;
    var t_ver: [repeats]f64 = undefined;
    var st_h = ex.dual_simplex.Stats{};
    var st_d = ex.dual_simplex.Stats{};
    var obj_h: f64 = 0;
    var obj_d: f64 = 0;

    for (0..repeats) |r| {
        for (0..2) |idx| {
            const method = (r + idx) % 2;
            if (method == 0) {
                var st = ex.dual_simplex.Stats{};
                const t0 = std.Io.Clock.awake.now(io);
                var sol = try ex.dual_simplex.solveLp(m.allocator, m, .{
                    .tolerance = 1e-7,
                    .dual_tolerance = 1e-7,
                    .use_forrest_tomlin = true,
                    .use_hyper_sparse = true,
                    .allow_cold_fallback = false,
                }, &st);
                const t1 = std.Io.Clock.awake.now(io);
                defer sol.deinit();
                const tv0 = std.Io.Clock.awake.now(io);
                if (sol.status != .optimal or !(try sol.verify(m, 1e-5))) return error.UncertifiedHyper;
                const tv1 = std.Io.Clock.awake.now(io);
                t_hyper[r] = ms(t0, t1);
                t_ver[r] = ms(tv0, tv1);
                st_h = st;
                obj_h = sol.objective;
            } else {
                var st = ex.dual_simplex.Stats{};
                const t0 = std.Io.Clock.awake.now(io);
                var sol = try ex.dual_simplex.solveLp(m.allocator, m, .{
                    .tolerance = 1e-7,
                    .dual_tolerance = 1e-7,
                    .use_forrest_tomlin = true,
                    .use_hyper_sparse = false,
                    .allow_cold_fallback = false,
                }, &st);
                const t1 = std.Io.Clock.awake.now(io);
                defer sol.deinit();
                if (sol.status != .optimal or !(try sol.verify(m, 1e-5))) return error.UncertifiedDense;
                t_dense[r] = ms(t0, t1);
                st_d = st;
                obj_d = sol.objective;
            }
        }
        if (@as(u64, @bitCast(obj_h)) != @as(u64, @bitCast(obj_d))) {
            if (@abs(obj_h - obj_d) > 1e-7) return error.ObjectiveMismatch;
        }
    }

    std.sort.pdq(f64, &t_hyper, {}, std.sort.asc(f64));
    std.sort.pdq(f64, &t_dense, {}, std.sort.asc(f64));
    std.sort.pdq(f64, &t_ver, {}, std.sort.asc(f64));
    const ratio = t_dense[repeats / 2] / t_hyper[repeats / 2];

    try out.print("\n{s} (n={d}, rows={d}) -- dense / hyper = {d:.2}x (ext_verify p50={d:.3}ms)\n", .{
        name, m.variables.items.len, m.constraints.items.len, ratio, t_ver[repeats / 2],
    });
    try out.print("hyper_gp p50={d:.3}ms [{d:.3}..{d:.3}] obj={d:.6} p2={d} lu={d} lu_nnz={d} f_sp={d} f_dn={d} b_sp={d} b_dn={d}\n", .{
        t_hyper[repeats / 2], t_hyper[0], t_hyper[repeats - 1], obj_h, st_h.phase2_pivots, st_h.lu_factorizations, st_h.lu_nnz, st_h.ftran_sparse_calls, st_h.ftran_dense_fallbacks, st_h.btran_sparse_calls, st_h.btran_dense_fallbacks,
    });
    try out.print("dense_lu p50={d:.3}ms [{d:.3}..{d:.3}] obj={d:.6} p2={d} lu={d} lu_nnz={d}\n", .{
        t_dense[repeats / 2], t_dense[0], t_dense[repeats - 1], obj_d, st_d.phase2_pivots, st_d.lu_factorizations, st_d.lu_nnz,
    });
    try out.flush();
}

/// Multi-block MILP with FREE continuous linking variables where 1-row MIR is forced to
/// skip every block row (0 cuts), while 2-row aggregated MIR cancels the free slacks cleanly!
pub fn buildFreeCancelMilp(g: A, blocks: usize) !ex.Model {
    var m = ex.Model.init(g);
    var m_owned = true;
    errdefer if (m_owned) m.deinit();
    for (0..blocks) |b| {
        const c0 = -@as(f64, @floatFromInt((b * 7 + 3) % 11 + 4)) / 2.0;
        const c1 = -@as(f64, @floatFromInt((b * 5 + 2) % 9 + 2)) / 2.0;
        _ = try m.addInteger(0.0, 3.0, c0);
        _ = try m.addInteger(0.0, 3.0, c1);
        _ = try m.addVar(-ex.model.inf, ex.model.inf, 0.0); // FREE continuous variable!
    }
    for (0..blocks) |b| {
        const base = b * 3;
        // 2*x0 - 3*s <= 3 and 4*x1 + 6*s <= 4 => 2*row0 + 1*row1: 4*x0 + 4*x1 <= 10 => x0 + x1 <= 2
        _ = try m.addConstraint(&.{
            .{ .variable = base + 0, .coefficient = 2.0 },
            .{ .variable = base + 2, .coefficient = -3.0 },
        }, -ex.model.inf, 3.0);
        _ = try m.addConstraint(&.{
            .{ .variable = base + 1, .coefficient = 4.0 },
            .{ .variable = base + 2, .coefficient = 6.0 },
        }, -ex.model.inf, 4.0);
    }
    var terms: std.ArrayList(ex.model.Term) = .empty;
    defer terms.deinit(g);
    for (0..blocks) |b| {
        try terms.append(g, .{ .variable = b * 3 + 0, .coefficient = 1.0 });
        try terms.append(g, .{ .variable = b * 3 + 1, .coefficient = 1.0 });
    }
    _ = try m.addConstraint(terms.items, -ex.model.inf, @as(f64, @floatFromInt(blocks * 2)) + 1.0);
    m_owned = false;
    return m;
}

fn benchAggrMilp(io: std.Io, out: *W, m: *const ex.Model, name: []const u8) !void {
    var t_base: [repeats]f64 = undefined;
    var t_mir: [repeats]f64 = undefined;
    var t_aggr: [repeats]f64 = undefined;
    var t_both: [repeats]f64 = undefined;
    var n_base: usize = 0;
    var n_mir: usize = 0;
    var n_aggr: usize = 0;
    var n_both: usize = 0;
    var c_mir: usize = 0;
    var c_aggr: usize = 0;
    var c_both_m: usize = 0;
    var c_both_a: usize = 0;
    var obj_base: f64 = 0;
    var obj_mir: f64 = 0;
    var obj_aggr: f64 = 0;
    var obj_both: f64 = 0;

    for (0..repeats) |r| {
        for (0..4) |idx| {
            const method = (r + idx) % 4;
            if (method == 0) {
                const t0 = std.Io.Clock.awake.now(io);
                var sol = try ex.milp.solve(m, .{
                    .cuts = false,
                    .branching = .pseudocost,
                    .use_sparse_dual_reopt = true,
                });
                const t1 = std.Io.Clock.awake.now(io);
                defer sol.deinit();
                if (sol.status != .optimal or !ex.milp.feasible(m, sol.x, 0.0, true)) return error.UnverifiedBaseMilp;
                t_base[r] = ms(t0, t1);
                n_base = sol.nodes;
                obj_base = sol.objective;
            } else if (method == 1) {
                const t0 = std.Io.Clock.awake.now(io);
                var sol = try ex.milp.solve(m, .{
                    .cuts = false,
                    .branching = .pseudocost,
                    .exact_mir = true,
                    .exact_mir_max_rounds = 2,
                    .use_sparse_dual_reopt = true,
                });
                const t1 = std.Io.Clock.awake.now(io);
                defer sol.deinit();
                if (sol.status != .optimal or !ex.milp.feasible(m, sol.x, 0.0, true)) return error.UnverifiedMirMilp;
                t_mir[r] = ms(t0, t1);
                n_mir = sol.nodes;
                c_mir = sol.exact_mir_stats.admitted;
                obj_mir = sol.objective;
            } else if (method == 2) {
                const t0 = std.Io.Clock.awake.now(io);
                var sol = try ex.milp.solve(m, .{
                    .cuts = false,
                    .branching = .pseudocost,
                    .exact_aggr_cuts = true,
                    .exact_aggr_cuts_max_rounds = 2,
                    .use_sparse_dual_reopt = true,
                });
                const t1 = std.Io.Clock.awake.now(io);
                defer sol.deinit();
                if (sol.status != .optimal or !ex.milp.feasible(m, sol.x, 0.0, true)) return error.UnverifiedAggrMilp;
                t_aggr[r] = ms(t0, t1);
                n_aggr = sol.nodes;
                c_aggr = sol.exact_aggr_cuts_stats.admitted;
                obj_aggr = sol.objective;
            } else {
                const t0 = std.Io.Clock.awake.now(io);
                var sol = try ex.milp.solve(m, .{
                    .cuts = false,
                    .branching = .pseudocost,
                    .exact_mir = true,
                    .exact_mir_max_rounds = 2,
                    .exact_aggr_cuts = true,
                    .exact_aggr_cuts_max_rounds = 2,
                    .use_sparse_dual_reopt = true,
                });
                const t1 = std.Io.Clock.awake.now(io);
                defer sol.deinit();
                if (sol.status != .optimal or !ex.milp.feasible(m, sol.x, 0.0, true)) return error.UnverifiedBothMilp;
                t_both[r] = ms(t0, t1);
                n_both = sol.nodes;
                c_both_m = sol.exact_mir_stats.admitted;
                c_both_a = sol.exact_aggr_cuts_stats.admitted;
                obj_both = sol.objective;
            }
        }
        if (@abs(obj_base - obj_aggr) > 1e-6 or @abs(obj_base - obj_mir) > 1e-6 or @abs(obj_base - obj_both) > 1e-6) return error.MilpObjectiveMismatch;
    }

    std.sort.pdq(f64, &t_base, {}, std.sort.asc(f64));
    std.sort.pdq(f64, &t_mir, {}, std.sort.asc(f64));
    std.sort.pdq(f64, &t_aggr, {}, std.sort.asc(f64));
    std.sort.pdq(f64, &t_both, {}, std.sort.asc(f64));

    try out.print("\n{s} (n={d}, rows={d}) -- base / aggr2 = {d:.2}x | base / mir1+aggr2 = {d:.2}x\n", .{
        name, m.variables.items.len, m.constraints.items.len, t_base[repeats / 2] / t_aggr[repeats / 2], t_base[repeats / 2] / t_both[repeats / 2],
    });
    try out.print("base_dual    p50={d:.3}ms [{d:.3}..{d:.3}] obj={d:.4} nodes={d}\n", .{
        t_base[repeats / 2], t_base[0], t_base[repeats - 1], obj_base, n_base,
    });
    try out.print("exact_mir1   p50={d:.3}ms [{d:.3}..{d:.3}] obj={d:.4} nodes={d} cuts={d}\n", .{
        t_mir[repeats / 2], t_mir[0], t_mir[repeats - 1], obj_mir, n_mir, c_mir,
    });
    try out.print("exact_aggr2  p50={d:.3}ms [{d:.3}..{d:.3}] obj={d:.4} nodes={d} cuts={d}\n", .{
        t_aggr[repeats / 2], t_aggr[0], t_aggr[repeats - 1], obj_aggr, n_aggr, c_aggr,
    });
    try out.print("mir1+aggr2   p50={d:.3}ms [{d:.3}..{d:.3}] obj={d:.4} nodes={d} cuts={d}+{d}\n", .{
        t_both[repeats / 2], t_both[0], t_both[repeats - 1], obj_both, n_both, c_both_m, c_both_a,
    });
    try out.flush();
}

pub fn main(init: std.process.Init) !void {
    const g = init.gpa;
    var buf: [4096]u8 = undefined;
    var writer = std.Io.File.stdout().writer(init.io, &buf);
    const out = &writer.interface;

    try out.print("extremum {s}: CPU-only paired v0.2.5 benchmarks ({d} interleaved repeats; every solve certified)\n", .{
        ex.version, repeats,
    });
    try out.print("\n=== 1. Hyper-Sparse Gilbert-Peierls DFS FTRAN/BTRAN + Markowitz LU vs Dense FTRAN/BTRAN ===\n", .{});
    try out.flush();

    const sparse_sizes = [_]struct { n: usize, label: []const u8 }{
        .{ .n = 16, .label = "SmallLP16" },
        .{ .n = 64, .label = "SparseLP64" },
        .{ .n = 128, .label = "SparseLP128" },
        .{ .n = 256, .label = "SparseLP256" },
        .{ .n = 512, .label = "SparseLP512" },
        .{ .n = 1024, .label = "SparseLP1024" },
        .{ .n = 2048, .label = "SparseLP2048" },
    };
    for (sparse_sizes) |sp| {
        var m = try buildSparseLp(g, sp.n);
        defer m.deinit();
        try benchHyperVsDense(init.io, out, &m, sp.label);
    }

    const coupled_sizes = [_]struct { n: usize, label: []const u8 }{
        .{ .n = 256, .label = "CoupledLP256" },
        .{ .n = 512, .label = "CoupledLP512" },
    };
    for (coupled_sizes) |cp| {
        var m = try buildCoupledLp(g, cp.n);
        defer m.deinit();
        try benchHyperVsDense(init.io, out, &m, cp.label);
    }

    try out.print("\n=== 2. Opt-In Exact-Rational 2-Row Aggregated MIR Cuts (AggrCancelMILP6..12) ===\n", .{});
    try out.flush();

    const aggr_sizes = [_]struct { b: usize, label: []const u8 }{
        .{ .b = 6, .label = "AggrCancelMILP6" },
        .{ .b = 8, .label = "AggrCancelMILP8" },
        .{ .b = 10, .label = "AggrCancelMILP10" },
        .{ .b = 12, .label = "AggrCancelMILP12" },
    };
    for (aggr_sizes) |ag| {
        var m = try buildAggrCancelMilp(g, ag.b);
        defer m.deinit();
        try benchAggrMilp(init.io, out, &m, ag.label);
    }
    {
        var fm = try buildFreeCancelMilp(g, 8);
        defer fm.deinit();
        try benchAggrMilp(init.io, out, &fm, "FreeCancelMILP8");
    }

    try out.print("\n=== 3. Sparse MILP Node Re-Optimization (SparseMILP80..256) ===\n", .{});
    try out.flush();

    const sm_sizes = [_]struct { n: usize, n_int: usize, label: []const u8 }{
        .{ .n = 80, .n_int = 12, .label = "SparseMILP80" },
        .{ .n = 160, .n_int = 12, .label = "SparseMILP160" },
        .{ .n = 256, .n_int = 12, .label = "SparseMILP256" },
    };
    for (sm_sizes) |sm| {
        var m = try buildSparseMilp(g, sm.n, sm.n_int);
        defer m.deinit();
        var t_base: [repeats]f64 = undefined;
        var t_opt: [repeats]f64 = undefined;
        var nodes_b: usize = 0;
        var nodes_o: usize = 0;
        var warm_o: usize = 0;
        var lu_nnz_o: usize = 0;
        var f_sp_o: usize = 0;
        var b_sp_o: usize = 0;
        var obj_b: f64 = 0;
        var obj_o: f64 = 0;
        for (0..repeats) |r| {
            for (0..2) |idx| {
                const method = (r + idx) % 2;
                if (method == 0) {
                    const t0 = std.Io.Clock.awake.now(init.io);
                    var sol = try ex.milp.solve(&m, .{ .cuts = false, .branching = .pseudocost });
                    const t1 = std.Io.Clock.awake.now(init.io);
                    defer sol.deinit();
                    if (sol.status != .optimal or !ex.milp.feasible(&m, sol.x, 0.0, true)) return error.UnverifiedBase;
                    t_base[r] = ms(t0, t1);
                    nodes_b = sol.nodes;
                    obj_b = sol.objective;
                } else {
                    const t0 = std.Io.Clock.awake.now(init.io);
                    var sol = try ex.milp.solve(&m, .{
                        .cuts = false,
                        .branching = .pseudocost,
                        .use_barrier_crossover_root = true,
                        .use_sparse_dual_reopt = true,
                    });
                    const t1 = std.Io.Clock.awake.now(init.io);
                    defer sol.deinit();
                    if (sol.status != .optimal or !ex.milp.feasible(&m, sol.x, 0.0, true)) return error.UnverifiedOpt;
                    t_opt[r] = ms(t0, t1);
                    nodes_o = sol.nodes;
                    warm_o = sol.dual_reopt_stats.warm_starts;
                    lu_nnz_o = sol.dual_reopt_stats.lu_nnz;
                    f_sp_o = sol.dual_reopt_stats.ftran_sparse_calls;
                    b_sp_o = sol.dual_reopt_stats.btran_sparse_calls;
                    obj_o = sol.objective;
                }
            }
            if (@abs(obj_b - obj_o) > 1e-6) return error.ObjectiveMismatch;
        }
        std.sort.pdq(f64, &t_base, {}, std.sort.asc(f64));
        std.sort.pdq(f64, &t_opt, {}, std.sort.asc(f64));
        try out.print("\n{s} (n={d}, rows={d}) -- base / v025_opt = {d:.2}x\n", .{
            sm.label, m.variables.items.len, m.constraints.items.len, t_base[repeats / 2] / t_opt[repeats / 2],
        });
        try out.print("baseline_milp p50={d:.3}ms [{d:.3}..{d:.3}] obj={d:.4} nodes={d}\n", .{
            t_base[repeats / 2], t_base[0], t_base[repeats - 1], obj_b, nodes_b,
        });
        try out.print("v025_opt_milp p50={d:.3}ms [{d:.3}..{d:.3}] obj={d:.4} nodes={d} warm={d} lu_nnz={d} f_sp={d} b_sp={d}\n", .{
            t_opt[repeats / 2], t_opt[0], t_opt[repeats - 1], obj_o, nodes_o, warm_o, lu_nnz_o, f_sp_o, b_sp_o,
        });
        try out.flush();
    }
}
