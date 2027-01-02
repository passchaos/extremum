//! CPU-only paired v0.2.4 ReleaseFast measurements (5 interleaved repeats; every solve verified):
//! 1. Sparse Dual Simplex: Forrest-Tomlin + incremental DSE vs product-form Eta + DSE
//!    across SmallLP16, SparseLP64..1024, and CoupledLP256..512 (every solve verified by
//!    unchanged `certificate.zig` + Banach `certifyBasisInverse`).
//! 2. Certified Exact-Rational LP Presolve (`exact_presolve = true` vs `false`):
//!    SmallLP16 (overhead disclosure) and PresolveLP128..512 (singletons, doubletons,
//!    parallel rows, fixed/dual-fixed/implied-free variables, verified on ORIGINAL model).
//! 3. MILP Benchmarks: SparseMILP80..256 (opt-in barrier+crossover+warm-dual vs baseline)
//!    and PresolveMILP48..96 (`exact_structural_presolve = true` vs `false`, zero-tolerance verified).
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

/// Multi-band coupled sparse LP designed to generate heavier basis fill & more dual pivots
/// (stress-testing Forrest-Tomlin updates & incremental DSE vs product-form eta updates).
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

/// Structured LP with chained doubleton equalities, singletons, fixed vars, parallel rows,
/// dual-fixed columns, and implied-free substitutions around a coupled core.
pub fn buildPresolveLp(g: A, blocks: usize) !ex.Model {
    var m = ex.Model.init(g);
    var m_owned = true;
    errdefer if (m_owned) m.deinit();

    // 6 variables per block:
    // +0: core var x0 in [0, 8], cost negative
    // +1: doubleton var x1 = 2*x0 + 1
    // +2: core var x2 in [0, 6], cost negative
    // +3: fixed var x3 = 1
    // +4: dual-fixed var x4 in [0, 5], positive cost in <= rows
    // +5: implied-free var x5 = x0 + x2 + 2 in [-10, 100]
    for (0..blocks) |b| {
        const c0: f64 = -@as(f64, @floatFromInt((b * 7 + 3) % 13 + 1)) / 4.0;
        const c2: f64 = -@as(f64, @floatFromInt((b * 11 + 5) % 17 + 1)) / 4.0;
        _ = try m.addVar(0.0, 8.0, c0);
        _ = try m.addVar(0.0, 20.0, -0.5);
        _ = try m.addVar(0.0, 6.0, c2);
        _ = try m.addVar(1.0, 1.0, 0.25);
        _ = try m.addVar(0.0, 5.0, 2.0);
        _ = try m.addVar(-10.0, 100.0, 0.125);
    }

    for (0..blocks) |b| {
        const base = b * 6;
        const next_base = ((b + 1) % blocks) * 6;
        // Singleton bound row: 2*x0 <= 6 => x0 <= 3
        _ = try m.addConstraint(&.{.{ .variable = base + 0, .coefficient = 2.0 }}, -ex.model.inf, 6.0);
        // Doubleton equality: x1 - 2*x0 = 1
        _ = try m.addConstraint(&.{
            .{ .variable = base + 0, .coefficient = -2.0 },
            .{ .variable = base + 1, .coefficient = 1.0 },
        }, 1.0, 1.0);
        // Coupled capacity row across adjacent blocks with fixed & dual-fixed terms
        _ = try m.addConstraint(&.{
            .{ .variable = base + 0, .coefficient = 1.0 },
            .{ .variable = base + 2, .coefficient = 2.0 },
            .{ .variable = next_base + 0, .coefficient = 0.5 },
            .{ .variable = base + 3, .coefficient = 1.0 },
            .{ .variable = base + 4, .coefficient = 1.0 },
        }, -ex.model.inf, 8.5);
        // Parallel duplicate row (2x scaled, looser)
        _ = try m.addConstraint(&.{
            .{ .variable = base + 0, .coefficient = 2.0 },
            .{ .variable = base + 2, .coefficient = 4.0 },
            .{ .variable = next_base + 0, .coefficient = 1.0 },
            .{ .variable = base + 3, .coefficient = 2.0 },
            .{ .variable = base + 4, .coefficient = 2.0 },
        }, -ex.model.inf, 20.0);
        // Implied-free equality: x5 - x0 - x2 = 2
        _ = try m.addConstraint(&.{
            .{ .variable = base + 0, .coefficient = -1.0 },
            .{ .variable = base + 2, .coefficient = -1.0 },
            .{ .variable = base + 5, .coefficient = 1.0 },
        }, 2.0, 2.0);
    }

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

pub fn buildPresolveMilp(g: A, blocks: usize, n_int_blocks: usize) !ex.Model {
    var m = ex.Model.init(g);
    var m_owned = true;
    errdefer if (m_owned) m.deinit();
    // 5 vars per block:
    // +0: binary (first n_int_blocks) or continuous core var in [0, 2]
    // +1: continuous core var in [0, 4] (tightened via singleton to <= 1.5)
    // +2: doubleton equality var x2 = 2*x1 + 1
    // +3: fixed var x3 = 1
    // +4: dual-fixed var x4 in [0, 3], positive cost in <= rows
    for (0..blocks) |b| {
        const c0: f64 = -@as(f64, @floatFromInt((b * 7 + 5) % 17 + 2)) / 2.0;
        const c1: f64 = -@as(f64, @floatFromInt((b * 5 + 3) % 13 + 1)) / 2.0;
        if (b < n_int_blocks) {
            _ = try m.addBinary(c0);
        } else {
            _ = try m.addVar(0.0, 2.0, c0);
        }
        _ = try m.addVar(0.0, 4.0, c1);
        _ = try m.addVar(0.0, 12.0, -0.25);
        _ = try m.addVar(1.0, 1.0, 0.25);
        _ = try m.addVar(0.0, 3.0, 2.0);
    }
    for (0..blocks) |b| {
        const base = b * 5;
        const next_base = ((b + 1) % blocks) * 5;
        // Singleton tightening: 2*x1 <= 3 => x1 <= 1.5
        _ = try m.addConstraint(&.{.{ .variable = base + 1, .coefficient = 2.0 }}, -ex.model.inf, 3.0);
        // Doubleton eq: x2 - 2*x1 = 1
        _ = try m.addConstraint(&.{
            .{ .variable = base + 1, .coefficient = -2.0 },
            .{ .variable = base + 2, .coefficient = 1.0 },
        }, 1.0, 1.0);
        // Coupled capacity row with fixed & dual-fixed terms
        _ = try m.addConstraint(&.{
            .{ .variable = base + 0, .coefficient = 2.0 },
            .{ .variable = base + 1, .coefficient = 1.0 },
            .{ .variable = next_base + 0, .coefficient = 2.0 },
            .{ .variable = next_base + 1, .coefficient = 1.0 },
            .{ .variable = base + 3, .coefficient = 1.0 },
            .{ .variable = base + 4, .coefficient = 1.0 },
        }, -ex.model.inf, 4.5);
        // Parallel duplicate row (2x scaled, looser)
        _ = try m.addConstraint(&.{
            .{ .variable = base + 0, .coefficient = 4.0 },
            .{ .variable = base + 1, .coefficient = 2.0 },
            .{ .variable = next_base + 0, .coefficient = 4.0 },
            .{ .variable = next_base + 1, .coefficient = 2.0 },
            .{ .variable = base + 3, .coefficient = 2.0 },
            .{ .variable = base + 4, .coefficient = 2.0 },
        }, -ex.model.inf, 12.0);
    }
    // Global integer coupling row over binary block to induce genuine B&B branching
    if (n_int_blocks >= 6) {
        var terms: std.ArrayList(ex.model.Term) = .empty;
        defer terms.deinit(g);
        for (0..n_int_blocks) |b| {
            try terms.append(g, .{ .variable = b * 5, .coefficient = @floatFromInt((b % 3) + 2) });
        }
        _ = try m.addConstraint(terms.items, -ex.model.inf, @as(f64, @floatFromInt(n_int_blocks)) * 1.45);
    }
    m_owned = false;
    return m;
}

fn benchFtVsEta(io: std.Io, out: *W, m: *const ex.Model, name: []const u8) !void {
    var t_ft: [repeats]f64 = undefined;
    var t_eta: [repeats]f64 = undefined;
    var st_ft = ex.dual_simplex.Stats{};
    var st_eta = ex.dual_simplex.Stats{};
    var obj_ft: f64 = 0;
    var obj_eta: f64 = 0;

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
                    .allow_cold_fallback = false,
                }, &st);
                const t1 = std.Io.Clock.awake.now(io);
                defer sol.deinit();
                if (sol.status != .optimal or !(try sol.verify(m, 1e-5))) return error.UncertifiedFt;
                t_ft[r] = ms(t0, t1);
                st_ft = st;
                obj_ft = sol.objective;
            } else {
                var st = ex.dual_simplex.Stats{};
                const t0 = std.Io.Clock.awake.now(io);
                var sol = try ex.dual_simplex.solveLp(m.allocator, m, .{
                    .tolerance = 1e-7,
                    .dual_tolerance = 1e-7,
                    .use_forrest_tomlin = false,
                    .allow_cold_fallback = false,
                }, &st);
                const t1 = std.Io.Clock.awake.now(io);
                defer sol.deinit();
                if (sol.status != .optimal or !(try sol.verify(m, 1e-5))) return error.UncertifiedEta;
                t_eta[r] = ms(t0, t1);
                st_eta = st;
                obj_eta = sol.objective;
            }
        }
        if (@abs(obj_ft - obj_eta) > 1e-5) return error.ObjectiveMismatch;
    }

    std.sort.pdq(f64, &t_ft, {}, std.sort.asc(f64));
    std.sort.pdq(f64, &t_eta, {}, std.sort.asc(f64));
    const ratio = t_eta[repeats / 2] / t_ft[repeats / 2];

    try out.print("\n{s} (n={d}, rows={d}) -- eta / ft = {d:.2}x\n", .{
        name, m.variables.items.len, m.constraints.items.len, ratio,
    });
    try out.print("ft_dse   p50={d:.3}ms [{d:.3}..{d:.3}] obj={d:.6} p2={d} bfrt={d} lu={d} ft_upd={d} ft_ref={d} dse={d} dse_ref={d}\n", .{
        t_ft[repeats / 2], t_ft[0], t_ft[repeats - 1], obj_ft, st_ft.phase2_pivots, st_ft.bfrt_flips, st_ft.lu_factorizations, st_ft.ft_updates, st_ft.ft_refactors, st_ft.dse_updates, st_ft.dse_refreshes,
    });
    try out.print("eta_dse  p50={d:.3}ms [{d:.3}..{d:.3}] obj={d:.6} p2={d} bfrt={d} lu={d} dse={d}\n", .{
        t_eta[repeats / 2], t_eta[0], t_eta[repeats - 1], obj_eta, st_eta.phase2_pivots, st_eta.bfrt_flips, st_eta.lu_factorizations, st_eta.dse_updates,
    });
    try out.flush();
}

fn benchPresolveLp(io: std.Io, out: *W, m: *const ex.Model, name: []const u8) !void {
    var t_pre: [repeats]f64 = undefined;
    var t_raw: [repeats]f64 = undefined;
    var st_pre = ex.dual_simplex.Stats{};
    var st_raw = ex.dual_simplex.Stats{};
    var obj_pre: f64 = 0;
    var obj_raw: f64 = 0;

    for (0..repeats) |r| {
        for (0..2) |idx| {
            const method = (r + idx) % 2;
            if (method == 0) {
                var st = ex.dual_simplex.Stats{};
                const t0 = std.Io.Clock.awake.now(io);
                var sol = try ex.dual_simplex.solveLp(m.allocator, m, .{
                    .tolerance = 1e-7,
                    .dual_tolerance = 1e-7,
                    .exact_presolve = true,
                    .allow_cold_fallback = false,
                }, &st);
                const t1 = std.Io.Clock.awake.now(io);
                defer sol.deinit();
                if (sol.status != .optimal or !(try sol.verify(m, 1e-5))) return error.UncertifiedPresolve;
                t_pre[r] = ms(t0, t1);
                st_pre = st;
                obj_pre = sol.objective;
            } else {
                var st = ex.dual_simplex.Stats{};
                const t0 = std.Io.Clock.awake.now(io);
                var sol = try ex.dual_simplex.solveLp(m.allocator, m, .{
                    .tolerance = 1e-7,
                    .dual_tolerance = 1e-7,
                    .exact_presolve = false,
                    .allow_cold_fallback = false,
                }, &st);
                const t1 = std.Io.Clock.awake.now(io);
                defer sol.deinit();
                if (sol.status != .optimal or !(try sol.verify(m, 1e-5))) return error.UncertifiedRaw;
                t_raw[r] = ms(t0, t1);
                st_raw = st;
                obj_raw = sol.objective;
            }
        }
        if (@abs(obj_pre - obj_raw) > 1e-5) return error.ObjectiveMismatch;
    }

    std.sort.pdq(f64, &t_pre, {}, std.sort.asc(f64));
    std.sort.pdq(f64, &t_raw, {}, std.sort.asc(f64));
    const ratio = t_raw[repeats / 2] / t_pre[repeats / 2];

    try out.print("\n{s} (n={d}, rows={d}) -- unpresolved / exact_presolve = {d:.2}x\n", .{
        name, m.variables.items.len, m.constraints.items.len, ratio,
    });
    try out.print("exact_presolve p50={d:.3}ms [{d:.3}..{d:.3}] obj={d:.6} elim_v={d} elim_r={d} p2={d} fb={d}\n", .{
        t_pre[repeats / 2], t_pre[0], t_pre[repeats - 1], obj_pre, st_pre.presolve_eliminated_vars, st_pre.presolve_eliminated_rows, st_pre.phase2_pivots, st_pre.presolve_fallbacks,
    });
    try out.print("unpresolved    p50={d:.3}ms [{d:.3}..{d:.3}] obj={d:.6} p2={d} lu={d}\n", .{
        t_raw[repeats / 2], t_raw[0], t_raw[repeats - 1], obj_raw, st_raw.phase2_pivots, st_raw.lu_factorizations,
    });
    try out.flush();
}

fn benchMilp(io: std.Io, out: *W, m: *const ex.Model, name: []const u8, use_struct_pre: bool) !void {
    var t_base: [repeats]f64 = undefined;
    var t_opt: [repeats]f64 = undefined;
    var obj_b: f64 = 0;
    var obj_o: f64 = 0;
    var nodes_b: usize = 0;
    var nodes_o: usize = 0;
    var elim_v: usize = 0;
    var elim_r: usize = 0;
    var warm_cnt: usize = 0;
    var p2_cnt: usize = 0;

    for (0..repeats) |r| {
        for (0..2) |idx| {
            const method = (r + idx) % 2;
            if (method == 0) {
                const t0 = std.Io.Clock.awake.now(io);
                var sol = try m.solveMilp(.{ .cuts = false, .branching = .pseudocost });
                const t1 = std.Io.Clock.awake.now(io);
                defer sol.deinit();
                if (sol.status != .optimal or !ex.milp.feasible(m, sol.x, 0.0, true)) return error.UncertifiedBaseMilp;
                t_base[r] = ms(t0, t1);
                obj_b = sol.objective;
                nodes_b = sol.nodes;
            } else {
                const t0 = std.Io.Clock.awake.now(io);
                var sol = try m.solveMilp(.{
                    .cuts = false,
                    .branching = .pseudocost,
                    .use_barrier_crossover_root = true,
                    .use_sparse_dual_reopt = true,
                    .exact_structural_presolve = use_struct_pre,
                });
                const t1 = std.Io.Clock.awake.now(io);
                defer sol.deinit();
                if (sol.status != .optimal or !ex.milp.feasible(m, sol.x, 0.0, true)) return error.UncertifiedOptMilp;
                t_opt[r] = ms(t0, t1);
                obj_o = sol.objective;
                nodes_o = sol.nodes;
                elim_v = sol.exact_structural_presolve_stats.eliminated_vars;
                elim_r = sol.exact_structural_presolve_stats.eliminated_rows;
                warm_cnt = sol.dual_reopt_stats.warm_starts;
                p2_cnt = sol.dual_reopt_stats.phase2_pivots;
            }
        }
        if (@abs(obj_b - obj_o) > 1e-5) return error.MilpObjectiveMismatch;
    }

    std.sort.pdq(f64, &t_base, {}, std.sort.asc(f64));
    std.sort.pdq(f64, &t_opt, {}, std.sort.asc(f64));
    const ratio = t_base[repeats / 2] / t_opt[repeats / 2];

    try out.print("\n{s} (n={d}, rows={d}) -- baseline_milp / v024_milp = {d:.2}x\n", .{
        name, m.variables.items.len, m.constraints.items.len, ratio,
    });
    try out.print("baseline_milp p50={d:.3}ms [{d:.3}..{d:.3}] obj={d:.4} nodes={d}\n", .{
        t_base[repeats / 2], t_base[0], t_base[repeats - 1], obj_b, nodes_b,
    });
    try out.print("v024_milp     p50={d:.3}ms [{d:.3}..{d:.3}] obj={d:.4} nodes={d} elim_v={d} elim_r={d} warm={d} p2={d}\n", .{
        t_opt[repeats / 2], t_opt[0], t_opt[repeats - 1], obj_o, nodes_o, elim_v, elim_r, warm_cnt, p2_cnt,
    });
    try out.flush();
}

pub fn main(init: std.process.Init) !void {
    const g = init.gpa;
    var buf: [4096]u8 = undefined;
    var writer = std.Io.File.stdout().writer(init.io, &buf);
    const out = &writer.interface;

    try out.print("extremum {s}: CPU-only paired v0.2.4 benchmarks (5 interleaved repeats; every solve certified)\n", .{ex.version});

    try out.print("\n=== 1. Sparse Dual Simplex: Forrest-Tomlin+DSE vs Product-Form Eta+DSE ===\n", .{});
    inline for (.{
        .{ "SmallLP16", 16 },
        .{ "SparseLP64", 64 },
        .{ "SparseLP128", 128 },
        .{ "SparseLP256", 256 },
        .{ "SparseLP512", 512 },
        .{ "SparseLP1024", 1024 },
    }) |spec| {
        var m = try buildSparseLp(g, spec[1]);
        defer m.deinit();
        try benchFtVsEta(init.io, out, &m, spec[0]);
    }
    inline for (.{
        .{ "CoupledLP256", 256 },
        .{ "CoupledLP512", 512 },
    }) |spec| {
        var m = try buildCoupledLp(g, spec[1]);
        defer m.deinit();
        try benchFtVsEta(init.io, out, &m, spec[0]);
    }

    try out.print("\n=== 2. Certified Exact-Rational LP Presolve (exact_presolve=true vs false) ===\n", .{});
    {
        var m = try buildSparseLp(g, 16);
        defer m.deinit();
        try benchPresolveLp(init.io, out, &m, "SmallLP16 (irreducible)");
    }
    inline for (.{
        .{ "PresolveLP120", 20 },
        .{ "PresolveLP240", 40 },
        .{ "PresolveLP480", 80 },
        .{ "PresolveLP960", 160 },
    }) |spec| {
        var m = try buildPresolveLp(g, spec[1]);
        defer m.deinit();
        try benchPresolveLp(init.io, out, &m, spec[0]);
    }

    try out.print("\n=== 3. MILP Benchmarks (SparseMILP80..256 & PresolveMILP100..200) ===\n", .{});
    inline for (.{
        .{ "SparseMILP80", 80, 12, false },
        .{ "SparseMILP160", 160, 12, false },
        .{ "SparseMILP256", 256, 12, false },
    }) |spec| {
        var m = try buildSparseMilp(g, spec[1], spec[2]);
        defer m.deinit();
        try benchMilp(init.io, out, &m, spec[0], spec[3]);
    }
    inline for (.{
        .{ "PresolveMILP100", 20, 10, true },
        .{ "PresolveMILP200", 40, 10, true },
    }) |spec| {
        var m = try buildPresolveMilp(g, spec[1], spec[2]);
        defer m.deinit();
        try benchMilp(init.io, out, &m, spec[0], spec[3]);
    }
}
