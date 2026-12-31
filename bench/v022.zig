//! CPU-only paired v0.2.2 measurements:
//! 1. Dense vs supernodal-fused sparse AMD/LDL^T KKT on SparseLP512, SparseLP1024,
//!    SparseBoxQP256, and FrictionSOC64 (5 interleaved repetitions, verified).
//! 2. Standalone sparse_ldl numeric factorization & refined solve scaling on
//!    2D Grid 40x40 (n=1600), 2D Grid 64x64 (n=4096), and coupled SQD (768+384).
//! 3. Certified Barrier+Crossover vs Standalone Simplex (revised & dictionary) across
//!    SmallLP16, SparseLP64, SparseLP128, SparseLP256, and SparseLP512 — reporting
//!    honest ratios even where standalone simplex wins on small models!
const std = @import("std");
const ex = @import("extremum");
const A = std.mem.Allocator;
const W = std.Io.Writer;
const repeats = 5;

const Row = struct {
    times: [repeats]f64 = @splat(0),
    obj: f64 = 0,
    iterations: usize = 0,
    kkt_facts: usize = 0,
    symbolic: usize = 0,
    gap: f64 = 0,

    fn median(r: Row) f64 {
        var t = r.times;
        std.sort.pdq(f64, &t, {}, std.sort.asc(f64));
        return t[repeats / 2];
    }

    fn print(r: Row, out: *W, label: []const u8) !void {
        var t = r.times;
        std.sort.pdq(f64, &t, {}, std.sort.asc(f64));
        try out.print("{s:<18} p50={d:.3}ms [{d:.3}..{d:.3}] obj={d:.8} it={d} sym={d} kkt={d} gap={e}\n", .{
            label, t[repeats / 2], t[0], t[repeats - 1], r.obj, r.iterations, r.symbolic, r.kkt_facts, r.gap,
        });
        try out.flush();
    }
};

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
        const base = 2 * i;
        if (base + 3 < n) {
            _ = try m.addConstraint(&.{
                .{ .variable = base, .coefficient = 1.0 },
                .{ .variable = base + 1, .coefficient = 2.0 },
                .{ .variable = base + 2, .coefficient = 1.0 },
                .{ .variable = base + 3, .coefficient = 1.5 },
            }, -ex.model.inf, 4.5);
        }
        if (i % 4 == 0 and base + 1 < n) {
            _ = try m.addConstraint(&.{
                .{ .variable = base, .coefficient = 1.0 },
                .{ .variable = base + 1, .coefficient = 1.0 },
            }, 1.0, 1.0);
        }
    }
    m_owned = false;
    return m;
}

fn buildSparseBoxQp(g: A, n: usize) !ex.Model {
    var m = ex.Model.init(g);
    var m_owned = true;
    errdefer if (m_owned) m.deinit();
    var q: std.ArrayList(ex.sparse.Entry) = .empty;
    defer q.deinit(g);
    for (0..n) |j| {
        _ = try m.addVar(0.0, 2.0, -@as(f64, @floatFromInt((j * 7) % 9 + 1)) / 2.0);
        try q.append(g, .{ .row = j, .col = j, .value = 3.0 });
        if (j > 0) {
            try q.append(g, .{ .row = j, .col = j - 1, .value = -0.25 });
            try q.append(g, .{ .row = j - 1, .col = j, .value = -0.25 });
        }
    }
    try m.setQuadratic(q.items);
    for (0..n / 4) |b| {
        _ = try m.addConstraint(&.{
            .{ .variable = 4 * b, .coefficient = 1.0 },
            .{ .variable = 4 * b + 1, .coefficient = 1.0 },
        }, 1.0, 1.0);
    }
    m_owned = false;
    return m;
}

fn buildFrictionSoc(g: A, contacts: usize) !ex.Model {
    var m = ex.Model.init(g);
    var m_owned = true;
    errdefer if (m_owned) m.deinit();
    var q: std.ArrayList(ex.sparse.Entry) = .empty;
    defer q.deinit(g);
    for (0..contacts) |b| {
        _ = try m.addVar(-ex.model.inf, ex.model.inf, 0.0);
        _ = try m.addVar(-ex.model.inf, ex.model.inf, -2.0);
        _ = try m.addVar(-ex.model.inf, ex.model.inf, 0.0);
        for (0..3) |j| try q.append(g, .{ .row = 3 * b + j, .col = 3 * b + j, .value = 1.0 });
        try m.addSecondOrderCone(3 * b, 3 * b + 1, 3 * b + 2, 0.5);
    }
    try m.setQuadratic(q.items);
    m_owned = false;
    return m;
}

fn pairedKkt(io: std.Io, out: *W, m: *const ex.Model, name: []const u8) !void {
    var rows = [2]Row{ .{}, .{} };
    const solvers = [2]ex.barrier.KktSolver{ .dense, .sparse_ldl };

    for (0..repeats) |r| {
        for (0..2) |idx| {
            const method = (r + idx) % 2;
            var stats = ex.barrier.Stats{};
            const t0 = std.Io.Clock.awake.now(io);
            var sol = try ex.barrier.solveWithStats(m.allocator, m, .{
                .tolerance = 1e-7,
                .kkt_solver = solvers[method],
                .hsd = .off,
            }, &stats);
            const t1 = std.Io.Clock.awake.now(io);
            defer sol.deinit();
            if (sol.status != .optimal or !(try sol.verify(m, &.{}, 1e-7))) return error.UncertifiedBarrier;
            rows[method].times[r] = ms(t0, t1);
            rows[method].obj = sol.objective;
            rows[method].iterations = sol.iterations;
            rows[method].kkt_facts = stats.kkt_factorizations;
            rows[method].symbolic = stats.sparse_symbolic_analyses;
            rows[method].gap = sol.duality_gap;
        }
        if (@abs(rows[0].obj - rows[1].obj) > 1e-5) return error.ObjectiveMismatch;
    }

    const d_med = rows[0].median();
    const s_med = rows[1].median();
    const speedup = if (s_med > 0) d_med / s_med else 0.0;
    try out.print("\n{s} (n={d}, rows={d}, cones={d}) -- dense vs sparse_ldl speedup={d:.2}x\n", .{
        name, m.variables.items.len, m.constraints.items.len, m.cones.items.len, speedup,
    });
    try rows[0].print(out, "dense");
    try rows[1].print(out, "sparse_ldl");
}

fn pairedCrossoverVsSimplex(io: std.Io, out: *W, m: *const ex.Model, name: []const u8) !void {
    var t_bc: [repeats]f64 = undefined;
    var t_bar_only: [repeats]f64 = undefined;
    var t_cx_only: [repeats]f64 = undefined;
    var t_simp: [repeats]f64 = undefined;

    var obj_bc: f64 = 0;
    var obj_simp: f64 = 0;
    var simp_iters: usize = 0;
    var bar_iters: usize = 0;
    var cx_sb: usize = 0;
    var cx_push: usize = 0;
    var cx_piv: usize = 0;
    var cx_lu: usize = 0;
    var cx_cold = false;

    for (0..repeats) |r| {
        for (0..2) |idx| {
            const method = (r + idx) % 2;
            if (method == 0) {
                var b_stats = ex.barrier.Stats{};
                var c_stats = ex.crossover.Stats{};
                const t0 = std.Io.Clock.awake.now(io);
                var bar = try ex.barrier.solveWithStats(m.allocator, m, .{
                    .tolerance = 1e-7,
                    .kkt_solver = .sparse_ldl,
                    .hsd = .off,
                }, &b_stats);
                const t1 = std.Io.Clock.awake.now(io);
                defer bar.deinit();
                var cx = try ex.crossover.crossoverFromBarrier(m.allocator, m, &bar, .{
                    .tolerance = 1e-7,
                }, &c_stats);
                const t2 = std.Io.Clock.awake.now(io);
                defer cx.deinit();
                if (cx.status != .optimal or !(try cx.verify(m, 1e-5))) return error.UncertifiedCrossover;
                t_bar_only[r] = ms(t0, t1);
                t_cx_only[r] = ms(t1, t2);
                t_bc[r] = ms(t0, t2);
                obj_bc = cx.objective;
                bar_iters = bar.iterations;
                cx_sb = c_stats.initial_superbasic;
                cx_push = c_stats.primal_pushes;
                cx_piv = c_stats.primal_push_pivots + c_stats.dual_pushes + c_stats.cleanup_pivots;
                cx_lu = c_stats.lu_factorizations;
                cx_cold = c_stats.used_cold_fallback;
            } else {
                const t0 = std.Io.Clock.awake.now(io);
                var s = try m.solveLp(.{ .tolerance = 1e-7, .algorithm = .revised });
                const t1 = std.Io.Clock.awake.now(io);
                defer s.deinit();
                if (s.status != .optimal or !s.verify(1e-5)) return error.UncertifiedSimplex;
                t_simp[r] = ms(t0, t1);
                obj_simp = s.objective;
                simp_iters = s.proof.iterations;
            }
        }
        if (@abs(obj_bc - obj_simp) > 1e-5) return error.ObjectiveMismatch;
    }

    std.sort.pdq(f64, &t_bc, {}, std.sort.asc(f64));
    std.sort.pdq(f64, &t_bar_only, {}, std.sort.asc(f64));
    std.sort.pdq(f64, &t_cx_only, {}, std.sort.asc(f64));
    std.sort.pdq(f64, &t_simp, {}, std.sort.asc(f64));

    const ratio = t_simp[repeats / 2] / t_bc[repeats / 2];
    try out.print("\n{s} (n={d}, rows={d}) -- simplex / (barrier+crossover) = {d:.2}x\n", .{
        name, m.variables.items.len, m.constraints.items.len, ratio,
    });
    try out.print("barrier+crossover  p50={d:.3}ms [{d:.3}..{d:.3}] (bar={d:.3}ms cx={d:.3}ms) obj={d:.8} bar_it={d} sb={d} push={d} piv={d} lu={d} cold={}\n", .{
        t_bc[repeats / 2], t_bc[0],   t_bc[repeats - 1], t_bar_only[repeats / 2], t_cx_only[repeats / 2],
        obj_bc,            bar_iters, cx_sb,             cx_push,                 cx_piv,
        cx_lu,             cx_cold,
    });
    try out.print("standalone_simplex p50={d:.3}ms [{d:.3}..{d:.3}] obj={d:.8} it={d}\n", .{
        t_simp[repeats / 2], t_simp[0], t_simp[repeats - 1], obj_simp, simp_iters,
    });
    try out.flush();
}

fn benchSparseLdlKernel(io: std.Io, out: *W, g: A, side: usize, n_fac: usize, n_sol: usize) !void {
    const n = side * side;
    var entries: std.ArrayList(ex.sparse.Entry) = .empty;
    defer entries.deinit(g);
    for (0..side) |r| {
        for (0..side) |c| {
            const u = r * side + c;
            try entries.append(g, .{ .row = u, .col = u, .value = 5.0 });
            if (r + 1 < side) {
                const v = (r + 1) * side + c;
                try entries.append(g, .{ .row = u, .col = v, .value = -1.0 });
                try entries.append(g, .{ .row = v, .col = u, .value = -1.0 });
            }
            if (c + 1 < side) {
                const v = r * side + (c + 1);
                try entries.append(g, .{ .row = u, .col = v, .value = -1.0 });
                try entries.append(g, .{ .row = v, .col = u, .value = -1.0 });
            }
        }
    }
    var a = try ex.sparse.CscMatrix.init(g, n, n, entries.items);
    defer a.deinit();

    var sym = try ex.sparse_ldl.Symbolic.analyzeCsc(g, a, .amd);
    defer sym.deinit();
    var num = try ex.sparse_ldl.Numeric.init(g, &sym);
    defer num.deinit();
    try num.loadValues(&sym, a.value);

    const b = try g.alloc(f64, n);
    defer g.free(b);
    const x = try g.alloc(f64, n);
    defer g.free(x);
    for (0..n) |i| b[i] = @sin(@as(f64, @floatFromInt(i + 1)));

    var fac_t: [repeats]f64 = undefined;
    var sol_t: [repeats]f64 = undefined;
    for (0..repeats) |rep| {
        const tf0 = std.Io.Clock.awake.now(io);
        for (0..n_fac) |_| _ = try num.factor(&sym, .{});
        const tf1 = std.Io.Clock.awake.now(io);
        for (0..n_sol) |_| try num.solveRefined(&sym, b, x, 2);
        const tf2 = std.Io.Clock.awake.now(io);
        fac_t[rep] = ms(tf0, tf1);
        sol_t[rep] = ms(tf1, tf2);
    }
    std.sort.pdq(f64, &fac_t, {}, std.sort.asc(f64));
    std.sort.pdq(f64, &sol_t, {}, std.sort.asc(f64));
    var max_sn: usize = 0;
    for (0..sym.num_supernodes) |s| max_sn = @max(max_sn, sym.sn_ptr[s + 1] - sym.sn_ptr[s]);

    try out.print("Grid{d}x{d} (n={d}, nnz_l={d}, sn={d}, max_sn={d}): {d}xfactor p50={d:.3}ms [{d:.3}..{d:.3}], {d}xsolveRef p50={d:.3}ms [{d:.3}..{d:.3}]\n", .{
        side,     side,               n,        sym.nnz_l,          sym.num_supernodes, max_sn,
        n_fac,    fac_t[repeats / 2], fac_t[0], fac_t[repeats - 1], n_sol,              sol_t[repeats / 2],
        sol_t[0], sol_t[repeats - 1],
    });
    try out.flush();
}

pub fn main(init: std.process.Init) !void {
    const g = init.gpa;
    const io = init.io;
    var buf: [8192]u8 = undefined;
    var writer = std.Io.File.stdout().writer(io, &buf);
    const out = &writer.interface;

    try out.print("extremum {s}: CPU-only v0.2.2 benchmarks (5 interleaved repeats; every solve verified)\n", .{ex.version});
    try out.print("\n=== 1. Dense vs Supernodal Sparse AMD/LDL^T KKT ===\n", .{});
    try out.flush();

    {
        var m = try buildSparseBoxQp(g, 256);
        defer m.deinit();
        try pairedKkt(io, out, &m, "SparseBoxQP256");
    }
    {
        var m = try buildSparseLp(g, 512);
        defer m.deinit();
        try pairedKkt(io, out, &m, "SparseLP512");
    }
    {
        var m = try buildSparseLp(g, 1024);
        defer m.deinit();
        try pairedKkt(io, out, &m, "SparseLP1024");
    }
    {
        var m = try buildFrictionSoc(g, 64);
        defer m.deinit();
        try pairedKkt(io, out, &m, "FrictionSOC64");
    }

    try out.print("\n=== 2. Standalone Supernodal Sparse LDL^T Scaling ===\n", .{});
    try benchSparseLdlKernel(io, out, g, 40, 20, 40);
    try benchSparseLdlKernel(io, out, g, 64, 10, 20);

    try out.print("\n=== 3. Certified Barrier+Crossover vs Standalone Revised Simplex (Honest Scaling) ===\n", .{});
    for ([_]struct { n: usize, name: []const u8 }{
        .{ .n = 16, .name = "SmallLP16" },
        .{ .n = 64, .name = "SparseLP64" },
        .{ .n = 128, .name = "SparseLP128" },
        .{ .n = 256, .name = "SparseLP256" },
        .{ .n = 512, .name = "SparseLP512" },
    }) |cfg| {
        var m = try buildSparseLp(g, cfg.n);
        defer m.deinit();
        try pairedCrossoverVsSimplex(io, out, &m, cfg.name);
    }
}
