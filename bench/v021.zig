//! CPU-only paired v0.2.1 measurements: dense vs sparse AMD/LDL^T KKT on
//! SparseQP64, SparseQP256, SparseLP512, FrictionSOC12, and FrictionSOC64,
//! plus certified HSD infeasibility & unboundedness timings.
//! Five interleaved repetitions per pair; every solve independently verifies its certificate.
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
        try out.print("{s:<14} p50={d:.3}ms [{d:.3}..{d:.3}] obj={d:.8} it={d} sym={d} kkt={d} gap={e}\n", .{
            label, t[repeats / 2], t[0], t[repeats - 1], r.obj, r.iterations, r.symbolic, r.kkt_facts, r.gap,
        });
        try out.flush();
    }
};

fn ms(t0: std.Io.Timestamp, t1: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6;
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
            if (sol.status != .optimal or !(try sol.verify(m, &.{}, 1e-7))) {
                std.debug.print("v021 benchmark {s} ({s}) failed: status={s} p={e} d={e}\n", .{
                    name, @tagName(solvers[method]), @tagName(sol.status), sol.primal_residual, sol.dual_residual,
                });
                return error.UncertifiedBarrier;
            }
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

fn buildSparseQp(g: A, n: usize) !ex.Model {
    var m = ex.Model.init(g);
    var m_owned = true;
    errdefer if (m_owned) m.deinit();
    var q: std.ArrayList(ex.sparse.Entry) = .empty;
    defer q.deinit(g);
    for (0..n) |j| {
        _ = try m.addVar(-ex.model.inf, ex.model.inf, -@as(f64, @floatFromInt((j * 7) % 9)) / 4.0);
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

fn buildSparseLp(g: A, n: usize) !ex.Model {
    var m = ex.Model.init(g);
    var m_owned = true;
    errdefer if (m_owned) m.deinit();
    for (0..n) |j| {
        const c_j: f64 = -@as(f64, @floatFromInt((j * 11 + 3) % 19 + 1)) / 4.0;
        _ = try m.addVar(0.0, 2.0, c_j);
    }
    // Banded sparse constraints coupling local neighborhoods of 4 variables.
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

fn benchHsdPair(io: std.Io, out: *W, g: A) !void {
    // 1. Sparse Infeasible SOCP (n = 96, 32 Coulomb cones, 1 contradictory contact)
    var inf_m = ex.Model.init(g);
    defer inf_m.deinit();
    for (0..32) |b| {
        const fn_v = try inf_m.addVar(0.0, if (b == 15) 1.0 else 5.0, 1.0);
        const t1_v = try inf_m.addVar(if (b == 15) 2.0 else -5.0, 5.0, 0.0);
        const t2_v = try inf_m.addVar(-5.0, 5.0, 0.0);
        try inf_m.addSecondOrderCone(fn_v, t1_v, t2_v, 0.5);
    }
    var inf_t: [repeats]f64 = undefined;
    var inf_sep: f64 = 0.0;
    var inf_it: usize = 0;
    for (0..repeats) |r| {
        var stats = ex.barrier.Stats{};
        const t0 = std.Io.Clock.awake.now(io);
        var sol = try ex.barrier.solveWithStats(g, &inf_m, .{ .kkt_solver = .sparse_ldl, .hsd = .always }, &stats);
        const t1 = std.Io.Clock.awake.now(io);
        defer sol.deinit();
        if (sol.status != .infeasible or !(try sol.verify(&inf_m, &.{}, 1e-8))) return error.UncertifiedInfeasible;
        inf_t[r] = ms(t0, t1);
        inf_sep = sol.infeasibility_certificate.?.certified_separator;
        inf_it = sol.iterations;
    }
    std.sort.pdq(f64, &inf_t, {}, std.sort.asc(f64));
    try out.print("\nHSD InfeasibleFrictionSOC32 (n=96, cones=32, sparse_ldl)\n", .{});
    try out.print("sparse_hsd     p50={d:.3}ms [{d:.3}..{d:.3}] status=infeasible it={d} sep={e}\n", .{
        inf_t[repeats / 2], inf_t[0], inf_t[repeats - 1], inf_it, inf_sep,
    });

    // 2. Sparse Unbounded PSD QP (n = 64, nullspace ray)
    var unb_m = ex.Model.init(g);
    defer unb_m.deinit();
    var q: std.ArrayList(ex.sparse.Entry) = .empty;
    defer q.deinit(g);
    for (0..64) |j| {
        _ = try unb_m.addVar(0.0, ex.model.inf, if (j < 2) -1.0 else 0.5);
        if (j >= 2) try q.append(g, .{ .row = j, .col = j, .value = 2.0 });
    }
    try q.append(g, .{ .row = 0, .col = 0, .value = 1.0 });
    try q.append(g, .{ .row = 0, .col = 1, .value = -1.0 });
    try q.append(g, .{ .row = 1, .col = 0, .value = -1.0 });
    try q.append(g, .{ .row = 1, .col = 1, .value = 1.0 });
    try unb_m.setQuadratic(q.items);
    for (0..31) |b| {
        _ = try unb_m.addConstraint(&.{
            .{ .variable = 2 * b + 2, .coefficient = 1.0 },
            .{ .variable = 2 * b + 3, .coefficient = 1.0 },
        }, 1.0, 2.0);
    }

    var unb_t: [repeats]f64 = undefined;
    var unb_slope: f64 = 0.0;
    var unb_it: usize = 0;
    for (0..repeats) |r| {
        var stats = ex.barrier.Stats{};
        const t0 = std.Io.Clock.awake.now(io);
        var sol = try ex.barrier.solveWithStats(g, &unb_m, .{ .kkt_solver = .sparse_ldl, .hsd = .always }, &stats);
        const t1 = std.Io.Clock.awake.now(io);
        defer sol.deinit();
        if (sol.status != .unbounded or !(try sol.verify(&unb_m, &.{}, 1e-8))) return error.UncertifiedUnbounded;
        unb_t[r] = ms(t0, t1);
        unb_slope = sol.unboundedness_certificate.?.certified_slope;
        unb_it = sol.iterations;
    }
    std.sort.pdq(f64, &unb_t, {}, std.sort.asc(f64));
    try out.print("\nHSD UnboundedSparseQP64 (n=64, sparse_ldl)\n", .{});
    try out.print("sparse_hsd     p50={d:.3}ms [{d:.3}..{d:.3}] status=unbounded it={d} slope={e}\n", .{
        unb_t[repeats / 2], unb_t[0], unb_t[repeats - 1], unb_it, unb_slope,
    });
    try out.flush();
}

pub fn main(init: std.process.Init) !void {
    const g = init.gpa;
    const io = init.io;
    var buf: [8192]u8 = undefined;
    var writer = std.Io.File.stdout().writer(io, &buf);
    const out = &writer.interface;
    try out.print("extremum {s}: CPU-only v0.2.1 paired dense vs sparse_ldl benchmark; 5 interleaved repeats\n", .{ex.version});
    try out.flush();

    {
        var m = try buildSparseQp(g, 64);
        defer m.deinit();
        try pairedKkt(io, out, &m, "SparseQP64");
    }
    {
        var m = try buildSparseQp(g, 256);
        defer m.deinit();
        try pairedKkt(io, out, &m, "SparseQP256");
    }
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
        var m = try buildFrictionSoc(g, 12);
        defer m.deinit();
        try pairedKkt(io, out, &m, "FrictionSOC12");
    }
    {
        var m = try buildFrictionSoc(g, 64);
        defer m.deinit();
        try pairedKkt(io, out, &m, "FrictionSOC64");
    }
    try benchHsdPair(io, out, g);
}
