//! CPU-only paired v0.2.0 measurements. Five interleaved repetitions per pair.
//! Barrier includes its rigorous certification cost; legacy ADMM does not emit
//! the same certificate. Dense factorization workspace remains a limitation.
const std = @import("std");
const ex = @import("extremum");
const A = std.mem.Allocator;
const W = std.Io.Writer;
const repeats = 5;
const Row = struct {
    times: [repeats]f64 = @splat(0),
    obj: f64 = 0,
    iterations: usize = 0,
    nodes: usize = 0,
    certified: usize = 0,
    admitted: usize = 0,
    submips: usize = 0,
    gap: f64 = 0,

    fn print(r: Row, out: *W, label: []const u8) !void {
        var times = r.times;
        std.sort.pdq(f64, &times, {}, std.sort.asc(f64));
        try out.print("{s:<35} p50={d:.3}ms ({d:.3}..{d:.3}) obj={d:.8} it={d} nodes={d} cert={d} admit={d} submips={d} gap={e}\n", .{ label, times[repeats / 2], times[0], times[repeats - 1], r.obj, r.iterations, r.nodes, r.certified, r.admitted, r.submips, r.gap });
        try out.flush();
    }
};
fn ms(t0: std.Io.Timestamp, t1: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6;
}
fn continuousPair(io: std.Io, out: *W, m: *const ex.Model, lp: bool, name: []const u8) !void {
    var rows = [2]Row{ .{}, .{} };
    for (0..repeats) |r| {
        for (0..2) |method| {
            if (method == 0) {
                const t0 = std.Io.Clock.awake.now(io);
                if (lp) {
                    var sol = try m.solveLp(.{ .tolerance = 1e-9 });
                    const t1 = std.Io.Clock.awake.now(io);
                    defer sol.deinit();
                    if (sol.status != .optimal or !sol.verify(1e-7)) return error.InvalidLp;
                    rows[0].times[r] = ms(t0, t1);
                    rows[0].obj = sol.objective;
                } else {
                    var sol = try m.solveQp(.{ .tolerance = 1e-7 });
                    const t1 = std.Io.Clock.awake.now(io);
                    defer sol.deinit();
                    if (sol.status != .optimal) return error.LegacyQpLimit;
                    rows[0].times[r] = ms(t0, t1);
                    rows[0].obj = sol.objective;
                    rows[0].iterations = sol.iterations;
                }
            } else {
                var stats = ex.barrier.Stats{};
                const t0 = std.Io.Clock.awake.now(io);
                var sol = try ex.barrier.solveWithStats(m.allocator, m, .{ .tolerance = 1e-7 }, &stats);
                const t1 = std.Io.Clock.awake.now(io);
                defer sol.deinit();
                if (!try sol.verify(m, &.{}, 1e-7)) {
                    std.debug.print("barrier benchmark {s}: status={s} p={e} d={e}\n", .{ name, @tagName(sol.status), sol.primal_residual, sol.dual_residual });
                    return error.UncertifiedBarrier;
                }
                if (@abs(rows[0].obj - sol.objective) > 1e-5) return error.ObjectiveMismatch;
                rows[1].times[r] = ms(t0, t1);
                rows[1].obj = sol.objective;
                rows[1].iterations = sol.iterations;
                rows[1].certified = stats.certified;
                rows[1].gap = sol.duality_gap;
            }
        }
    }
    try out.print("\n{s} (legacy {s} vs certified barrier)\n", .{ name, if (lp) "simplex" else "ADMM" });
    try rows[0].print(out, "legacy");
    try rows[1].print(out, "barrier");
}
fn mipPair(io: std.Io, out: *W, m: *const ex.Model, opts: ex.milp.Options, name: []const u8) !void {
    var rows = [2]Row{ .{}, .{} };
    for (0..repeats) |r| {
        for (0..2) |method| {
            var o = opts;
            o.exact_rins_dins = method != 0;
            const t0 = std.Io.Clock.awake.now(io);
            var sol = try m.solveMilp(o);
            const t1 = std.Io.Clock.awake.now(io);
            defer sol.deinit();
            if (sol.status != .optimal or !ex.milp.feasible(m, sol.x, 0, true)) return error.InvalidMip;
            if (method != 0 and @abs(sol.objective - rows[0].obj) > 1e-7) return error.ObjectiveMismatch;
            rows[method].times[r] = ms(t0, t1);
            rows[method].obj = sol.objective;
            rows[method].nodes = sol.nodes;
            rows[method].certified = sol.exact_lns_stats.certified;
            rows[method].admitted = sol.exact_lns_stats.admitted;
            rows[method].submips = sol.exact_lns_stats.submips_solved;
        }
    }
    try out.print("\n{s} (exact_rins_dins off vs on)\n", .{name});
    try rows[0].print(out, "off");
    try rows[1].print(out, "on");
}
fn buildBoxLp(g: A) !ex.Model {
    var m = ex.Model.init(g);
    var m_owned = true;
    errdefer if (m_owned) m.deinit();
    for (0..48) |j| _ = try m.addVar(0, 1, -@as(f64, @floatFromInt((j * 7 + 1) % 17 + 1)));
    for (0..16) |b| {
        var ts: [3]ex.model.Term = undefined;
        for (&ts, 0..) |*t, j| t.* = .{ .variable = 3 * b + j, .coefficient = 1 };
        _ = try m.addConstraint(&ts, -ex.model.inf, 1.5);
    }
    m_owned = false;
    return m;
}
fn buildSparseQp(g: A, n: usize, stiff: bool) !ex.Model {
    var m = ex.Model.init(g);
    var m_owned = true;
    errdefer if (m_owned) m.deinit();
    var q: std.ArrayList(ex.sparse.Entry) = .empty;
    defer q.deinit(g);
    for (0..n) |j| {
        const diag: f64 = if (stiff) (if (j % 3 == 0) 0.01 else if (j % 3 == 1) 1 else 100) else 3;
        _ = try m.addVar(if (stiff) -2 else -ex.model.inf, if (stiff) 2 else ex.model.inf, -@as(f64, @floatFromInt((j * 7) % 9)) / 4);
        try q.append(g, .{ .row = j, .col = j, .value = diag });
        if (!stiff and j > 0) {
            try q.append(g, .{ .row = j, .col = j - 1, .value = -0.25 });
            try q.append(g, .{ .row = j - 1, .col = j, .value = -0.25 });
        }
    }
    try m.setQuadratic(q.items);
    for (0..n / 4) |b| _ = try m.addConstraint(&.{
        .{ .variable = 4 * b, .coefficient = 1 },
        .{ .variable = 4 * b + 1, .coefficient = 1 },
    }, 1, 1);
    m_owned = false;
    return m;
}
fn buildFriction(g: A) !ex.Model {
    var m = ex.Model.init(g);
    var m_owned = true;
    errdefer if (m_owned) m.deinit();
    var q: std.ArrayList(ex.sparse.Entry) = .empty;
    defer q.deinit(g);
    for (0..12) |b| {
        _ = try m.addVar(-ex.model.inf, ex.model.inf, 0);
        _ = try m.addVar(-ex.model.inf, ex.model.inf, -2);
        _ = try m.addVar(-ex.model.inf, ex.model.inf, 0);
        for (0..3) |j| try q.append(g, .{ .row = 3 * b + j, .col = 3 * b + j, .value = 1 });
        try m.addSecondOrderCone(3 * b, 3 * b + 1, 3 * b + 2, 0.5);
    }
    try m.setQuadratic(q.items);
    m_owned = false;
    return m;
}
fn buildKnapsack(g: A) !ex.Model {
    var m = ex.Model.init(g);
    var m_owned = true;
    errdefer if (m_owned) m.deinit();
    var ts: [24]ex.model.Term = undefined;
    for (0..24) |j| {
        _ = try m.addBinary(-@as(f64, @floatFromInt((j * 5 + 3) % 13 + 2)));
        ts[j] = .{ .variable = j, .coefficient = @floatFromInt((j % 4) + 2) };
    }
    _ = try m.addConstraint(&ts, -ex.model.inf, 29.5);
    _ = try m.addVar(0, 10, -0.5);
    _ = try m.addConstraint(&.{
        .{ .variable = 24, .coefficient = 1 },
        .{ .variable = 0, .coefficient = -3 },
        .{ .variable = 1, .coefficient = -2 },
    }, -ex.model.inf, 1.5);
    m_owned = false;
    return m;
}
// The LotSize16 equations are identical to the retained v0.1.9 benchmark.
fn buildLotSize(g: A) !ex.Model {
    const T = 16;
    var m = ex.Model.init(g);
    var m_owned = true;
    errdefer if (m_owned) m.deinit();
    var demand: [T]i32 = undefined;
    var cap: [T]i32 = undefined;
    var total: i32 = 0;
    for (0..T) |t| {
        demand[t] = @intCast(11 + ((t * 7 + 3) % 13));
        cap[t] = @intCast(36 + ((t * 5) % 9));
        total += demand[t];
    }
    for (0..T) |t| _ = try m.addBinary(@floatFromInt(48 + ((t * 11) % 23)));
    for (0..T) |t| _ = try m.addVar(0, @floatFromInt(cap[t]), @floatFromInt(2 + (t % 3)));
    for (0..T) |t| _ = try m.addVar(0, @floatFromInt(total), @floatFromInt(2 + ((t + 1) % 2)));
    for (0..T) |t| {
        _ = try m.addConstraint(&.{ .{ .variable = T + t, .coefficient = 1 }, .{ .variable = t, .coefficient = -@as(f64, @floatFromInt(cap[t])) } }, -ex.model.inf, 0);
        if (t == 0) {
            _ = try m.addConstraint(&.{ .{ .variable = T + t, .coefficient = 1 }, .{ .variable = 2 * T + t, .coefficient = -1 } }, @floatFromInt(demand[t]), @floatFromInt(demand[t]));
        } else {
            const prev = 2 * T + t - 1;
            _ = try m.addConstraint(&.{ .{ .variable = prev, .coefficient = 1 }, .{ .variable = T + t, .coefficient = 1 }, .{ .variable = 2 * T + t, .coefficient = -1 } }, @floatFromInt(demand[t]), @floatFromInt(demand[t]));
            _ = try m.addConstraint(&.{ .{ .variable = prev, .coefficient = 1 }, .{ .variable = t, .coefficient = @floatFromInt(cap[t]) } }, @floatFromInt(demand[t]), ex.model.inf);
            if (t + 1 < T) _ = try m.addConstraint(&.{ .{ .variable = prev, .coefficient = 1 }, .{ .variable = t, .coefficient = @floatFromInt(cap[t]) }, .{ .variable = t + 1, .coefficient = @floatFromInt(cap[t + 1]) } }, @floatFromInt(demand[t] + demand[t + 1]), ex.model.inf);
        }
    }
    m_owned = false;
    return m;
}
fn buildGap(g: A) !ex.Model {
    var m = ex.Model.init(g);
    var m_owned = true;
    errdefer if (m_owned) m.deinit();
    var req: [3][10]i32 = undefined;
    const caps = [3]i32{ 33, 34, 32 };
    for (0..3) |i| for (0..10) |j| {
        req[i][j] = @intCast(7 + ((i * 5 + j * 4) % 9));
        const cost: i32 = @intCast(28 - req[i][j] + @as(i32, @intCast((i * 3 + j * 7) % 6)));
        _ = try m.addBinary(@floatFromInt(cost));
    };
    for (0..10) |j| {
        var ts: [3]ex.model.Term = undefined;
        for (0..3) |i| ts[i] = .{ .variable = i * 10 + j, .coefficient = 1 };
        _ = try m.addConstraint(&ts, 1, 1);
    }
    for (0..3) |i| {
        var ts: [10]ex.model.Term = undefined;
        for (0..10) |j| ts[j] = .{ .variable = i * 10 + j, .coefficient = @floatFromInt(req[i][j]) };
        _ = try m.addConstraint(&ts, -ex.model.inf, @floatFromInt(caps[i]));
    }
    m_owned = false;
    return m;
}
pub fn main(init: std.process.Init) !void {
    const g = init.gpa;
    const io = init.io;
    var buf: [8192]u8 = undefined;
    var writer = std.Io.File.stdout().writer(io, &buf);
    const out = &writer.interface;
    try out.print("extremum {s}: CPU-only v0.2.0 paired benchmark; 5 interleaved repeats\n", .{ex.version});
    {
        var m = try buildBoxLp(g);
        defer m.deinit();
        try continuousPair(io, out, &m, true, "BoxLP48");
    }
    {
        var m = try buildSparseQp(g, 2, false);
        defer m.deinit();
        try continuousPair(io, out, &m, false, "TinyQP2");
    }
    {
        var m = try buildSparseQp(g, 64, false);
        defer m.deinit();
        try continuousPair(io, out, &m, false, "SparseQP64");
    }
    {
        var m = try buildSparseQp(g, 48, true);
        defer m.deinit();
        try continuousPair(io, out, &m, false, "StiffQP48");
    }
    {
        var m = try buildFriction(g);
        defer m.deinit();
        try continuousPair(io, out, &m, false, "FrictionSOC12");
    }
    for (0..3) |which| {
        var m = switch (which) {
            0 => try buildKnapsack(g),
            1 => try buildLotSize(g),
            else => try buildGap(g),
        };
        defer m.deinit();
        const name: []const u8 = switch (which) {
            0 => "MixedKnapsack24",
            1 => "LotSize16",
            else => "GAP3x10",
        };
        try mipPair(io, out, &m, .{ .max_nodes = 50000 }, name);
        try out.writeAll("same instance with pre-existing exact primal heuristic + RC fixing:\n");
        try mipPair(io, out, &m, .{
            .max_nodes = 50000,
            .exact_primal_heuristic = true,
            .exact_heuristic_max_depth = 0,
            .exact_rc_fix = true,
        }, name);
    }
}
