//! Paired v0.1.4 measurements for exact rational dual bounds, Farkas certification,
//! and bounded multi-round root exact-GMI. Honest reporting: includes neutral/slower
//! profiles and explicit fail-closed counts. CPU-only.
const std = @import("std");
const ex = @import("extremum");
const A = std.mem.Allocator;

fn k8(g: A) !ex.Model {
    const N = ex.milp.DagExtractionMilp.Enode;
    var nodes: [16]N = undefined;
    var children: [8][7]usize = undefined;
    for (0..8) |c| {
        var k: usize = 0;
        for (0..8) |d| if (c != d) {
            children[c][k] = d;
            k += 1;
        };
        nodes[2 * c] = .{ .eclass = c, .children = &.{}, .cost = if (c == 0) 20 else 1 };
        nodes[2 * c + 1] = .{ .eclass = c, .children = &children[c], .cost = 0.5 };
    }
    return ex.milp.DagExtractionMilp.encode(g, 8, &nodes, 0);
}

fn steepTriangle(g: A, slope: f64) !ex.Model {
    // Only integer points: (0,0) and (1,0), optimum 0.
    // Peak at (0.5, (slope + 2)/4).
    var m = ex.Model.init(g);
    errdefer m.deinit();
    _ = try m.addInteger(0, 4, 0);
    _ = try m.addInteger(0, slope, -1);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = -slope }, .{ .variable = 1, .coefficient = 2 } }, -ex.model.inf, 1);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = slope }, .{ .variable = 1, .coefficient = 2 } }, -ex.model.inf, slope + 1);
    return m;
}

fn scheduling(g: A) !ex.Model {
    // 4-job scheduling MILP from bench/main.zig (neutral/overhead test for exact_dual_bound).
    var m = ex.Model.init(g);
    errdefer m.deinit();
    const duration = [_]f64{ 3, 2, 4, 1 };
    const start_var = 0;
    for (0..4) |_| _ = try m.addVar(0, 20, 0);
    const makespan = try m.addVar(0, 20, 1);
    var order: [6]usize = undefined;
    for (&order) |*v| v.* = try m.addBinary(0);
    for (0..4) |i| {
        _ = try m.addConstraint(&.{ .{ .variable = makespan, .coefficient = 1 }, .{ .variable = start_var + i, .coefficient = -1 } }, duration[i], ex.model.inf);
    }
    var pair: usize = 0;
    const big: f64 = 30;
    for (0..4) |i| for (i + 1..4) |j| {
        _ = try m.addConstraint(&.{ .{ .variable = start_var + j, .coefficient = 1 }, .{ .variable = start_var + i, .coefficient = -1 }, .{ .variable = order[pair], .coefficient = -big } }, duration[i] - big, ex.model.inf);
        _ = try m.addConstraint(&.{ .{ .variable = start_var + i, .coefficient = 1 }, .{ .variable = start_var + j, .coefficient = -1 }, .{ .variable = order[pair], .coefficient = big } }, duration[j], ex.model.inf);
        pair += 1;
    };
    return m;
}

fn recoveryBranch(g: A) !ex.Model {
    var m = ex.Model.init(g);
    errdefer m.deinit();
    _ = try m.addBinary(-2);
    _ = try m.addBinary(1);
    _ = try m.addVar(0, ex.model.inf, 11);
    _ = try m.addConstraint(&.{ .{ .variable = 2, .coefficient = 5 }, .{ .variable = 0, .coefficient = 1 } }, 1, 1);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = 2 }, .{ .variable = 1, .coefficient = -2 } }, -ex.model.inf, 1);
    return m;
}

fn medianMs(io: std.Io, m: *const ex.Model, opts: ex.milp.Options, expected_obj: f64, repeats: usize) !struct { p50_ms: f64, min_ms: f64, max_ms: f64, nodes: usize, cuts: usize, gmi_rounds: usize, gmi_admitted: usize, dual_cert: usize, farkas_cert: usize, dual_fail_closed: usize } {
    var samples: [15]f64 = undefined;
    const n = @min(repeats, samples.len);
    var nodes: usize = 0;
    var cuts: usize = 0;
    var gmi_rounds: usize = 0;
    var gmi_admitted: usize = 0;
    var dual_cert: usize = 0;
    var farkas_cert: usize = 0;
    var dual_fail_closed: usize = 0;
    for (0..n) |i| {
        const t0 = std.Io.Clock.awake.now(io);
        var s = try m.solveMilp(opts);
        const dt = t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds;
        defer s.deinit();
        if (s.status != .optimal or @abs(s.objective - expected_obj) > 1e-6 or !ex.milp.feasible(m, s.x, 0, true)) return error.OracleMismatch;
        samples[i] = @as(f64, @floatFromInt(dt)) / 1e6;
        nodes = s.nodes;
        cuts = s.cuts;
        gmi_rounds = s.exact_gmi_stats.rounds;
        gmi_admitted = s.exact_gmi_stats.admitted;
        dual_cert = s.exact_dual_stats.dual_certified;
        farkas_cert = s.exact_dual_stats.farkas_certified;
        dual_fail_closed = s.exact_dual_stats.rejected_source + s.exact_dual_stats.rejected_basis + s.exact_dual_stats.rejected_domain + s.exact_dual_stats.rejected_unbounded + s.exact_dual_stats.rejected_invalid;
    }
    std.mem.sort(f64, samples[0..n], {}, std.sort.asc(f64));
    return .{
        .p50_ms = samples[n / 2],
        .min_ms = samples[0],
        .max_ms = samples[n - 1],
        .nodes = nodes,
        .cuts = cuts,
        .gmi_rounds = gmi_rounds,
        .gmi_admitted = gmi_admitted,
        .dual_cert = dual_cert,
        .farkas_cert = farkas_cert,
        .dual_fail_closed = dual_fail_closed,
    };
}

pub fn main(init: std.process.Init) !void {
    const g = init.gpa;
    const io = init.io;
    var buf: [4096]u8 = undefined;
    var writer = std.Io.File.Writer.init(.stdout(), io, &buf);
    const out = &writer.interface;

    try out.print("extremum {s} paired v0.1.4 benchmark (CPU-only, ReleaseFast expected, 5 repeats per profile)\n", .{ex.version});

    // 1. K8 cyclic DAG extraction
    {
        var m = try k8(g);
        defer m.deinit();
        const profiles = [_]struct { name: []const u8, opts: ex.milp.Options }{
            .{ .name = "K8 default (off)", .opts = .{ .strong_candidates = 2, .max_nodes = 20000 } },
            .{ .name = "K8 exact_gmi=1r", .opts = .{ .strong_candidates = 2, .max_nodes = 20000, .exact_gmi = true, .exact_gmi_max_rounds = 1 } },
            .{ .name = "K8 exact_gmi=3r", .opts = .{ .strong_candidates = 2, .max_nodes = 20000, .exact_gmi = true, .exact_gmi_max_rounds = 3 } },
            .{ .name = "K8 exact_dual only", .opts = .{ .strong_candidates = 2, .max_nodes = 20000, .exact_dual_bound = true } },
            .{ .name = "K8 exact_gmi=1r+dual", .opts = .{ .strong_candidates = 2, .max_nodes = 20000, .exact_gmi = true, .exact_gmi_max_rounds = 1, .exact_dual_bound = true } },
        };
        for (profiles) |p| {
            const r = try medianMs(io, &m, p.opts, 7.5, 5);
            try out.print("{s:<24} p50={d:.3}ms (min={d:.3}..max={d:.3}) nodes={d} cuts={d} gmi_r={d} gmi_c={d} dual_ok={d} farkas_ok={d} dual_fail={d}\n", .{ p.name, r.p50_ms, r.min_ms, r.max_ms, r.nodes, r.cuts, r.gmi_rounds, r.gmi_admitted, r.dual_cert, r.farkas_cert, r.dual_fail_closed });
            try out.flush();
        }
    }

    // 2. Rank-2 steep triangle (multi-round GMI showcase)
    {
        var m = try steepTriangle(g, 14);
        defer m.deinit();
        const profiles = [_]struct { name: []const u8, opts: ex.milp.Options }{
            .{ .name = "Tri14 default (off)", .opts = .{ .cuts = false, .pump_iterations = 0, .strong_candidates = 0 } },
            .{ .name = "Tri14 exact_gmi=1r", .opts = .{ .cuts = false, .pump_iterations = 0, .strong_candidates = 0, .exact_gmi = true, .exact_gmi_max_rounds = 1 } },
            .{ .name = "Tri14 exact_gmi=4r", .opts = .{ .cuts = false, .pump_iterations = 0, .strong_candidates = 0, .exact_gmi = true, .exact_gmi_max_rounds = 4 } },
            .{ .name = "Tri14 gmi=4r+dual", .opts = .{ .cuts = false, .pump_iterations = 0, .strong_candidates = 0, .exact_gmi = true, .exact_gmi_max_rounds = 4, .exact_dual_bound = true } },
        };
        for (profiles) |p| {
            const r = try medianMs(io, &m, p.opts, 0.0, 5);
            try out.print("{s:<24} p50={d:.3}ms (min={d:.3}..max={d:.3}) nodes={d} cuts={d} gmi_r={d} gmi_c={d} dual_ok={d} farkas_ok={d} dual_fail={d}\n", .{ p.name, r.p50_ms, r.min_ms, r.max_ms, r.nodes, r.cuts, r.gmi_rounds, r.gmi_admitted, r.dual_cert, r.farkas_cert, r.dual_fail_closed });
            try out.flush();
        }
    }

    // 3. 4-job scheduling (honest overhead disclosure when exact_dual_bound is neutral)
    {
        var m = try scheduling(g);
        defer m.deinit();
        const profiles = [_]struct { name: []const u8, opts: ex.milp.Options }{
            .{ .name = "Sched4 default (off)", .opts = .{ .max_nodes = 30000, .strong_candidates = 2 } },
            .{ .name = "Sched4 exact_gmi=1r", .opts = .{ .max_nodes = 30000, .strong_candidates = 2, .exact_gmi = true, .exact_gmi_max_rounds = 1 } },
            .{ .name = "Sched4 exact_gmi=3r", .opts = .{ .max_nodes = 30000, .strong_candidates = 2, .exact_gmi = true, .exact_gmi_max_rounds = 3 } },
            .{ .name = "Sched4 exact_dual only", .opts = .{ .max_nodes = 30000, .strong_candidates = 2, .exact_dual_bound = true } },
        };
        for (profiles) |p| {
            const r = try medianMs(io, &m, p.opts, 10.0, 5);
            try out.print("{s:<24} p50={d:.3}ms (min={d:.3}..max={d:.3}) nodes={d} cuts={d} gmi_r={d} gmi_c={d} dual_ok={d} farkas_ok={d} dual_fail={d}\n", .{ p.name, r.p50_ms, r.min_ms, r.max_ms, r.nodes, r.cuts, r.gmi_rounds, r.gmi_admitted, r.dual_cert, r.farkas_cert, r.dual_fail_closed });
            try out.flush();
        }
    }

    // 4. Numerical failure recovery via exact_dual_bound
    {
        var m = try recoveryBranch(g);
        defer m.deinit();
        const off_status: []const u8 = if (m.solveMilp(.{ .cuts = false, .pump_iterations = 0, .exact_dual_bound = false })) |*s_const| blk: {
            var s = s_const.*;
            s.deinit();
            break :blk "unexpected_success";
        } else |err| @errorName(err);
        const r = try medianMs(io, &m, .{ .cuts = false, .pump_iterations = 0, .exact_dual_bound = true }, -1.0, 5);
        try out.print("RecoveryBranch off={s} -> exact_dual=optimal p50={d:.3}ms nodes={d} dual_ok={d} dual_fail={d}\n", .{ off_status, r.p50_ms, r.nodes, r.dual_cert, r.dual_fail_closed });
    }

    // 5. Standalone rational_dual micro-benchmark (1000 dual certs + 1000 Farkas certs + explicit fail-closed checks)
    {
        var dm = ex.Model.init(g);
        defer dm.deinit();
        _ = try dm.addVar(0, ex.model.inf, -1);
        _ = try dm.addConstraint(&.{.{ .variable = 0, .coefficient = 9 }}, -ex.model.inf, 7);
        var dlp = try dm.solveLp(.{});
        defer dlp.deinit();
        var dstats = ex.rational_dual.Stats{};
        const t0 = std.Io.Clock.awake.now(io);
        for (0..1000) |_| {
            var c = try ex.rational_dual.certifyLp(g, &dm, &dlp, .{}, &dstats);
            c.deinit();
        }
        const dual_us = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) / 1e6;

        var fm = ex.Model.init(g);
        defer fm.deinit();
        _ = try fm.addVar(-ex.model.inf, ex.model.inf, 0);
        _ = try fm.addVar(-ex.model.inf, ex.model.inf, 0);
        _ = try fm.addConstraint(&.{ .{ .variable = 0, .coefficient = 9 }, .{ .variable = 1, .coefficient = 3 } }, 1, 1);
        _ = try fm.addConstraint(&.{ .{ .variable = 0, .coefficient = 3 }, .{ .variable = 1, .coefficient = 1 } }, 1, 1);
        const fy = [_]ex.rational_basis.Rational{ try ex.rational_basis.Rational.init(1, 9), try ex.rational_basis.Rational.init(-1, 3) };
        var fstats = ex.rational_dual.Stats{};
        const t1 = std.Io.Clock.awake.now(io);
        for (0..1000) |_| {
            var fc = try ex.rational_dual.certifyFarkas(g, &fm, &fy, .{}, &fstats);
            fc.deinit();
        }
        const farkas_us = @as(f64, @floatFromInt(t1.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) / 1e6;
        try out.print("Micro 1000x certifyLp(1/9)={d:.3}us/call (certified={d}) | 1000x certifyFarkas(eq)={d:.3}us/call (certified={d})\n", .{ dual_us, dstats.dual_certified, farkas_us, fstats.farkas_certified });

        // Explicit fail-closed negative-control counts (overflow, unrepresentable dyadic,
        // unbounded reduced cost, invalid dual sign, nonlinear quadratic).
        var neg_stats = ex.rational_dual.Stats{};
        const R = ex.rational_basis.Rational;
        _ = ex.rational_dual.certifyDual(g, &dm, &.{.{ .num = -std.math.maxInt(i128), .den = 1 }}, .{}, &neg_stats) catch {};
        _ = ex.rational_dual.certifyDualF64(g, &dm, &.{1e-40}, .{}, &neg_stats) catch {};
        _ = ex.rational_dual.certifyDual(g, &dm, &.{R.zero}, .{}, &neg_stats) catch {};
        _ = ex.rational_dual.certifyDual(g, &dm, &.{R.one}, .{}, &neg_stats) catch {};
        var qm = try dm.clone(g);
        defer qm.deinit();
        try qm.setQuadratic(&.{.{ .row = 0, .col = 0, .value = 2 }});
        _ = ex.rational_dual.certifyDual(g, &qm, &.{try R.init(-1, 9)}, .{}, &neg_stats) catch {};
        try out.print("FailClosedControls attempted={d} certified={d} rej_source={d} rej_domain={d} rej_unbounded={d} rej_invalid={d}\n", .{
            neg_stats.dual_attempted, neg_stats.dual_certified, neg_stats.rejected_source, neg_stats.rejected_domain, neg_stats.rejected_unbounded, neg_stats.rejected_invalid,
        });
    }

    try out.flush();
}
