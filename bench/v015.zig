//! Paired v0.1.5 measurements for checked exact-rational FBBT presolve,
//! deterministic pseudocost/reliability branching, and opt-in bounded subtree
//! node exact-GMI across K8, Tri14, Sched4, SubtreeTri, and 4/8/12/16-task
//! binary DAG-scheduling MILPs. Honest reporting: includes neutral/slower
//! profiles and explicit fail-closed / overflow-skip counts. CPU-only.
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
    var m = ex.Model.init(g);
    errdefer m.deinit();
    _ = try m.addInteger(0, 4, 0);
    _ = try m.addInteger(0, slope, -1);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = -slope }, .{ .variable = 1, .coefficient = 2 } }, -ex.model.inf, 1);
    _ = try m.addConstraint(&.{ .{ .variable = 0, .coefficient = slope }, .{ .variable = 1, .coefficient = 2 } }, -ex.model.inf, slope + 1);
    return m;
}

fn scheduling4(g: A) !ex.Model {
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

fn subtreeTriangle(g: A) !ex.Model {
    var m = ex.Model.init(g);
    errdefer m.deinit();
    _ = try m.addBinary(6);
    _ = try m.addInteger(0, 4, 0);
    _ = try m.addInteger(0, 6, -2);
    _ = try m.addConstraint(&.{ .{ .variable = 1, .coefficient = -14 }, .{ .variable = 2, .coefficient = 2 }, .{ .variable = 0, .coefficient = -8 } }, -ex.model.inf, 1);
    _ = try m.addConstraint(&.{ .{ .variable = 1, .coefficient = 14 }, .{ .variable = 2, .coefficient = 2 }, .{ .variable = 0, .coefficient = -8 } }, -ex.model.inf, 15);
    return m;
}

const DagInstance = struct {
    model: ex.Model,
    oracle_makespan: f64,
};

/// Build a deterministic `ntasks`-task (4, 8, 12, or 16) binary DAG-scheduling MILP:
/// - Precedence DAG: chainbackbone edges + cross-layer DAG edges (`i -> i + 2`, `i -> i + 3`),
///   deliberately giving all task start variables conservative initial box `[0, horizon]`
///   so exact-rational FBBT presolve propagates earliest-start / latest-start bounds!
/// - Resource conflicts: pairs of width-2 layer sisters `(2*k+1, 2*k+2)` share a single
///   non-overlapping processor via binary ordering variable `y_k in {0, 1}`.
/// - Exact DP/brute-force oracle over all `2^num_pairs` ordering choices (at most `2^7 = 128`)
///   computes the provably exact minimum makespan independently of the MILP solver.
fn buildBinaryDagScheduling(g: A, comptime ntasks: usize) !DagInstance {
    comptime std.debug.assert(ntasks >= 4 and ntasks <= 16 and ntasks % 2 == 0);
    var durations: [ntasks]i32 = undefined;
    var horizon: i32 = 0;
    for (0..ntasks) |i| {
        durations[i] = @intCast(((i * 5 + 3) % 7) + 2); // deterministic integers in 2..8
        horizon += durations[i];
    }
    const big_m: f64 = @floatFromInt(horizon + 10);
    const box_hi: f64 = @floatFromInt(horizon * 2);

    // Precedence adjacency matrix (DAG: only i < j).
    var edges: [ntasks][ntasks]bool = @splat(@splat(false));
    // Layer structure: task 0 -> (1, 2) -> 3 -> (4, 5) -> 6 -> ...
    for (0..ntasks) |i| {
        if (i + 2 < ntasks) edges[i][i + 2] = true;
        if (i + 3 < ntasks) edges[i][i + 3] = true;
    }
    edges[0][1] = true;
    edges[0][2] = true;
    // Conflicting parallel task pairs: (1,2), (3,4), (5,6), ..., up to ntasks - 2.
    const num_pairs = (ntasks - 2) / 2;
    var pair_a: [num_pairs]usize = undefined;
    var pair_b: [num_pairs]usize = undefined;
    for (0..num_pairs) |p| {
        pair_a[p] = 2 * p + 1;
        pair_b[p] = 2 * p + 2;
        edges[pair_a[p]][ntasks - 1] = true;
        edges[pair_b[p]][ntasks - 1] = true;
    }

    var m = ex.Model.init(g);
    errdefer m.deinit();
    // Integer start times s_0 .. s_{ntasks-1} with loose initial box [0, 2*horizon]
    for (0..ntasks) |_| _ = try m.addInteger(0, box_hi, 0);
    const makespan = try m.addInteger(0, box_hi, 1);
    var order_vars: [num_pairs]usize = undefined;
    for (&order_vars) |*ov| ov.* = try m.addBinary(0);
    // Source task 0 starts at >= 0; sink completion bounded by makespan:
    for (0..ntasks) |i| {
        _ = try m.addConstraint(
            &.{ .{ .variable = makespan, .coefficient = 1 }, .{ .variable = i, .coefficient = -1 } },
            @floatFromInt(durations[i]),
            ex.model.inf,
        );
        for (i + 1..ntasks) |j| if (edges[i][j]) {
            _ = try m.addConstraint(
                &.{ .{ .variable = j, .coefficient = 1 }, .{ .variable = i, .coefficient = -1 } },
                @floatFromInt(durations[i]),
                ex.model.inf,
            );
        };
    }
    // Disjunctive resource conflict pairs:
    // y_p = 0 => s_b >= s_a + dur[a]; y_p = 1 => s_a >= s_b + dur[b].
    for (0..num_pairs) |p| {
        const a = pair_a[p];
        const b = pair_b[p];
        const y = order_vars[p];
        _ = try m.addConstraint(
            &.{ .{ .variable = b, .coefficient = 1 }, .{ .variable = a, .coefficient = -1 }, .{ .variable = y, .coefficient = -big_m } },
            @as(f64, @floatFromInt(durations[a])) - big_m,
            ex.model.inf,
        );
        _ = try m.addConstraint(
            &.{ .{ .variable = a, .coefficient = 1 }, .{ .variable = b, .coefficient = -1 }, .{ .variable = y, .coefficient = big_m } },
            @floatFromInt(durations[b]),
            ex.model.inf,
        );
    }
    // Also add an upper deadline row makespan <= horizon so FBBT propagates both forward AND backward!
    _ = try m.addConstraint(&.{.{ .variable = makespan, .coefficient = 1 }}, -ex.model.inf, @floatFromInt(horizon));

    // Exact Longest-Path oracle over all 2^num_pairs disjunctive orientations!
    var best_ms: i32 = std.math.maxInt(i32);
    for (0..(@as(usize, 1) << num_pairs)) |mask| {
        // Compute earliest start times by Bellman-Ford (detecting any cycle, though pairs are intra-layer).
        var est: [ntasks]i32 = @splat(0);
        var feasible_choice = true;
        for (0..ntasks + 1) |iter| {
            var updated = false;
            for (0..ntasks) |u| for (u + 1..ntasks) |v| if (edges[u][v]) {
                if (est[v] < est[u] + durations[u]) {
                    est[v] = est[u] + durations[u];
                    updated = true;
                }
            };
            for (0..num_pairs) |p| {
                const a = pair_a[p];
                const b = pair_b[p];
                if (((mask >> @as(u6, @intCast(p))) & 1) == 0) {
                    if (est[b] < est[a] + durations[a]) {
                        est[b] = est[a] + durations[a];
                        updated = true;
                    }
                } else {
                    if (est[a] < est[b] + durations[b]) {
                        est[a] = est[b] + durations[b];
                        updated = true;
                    }
                }
            }
            if (!updated) break;
            if (iter == ntasks) feasible_choice = false;
        }
        if (!feasible_choice) continue;
        var ms: i32 = 0;
        for (0..ntasks) |i| ms = @max(ms, est[i] + durations[i]);
        if (ms <= horizon) best_ms = @min(best_ms, ms);
    }

    return .{ .model = m, .oracle_makespan = @floatFromInt(best_ms) };
}

const RunStats = struct {
    p50_ms: f64,
    min_ms: f64,
    max_ms: f64,
    nodes: usize,
    cuts: usize,
    pre_tight: usize,
    pre_rounds: usize,
    pre_skip: usize,
    gmi_rounds: usize,
    gmi_node_cuts: usize,
    gmi_admitted: usize,
    dual_cert: usize,
};

fn medianMs(io: std.Io, m: *const ex.Model, opts: ex.milp.Options, expected_obj: f64, repeats: usize) !RunStats {
    var samples: [15]f64 = undefined;
    const n = @min(repeats, samples.len);
    var last = RunStats{
        .p50_ms = 0,
        .min_ms = 0,
        .max_ms = 0,
        .nodes = 0,
        .cuts = 0,
        .pre_tight = 0,
        .pre_rounds = 0,
        .pre_skip = 0,
        .gmi_rounds = 0,
        .gmi_node_cuts = 0,
        .gmi_admitted = 0,
        .dual_cert = 0,
    };
    for (0..n) |i| {
        const t0 = std.Io.Clock.awake.now(io);
        var s = try m.solveMilp(opts);
        const dt = t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds;
        defer s.deinit();
        if (s.status != .optimal or @abs(s.objective - expected_obj) > 1e-6 or !ex.milp.feasible(m, s.x, 0, true)) return error.OracleMismatch;
        samples[i] = @as(f64, @floatFromInt(dt)) / 1e6;
        last.nodes = s.nodes;
        last.cuts = s.cuts;
        last.pre_tight = s.exact_presolve_stats.tightened_bounds;
        last.pre_rounds = s.exact_presolve_stats.rounds;
        last.pre_skip = s.exact_presolve_stats.overflow_skips;
        last.gmi_rounds = s.exact_gmi_stats.rounds;
        last.gmi_node_cuts = s.exact_gmi_stats.node_admitted;
        last.gmi_admitted = s.exact_gmi_stats.admitted;
        last.dual_cert = s.exact_dual_stats.dual_certified;
    }
    std.mem.sort(f64, samples[0..n], {}, std.sort.asc(f64));
    last.p50_ms = samples[n / 2];
    last.min_ms = samples[0];
    last.max_ms = samples[n - 1];
    return last;
}

fn printRow(out: *std.Io.Writer, name: []const u8, r: RunStats) !void {
    try out.print(
        "{s:<28} p50={d:.3}ms ({d:.3}..{d:.3}) nodes={d} cuts={d} pre_b={d}/r={d}/skip={d} gmi_c={d}(node={d}) dual_ok={d}\n",
        .{ name, r.p50_ms, r.min_ms, r.max_ms, r.nodes, r.cuts, r.pre_tight, r.pre_rounds, r.pre_skip, r.gmi_admitted, r.gmi_node_cuts, r.dual_cert },
    );
    try out.flush();
}

pub fn main(init: std.process.Init) !void {
    const g = init.gpa;
    const io = init.io;
    var buf: [4096]u8 = undefined;
    var writer = std.Io.File.Writer.init(.stdout(), io, &buf);
    const out = &writer.interface;

    try out.print("extremum {s} paired v0.1.5 benchmark (CPU-only, ReleaseFast expected, 5 repeats per profile)\n", .{ex.version});
    try out.flush();

    // 1. K8 cyclic DAG extraction
    {
        var m = try k8(g);
        defer m.deinit();
        const profiles = [_]struct { name: []const u8, opts: ex.milp.Options }{
            .{ .name = "K8 default (v0.1.4 mode)", .opts = .{ .strong_candidates = 2, .max_nodes = 20000 } },
            .{ .name = "K8 pseudocost", .opts = .{ .branching = .pseudocost, .max_nodes = 20000 } },
            .{ .name = "K8 reliability", .opts = .{ .branching = .reliability, .strong_candidates = 2, .reliability = 2, .max_nodes = 20000 } },
            .{ .name = "K8 exact_presolve only", .opts = .{ .strong_candidates = 2, .max_nodes = 20000, .exact_presolve = true } },
            .{ .name = "K8 pre+gmi1r", .opts = .{ .strong_candidates = 2, .max_nodes = 20000, .exact_presolve = true, .exact_gmi = true, .exact_gmi_max_rounds = 1 } },
        };
        for (profiles) |p| try printRow(out, p.name, try medianMs(io, &m, p.opts, 7.5, 5));
    }

    // 2. Tri14 & SubtreeTri (root multi-round vs bounded subtree node exact-GMI)
    {
        var tri = try steepTriangle(g, 14);
        defer tri.deinit();
        try printRow(out, "Tri14 default (off)", try medianMs(io, &tri, .{ .cuts = false, .pump_iterations = 0, .strong_candidates = 0 }, 0.0, 5));
        try printRow(out, "Tri14 pre+gmi4r", try medianMs(io, &tri, .{ .cuts = false, .pump_iterations = 0, .strong_candidates = 0, .exact_presolve = true, .exact_gmi = true, .exact_gmi_max_rounds = 4 }, 0.0, 5));

        var sub = try subtreeTriangle(g);
        defer sub.deinit();
        try printRow(out, "SubTri default (no nodeGMI)", try medianMs(io, &sub, .{ .cuts = false, .pump_iterations = 0, .strong_candidates = 0, .exact_gmi = true, .exact_gmi_max_rounds = 0, .exact_gmi_node_max_depth = 0 }, -2.0, 5));
        try printRow(out, "SubTri nodeGMI(depth=2,3r)", try medianMs(io, &sub, .{ .cuts = false, .pump_iterations = 0, .strong_candidates = 0, .exact_gmi = true, .exact_gmi_max_rounds = 0, .exact_gmi_node_max_depth = 2, .exact_gmi_node_max_rounds = 3 }, -2.0, 5));
    }

    // 3. Sched4 (from v0.1.4 suite, honest disclosure)
    {
        var m = try scheduling4(g);
        defer m.deinit();
        try printRow(out, "Sched4 default (off)", try medianMs(io, &m, .{ .max_nodes = 30000, .strong_candidates = 2 }, 10.0, 5));
        try printRow(out, "Sched4 pseudocost", try medianMs(io, &m, .{ .max_nodes = 30000, .branching = .pseudocost }, 10.0, 5));
        try printRow(out, "Sched4 reliability", try medianMs(io, &m, .{ .max_nodes = 30000, .branching = .reliability, .strong_candidates = 2, .reliability = 2 }, 10.0, 5));
        try printRow(out, "Sched4 exact_presolve", try medianMs(io, &m, .{ .max_nodes = 30000, .strong_candidates = 2, .exact_presolve = true }, 10.0, 5));
        try printRow(out, "Sched4 nodeGMI(d=2)", try medianMs(io, &m, .{ .max_nodes = 30000, .strong_candidates = 2, .exact_gmi = true, .exact_gmi_max_rounds = 1, .exact_gmi_node_max_depth = 2 }, 10.0, 5));
    }

    // 4. 4-16 task binary DAG-scheduling MILPs (4, 8, 12, 16 tasks)
    inline for (.{ 4, 8, 12, 16 }) |ntasks| {
        var inst = try buildBinaryDagScheduling(g, ntasks);
        defer inst.model.deinit();
        const tag = std.fmt.comptimePrint("DagSched{d}", .{ntasks});
        try printRow(out, tag ++ " default", try medianMs(io, &inst.model, .{ .max_nodes = 30000, .strong_candidates = 2 }, inst.oracle_makespan, 5));
        try printRow(out, tag ++ " exact_presolve", try medianMs(io, &inst.model, .{ .max_nodes = 30000, .strong_candidates = 2, .exact_presolve = true }, inst.oracle_makespan, 5));
        try printRow(out, tag ++ " pseudocost", try medianMs(io, &inst.model, .{ .max_nodes = 30000, .branching = .pseudocost }, inst.oracle_makespan, 5));
        try printRow(out, tag ++ " reliability", try medianMs(io, &inst.model, .{ .max_nodes = 30000, .branching = .reliability, .strong_candidates = 2, .reliability = 2 }, inst.oracle_makespan, 5));
        try printRow(out, tag ++ " pre+rel+nodeGMI", try medianMs(io, &inst.model, .{ .max_nodes = 30000, .branching = .reliability, .strong_candidates = 2, .reliability = 2, .exact_presolve = true, .exact_gmi = true, .exact_gmi_max_rounds = 1, .exact_gmi_node_max_depth = 2 }, inst.oracle_makespan, 5));
    }

    // 5. Standalone rational_presolve micro-benchmark & explicit fail-closed/overflow-skip controls
    {
        var dag16 = try buildBinaryDagScheduling(g, 16);
        defer dag16.model.deinit();
        var pstats = ex.rational_presolve.Stats{};
        const t0 = std.Io.Clock.awake.now(io);
        for (0..1000) |_| {
            var pr = try ex.rational_presolve.presolve(g, &dag16.model, .{}, &pstats);
            pr.deinit();
        }
        const us_per_call = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) / 1e6;
        try out.print(
            "Micro 1000x rational_presolve(DagSched16)={d:.3}us/call (attempted={d} bounds_tightened_total={d} rounds_total={d})\n",
            .{ us_per_call, pstats.attempted, pstats.tightened_bounds, pstats.rounds },
        );

        // Fail-closed / clean-skip controls: nonlinear quadratic, unrepresentable dyadic 1e-40, i128 overflow 2^100+2^-100, infeasible cascade
        var cstats = ex.rational_presolve.Stats{};
        var qm = ex.Model.init(g);
        defer qm.deinit();
        _ = try qm.addVar(0, 1, 1);
        try qm.setQuadratic(&.{.{ .row = 0, .col = 0, .value = 2 }});
        _ = ex.rational_presolve.presolve(g, &qm, .{}, &cstats) catch {};

        var om = ex.Model.init(g);
        defer om.deinit();
        _ = try om.addVar(1, 2, 1);
        _ = try om.addVar(1, 2, 1);
        _ = try om.addInteger(0, 10, 1);
        _ = try om.addConstraint(&.{ .{ .variable = 0, .coefficient = 0x1p100 }, .{ .variable = 1, .coefficient = 0x1p-100 } }, -ex.model.inf, 0x1p102);
        _ = try om.addConstraint(&.{.{ .variable = 2, .coefficient = 1e-40 }}, -ex.model.inf, 1e-39);
        _ = try om.addConstraint(&.{.{ .variable = 2, .coefficient = 3 }}, -ex.model.inf, 7);
        var ores = try ex.rational_presolve.presolve(g, &om, .{}, &cstats);
        ores.deinit();

        var im = ex.Model.init(g);
        defer im.deinit();
        _ = try im.addInteger(0, 3, 1);
        _ = try im.addInteger(0, 3, 1);
        _ = try im.addConstraint(&.{.{ .variable = 0, .coefficient = 2 }}, -ex.model.inf, 1);
        _ = try im.addConstraint(&.{ .{ .variable = 0, .coefficient = 1 }, .{ .variable = 1, .coefficient = 2 } }, 1, 1);
        var ires = try ex.rational_presolve.presolve(g, &im, .{}, &cstats);
        ires.deinit();

        try out.print(
            "PresolveControls attempted={d} rej_source={d} overflow_skips={d} tightened_bounds={d} infeasible={d} farkas_ok={d}\n",
            .{ cstats.attempted, cstats.rejected_source, cstats.overflow_skips, cstats.tightened_bounds, cstats.infeasible_detected, cstats.farkas_certified },
        );
    }

    try out.flush();
}
